"""The hospital node: what it does locally and exactly what it sends out."""

import numpy as np
import pytest

from ml.common.weights import architecture_signature, weights_from_bytes, weights_to_bytes
from ml.reference import build_reference_adapter
from ml.simulation.hospitals import SIMULATED_HOSPITALS, generate_hospital_data
from ml.training.hospital_node import HospitalNode
from ml.training.local_trainer import evaluate_on_local_data


class RecordingTransport:
    """Stands in for the coordinator and records everything the node sends."""

    def __init__(self, modality, dp=None):
        self.adapter = build_reference_adapter(modality)
        self.global_weights = self.adapter.init_weights(0)
        self.modality = modality
        self.dp = dp or {"enabled": False}
        self.calls = []

    def join_round(self, round_id, hospital_id, data_summary):
        self.calls.append(("join", data_summary))
        return {
            "round_id": round_id,
            "modality": self.modality,
            "training": {"local_epochs": 1, "batch_size": 32, "learning_rate": 0.005, "seed": 1},
            "differential_privacy": self.dp,
            "explainability": {"global_importance": True},
        }

    def fetch_global_model(self, round_id, hospital_id, which):
        self.calls.append(("fetch", which))
        return weights_to_bytes(self.global_weights)

    def submit_update(self, round_id, hospital_id, payload, num_samples, metrics, dp_report, signature):
        self.calls.append(("update", payload, num_samples, metrics, dp_report, signature))
        return {"status": "VALIDATED"}

    def submit_evaluation(self, round_id, hospital_id, evaluation, explanation):
        self.calls.append(("evaluation", evaluation, explanation))
        return {"status": "RECORDED"}

    def report_failure(self, round_id, hospital_id, stage, message):
        self.calls.append(("failure", stage, message))


@pytest.fixture(scope="module")
def hospital_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("node")
    generate_hospital_data(root, SIMULATED_HOSPITALS[0], seed=1, scale=0.2)
    return root / "hospital_a"


def test_join_shares_counts_only(hospital_dir):
    transport = RecordingTransport("ehr")
    HospitalNode("hospital_a", hospital_dir, transport, "numpy-reference").join("r1")
    summary = transport.calls[0][1]
    assert set(summary) == {"ehr", "ecg", "xray", "diabetes"}
    # Counts, provenance and which inputs are recorded (input names) - never values.
    assert set(summary["ehr"]) == {
        "source", "simulated", "description", "train_samples", "val_samples",
        "inputs_total", "inputs_recorded", "not_recorded",
    }
    assert set(summary["ecg"]) == {"source", "simulated", "description", "train_samples", "val_samples"}


def test_update_contains_only_weights_counts_and_summary_metrics(hospital_dir):
    transport = RecordingTransport("ehr")
    node = HospitalNode("hospital_a", hospital_dir, transport, "numpy-reference")
    node.train_and_submit("r1", node.join("r1"))
    _, payload, num_samples, metrics, dp_report, signature = next(c for c in transport.calls if c[0] == "update")

    weights = weights_from_bytes(payload)
    assert set(weights) == set(transport.global_weights)  # nothing but the model's own tensors
    assert signature == architecture_signature(weights, "numpy-reference:NumPy reference MLP")
    assert num_samples == 180
    assert any(not np.array_equal(weights[k], transport.global_weights[k]) for k in weights)
    assert set(metrics) == {
        "training_history",
        "local_validation",
        "duration_seconds",
        "dataset_source",
        "backend",
        "architecture",
    }
    assert dp_report["enabled"] is False and dp_report["mechanism"] == "none"
    # The payload is far too small to hide the dataset in: weights only.
    assert len(payload) < 20_000


def test_differential_privacy_clips_the_transmitted_update(hospital_dir):
    dp = {"enabled": True, "clip_norm": 0.05, "noise_multiplier": 1e-6, "delta": 1e-5}
    transport = RecordingTransport("ehr", dp)
    node = HospitalNode("hospital_a", hospital_dir, transport, "numpy-reference")
    node.train_and_submit("r1", node.join("r1"))
    _, payload, _, _, report, _ = next(c for c in transport.calls if c[0] == "update")
    sent = weights_from_bytes(payload)
    norm = np.sqrt(sum(np.sum((sent[k].astype(np.float64) - transport.global_weights[k]) ** 2) for k in sent))
    assert report["clipped"] is None and report["update_norm_before"] is None  # withheld under DP
    assert node.last_update_norm > 0.05  # clipping did happen (local diagnostic, never sent)
    assert norm == pytest.approx(0.05, rel=0.02)


def test_evaluation_reports_sufficient_statistics_and_aggregate_importance(hospital_dir):
    transport = RecordingTransport("ehr")
    node = HospitalNode("hospital_a", hospital_dir, transport, "numpy-reference")
    info = node.join("r1")
    node.evaluate_and_report("r1", info)
    _, evaluation, explanation = next(c for c in transport.calls if c[0] == "evaluation")
    assert set(evaluation) == {"confusion", "loss_sum", "num_samples"}
    assert np.sum(evaluation["confusion"]) == evaluation["num_samples"] == 60
    assert len(explanation["mean_abs"]) == 14 and explanation["num_records"] <= 24
    assert set(explanation) == {"mean_abs", "direction", "num_records", "n_background", "n_permutations", "method"}
    direct = evaluate_on_local_data(hospital_dir, "ehr", transport.global_weights, "numpy-reference")
    assert direct.to_dict()["confusion"] == evaluation["confusion"]


def test_failures_are_reported_to_the_coordinator(tmp_path):
    transport = RecordingTransport("ehr")
    node = HospitalNode("hospital_x", tmp_path / "empty", transport, "numpy-reference")
    with pytest.raises(FileNotFoundError):
        node.run_round("r1")
    assert transport.calls[-1][0] == "failure" and transport.calls[-1][1] == "training"


def test_simulated_gaps_are_imputed_from_the_training_split_and_reported_as_counts(hospital_dir, monkeypatch):
    from ml.common.datasets import load_local_dataset
    from ml.ehr import imputation

    fitted = []
    original = imputation.EHRImputer.fit
    monkeypatch.setattr(imputation.EHRImputer, "fit", lambda self, X: (fitted.append(np.array(X)), original(self, X))[1])

    class GapsTransport(RecordingTransport):
        def join_round(self, round_id, hospital_id, data_summary):
            info = super().join_round(round_id, hospital_id, data_summary)
            info["training"]["missingness"] = {"mcar_rate": 0.1, "seed": 0}
            return info

    transport = GapsTransport("ehr")
    node = HospitalNode("hospital_a", hospital_dir, transport, "numpy-reference")
    info = node.join("r1")
    node.train_and_submit("r1", info)
    metrics = next(c for c in transport.calls if c[0] == "update")[3]
    report = metrics["missing_values"]
    assert set(report) == {"simulated_mcar_rate", "missing_train_values", "missing_val_values", "imputation"}
    assert report["simulated_mcar_rate"] == 0.1 and report["missing_train_values"] > 0
    assert report["imputation"] == {"method": "k-nearest neighbours", "k": 5, "fitted_on": "training split", "rows": 180}

    # Every fit saw exactly the training rows (with the simulated gaps), never a held-out row.
    train = load_local_dataset(hospital_dir, "ehr", "train").X
    assert fitted and all(f.shape == train.shape for f in fitted)
    observed = ~np.isnan(fitted[0])
    np.testing.assert_allclose(fitted[0][observed], train[observed], rtol=1e-6)

    node.evaluate_and_report("r1", info)
    assert all(f.shape == train.shape for f in fitted)


def test_node_token_is_only_sent_over_https_or_the_local_network(monkeypatch):
    from ml.training.http_transport import HttpTransport, InsecureServerError, check_server_url, is_local_address

    monkeypatch.delenv("MEDIFED_ALLOW_INSECURE_HTTP", raising=False)
    assert check_server_url("https://medifed.example.org/") == "https://medifed.example.org"
    for local in ("http://localhost:8000", "http://127.0.0.1:8000", "http://192.168.1.20:8000", "http://10.0.0.5",
                  "http://172.20.1.1", "http://coordinator-laptop:8000", "http://medifed.local", "http://[::1]:8000"):
        assert check_server_url(local)
    for public in ("http://medifed.example.org", "http://8.8.8.8:8000", "ftp://192.168.1.2", "medifed.example.org"):
        with pytest.raises(InsecureServerError):
            check_server_url(public)
    with pytest.raises(InsecureServerError):
        HttpTransport("http://medifed.example.org", "token")
    monkeypatch.setenv("MEDIFED_ALLOW_INSECURE_HTTP", "1")
    assert check_server_url("http://medifed.example.org")
    assert is_local_address("hospital-pc") and not is_local_address("example.com")


def test_xray_is_scored_with_local_batchnorm_statistics_that_are_never_sent(tmp_path):
    """The X-ray model is scored with BatchNorm statistics refreshed on this hospital's training images. Those stay
    here: the node sends only the evaluation's counts, and the model it keeps is the one it downloaded."""
    pytest.importorskip("torch")
    from ml.registry import get_adapter
    from ml.training.local_trainer import load_training_splits

    generate_hospital_data(tmp_path, SIMULATED_HOSPITALS[0], seed=1, scale=0.2, modalities=["xray"])
    data_dir = tmp_path / "hospital_a"
    adapter = get_adapter("xray", "pytorch")
    transport = RecordingTransport("xray")
    transport.global_weights = adapter.init_weights(0)
    node = HospitalNode("hospital_a", data_dir, transport, "pytorch")
    node.keep_result_model = True
    info = node.join("r1")
    node.evaluate_and_report("r1", info)

    sent = [call for call in transport.calls if call[0] not in ("join", "fetch")]
    assert [call[0] for call in sent] == ["evaluation"]  # no weights leave during evaluation
    _, evaluation, explanation = sent[0]
    assert set(evaluation) == {"confusion", "loss_sum", "num_samples"} and explanation is None
    kept = weights_from_bytes(node.last_result_model)  # what the agent saves as the global model
    assert all(np.array_equal(kept[key], transport.global_weights[key]) for key in transport.global_weights)

    train, validation, _ = load_training_splits(data_dir, "xray")
    refreshed = adapter.refresh_batchnorm(transport.global_weights, train.X)
    assert evaluation["loss_sum"] == pytest.approx(adapter.evaluate(refreshed, validation).loss_sum, rel=1e-5)
    stored = adapter.evaluate(transport.global_weights, validation).loss_sum
    assert evaluation["loss_sum"] != pytest.approx(stored, rel=1e-3)


def _put_a_name_in_the_age_column(hospital_dir, target):
    """A copy of the hospital's EHR files with a (made-up) patient name typed into the first row's age."""
    import shutil

    shutil.copytree(hospital_dir / "ehr", target / "ehr")
    path = target / "ehr" / "train.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    position = lines[0].split(",").index("age")
    cells = lines[1].split(",")
    cells[position] = "Ramesh Kumar"
    lines[1] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def test_a_failure_report_never_carries_a_value_from_the_records(hospital_dir, tmp_path):
    folder = _put_a_name_in_the_age_column(hospital_dir, tmp_path)
    transport = RecordingTransport("ehr")
    with pytest.raises(ValueError):
        HospitalNode("hospital_a", folder, transport, "numpy-reference").run_round("r1")
    kind, _stage, message = transport.calls[-1]
    assert kind == "failure" and "Ramesh" not in message


def test_a_failure_report_never_carries_a_folder_name(tmp_path):
    transport = RecordingTransport("ehr")
    with pytest.raises(FileNotFoundError):
        HospitalNode("hospital_x", tmp_path / "Dr Ramesh patients", transport, "numpy-reference").run_round("r1")
    assert "Ramesh" not in transport.calls[-1][2]


def test_the_data_check_names_the_column_but_not_the_value_or_folder(hospital_dir, tmp_path):
    from ml.common.data_check import check_modality

    folder = _put_a_name_in_the_age_column(hospital_dir, tmp_path / "Dr Ramesh patients")
    problems = " ".join(check_modality(folder, "ehr")["problems"])
    assert "age" in problems and "Ramesh" not in problems


def test_the_data_check_counts_wrong_outcomes_without_repeating_them(hospital_dir, tmp_path):
    import shutil

    from ml.common.data_check import check_modality
    from ml.common.tabular import tabular_schema

    shutil.copytree(hospital_dir / "ehr", tmp_path / "ehr")
    path = tmp_path / "ehr" / "train.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    cells = lines[1].split(",")
    cells[lines[0].split(",").index(tabular_schema("ehr").label_column)] = "9812345678"
    lines[1] = ",".join(cells)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    problems = " ".join(check_modality(tmp_path, "ehr")["problems"])
    assert "1 record(s)" in problems and "9812345678" not in problems


@pytest.mark.parametrize("mechanism", ["dp-sgd", "update"])
def test_the_coordinator_cannot_rebuild_the_privacy_noise(hospital_dir, tmp_path, mechanism):
    """The coordinator picks the round's seed. If the noise came from it, the coordinator could compute the same noise
    and take it off again, so in a private round two runs with the same seed must send different updates."""
    dp = {"enabled": True, "clip_norm": 1.0, "noise_multiplier": 1.0, "delta": 1e-5, "mechanism": mechanism,
          "max_epsilon": 100.0}

    def update(settings, run, reproducible=False):
        transport = RecordingTransport("ehr", settings)
        node = HospitalNode("hospital_a", hospital_dir, transport, "numpy-reference")
        node.privacy_dir = tmp_path / f"{mechanism}-{run}"
        node.reproducible_noise = reproducible
        node.train_and_submit("r1", node.join("r1"))
        return next(c[1] for c in transport.calls if c[0] == "update")

    assert update(dp, "a") != update(dp, "b")
    assert update(None, "c") == update(None, "d")  # without DP a round can still be repeated exactly
    assert update(dp, "e", True) == update(dp, "f", True)  # and the experiments can ask for repeatable noise
