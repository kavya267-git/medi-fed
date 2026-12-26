"""The experiment harness: partitions, the three methods and the outputs, on a tiny simulated setting."""

import csv
import math

import numpy as np
import pytest

pytest.importorskip("torch")

from experiments import harness  # noqa: E402


@pytest.fixture()
def tiny(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(harness, "WORK_DIR", tmp_path / "work")
    config = harness.deep_merge(
        harness.DEFAULTS,
        {
            "name": "tiny",
            "dataset": {"modality": "ecg", "source": "simulated", "scale": 0.2},
            "partition": {"scheme": "dirichlet", "alpha": 1.0},
            "training": {"rounds": 2, "local_epochs": 1},
            "seeds": [0],
            "target_f1": 0.5,
            "variants": [
                {"label": "plain"},
                {"label": "dp", "dp": {"enabled": True, "noise_multiplier": 1.0}, "methods": ["fedavg"]},
            ],
        },
    )
    return config


def test_dirichlet_partition_keeps_every_record_once(tiny, tmp_path):
    partition = harness.build_partition(tiny, 0, tmp_path / "p")
    _, y = harness._pooled_records(tiny["dataset"], 0, tmp_path)
    assert not partition.excluded and len(partition.hospitals) == 4
    assert sum(s["train"] + s["val"] for s in partition.sizes.values()) == len(y)
    per_class = np.sum([np.add(s["train_labels"], s["val_labels"]) for s in partition.sizes.values()], axis=0)
    assert per_class.tolist() == np.bincount(y, minlength=4).tolist()


def test_alpha_infinity_means_an_even_split():
    assert harness._alpha("inf") is None and harness._alpha(float("inf")) is None
    assert harness._alpha(0.1) == 0.1


def test_run_writes_one_row_per_round_and_resumes(tiny):
    out = harness.run_experiment(tiny, log=lambda _: None)
    with (out / "rounds.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    runs = {(r["variant"], r["method"]) for r in rows}
    assert runs == {("plain", "local"), ("plain", "fedavg"), ("plain", "centralised"), ("dp", "fedavg")}
    assert len(rows) == 4 * 2
    fed = [r for r in rows if r["variant"] == "plain" and r["method"] == "fedavg"]
    assert float(fed[0]["upload_bytes_per_hospital"]) > 0 and math.isinf(float(fed[0]["epsilon"]))
    dp = [r for r in rows if r["variant"] == "dp"]
    assert 0 < float(dp[-1]["epsilon"]) < math.inf and float(dp[-1]["epsilon"]) > float(dp[0]["epsilon"])
    for row in rows:
        assert 0.0 <= float(row["macro_f1"]) <= 1.0
        assert {"recall_N", "recall_S", "recall_V", "recall_F"} <= set(row)

    # A second call finds every run done and changes nothing.
    harness.run_experiment(tiny, log=lambda _: None)
    with (out / "rounds.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == len(rows)


def test_metric_row_reports_positive_class_for_binary_tasks():
    row = harness.metric_row(np.array([[8, 2], [3, 7]]), "ehr", loss_sum=10.0, n=20)
    assert row["recall_pos"] == pytest.approx(0.7) and row["recall_neg"] == pytest.approx(0.8)
    assert row["f1_pos"] == pytest.approx(2 * 0.7 * 0.7778 / (0.7 + 0.7778), rel=1e-3)
    assert row["macro_f1"] == pytest.approx((row["f1_pos"] + 2 * 0.8 * 0.7273 / (0.8 + 0.7273)) / 2, rel=1e-3)


def test_diagnostic_clip_scales_trainable_weights_and_handles_bn_statistics():
    base = {"w": np.zeros(4, np.float32), "bn.running_mean": np.zeros(2, np.float32),
            "bn.num_batches_tracked": np.array(3, np.int64)}
    local = {"w": np.full(4, 3.0, np.float32), "bn.running_mean": np.ones(2, np.float32),
             "bn.num_batches_tracked": np.array(9, np.int64)}  # update norm 6
    sent, clipped = harness.diagnostic_clip(base, local, 1.0, "local")
    assert clipped and math.isclose(float(np.linalg.norm(sent["w"])), 1.0, rel_tol=1e-6)
    assert np.array_equal(sent["bn.running_mean"], local["bn.running_mean"])
    held, _ = harness.diagnostic_clip(base, local, 1.0, "global")
    assert np.array_equal(held["w"], sent["w"])
    assert np.array_equal(held["bn.running_mean"], base["bn.running_mean"])
    assert int(held["bn.num_batches_tracked"]) == 3
    unclipped, was = harness.diagnostic_clip(base, local, 10.0, "local")
    assert not was and np.array_equal(unclipped["w"], local["w"])


def test_metric_row_reports_predicted_class_shares():
    confusion = np.array([[5, 1, 0, 0], [0, 0, 2, 0], [0, 0, 2, 0], [0, 0, 0, 0]])  # rows true, columns predicted
    row = harness.metric_row(confusion, "ecg", 0.0, 10)
    assert [row[f"predicted_{c}"] for c in "NSVF"] == [0.5, 0.1, 0.4, 0.0]


def test_a_config_trains_the_ecg_model_it_names(monkeypatch):
    from types import SimpleNamespace

    seen = []
    monkeypatch.setitem(harness.RUNNERS, "fedavg", lambda s, p, seed: seen.append(harness.get_adapter("ecg").architecture))
    ecg = SimpleNamespace(modality="ecg")
    for architecture in ("CNN-BiLSTM", "CNN-BiLSTM+RR"):
        harness.run_method("fedavg", {"model": {"architecture": architecture}}, ecg, 0)
    assert seen == ["CNN-BiLSTM", "CNN-BiLSTM+RR"]
    with pytest.raises(ValueError):
        harness.run_method("fedavg", {"model": {"architecture": "ResNet"}}, ecg, 0)


def test_every_ecg_config_names_its_model():
    """The platform's ECG model changed once (to CNN-BiLSTM+RR); configs must not follow such a change silently."""
    import yaml

    configs = sorted((harness.ROOT / "experiments" / "configs").glob("*.yaml"))
    ecg = {p.stem: yaml.safe_load(p.read_text(encoding="utf-8")) for p in configs}
    ecg = {name: c for name, c in ecg.items() if (c.get("dataset") or {}).get("modality") == "ecg"}
    with_rr = {"mitdb_patientwise_rr", "mitdb_patientwise_rr_clipped"}
    assert len(ecg) >= 13
    assert {name: (c.get("model") or {}).get("architecture") for name, c in ecg.items()} == {
        name: "CNN-BiLSTM+RR" if name in with_rr else "CNN-BiLSTM" for name in ecg
    }


def test_rr_inputs_stay_raw_only_where_the_config_says_so(monkeypatch):
    """1f was run before RR inputs were clipped to RR_RANGE; its config says so, and only then are they left raw."""
    from types import SimpleNamespace

    import yaml

    from ml.ecg import preprocess

    beats = np.random.default_rng(0).normal(size=(3, preprocess.ECG_BEAT_LENGTH))
    rows = np.concatenate([beats, [[0.1, 5.0, 1.0]] * 3], axis=1).astype(np.float32)
    seen = []
    monkeypatch.setitem(
        harness.RUNNERS, "fedavg", lambda s, p, seed: seen.append(preprocess.prepare_ecg_input(rows)[0, -3:].tolist())
    )
    path = harness.ROOT / "experiments" / "configs" / "mitdb_patientwise_rr.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    ecg = SimpleNamespace(modality="ecg")
    clipped = yaml.safe_load((path.parent / "mitdb_patientwise_rr_clipped.yaml").read_text(encoding="utf-8"))
    harness.run_method("fedavg", {"dataset": config["dataset"], "model": config["model"]}, ecg, 0)
    harness.run_method("fedavg", {"dataset": {"modality": "ecg"}, "model": config["model"]}, ecg, 0)
    harness.run_method("fedavg", {"dataset": clipped["dataset"], "model": clipped["model"]}, ecg, 0)
    assert seen == [pytest.approx([0.1, 5.0, 1.0]), pytest.approx([0.2, 4.0, 1.0]), pytest.approx([0.2, 4.0, 1.0])]
    assert preprocess.RR_RANGE == (0.2, 4.0)


def test_rr_features_are_relative_to_the_record_mean():
    from experiments.mitdb import rr_features

    samples = np.array([0, 100, 200, 260, 400, 500])  # beat 3 is early (60), then a long pause (140)
    rr = rr_features(samples)
    mean = 100.0
    assert rr.shape == (6, 3)
    assert np.allclose(rr[3, :2], [60 / mean, 140 / mean])
    assert np.allclose(rr[0, 0], rr[0, 1]) and np.allclose(rr[-1, 1], rr[-1, 0])  # edges borrow the other side
    assert np.allclose(rr[:, 2], 1.0)  # with fewer than 10 intervals, every local window is the whole record


def test_configs_with_their_own_entry_point_are_refused():
    from pathlib import Path

    configs = Path(harness.__file__).parent / "configs"
    with pytest.raises(ValueError, match="python -m experiments.forecasting"):
        harness.load_config(configs / "surveillance_forecasting.yaml")
    with pytest.raises(ValueError, match="python -m experiments.pima"):
        harness.load_config(configs / "pima_ehr_baselines.yaml")


@pytest.mark.parametrize("modality", ["ehr", "diabetes"])
def test_dp_sgd_rounds_report_each_hospitals_own_epsilon(modality, tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(harness, "WORK_DIR", tmp_path / "work")
    dp_sgd = {
        "enabled": True,
        "mechanism": "dp-sgd",
        "clip_norm": 1.0,
        "noise_multiplier": 1.1,
        "delta": 1e-5,
        "max_epsilon": 1e6,
    }
    config = harness.deep_merge(
        harness.DEFAULTS,
        {
            "name": f"tiny-dp-sgd-{modality}",
            "dataset": {"modality": modality, "source": "simulated", "scale": 0.2},
            "partition": {"scheme": "natural"},
            "training": {"rounds": 2, "local_epochs": 1},
            "methods": ["fedavg"],
            "seeds": [0],
            "variants": [{"label": "no DP"}, {"label": "DP-SGD", "dp": dp_sgd}],
        },
    )
    out = harness.run_experiment(config, log=lambda _: None)
    with (out / "rounds.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    plain = [r for r in rows if r["variant"] == "no DP"]
    private = [r for r in rows if r["variant"] == "DP-SGD"]
    assert len(plain) == len(private) == 2
    assert all(math.isinf(float(r["epsilon"])) and not r.get("epsilon_hospital_a") for r in plain)
    for row in private:
        per_hospital = [float(row[f"epsilon_{h}"]) for h in ("hospital_a", "hospital_b", "hospital_c", "hospital_d")]
        assert float(row["epsilon"]) == max(per_hospital) > 0  # the RDP accountants, not the update-level bound
        assert {"recall_neg", "recall_pos", "f1_pos"} <= set(row)
    assert float(private[1]["epsilon"]) > float(private[0]["epsilon"])
