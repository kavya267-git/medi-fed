"""DP-SGD in federated rounds: each hospital trains with per-record clipping and noise, tracks its own budget and
refuses rounds once its max_epsilon would be exceeded."""

import pytest

from analytics.privacy.dp import DPConfig
from app.federated import coordinator as rounds
from backend_test_helpers import login, run_round

DP_SGD = "DP-SGD (RDP accountant)"


def _dp(**overrides):
    return DPConfig(enabled=True, clip_norm=1.0, noise_multiplier=1.1, **overrides)


def _pooled_loss(ctx, modality, weights):
    """Loss of a model on all four hospitals' held-out records (what the round's global loss measures)."""
    from ml.training.local_trainer import evaluate_on_local_data

    total, n = 0.0, 0
    for hospital_id in ("hospital_a", "hospital_b", "hospital_c", "hospital_d"):
        result = evaluate_on_local_data(ctx.settings.hospital_data_root / hospital_id, modality, weights)
        total, n = total + result.loss_sum, n + result.num_samples
    return total / n


def test_three_dp_rounds_converge_and_the_budget_is_tracked(ctx):
    start = _pooled_loss(ctx, "ehr", ctx.registry.load_weights("ehr", 0))
    # One local epoch per round keeps even the smallest hospital under its cap for three rounds.
    finished = [run_round(ctx, "ehr", dp=_dp(), local_epochs=1) for _ in range(3)]
    assert all(f["status"] == rounds.COMPLETED for f in finished)
    assert all(p["status"] == rounds.P_EVALUATED for p in ctx.coordinator.participants(finished[-1]["id"]))
    # The model still learns under DP-SGD: after three rounds the global loss is below the starting model's
    # (about 0.476 -> 0.448 here; one round without DP reaches about 0.442, so the noise costs accuracy).
    assert finished[-1]["global_metrics"]["loss"] < start

    epsilons = {}
    for k, f in enumerate(finished, start=1):
        for update in ctx.coordinator.updates(f["id"]):
            report = update["dp_report"]
            assert report["mechanism"] == DP_SGD and report["enabled"] is True
            assert report["noise_std"] == pytest.approx(1.1) and 0 < report["sampling_rate"] < 1
            assert report["rounds_with_dp"] == k and report["delta"] == 1e-5
            assert "update_norm" not in report  # only the privacy figures leave the hospital
            epsilons.setdefault(update["hospital_id"], []).append(report["epsilon_spent"])
    assert len(epsilons) == 4
    for spent in epsilons.values():
        assert spent[0] > 0 and spent[0] < spent[1] < spent[2] < 10  # composition across rounds, under the cap

    budget = ctx.privacy.budget("hospital_a")
    entry = budget["budgets"][0]
    assert entry["modality"] == "ehr" and entry["rounds_with_dp"] == 3
    assert entry["epsilon_spent"] == pytest.approx(epsilons["hospital_a"][-1])
    assert entry["used_share"] == pytest.approx(entry["epsilon_spent"] / 10, abs=1e-4) and not entry["exhausted"]
    # The round page shows each hospital's spending from its training metrics.
    participant = next(p for p in ctx.coordinator.participants(finished[-1]["id"]) if p["hospital_id"] == "hospital_a")
    assert participant["local_metrics"]["privacy"]["epsilon_spent"] == pytest.approx(entry["epsilon_spent"])


def test_hospitals_refuse_rounds_once_the_budget_would_be_exceeded(ctx):
    first = run_round(ctx, "ehr", dp=_dp())
    spent = ctx.privacy.budget("hospital_a")["budgets"][0]["epsilon_spent"]
    assert first["status"] == rounds.COMPLETED and spent > 0
    # A cap just above what has been spent: one more round would go past it, so every hospital declines.
    refused = run_round(ctx, "ehr", dp=_dp(max_epsilon=spent * 1.01))
    assert refused["status"] == rounds.FAILED
    # The first refusal leaves too few hospitals, so the round ends; every hospital that reported gave the reason.
    reported = [p for p in ctx.coordinator.participants(refused["id"]) if p.get("error")]
    assert reported and all(p["status"] == rounds.P_FAILED for p in reported)
    assert all("declined: privacy budget exhausted for EHR" in p["error"] for p in reported)
    assert not ctx.coordinator.updates(refused["id"])
    # Nothing was trained or sent, so nothing more was spent.
    assert ctx.privacy.budget("hospital_a")["budgets"][0]["epsilon_spent"] == pytest.approx(spent)
    # The dashboard says so: a hospital that refused cannot take part any more, though it is below the cap.
    for entry in ctx.privacy.budget()["budgets"]:
        if (entry["hospital_id"], "ehr") in {(p["hospital_id"], "ehr") for p in reported}:
            assert entry["refused_last_round"] is True and entry["exhausted"] is True


def test_the_budget_shown_is_the_hospitals_own_after_a_coordinator_reset(settings, tmp_path):
    """The accountant lives at the hospital. A fresh coordinator database must still show what it has spent."""
    from app.services.context import bootstrap, build_context

    def fresh(name):
        ctx = build_context(settings.model_copy(update={
            "database_url": f"sqlite:///{(tmp_path / name).as_posix()}", "model_storage_path": tmp_path / f"m-{name}"}))
        bootstrap(ctx)
        return ctx

    first = fresh("one.db")
    run_round(first, "ehr", dp=_dp(), local_epochs=1)
    spent = {b["hospital_id"]: b["epsilon_spent"] for b in first.privacy.budget()["budgets"]}
    assert len(spent) == 4
    second = fresh("two.db")  # same hospital folders, empty coordinator records
    assert second.privacy.budget()["budgets"] == []
    run_round(second, "ehr", dp=_dp(max_epsilon=min(spent.values()) * 1.01), local_epochs=1)  # every hospital declines
    shown = {b["hospital_id"]: b for b in second.privacy.budget()["budgets"]}
    assert set(shown) == set(spent)
    for hospital_id, entry in shown.items():
        assert entry["epsilon_spent"] == pytest.approx(spent[hospital_id]) and entry["source"] == "hospital accountant"


def test_privacy_budget_api_is_scoped(client, admin):
    coordinator = login(client, "coordinator@fl-healthcare.demo")
    started = client.post(
        "/api/federated/rounds/start",
        json={"modality": "ehr", "differential_privacy": {"enabled": True, "clip_norm": 1.0, "noise_multiplier": 1.1}},
        headers=coordinator,
    ).json()
    from backend_test_helpers import wait_for_round

    assert wait_for_round(client, coordinator, started["id"])["status"] == "COMPLETED"
    everyone = client.get("/api/privacy/budget", headers=admin).json()
    assert {b["hospital_id"] for b in everyone["budgets"]} == {"hospital_a", "hospital_b", "hospital_c", "hospital_d"}
    one = client.get("/api/privacy/budget", params={"hospital_id": "hospital_b"}, headers=admin).json()
    assert [b["hospital_id"] for b in one["budgets"]] == ["hospital_b"]
    operator = login(client, "hospital_a@fl-healthcare.demo")
    own = client.get("/api/privacy/budget", headers=operator).json()
    assert [b["hospital_id"] for b in own["budgets"]] == ["hospital_a"]
    assert client.get("/api/privacy/budget", params={"hospital_id": "hospital_b"}, headers=operator).status_code == 403
