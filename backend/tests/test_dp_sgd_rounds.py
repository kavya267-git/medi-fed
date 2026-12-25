"""DP-SGD in federated rounds: each hospital trains with per-record clipping and noise, tracks its own budget and
refuses rounds once its max_epsilon would be exceeded; the coordinator does not invite a hospital that would."""

import pytest

from analytics.privacy.dp import DPConfig
from app.federated import coordinator as rounds
from app.utils.errors import ConflictError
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


def _spent(ctx):
    return {b["hospital_id"]: b["epsilon_spent"] for b in ctx.privacy.budget()["budgets"]}


def _audit(ctx, action):
    return ctx.db.fetch_all("SELECT * FROM audit_logs WHERE action = :a ORDER BY id", {"a": action})


def test_a_round_that_would_exceed_every_budget_is_refused_before_anyone_trains(ctx):
    first = run_round(ctx, "ehr", dp=_dp())
    spent = _spent(ctx)
    assert first["status"] == rounds.COMPLETED and len(spent) == 4 and min(spent.values()) > 0
    rounds_before = len(ctx.db.fetch_all("SELECT id FROM fl_rounds"))
    # A cap just above the smallest spending: one more round would take every hospital past it.
    with pytest.raises(ConflictError, match="not invited because this round would take them past their privacy budget"):
        ctx.coordinator.start_round("ehr", ctx.hospitals.list_raw(), "tester", dp=_dp(max_epsilon=min(spent.values()) * 1.01))
    # No round was created, so no hospital trained or spent anything on it.
    assert len(ctx.db.fetch_all("SELECT id FROM fl_rounds")) == rounds_before
    assert _spent(ctx) == pytest.approx(spent)
    refused = _audit(ctx, "FL_ROUND_REFUSED_PRIVACY_BUDGET")
    assert len(refused) == 1
    not_invited = refused[0]["details"]["not_invited"]
    assert {p["hospital_id"] for p in not_invited} == set(spent)
    assert all(p["epsilon_after"] > p["max_epsilon"] for p in not_invited)


def test_a_hospital_that_would_exceed_its_budget_is_not_invited_and_the_others_train(ctx):
    from app.federated import privacy_budget
    from ml.common.types import TrainConfig

    run_round(ctx, "ehr", dp=_dp())
    spent = _spent(ctx)
    training = TrainConfig(local_epochs=2, batch_size=32)
    after = {
        h["id"]: privacy_budget.projection(ctx.db, h, "ehr", training, _dp(max_epsilon=1e6))["epsilon_after"]
        for h in ctx.hospitals.list_raw()
    }
    highest, second = sorted(after.values(), reverse=True)[:2]
    assert highest > second  # the hospitals differ in size, so in what a round costs them
    top = max(after, key=after.get)
    finished = run_round(ctx, "ehr", dp=_dp(max_epsilon=(highest + second) / 2))
    assert finished["status"] == rounds.COMPLETED
    assert [p["hospital_id"] for p in finished["config"]["privacy_not_invited"]] == [top]
    assert "this round would bring it to" in finished["config"]["privacy_not_invited"][0]["reason"]
    assert top not in {p["hospital_id"] for p in ctx.coordinator.participants(finished["id"])}
    events = _audit(ctx, "HOSPITAL_NOT_INVITED_PRIVACY_BUDGET")
    assert [(e["hospital_id"], e["round_id"]) for e in events] == [(top, finished["id"])]
    now = _spent(ctx)
    assert now[top] == pytest.approx(spent[top])  # not invited, so nothing spent
    for hospital_id in set(spent) - {top}:
        # The coordinator's projection is the hospital's own figure: the same accountant code on the same state.
        assert now[hospital_id] == pytest.approx(after[hospital_id], abs=1e-3)


def test_hospitals_still_decline_when_the_coordinator_cannot_tell(ctx):
    """An older agent reports epsilon only. The coordinator then leaves out only hospitals already at the cap, and
    each hospital's own check stops the rest."""
    run_round(ctx, "ehr", dp=_dp())
    spent = _spent(ctx)
    for update in ctx.db.fetch_all("SELECT id, dp_report FROM model_updates"):
        report = {k: v for k, v in (update["dp_report"] or {}).items() if k != "rdp"}
        ctx.db.update("model_updates", {"dp_report": report}, {"id": update["id"]})
    for hospital in ctx.db.fetch_all("SELECT id, data_summary FROM hospitals"):
        summary = hospital["data_summary"] or {}
        for entry in summary.values():
            (entry.get("privacy") or {}).pop("rdp", None)
        ctx.db.update("hospitals", {"data_summary": summary}, {"id": hospital["id"]})
    cap = max(spent.values()) * 1.01
    refused = run_round(ctx, "ehr", dp=_dp(max_epsilon=cap), min_participants=1)
    assert refused["config"]["privacy_not_invited"] == []
    top = max(spent, key=spent.get)
    declined = {p["hospital_id"]: p for p in ctx.coordinator.participants(refused["id"]) if p.get("error")}
    assert "declined: privacy budget exhausted for EHR" in declined[top]["error"]
    assert all(epsilon <= cap for epsilon in _spent(ctx).values())


def test_the_budget_shown_is_the_hospitals_own_after_a_coordinator_reset(settings, tmp_path):
    """The accountant lives at the hospital. A fresh coordinator database must still show what it has spent, and
    must not start a round the hospitals would all have to decline."""
    from app.services.context import bootstrap, build_context

    def fresh(name):
        ctx = build_context(settings.model_copy(update={
            "database_url": f"sqlite:///{(tmp_path / name).as_posix()}", "model_storage_path": tmp_path / f"m-{name}"}))
        bootstrap(ctx)
        return ctx

    first = fresh("one.db")
    run_round(first, "ehr", dp=_dp(), local_epochs=1)
    spent = _spent(first)
    assert len(spent) == 4
    second = fresh("two.db")  # same hospital folders, empty coordinator records
    shown = {b["hospital_id"]: b for b in second.privacy.budget()["budgets"]}
    assert set(shown) == set(spent)
    for hospital_id, entry in shown.items():
        assert entry["epsilon_spent"] == pytest.approx(spent[hospital_id]) and entry["source"] == "hospital accountant"
    with pytest.raises(ConflictError, match="privacy budget"):
        second.coordinator.start_round(
            "ehr", second.hospitals.list_raw(), "tester", local_epochs=1, dp=_dp(max_epsilon=min(spent.values()) * 1.01)
        )
    assert _spent(second) == pytest.approx(spent)


def test_the_hospitals_rdp_is_kept_for_the_check_but_not_shown(client, admin):
    from app.services.views import sanitize_data_summary

    rdp = [0.01 * k for k in range(1, 256)]
    base = {"source": "simulated", "train_samples": 100, "val_samples": 20}
    privacy = {"epsilon_spent": 1.5, "delta": 1e-5, "rounds_with_dp": 2}
    kept = sanitize_data_summary({"ehr": {**base, "privacy": {**privacy, "rdp": rdp, "own_max_epsilon": 5}}})
    assert kept["ehr"]["privacy"]["rdp"] == rdp and kept["ehr"]["privacy"]["own_max_epsilon"] == 5.0
    for bad in (rdp[:-1], [-1.0] + rdp[1:], [float("nan")] + rdp[1:], "0.1,0.2"):
        clean = sanitize_data_summary({"ehr": {**base, "privacy": {**privacy, "rdp": bad, "own_max_epsilon": True}}})
        assert clean["ehr"]["privacy"] == privacy  # the three numbers stay; the bad parts are dropped
    for hospital in client.get("/api/hospitals", headers=admin).json():
        for entry in hospital["data_summary"].values():
            assert "rdp" not in (entry.get("privacy") or {})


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
