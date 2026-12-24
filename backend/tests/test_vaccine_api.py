"""Vaccine planning API: the plan from the stored forecast, filters, settings (administrators) and roles."""

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from analytics.forecasting.live_ensemble import LiveEnsembleConfig
from app.main import create_app
from backend_test_helpers import login

#: Small ensemble members so a forecast run takes seconds in tests (as in test_officer.py).
FAST = LiveEnsembleConfig(members=("naive", "seasonal_naive", "arima_least_squares"))


@pytest.fixture
def app_client(settings):
    with TestClient(create_app(settings)) as client:
        client.app.state.ctx.ensemble.config = FAST
        yield client


def test_plan_before_the_forecast_is_ready_says_so(app_client):
    admin = login(app_client, "admin@fl-healthcare.demo")
    plan = app_client.get("/api/vaccine/plan", headers=admin).json()
    assert plan["available"] is False and "still being computed" in plan["reason"]
    assert plan["settings"]["is_default"] is True and plan["settings"]["coverage_target"] == 0.8


def test_plan_follows_the_formula_and_ranks_by_priority(app_client):
    app_client.app.state.ctx.ensemble.run()
    coordinator = login(app_client, "coordinator@fl-healthcare.demo")
    plan = app_client.get("/api/vaccine/plan", params={"weeks": 4}, headers=coordinator).json()
    assert plan["available"] is True and plan["weeks"] == 4
    assert plan["items"], "every region and disease with a forecast is planned"
    s = plan["settings"]
    first_week = (date.fromisoformat(plan["forecast"]["data_through"][:10]) + timedelta(days=7)).isoformat()
    for item in plan["items"]:
        assert len(item["weeks"]) == 4
        # Each week is dated, starting the week after the last observed one (regression: it was always null).
        assert item["weeks"][0]["week_start"] == first_week
        assert [w["week_start"] for w in item["weeks"]] == sorted({w["week_start"] for w in item["weeks"]})
        expected = item["forecasted_cases"] * item["case_to_susceptible"] * s["coverage_target"] * s["doses_per_person"] * s["wastage_factor"]
        assert item["doses_needed"] == pytest.approx(max(expected, 0), rel=1e-3, abs=0.05) or item["forecasted_cases"] < 0
        assert item["total_requirement"] == pytest.approx(item["doses_needed"] * (1 + s["buffer_stock_weeks"] / 4), rel=1e-3, abs=0.05)
        assert 0 <= item["priority_score"] <= 100
    scores = [i["priority_score"] for i in plan["items"]]
    assert scores == sorted(scores, reverse=True)
    assert plan["highest_priority"]["rank"] == 1
    assert plan["totals"]["total_requirement"] == pytest.approx(sum(i["total_requirement"] for i in plan["items"]), abs=0.5)
    assert plan["data_status"]["simulated"] is True and plan["label"] == "Planning estimate"
    # The parameters keep who set them (regression: the plan's numbers used to replace them).
    assert plan["settings"]["is_default"] is True and plan["settings"]["updated_by"] is None
    assert plan["settings"]["label"] == "Assumed values, replace with local figures"


def test_filters_by_disease_region_and_weeks(app_client):
    app_client.app.state.ctx.ensemble.run()
    admin = login(app_client, "admin@fl-healthcare.demo")
    plan = app_client.get("/api/vaccine/plan", params={"disease": "dengue", "region": "R01", "weeks": 8}, headers=admin).json()
    assert {i["disease"] for i in plan["items"]} <= {"dengue"} and {i["region_id"] for i in plan["items"]} <= {"R01"}
    assert all(len(i["weeks"]) <= 8 for i in plan["items"])
    assert app_client.get("/api/vaccine/plan", params={"disease": "measles"}, headers=admin).status_code == 404
    assert app_client.get("/api/vaccine/plan", params={"region": "Atlantis"}, headers=admin).status_code == 404
    assert app_client.get("/api/vaccine/plan", params={"weeks": 13}, headers=admin).status_code == 422


def test_settings_change_the_plan_and_are_audited(app_client):
    app_client.app.state.ctx.ensemble.run()
    admin = login(app_client, "admin@fl-healthcare.demo")
    before = app_client.get("/api/vaccine/plan", headers=admin).json()["totals"]["doses_needed"]
    saved = app_client.post("/api/vaccine/settings", json={"doses_per_person": 1, "case_to_susceptible": {"dengue": 2}},
                            headers=admin).json()
    assert saved["doses_per_person"] == 1 and saved["case_to_susceptible"]["dengue"] == 2 and saved["is_default"] is False
    assert saved["coverage_target"] == 0.8  # fields left out keep their value
    replanned = app_client.get("/api/vaccine/plan", headers=admin).json()
    after = replanned["totals"]["doses_needed"]
    assert replanned["settings"]["updated_by"] == "admin@fl-healthcare.demo" and replanned["settings"]["is_default"] is False
    assert after < before
    audit = app_client.get("/api/audit", params={"action": "VACCINE_SETTINGS_CHANGED"}, headers=admin).json()
    rows = audit["items"] if isinstance(audit, dict) else audit
    assert any(r["action"] == "VACCINE_SETTINGS_CHANGED" for r in rows)
    bad = app_client.post("/api/vaccine/settings", json={"coverage_target": 1.5}, headers=admin)
    assert bad.status_code == 422


def test_a_new_forecast_updates_the_plan(app_client):
    ctx = app_client.app.state.ctx
    ctx.ensemble.run()
    admin = login(app_client, "admin@fl-healthcare.demo")
    first = app_client.get("/api/vaccine/plan", headers=admin).json()
    # A new forecast run (here: the stored run's predictions doubled) is used at once.
    run = ctx.ensemble.latest()
    doubled = {k: [{**p, "predicted": 2 * p["predicted"]} for p in v] for k, v in run["forecasts"].items()}
    payload = {k: v for k, v in run.items() if k not in ("run_id", "computed_at")}
    ctx.db.update("ensemble_runs", {"payload": {**payload, "forecasts": doubled}}, {"id": run["run_id"]})
    second = app_client.get("/api/vaccine/plan", headers=admin).json()
    positive = [i for i in first["items"] if i["forecasted_cases"] > 0]
    assert positive
    assert second["totals"]["doses_needed"] > first["totals"]["doses_needed"]


def test_only_administrators_and_coordinators_see_the_plan(app_client):
    for email in ("viewer@fl-healthcare.demo", "officer_north@fl-healthcare.demo", "manager_a@fl-healthcare.demo"):
        headers = login(app_client, email)
        assert app_client.get("/api/vaccine/plan", headers=headers).status_code == 403
    coordinator = login(app_client, "coordinator@fl-healthcare.demo")
    assert app_client.post("/api/vaccine/settings", json={"coverage_target": 0.7}, headers=coordinator).status_code == 403
