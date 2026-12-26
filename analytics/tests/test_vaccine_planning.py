"""Vaccine requirement planning: the arithmetic, checked by hand."""

import pytest

from analytics.vaccine_planning import (
    VaccineSettings,
    build_plan,
    doses_for_cases,
    plan_series,
    priority_score,
    trend,
)


def points(*values, spread=0.0):
    return [{"predicted": v, "lower": v * (1 - spread), "upper": v * (1 + spread), "week_start": f"2026-W{40 + i}"}
            for i, v in enumerate(values)]


def test_doses_follow_the_formula():
    s = VaccineSettings(coverage_target=0.8, doses_per_person=2, wastage_factor=1.1, buffer_stock_weeks=2)
    d = doses_for_cases(100, ratio=10, settings=s)
    assert d["estimated_susceptible"] == 1000
    assert d["doses_needed"] == pytest.approx(1000 * 0.8 * 2 * 1.1)  # 1760


def test_buffer_and_total_over_the_horizon():
    s = VaccineSettings(buffer_stock_weeks=2)
    series = plan_series(points(100, 100, 100, 100), ratio=10, settings=s, weeks=4)
    assert series["doses_needed"] == pytest.approx(4 * 1760)
    assert series["buffer_stock"] == pytest.approx(4 * 1760 / 4 * 2)  # = 3520
    assert series["total_requirement"] == pytest.approx(4 * 1760 + 3520)
    # The weekly buffers add up to the horizon's buffer, and every week's total is doses + buffer.
    assert sum(w["buffer_stock"] for w in series["weeks"]) == pytest.approx(series["buffer_stock"])
    for w in series["weeks"]:
        assert w["total_requirement"] == pytest.approx(w["doses_needed"] + w["buffer_stock"])


def test_low_and_high_use_the_likely_range():
    series = plan_series(points(50, 70, spread=0.2), ratio=4, settings=VaccineSettings(), weeks=2)
    assert series["doses_needed_low"] < series["doses_needed"] < series["doses_needed_high"]


def test_negative_forecasts_count_as_zero():
    assert doses_for_cases(-3, 10, VaccineSettings())["doses_needed"] == 0


def test_only_the_requested_weeks_are_used():
    series = plan_series(points(10, 20, 30, 40, 50, 60), ratio=1, settings=VaccineSettings(), weeks=3)
    assert len(series["weeks"]) == 3 and series["forecasted_cases"] == 60


def test_trend_and_priority():
    assert trend([150, 150], [100, 100, 100, 100]) == pytest.approx(0.5)
    assert trend([80], [100, None, 100]) == pytest.approx(-0.2)
    assert trend([10], [None, None]) is None
    assert priority_score(None, None) == 0
    assert priority_score(4.0, 1.0) == 100
    assert priority_score(2.0, -0.5) == pytest.approx(30.0)  # falling forecast adds nothing
    assert priority_score(10.0, 3.0) == 100  # both parts are capped


def test_plan_ranks_by_priority_and_totals_across_regions():
    forecasts = {
        "dengue:KA-A": points(10, 10, 10, 10),
        "dengue:KA-B": points(50, 60, 70, 80),
        "influenza_like_illness:KA-A": points(100, 100, 100, 100),
    }
    observed = {"dengue:KA-A": [10, 10, 10, 10], "dengue:KA-B": [40, 40, 40, 40], "influenza_like_illness:KA-A": [100] * 4}
    zscores = {"dengue:KA-A": 0.5, "dengue:KA-B": 3.2, "influenza_like_illness:KA-A": None}
    plan = build_plan(forecasts, observed, zscores, VaccineSettings(), weeks=4,
                      region_names={"KA-A": "Alpha", "KA-B": "Beta"}, excluded={"dengue:KA-C": "too few weeks"})
    ranks = [(i["disease"], i["region_id"]) for i in plan["items"]]
    assert ranks[0] == ("dengue", "KA-B")  # highest z and a rising forecast
    assert [i["rank"] for i in plan["items"]] == [1, 2, 3]
    assert plan["highest_priority"]["region_name"] == "Beta"
    assert plan["totals"]["total_requirement"] == pytest.approx(sum(i["total_requirement"] for i in plan["items"]))
    alpha = next(r for r in plan["regions"] if r["region_id"] == "KA-A")
    assert set(alpha["by_disease"]) == {"dengue", "influenza_like_illness"}
    assert plan["missing"] == [{"disease": "dengue", "disease_label": "dengue", "region_id": "KA-C", "region_name": "KA-C",
                                "reason": "too few weeks"}]


def test_settings_are_validated_and_round_trip():
    with pytest.raises(ValueError, match="coverage_target"):
        VaccineSettings(coverage_target=1.5).validate()
    with pytest.raises(ValueError, match="wastage_factor"):
        VaccineSettings(wastage_factor=0.5).validate()
    s = VaccineSettings.from_dict({"coverage_target": 0.9, "case_to_susceptible": {"dengue": 3}})
    assert s.coverage_target == 0.9 and s.ratio("dengue") == 3 and s.ratio("unknown") == 5.0
    assert VaccineSettings.from_dict(s.to_dict()) == s
    with pytest.raises(ValueError, match="weeks"):
        build_plan({}, {}, {}, VaccineSettings(), weeks=13)


def test_a_new_forecast_changes_the_plan():
    before = build_plan({"dengue:R": points(10, 10, 10, 10)}, {}, {}, VaccineSettings())
    after = build_plan({"dengue:R": points(20, 20, 20, 20)}, {}, {}, VaccineSettings())
    assert after["totals"]["total_requirement"] == pytest.approx(2 * before["totals"]["total_requirement"])
