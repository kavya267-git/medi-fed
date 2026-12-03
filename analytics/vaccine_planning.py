"""Vaccine requirement planning from the regional case forecasts: plain arithmetic, so it can be checked by hand.

For one region and one disease, over the next ``weeks`` forecast weeks (week 1 = the first week after the latest
data), using only aggregated regional counts and forecasts (never a patient record):

1. ``estimated_susceptible`` = forecasted cases x ``case_to_susceptible_ratio`` (people at risk per expected case,
   an assumed planning ratio per disease until an administrator replaces it).
2. ``doses_needed`` = estimated_susceptible x ``coverage_target`` x ``doses_per_person`` x ``wastage_factor``.
3. ``buffer_stock`` = (doses_needed over the horizon / weeks) x ``buffer_stock_weeks``. Each week carries its
   share of the buffer (that week's doses x buffer_stock_weeks / weeks), so the weekly buffers add up to it.
4. ``total_requirement`` = doses_needed + buffer_stock.

The low and high values use the forecast's 80% likely range in place of its central value.

**Priority** (0-100) ranks where stock should go first. It combines how unusual the region's latest week is and
whether cases are expected to rise:

    priority = 100 x (0.6 x min(max(z, 0), 4) / 4  +  0.4 x min(max(trend, 0), 1))

``z`` is the surveillance anomaly score (the EARS-C2-style z-score of the latest week against the region's own
baseline; a suppressed or incomplete week gives 0). ``trend`` is the relative change of the mean forecast over the
horizon against the mean of the last 4 observed weeks. A falling or flat forecast adds nothing.

Nothing here invents a number: a region or disease without a forecast is reported as missing, not filled.
This is a planning estimate under assumed ratios, not an epidemiological model of vaccine demand.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

PLANNING_LABEL = "Planning estimate"
ASSUMED_LABEL = "Assumed ratio, replace with a local figure"
TREND_WEEKS = 4
MIN_WEEKS, MAX_WEEKS = 1, 12
DEFAULT_WEEKS = 4
#: People at risk per expected case, per disease (assumed placeholders until an administrator sets them).
DEFAULT_CASE_TO_SUSCEPTIBLE = {
    "influenza_like_illness": 10.0,
    "dengue": 8.0,
    "acute_gastroenteritis": 5.0,
}
FALLBACK_CASE_TO_SUSCEPTIBLE = 5.0


@dataclass
class VaccineSettings:
    coverage_target: float = 0.80
    doses_per_person: float = 2.0
    wastage_factor: float = 1.10
    buffer_stock_weeks: float = 2.0
    case_to_susceptible: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CASE_TO_SUSCEPTIBLE))

    def validate(self) -> None:
        if not 0 < self.coverage_target <= 1:
            raise ValueError("coverage_target must be between 0 and 1")
        if not 0 < self.doses_per_person <= 10:
            raise ValueError("doses_per_person must be between 0 and 10")
        if not 1 <= self.wastage_factor <= 3:
            raise ValueError("wastage_factor must be between 1 and 3")
        if not 0 <= self.buffer_stock_weeks <= 52:
            raise ValueError("buffer_stock_weeks must be between 0 and 52")
        for disease, ratio in self.case_to_susceptible.items():
            if not 0 < ratio <= 10_000:
                raise ValueError(f"case_to_susceptible for '{disease}' must be between 0 and 10,000")

    def ratio(self, disease: str) -> float:
        return float(self.case_to_susceptible.get(disease, FALLBACK_CASE_TO_SUSCEPTIBLE))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Optional[dict]) -> "VaccineSettings":
        payload = dict(payload or {})
        ratios = dict(DEFAULT_CASE_TO_SUSCEPTIBLE)
        ratios.update({k: float(v) for k, v in (payload.pop("case_to_susceptible", None) or {}).items()})
        known = {k: float(payload[k]) for k in ("coverage_target", "doses_per_person", "wastage_factor", "buffer_stock_weeks") if k in payload}
        return cls(**known, case_to_susceptible=ratios)


def doses_for_cases(cases: float, ratio: float, settings: VaccineSettings) -> Dict[str, float]:
    susceptible = max(float(cases), 0.0) * ratio
    doses = susceptible * settings.coverage_target * settings.doses_per_person * settings.wastage_factor
    return {"estimated_susceptible": susceptible, "doses_needed": doses}


def trend(forecast: Sequence[float], observed: Sequence[Optional[float]], weeks: int = TREND_WEEKS) -> Optional[float]:
    """Relative change of the mean forecast against the mean of the last ``weeks`` known observed counts."""
    recent = [v for v in list(observed)[-weeks:] if v is not None]
    if not recent or not forecast:
        return None
    base = sum(recent) / len(recent)
    ahead = sum(forecast) / len(forecast)
    return (ahead - base) / max(base, 1.0)


def priority_score(z: Optional[float], growth: Optional[float]) -> float:
    z_part = min(max(z or 0.0, 0.0), 4.0) / 4.0
    trend_part = min(max(growth or 0.0, 0.0), 1.0)
    return round(100.0 * (0.6 * z_part + 0.4 * trend_part), 1)


def plan_series(points: Sequence[dict], ratio: float, settings: VaccineSettings, weeks: int) -> Dict[str, object]:
    """Weekly rows and totals for one region and disease. ``points`` are forecast points with ``predicted`` and,
    optionally, ``lower``/``upper`` (80% likely range) and ``week_start``."""
    used = list(points)[:weeks]
    horizon = len(used)
    rows = []
    for k, point in enumerate(used, start=1):
        mid = doses_for_cases(point["predicted"], ratio, settings)
        low = doses_for_cases(point.get("lower", point["predicted"]), ratio, settings)
        high = doses_for_cases(point.get("upper", point["predicted"]), ratio, settings)
        buffer = mid["doses_needed"] * settings.buffer_stock_weeks / horizon
        rows.append(
            {
                "week": k,
                "week_start": point.get("week_start"),
                "forecasted_cases": round(float(point["predicted"]), 2),
                "estimated_susceptible": round(mid["estimated_susceptible"], 2),
                "doses_needed": round(mid["doses_needed"], 2),
                "doses_needed_low": round(low["doses_needed"], 2),
                "doses_needed_high": round(high["doses_needed"], 2),
                "buffer_stock": round(buffer, 2),
                "total_requirement": round(mid["doses_needed"] + buffer, 2),
            }
        )
    doses = sum(doses_for_cases(p["predicted"], ratio, settings)["doses_needed"] for p in used)
    buffer = doses / horizon * settings.buffer_stock_weeks if horizon else 0.0
    return {
        "weeks": rows,
        "forecasted_cases": round(sum(float(p["predicted"]) for p in used), 2),
        "doses_needed": round(doses, 2),
        "doses_needed_low": round(sum(r["doses_needed_low"] for r in rows), 2),
        "doses_needed_high": round(sum(r["doses_needed_high"] for r in rows), 2),
        "buffer_stock": round(buffer, 2),
        "total_requirement": round(doses + buffer, 2),
    }


def build_plan(
    forecasts: Dict[str, Sequence[dict]],
    observed: Dict[str, Sequence[Optional[float]]],
    zscores: Dict[str, Optional[float]],
    settings: VaccineSettings,
    weeks: int = DEFAULT_WEEKS,
    region_names: Optional[Dict[str, str]] = None,
    disease_labels: Optional[Dict[str, str]] = None,
    excluded: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    """The vaccine plan for every ``"disease:region"`` key that has a forecast, ranked by priority.

    ``observed`` and ``zscores`` use the same keys. ``excluded`` gives the reason a key has no forecast."""
    settings.validate()
    if not MIN_WEEKS <= weeks <= MAX_WEEKS:
        raise ValueError(f"weeks must be between {MIN_WEEKS} and {MAX_WEEKS}")
    region_names = region_names or {}
    disease_labels = disease_labels or {}
    items, missing = [], []
    for key in sorted(set(forecasts) | set(excluded or {})):
        disease, region_id = key.split(":", 1)
        points = forecasts.get(key) or []
        base = {
            "disease": disease,
            "disease_label": disease_labels.get(disease, disease),
            "region_id": region_id,
            "region_name": region_names.get(region_id, region_id),
        }
        if not points:
            missing.append({**base, "reason": (excluded or {}).get(key, "no forecast")})
            continue
        ratio = settings.ratio(disease)
        series = plan_series(points, ratio, settings, weeks)
        growth = trend([float(p["predicted"]) for p in list(points)[:weeks]], observed.get(key, []))
        z = zscores.get(key)
        items.append(
            {
                **base,
                **series,
                "case_to_susceptible": ratio,
                "z_score": None if z is None else round(float(z), 3),
                "trend": None if growth is None else round(growth, 4),
                "priority_score": priority_score(z, growth),
            }
        )
    items.sort(key=lambda item: (-item["priority_score"], -item["total_requirement"], item["region_name"], item["disease"]))
    for rank, item in enumerate(items, start=1):
        item["rank"] = rank
    by_region: Dict[str, Dict[str, object]] = {}
    for item in items:
        entry = by_region.setdefault(
            item["region_id"], {"region_id": item["region_id"], "region_name": item["region_name"], "total_requirement": 0.0,
                                "doses_needed": 0.0, "by_disease": {}, "priority_score": 0.0}
        )
        entry["total_requirement"] = round(entry["total_requirement"] + item["total_requirement"], 2)
        entry["doses_needed"] = round(entry["doses_needed"] + item["doses_needed"], 2)
        entry["by_disease"][item["disease"]] = item["total_requirement"]
        entry["priority_score"] = max(entry["priority_score"], item["priority_score"])
    regions = sorted(by_region.values(), key=lambda r: (-r["priority_score"], -r["total_requirement"]))
    totals = {
        "doses_needed": round(sum(i["doses_needed"] for i in items), 2),
        "buffer_stock": round(sum(i["buffer_stock"] for i in items), 2),
        "total_requirement": round(sum(i["total_requirement"] for i in items), 2),
        "forecasted_cases": round(sum(i["forecasted_cases"] for i in items), 2),
    }
    return {
        "weeks": weeks,
        "settings": settings.to_dict(),
        "items": items,
        "regions": regions,
        "highest_priority": items[0] if items else None,
        "totals": totals,
        "missing": missing,
        "label": PLANNING_LABEL,
    }
