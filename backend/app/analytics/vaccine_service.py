"""Vaccine requirement planning: the admin-set parameters, the latest regional forecasts and the plan.

The arithmetic is in ``analytics/vaccine_planning.py`` (see its docstring and docs/vaccine-planning.md). This
service supplies its inputs, all of them aggregated: the stored ensemble forecast per region and disease, the
observed regional weekly counts (for the trend) and the surveillance z-score of the latest week (for the
priority). The plan is recomputed from the newest forecast on every request, so it changes as soon as a new
forecast run is stored.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, Optional

from analytics.vaccine_planning import DEFAULT_WEEKS, MAX_WEEKS, MIN_WEEKS, VaccineSettings, build_plan
from app.analytics.ensemble_service import EnsembleService
from app.analytics.surveillance_service import SurveillanceService
from app.database import Database
from app.services.audit_service import AuditService
from app.utils.errors import NotFoundError, ValidationFailed
from app.utils.time import utc_now_iso

SETTINGS_KEY = "current"
ASSUMED_LABEL = "Assumed values, replace with local figures"


class VaccineService:
    def __init__(self, db: Database, audit: AuditService, surveillance: SurveillanceService, ensemble: EnsembleService):
        self.db = db
        self.audit = audit
        self.surveillance = surveillance
        self.ensemble = ensemble

    # --------------------------------------------------------------- settings
    def settings(self) -> Dict[str, Any]:
        row = self.db.fetch_one("SELECT * FROM vaccine_settings WHERE id = :id", {"id": SETTINGS_KEY})
        values = VaccineSettings.from_dict(row["settings"] if row else None)
        return {
            **values.to_dict(),
            "is_default": row is None or bool(row["is_default"]),
            "label": ASSUMED_LABEL if row is None or row["is_default"] else "Set by an administrator",
            "updated_by": None if row is None else row["updated_by"],
            "updated_at": None if row is None else row["updated_at"],
        }

    def set_settings(self, values: Dict[str, Any], actor: str) -> Dict[str, Any]:
        current = VaccineSettings.from_dict({k: v for k, v in self.settings().items() if k in VaccineSettings().to_dict()})
        merged = current.to_dict()
        ratios = dict(merged["case_to_susceptible"])
        ratios.update({k: float(v) for k, v in (values.get("case_to_susceptible") or {}).items()})
        merged.update({k: float(v) for k, v in values.items() if k != "case_to_susceptible" and v is not None})
        merged["case_to_susceptible"] = ratios
        new = VaccineSettings.from_dict(merged)
        try:
            new.validate()
        except ValueError as exc:
            raise ValidationFailed(str(exc)) from exc
        row = {"settings": new.to_dict(), "is_default": False, "updated_by": actor, "updated_at": utc_now_iso()}
        if self.db.fetch_one("SELECT id FROM vaccine_settings WHERE id = :id", {"id": SETTINGS_KEY}):
            self.db.update("vaccine_settings", row, {"id": SETTINGS_KEY})
        else:
            self.db.insert("vaccine_settings", {"id": SETTINGS_KEY, **row})
        self.audit.record("VACCINE_SETTINGS_CHANGED", actor, details={"from": current.to_dict(), "to": new.to_dict()})
        return self.settings()

    # --------------------------------------------------------------- plan
    def plan(self, disease: Optional[str] = None, region: Optional[str] = None, weeks: int = DEFAULT_WEEKS) -> Dict[str, Any]:
        """The plan from the latest forecast. ``disease`` and ``region`` filter by id (a region also by name)."""
        if not MIN_WEEKS <= weeks <= MAX_WEEKS:
            raise ValidationFailed(f"weeks must be between {MIN_WEEKS} and {MAX_WEEKS}")
        self.surveillance._require_available()
        settings_row = self.settings()
        settings = VaccineSettings.from_dict({k: v for k, v in settings_row.items() if k in VaccineSettings().to_dict()})
        diseases = {d["id"]: d["label"] for d in self.surveillance.diseases()}
        names = {r["region_id"]: r["name"] for r in self.surveillance.regions()}
        base = {
            "settings": settings_row,
            "data_status": self.surveillance.data_status(),
            "filters": {"disease": disease, "region": region, "weeks": weeks},
        }
        if disease is not None and disease not in diseases:
            raise NotFoundError(f"Unknown disease '{disease}'")
        region_id = None
        if region is not None:
            region_id = region if region in names else next((rid for rid, n in names.items() if n.lower() == region.lower()), None)
            if region_id is None:
                raise NotFoundError(f"Unknown region '{region}'")
        run = self.ensemble.latest()
        if run is None:
            return {**base, "available": False, "reason": "The forecast is still being computed. The plan appears when it is ready."}

        forecasts, observed, zscores, excluded = {}, {}, {}, {}
        last = date.fromisoformat(str(run["data_through"])[:10])
        for disease_id in diseases:
            if disease and disease_id != disease:
                continue
            series = self.surveillance.regional_series(disease_id)
            latest = {r["region_id"]: r.get("anomaly_score") for r in self.surveillance.hotspots(disease_id, None, "system")["regions"]}
            for rid in names:
                if region_id and rid != region_id:
                    continue
                key = f"{disease_id}:{rid}"
                points = run["forecasts"].get(key)
                if points:
                    # Stored ensemble points carry no date: week h starts h weeks after the last observed week.
                    forecasts[key] = [
                        {**p, "week_start": p.get("week_start") or (last + timedelta(days=7 * (i + 1))).isoformat()}
                        for i, p in enumerate(points)
                    ]
                else:
                    excluded[key] = run.get("excluded", {}).get(key, "no forecast")
                observed[key] = series["counts"].get(rid, [])
                zscores[key] = latest.get(rid)
        plan = build_plan(forecasts, observed, zscores, settings, weeks, names, diseases, excluded)
        return {
            **base,
            **plan,
            # The stored row (is_default, updated_by, label), not the plan's bare numbers.
            "settings": settings_row,
            "available": True,
            "forecast": {"run_id": run.get("run_id"), "data_through": run["data_through"], "computed_at": run.get("computed_at"),
                         "level": run.get("level")},
        }
