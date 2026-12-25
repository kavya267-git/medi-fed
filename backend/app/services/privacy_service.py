"""Privacy report: configuration, validation checks and DP accounting."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from analytics.privacy import validation
from analytics.privacy.dp import ACCOUNTING_ASSUMPTIONS, account_rounds
from app.database import Database
from ml.privacy.dp_sgd import MECHANISM as DP_SGD

DP_SGD_ASSUMPTIONS = [
    "The protected unit is one patient record of a hospital's training data (add/remove adjacency).",
    "Each optimiser step is the sampled Gaussian mechanism: Poisson-sampled batch (rate q = batch size / records), "
    "each record's gradient clipped to clip_norm, Gaussian noise of standard deviation noise_multiplier x clip_norm.",
    "Each hospital keeps its own RDP accountant (orders 2-256) on its own computer and reports only the resulting "
    "epsilon for its target delta; RDP is converted with Balle et al. (2020), Theorem 21.",
    "Batch-normalisation statistics are frozen during DP-SGD; class weighting and the TabNet sparsity term are off.",
    "A hospital refuses a round that would take it past max_epsilon for that modality. The coordinator does the "
    "same calculation from the hospital's reported accountant state and does not invite such a hospital; a round "
    "left with too few hospitals is refused before anyone trains.",
    "A round run without DP has no formal bound, so the cumulative figure only holds if every round used DP.",
]

PRIVACY_STATEMENT = (
    "Federated learning reduces the need to centralise raw patient data: hospitals train locally and share "
    "only model updates. It does not by itself guarantee privacy - model updates can still leak information "
    "about the data they were trained on."
)


class PrivacyService:
    def __init__(self, db: Database, settings):
        self.db = db
        self.settings = settings

    def report(self) -> Dict[str, Any]:
        settings = self.settings
        updates = self.db.fetch_all(
            "SELECT hospital_id, modality, round_id, status, dp_report, received_at FROM model_updates ORDER BY received_at"
        )
        accepted = [u for u in updates if u["status"] != "REJECTED"]
        counts = [row["case_count"] for row in self.db.fetch_all("SELECT case_count FROM surveillance_reports")]
        hospital_root = settings.hospital_data_root if settings.hospital_nodes == "in-process" else None
        checks = [
            validation.check_central_schema(self.db.table_columns()),
            validation.check_storage_separation(settings.model_storage_path, hospital_root),
            validation.check_update_payloads(updates),
            validation.check_small_cells(counts, settings.suppression_threshold),
            validation.check_differential_privacy([u["dp_report"] or {"enabled": False} for u in accepted]),
            validation.check_transport(settings.api_base_url, settings.demo_mode),
        ]

        accounting = []
        pairs = sorted({(u["hospital_id"], u["modality"]) for u in accepted})
        for hospital_id, modality in pairs:
            reports = [
                u["dp_report"] or {"enabled": False}
                for u in accepted
                if u["hospital_id"] == hospital_id and u["modality"] == modality
            ]
            sgd = [r for r in reports if r.get("mechanism") == DP_SGD]
            if sgd:
                # The hospital's own accountant: its latest report carries the cumulative epsilon.
                last = sgd[-1]
                accounting.append({
                    "hospital_id": hospital_id, "modality": modality, "mechanism": DP_SGD,
                    "dp_rounds": len(sgd), "total_rounds": len(reports),
                    "epsilon": last.get("epsilon_spent"), "delta": last.get("delta"),
                    "max_epsilon": last.get("max_epsilon"), "complete": len(sgd) == len(reports),
                })
                continue
            entry = account_rounds(reports)
            entry.pop("assumptions")
            accounting.append({"hospital_id": hospital_id, "modality": modality, "mechanism": "update-level", **entry})

        latest_round = self.db.fetch_one("SELECT id, config FROM fl_rounds ORDER BY started_at DESC LIMIT 1")
        return {
            "statement": PRIVACY_STATEMENT,
            "architecture": {
                "raw_data_location": "Raw data stays in each hospital node's own storage. The coordinator is never given a path to it.",
                "shared_with_coordinator": [
                    "Model weights after local training",
                    "Number of local training samples",
                    "Summary training and validation metrics",
                    "Confusion-matrix counts from local evaluation",
                    "Aggregate feature-importance values (EHR)",
                    "Weekly case counts per region and disease, with small counts suppressed",
                ],
                "never_shared": [
                    "Patient records",
                    "Images or signals",
                    "Patient-level locations",
                    "Individual predictions",
                ],
            },
            "differential_privacy": {
                "prototype": False,
                "mechanism": "DP-SGD (RDP accountant): per-record gradient clipping and Gaussian noise in each "
                "hospital's local training, with the privacy spent tracked by each hospital.",
                "configured_per_round": True,
                "latest_round": None
                if latest_round is None
                else {
                    "round_id": latest_round["id"],
                    **latest_round["config"]["differential_privacy"],
                },
                "accounting": accounting,
                "assumptions": DP_SGD_ASSUMPTIONS,
                "update_level_assumptions": ACCOUNTING_ASSUMPTIONS,
            },
            "small_cell_suppression": {"threshold": settings.suppression_threshold},
            "checks": checks,
            "overall_status": validation.overall_status(checks),
            "caveat": (
                "These checks inspect this running prototype. They are evidence that the workflow keeps "
                "raw data at the hospitals, not a proof of privacy and not a compliance assessment."
            ),
        }

    def budget(self, hospital_id: Optional[str] = None) -> Dict[str, Any]:
        """Privacy spent per hospital and modality under DP-SGD: the cumulative (epsilon, delta) each hospital
        reported with its latest update, its cap, and the share of the cap used."""
        params: Dict[str, Any] = {}
        where = "status != 'REJECTED'"
        if hospital_id:
            where += " AND hospital_id = :h"
            params["h"] = hospital_id
        updates = self.db.fetch_all(
            f"SELECT hospital_id, modality, round_id, dp_report, received_at FROM model_updates WHERE {where} "
            "ORDER BY received_at",
            params,
        )
        latest: Dict[tuple, Dict[str, Any]] = {}
        for update in updates:
            report = update["dp_report"] or {}
            if report.get("mechanism") != DP_SGD:
                continue
            latest[(update["hospital_id"], update["modality"])] = {
                "hospital_id": update["hospital_id"],
                "modality": update["modality"],
                "epsilon_spent": report.get("epsilon_spent"),
                "delta": report.get("delta"),
                "max_epsilon": report.get("max_epsilon"),
                "rounds_with_dp": report.get("rounds_with_dp"),
                "last_round_id": update["round_id"],
                "reported_at": update["received_at"],
            }
        from app.services.views import sanitize_data_summary  # here: views imports the app context

        # The hospital's own accountant, sent with its data summary when it joins a round: newer than the last
        # update when the hospital declined, or when this coordinator's records are older than the hospital's.
        hospitals = self.db.fetch_all(
            "SELECT id, data_summary FROM hospitals" + (" WHERE id = :h" if hospital_id else ""), params
        )
        for hospital in hospitals:
            for modality, entry in (sanitize_data_summary(hospital["data_summary"]) or {}).items():
                privacy = entry.get("privacy")
                if not privacy:
                    continue
                key = (hospital["id"], modality)
                known = latest.get(key)
                if known is None or (known.get("rounds_with_dp") or 0) < privacy["rounds_with_dp"]:
                    latest[key] = {
                        **(known or {"hospital_id": hospital["id"], "modality": modality, "last_round_id": None,
                                     "reported_at": None, "max_epsilon": self._max_epsilon(modality)}),
                        "epsilon_spent": privacy["epsilon_spent"],
                        "delta": privacy["delta"],
                        "rounds_with_dp": privacy["rounds_with_dp"],
                        "source": "hospital accountant",
                    }
        refused = self._refused(hospital_id)
        budgets: List[Dict[str, Any]] = []
        for key, entry in latest.items():
            spent, cap = entry["epsilon_spent"], entry["max_epsilon"]
            entry.setdefault("source", "last update")
            entry["used_share"] = None if not cap or spent is None else round(min(spent / cap, 1.0), 4)
            # A hospital refuses a round that would take it past the cap, so it can stop below the cap: what
            # matters is whether it can still take part, not only whether the cap is reached.
            entry["refused_last_round"] = key in refused
            entry["exhausted"] = bool((cap and spent is not None and spent >= cap) or key in refused)
            budgets.append(entry)
        budgets.sort(key=lambda b: (b["hospital_id"], b["modality"]))
        return {"hospital_id": hospital_id, "mechanism": DP_SGD, "budgets": budgets}

    def _max_epsilon(self, modality: str) -> float:
        """The cap of the latest DP-SGD round of this modality (the hospitals' default when there is none)."""
        rows = self.db.fetch_all(
            "SELECT config FROM fl_rounds WHERE modality = :m ORDER BY started_at DESC", {"m": modality}
        )
        for row in rows:
            dp = (row["config"] or {}).get("differential_privacy") or {}
            if dp.get("enabled") and dp.get("mechanism", "update") == "dp-sgd":
                return float(dp.get("max_epsilon", 10.0))
        return 10.0

    def _refused(self, hospital_id: Optional[str]) -> set:
        """(hospital, modality) pairs whose most recent round invitation ended in a privacy-budget refusal."""
        rows = self.db.fetch_all(
            "SELECT p.hospital_id, r.modality, p.error FROM fl_participants p JOIN fl_rounds r ON r.id = p.round_id "
            + ("WHERE p.hospital_id = :h " if hospital_id else "")
            + "ORDER BY r.started_at",
            {"h": hospital_id} if hospital_id else {},
        )
        last: Dict[tuple, Optional[str]] = {}
        for row in rows:
            last[(row["hospital_id"], row["modality"])] = row["error"] or ""
        return {key for key, error in last.items() if error.startswith("declined: privacy budget exhausted")}
