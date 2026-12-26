"""Which hospitals a DP-SGD round may invite: none whose next round would take it past its privacy budget.

Each hospital keeps its own RDP accountant and has the last word: it declines a round that would take it past
max_epsilon. The coordinator checks the same thing before inviting anyone, from the accountant state the hospital
reports (its RDP at each order, with its update or its data summary), so that a hospital that would decline is
not invited, and a round that could not reach its minimum is refused before anyone spends budget on it.

The projection uses the same code as the hospital (``ml.privacy.accountant``), so where the reported state is
complete it gives the hospital's own figure. Where it is not (an older agent that reports epsilon only), a
hospital is left out only when it has already reached the cap; otherwise its own check decides, as before.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from analytics.privacy.dp import DPConfig
from app.database import Database
from ml.common.types import TrainConfig
from ml.privacy.accountant import DEFAULT_ORDERS, rdp_to_dp, rdp_vector
from ml.privacy.dp_sgd import MECHANISM as DP_SGD
from ml.privacy.dp_sgd import sampling_rate, steps_per_round


def valid_rdp(value: Any) -> Optional[List[float]]:
    """An RDP vector as reported by a hospital (one non-negative finite value per order 2-256), or None."""
    if not isinstance(value, list) or len(value) != len(DEFAULT_ORDERS):
        return None
    try:
        rdp = [float(x) for x in value]
    except (TypeError, ValueError):
        return None
    return rdp if all(math.isfinite(x) and x >= 0 for x in rdp) else None


def latest_state(db: Database, hospital: Dict[str, Any], modality: str) -> Optional[Dict[str, Any]]:
    """The newest privacy state known for this hospital and modality, or None when it has never used DP-SGD.

    Two sources: the report sent with its last accepted DP-SGD update, and the data summary it sends when it
    joins a round or sends a heartbeat. The one covering more DP rounds wins; a tie goes to the one with RDP.
    """
    candidates: List[Dict[str, Any]] = []
    update = db.fetch_one(
        "SELECT dp_report FROM model_updates WHERE hospital_id = :h AND modality = :m AND status != 'REJECTED' "
        "ORDER BY received_at DESC LIMIT 1",
        {"h": hospital["id"], "m": modality},
    )
    report = (update or {}).get("dp_report") or {}
    if report.get("mechanism") == DP_SGD:
        candidates.append(report)
    summary = ((hospital.get("data_summary") or {}).get(modality) or {}).get("privacy")
    if summary:
        candidates.append(summary)
    if not candidates:
        return None
    best = max(candidates, key=lambda c: (int(c.get("rounds_with_dp") or 0), valid_rdp(c.get("rdp")) is not None))
    own_cap = summary.get("own_max_epsilon") if summary else None
    return {
        "epsilon_spent": float(best.get("epsilon_spent") or 0.0),
        "rounds_with_dp": int(best.get("rounds_with_dp") or 0),
        "rdp": valid_rdp(best.get("rdp")),
        "own_max_epsilon": float(own_cap) if own_cap else None,
    }


def projection(
    db: Database, hospital: Dict[str, Any], modality: str, training: TrainConfig, dp: DPConfig
) -> Dict[str, Any]:
    """Epsilon this hospital has spent, and would have spent after this round (None when it cannot be told)."""
    state = latest_state(db, hospital, modality)
    cap = dp.max_epsilon
    if state and state["own_max_epsilon"]:
        cap = min(cap, state["own_max_epsilon"])
    entry = ((hospital.get("data_summary") or {}).get(modality) or {})
    n = int(entry.get("train_samples") or 0)
    spent = state["epsilon_spent"] if state else 0.0
    after: Optional[float] = None
    if n > 0 and (state is None or state["rdp"] is not None):
        rdp = np.zeros(len(DEFAULT_ORDERS)) if state is None else np.asarray(state["rdp"], dtype=np.float64)
        added = rdp_vector(
            sampling_rate(n, training.batch_size), dp.noise_multiplier,
            steps_per_round(n, training.batch_size, training.local_epochs),
        )
        after = rdp_to_dp(rdp + added, dp.delta)[0]
    if after is not None:
        over = after > cap
    else:
        over = spent >= cap  # only what is certain without the hospital's RDP
    return {
        "hospital_id": hospital["id"],
        "epsilon_spent": round(spent, 4),
        "epsilon_after": None if after is None else round(after, 4),
        "max_epsilon": cap,
        "over_budget": bool(over),
    }


def reason(p: Dict[str, Any], modality: str) -> str:
    if p["epsilon_after"] is None:
        return (
            f"privacy budget: it has spent epsilon {p['epsilon_spent']:.2f} of {p['max_epsilon']:g} for "
            f"{modality.upper()}"
        )
    return (
        f"privacy budget: it has spent epsilon {p['epsilon_spent']:.2f} of {p['max_epsilon']:g} for "
        f"{modality.upper()}, and this round would bring it to {p['epsilon_after']:.2f}"
    )


def split_by_budget(
    db: Database, hospitals: List[Dict[str, Any]], modality: str, training: TrainConfig, dp: DPConfig
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(hospitals to invite, hospitals left out with the reason). Everyone is invited unless the round uses DP-SGD."""
    if not dp.enabled or dp.mechanism != "dp-sgd":
        return list(hospitals), []
    invite, left_out = [], []
    for hospital in hospitals:
        p = projection(db, hospital, modality, training, dp)
        if p["over_budget"]:
            left_out.append({**p, "hospital_name": hospital.get("name"), "reason": reason(p, modality)})
        else:
            invite.append(hospital)
    return invite, left_out
