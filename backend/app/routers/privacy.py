"""Privacy budget: the (epsilon, delta) each hospital has spent under DP-SGD, as the hospitals reported it."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Query

from app.routers.deps import ensure_hospital_access, get_ctx, permitted
from app.services.context import AppContext
from app.services.permissions import HOSPITAL_ROLES

router = APIRouter(prefix="/api/privacy", tags=["privacy"])


@router.get("/budget")
def budget(
    hospital_id: Optional[str] = Query(default=None),
    user: Dict[str, Any] = Depends(permitted("privacy_budget_read")),
    ctx: AppContext = Depends(get_ctx),
):
    """Per hospital and modality: epsilon spent, delta, max_epsilon and the share of it used. Hospital roles see
    their own hospital only; without ``hospital_id`` they get their own."""
    if user["role"] in HOSPITAL_ROLES:
        hospital_id = hospital_id or user.get("hospital_id")
        ensure_hospital_access(user, hospital_id)
    elif hospital_id:
        ensure_hospital_access(user, hospital_id)
    return ctx.privacy.budget(hospital_id)
