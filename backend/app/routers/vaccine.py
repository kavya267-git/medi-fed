"""Vaccine requirement planning: the plan from the latest forecasts, and its parameters (administrators)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from analytics.vaccine_planning import DEFAULT_WEEKS, MAX_WEEKS, MIN_WEEKS
from app.routers.deps import get_ctx, permitted
from app.services.context import AppContext

router = APIRouter(prefix="/api/vaccine", tags=["vaccine planning"])


class VaccineSettingsRequest(BaseModel):
    coverage_target: Optional[float] = Field(default=None, gt=0, le=1)
    doses_per_person: Optional[float] = Field(default=None, gt=0, le=10)
    wastage_factor: Optional[float] = Field(default=None, ge=1, le=3)
    buffer_stock_weeks: Optional[float] = Field(default=None, ge=0, le=52)
    #: People at risk per expected case, by disease id.
    case_to_susceptible: Optional[Dict[str, float]] = None


@router.get("/plan")
def plan(
    disease: Optional[str] = Query(default=None),
    region: Optional[str] = Query(default=None),
    weeks: int = Query(default=DEFAULT_WEEKS, ge=MIN_WEEKS, le=MAX_WEEKS),
    user: Dict[str, Any] = Depends(permitted("vaccine_read")),
    ctx: AppContext = Depends(get_ctx),
):
    """Doses needed per region and disease over the next weeks, ranked by priority (a planning estimate)."""
    return ctx.vaccine.plan(disease, region, weeks)


@router.get("/settings")
def settings(user: Dict[str, Any] = Depends(permitted("vaccine_read")), ctx: AppContext = Depends(get_ctx)):
    return ctx.vaccine.settings()


@router.post("/settings")
def set_settings(
    body: VaccineSettingsRequest,
    user: Dict[str, Any] = Depends(permitted("vaccine_settings_write")),
    ctx: AppContext = Depends(get_ctx),
):
    return ctx.vaccine.set_settings(body.model_dump(exclude_none=True), user["email"])
