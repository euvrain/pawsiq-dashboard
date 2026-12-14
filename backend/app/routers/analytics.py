"""Analytics endpoints. These grow into the PawsIQ forecasting and pricing features."""

from datetime import date, datetime, time, timedelta

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..analytics.demand import BookingRecord, weekly_demand
from ..db import get_db
from ..models import Booking
from ..schemas import WeekDemand
from .deps import get_business

router = APIRouter(prefix="/businesses/{business_id}/analytics")


@router.get("/weekly-demand", response_model=list[WeekDemand])
def get_weekly_demand(business_id: int, start: date, end: date, db: Session = Depends(get_db)):
    get_business(db, business_id)
    if end < start:
        raise HTTPException(422, "end must be on or after start")

    rows = db.execute(
        select(Booking.start_at, Booking.status).where(
            Booking.business_id == business_id,
            Booking.start_at >= datetime.combine(start, time.min),
            Booking.start_at < datetime.combine(end + timedelta(days=1), time.min),
        )
    ).all()
    records = [BookingRecord(start_at=r.start_at, status=r.status) for r in rows]

    try:
        return weekly_demand(records, start, end)
    except NotImplementedError as exc:
        raise HTTPException(501, str(exc)) from exc
