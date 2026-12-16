"""Bookings: the heart of both products, and the training data for every model."""

from datetime import datetime, timedelta

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Booking, BookingStatus, Client, Pet, Service, Species
from ..schemas import BookingCreate, BookingOut, BookingReschedule, BookingUpdate
from .deps import get_business, get_owned

router = APIRouter(prefix="/businesses/{business_id}/bookings")


@router.post("", response_model=BookingOut, status_code=201)
def create_booking(business_id: int, body: BookingCreate, db: Session = Depends(get_db)):
    get_business(db, business_id)
    get_owned(db, Client, business_id, body.client_id)
    pet = get_owned(db, Pet, business_id, body.pet_id)
    service = get_owned(db, Service, business_id, body.service_id)

    if pet.client_id != body.client_id:
        raise HTTPException(422, "That pet doesn't belong to that client")
    if pet.species == Species.dog and not service.dogs_allowed:
        raise HTTPException(422, f"{service.name} isn't offered for dogs")
    if pet.species == Species.cat and not service.cats_allowed:
        raise HTTPException(422, f"{service.name} isn't offered for cats")

    end_at = body.end_at or body.start_at + timedelta(minutes=service.duration_minutes)
    booking = Booking(
        business_id=business_id,
        client_id=body.client_id,
        pet_id=body.pet_id,
        service_id=body.service_id,
        start_at=body.start_at,
        end_at=end_at,
        price=body.price if body.price is not None else service.price,
        source=body.source,
        notes=body.notes,
    )
    db.add(booking)
    db.commit()
    return booking


@router.get("", response_model=list[BookingOut])
def list_bookings(
    business_id: int,
    start: datetime | None = None,
    end: datetime | None = None,
    status: BookingStatus | None = None,
    db: Session = Depends(get_db),
):
    get_business(db, business_id)
    query = select(Booking).where(Booking.business_id == business_id)
    if start is not None:
        query = query.where(Booking.start_at >= start)
    if end is not None:
        query = query.where(Booking.start_at < end)
    if status is not None:
        query = query.where(Booking.status == status)
    return db.scalars(query.order_by(Booking.start_at)).all()


@router.patch("/{booking_id}", response_model=BookingOut)
def update_booking(
    business_id: int, booking_id: int, body: BookingUpdate, db: Session = Depends(get_db)
):
    booking = get_owned(db, Booking, business_id, booking_id)
    changes = body.model_dump(exclude_unset=True)
    for field, value in changes.items():
        setattr(booking, field, value)

    # Record when a cancellation happened. How far ahead people cancel is
    # one of the strongest signals for the no-show model later.
    if changes.get("status") == BookingStatus.cancelled and booking.cancelled_at is None:
        booking.cancelled_at = datetime.now()

    db.commit()
    return booking


@router.post("/{booking_id}/reschedule", response_model=BookingOut, status_code=201)
def reschedule_booking(
    business_id: int, booking_id: int, body: BookingReschedule, db: Session = Depends(get_db)
):
    """Move a booking to a new time.

    The old booking is kept and marked rescheduled, and a new one is created
    that points back to it. That keeps an honest history (how often this
    client moves visits) without counting the visit twice in demand.
    """
    old = get_owned(db, Booking, business_id, booking_id)
    if old.status != BookingStatus.scheduled:
        raise HTTPException(409, f"Only scheduled bookings can be moved (this one is {old.status.value})")

    length = old.end_at - old.start_at
    new = Booking(
        business_id=business_id,
        client_id=old.client_id,
        pet_id=old.pet_id,
        service_id=old.service_id,
        start_at=body.start_at,
        end_at=body.end_at or body.start_at + length,
        price=old.price,
        source=old.source,
        notes=old.notes,
        rescheduled_from_id=old.id,
    )
    old.status = BookingStatus.rescheduled
    db.add(new)
    db.commit()
    return new
