"""Shared core data model.

Every table carries business_id. That one column is what makes the app
multi-tenant: All The Paws is business 1, and each pet sitter or groomer
who signs up later gets their own business row and only sees their own data.

PawsIQ (sitters and walkers) and GroomIQ (groomers) both sit on these tables.
Fields like coat_type and actual_minutes exist now so GroomIQ's duration
model has data to learn from later.
"""

import enum
from datetime import date, datetime

from sqlalchemy import Date, DateTime, Enum, ForeignKey, Numeric, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


class Product(str, enum.Enum):
    pawsiq = "pawsiq"
    groomiq = "groomiq"


class Species(str, enum.Enum):
    dog = "dog"
    cat = "cat"


class ServiceKind(str, enum.Enum):
    meet_greet = "meet_greet"
    walk = "walk"
    drop_in = "drop_in"
    home_sitting = "home_sitting"
    boarding = "boarding"
    daycare = "daycare"
    transport = "transport"
    groom = "groom"


class BookingStatus(str, enum.Enum):
    scheduled = "scheduled"
    completed = "completed"
    cancelled = "cancelled"
    no_show = "no_show"
    # Moved to a new time. Not lost demand: the replacement booking carries it.
    rescheduled = "rescheduled"


class BookingSource(str, enum.Enum):
    direct = "direct"
    walkies = "walkies"
    rover = "rover"
    text = "text"  # informal bookings made over text, so they still get counted


class Business(Base):
    __tablename__ = "businesses"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    product: Mapped[Product] = mapped_column(Enum(Product), default=Product.pawsiq)
    timezone: Mapped[str] = mapped_column(String(64), default="America/New_York")
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    clients: Mapped[list["Client"]] = relationship(back_populates="business")
    services: Mapped[list["Service"]] = relationship(back_populates="business")


class Client(Base):
    __tablename__ = "clients"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str | None] = mapped_column(String(254))
    phone: Mapped[str | None] = mapped_column(String(32))
    zip_code: Mapped[str | None] = mapped_column(String(10))
    created_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())

    business: Mapped[Business] = relationship(back_populates="clients")
    pets: Mapped[list["Pet"]] = relationship(back_populates="client")


class Pet(Base):
    __tablename__ = "pets"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id"), index=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    name: Mapped[str] = mapped_column(String(80))
    species: Mapped[Species] = mapped_column(Enum(Species))
    breed: Mapped[str | None] = mapped_column(String(80))
    weight_lb: Mapped[float | None] = mapped_column(Numeric(5, 1))
    birth_date: Mapped[date | None] = mapped_column(Date)
    coat_type: Mapped[str | None] = mapped_column(String(40))  # GroomIQ: curly, double, wire...
    notes: Mapped[str | None] = mapped_column(Text)

    client: Mapped[Client] = relationship(back_populates="pets")


class Service(Base):
    __tablename__ = "services"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id"), index=True)
    name: Mapped[str] = mapped_column(String(120))
    kind: Mapped[ServiceKind] = mapped_column(Enum(ServiceKind))
    duration_minutes: Mapped[int]
    price: Mapped[float] = mapped_column(Numeric(8, 2))
    dogs_allowed: Mapped[bool] = mapped_column(default=True)
    cats_allowed: Mapped[bool] = mapped_column(default=False)
    active: Mapped[bool] = mapped_column(default=True)

    business: Mapped[Business] = relationship(back_populates="services")


class Booking(Base):
    __tablename__ = "bookings"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id"), index=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    pet_id: Mapped[int] = mapped_column(ForeignKey("pets.id"), index=True)
    service_id: Mapped[int] = mapped_column(ForeignKey("services.id"), index=True)

    start_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    end_at: Mapped[datetime] = mapped_column(DateTime)
    price: Mapped[float] = mapped_column(Numeric(8, 2))
    status: Mapped[BookingStatus] = mapped_column(
        Enum(BookingStatus), default=BookingStatus.scheduled
    )
    source: Mapped[BookingSource] = mapped_column(
        Enum(BookingSource), default=BookingSource.direct
    )

    # Filled in after the visit. These are the labels the ML models learn from.
    actual_minutes: Mapped[int | None]  # GroomIQ duration model target
    cancelled_at: Mapped[datetime | None] = mapped_column(DateTime)  # lead time feature
    booked_at: Mapped[datetime] = mapped_column(DateTime, server_default=func.now())
    notes: Mapped[str | None] = mapped_column(Text)

    # Real life bends the rules. Record what actually happened instead of
    # pretending the policy was followed, so the data (and the owner) see the truth.
    fee_waived: Mapped[bool] = mapped_column(default=False)  # late cancel or no-show fee let slide
    rescheduled_from_id: Mapped[int | None] = mapped_column(ForeignKey("bookings.id"))

    # Set by the client from their reminder link. Whether (and how fast) a
    # client confirms is one of the best early signals for the no-show model.
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime)
    reschedule_requested_at: Mapped[datetime | None] = mapped_column(DateTime)
    reschedule_note: Mapped[str | None] = mapped_column(Text)


class ReminderChannel(str, enum.Enum):
    sms = "sms"
    email = "email"


class ReminderStatus(str, enum.Enum):
    sent = "sent"
    failed = "failed"
    skipped = "skipped"  # client has no phone or email on file


class Reminder(Base):
    """One day-before reminder per booking, with its private link token."""

    __tablename__ = "reminders"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("businesses.id"), index=True)
    booking_id: Mapped[int] = mapped_column(ForeignKey("bookings.id"), unique=True)
    token: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    channel: Mapped[ReminderChannel | None] = mapped_column(Enum(ReminderChannel))
    to_address: Mapped[str | None] = mapped_column(String(254))
    status: Mapped[ReminderStatus] = mapped_column(Enum(ReminderStatus))
    message: Mapped[str] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime)
