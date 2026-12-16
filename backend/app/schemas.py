"""Request and response shapes (Pydantic). FastAPI validates every request against these."""

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models import BookingSource, BookingStatus, Product, ServiceKind, Species


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# Businesses
class BusinessCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    product: Product = Product.pawsiq
    timezone: str = "America/New_York"


class BusinessOut(ORM, BusinessCreate):
    id: int


# Clients
class ClientCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    email: str | None = None
    phone: str | None = None
    zip_code: str | None = None


class ClientOut(ORM, ClientCreate):
    id: int
    business_id: int


# Pets
class PetCreate(BaseModel):
    client_id: int
    name: str = Field(min_length=1, max_length=80)
    species: Species
    breed: str | None = None
    weight_lb: float | None = Field(default=None, gt=0, lt=400)
    birth_date: date | None = None
    coat_type: str | None = None
    notes: str | None = None


class PetOut(ORM, PetCreate):
    id: int
    business_id: int


# Services
class ServiceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    kind: ServiceKind
    duration_minutes: int = Field(ge=0)
    price: float = Field(ge=0)
    dogs_allowed: bool = True
    cats_allowed: bool = False
    active: bool = True


class ServiceOut(ORM, ServiceCreate):
    id: int
    business_id: int


# Bookings
class BookingCreate(BaseModel):
    client_id: int
    pet_id: int
    service_id: int
    start_at: datetime
    end_at: datetime | None = None  # defaults to start + service duration
    price: float | None = None  # defaults to the service price
    source: BookingSource = BookingSource.direct
    notes: str | None = None

    @model_validator(mode="after")
    def end_after_start(self):
        if self.end_at is not None and self.end_at <= self.start_at:
            raise ValueError("end_at must be after start_at")
        return self


class BookingUpdate(BaseModel):
    status: BookingStatus | None = None
    actual_minutes: int | None = Field(default=None, ge=0)
    cancelled_at: datetime | None = None
    notes: str | None = None
    fee_waived: bool | None = None


class BookingOut(ORM):
    id: int
    business_id: int
    client_id: int
    pet_id: int
    service_id: int
    start_at: datetime
    end_at: datetime
    price: float
    status: BookingStatus
    source: BookingSource
    actual_minutes: int | None
    cancelled_at: datetime | None
    booked_at: datetime
    notes: str | None
    fee_waived: bool
    rescheduled_from_id: int | None
    confirmed_at: datetime | None
    reschedule_requested_at: datetime | None
    reschedule_note: str | None


class BookingReschedule(BaseModel):
    start_at: datetime
    end_at: datetime | None = None  # defaults to keeping the same length

    @model_validator(mode="after")
    def end_after_start(self):
        if self.end_at is not None and self.end_at <= self.start_at:
            raise ValueError("end_at must be after start_at")
        return self


# Analytics
class WeekDemand(BaseModel):
    week_start: date
    bookings: int
