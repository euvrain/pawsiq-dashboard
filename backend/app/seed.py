"""Create All The Paws as business #1 with its current service menu.

    cd backend
    python -m app.seed

Prices match the Walkies price list. Cats get drop-ins and home sitting only.
Safe to run twice: it skips if All The Paws already exists.
"""

from sqlalchemy import select

from .db import Base, SessionLocal, engine
from .models import Business, Product, Service, ServiceKind

ALL_THE_PAWS_SERVICES = [
    # name, kind, minutes, price, dogs, cats
    ("Meet & Greet", ServiceKind.meet_greet, 30, 0, True, True),
    ("Dog Walk 30 min", ServiceKind.walk, 30, 20, True, False),
    ("Dog Walk 60 min", ServiceKind.walk, 60, 25, True, False),
    ("Dog Walk 90 min", ServiceKind.walk, 90, 31, True, False),
    ("Drop-in Visit 30 min", ServiceKind.drop_in, 30, 20, True, True),
    ("Drop-in Visit 60 min", ServiceKind.drop_in, 60, 35, True, True),
    ("Home Sitting (per day)", ServiceKind.home_sitting, 24 * 60, 50, True, True),
    ("Overnight Boarding", ServiceKind.boarding, 24 * 60, 55, True, False),
    ("Daycare Half Day (4 hr)", ServiceKind.daycare, 4 * 60, 35, True, False),
    ("Daycare Full Day (8 hr)", ServiceKind.daycare, 8 * 60, 55, True, False),
    ("Daycare Full Day (12 hr)", ServiceKind.daycare, 12 * 60, 65, True, False),
    ("Pick-up", ServiceKind.transport, 30, 20, True, True),
    ("Drop-off", ServiceKind.transport, 30, 20, True, True),
]


def seed() -> int:
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        existing = db.scalar(select(Business).where(Business.name == "All The Paws"))
        if existing:
            print(f"All The Paws already exists (business id {existing.id}). Nothing to do.")
            return existing.id

        business = Business(name="All The Paws", product=Product.pawsiq)
        db.add(business)
        db.flush()
        for name, kind, minutes, price, dogs, cats in ALL_THE_PAWS_SERVICES:
            db.add(
                Service(
                    business_id=business.id,
                    name=name,
                    kind=kind,
                    duration_minutes=minutes,
                    price=price,
                    dogs_allowed=dogs,
                    cats_allowed=cats,
                )
            )
        db.commit()
        print(f"Created All The Paws (business id {business.id}) with "
              f"{len(ALL_THE_PAWS_SERVICES)} services.")
        return business.id


if __name__ == "__main__":
    seed()
