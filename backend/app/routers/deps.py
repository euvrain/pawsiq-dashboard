"""Helpers that keep every lookup inside one business (tenant isolation)."""

from typing import TypeVar

from fastapi import HTTPException
from sqlalchemy.orm import Session

from ..models import Base, Business

T = TypeVar("T", bound=Base)


def get_business(db: Session, business_id: int) -> Business:
    business = db.get(Business, business_id)
    if business is None:
        raise HTTPException(404, "Business not found")
    return business


def get_owned(db: Session, model: type[T], business_id: int, obj_id: int) -> T:
    """Fetch a row only if it belongs to this business. Otherwise 404.

    Returning 404 (not 403) for another business's data means one tenant
    can't even learn that another tenant's record exists.
    """
    obj = db.get(model, obj_id)
    if obj is None or obj.business_id != business_id:
        raise HTTPException(404, f"{model.__name__} not found")
    return obj
