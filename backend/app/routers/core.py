"""Businesses, clients, pets and services."""

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Business, Client, Pet, Service
from ..schemas import (
    BusinessCreate,
    BusinessOut,
    ClientCreate,
    ClientOut,
    PetCreate,
    PetOut,
    ServiceCreate,
    ServiceOut,
)
from .deps import get_business, get_owned

router = APIRouter()


@router.post("/businesses", response_model=BusinessOut, status_code=201)
def create_business(body: BusinessCreate, db: Session = Depends(get_db)):
    business = Business(**body.model_dump())
    db.add(business)
    db.commit()
    return business


@router.get("/businesses/{business_id}", response_model=BusinessOut)
def read_business(business_id: int, db: Session = Depends(get_db)):
    return get_business(db, business_id)


@router.post("/businesses/{business_id}/clients", response_model=ClientOut, status_code=201)
def create_client(business_id: int, body: ClientCreate, db: Session = Depends(get_db)):
    get_business(db, business_id)
    client = Client(business_id=business_id, **body.model_dump())
    db.add(client)
    db.commit()
    return client


@router.get("/businesses/{business_id}/clients", response_model=list[ClientOut])
def list_clients(business_id: int, db: Session = Depends(get_db)):
    get_business(db, business_id)
    return db.scalars(
        select(Client).where(Client.business_id == business_id).order_by(Client.name)
    ).all()


@router.post("/businesses/{business_id}/pets", response_model=PetOut, status_code=201)
def create_pet(business_id: int, body: PetCreate, db: Session = Depends(get_db)):
    get_business(db, business_id)
    get_owned(db, Client, business_id, body.client_id)
    pet = Pet(business_id=business_id, **body.model_dump())
    db.add(pet)
    db.commit()
    return pet


@router.get("/businesses/{business_id}/pets", response_model=list[PetOut])
def list_pets(business_id: int, client_id: int | None = None, db: Session = Depends(get_db)):
    get_business(db, business_id)
    query = select(Pet).where(Pet.business_id == business_id)
    if client_id is not None:
        query = query.where(Pet.client_id == client_id)
    return db.scalars(query.order_by(Pet.name)).all()


@router.post("/businesses/{business_id}/services", response_model=ServiceOut, status_code=201)
def create_service(business_id: int, body: ServiceCreate, db: Session = Depends(get_db)):
    get_business(db, business_id)
    service = Service(business_id=business_id, **body.model_dump())
    db.add(service)
    db.commit()
    return service


@router.get("/businesses/{business_id}/services", response_model=list[ServiceOut])
def list_services(business_id: int, db: Session = Depends(get_db)):
    get_business(db, business_id)
    return db.scalars(
        select(Service)
        .where(Service.business_id == business_id, Service.active.is_(True))
        .order_by(Service.kind, Service.duration_minutes)
    ).all()
