import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db import Base, get_db
from app.main import app


@pytest.fixture()
def client():
    """A fresh in-memory database for every test, so tests never affect each other."""
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(bind=engine)
    TestSession = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    def override_get_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture()
def paws(client):
    """A business with one client, a dog, a cat, a walk and a drop-in."""
    biz = client.post("/businesses", json={"name": "All The Paws"}).json()
    b = biz["id"]
    owner = client.post(f"/businesses/{b}/clients", json={"name": "Jordan"}).json()
    dog = client.post(
        f"/businesses/{b}/pets",
        json={"client_id": owner["id"], "name": "Biscuit", "species": "dog", "breed": "Goldendoodle"},
    ).json()
    cat = client.post(
        f"/businesses/{b}/pets",
        json={"client_id": owner["id"], "name": "Mochi", "species": "cat"},
    ).json()
    walk = client.post(
        f"/businesses/{b}/services",
        json={"name": "Dog Walk 30 min", "kind": "walk", "duration_minutes": 30, "price": 20},
    ).json()
    drop_in = client.post(
        f"/businesses/{b}/services",
        json={"name": "Drop-in 30 min", "kind": "drop_in", "duration_minutes": 30,
              "price": 20, "cats_allowed": True},
    ).json()
    return {"b": b, "client": owner, "dog": dog, "cat": cat, "walk": walk, "drop_in": drop_in}
