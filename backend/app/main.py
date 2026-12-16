"""PawsIQ API.

Run locally:
    cd backend
    uvicorn app.main:app --reload
Then open http://localhost:8000/docs to try every endpoint in the browser.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .db import Base, engine
from .routers import analytics, bookings, core, reminders


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Creates tables on startup. Fine for now; we'll switch to Alembic
    # migrations before real customer data goes in.
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(title="PawsIQ API", version="0.1.0", lifespan=lifespan)
app.include_router(core.router)
app.include_router(bookings.router)
app.include_router(analytics.router)
app.include_router(reminders.owner)
app.include_router(reminders.public)


@app.get("/health")
def health():
    return {"status": "ok"}
