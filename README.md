# PawsIQ

Smart scheduling and forecasting for pet care businesses. Built by the owner of
[All The Paws](https://allthepaws.co), a pet sitting and dog walking business in Orange, NJ.

One shared core powers two products:

| Product | For | Signature features (planned) |
| --- | --- | --- |
| **PawsIQ** | Pet sitters and dog walkers | Demand forecasting, dynamic pricing, route planning |
| **GroomIQ** | Groomers | Appointment length prediction, no-show risk, rebooking nudges |

## What's here now (v0.1)

- **Multi-tenant data model**: businesses, clients, pets, services, bookings. Every row belongs to one business, and businesses can't see each other's data.
- **Booking rules**: a pet must belong to the client, and services check species (cats get drop-ins and home sitting only).
- **ML-ready fields**: `actual_minutes`, `cancelled_at`, `status` (including `no_show`) and `source` are captured from day one, so the models have real labels to learn from.
- **All The Paws seed data** with the current price list.
- **First analytics endpoint**: weekly demand, the target variable for forecasting.

## Run it

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m app.seed               # creates All The Paws as business 1
uvicorn app.main:app --reload    # then open http://localhost:8000/docs
pytest -v                        # run the tests
```

The app uses SQLite by default. For Postgres: `docker compose up -d`, then set
`DATABASE_URL=postgresql+psycopg://pawsiq:pawsiq@localhost:5432/pawsiq`.

## Project layout

```
backend/
  app/
    models.py           tables (start here)
    schemas.py          request and response shapes
    routers/            API endpoints
    analytics/demand.py weekly demand (your first exercise)
    seed.py             All The Paws setup
  tests/
```

## Roadmap

1. **Weekly demand** (`analytics/demand.py`) - in progress
2. Import real booking history from Walkies and Rover exports
3. Demand forecast model (next 8 weeks), evaluated against a seasonal naive baseline
4. React dashboard: calendar, clients, forecast chart
5. Auth and sign-up so other businesses can join
6. GroomIQ: duration model trained on `actual_minutes`, no-show risk score
7. Stripe billing
