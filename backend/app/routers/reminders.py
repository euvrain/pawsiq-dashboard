"""Reminder endpoints.

Owner side:  send the due reminders, see what went out.
Client side: the page behind the link in the text. It shows the visit and two
buttons. The buttons POST, on purpose: email scanners and link previews open
every link in a message, and a plain link that confirmed on open would
confirm visits nobody actually confirmed.
"""

from datetime import datetime
from html import escape

from fastapi import APIRouter, Depends, Form, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Booking, BookingStatus, Business, Pet, Reminder, Service
from ..reminders.senders import Sender, get_sender
from ..reminders.service import friendly_time, send_due_reminders
from .deps import get_business

owner = APIRouter(prefix="/businesses/{business_id}/reminders")
public = APIRouter(prefix="/r")


class RunOut(BaseModel):
    sent: int
    failed: int
    skipped: int
    booking_ids: list[int]


class ReminderOut(BaseModel):
    booking_id: int
    channel: str | None
    to_address: str | None
    status: str
    error: str | None
    created_at: datetime
    confirmed_at: datetime | None
    reschedule_requested_at: datetime | None
    reschedule_note: str | None


@owner.post("/send-due", response_model=RunOut)
def run_reminders(business_id: int, db: Session = Depends(get_db),
                  sender: Sender = Depends(get_sender)):
    get_business(db, business_id)
    return send_due_reminders(db, business_id, sender).__dict__


@owner.get("", response_model=list[ReminderOut])
def list_reminders(business_id: int, db: Session = Depends(get_db)):
    get_business(db, business_id)
    rows = db.execute(
        select(Reminder, Booking)
        .join(Booking, Booking.id == Reminder.booking_id)
        .where(Reminder.business_id == business_id)
        .order_by(Reminder.created_at.desc())
    ).all()
    return [
        ReminderOut(
            booking_id=r.booking_id, channel=r.channel.value if r.channel else None,
            to_address=r.to_address, status=r.status.value, error=r.error,
            created_at=r.created_at, confirmed_at=b.confirmed_at,
            reschedule_requested_at=b.reschedule_requested_at, reschedule_note=b.reschedule_note,
        )
        for r, b in rows
    ]


# Client-facing page ---------------------------------------------------------

def _load(db: Session, token: str) -> tuple[Reminder, Booking]:
    reminder = db.scalar(select(Reminder).where(Reminder.token == token))
    if reminder is None:
        raise HTTPException(404, "This link isn't valid.")
    return reminder, db.get(Booking, reminder.booking_id)


def _page(title: str, body: str) -> HTMLResponse:
    return HTMLResponse(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 420px; margin: 40px auto; padding: 0 20px;
         color: #2b2b2b; line-height: 1.5; }}
  h1 {{ font-size: 1.4rem; }}
  button {{ width: 100%; padding: 14px; font-size: 1rem; border-radius: 10px; border: 0;
            margin-top: 10px; cursor: pointer; }}
  .yes {{ background: #2f7d5b; color: white; }}
  .no {{ background: #eee; color: #2b2b2b; }}
  textarea {{ width: 100%; box-sizing: border-box; padding: 10px; border-radius: 8px;
              border: 1px solid #ccc; font: inherit; }}
</style></head><body>{body}</body></html>""")


@public.get("/{token}", response_class=HTMLResponse)
def reminder_page(token: str, db: Session = Depends(get_db)):
    reminder, booking = _load(db, token)
    business = db.get(Business, booking.business_id)
    pet = db.get(Pet, booking.pet_id)
    service = db.get(Service, booking.service_id)
    t = escape(token)
    heading = f"{escape(pet.name)}'s {escape(service.name)}"
    when = escape(friendly_time(booking.start_at))

    if booking.status != BookingStatus.scheduled:
        return _page(heading, f"<h1>{heading}</h1><p>This visit is no longer scheduled. "
                              f"Questions? Reach out to {escape(business.name)}.</p>")
    if booking.confirmed_at:
        status_line = "<p><b>You're confirmed.</b> See you then!</p>"
    elif booking.reschedule_requested_at:
        status_line = f"<p><b>Got it.</b> {escape(business.name)} will reach out to pick a new time.</p>"
    else:
        status_line = ""

    return _page(heading, f"""
<h1>{heading}</h1>
<p>{when}<br>with {escape(business.name)}</p>
{status_line}
<form method="post" action="/r/{t}/confirm"><button class="yes">Confirm</button></form>
<form method="post" action="/r/{t}/cant-make-it">
  <p style="margin-top:28px">Plans changed?</p>
  <textarea name="note" rows="2" placeholder="Optional: a better day or time"></textarea>
  <button class="no">I can't make it</button>
</form>""")


@public.post("/{token}/confirm", response_class=HTMLResponse)
def confirm(token: str, db: Session = Depends(get_db)):
    reminder, booking = _load(db, token)
    if booking.status == BookingStatus.scheduled and booking.confirmed_at is None:
        booking.confirmed_at = datetime.now()
        booking.reschedule_requested_at = None  # they changed their mind back
        db.commit()
    return _page("Confirmed", "<h1>Thanks, you're confirmed!</h1><p>See you then.</p>")


@public.post("/{token}/cant-make-it", response_class=HTMLResponse)
def cant_make_it(token: str, note: str = Form(default=""), db: Session = Depends(get_db)):
    """Turns a likely no-show into a reschedule request the owner can act on."""
    reminder, booking = _load(db, token)
    business = db.get(Business, booking.business_id)
    if booking.status == BookingStatus.scheduled:
        booking.reschedule_requested_at = datetime.now()
        booking.reschedule_note = note.strip()[:500] or None
        booking.confirmed_at = None
        db.commit()
    return _page("Thanks for letting us know",
                 f"<h1>Thanks for letting us know</h1><p>{escape(business.name)} "
                 f"will reach out to find a new time.</p>")
