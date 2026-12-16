"""Day-before reminders: the first no-show fighter, with no ML needed.

send_due_reminders() finds every scheduled booking starting in the next
24 hours that hasn't had a reminder yet, and sends one. Run it every
15 minutes or so (a cron job later); running it twice never double-texts
anyone, because each booking can only ever have one reminder row.
"""

import os
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import (
    Booking,
    BookingStatus,
    Business,
    Client,
    Pet,
    Reminder,
    ReminderChannel,
    ReminderStatus,
    Service,
)
from .senders import Sender

BASE_URL = os.getenv("BASE_URL", "http://localhost:8000")
REMIND_HOURS_AHEAD = 24


@dataclass
class RunSummary:
    sent: int = 0
    failed: int = 0
    skipped: int = 0
    booking_ids: list[int] = field(default_factory=list)


def friendly_time(dt: datetime) -> str:
    """'Wednesday, Dec 16 at 2:00 PM'. Built by hand so it works on Mac, Linux and Windows."""
    hour = dt.hour % 12 or 12
    return f"{dt:%A}, {dt:%b} {dt.day} at {hour}:{dt:%M} {dt:%p}"


def build_message(business: Business, client: Client, pet: Pet, service: Service,
                  booking: Booking, link: str) -> str:
    first_name = client.name.split()[0]
    return (
        f"Hi {first_name}! {business.name} reminder: {pet.name}'s {service.name} "
        f"is {friendly_time(booking.start_at)}.\n"
        f"Tap to confirm or let us know if plans changed: {link}"
    )


def choose_channel(client: Client) -> tuple[ReminderChannel | None, str | None]:
    """Text if we have a phone number (people read texts), otherwise email."""
    if client.phone:
        return ReminderChannel.sms, client.phone
    if client.email:
        return ReminderChannel.email, client.email
    return None, None


def send_due_reminders(db: Session, business_id: int, sender: Sender,
                       now: datetime | None = None) -> RunSummary:
    now = now or datetime.now()
    already_reminded = select(Reminder.booking_id)
    due = db.scalars(
        select(Booking).where(
            Booking.business_id == business_id,
            Booking.status == BookingStatus.scheduled,
            Booking.start_at > now,
            Booking.start_at <= now + timedelta(hours=REMIND_HOURS_AHEAD),
            Booking.id.not_in(already_reminded),
        ).order_by(Booking.start_at)
    ).all()

    summary = RunSummary()
    business = db.get(Business, business_id)
    for booking in due:
        client = db.get(Client, booking.client_id)
        pet = db.get(Pet, booking.pet_id)
        service = db.get(Service, booking.service_id)
        token = secrets.token_urlsafe(16)  # unguessable, so links can't be poked at
        message = build_message(business, client, pet, service, booking, f"{BASE_URL}/r/{token}")
        channel, to = choose_channel(client)

        reminder = Reminder(
            business_id=business_id, booking_id=booking.id, token=token,
            channel=channel, to_address=to, message=message, created_at=now,
            status=ReminderStatus.skipped,
        )
        if channel is not None:
            try:
                sender.send(channel, to, message)
                reminder.status = ReminderStatus.sent
            except Exception as exc:  # one bad number shouldn't stop everyone else's reminders
                reminder.status = ReminderStatus.failed
                reminder.error = str(exc)

        db.add(reminder)
        setattr(summary, reminder.status.value, getattr(summary, reminder.status.value) + 1)
        summary.booking_ids.append(booking.id)

    db.commit()
    return summary
