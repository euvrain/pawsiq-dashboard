"""Where reminders actually go out.

Every sender has the same send(channel, to, message) method, so swapping in a
real provider (Twilio for texts, Resend or SendGrid for email) later is one new
class plus one line in get_sender(). Nothing else in the app has to change.
"""

import os
from typing import Protocol

from ..models import ReminderChannel


class Sender(Protocol):
    def send(self, channel: ReminderChannel, to: str, message: str) -> None:
        """Deliver the message, or raise an exception if it couldn't be sent."""


class ConsoleSender:
    """Prints reminders to the terminal. The default while developing."""

    def send(self, channel: ReminderChannel, to: str, message: str) -> None:
        print(f"\n--- {channel.value.upper()} to {to} ---\n{message}\n")


class OutboxSender:
    """Keeps reminders in a list instead of sending them. Used in tests."""

    def __init__(self, fail_for: set[str] | None = None):
        self.sent: list[tuple[ReminderChannel, str, str]] = []
        self.fail_for = fail_for or set()

    def send(self, channel: ReminderChannel, to: str, message: str) -> None:
        if to in self.fail_for:
            raise RuntimeError(f"Provider rejected {to}")
        self.sent.append((channel, to, message))


def get_sender() -> Sender:
    """FastAPI dependency. Pick the sender with the REMINDER_SENDER setting."""
    kind = os.getenv("REMINDER_SENDER", "console")
    if kind == "console":
        return ConsoleSender()
    raise RuntimeError(f"Unknown REMINDER_SENDER: {kind}")
