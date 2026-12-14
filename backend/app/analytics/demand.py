"""Weekly demand: the first building block of PawsIQ forecasting.

Before any model can predict next month's busy weeks, it needs a clean
history of how many bookings came in each week. That table is the target
variable for the forecasting model, so getting it right matters.

=== YOUR TURN, TAYLOR ===
Write weekly_demand() below so the tests in tests/test_demand.py pass.

    cd backend
    pytest tests/test_demand.py -v

Rules (the tests check every one):
  1. Weeks start on Monday.
  2. Return one row per week, from the week containing `start` through the
     week containing `end`, INCLUDING weeks with zero bookings. A forecasting
     model needs the zeros; a missing week looks like missing data, not a slow week.
  3. Only count bookings whose start_at date falls between start and end, inclusive.
  4. Cancelled bookings don't count. No-shows DO count, because the demand
     was real even though the client didn't show up.
  5. Rows are sorted oldest week first.

Hints:
  - some_date - timedelta(days=some_date.weekday()) gives that week's Monday.
  - A dict from Monday -> count, filled with zeros first, keeps rule 2 easy.
  - Delete the `raise NotImplementedError` line when you start.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta  # noqa: F401  (you'll want timedelta)

from ..models import BookingStatus


@dataclass(frozen=True)
class BookingRecord:
    """The two fields weekly_demand needs, so it can be tested without a database."""

    start_at: datetime
    status: BookingStatus


def weekly_demand(bookings: Iterable[BookingRecord], start: date, end: date) -> list[dict]:
    """Count bookings per week.

    Returns a list like:
        [{"week_start": date(2026, 12, 7), "bookings": 4},
         {"week_start": date(2026, 12, 14), "bookings": 0}]
    """
    raise NotImplementedError("Taylor's exercise: see the instructions at the top of this file")
