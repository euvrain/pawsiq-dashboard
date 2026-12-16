"""Weekly demand: the first building block of PawsIQ forecasting.

Before any model can predict next month's busy weeks, it needs a clean
history of how many bookings came in each week. That table is the target
variable for the forecasting model, so getting it right matters.

Rules (tests/test_demand.py checks every one):
  1. Weeks start on Monday.
  2. Return one row per week, from the week containing `start` through the
     week containing `end`, INCLUDING weeks with zero bookings. A forecasting
     model needs the zeros; a missing week looks like missing data, not a slow week.
  3. Only count bookings whose start_at date falls between start and end, inclusive.
  4. Cancelled bookings don't count. No-shows DO count, because the demand
     was real even though the client didn't show up. Rescheduled bookings
     don't count either, because the replacement booking already does.
  5. Rows are sorted oldest week first.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from ..models import BookingStatus


@dataclass(frozen=True)
class BookingRecord:
    """The two fields weekly_demand needs, so it can be tested without a database."""

    start_at: datetime
    status: BookingStatus


# Cancelled = the visit didn't happen. Rescheduled = it moved, and its
# replacement booking is counted instead, so counting both would double it.
NOT_DEMAND = {BookingStatus.cancelled, BookingStatus.rescheduled}


def week_start(day: date) -> date:
    """The Monday of the week that `day` falls in.

    weekday() is 0 for Monday through 6 for Sunday, so stepping back that
    many days always lands on Monday.
    """
    return day - timedelta(days=day.weekday())


def weekly_demand(bookings: Iterable[BookingRecord], start: date, end: date) -> list[dict]:
    """Count bookings per week.

    Returns a list like:
        [{"week_start": date(2026, 12, 7), "bookings": 4},
         {"week_start": date(2026, 12, 14), "bookings": 0}]
    """
    # Step 1 (rule 2): build every week in the range first, all at zero.
    # Doing this before counting is what guarantees empty weeks show up as 0.
    counts: dict[date, int] = {}
    week = week_start(start)
    while week <= end:
        counts[week] = 0
        week += timedelta(weeks=1)

    # Step 2: count each booking that should count.
    for booking in bookings:
        day = booking.start_at.date()  # drop the time, so 11pm on `end` still counts (rule 3)
        if not (start <= day <= end):
            continue  # outside the range (rule 3)
        if booking.status in NOT_DEMAND:
            continue  # no-shows fall through and count (rule 4)
        counts[week_start(day)] += 1  # rule 1: file it under that week's Monday

    # Step 3 (rule 5): sort by week, oldest first.
    return [{"week_start": wk, "bookings": n} for wk, n in sorted(counts.items())]
