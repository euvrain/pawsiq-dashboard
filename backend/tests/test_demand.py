"""Tests for weekly_demand (app/analytics/demand.py)."""

from datetime import date, datetime

from app.analytics.demand import BookingRecord, weekly_demand
from app.models import BookingStatus as S


def rec(day: str, status=S.completed, hour=10):
    return BookingRecord(start_at=datetime.fromisoformat(f"{day}T{hour:02d}:00"), status=status)


def test_counts_bookings_in_one_week():
    # Dec 14, 2026 is a Monday
    bookings = [rec("2026-12-14"), rec("2026-12-16"), rec("2026-12-20")]
    assert weekly_demand(bookings, date(2026, 12, 14), date(2026, 12, 20)) == [
        {"week_start": date(2026, 12, 14), "bookings": 3},
    ]


def test_weeks_start_on_monday():
    # Sunday Dec 13 belongs to the week of Monday Dec 7
    bookings = [rec("2026-12-13"), rec("2026-12-14")]
    assert weekly_demand(bookings, date(2026, 12, 7), date(2026, 12, 20)) == [
        {"week_start": date(2026, 12, 7), "bookings": 1},
        {"week_start": date(2026, 12, 14), "bookings": 1},
    ]


def test_empty_weeks_are_zero_not_missing():
    bookings = [rec("2026-11-30"), rec("2026-12-14")]
    result = weekly_demand(bookings, date(2026, 11, 30), date(2026, 12, 20))
    assert result == [
        {"week_start": date(2026, 11, 30), "bookings": 1},
        {"week_start": date(2026, 12, 7), "bookings": 0},
        {"week_start": date(2026, 12, 14), "bookings": 1},
    ]


def test_cancelled_dont_count_but_no_shows_do():
    bookings = [
        rec("2026-12-14", S.completed),
        rec("2026-12-15", S.cancelled),
        rec("2026-12-16", S.no_show),
        rec("2026-12-17", S.scheduled),
    ]
    assert weekly_demand(bookings, date(2026, 12, 14), date(2026, 12, 20)) == [
        {"week_start": date(2026, 12, 14), "bookings": 3},
    ]


def test_reschedule_counts_once_in_the_new_week():
    # A Dec 9 walk moved to Dec 16: only the new booking should count
    bookings = [rec("2026-12-09", S.rescheduled), rec("2026-12-16", S.scheduled)]
    assert weekly_demand(bookings, date(2026, 12, 7), date(2026, 12, 20)) == [
        {"week_start": date(2026, 12, 7), "bookings": 0},
        {"week_start": date(2026, 12, 14), "bookings": 1},
    ]


def test_ignores_bookings_outside_the_range():
    # Range is Wed Dec 16 through Fri Dec 18
    bookings = [rec("2026-12-14"), rec("2026-12-17"), rec("2026-12-19")]
    assert weekly_demand(bookings, date(2026, 12, 16), date(2026, 12, 18)) == [
        {"week_start": date(2026, 12, 14), "bookings": 1},
    ]


def test_end_date_is_inclusive_even_late_at_night():
    bookings = [rec("2026-12-20", hour=23)]
    assert weekly_demand(bookings, date(2026, 12, 14), date(2026, 12, 20)) == [
        {"week_start": date(2026, 12, 14), "bookings": 1},
    ]


def test_sorted_oldest_first_even_if_input_is_shuffled():
    bookings = [rec("2026-12-21"), rec("2026-12-07"), rec("2026-12-14")]
    weeks = [w["week_start"] for w in weekly_demand(bookings, date(2026, 12, 7), date(2026, 12, 27))]
    assert weeks == [date(2026, 12, 7), date(2026, 12, 14), date(2026, 12, 21)]


def test_no_bookings_still_returns_the_weeks():
    assert weekly_demand([], date(2026, 12, 14), date(2026, 12, 27)) == [
        {"week_start": date(2026, 12, 14), "bookings": 0},
        {"week_start": date(2026, 12, 21), "bookings": 0},
    ]
