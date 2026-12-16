from datetime import datetime, timedelta

import pytest

from app.main import app
from app.reminders.senders import OutboxSender, get_sender


@pytest.fixture()
def outbox():
    box = OutboxSender(fail_for={"555-000-0000"})
    app.dependency_overrides[get_sender] = lambda: box
    yield box
    app.dependency_overrides.pop(get_sender, None)


def at(hours_from_now: float) -> str:
    return (datetime.now() + timedelta(hours=hours_from_now)).replace(microsecond=0).isoformat()


def new_client(client, b, name, phone=None, email=None):
    c = client.post(f"/businesses/{b}/clients",
                    json={"name": name, "phone": phone, "email": email}).json()
    pet = client.post(f"/businesses/{b}/pets",
                      json={"client_id": c["id"], "name": f"{name}'s dog", "species": "dog"}).json()
    return c, pet


def book(client, b, c, pet, service, hours_from_now):
    return client.post(f"/businesses/{b}/bookings",
                       json={"client_id": c["id"], "pet_id": pet["id"],
                             "service_id": service["id"], "start_at": at(hours_from_now)}).json()


def run(client, b):
    return client.post(f"/businesses/{b}/reminders/send-due").json()


def token_for(outbox, booking_index=-1):
    return outbox.sent[booking_index][2].rsplit("/r/", 1)[1].strip()


def test_texts_when_phone_emails_when_not_and_skips_when_neither(client, paws, outbox):
    b, walk = paws["b"], paws["walk"]
    ana, ana_dog = new_client(client, b, "Ana Lopez", phone="973-555-0101", email="ana@example.com")
    ben, ben_dog = new_client(client, b, "Ben", email="ben@example.com")
    cy, cy_dog = new_client(client, b, "Cy")
    for c, pet in [(ana, ana_dog), (ben, ben_dog), (cy, cy_dog)]:
        book(client, b, c, pet, walk, hours_from_now=5)

    summary = run(client, b)
    assert (summary["sent"], summary["skipped"], summary["failed"]) == (2, 1, 0)
    assert [(ch.value, to) for ch, to, _ in outbox.sent] == [
        ("sms", "973-555-0101"), ("email", "ben@example.com"),
    ]
    message = outbox.sent[0][2]
    assert message.startswith("Hi Ana! All The Paws reminder: Ana Lopez's dog's Dog Walk 30 min")
    assert "/r/" in message


def test_only_bookings_in_the_next_24_hours(client, paws, outbox):
    b, walk = paws["b"], paws["walk"]
    c, pet = new_client(client, b, "Dee", phone="973-555-0102")
    book(client, b, c, pet, walk, hours_from_now=-2)   # already happened
    soon = book(client, b, c, pet, walk, hours_from_now=20)
    book(client, b, c, pet, walk, hours_from_now=30)   # too far out

    assert run(client, b)["booking_ids"] == [soon["id"]]


def test_never_reminds_twice(client, paws, outbox):
    b = paws["b"]
    c, pet = new_client(client, b, "Eve", phone="973-555-0103")
    book(client, b, c, pet, paws["walk"], hours_from_now=3)
    assert run(client, b)["sent"] == 1
    assert run(client, b)["sent"] == 0
    assert len(outbox.sent) == 1


def test_no_reminder_for_cancelled_bookings(client, paws, outbox):
    b = paws["b"]
    c, pet = new_client(client, b, "Fay", phone="973-555-0104")
    booking = book(client, b, c, pet, paws["walk"], hours_from_now=3)
    client.patch(f"/businesses/{b}/bookings/{booking['id']}", json={"status": "cancelled"})
    assert run(client, b)["booking_ids"] == []


def test_one_failure_doesnt_stop_the_rest(client, paws, outbox):
    b = paws["b"]
    bad, bad_pet = new_client(client, b, "Gus", phone="555-000-0000")
    ok, ok_pet = new_client(client, b, "Hal", phone="973-555-0105")
    book(client, b, bad, bad_pet, paws["walk"], hours_from_now=2)
    book(client, b, ok, ok_pet, paws["walk"], hours_from_now=3)

    summary = run(client, b)
    assert (summary["sent"], summary["failed"]) == (1, 1)
    failed = [r for r in client.get(f"/businesses/{b}/reminders").json() if r["status"] == "failed"]
    assert "rejected" in failed[0]["error"]


def test_client_confirms_from_the_link(client, paws, outbox):
    b = paws["b"]
    c, pet = new_client(client, b, "Ivy", phone="973-555-0106")
    booking = book(client, b, c, pet, paws["walk"], hours_from_now=4)
    run(client, b)
    token = token_for(outbox)

    page = client.get(f"/r/{token}")
    assert page.status_code == 200
    assert "Ivy&#x27;s dog" in page.text  # names are escaped in the page
    assert "Confirm" in page.text

    # Just opening the page must not confirm anything (link scanners open links)
    assert client.get(f"/businesses/{b}/bookings").json()[0]["confirmed_at"] is None

    assert client.post(f"/r/{token}/confirm").status_code == 200
    saved = [x for x in client.get(f"/businesses/{b}/bookings").json() if x["id"] == booking["id"]][0]
    assert saved["confirmed_at"] is not None
    assert "confirmed" in client.get(f"/r/{token}").text


def test_cant_make_it_becomes_a_reschedule_request(client, paws, outbox):
    b = paws["b"]
    c, pet = new_client(client, b, "Jay", phone="973-555-0107")
    booking = book(client, b, c, pet, paws["walk"], hours_from_now=4)
    run(client, b)
    token = token_for(outbox)

    r = client.post(f"/r/{token}/cant-make-it", data={"note": "Thursday afternoon works"})
    assert r.status_code == 200
    saved = [x for x in client.get(f"/businesses/{b}/bookings").json() if x["id"] == booking["id"]][0]
    assert saved["reschedule_requested_at"] is not None
    assert saved["reschedule_note"] == "Thursday afternoon works"
    assert saved["status"] == "scheduled"  # the owner decides the new time

    owner_view = client.get(f"/businesses/{b}/reminders").json()[0]
    assert owner_view["reschedule_note"] == "Thursday afternoon works"


def test_bad_token_is_404(client):
    assert client.get("/r/not-a-real-token").status_code == 404
    assert client.post("/r/not-a-real-token/confirm").status_code == 404
