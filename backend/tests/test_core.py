def book(client, p, pet, service, start="2026-12-15T10:00:00", **extra):
    return client.post(
        f"/businesses/{p['b']}/bookings",
        json={"client_id": p["client"]["id"], "pet_id": pet["id"],
              "service_id": service["id"], "start_at": start, **extra},
    )


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_booking_fills_end_time_and_price_from_service(client, paws):
    r = book(client, paws, paws["dog"], paws["walk"])
    assert r.status_code == 201
    data = r.json()
    assert data["end_at"] == "2026-12-15T10:30:00"
    assert data["price"] == 20
    assert data["status"] == "scheduled"


def test_cat_cannot_book_a_dog_walk(client, paws):
    r = book(client, paws, paws["cat"], paws["walk"])
    assert r.status_code == 422
    assert "cats" in r.json()["detail"]


def test_cat_can_book_a_drop_in(client, paws):
    assert book(client, paws, paws["cat"], paws["drop_in"]).status_code == 201


def test_end_before_start_is_rejected(client, paws):
    r = book(client, paws, paws["dog"], paws["walk"], end_at="2026-12-15T09:00:00")
    assert r.status_code == 422


def test_cancelling_records_when(client, paws):
    booking = book(client, paws, paws["dog"], paws["walk"]).json()
    r = client.patch(f"/businesses/{paws['b']}/bookings/{booking['id']}",
                     json={"status": "cancelled"})
    assert r.json()["status"] == "cancelled"
    assert r.json()["cancelled_at"] is not None


def test_recording_actual_minutes(client, paws):
    booking = book(client, paws, paws["dog"], paws["walk"]).json()
    r = client.patch(f"/businesses/{paws['b']}/bookings/{booking['id']}",
                     json={"status": "completed", "actual_minutes": 34})
    assert r.json()["actual_minutes"] == 34


def test_businesses_cannot_see_each_others_data(client, paws):
    other = client.post("/businesses", json={"name": "Other Groomer", "product": "groomiq"}).json()
    o = other["id"]

    # Other business sees no clients or bookings from All The Paws
    book(client, paws, paws["dog"], paws["walk"])
    assert client.get(f"/businesses/{o}/clients").json() == []
    assert client.get(f"/businesses/{o}/bookings").json() == []

    # And can't use All The Paws' client or pet in its own booking
    svc = client.post(f"/businesses/{o}/services",
                      json={"name": "Full Groom", "kind": "groom",
                            "duration_minutes": 90, "price": 85}).json()
    r = client.post(f"/businesses/{o}/bookings",
                    json={"client_id": paws["client"]["id"], "pet_id": paws["dog"]["id"],
                          "service_id": svc["id"], "start_at": "2026-12-15T10:00:00"})
    assert r.status_code == 404


def test_weekly_demand_endpoint(client, paws):
    book(client, paws, paws["dog"], paws["walk"], start="2026-12-08T10:00:00")
    book(client, paws, paws["dog"], paws["walk"], start="2026-12-10T10:00:00")
    cancelled = book(client, paws, paws["dog"], paws["walk"], start="2026-12-16T10:00:00").json()
    client.patch(f"/businesses/{paws['b']}/bookings/{cancelled['id']}", json={"status": "cancelled"})

    r = client.get(f"/businesses/{paws['b']}/analytics/weekly-demand",
                   params={"start": "2026-12-07", "end": "2026-12-20"})
    assert r.status_code == 200
    assert r.json() == [
        {"week_start": "2026-12-07", "bookings": 2},
        {"week_start": "2026-12-14", "bookings": 0},
    ]


def test_reschedule_keeps_history_and_length(client, paws):
    old = book(client, paws, paws["dog"], paws["walk"], start="2026-12-09T10:00:00").json()
    r = client.post(f"/businesses/{paws['b']}/bookings/{old['id']}/reschedule",
                    json={"start_at": "2026-12-16T14:00:00"})
    assert r.status_code == 201
    new = r.json()
    assert new["rescheduled_from_id"] == old["id"]
    assert new["end_at"] == "2026-12-16T14:30:00"  # same 30 minute length
    assert new["status"] == "scheduled"

    statuses = {b["id"]: b["status"] for b in client.get(f"/businesses/{paws['b']}/bookings").json()}
    assert statuses[old["id"]] == "rescheduled"


def test_cannot_reschedule_a_cancelled_booking(client, paws):
    old = book(client, paws, paws["dog"], paws["walk"]).json()
    client.patch(f"/businesses/{paws['b']}/bookings/{old['id']}", json={"status": "cancelled"})
    r = client.post(f"/businesses/{paws['b']}/bookings/{old['id']}/reschedule",
                    json={"start_at": "2026-12-20T10:00:00"})
    assert r.status_code == 409


def test_waived_fee_and_text_booking(client, paws):
    b = book(client, paws, paws["dog"], paws["walk"], source="text").json()
    assert b["source"] == "text"
    assert b["fee_waived"] is False
    r = client.patch(f"/businesses/{paws['b']}/bookings/{b['id']}",
                     json={"status": "no_show", "fee_waived": True})
    assert r.json()["fee_waived"] is True


def test_list_bookings_filters_by_date(client, paws):
    book(client, paws, paws["dog"], paws["walk"], start="2026-12-01T10:00:00")
    book(client, paws, paws["dog"], paws["walk"], start="2026-12-20T10:00:00")
    r = client.get(f"/businesses/{paws['b']}/bookings",
                   params={"start": "2026-12-10T00:00:00"})
    assert [b["start_at"][:10] for b in r.json()] == ["2026-12-20"]
