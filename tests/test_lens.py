"""The ride lens: recording, analysis, physics, Riya's tools, and the feed."""

import json
import time

import pytest

from lens.analysis import compare, fuel_effect, launches, speed_series, summarise
from lens.live import LiveRide, latest_frame
from lens.rides import RideStore
from lens.simulate import simulate_ride
from tools.lens import LookTool, RidesTool

JPEG = b"\xff\xd8\xff\xe0" + b"0" * 200 + b"\xff\xd9"
T0 = 1_796_000_000.0  # a Monday morning


class Lens:
    bike_name, bike_kerb_kg, bike_tank_l, rider_kg = "GT 650", 211.0, 12.5, 75.0


@pytest.fixture
def store(tmp_path):
    return RideStore(tmp_path / "a.db", tmp_path / "lens")


# -- analysis ---------------------------------------------------------------------
def test_clean_launch_timed():
    # 0 -> 50 km/h at a steady 0.4 g, sampled at 1 Hz
    gps = [{"t": T0 + i, "lat": 17.0, "lon": 78.0, "speed": min(i * 3.92, 13.9),
            "acc": 5} for i in range(12)]
    gps = [{**g, "speed": 0.0} for g in gps[:3]] + [
        {**g, "speed": min((i) * 3.92, 13.9)} for i, g in enumerate(gps[3:])]
    la = launches(speed_series(gps))
    assert len(la) == 1
    assert la[0]["to40_s"] == pytest.approx(11.11 / 3.92, abs=0.4)


def test_simulated_ride_summary_is_sane():
    gps, imu = simulate_ride(T0, seed=1, minutes=10)
    s = summarise(gps, imu)
    assert s["ok"]
    assert 20 < s["avg_moving_kmh"] < 60          # city traffic, not 159 km/h
    assert s["top_kmh"] < 70
    assert s["launches"] >= 3 and 1.5 < s["to40_s"] < 5
    assert s["stops"] >= 3 and 0.1 < s["stopped_share"] < 0.7
    assert s["bumpiness"] is not None


def test_bumpier_roads_score_bumpier():
    smooth = summarise(*simulate_ride(T0, seed=2, roughness=0.3, minutes=6))
    rough = summarise(*simulate_ride(T0, seed=2, roughness=2.0, minutes=6))
    assert rough["bumpiness"] > smooth["bumpiness"] * 2


def test_gps_jitter_while_stopped_adds_no_distance():
    gps = [{"t": T0 + i, "lat": 17.0 + (i % 2) * 3e-5, "lon": 78.0, "speed": 0.0, "acc": 5}
           for i in range(120)]  # two minutes at a signal, position bouncing ~3 m
    assert summarise(gps)["distance_km"] == 0


def test_too_little_data():
    assert summarise([])["ok"] is False


def test_compare_says_noise_when_it_is():
    rides = []
    for i, fuel in enumerate(["full", "empty"] * 3):
        gps, imu = simulate_ride(T0 + i * 86400, fuel=fuel, seed=i, minutes=8)
        rides.append({"started_at": T0 + i * 86400, "fuel": fuel, "summary": summarise(gps, imu)})
    out = compare(rides, "fuel")
    assert set(out["groups"]) == {"full", "empty"}
    assert out["groups"]["full"]["rides"] == 3
    assert out["verdicts"] and ("noise" in out["verdicts"][0] or "too few" in out["verdicts"][0]
                                or "quicker" in out["verdicts"][0])
    assert set(compare(rides, "weekday")["groups"]) <= {"Mon", "Tue", "Wed", "Thu", "Fri",
                                                        "Sat", "Sun"}


def test_fuel_physics():
    f = fuel_effect(211, 12.5, 75, to40_s=2.7)
    assert f["fuel_mass_full_tank_kg"] == pytest.approx(9.3, abs=0.1)
    assert 2.5 < f["acceleration_drop_full_vs_empty_pct"] < 3.5
    assert 0.05 < f["expected_extra_0_40_s"] < 0.12
    assert f["launches_needed_per_tank_level"] > 50  # honest: hard to measure with a phone


# -- recording ----------------------------------------------------------------------
def test_live_ride_records_and_summarises(store, tmp_path):
    clock = [T0]
    live = LiveRide(store, tmp_path / "lens", frame_every_s=2, clock=lambda: clock[0])
    rid = live.handle_text({"type": "start", "fuel": "full", "label": "office"})["ride_id"]
    gps, imu = simulate_ride(T0, seed=3, minutes=4)
    for k in range(0, len(gps), 30):
        out = live.handle_text({"type": "samples", "gps": gps[k:k + 30],
                                "imu": [s for s in imu if gps[k]["t"] <= s["t"] < gps[min(k + 30, len(gps) - 1)]["t"]]})
        assert out["type"] == "live"
    for i in range(5):
        clock[0] += 1
        live.handle_frame(JPEG)
    live.handle_frame(b"not a jpeg")
    res = live.handle_text({"type": "stop"})
    assert res["summary"]["ok"] and res["summary"]["frames"] == 3  # every 2 s of 5 s
    ride = store.ride(rid)
    assert ride["fuel"] == "full" and ride["label"] == "office" and ride["ended_at"]
    assert len(store.frames(rid)) == 3
    jpeg, status = latest_frame(tmp_path / "lens", clock=lambda: clock[0] + 1)
    assert jpeg == JPEG and status["frame_at"] == clock[0]
    assert latest_frame(tmp_path / "lens", clock=lambda: clock[0] + 60)[0] is None  # stale


def test_bad_samples_are_ignored(store):
    rid = store.start()
    assert store.add_gps(rid, [{"t": 1, "lat": 999, "lon": 0}, {"lat": 1}, {"t": 1, "lat": 1,
                                                                            "lon": 2}]) == 1
    assert store.add_imu(rid, [{"t": 1, "ax": "x"}]) == 0
    assert not store.tag(rid, fuel="overflowing")


# -- Riya's tools ---------------------------------------------------------------------
def _seed(store, n=4):
    for i in range(n):
        fuel = "full" if i % 2 else "empty"
        rid = store.start(fuel=fuel, at=T0 + i * 86400)
        gps, imu = simulate_ride(T0 + i * 86400, fuel=fuel, seed=i, minutes=6)
        store.add_gps(rid, gps)
        store.finish(rid, summarise(gps, imu), at=T0 + i * 86400 + 360)


def test_rides_tool(store):
    tool = RidesTool(store, Lens())
    assert not tool.execute(action="last").ok
    _seed(store)
    last = tool.execute(action="last").to_model_payload()
    assert "launch_list" not in json.dumps(last) and "distance_km" in json.dumps(last)
    assert len(tool.execute(action="list").to_model_payload()["result"]["rides"]) == 4
    cmp_ = tool.execute(action="compare", by="fuel").to_model_payload()["result"]
    assert set(cmp_["groups"]) == {"full", "empty"}
    phys = tool.execute(action="physics").to_model_payload()["result"]
    assert phys["expected_extra_0_40_s"] > 0
    assert tool.execute(action="tag", fuel="half", label="Sunday ride").ok
    assert store.last_ride()["fuel"] == "half"


def test_look_tool(tmp_path):
    folder = tmp_path / "lens"
    seen = []

    def fake_describe(jpeg, question, cfg, model):
        seen.append((jpeg, question))
        return "A red signal ahead, two autos waiting."

    tool = LookTool(folder, llm_cfg=None, describe=fake_describe)
    assert not tool.execute(question="what's ahead").ok  # lens not streaming
    folder.mkdir()
    (folder / "latest.jpg").write_bytes(JPEG)
    (folder / "latest.json").write_text(json.dumps({"frame_at": time.time(), "kmh": 23.4}))
    out = tool.execute(question="what's ahead").to_model_payload()["result"]
    assert out == {"seen": "A red signal ahead, two autos waiting.", "speed_kmh": 23}
    assert seen == [(JPEG, "what's ahead")]


# -- the feed over the network ---------------------------------------------------------
def test_lens_websocket_end_to_end(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import server.app as web
    from server.auth import COOKIE, Auth, hash_password

    monkeypatch.setattr(web, "auth", Auth(password_hash=hash_password("p" * 12, 1000),
                                          secret="s" * 40))
    rides = RideStore(tmp_path / "a.db", tmp_path / "lens")
    monkeypatch.setattr(web, "ride_store", rides)
    monkeypatch.setattr(web, "LENS_DIR", tmp_path / "lens")
    c = TestClient(web.app)
    assert c.get("/lens", follow_redirects=False).status_code == 303  # login first
    c.post("/api/login", json={"password": "p" * 12})
    assert c.get("/lens").status_code == 200
    gps, imu = simulate_ride(T0, seed=5, minutes=3)
    headers = {"Cookie": f"{COOKIE}={c.cookies[COOKIE]}", "Origin": "http://testserver"}
    with c.websocket_connect("/ws/lens", headers=headers) as ws:
        ws.send_text(json.dumps({"type": "start", "fuel": "low"}))
        assert ws.receive_json()["type"] == "started"
        ws.send_text(json.dumps({"type": "samples", "gps": gps, "imu": imu[:4000]}))
        assert ws.receive_json()["type"] == "live"
        ws.send_bytes(JPEG)
        ws.send_text(json.dumps({"type": "stop"}))
        summary = ws.receive_json()
    assert summary["type"] == "summary" and summary["summary"]["ok"]
    assert c.get("/api/rides").json()["rides"][0]["fuel"] == "low"
    # without a session the feed is refused
    c.cookies.clear()
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with c.websocket_connect("/ws/lens", headers={"Origin": "http://testserver"}):
            pass


def test_unlike_rides_are_flagged(store):
    # full-tank rides are rushed weekday commutes, empty-tank rides relaxed Sundays
    from datetime import datetime as dt
    monday = dt(2026, 11, 16, 9, 0).timestamp()
    sunday = dt(2026, 11, 22, 8, 0).timestamp()
    for i in range(3):
        for fuel, ts, aggression in (("full", monday + i * 86400, 0.8),
                                     ("empty", sunday + i * 7 * 86400, 0.5)):
            rid = store.start(fuel=fuel, at=ts)
            gps, imu = simulate_ride(ts, fuel=fuel, aggression=aggression, seed=i, minutes=8)
            store.finish(rid, summarise(gps, imu), at=ts + 480)
    from datetime import datetime
    assert datetime.fromtimestamp(sunday).weekday() >= 5
    out = RidesTool(store, Lens()).execute(action="compare", by="fuel").to_model_payload()["result"]
    assert any("like-for-like" in c for c in out["caveats"])
    assert "physics_check" in out


def test_live_ride_uses_its_own_clock(store, tmp_path):
    live = LiveRide(store, tmp_path / "lens", clock=lambda: T0)
    rid = live.handle_text({"type": "start"})["ride_id"]
    assert store.ride(rid)["started_at"] == T0
