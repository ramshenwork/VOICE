"""
Synthetic rides from a simple motorcycle physics model, for tests and demos.

Models a ~650 cc twin in city traffic: engine force limited by grip at low
speed and by power higher up, air drag and rolling resistance, signals and
traffic stops, a rider who is more or less aggressive, roads that are more or
less bumpy, and phone-grade sensor noise (1 Hz GPS, 25 Hz motion sensor).

    python -m lens.simulate            # print one simulated ride's summary
"""

from __future__ import annotations

import math
import random

from .analysis import FUEL_DENSITY, G

POWER_W = 35_000 * 0.85      # ~47 hp at the crank, minus drivetrain losses
ENGINE_N = 2_050             # first-gear thrust at the wheel (~52 Nm through ~13.6:1, 0.31 m tyre)
GRIP_G = 0.55                # most a road bike will put down before the front lifts / rear slips
CDA = 0.6                    # drag area of bike + upright rider, m^2
RHO = 1.2
CRR = 0.015
FUEL_LEFT = {"full": 1.0, "half": 0.5, "low": 0.2, "empty": 0.05, "": 0.5}
M_PER_DEG_LAT = 111_320.0


def total_mass(kerb_kg: float, tank_l: float, rider_kg: float, fuel: str) -> float:
    fuel_kg = tank_l * FUEL_DENSITY
    return kerb_kg - 0.9 * fuel_kg + FUEL_LEFT.get(fuel, 0.5) * fuel_kg + rider_kg


def simulate_ride(start_ts: float, fuel: str = "half", aggression: float = 0.7,
                  roughness: float = 1.0, minutes: float = 12, seed: int = 0,
                  kerb_kg: float = 211, tank_l: float = 12.5, rider_kg: float = 75,
                  lat: float = 17.385, lon: float = 78.486):
    """Returns (gps points, imu samples) shaped like what the lens page sends."""
    rng = random.Random(seed)
    m = total_mass(kerb_kg, tank_l, rider_kg, fuel)
    dt = 0.04
    t, v, x = 0.0, 0.0, 0.0
    heading = rng.uniform(0, 2 * math.pi)
    gps, imu = [], []
    next_gps = 0.0
    phase, target, wait_until = "wait", 0.0, rng.uniform(2, 8)
    end = minutes * 60
    while t < end:
        # rider decisions
        if phase == "wait" and t >= wait_until:
            phase, target = "go", rng.uniform(32, 62) / 3.6
        elif phase == "go" and v >= target:
            phase, cruise_until = "cruise", t + rng.uniform(15, 70)
        elif phase == "cruise" and t >= cruise_until:
            phase = "brake"
            brake_g = rng.choice([0.25, 0.3, 0.35]) if rng.random() > 0.15 * aggression \
                else 0.55
        elif phase == "brake" and v <= 0.05:
            v, phase, wait_until = 0.0, "wait", t + rng.uniform(4, 45)

        drag = 0.5 * RHO * CDA * v * v + CRR * m * G * (1 if v > 0 else 0)
        if phase == "go":
            # throttle sets engine force (mass-independent), grip caps it
            force = min(aggression * min(ENGINE_N, POWER_W / max(v, 1.0)), GRIP_G * m * G)
            a = (force - drag) / m
        elif phase == "cruise":
            a = (target - v) * 0.5 + rng.gauss(0, 0.15)
        elif phase == "brake":
            a = -brake_g * G - drag / m
        else:
            a = 0.0
        v = max(0.0, v + a * dt)
        x += v * dt
        t += dt
        heading += rng.gauss(0, 0.002)

        # 25 Hz motion sensor: forward accel + road vibration while moving
        bump = rng.gauss(0, 0.6 * roughness) if v > 1 else rng.gauss(0, 0.05)
        imu.append({"t": start_ts + t, "ax": a + rng.gauss(0, 0.08),
                    "ay": rng.gauss(0, 0.15), "az": bump})
        # 1 Hz GPS with metre-level noise
        if t >= next_gps:
            next_gps += 1.0
            north, east = x * math.cos(heading), x * math.sin(heading)
            gps.append({
                "t": start_ts + t,
                "lat": lat + (north + rng.gauss(0, 2.5)) / M_PER_DEG_LAT,
                "lon": lon + (east + rng.gauss(0, 2.5)) / (M_PER_DEG_LAT * math.cos(math.radians(lat))),
                "speed": max(0.0, v + rng.gauss(0, 0.25)), "acc": rng.uniform(3, 9),
                "heading": math.degrees(heading) % 360})
    return gps, imu


if __name__ == "__main__":
    import json
    import time

    from .analysis import summarise
    g, i = simulate_ride(time.time(), seed=1)
    print(json.dumps({k: v for k, v in summarise(g, i).items() if k != "launch_list"}, indent=2))
