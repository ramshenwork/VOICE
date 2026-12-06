"""
Ride analysis: turning GPS + motion samples into numbers that mean something.

Per ride:
  distance, time, moving vs stopped time, stops (traffic), average and top speed;
  launches from a standstill: 0-40 and 0-60 km/h times;
  harsh acceleration / braking events (from speed changes);
  bumpiness (how rough the road was, from the motion sensor);
  a smoothness index.

Across rides: group by fuel level, weekday or week and say whether a
difference is real or within the noise -- with a handful of rides most
differences are noise, and saying so is the point.

Physics: what a full tank *should* cost in acceleration, from the masses.

Honest limits: phone GPS updates about once a second and is a few metres off,
so single launch times are +-0.3 s or so. Comparisons get trustworthy over many
launches, not one.
"""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime

G = 9.80665
STOP_MS = 1.0             # below this (3.6 km/h) you're stopped
# Motorcycle thresholds: a brisk-but-normal bike launch is ~0.3-0.4 g, normal
# braking 0.2-0.35 g. Car telematics' 0.3 g would flag every green light.
HARSH_ACCEL_G = 0.45
HARSH_BRAKE_G = -0.45
FUEL_DENSITY = 0.745      # kg per litre of petrol
LAUNCH_SD_S = 0.4         # scatter of one phone-GPS 0-40 time
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def speed_series(gps: list[dict]) -> list[tuple[float, float]]:
    """(t, m/s), using the device's speed when it gives one, else position
    changes; lightly median-smoothed to kill GPS spikes."""
    pts = [p for p in gps if p.get("accuracy") is None or p["accuracy"] <= 50]
    out = []
    for i, p in enumerate(pts):
        v = p.get("speed")
        if v is None or v < 0:
            if i == 0:
                v = 0.0
            else:
                q = pts[i - 1]
                dt = p["t"] - q["t"]
                v = haversine_m(q["lat"], q["lon"], p["lat"], p["lon"]) / dt if dt > 0 else 0.0
        out.append((p["t"], float(v)))
    if len(out) >= 3:
        sm = [out[0]]
        for i in range(1, len(out) - 1):
            sm.append((out[i][0], sorted((out[i - 1][1], out[i][1], out[i + 1][1]))[1]))
        sm.append(out[-1])
        out = sm
    return out


def _cross_time(series, start, target):
    """First time after index `start` the speed reaches `target` (interpolated)."""
    for j in range(start + 1, len(series)):
        (t0, v0), (t1, v1) = series[j - 1], series[j]
        if v1 < v0 - 0.7:
            return None  # eased off: not one continuous launch
        if v1 >= target:
            if v1 == v0:
                return t1
            return t0 + (target - v0) / (v1 - v0) * (t1 - t0)
        if v1 < STOP_MS and j > start + 1:
            return None  # stopped again before getting there
    return None


def launches(series) -> list[dict]:
    """Standing starts and how long they took to reach 40 and 60 km/h."""
    out = []
    i = 0
    while i < len(series) - 1:
        if series[i][1] < STOP_MS <= series[i + 1][1]:
            # moment we left: interpolate the 1 m/s crossing
            (t0, v0), (t1, v1) = series[i], series[i + 1]
            t_go = t0 + (STOP_MS - v0) / (v1 - v0) * (t1 - t0) if v1 != v0 else t0
            t40 = _cross_time(series, i, 40 / 3.6)
            t60 = _cross_time(series, i, 60 / 3.6)
            # A real launch gets to 40 within 8 s; crawling up in traffic isn't one.
            if t40 is not None and t40 - t_go <= 8:
                out.append({"t": round(t_go, 2), "to40_s": round(t40 - t_go, 2),
                            "to60_s": round(t60 - t_go, 2) if t60 and t60 - t_go <= 15 else None})
        i += 1
    return out


def harsh_events(series) -> tuple[int, int, float, float]:
    """(harsh accelerations, harsh brakings, peak accel g, peak braking g)."""
    acc_n = brake_n = 0
    peak_a = peak_b = 0.0
    in_acc = in_brake = False
    for (t0, v0), (t1, v1) in zip(series, series[1:]):
        dt = t1 - t0
        if not 0.4 <= dt <= 3.0:
            in_acc = in_brake = False
            continue
        g = (v1 - v0) / dt / G
        peak_a, peak_b = max(peak_a, g), min(peak_b, g)
        if g >= HARSH_ACCEL_G and not in_acc:
            acc_n += 1
        if g <= HARSH_BRAKE_G and not in_brake:
            brake_n += 1
        in_acc, in_brake = g >= HARSH_ACCEL_G, g <= HARSH_BRAKE_G
    return acc_n, brake_n, peak_a, peak_b


def bumpiness(imu: list[dict], series) -> float | None:
    """RMS of the motion sensor's quick wobble while moving, in m/s^2. Higher =
    rougher road (or a stiffer ride). Comparable across your own rides."""
    if len(imu) < 20 or not series:
        return None
    moving = [(a, b) for (a, va), (b, _) in zip(series, series[1:]) if va >= 3]
    if not moving:
        return None
    mags, k = [], 0
    for s in imu:
        while k < len(moving) and moving[k][1] < s["t"]:
            k += 1
        if k < len(moving) and moving[k][0] <= s["t"] <= moving[k][1]:
            mags.append(math.sqrt(s["ax"] ** 2 + s["ay"] ** 2 + s["az"] ** 2))
    if len(mags) < 20:
        return None
    # subtract a running mean so slow accelerating/braking doesn't count as bumps
    w = 10
    hp = [m - _mean(mags[max(0, i - w):i + w + 1]) for i, m in enumerate(mags)]
    return round(math.sqrt(_mean([x * x for x in hp])), 3)


def summarise(gps: list[dict], imu: list[dict] | None = None) -> dict:
    series = speed_series(gps)
    if len(series) < 2:
        return {"ok": False, "reason": "not enough GPS points"}
    # Distance from speed x time, not from summing GPS positions: standing at a
    # signal, position jitter of a few metres a second would add phantom km.
    dist = sum((v0 + v1) / 2 * min(t1 - t0, 5.0)
               for (t0, v0), (t1, v1) in zip(series, series[1:]))
    duration = series[-1][0] - series[0][0]
    stopped = moving = 0.0
    stops = 0
    stop_start = None
    for (t0, v0), (t1, _) in zip(series, series[1:]):
        dt = min(t1 - t0, 5.0)
        if v0 < STOP_MS:
            stopped += dt
            stop_start = t0 if stop_start is None else stop_start
        else:
            if stop_start is not None and t0 - stop_start >= 3:
                stops += 1
            stop_start = None
            moving += dt
    la = launches(series)
    acc_n, brake_n, peak_a, peak_b = harsh_events(series)
    km = dist / 1000
    harsh_per_10km = (acc_n + brake_n) / km * 10 if km >= 0.5 else None
    smooth = None
    if harsh_per_10km is not None:
        smooth = round(max(0.0, 100 - 12 * harsh_per_10km), 0)
    return {
        "ok": True,
        "distance_km": round(km, 2),
        "duration_min": round(duration / 60, 1),
        "moving_min": round(moving / 60, 1),
        "stopped_min": round(stopped / 60, 1),
        "stopped_share": round(stopped / duration, 2) if duration else 0,
        "stops": stops,
        "avg_moving_kmh": round(dist / moving * 3.6, 1) if moving else 0,
        "top_kmh": round(max(v for _, v in series) * 3.6, 1),
        "launches": len(la),
        "to40_s": round(_mean([x["to40_s"] for x in la]), 2) if la else None,
        "to60_s": round(_mean([x["to60_s"] for x in la if x["to60_s"]]), 2)
        if any(x["to60_s"] for x in la) else None,
        "launch_list": la[:50],
        "harsh_accel": acc_n,
        "harsh_brake": brake_n,
        "harsh_per_10km": round(harsh_per_10km, 1) if harsh_per_10km is not None else None,
        "peak_accel_g": round(peak_a, 2),
        "peak_brake_g": round(peak_b, 2),
        "bumpiness": bumpiness(imu or [], series),
        "smoothness": smooth,
    }


# -- comparing rides ------------------------------------------------------------
METRICS = ("to40_s", "to60_s", "avg_moving_kmh", "stopped_share", "harsh_per_10km",
           "bumpiness", "smoothness")


def group_key(ride: dict, by: str) -> str:
    started = datetime.fromtimestamp(ride["started_at"])
    if by == "fuel":
        return ride.get("fuel") or "untagged"
    if by == "weekday":
        return WEEKDAYS[started.weekday()]
    if by == "week":
        y, w, _ = started.isocalendar()
        return f"{y}-W{w:02d}"
    if by == "time":
        h = started.hour
        return ("morning" if 5 <= h < 12 else "afternoon" if h < 17 else
                "evening" if h < 21 else "night")
    raise ValueError(by)


def compare(rides: list[dict], by: str) -> dict:
    """Mean, spread and count per group, plus launch-level stats for 0-40 so
    a few long rides don't count as one data point each."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rides:
        if r.get("summary", {}).get("ok"):
            groups[group_key(r, by)].append(r)
    table = {}
    for g, rs in groups.items():
        row = {"rides": len(rs)}
        for m in METRICS:
            vals = [r["summary"][m] for r in rs if r["summary"].get(m) is not None]
            if vals:
                row[m] = {"mean": round(_mean(vals), 2), "sd": round(_std(vals), 2),
                          "n": len(vals)}
        l40 = [x["to40_s"] for r in rs for x in r["summary"].get("launch_list", [])]
        if l40:
            row["launch_to40"] = {"mean": round(_mean(l40), 2), "sd": round(_std(l40), 2),
                                  "n": len(l40)}
        table[g] = row
    return {"by": by, "groups": table, "verdicts": _verdicts(table),
            "caveats": _confounders(groups, by)}


def _confounders(groups: dict[str, list[dict]], by: str) -> list[str]:
    """Are the groups like-for-like? If one group is mostly relaxed Sunday rides
    and the other rushed office commutes, the difference is the riding, not
    whatever we grouped by."""
    out = []
    mix = {}
    for g, rs in groups.items():
        days = [datetime.fromtimestamp(r["started_at"]).weekday() for r in rs]
        labels = [r.get("label") or "" for r in rs]
        mix[g] = {"weekend": sum(d >= 5 for d in days) / len(rs),
                  "label": max(set(labels), key=labels.count) if labels else ""}
    keys = list(mix)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if by != "weekday" and abs(mix[a]["weekend"] - mix[b]["weekend"]) >= 0.25:
                out.append(f"{a} and {b} aren't like-for-like: {mix[a]['weekend']:.0%} vs "
                           f"{mix[b]['weekend']:.0%} weekend rides. Riding mood and traffic "
                           f"differ on weekends, so part of any gap is that, not {by}.")
    return out


def _verdicts(table: dict) -> list[str]:
    """Pairwise: is the 0-40 difference bigger than the noise?"""
    keys = [k for k in table if "launch_to40" in table[k]]
    out = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            A, B = table[a]["launch_to40"], table[b]["launch_to40"]
            if A["n"] < 3 or B["n"] < 3:
                out.append(f"{a} vs {b}: too few launches to tell (need 3+ each, have "
                           f"{A['n']} and {B['n']}).")
                continue
            diff = A["mean"] - B["mean"]
            se = math.sqrt(A["sd"] ** 2 / A["n"] + B["sd"] ** 2 / B["n"]) or 1e-9
            real = abs(diff) > 2 * se
            faster = b if diff > 0 else a
            out.append(f"0-40: {a} {A['mean']}s vs {b} {B['mean']}s; "
                       + (f"{faster} is genuinely quicker by {abs(diff):.2f}s."
                          if real else f"the {abs(diff):.2f}s gap is within the noise "
                                       f"(±{2 * se:.2f}s)."))
    return out


# -- physics ----------------------------------------------------------------------
def fuel_effect(kerb_kg: float, tank_l: float, rider_kg: float,
                to40_s: float | None = None) -> dict:
    """What a full vs near-empty tank should change, from F = m a.

    Kerb weight is usually quoted with ~90% fuel, so full ~= kerb and near-empty
    ~= kerb minus ~85% of a tank. With the same engine force, time to a speed
    scales with total mass (ignoring air drag, which doesn't care about mass)."""
    fuel_kg = tank_l * FUEL_DENSITY
    m_full = kerb_kg + 0.1 * fuel_kg + rider_kg
    m_empty = m_full - 0.95 * fuel_kg
    ratio = m_full / m_empty
    out = {
        "fuel_mass_full_tank_kg": round(fuel_kg, 1),
        "total_mass_full_kg": round(m_full, 1),
        "total_mass_near_empty_kg": round(m_empty, 1),
        "mass_difference_kg": round(m_full - m_empty, 1),
        "acceleration_drop_full_vs_empty_pct": round((1 - 1 / ratio) * 100, 1),
        "explanation": "Same engine force, more mass, slightly slower: a = F / m. "
                       "Air drag doesn't change with fuel, so the gap is largest off the "
                       "line and shrinks at higher speed. It only shows on launches where "
                       "the engine is the limit; if you're easing the throttle or holding "
                       "back for grip, your right hand decides, not the fuel.",
    }
    if to40_s:
        extra = to40_s * (ratio - 1)
        out["expected_extra_0_40_s"] = round(extra, 2)
        # per-launch scatter of phone-GPS 0-40 timing (~0.4 s, measured in simulation);
        # a difference shows once it exceeds 2 standard errors: n > 8 sd^2 / diff^2
        need = math.ceil(8 * LAUNCH_SD_S ** 2 / max(extra, 1e-3) ** 2)
        out["launches_needed_per_tank_level"] = need
        out["can_you_measure_it"] = (
            f"About {extra:.2f} s, while a single phone-GPS launch time scatters by about "
            f"±{LAUNCH_SD_S} s. You'd need roughly {need} clean full-throttle launches on each "
            "tank level to see it. The physics is certain; measuring it with a phone is hard.")
    return out
