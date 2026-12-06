"""Riya's tools for the ride lens: looking through it, and analysing rides."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from lens.analysis import compare, fuel_effect
from lens.live import latest_frame
from lens.rides import FUEL_LEVELS, RideStore

from .base import Tool, ToolResult


class LookTool(Tool):
    name = "look"
    description = (
        "See through the user's camera lens (phone or helmet cam) right now and describe "
        "what's there. Use when they ask what you see, what's ahead, to read a sign, or "
        "about something in front of them. Only works while the lens is streaming. Never "
        "use it to tell them whether to squeeze through a gap or make a risky move."
    )

    def __init__(self, folder: Path, llm_cfg, model: str = "", describe=None):
        self.folder = folder
        self.llm_cfg = llm_cfg
        self.model = model
        self._describe = describe

    @property
    def input_schema(self) -> dict:
        return {"type": "object", "properties": {
            "question": {"type": "string",
                         "description": "What to look for, in the user's words."}}}

    def execute(self, question: str = "", **_) -> ToolResult:
        jpeg, status = latest_frame(self.folder)
        if jpeg is None:
            return self._fail("The lens isn't streaming right now (no recent frame).")
        describe = self._describe
        if describe is None:
            from lens.vision import describe
        try:
            seen = describe(jpeg, question, self.llm_cfg, self.model)
        except Exception as exc:
            return self._fail(f"Couldn't analyse the image: {str(exc)[:120]}")
        out = {"seen": seen}
        if status.get("kmh") is not None:
            out["speed_kmh"] = round(status["kmh"])
        return self._ok(out)


class RidesTool(Tool):
    name = "rides"
    description = (
        "The user's recorded motorcycle rides (GPS + motion sensor from the lens). Actions: "
        "'last' = summary of the latest ride; 'list' = recent rides; 'compare' with by = "
        "fuel | weekday | week | time to compare riding (0-40 / 0-60 km/h times, smoothness, "
        "harsh braking, traffic stops, road bumpiness) and say if differences are real or "
        "noise; 'physics' = what fuel load should change, from the bike's masses; 'tag' to "
        "set fuel (empty/low/half/full) or a label on a ride (default the latest)."
    )

    def __init__(self, store: RideStore, lens_cfg):
        self.store = store
        self.cfg = lens_cfg

    @property
    def input_schema(self) -> dict:
        return {"type": "object", "properties": {
            "action": {"type": "string", "enum": ["last", "list", "compare", "physics", "tag"]},
            "by": {"type": "string", "enum": ["fuel", "weekday", "week", "time"]},
            "fuel": {"type": "string", "enum": list(FUEL_LEVELS)},
            "label": {"type": "string"},
            "ride_id": {"type": "integer"},
        }, "required": ["action"]}

    def execute(self, action: str = "last", by: str = "fuel", fuel: str | None = None,
                label: str | None = None, ride_id: int | None = None, **_) -> ToolResult:
        if action == "list":
            return self._ok({"rides": [_brief(r) for r in self.store.rides(15)]})
        if action == "compare":
            rides = self.store.rides(200)
            if len(rides) < 2:
                return self._fail("Need at least two recorded rides to compare.")
            result = compare(rides, by)
            if by == "fuel":
                self._physics_check(result)
            return self._ok(result)
        if action == "physics":
            done = [r for r in self.store.rides(100) if r["summary"].get("to40_s")]
            base = (sum(r["summary"]["to40_s"] for r in done) / len(done)) if done else None
            return self._ok({"bike": self.cfg.bike_name, "rider_kg_assumed": self.cfg.rider_kg,
                             **fuel_effect(self.cfg.bike_kerb_kg, self.cfg.bike_tank_l,
                                           self.cfg.rider_kg, base)})
        if action == "tag":
            target = ride_id or (self.store.last_ride() or {}).get("id")
            if not target:
                return self._fail("No rides recorded yet.")
            if not self.store.tag(target, fuel=fuel, label=label):
                return self._fail("Nothing to change, or that fuel level isn't one of "
                                  "empty / low / half / full.")
            return self._ok({"tagged": _brief(self.store.ride(target))})
        ride = self.store.ride(ride_id) if ride_id else self.store.last_ride()
        if not ride:
            return self._fail("No rides recorded yet.")
        s = {k: v for k, v in ride["summary"].items() if k != "launch_list"}
        return self._ok({**_brief(ride), "summary": s})


    def _physics_check(self, result: dict) -> None:
        """Measured full-vs-light gaps far beyond what the mass can explain are
        riding style or traffic, and Riya should say so."""
        g = result["groups"]
        full = g.get("full", {}).get("launch_to40")
        light = (g.get("empty") or g.get("low") or {}).get("launch_to40")
        if not full or not light:
            return
        phys = fuel_effect(self.cfg.bike_kerb_kg, self.cfg.bike_tank_l, self.cfg.rider_kg,
                           full["mean"])
        expected = phys["expected_extra_0_40_s"]
        measured = round(full["mean"] - light["mean"], 2)
        result["physics_check"] = {"expected_full_slower_by_s": expected,
                                   "measured_full_slower_by_s": measured}
        if abs(measured) > 3 * max(expected, 0.03):
            result["bottom_line"] = (
                f"Fuel weight explains only about {expected:.2f}s. The other "
                f"{abs(measured) - expected:.2f}s of the {abs(measured):.2f}s gap is how you "
                "rode on those days, not the tank. This does NOT match the physics.")
            result["caveats"].append(
                f"Measured gap {measured:+.2f}s vs physics' {expected:.2f}s: far too big (or "
                "the wrong way round) for 9 kg of fuel. That's how you rode those days, "
                "not the tank.")


def _brief(r: dict) -> dict:
    s = r.get("summary") or {}
    return {"ride_id": r["id"],
            "when": datetime.fromtimestamp(r["started_at"]).strftime("%a %d %b, %I:%M %p"),
            "fuel": r["fuel"] or "untagged", "label": r["label"],
            "km": s.get("distance_km"), "minutes": s.get("duration_min"),
            "in_progress": r.get("ended_at") is None}
