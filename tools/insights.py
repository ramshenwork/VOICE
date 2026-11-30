"""Lets Riya (and you) look at what she has learned about your moods and habits."""

from __future__ import annotations

from insights.engine import InsightEngine

from .base import Tool, ToolResult


class InsightsTool(Tool):
    name = "insights"
    description = (
        "What you've learned about the user's moods and habits from past conversations. "
        "Use 'mood' when they ask how they've been lately / how their week was / if they "
        "seem stressed. Use 'patterns' when they ask what you've noticed about them, their "
        "routine or habits. Use 'forget' ONLY when they explicitly ask you to delete or reset "
        "what you've learned about their moods and habits (it erases that history)."
    )

    def __init__(self, engine: InsightEngine):
        self.engine = engine

    @property
    def input_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["mood", "patterns", "forget"]},
                "days": {"type": "integer", "description": "For 'mood': how many days back (default 7)."},
            },
            "required": ["action"],
        }

    def execute(self, action: str = "patterns", days: int = 7, **_) -> ToolResult:
        if action == "forget":
            return self._ok({"forgotten_events": self.engine.forget()})
        total = self.engine.count()
        if action == "mood":
            return self._ok({
                "right_now": self.engine.current_state(),
                "by_day": self.engine.mood_by_day(max(1, min(int(days or 7), 60))),
                "note": "Estimated from words (and voice tone when using the mic). A guess, not a fact.",
            })
        found = self.engine.refresh()
        return self._ok({
            "patterns": [i["text"] for i in found],
            "conversations_analysed": total,
            "note": "" if found else "Not enough history yet; patterns show up after a week or two of use.",
        })
