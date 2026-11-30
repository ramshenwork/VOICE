"""Coarse topic of an utterance, from the tools it triggered and its words."""

from __future__ import annotations

import re

TOOL_TOPICS = {
    "get_weather": "weather", "weather": "weather",
    "query_expenses": "money", "personal_data": "money", "log_expense": "money",
    "remember": "memory", "memory": "memory", "notes": "notes", "preferences": "memory",
    "calculate": "maths", "dates": "planning", "think": "planning", "knowledge": "projects",
    "home": "home", "insights": "self",
}

KEYWORDS: dict[str, tuple[str, ...]] = {
    "work": ("work", "office", "meeting", "boss", "manager", "client", "job", "salary",
             "deadline", "standup", "email", "project", "colleague", "team", "interview",
             "presentation", "report", "sprint", "deploy", "bug", "code", "coding"),
    "health": ("gym", "workout", "run", "running", "sleep", "slept", "diet", "doctor",
               "headache", "sick", "medicine", "weight", "exercise", "yoga", "walk", "water"),
    "food": ("eat", "food", "lunch", "dinner", "breakfast", "hungry", "order", "biryani",
             "pizza", "coffee", "chai", "cook", "restaurant", "swiggy", "zomato", "snack"),
    "money": ("spent", "spend", "money", "rupees", "budget", "expense", "salary", "save",
              "savings", "invest", "emi", "rent", "bill", "pay", "paid", "cost", "price"),
    "fun": ("movie", "movies", "song", "music", "game", "games", "netflix", "show",
            "series", "anime", "party", "trip", "travel", "youtube", "cricket", "match"),
    "people": ("mom", "dad", "mother", "father", "sister", "brother", "friend", "friends",
               "girlfriend", "boyfriend", "wife", "husband", "family", "birthday"),
    "planning": ("plan", "tomorrow", "schedule", "remind", "reminder", "weekend", "today",
                 "tonight", "week", "next", "should", "decide", "priority", "priorities"),
    "learning": ("learn", "learning", "course", "study", "exam", "book", "read", "tutorial",
                 "practice", "skill"),
    "home": ("light", "lights", "fan", "ac", "tv", "door", "lamp", "switch", "room",
             "temperature", "geyser", "plug"),
}

_WORD = re.compile(r"[a-z']+")


def topic_of(text: str, tools: list[str] | None = None) -> str:
    for t in tools or []:
        if t in TOOL_TOPICS:
            return TOOL_TOPICS[t]
    words = _WORD.findall((text or "").lower())
    best, score = "chat", 0
    for topic, keys in KEYWORDS.items():
        s = sum(1 for w in words if w in keys)
        if s > score:
            best, score = topic, s
    return best


STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "about", "my", "me", "i",
    "is", "was", "what", "did", "do", "any", "all", "that", "this", "with", "it", "you",
    "your", "from", "riya", "can", "could", "would", "will", "just", "like", "so", "how",
    "are", "be", "at", "have", "has", "had", "im", "i'm", "it's", "its", "there", "they",
    "we", "our", "us", "he", "she", "him", "her", "them", "then", "than", "but", "if",
    "not", "no", "yes", "yeah", "ok", "okay", "hey", "please", "tell", "get", "got", "go",
    "going", "want", "need", "know", "think", "one", "some", "much", "many", "very",
    "really", "also", "too", "up", "out", "now", "when", "where", "why", "who", "which",
    "been", "being", "were", "am", "does", "doing", "make", "let", "lets", "let's", "say",
    "said", "hmm", "uh", "um", "right", "well", "oh", "haan", "hai", "kya", "toh", "na",
}


def keywords(text: str, limit: int = 8) -> list[str]:
    seen = []
    for w in _WORD.findall((text or "").lower()):
        if len(w) > 2 and w not in STOP and w not in seen:
            seen.append(w)
    return seen[:limit]
