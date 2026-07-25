"""
extractor.py
Turns the game's raw text response into structured facts.

Two modes:
 1. rule_based_extract  -- fast, deterministic, good for a custom env
    where you control the text format. Use this to demo reliably.
 2. llm_extract          -- calls a local Ollama model to parse arbitrary
    text (needed for TextWorld/Frotz where phrasing varies).

Both return the same shape:
{
  "room_name": str | None,
  "items_here": [str, ...],
  "exits_mentioned": [str, ...],
  "locked": bool | None,
  "uncertain": bool
}
"""

import json
import re
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma2:2b"

_SESSION = requests.Session()


# Each room's description always OPENS with one of these phrases in our
# custom game_env. Matching on the opening phrase (rather than a bare
# substring anywhere in the text) avoids misidentifying the current room
# when a *different* room's name is mentioned as an exit, e.g. "A small
# bedroom... A door leads back to the hallway" should extract "bedroom",
# not "hallway".
ROOM_ENTRY_PREFIXES = {
    "hallway": "you are in a dim hallway",
    "kitchen": "a dusty kitchen",
    "bedroom": "a small bedroom",
    "study": "a quiet study",
}


def rule_based_extract(text: str, known_rooms: list) -> dict:
    text_lower = text.lower().strip()

    room_name = None
    for r, prefix in ROOM_ENTRY_PREFIXES.items():
        if text_lower.startswith(prefix):
            room_name = r
            break

    items_here = []
    if "knife" in text_lower:
        items_here.append("knife")
    if "golden key" in text_lower:
        items_here.append("golden key")

    # Only trust exit mentions when we're confident about which room they
    # belong to (i.e. we just got a full room description).
    exits_mentioned = []
    if room_name:
        exits_mentioned = [r for r in known_rooms if r in text_lower and r != room_name]

    locked = "locked" in text_lower

    return {
        "room_name": room_name,
        "items_here": items_here,
        "exits_mentioned": exits_mentioned,
        "locked": locked,
        "uncertain": room_name is None,
    }


def llm_extract(text: str) -> dict:
    """Fallback for environments with unpredictable phrasing (TextWorld/Frotz)."""
    prompt = f"""You are a strict information extractor for a text adventure game.
Given the game's text output, output ONLY valid JSON (no prose, no markdown fences)
with this exact schema:

{{
  "room_name": string or null,
  "items_here": list of strings,
  "exits_mentioned": list of strings,
  "locked": true/false/null,
  "uncertain": true/false
}}

Set "uncertain" to true if you are not confident about the room name.

Game text:
\"\"\"{text}\"\"\"

JSON:"""

    try:
        resp = _SESSION.post(
            OLLAMA_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.0, "num_predict": 80}},
            timeout=30,
        )
        raw = resp.json().get("response", "").strip()
        raw = re.sub(r"^```json|```$", "", raw).strip()
        return json.loads(raw)
    except Exception as e:
        # fail safe: mark everything uncertain rather than guessing
        return {
            "room_name": None,
            "items_here": [],
            "exits_mentioned": [],
            "locked": None,
            "uncertain": True,
            "error": str(e),
        }
