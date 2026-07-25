"""
agent.py
The agent is a pure function:  next_action = f(objective, world_slice)
It NEVER sees conversation history -- only whatever query_layer hands it.
"""

import re
import requests
import difflib

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma2:2b"

# Shared requests session — avoids TCP handshake overhead on every step
_SESSION = requests.Session()

# The game world only understands these three verbs and does EXACT string
# matching on room/item names -- "go to the bedroom" fails because the room
# is literally named "bedroom", not "to the bedroom". A 2B local model
# can't be trusted to always emit exact syntax, so we canonicalize common
# synonyms in the hint before it reaches the model, and normalize whatever
# the model outputs afterward.
_HINT_SYNONYMS = [
    (r"\bopen\b", "unlock"),
    (r"\bunlocks?\b", "unlock"),
    (r"\buse\b", "unlock"),          # "use the key" only ever means unlock here
    (r"\bgrab\b", "take"),
    (r"\bpick up\b", "take"),
    (r"\bpicks? up\b", "take"),
    (r"\bhead(?:s|ing)? to\b", "go to"),
    (r"\bwalk(?:s|ing)? to\b", "go to"),
    (r"\benter\b", "go to"),
    (r"\bmove to\b", "go to"),
]

_KEYWORD_CANONICAL = {
    "open": "unlock", "unlock": "unlock", "use": "unlock",
    "take": "take", "grab": "take",
    "go": "go", "head": "go", "enter": "go",
}


def _fix_typos(hint: str) -> str:
    """Catches misspellings of the game's core verbs (e.g. 'oen' -> 'open')
    before synonym replacement runs, so a fast-typed hint doesn't silently
    fail to canonicalize."""
    words = hint.split()
    fixed = []
    for w in words:
        bare = w.strip(".,!?")
        match = difflib.get_close_matches(bare, _KEYWORD_CANONICAL.keys(), n=1, cutoff=0.75)
        fixed.append(_KEYWORD_CANONICAL[match[0]] if match else w)
    return " ".join(fixed)


def _canonicalize_hint(hint: str) -> str:
    out = _fix_typos(hint.lower())
    for pattern, repl in _HINT_SYNONYMS:
        out = re.sub(pattern, repl, out)
    return out


def _known_rooms(context: dict) -> list:
    s = context.get("structural_slice", {})
    rooms = set(s.get("connections", []) or [])
    rooms.update((s.get("locked_exits", {}) or {}).keys())
    rooms.update((s.get("neighbor_preview", {}) or {}).keys())
    if s.get("current_location"):
        rooms.add(s["current_location"])
    return sorted(rooms, key=len, reverse=True)  # longer names first for substring matching


def _known_items(context: dict) -> list:
    s = context.get("structural_slice", {})
    items = set(s.get("current_location_items", []) or [])
    items.update(s.get("inventory", []) or [])
    return sorted(items, key=len, reverse=True)


def normalize_action(raw: str, context: dict) -> str:
    """Coerce a free-text action into the exact 'go <room>' / 'take <item>'
    / 'unlock' syntax the game engine requires, using the known rooms and
    items from the current world slice. This is a deterministic safety
    net underneath the LLM, not a replacement for it."""
    raw = (raw or "").strip().lower()
    rooms = _known_rooms(context)
    items = _known_items(context)

    m = re.match(r"^go\s+(.*)$", raw)
    if m:
        target = re.sub(r"^(to\s+|the\s+)+", "", m.group(1).strip()).strip()
        for room in rooms:
            if room == target or room in target:
                return f"go {room}"
        return f"go {target}" if target else raw

    m = re.match(r"^(?:take|grab|pick up)\s+(.*)$", raw)
    if m:
        target = re.sub(r"^(the\s+|a\s+|an\s+)+", "", m.group(1).strip()).strip()
        for item in items:
            if item == target or item in target or target in item:
                return f"take {item}"
        return f"take {target}" if target else raw

    if "unlock" in raw or "open" in raw:
        return "unlock"

    # last resort: the verb wasn't recognized at all -- see if a known
    # room or item name shows up anywhere in the text
    for room in rooms:
        if room in raw:
            return f"go {room}"
    for item in items:
        if item in raw:
            return f"take {item}"

    return raw


def choose_action(context: dict, hints: list = None) -> str:
    hints = hints or []
    latest_hint_block = ""
    canonical_latest = None
    if hints:
        canonical_latest = _canonicalize_hint(hints[-1])
        latest_hint_block = f'Instruction (do this now): "{canonical_latest}"'

    s = context['structural_slice']
    inv = s.get('inventory') or 'nothing'
    items = s.get('current_location_items') or []
    exits = s.get('connections') or []
    locked = s.get('locked_exits') or {}

    prompt = f"""Text adventure agent. One action only.
Objective: {context['objective']}
Location: {s.get('current_location')} | Items here: {items} | Exits: {exits} | Locked: {locked} | Carrying: {inv}
{latest_hint_block}
Valid: go <room> | take <item> | unlock
Action:"""

    try:
        resp = _SESSION.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "context": [],  # no memory between steps -- world model is the only state
                "options": {"temperature": 0.1, "num_predict": 12},
            },
            timeout=30,
        )
        raw = resp.json().get("response", "").strip().lower()
        # keep just the first line, strip quotes/punctuation
        raw_action = raw.splitlines()[0].strip().strip('"').strip("'").rstrip(".")
    except Exception:
        return "look"  # safe no-op fallback if the local model call fails

    action = normalize_action(raw_action, context)

    # If the model's output didn't normalize into a recognized verb at all,
    # fall back to executing the (canonicalized) hint directly -- it's
    # usually more literally actionable than whatever the model produced.
    if canonical_latest and not re.match(r"^(go|take|unlock)\b", action):
        hint_action = normalize_action(canonical_latest, context)
        if re.match(r"^(go|take|unlock)\b", hint_action):
            return hint_action

    return action
