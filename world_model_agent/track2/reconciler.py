"""
track2/reconciler.py
Merges a single frame's extraction into the SHARED core WorldModel
(same class Track 1 uses -- see core/world_model.py).

This is the State Reconciliation deliverable (D4):
 - matches the frame to a known location (or creates a new one)
 - for each entity: create it, reinforce it (unchanged, seen again), or
   correct it (state/position changed since last sighting)
 - a single "uncertain" reading is never allowed to silently overwrite an
   entity the model has already confirmed across several prior frames --
   that gets logged as a skipped/held conflict instead, waiting for a
   second confirming observation.
"""

from core.world_model import WorldModel

LOCATION_ALIASES = {
    # indoor rooms
    "living room": "living room",
    "the living room": "living room",
    "lounge": "living room",
    "sitting room": "living room",
    "bedroom": "bedroom",
    "the bedroom": "bedroom",
    "master bedroom": "bedroom",
    "kitchen": "kitchen",
    "the kitchen": "kitchen",
    "dining room": "dining room",
    "the dining room": "dining room",
    "bathroom": "bathroom",
    "the bathroom": "bathroom",
    "hallway": "hallway",
    "the hallway": "hallway",
    "corridor": "hallway",
    "office": "office",
    "the office": "office",
    "study": "study",
    "the study": "study",
    "garage": "garage",
    "the garage": "garage",
    # outdoor
    "outdoor": "outdoor",
    "outside": "outdoor",
    "street": "outdoor",
    "garden": "outdoor",
    "yard": "outdoor",
    # fallbacks moondream commonly outputs
    "indoor": "unknown",
    "indoor kitchen": "kitchen",
    "indoor bedroom": "bedroom",
    "indoor living room": "living room",
    "indoor office": "office",
    "indoor hallway": "hallway",
    "outdoor street": "outdoor",
}


def normalize_location(name: str) -> str:
    name = (name or "unknown").strip().lower()
    return LOCATION_ALIASES.get(name, name)


def reconcile_frame(world: WorldModel, frame_idx: int, extraction: dict) -> dict:
    report = {"frame": frame_idx, "location": None, "created": [], "updated": [], "reinforced": [], "skipped": []}

    if extraction.get("frame_uncertain") and not extraction.get("entities") and extraction.get("error"):
        reason = extraction.get("error")
        report["skipped"].append(f"frame failed: {reason}")
        report["error"] = reason
        return report

    location = normalize_location(extraction.get("location_guess"))
    scene_type = extraction.get("scene_type", "unknown")
    world.ensure_location(location, scene_type=scene_type, frame_idx=frame_idx)
    report["location"] = location

    for entity in extraction.get("entities", []):
        name = entity.get("name")
        if not name:
            continue
        state = entity.get("state", "unknown")
        position = entity.get("position", "unknown")
        confidence = entity.get("confidence", "uncertain")
        result = world.upsert_entity(location, name, state, position, confidence, frame_idx)
        report[result].append(name)

    return report
