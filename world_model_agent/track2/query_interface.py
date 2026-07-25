"""
track2/query_interface.py
The Query Interface deliverable (D4): given a location name or frame
index, return the current structured world state. This is how judges
inspect your model.
"""

from core.world_model import WorldModel


def query_by_location(world: WorldModel, location: str) -> dict:
    return world.state_at(location.strip().lower())


def query_by_frame(world: WorldModel, frame_idx: int) -> dict:
    """Reconstruct 'what the model believed at that point in time' by
    walking each entity's history log up to frame_idx."""
    snapshot = {}
    for loc_name, loc in world.data["locations"].items():
        if loc.get("first_seen_frame") is not None and loc["first_seen_frame"] > frame_idx:
            continue

        entities_at_frame = {}
        for ent_name, ent in loc.get("entities", {}).items():
            past_obs = [h for h in ent["history"] if h["frame"] <= frame_idx]
            if past_obs:
                latest = past_obs[-1]
                entities_at_frame[ent_name] = {
                    "state": latest["state"],
                    "position": latest["position"],
                    "confidence": ent["confidence"] if ent["last_seen_frame"] <= frame_idx else "uncertain",
                }
        if entities_at_frame or (loc.get("first_seen_frame") or 0) <= frame_idx:
            snapshot[loc_name] = {
                "scene_type": loc.get("scene_type"),
                "entities": entities_at_frame,
            }
    return snapshot
