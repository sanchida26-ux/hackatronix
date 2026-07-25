"""
core/world_model.py
ONE structured store shared by both tracks. This is the point the
problem statement itself makes: "A clean world model that works in text
will translate directly to Track 2 -- you are only replacing the
extractor." Track 1 and Track 2 both write into and read from this same
class; only their Extractor + Updater/Reconciler differ.

Schema (fields are populated as relevant -- Track 1 mostly uses
connections/items/inventory/locked_exits; Track 2 mostly uses
entities/scene_type/first_seen_frame):

{
  "locations": {
    "<name>": {
      "visited": bool,
      "connections": [name, ...],          # Track 1: room graph edges
      "items": [item, ...],                # Track 1: simple item list
      "locked_exits": {exit_name: bool},   # Track 1
      "scene_type": str | None,            # Track 2: e.g. "indoor kitchen"
      "entities": {                        # Track 2: rich, confidence-tracked
         "<entity_name>": {
            "state": str, "position": str, "confidence": "certain"|"uncertain",
            "last_seen_frame": int, "times_observed": int,
            "history": [{"frame": int, "state": str, "position": str}, ...]
         }
      },
      "first_seen_frame": int | None,
      "last_seen_frame": int | None,
      "notes": [str, ...]                  # shared: uncertainty / unresolved observations
    }
  },
  "inventory": [item, ...],   # Track 1 only
  "current_location": str     # Track 1 only (Track 2 has no "current" -- it just observes)
}
"""

import json

CONFIDENCE_UPGRADE_THRESHOLD = 3  # consistent sightings before an entity becomes "certain"


class WorldModel:
    def __init__(self):
        self.data = {
            "locations": {},
            "inventory": [],
            "current_location": None,
        }

    # ---------- shared ----------

    def ensure_location(self, name: str, scene_type: str = None, frame_idx: int = None):
        if name not in self.data["locations"]:
            self.data["locations"][name] = {
                "visited": False,
                "connections": [],
                "items": [],
                "locked_exits": {},
                "scene_type": scene_type,
                "entities": {},
                "first_seen_frame": frame_idx,
                "last_seen_frame": frame_idx,
                "notes": [],
            }
        else:
            loc = self.data["locations"][name]
            if frame_idx is not None:
                loc["last_seen_frame"] = frame_idx
            if scene_type and scene_type != "unknown":
                loc["scene_type"] = scene_type

    def add_note(self, name: str, note: str):
        self.ensure_location(name)
        loc = self.data["locations"][name]
        if note not in loc["notes"]:
            loc["notes"].append(note)

    def to_json(self):
        return json.dumps(self.data, indent=2)

    # ---------- Track 1: text-adventure API ----------

    def set_current_location(self, name: str):
        self.ensure_location(name)
        self.data["current_location"] = name
        self.data["locations"][name]["visited"] = True

    def get_current_location(self):
        return self.data["current_location"]

    def add_connection(self, a: str, b: str):
        self.ensure_location(a)
        self.ensure_location(b)
        if b not in self.data["locations"][a]["connections"]:
            self.data["locations"][a]["connections"].append(b)

    def set_location_items(self, name: str, items: list):
        """Overwrite (not append) -- this IS the correction mechanism for
        text: a stale belief about a room's contents never lingers next
        to a corrected one."""
        self.ensure_location(name)
        self.data["locations"][name]["items"] = list(items)

    def move_item_to_inventory(self, item: str, location: str):
        self.ensure_location(location)
        loc_items = self.data["locations"][location]["items"]
        if item in loc_items:
            loc_items.remove(item)
        if item not in self.data["inventory"]:
            self.data["inventory"].append(item)

    def set_lock_state(self, location: str, exit_name: str, locked: bool):
        self.ensure_location(location)
        self.data["locations"][location]["locked_exits"][exit_name] = locked

    def slice_for(self, location: str) -> dict:
        """Structural context for the Track 1 agent: current location +
        direct neighbors only -- stays flat regardless of world size."""
        self.ensure_location(location)
        current = self.data["locations"][location]
        neighbors = {}
        for n in current["connections"]:
            if n in self.data["locations"]:
                neighbors[n] = {
                    "visited": self.data["locations"][n]["visited"],
                    "items": self.data["locations"][n]["items"],
                }
        return {
            "current_location": location,
            "current_location_items": current["items"],
            "locked_exits": current["locked_exits"],
            "connections": current["connections"],
            "neighbor_preview": neighbors,
            "inventory": self.data["inventory"],
        }

    # ---------- Track 2: vision API ----------

    def get_entity(self, location: str, entity_name: str):
        return self.data["locations"].get(location, {}).get("entities", {}).get(entity_name)

    def upsert_entity(self, location: str, entity_name: str, state: str,
                       position: str, confidence: str, frame_idx: int) -> str:
        self.ensure_location(location, frame_idx=frame_idx)
        entities = self.data["locations"][location]["entities"]
        existing = entities.get(entity_name)

        if existing is None:
            entities[entity_name] = {
                "state": state,
                "position": position,
                "confidence": confidence,
                "last_seen_frame": frame_idx,
                "times_observed": 1,
                "history": [{"frame": frame_idx, "state": state, "position": position}],
            }
            return "created"

        changed = existing["state"] != state or existing["position"] != position
        existing["state"] = state
        existing["position"] = position
        existing["last_seen_frame"] = frame_idx
        existing["history"].append({"frame": frame_idx, "state": state, "position": position})

        if changed:
            # a real state change resets the confidence-by-repetition counter
            existing["times_observed"] = 1
            existing["confidence"] = confidence
            return "updated"

        existing["times_observed"] += 1
        if existing["times_observed"] >= CONFIDENCE_UPGRADE_THRESHOLD:
            existing["confidence"] = "certain"
        return "reinforced"

    def state_at(self, location: str) -> dict:
        """Query Interface (D4): current structured state for a location."""
        return self.data["locations"].get(location, {"error": "location not observed yet"})
