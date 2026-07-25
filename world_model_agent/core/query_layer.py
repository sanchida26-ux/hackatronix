"""
core/query_layer.py
Shared retrieval layer, used differently by each track:

  Track 1 -- build_agent_context(): structural slice (current + neighbors)
             plus a semantic search over the rest of the world for
             anything relevant to the objective. Feeds the agent.

  Track 2 -- has no agent, so it mainly uses WorldModel.state_at()
             directly (see track2/query_interface.py). Chroma is still
             indexed here so you *could* semantically search "which
             location had a red backpack" across many observed scenes,
             which is useful once the vision run covers a large space.

Kept in core because both tracks index the same underlying WorldModel
locations -- only the text used to build each document differs slightly
based on which fields are populated.
"""

import chromadb
from core.world_model import WorldModel


def _location_summary(name: str, loc: dict) -> str:
    parts = [f"Location '{name}'."]
    if loc.get("scene_type"):
        parts.append(f"Scene type: {loc['scene_type']}.")
    if loc.get("items"):
        parts.append(f"Items: {', '.join(loc['items'])}.")
    if loc.get("entities"):
        ent_strs = [f"{n} ({d['state']}, {d['confidence']})" for n, d in loc["entities"].items()]
        parts.append("Entities: " + ", ".join(ent_strs) + ".")
    if loc.get("connections"):
        parts.append(f"Connects to: {', '.join(loc['connections'])}.")
    return " ".join(parts)


class QueryLayer:
    def __init__(self, persist_path: str = None, collection_name: str = "world_model"):
        """By default this is IN-MEMORY (no disk writes at all). The
        world model for these demos is small and doesn't need to survive
        a server restart, and avoiding disk writes sidesteps a nasty
        Windows issue where antivirus real-time scanning re-scans the
        Chroma sqlite file on every write, making each step progressively
        slower over a session. Pass persist_path explicitly if you
        actually want it saved to disk between runs."""
        if persist_path:
            self.client = chromadb.PersistentClient(path=persist_path)
        else:
            self.client = chromadb.Client()
        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass
        self.collection = self.client.create_collection(collection_name)

    def index_location(self, name: str, loc_data: dict):
        doc = _location_summary(name, loc_data)
        self.collection.upsert(
            documents=[doc],
            metadatas=[{"location": name, "visited": bool(loc_data.get("visited", False))}],
            ids=[name],
        )

    def reindex_all(self, world: WorldModel):
        for name, data in world.data["locations"].items():
            self.index_location(name, data)

    def reindex_changed(self, world: WorldModel, names: list):
        """Reindex only the given locations, not the whole world. Call
        this after each step/frame instead of reindex_all -- avoids
        re-embedding unchanged locations every single turn."""
        for name in names:
            if name in world.data["locations"]:
                self.index_location(name, world.data["locations"][name])

    def semantic_hits(self, query_text: str, exclude: list, k: int = 2) -> list:
        try:
            n_available = self.collection.count()
            if n_available == 0:
                return []
            results = self.collection.query(
                query_texts=[query_text],
                n_results=min(k + len(exclude), n_available),
            )
        except Exception:
            return []

        hits = []
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            if meta["location"] not in exclude:
                hits.append(doc)
            if len(hits) >= k:
                break
        return hits

    # ---------- Track 1 ----------

    def build_agent_context(self, world: WorldModel, objective: str) -> dict:
        current = world.get_current_location()
        structural_slice = world.slice_for(current)
        # simple direct lookup -- no embedding needed for a 4-room world
        exclude = {current} | set(structural_slice["neighbor_preview"].keys())
        extra = [
            f"Location '{name}'. Items: {data['items']}. Visited: {data['visited']}."
            for name, data in world.data["locations"].items()
            if name not in exclude
        ]
        return {
            "objective": objective,
            "structural_slice": structural_slice,
            "other_relevant_locations": extra,
        }

    # ---------- Track 2 ----------

    def find_locations_matching(self, description: str, k: int = 3) -> list:
        """Semantic lookup across all observed scenes, e.g.
        'which location had a red backpack' -- Track 2's Query Interface
        can use this in addition to direct state_at(location) lookups."""
        return self.semantic_hits(description, exclude=[], k=k)
