"""
track1/text_updater.py
Writes extracted text-adventure facts into the shared core WorldModel.
See core/world_model.py for the schema and correction philosophy.

Design note: "take X" and "unlock" outcomes are updated from the ACTION
itself (ground truth), not from fuzzy text extraction. Room identity and
contents are updated from the EXTRACTOR, but only when confident (see
text_extractor.ROOM_ENTRY_PREFIXES). This split is what lets the system
stay correct even when a room description is ambiguous or fails to parse.
"""

from core.world_model import WorldModel


def update_world(world: WorldModel, action: str, extracted: dict, raw_text: str = ""):
    action = action.strip().lower()
    raw_lower = raw_text.lower()
    current_before = world.get_current_location()

    # --- 1. ground-truth updates from the action itself (always run) ---

    if action.startswith("take ") and "picked up" in raw_lower:
        item = action[5:].strip()
        if current_before:
            world.move_item_to_inventory(item, current_before)

    if action.startswith("unlock") and "unlock" in raw_lower and "don't have" not in raw_lower:
        if current_before:
            world.set_lock_state(current_before, "study", False)

    move_failed = action.startswith("go ") and not extracted.get("room_name")
    if move_failed and "locked" in raw_lower:
        target = action[3:].strip()
        if current_before:
            world.set_lock_state(current_before, target, True)

    # --- 2. extractor-driven updates (only when confident) ---

    if extracted.get("uncertain") and not extracted.get("room_name"):
        if current_before:
            world.add_note(current_before, f"Uncertain response to action '{action}'.")
        return

    room_name = extracted.get("room_name")
    if room_name:
        prev_room = world.get_current_location()
        world.set_current_location(room_name)

        if prev_room and action.startswith("go") and prev_room != room_name:
            world.add_connection(prev_room, room_name)
            world.add_connection(room_name, prev_room)

        for exit_name in extracted.get("exits_mentioned", []):
            world.add_connection(room_name, exit_name)

        # CORRECTION: overwrite item list rather than appending
        world.set_location_items(room_name, extracted.get("items_here", []))
