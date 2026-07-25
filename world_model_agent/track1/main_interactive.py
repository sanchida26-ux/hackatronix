"""
track1/main_interactive.py
Chat-hint mode: you talk to the agent between turns (advice, nudges,
corrections), but the agent still decides every action itself.

Commands at the hint prompt:
  <blank>                  -- no hint this turn
  <any text>                -- treated as a hint for the agent
  clear                     -- clear all active hints
  objective: <new text>     -- change the objective going forward
  quit                      -- stop the run early

Run from the project root:  python -m track1.main_interactive
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.world_model import WorldModel
from core.query_layer import QueryLayer
from track1.game_env import GameEnv
from track1.text_extractor import rule_based_extract
from track1.text_updater import update_world
from track1.agent import choose_action

DEFAULT_OBJECTIVE = "Find the golden key and reach the study."
MAX_STEPS = 30
MAX_ACTIVE_HINTS = 5
KNOWN_ROOMS = ["hallway", "kitchen", "bedroom", "study"]


def run():
    game = GameEnv()
    world = WorldModel()
    query_layer = QueryLayer()  # in-memory -- no disk I/O
    objective = DEFAULT_OBJECTIVE
    hints = []

    first_text = game.look()
    extracted = rule_based_extract(first_text, KNOWN_ROOMS)
    update_world(world, "look", extracted, raw_text=first_text)
    query_layer.reindex_all(world)

    print(f"OBJECTIVE: {objective}")
    print("(Type a hint any time to nudge the agent -- it still decides the action itself.")
    print(" Try: 'clear', 'objective: <new goal>', or 'quit'.)\n")
    print(f"[game] {first_text}\n")

    for step in range(1, MAX_STEPS + 1):
        raw_input_text = input(f"[step {step}] hint (or Enter to skip): ").strip()

        if raw_input_text.lower() == "quit":
            print("Stopping early.")
            break
        elif raw_input_text.lower() == "clear":
            hints = []
            print("(hints cleared)\n")
            continue
        elif raw_input_text.lower().startswith("objective:"):
            objective = raw_input_text.split(":", 1)[1].strip()
            print(f"(objective updated: {objective})\n")
            continue
        elif raw_input_text:
            hints.append(raw_input_text)
            hints = hints[-MAX_ACTIVE_HINTS:]

        context = query_layer.build_agent_context(world, objective)
        action = choose_action(context, hints=hints)
        print(f"[agent action] {action}")

        response_text = game.step(action)
        print(f"[game] {response_text}\n")

        extracted = rule_based_extract(response_text, KNOWN_ROOMS)
        update_world(world, action, extracted, raw_text=response_text)
        query_layer.reindex_changed(world, [world.get_current_location()])

        if game.is_done():
            print(f"✅ Objective complete in {step} steps.")
            break
    else:
        print("Reached max steps.")

    print("\n=== FINAL WORLD MODEL ===")
    print(world.to_json())


if __name__ == "__main__":
    run()
