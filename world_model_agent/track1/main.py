"""
track1/main.py
Autonomous Track 1 demo: the agent plays end-to-end on its own.
Run from the project root:  python -m track1.main
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.world_model import WorldModel
from core.query_layer import QueryLayer
from track1.game_env import GameEnv
from track1.text_extractor import rule_based_extract
from track1.text_updater import update_world
from track1.agent import choose_action

OBJECTIVE = "Find the golden key and reach the study."
MAX_STEPS = 20
KNOWN_ROOMS = ["hallway", "kitchen", "bedroom", "study"]


def run():
    game = GameEnv()
    world = WorldModel()
    query_layer = QueryLayer()  # in-memory -- no disk I/O

    first_text = game.look()
    extracted = rule_based_extract(first_text, KNOWN_ROOMS)
    update_world(world, "look", extracted, raw_text=first_text)

    print(f"OBJECTIVE: {OBJECTIVE}\n")
    print(f"[game] {first_text}\n")

    for step in range(1, MAX_STEPS + 1):
        context = query_layer.build_agent_context(world, OBJECTIVE)
        action = choose_action(context)
        print(f"--- step {step} ---")
        print(f"[world slice] {context['structural_slice']}")
        print(f"[agent action] {action}")

        response_text = game.step(action)
        print(f"[game] {response_text}\n")

        extracted = rule_based_extract(response_text, KNOWN_ROOMS)
        update_world(world, action, extracted, raw_text=response_text)

        if game.is_done():
            print(f"✅ Objective complete in {step} steps.")
            break
    else:
        print("❌ Ran out of steps without completing the objective.")

    print("\n=== FINAL WORLD MODEL ===")
    print(world.to_json())


if __name__ == "__main__":
    run()
