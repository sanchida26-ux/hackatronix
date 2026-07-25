"""
track2/main.py
Runs the Vision World Modeler over a folder of frames (already sampled
at ~1 FPS -- use frame_sampler.py first if you're starting from a video).

Run from the project root:
  python -m track2.main ./frames

No agent here -- Track 2 just watches and builds/corrects the model.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.world_model import WorldModel
from core.query_layer import QueryLayer
from track2.vision_extractor import extract_frame
from track2.reconciler import reconcile_frame
from track2.query_interface import query_by_location, query_by_frame


def run(frames_dir: str):
    world = WorldModel()
    query_layer = QueryLayer()  # in-memory -- no disk I/O

    frame_files = sorted(
        f for f in os.listdir(frames_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if not frame_files:
        print(f"No image frames found in {frames_dir}")
        return

    for idx, fname in enumerate(frame_files):
        path = os.path.join(frames_dir, fname)
        extraction = extract_frame(path)
        report = reconcile_frame(world, idx, extraction)

        print(f"--- frame {idx} ({fname}) ---")
        print(f"  location: {report['location']}")
        if report["created"]:
            print(f"  new entities: {report['created']}")
        if report["updated"]:
            print(f"  corrected entities: {report['updated']}")
        if report["reinforced"]:
            print(f"  reinforced (unchanged): {report['reinforced']}")
        if report["skipped"]:
            print(f"  held/skipped: {report['skipped']}")

    query_layer.reindex_all(world)

    print("\n=== FINAL WORLD MODEL ===")
    print(world.to_json())

    print("\n--- example query: state at a location ---")
    if world.data["locations"]:
        first_loc = next(iter(world.data["locations"]))
        print(f"query_by_location('{first_loc}') ->")
        print(query_by_location(world, first_loc))

        print(f"\nquery_by_frame(0) -> what the model believed after the first frame:")
        print(query_by_frame(world, 0))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m track2.main <frames_directory>")
        sys.exit(1)
    run(sys.argv[1])
