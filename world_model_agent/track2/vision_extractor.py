"""
vision_extractor.py
Takes a single video frame and outputs a structured scene description:
what space is this, what entities are present, their states/positions.

Runs fully locally via Ollama's vision-capable models (no cloud API).
Recommended models (per problem statement, CPU-friendly):
  - llava:7b        (ollama pull llava:7b)
  - moondream2       (see github.com/vikhyat/moondream for local setup)

The extractor is deliberately allowed to be imperfect -- "people miss
things in plain sight." What matters is that it marks what it is not
sure about, rather than guessing confidently.
"""

import base64
import json
import os
import re
import sys
import time
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
# Override with e.g. `set VISION_MODEL=moondream` (Windows) or
# `export VISION_MODEL=moondream` before running web/app.py -- no code
# edit needed. moondream (~1.8B) is far faster than llava:7b on CPU-only
# machines; llava:7b is more accurate but can easily take 1-3+ minutes
# per frame without a GPU.
VISION_MODEL = os.environ.get("VISION_MODEL", "llava:7b")
print(f"[vision_extractor] using VISION_MODEL={VISION_MODEL}", file=sys.stderr)

EXTRACTION_PROMPT = "Describe what you see in this image. What room is it and what objects are visible?"


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def extract_frame(image_path: str, model: str = VISION_MODEL) -> dict:
    resp_text_for_debug = None
    started = time.time()
    try:
        image_b64 = encode_image(image_path)
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": EXTRACTION_PROMPT,
                "images": [image_b64],
                "stream": False,
                "context": [],  # no memory between frames -- world model is the only state
                "options": {"temperature": 0.1, "num_predict": 600},
            },
            timeout=120,
        )
        resp.raise_for_status()
        body = resp.json()
        if "error" in body:
            # Ollama returns 200 with an "error" field for things like an
            # unpulled model, e.g. {"error": "model 'llava:7b' not found"}.
            raise RuntimeError(f"Ollama error: {body['error']}")

        raw = body.get("response", "").strip()
        print(f"[vision_extractor] raw: {raw[:200]!r}", file=sys.stderr)

        # extract objects from free text using common furniture/object words
        KNOWN_OBJECTS = [
            "bed", "chair", "table", "desk", "sofa", "couch", "lamp",
            "window", "door", "doorway", "mirror", "shelf", "shelves",
            "cabinet", "wardrobe", "closet", "pillow", "blanket", "curtain",
            "carpet", "rug", "television", "laptop", "computer", "plant",
            "painting", "clock", "nightstand", "dresser", "bookshelf",
            "fireplace", "stairs", "stove", "sink", "toilet", "bathtub",
            "shower", "refrigerator", "microwave", "person", "bottle", "bag"
        ]
        raw_lower = raw.lower()
        found = [obj for obj in KNOWN_OBJECTS if obj in raw_lower]

        # also try to get room name from free text
        ROOM_WORDS = ["bedroom", "kitchen", "living room", "bathroom", "hallway",
                      "office", "dining room", "study", "garage", "outdoor"]
        location_guess = next((r for r in ROOM_WORDS if r in raw_lower), "unknown")

        entities = [
            {"name": obj, "state": "unknown", "position": "unknown", "confidence": "uncertain"}
            for obj in found
        ]

        parsed = {
            "location_guess": location_guess,
            "scene_type": f"indoor {location_guess}",
            "entities": entities,
            "frame_uncertain": False,
        }
        elapsed = time.time() - started
        print(f"[vision_extractor] {os.path.basename(image_path)} OK in {elapsed:.1f}s -> {parsed.get('location_guess')} | entities: {[e['name'] for e in parsed['entities']]}", file=sys.stderr)
        return parsed

    except Exception as e:
        # fail safe: mark the whole frame uncertain rather than fabricating a
        # scene -- but print the real reason to the console (and include it
        # in the returned dict) instead of swallowing it silently. This is
        # what shows up as "held" cards in the UI; check the terminal
        # running web/app.py for the actual cause (e.g. model not pulled,
        # connection refused, malformed JSON from the model).
        elapsed = time.time() - started
        print(f"[vision_extractor] FAILED on {image_path} after {elapsed:.1f}s: {e}", file=sys.stderr)
        if resp_text_for_debug is not None:
            print(f"[vision_extractor] raw model output was: {resp_text_for_debug[:500]!r}", file=sys.stderr)
        return {
            "location_guess": "unknown",
            "scene_type": "unknown",
            "entities": [],
            "frame_uncertain": True,
            "error": str(e),
        }
