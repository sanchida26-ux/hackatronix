"""
web/app.py
Minimal Flask frontend for both tracks. Single-user, in-memory state --
fine for a hackathon demo, not meant for concurrent users.

Run from the project root:
    python web/app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import sys, os, threading
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, render_template, request, jsonify

from core.world_model import WorldModel
from core.query_layer import QueryLayer
from track1.game_env import GameEnv
from track1.text_extractor import rule_based_extract
from track1.text_updater import update_world
from track1.agent import choose_action

from track2.vision_extractor import extract_frame
from track2.reconciler import reconcile_frame
from track2.query_interface import query_by_location, query_by_frame
from track2.frame_sampler import sample_video

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
FRAMES_DIR = os.path.join(BASE_DIR, "frames")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(FRAMES_DIR, exist_ok=True)

KNOWN_ROOMS = ["hallway", "kitchen", "bedroom", "study"]
MAX_ACTIVE_HINTS = 5
DEFAULT_OBJECTIVE = "Find the golden key and reach the study."

# ---------------------------------------------------------------- Track 1

t1_state = {}


# shared query layer for Track 1 (in-memory, no disk I/O)
_t1_query_layer = QueryLayer()


def t1_reset():
    game = GameEnv()
    world = WorldModel()
    first_text = game.look()
    extracted = rule_based_extract(first_text, KNOWN_ROOMS)
    update_world(world, "look", extracted, raw_text=first_text)
    t1_state.update({
        "game": game,
        "world": world,
        "objective": DEFAULT_OBJECTIVE,
        "hints": [],
        "log": [f"[game] {first_text}"],
        "step": 0,
        "done": False,
    })


t1_reset()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/track1")
def track1_page():
    return render_template("track1.html")


@app.route("/track1/state")
def track1_state():
    world = t1_state["world"]
    return jsonify({
        "objective": t1_state["objective"],
        "hints": t1_state["hints"],
        "log": t1_state["log"][-40:],
        "world_model": world.data,
        "done": t1_state["done"],
        "step": t1_state["step"],
    })


@app.route("/track1/reset", methods=["POST"])
def track1_reset_route():
    t1_reset()
    return jsonify({"ok": True})


@app.route("/track1/step", methods=["POST"])
def track1_step():
    if t1_state["done"]:
        return jsonify({"ok": True, "done": True})

    payload = request.get_json(force=True) or {}
    hint = (payload.get("hint") or "").strip()

    if hint.lower().startswith("objective:"):
        t1_state["objective"] = hint.split(":", 1)[1].strip()
        t1_state["log"].append(f"[system] objective updated: {t1_state['objective']}")
    elif hint.lower() == "clear":
        t1_state["hints"] = []
        t1_state["log"].append("[system] hints cleared")
    elif hint:
        t1_state["hints"].append(hint)
        t1_state["hints"] = t1_state["hints"][-MAX_ACTIVE_HINTS:]
        t1_state["log"].append(f"[hint] {hint}")

    game = t1_state["game"]
    world = t1_state["world"]

    context = _t1_query_layer.build_agent_context(world, t1_state["objective"])
    action = choose_action(context, hints=t1_state["hints"])
    t1_state["log"].append(f"[agent] {action}")

    response_text = game.step(action)
    t1_state["log"].append(f"[game] {response_text}")

    extracted = rule_based_extract(response_text, KNOWN_ROOMS)
    update_world(world, action, extracted, raw_text=response_text)

    t1_state["step"] += 1
    if game.is_done():
        t1_state["done"] = True
        t1_state["log"].append(f"Objective complete in {t1_state['step']} steps.")

    return jsonify({"ok": True, "done": t1_state["done"]})


# ---------------------------------------------------------------- Track 2

t2_job = {
    "running": False,
    "processed": 0,
    "total": 0,
    "reports": [],
    "world_model": None,
    "error": None,
}
t2_world = {"world": None}


def _process_video_job(video_path, max_frames):
    try:
        for old in os.listdir(FRAMES_DIR):
            os.remove(os.path.join(FRAMES_DIR, old))

        sample_video(video_path, FRAMES_DIR, fps=1)

        world = WorldModel()
        frame_files = sorted(os.listdir(FRAMES_DIR))[:max_frames]
        t2_job["total"] = len(frame_files)
        t2_job["processed"] = 0
        t2_job["reports"] = []

        for idx, fname in enumerate(frame_files):
            path = os.path.join(FRAMES_DIR, fname)
            extraction = extract_frame(path)
            report = reconcile_frame(world, idx, extraction)
            t2_job["reports"].append(report)
            t2_job["processed"] = idx + 1
            t2_job["world_model"] = world.data  # updated live, frame by frame

        t2_world["world"] = world
    except Exception as e:
        t2_job["error"] = str(e)
    finally:
        t2_job["running"] = False


@app.route("/track2")
def track2_page():
    return render_template("track2.html")


@app.route("/track2/upload", methods=["POST"])
def track2_upload():
    """This IS where you upload the video -- from the browser, on the
    Track 2 page. Processing runs in a background thread; poll
    /track2/status for live progress instead of waiting on one giant
    blocking request."""
    if t2_job["running"]:
        return jsonify({"ok": False, "error": "A video is already being processed"}), 409

    if "video" not in request.files:
        return jsonify({"ok": False, "error": "No file uploaded"}), 400
    f = request.files["video"]
    if f.filename == "":
        return jsonify({"ok": False, "error": "Empty filename"}), 400

    video_path = os.path.join(UPLOAD_DIR, f.filename)
    f.save(video_path)
    max_frames = int(request.form.get("max_frames", 15))

    t2_job.update({"running": True, "processed": 0, "total": 0, "reports": [], "world_model": None, "error": None})

    thread = threading.Thread(target=_process_video_job, args=(video_path, max_frames), daemon=True)
    thread.start()

    return jsonify({"ok": True, "started": True})


@app.route("/track2/status")
def track2_status():
    return jsonify(t2_job)


@app.route("/track2/query", methods=["POST"])
def track2_query():
    if t2_world["world"] is None:
        return jsonify({"ok": False, "error": "Upload and process a video first"}), 400
    payload = request.get_json(force=True) or {}
    if payload.get("location"):
        return jsonify({"ok": True, "result": query_by_location(t2_world["world"], payload["location"])})
    if payload.get("frame") is not None:
        return jsonify({"ok": True, "result": query_by_frame(t2_world["world"], int(payload["frame"]))})
    return jsonify({"ok": False, "error": "Provide location or frame"}), 400


if __name__ == "__main__":
    # use_reloader=False: the debug reloader spawns a watcher thread that,
    # on Windows, can collide with the background video-processing thread
    # and throw a harmless-but-noisy "WinError 10038" on shutdown/reload.
    # debug=True is kept so you still get in-browser tracebacks.
    app.run(debug=True, port=5000, use_reloader=False)
