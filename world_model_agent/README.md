# World Modeling for Autonomous Agents

Both tracks share **one** structured world model (`core/world_model.py`)
and **one** retrieval layer (`core/query_layer.py`, backed by Chroma).
Only the Extractor and the Updater/Reconciler differ per track — exactly
the design the problem statement points at: *"A clean world model that
works in text will translate directly to Track 2 — you are only
replacing the extractor."*

```
core/
  world_model.py   <- shared structured store (locations, items, entities,
                       connections, confidence, notes) used by BOTH tracks
  query_layer.py    <- shared Chroma-backed retrieval, used differently
                        by each track (see below)

track1/  (Text World Agent)
  game_env.py        custom 4-room text adventure w/ a key-and-lock puzzle
  text_extractor.py   game text -> structured facts
  text_updater.py      writes facts into core.WorldModel, handles correction
  agent.py             local LLM: (objective + world slice [+ hints]) -> action
  main.py               autonomous demo -- agent plays end-to-end alone
  main_interactive.py   chat-hint mode -- YOU give hints/advice, agent still
                          decides every actual action (see below)

track2/  (Vision World Modeler)
  frame_sampler.py    samples a video at 1 FPS into a folder of frames
  vision_extractor.py  single frame -> structured scene JSON (local vision model)
  reconciler.py         merges frame observations into core.WorldModel,
                          handles contradictions + uncertainty (D4)
  query_interface.py    query by location or by frame index (D4)
  main.py                runs the pipeline over a folder of frames, no agent
```

## Web UI (optional)

A minimal local frontend covering both tracks:

```bash
python web/app.py
```
Then open **http://127.0.0.1:5000**.

- **Track 1 page** — a live log + world model view, with a text box for
  chat-hints. Same chat-hint behavior as `main_interactive.py`: you type
  advice, the agent still decides every action. "Reset" starts a new run.
- **Track 2 page** — **this is where you upload your video.** Choose a
  file, set a max-frames cap (keeps the demo fast since each frame calls
  the local vision model), click Process. You'll see a live per-frame
  reconciliation feed (new / corrected / reinforced / held entities) plus
  the full world model JSON, and a query box to look up any location or
  frame index. Uploaded videos are saved to `web/uploads/`, sampled
  frames to `web/frames/` (both are scratch dirs, safe to clear anytime).

This is a thin layer over the same `core/`, `track1/`, `track2/` modules
used by the CLI entrypoints — no logic is duplicated.

## Why it feels slow (and what's already optimized)

Both tracks call a local CPU model per step/frame — that's inherent to
the "no GPU, no cloud API" constraint, not a bug. Three things ARE
optimized already:
- **`QueryLayer` runs in-memory by default** (no disk writes). Writing
  Chroma's sqlite file to disk on every single step, combined with
  antivirus real-time scanning re-checking that file on every write, is
  a known cause of Windows sessions getting progressively slower turn
  after turn. Pass `persist_path=...` explicitly if you want it saved
  to disk between runs instead.
- **Track 1** only re-indexes the current location into Chroma each
  step (`QueryLayer.reindex_changed`), not the whole world every turn.
- **Track 2** runs video processing in a background thread
  (`web/app.py`'s `/track2/upload` + `/track2/status`) so the UI shows
  live per-frame progress instead of blocking on one giant request.

To speed up further: use a smaller/faster local model, keep
`ollama serve` running so models stay warm in memory between calls
(cold model loads are the slowest part), and keep Track 2 videos short
or lower the "max frames" setting.

## Setup

```bash
pip install -r requirements.txt

# Ollama, for both tracks (local models, no cloud API):
ollama pull gemma2:2b        # Track 1 text agent
ollama pull llava:7b         # Track 2 vision extractor
ollama serve
```

## Track 1 — Text World Agent

**Autonomous** (agent plays alone, exactly per the original spec):
```bash
python -m track1.main
```

**Interactive chat-hint mode** (you talk to it, it still picks the actions):
```bash
python -m track1.main_interactive
```
At each turn you're prompted for a hint. You never type a game action
directly — instead you type things like:
```
check the bedroom first
there might be something behind the locked door
objective: just grab the knife and stop
clear
quit
```
The agent's prompt includes your recent hints alongside the objective and
world slice, but the action it takes is still its own decision — this
mirrors objective O2's requirement that the agent decide actions from
`(objective, world_slice)`, just with hints as an extra input signal
rather than you controlling movement.

## Track 2 — Vision World Modeler

No agent — it just watches and builds/corrects a model.

```bash
# 1. sample a video at 1 fps (skip if you already have a frames folder)
python track2/frame_sampler.py my_video.mp4 ./frames

# 2. run the pipeline
python -m track2.main ./frames
```

This prints, per frame: which location it matched, which entities were
newly created, corrected (state actually changed), reinforced (seen
again, unchanged), or held back (a low-confidence read conflicting with
an already-confirmed belief — logged instead of silently overwriting it).
At the end it dumps the full world model JSON and demonstrates both
query modes:
- `query_by_location(world, "kitchen")` — current state of one place
- `query_by_frame(world, 12)` — what the model believed as of frame 12

## Correction philosophy (both tracks)

- **Overwrite, don't accumulate.** Track 1 replaces a room's item list
  wholesale rather than appending; Track 2 updates an entity's
  state/position in place and logs the change to its `history`, rather
  than keeping two conflicting facts alive at once.
- **Confidence has to be earned.** Track 2 entities start "uncertain" and
  only become "certain" after several consistent sightings
  (`CONFIDENCE_UPGRADE_THRESHOLD` in `core/world_model.py`). A genuine
  state change resets that counter — the model can't get "too certain to
  ever update."
- **A weak read can't overturn a confirmed belief on its own.**
  `track2/reconciler.py` holds back a single uncertain, conflicting
  observation rather than immediately overwriting a confidently-tracked
  entity — see the "skipped" reports in the console output.
- **When unsure, say so — don't guess.** Both extractors return an
  explicit uncertainty flag rather than fabricating a confident label,
  and the updater/reconciler on the other end respects that flag instead
  of writing speculative facts into the model.

## Known simplifications (hackathon scope)

- `track1/text_extractor.py`'s rule-based mode is tuned to this custom
  environment's exact phrasing. For TextWorld/Frotz or other
  environments, swap in `llm_extract()` (also in that file), which uses
  the local model to parse instead of matching known phrases.
- Lock-state tracking assumes one locked exit per room.
- `track2/reconciler.py`'s location-name normalization is a simple
  lowercase + alias map (`LOCATION_ALIASES`) — extend it if your vision
  model's phrasing for the same place drifts a lot across frames.
