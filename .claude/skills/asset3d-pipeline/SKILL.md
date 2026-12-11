---
name: asset3d-pipeline
description: Drive ComfyUI 3D generation, Blender cleanup/retopo/bake, deterministic QA, and pipelined batch runs in comfy-model-workflows with minimal token usage. Use whenever generating, inspecting, retopologizing, fixing, or batching 3D GLB assets.
---

# 3D Asset Pipeline (Graph & Token-Lean Protocol)

Follow these 4 rules strictly so deterministic work stays in scripts and LLM tokens go only to judgment.

## 1. Nodes Think, Edges Transform (#4)

Never inspect raw Blender/ComfyUI logs or eyeball meshes before running deterministic scripts:

- **Single asset:** `python tools/make_asset.py <name> --views <dir> --length <m> --out <out> --comfy-input <comfy_in> [--quads N]`
- **Multi-asset batch (preferred for >=2 assets — overlaps CPU & GPU):**
`python tools/make_batch.py --manifest <batch.json> --out-root <out_root> --comfy-input <comfy_in>`
- **QA gate (always run before visual review):**
`python tools/qa_asset.py <model.glb> --views <views_dir> --target-length <m> [--max-triangles N] [--symmetric]`
Read ONLY the single `QA {...}` JSON verdict (`pass` / `warn` / `fail`). Open PNGs in `views_dir` **only** when `verdict != "pass"` or final human sign-off is requested.
- **FOV check (no mesh needed):** `python tools/moge_fov.py <image>`
- **Single-setting A/B tweak:** `python tools/experiment.py ... --set <node>.<input>=<val>`

## 2. Critical Path: Serial GPU, Parallel CPU (#13)

- The RTX GPU is stateful: keep all Pixal3D/TRELLIS.2 jobs contiguous (never alternate with video/image models).
- `tools/make_batch.py` automatically runs ComfyUI serially on the GPU while overlapping `blender_retopo.py` (AutoRemesher), `blender_finish.py`, and `qa_asset.py` on CPU workers.

## 3. Loop Memory & Stopping Condition (#11)

- Always check `<out-root>/asset_ledger.jsonl` before retrying an asset.
- **Never re-run identical failed parameters** (`make_batch.py` enforces this via `params_hash`). Change a concrete lever (`fov`, `quads`, `no_ultrashape`, reference views, or single-view TRELLIS.2) before retrying.
- **Hard stop:** max **3 attempts** per asset, or stop after **2 consecutive retries** that do not improve the failing metric in `.qa.json`. Escalate to the user with the `.qa.json` diff.

## 4. Model Tiering (#12)

- **Cheap/fast model (subagent** `flash` **/ Haiku):** checking view folders (`front/left/back/right`), building `batch.json`, reading `asset_ledger.jsonl` / `.qa.json`, running CLI scripts.
- **Strong model (main session):** diagnosing failed QA metrics, inspecting rendered PNGs on `fail`/`warn`, or writing custom `bpy` fixes (load `blender-core` / `blender-retopology-uv` / `blender-texture-baking` / `blender-asset-qa` **only** when editing Blender scripts).
