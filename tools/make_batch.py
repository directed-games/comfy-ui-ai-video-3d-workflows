"""Pipelined multi-asset 3D batch runner with ledger memory and CPU/GPU overlap.

Implements:
  - GPU serial lane (ComfyUI Pixal3D + UltraShape, keeping models resident with zero swaps)
  - CPU parallel lane (Blender retopo/AutoRemesher -> blender_finish -> qa_asset) overlapping GPU work
  - Persistent ledger (<out-root>/asset_ledger.jsonl) preventing duplicate failed runs & enforcing --max-attempts

Manifest JSON format (list of asset objects):
  [
    {"name": "ship6", "views": "C:/.../ship6_views", "length": 40, "faces": 60000, "quads": 12000, "pivot": "centre"}
  ]

Usage:
  python tools/make_batch.py --manifest batch.json --out-root C:/.../models --comfy-input C:/.../ComfyUI-Shared/input
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from queue_workflow import get, to_prompt  # noqa: E402

SIDES = ("front", "left", "back", "right")
POLES = ("top", "bottom")
SOURCE_FACES = 200000
BLENDER_DEFAULT = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"


def find_view(folder, name):
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        path = os.path.join(folder, name + ext)
        if os.path.isfile(path):
            return path
    return None


def hash_views_and_params(views_map, spec):
    h = hashlib.sha256()
    for k in sorted(views_map):
        p = views_map[k]
        if p and os.path.isfile(p):
            h.update(k.encode())
            with open(p, "rb") as f:
                h.update(f.read())
    key_fields = {
        "length": spec["length"],
        "faces": spec.get("faces", 60000),
        "quads": spec.get("quads", 0),
        "pivot": spec.get("pivot", "centre"),
        "ultrashape": not spec.get("no_ultrashape", False),
        "fov": spec.get("fov"),
        "seed": spec.get("seed"),
    }
    h.update(json.dumps(key_fields, sort_keys=True).encode())
    return h.hexdigest()[:16]


def read_ledger(path):
    if not os.path.isfile(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                rows.append(json.loads(ln))
            except ValueError:
                continue
    return rows


def append_ledger(path, lock, row):
    with lock:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


def wait_comfy_idle(url, timeout=300):
    t0 = time.time()
    while True:
        q = get(url + "/queue")
        if not q.get("queue_running") and not q.get("queue_pending"):
            return
        if time.time() - t0 > timeout:
            raise TimeoutError("ComfyUI queue stayed busy")
        time.sleep(3)


def generate_gpu_stage(spec, views, comfy_input, comfy_output, url, workflow_doc, object_info, timeout):
    """Serial GPU stage on ComfyUI. Returns (raw_glb_path, gpu_seconds)."""
    name = spec["name"]
    have_poles = all(views[n] for n in POLES)
    sub = f"asset3d/{name}"
    dest = os.path.join(comfy_input, *sub.split("/"))
    os.makedirs(dest, exist_ok=True)
    for k, path in views.items():
        if path:
            shutil.copyfile(path, os.path.join(dest, k + os.path.splitext(path)[1].lower()))
    rel = lambda n: f"{sub}/{n}{os.path.splitext(views[n])[1].lower()}"

    prompt, titles, _ = to_prompt(workflow_doc, object_info)

    def set_input(title, key, value):
        for nid in titles.get(title, []):
            prompt[nid]["inputs"][key] = value

    for n in SIDES:
        set_input(f"in_{n}_image", "image", rel(n))
    for n in POLES:
        set_input(f"in_{n}_image", "image", rel(n) if have_poles else rel("front"))
    set_input("in_use_top_bottom_views", "value", have_poles)
    set_input("in_use_ultrashape", "value", not spec.get("no_ultrashape", False))
    faces = int(spec.get("faces", 60000))
    quads = int(spec.get("quads", 0))
    set_input("in_target_faces", "target_face_count", max(faces, SOURCE_FACES) if quads else faces)
    if spec.get("fov") is not None:
        set_input("in_fov", "value", spec["fov"])
    prefix = f"3d/{name}"
    set_input("out_model", "filename_prefix", prefix)
    for label in ("textured", "clay"):
        set_input(f"out_preview_{label}", "filename_prefix", f"{prefix}_preview_{label}")

    req = urllib.request.Request(url + "/prompt", data=json.dumps({"prompt": prompt}).encode(),
                                 headers={"Content-Type": "application/json"})
    reply = json.load(urllib.request.urlopen(req, timeout=60))
    if reply.get("node_errors"):
        raise RuntimeError("ComfyUI rejected prompt: " + json.dumps(reply["node_errors"])[:1000])
    pid = reply["prompt_id"]
    t0 = time.time()
    while True:
        entry = get(f"{url}/history/{pid}").get(pid)
        if entry and entry.get("status", {}).get("status_str"):
            break
        if time.time() - t0 > timeout:
            raise TimeoutError(f"ComfyUI prompt {pid} timed out after {timeout}s")
        time.sleep(4)
    if entry["status"]["status_str"] != "success":
        errs = [m[1] for m in entry["status"].get("messages", []) if m[0] == "execution_error"]
        raise RuntimeError("ComfyUI failed: " + json.dumps(errs)[:1000])
    glbs = [item for out in entry["outputs"].values() for items in out.values() if isinstance(items, list)
            for item in items if isinstance(item, dict) and str(item.get("filename", "")).endswith(".glb")
            and item.get("type") == "output"]
    if not glbs:
        raise RuntimeError("No GLB output produced")
    raw = os.path.join(comfy_output, glbs[0].get("subfolder", ""), glbs[0]["filename"])
    return raw, round(time.time() - t0, 1)


def postprocess_cpu_stage(spec, views, raw_glb, gpu_s, params_hash, out_root, args, ledger_path, ledger_lock):
    """CPU-only pipeline: optional AutoRemesher+retopo -> blender_finish -> qa_asset -> ledger."""
    t0 = time.time()
    name = spec["name"]
    asset_out = os.path.join(out_root, name)
    os.makedirs(asset_out, exist_ok=True)
    final = os.path.join(asset_out, name + ".glb")
    work_glb = raw_glb
    quads = int(spec.get("quads", 0))
    try:
        if quads:
            clean = os.path.join(asset_out, name + ".clean.glb")
            r = subprocess.run([
                args.blender, "--background", "--factory-startup",
                "--python", os.path.join(HERE, "blender_retopo.py"), "--",
                work_glb, clean, "--quads", str(quads),
                "--autoremesher", args.autoremesher, "--image-format", "AUTO", "--name", name,
            ], capture_output=True, text=True)
            if r.returncode != 0 or not os.path.isfile(clean):
                raise RuntimeError("retopo failed: " + (r.stdout + r.stderr)[-1000:])
            work_glb = clean

        r = subprocess.run([
            args.blender, "--background", "--factory-startup",
            "--python", os.path.join(HERE, "blender_finish.py"), "--",
            work_glb, final, "--length", str(spec["length"]),
            "--name", name, "--pivot", spec.get("pivot", "centre"),
        ], capture_output=True, text=True)
        if r.returncode != 0 or not os.path.isfile(final):
            raise RuntimeError("finish failed: " + (r.stdout + r.stderr)[-1000:])
        if quads and os.path.isfile(work_glb):
            os.remove(work_glb)

        refs = os.path.join(asset_out, name + ".refs")
        os.makedirs(refs, exist_ok=True)
        for k, path in views.items():
            if path:
                shutil.copyfile(path, os.path.join(refs, k + os.path.splitext(path)[1].lower()))

        qa_cmd = [
            sys.executable, os.path.join(HERE, "qa_asset.py"), final,
            "--views", spec["views"], "--target-length", str(spec["length"]),
            "--blender", args.blender,
        ]
        if spec.get("max_triangles"):
            qa_cmd += ["--max-triangles", str(spec["max_triangles"])]
        if spec.get("symmetric"):
            qa_cmd += ["--symmetric"]
        qr = subprocess.run(qa_cmd, capture_output=True, text=True)
        qa_line = next((ln for ln in qr.stdout.splitlines() if ln.startswith("QA ")), None)
        qa = json.loads(qa_line[3:]) if qa_line else {"verdict": "fail", "fails": ["qa_asset crashed: " + qr.stderr[-400:]], "warns": []}

        row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "name": name,
            "params_hash": params_hash,
            "gpu_s": gpu_s,
            "cpu_s": round(time.time() - t0, 1),
            "verdict": qa["verdict"],
            "fails": qa.get("fails", []),
            "warns": qa.get("warns", []),
            "glb": final,
            "qa_json": os.path.join(asset_out, name + ".qa.json"),
        }
        append_ledger(ledger_path, ledger_lock, row)
        print(f"[CPU done] {name}: {row['verdict']} (gpu={gpu_s}s, cpu={row['cpu_s']}s) fails={row['fails']}", flush=True)
        return row
    except Exception as e:
        row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "name": name,
            "params_hash": params_hash,
            "gpu_s": gpu_s,
            "cpu_s": round(time.time() - t0, 1),
            "verdict": "fail",
            "fails": [str(e)],
            "warns": [],
            "glb": final,
        }
        append_ledger(ledger_path, ledger_lock, row)
        print(f"[CPU error] {name}: {e}", flush=True)
        return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True, help="JSON list of asset specs")
    p.add_argument("--out-root", required=True, help="root output folder (holds <name>/ and asset_ledger.jsonl)")
    p.add_argument("--comfy-input", required=True)
    p.add_argument("--comfy-output")
    p.add_argument("--url", default="http://127.0.0.1:8188")
    p.add_argument("--blender", default=os.environ.get("BLENDER", BLENDER_DEFAULT))
    p.add_argument("--autoremesher", default=os.environ.get("AUTOREMESHER", "autoremesher"))
    p.add_argument("--cpu-workers", type=int, default=2, help="concurrent Blender/QA CPU workers overlapping GPU")
    p.add_argument("--max-attempts", type=int, default=3, help="hard retry ceiling per asset in ledger")
    p.add_argument("--force", action="store_true", help="ignore ledger skip rules")
    p.add_argument("--timeout", type=int, default=1800)
    args = p.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        specs = json.load(f)
    comfy_output = args.comfy_output or os.path.join(os.path.dirname(os.path.normpath(args.comfy_input)), "output")
    ledger_path = os.path.join(args.out_root, "asset_ledger.jsonl")
    prior = read_ledger(ledger_path)
    ledger_lock = threading.Lock()

    with open(os.path.join(REPO, "workflows", "asset3d-pixal3d-multiview-ultrashape.json"), encoding="utf-8") as f:
        workflow_doc = json.load(f)
    object_info = None

    summary = {"pass": [], "warn": [], "fail": [], "skipped": []}
    futures = []

    with ThreadPoolExecutor(max_workers=max(1, args.cpu_workers)) as pool:
        for spec in specs:
            name = spec["name"]
            views = {n: find_view(spec["views"], n) for n in SIDES + POLES + ("concept",)}
            missing = [n for n in SIDES if not views[n]]
            if missing:
                summary["skipped"].append({"name": name, "reason": f"missing views: {missing}"})
                continue
            phash = hash_views_and_params(views, spec)
            hist = [r for r in prior if r.get("name") == name]
            same_hash = [r for r in hist if r.get("params_hash") == phash]
            if not args.force:
                if any(r.get("verdict") in ("pass", "warn") for r in same_hash):
                    summary["skipped"].append({"name": name, "reason": "already passed with identical params"})
                    continue
                if any(r.get("verdict") == "fail" for r in same_hash):
                    summary["skipped"].append({"name": name, "reason": "identical params already failed (change params or pass --force)"})
                    continue
                if len(hist) >= args.max_attempts:
                    summary["skipped"].append({"name": name, "reason": f"max_attempts ({args.max_attempts}) reached"})
                    continue

            if object_info is None:
                wait_comfy_idle(args.url)
                object_info = get(args.url + "/object_info")

            print(f"[GPU start] {name} (hash={phash})", flush=True)
            try:
                raw_glb, gpu_s = generate_gpu_stage(spec, views, args.comfy_input, comfy_output, args.url,
                                                    workflow_doc, object_info, args.timeout)
                print(f"[GPU done]  {name} in {gpu_s}s -> dispatching to CPU lane", flush=True)
                futures.append(pool.submit(
                    postprocess_cpu_stage, spec, views, raw_glb, gpu_s, phash, args.out_root, args, ledger_path, ledger_lock
                ))
            except Exception as e:
                row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "name": name, "params_hash": phash,
                       "gpu_s": 0, "cpu_s": 0, "verdict": "fail", "fails": [str(e)], "warns": []}
                append_ledger(ledger_path, ledger_lock, row)
                summary["fail"].append(row)

        for fut in futures:
            res = fut.result()
            summary[res["verdict"]].append(res)

    print("BATCH " + json.dumps({
        "pass": len(summary["pass"]),
        "warn": len(summary["warn"]),
        "fail": len(summary["fail"]),
        "skipped": summary["skipped"],
        "failed_reports": [r.get("qa_json") or r.get("fails") for r in summary["fail"]],
        "ledger": ledger_path,
    }))
    sys.exit(2 if summary["fail"] else 0)


if __name__ == "__main__":
    main()
