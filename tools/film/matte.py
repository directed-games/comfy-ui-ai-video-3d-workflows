"""Cut the subject out of a take, frame by frame, or out of a still (BiRefNet, on a running ComfyUI).

    python tools/film/matte.py take.mp4  take_matte.mp4  [--url http://127.0.0.1:8188] [--wait] [--size 1280x720]
    python tools/film/matte.py frame.png frame_mask.png

The matte is a grey clip (or picture): white where the subject is. comp.py lays the take over a new background with it;
plate.py uses the still's mask to wipe the subject off a frame.

Uses ComfyUI's own LoadBackgroundRemovalModel and RemoveBackground nodes with birefnet.safetensors (listed in
models.json, folder background_removal), and VideoHelperSuite's VHS_LoadVideoPath to read a clip, so the clip's path must
be one the ComfyUI machine can open. Refuses to start while ComfyUI is busy unless --wait. The frames ComfyUI saves stay
in its output folder under film/matte/.

A re-rendered take needs its matte made again: a matte from another take of the same shot does not fit.
"""
import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clips  # noqa: E402

STILLS = {".png", ".jpg", ".jpeg", ".webp"}


def graph(loader, tag):
    return {"1": loader,
            "2": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": "birefnet.safetensors"}},
            "3": {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["2", 0], "image": ["1", 0], "resolution": 1024}},
            "4": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
            "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": f"film/matte/{tag}"}}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="a clip, or a still")
    p.add_argument("out", help="matte clip (.mp4), or mask picture for a still")
    p.add_argument("--url", default="http://127.0.0.1:8188")
    p.add_argument("--wait", action="store_true", help="queue behind whatever ComfyUI is doing")
    p.add_argument("--size", help="WxH of the matte clip (default: the take's own size)")
    p.add_argument("--timeout", type=int, default=1800)
    args = p.parse_args()
    src = Path(args.source).resolve()
    tag = f"{src.stem[:40]}_{time.strftime('%H%M%S')}"
    clips.comfy_start(args.url, args.wait)
    t0 = time.time()
    if src.suffix.lower() in STILLS:
        loader = {"class_type": "LoadImage", "inputs": {"image": clips.comfy_upload(args.url, src)}}
        saved = clips.comfy_run(args.url, graph(loader, tag), args.timeout)
        mask = Image.open(io.BytesIO(saved[0][1])).convert("L").resize(Image.open(src).size, Image.BILINEAR)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        mask.save(args.out)
        cover = float((np.asarray(mask) > 127).mean())
        print(f"{args.out}: mask of {src.name}, the subject covers {cover:.0%} of the frame ({time.time() - t0:.0f}s)")
        return
    info = clips.probe(src)
    w, h = (int(v) for v in args.size.split("x")) if args.size else (info["width"], info["height"])
    loader = {"class_type": "VHS_LoadVideoPath", "inputs": {"video": str(src), "force_rate": 0, "custom_width": 0,
                                                            "custom_height": 0, "frame_load_cap": 0,
                                                            "skip_first_frames": 0, "select_every_nth": 1}}
    saved = clips.comfy_run(args.url, graph(loader, tag), args.timeout)
    frames = np.stack([np.asarray(Image.open(io.BytesIO(data)).convert("L").resize((w, h), Image.BILINEAR)) for _, data in saved])
    clips.write(args.out, frames, fps=round(info["fps"]), crf=10, gray=True)
    cover = float((frames > 127).mean())
    note = "" if len(frames) == info["frames"] else f" (the take has {info['frames']})"
    print(f"{args.out}: {len(frames)} frames{note}, the subject covers {cover:.0%} of the frame ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
