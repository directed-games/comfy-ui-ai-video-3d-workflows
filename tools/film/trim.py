"""Cut a shot out of a raw take: from a start point, for the shot's length, at a playback speed, through a window.

    python tools/film/trim.py raw_take.mp4 shot.mp4 --start 1.5 --seconds 2.4 [--speed 1.5] [--window 0.1,0.05,1.2]
                              [--size 1280x720] [--fps 24] [--peak-at 0.6]

A take is rendered longer than its shot and the shot is cut from inside it: the first and last second of a generated
take are where it wakes up and where it runs out of idea. Lipsync takes are fed their audio with a lead-in for the same
reason (lead_in_audio.py), and the shot then starts --start = that lead-in into the take.

--speed 1.5   plays the take that much faster: seconds * speed of it fill the shot. Image-to-video models move people
              slower than life (measure with walk_cadence.py); 1.3 to 1.6 brings a walk back to a human pace.
--window      left,top,zoom: keep only part of the picture. left and top are fractions of the frame, the part kept is
              1/zoom of its width and height. Frames out something that drifted into a corner.
--peak-at T   instead of --start: put the take's biggest movement T seconds into the shot (an impact, a key struck).
Prints one line of JSON saying what was cut from where.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clips  # noqa: E402


def motion_peak(path, fps):
    """Seconds into the take at which the picture changes most (3-frame average)."""
    f = clips.read(path, size=(96, 54), fps=fps, gray=True).astype(np.float32)
    d = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))
    d = np.convolve(d, np.ones(3) / 3, mode="same")
    return (int(d.argmax()) + 1) / fps


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("take")
    p.add_argument("out")
    p.add_argument("--start", type=float, help="seconds into the take where the shot begins")
    p.add_argument("--peak-at", type=float, help="seconds into the shot where the take's biggest movement should fall")
    p.add_argument("--seconds", type=float, required=True, help="length of the shot")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--window", help="left,top,zoom")
    p.add_argument("--size", default="1280x720")
    p.add_argument("--fps", type=int, default=24)
    args = p.parse_args()
    w, h = (int(v) for v in args.size.split("x"))
    length = clips.probe(args.take)["seconds"]
    used = args.seconds * args.speed
    if args.peak_at is not None:
        start = float(np.clip(motion_peak(args.take, args.fps) - args.peak_at * args.speed, 0.0, max(0.0, length - used)))
    elif args.start is not None:
        start = args.start
    else:
        start = max(0.0, (length - used) / 2)        # the middle of the take: the same handle at each end
    if start + used > length + 0.05:
        sys.exit(f"the take is {length:.2f} s: {used:.2f} s from {start:.2f} s does not fit")
    vf = f"fps={args.fps},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},setsar=1"
    if args.window:
        x, y, z = (float(v) for v in args.window.split(","))
        vf = f"crop=iw/{z:.4f}:ih/{z:.4f}:iw*{x:.4f}:ih*{y:.4f}," + vf
    if abs(args.speed - 1.0) > 1e-3:
        vf = f"setpts=PTS/{args.speed:.4f}," + vf
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", args.take, "-t", f"{args.seconds:.3f}",
                    "-vf", vf, "-an", "-movflags", "+faststart", "-c:v", "libx264", "-crf", "14", "-preset", "medium",
                    "-pix_fmt", "yuv420p", args.out], check=True)
    print(json.dumps({"take": Path(args.take).name, "take_seconds": round(length, 3), "shot_starts_at": round(start, 3),
                      "seconds": args.seconds, "speed": args.speed, "window": args.window, "out": args.out}))


if __name__ == "__main__":
    main()
