"""A match cut that holds: one face at one size and one place on screen through several shots, so that only the world
changes at each cut.

    python tools/film/face_lock.py a.mp4 b.mp4 c.mp4 --out-dir locked [--models DIR] [--size 1280x720] [--fps 24]
                                   [--measure] [--plan] [--only b.mp4] [--target U,x,y] [--headroom 2.2]

The clips are the trimmed shots in cutting order. The eyes and mouth are found in every frame (InsightFace, CPU) and the
track is smoothed over about a third of a second, so the head's own small movement stays. Each frame is then pushed in
(never out) and moved so that the point between the eyes sits on one point and the eye-to-mouth distance is one length.
The clips are written to --out-dir under their own names.

--measure     only print where the face is at the start and end of each clip, and the step at each cut. Run it on the
              written clips to check the lock: steps of 2 px or less do not show.
--plan        print the plan (the common size and point) and stop
--only        write only these clips. The others are still measured, so the plan is made from all of them.
--target      U,x,y: put the eyes at (x, y) with eye-to-mouth distance U instead of planning. For re-locking ONE
              re-rendered shot onto the lock its neighbours already have: their files are then not touched.
--headroom    how many eye-to-mouth lengths above the eyes must stay in the picture (hair, a hat, a crest). 2.2 holds
              a tall hairstyle; a bare head needs about 1.5.

The push-in is the smallest that lets every frame reach the point. A frame cannot be moved further than its zoom
leaves room for, and the tool says by how much a clip falls short of the mark at the frame edge. A take in which the
subject grows a lot (walking at the camera) has little room late in the take: cut it from an earlier window. When a
walking shot is re-rendered, match its head-bob to its neighbours as well, with the start point and speed in trim.py:
a lock holds the place of the face, not the phase of the walk.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clips  # noqa: E402
import faces  # noqa: E402


def track(app, frames):
    pts = np.full((len(frames), 3), np.nan)
    for i, f in enumerate(frames):
        face = faces.biggest(app, cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        if face is not None:
            pts[i] = faces.eyes_and_size(face)
    if np.isnan(pts[:, 0]).mean() > 0.5:          # no face in most of the clip (seen from behind): nothing to lock on
        return None
    idx = np.arange(len(frames))
    for c in range(3):
        ok = ~np.isnan(pts[:, c])
        pts[:, c] = np.interp(idx, idx[ok], pts[ok, c])
        pts[:, c] = np.convolve(np.pad(pts[:, c], 4, mode="edge"), np.ones(9) / 9, mode="valid")
    return pts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clip", nargs="+")
    p.add_argument("--out-dir")
    p.add_argument("--models", help="InsightFace model folder (default: INSIGHTFACE_HOME, then ~/.insightface)")
    p.add_argument("--size", default="1280x720")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--only", nargs="*")
    p.add_argument("--target")
    p.add_argument("--headroom", type=float, default=2.2)
    args = p.parse_args()
    W, H = (int(v) for v in args.size.split("x"))
    if not (args.measure or args.plan or args.out_dir):
        sys.exit("--out-dir is needed to write the locked clips (or --measure / --plan to only look)")
    app = faces.load(["detection"], det_size=(1280, 736), det_thresh=0.35, root=args.models)
    names = [Path(c).name for c in args.clip]
    if len(set(names)) != len(names):
        sys.exit("two clips share a file name: they would be written over each other")
    frames = {n: clips.read(c, size=(W, H), fps=args.fps) for n, c in zip(names, args.clip)}
    tr = {n: track(app, frames[n]) for n in names}
    lost = [n for n in names if tr[n] is None]
    if lost:
        sys.exit("no face to lock on in: " + ", ".join(lost) + " - nothing written")
    for n in names:
        t = tr[n]
        print(f"{n}: first eyes ({t[0, 0]:.0f},{t[0, 1]:.0f}) size {t[0, 2]:.1f}   last eyes ({t[-1, 0]:.0f},{t[-1, 1]:.0f}) "
              f"size {t[-1, 2]:.1f}", flush=True)
    for a, b in zip(names, names[1:]):
        (x0, y0, s0), (x1, y1, s1) = tr[a][-1], tr[b][0]
        print(f"cut {a} -> {b}: eyes step ({x1 - x0:+.0f},{y1 - y0:+.0f}) px, size {s1 / s0 - 1:+.1%}", flush=True)
    if args.measure:
        return
    allp = np.concatenate([tr[n] for n in names])

    def plan(push):
        """The common size (the largest median face times push) and the point the eyes are put on. Every frame is first
        scaled about the centre to the common size; a frame at zoom z can then be moved by half of what the scaling
        added, so each frame allows an interval for the point, and the point has to lie in all of them. Returns how
        far the intervals miss each other (<= 0: every frame reaches the point). Of the points that work the lowest is
        taken, to leave the headroom."""
        U = max(float(np.median(tr[n][:, 2])) for n in names) * push
        z = np.clip(U / allp[:, 2], 1.0, 1.7)
        c = np.array([W / 2, H / 2])
        pos = (allp[:, :2] - c) * z[:, None] + c
        lim = np.stack([W * (z - 1) / 2, H * (z - 1) / 2], 1)
        lo, hi = (pos - lim).max(0), (pos + lim).min(0)
        T = np.array([(lo[0] + hi[0]) / 2, hi[1] if hi[1] >= lo[1] else (lo[1] + hi[1]) / 2])
        return U, T, float((lo - hi).max())

    for push in (1.04, 1.06, 1.08, 1.10, 1.12, 1.14, 1.16, 1.18, 1.20):
        U, T, short = plan(push)
        if short <= 0 and T[1] >= args.headroom * U + 8:
            break
    reach = "all reach the point" if short <= 0 else f"miss the point by up to {short / 2:.0f} px"
    print(f"push {push}: frames {reach}; eyes at y {T[1]:.0f}, headroom to y {T[1] - args.headroom * U:.0f}", flush=True)
    print(f"plan: --target {U:.2f},{T[0]:.1f},{T[1]:.1f}", flush=True)
    if args.target:
        U, tx, ty = (float(v) for v in args.target.split(","))
        T = np.array([tx, ty])
        print(f"target given: eyes at ({tx:.1f},{ty:.1f}), eye-to-mouth {U:.2f}", flush=True)
    if args.plan:
        return
    only = {Path(c).name for c in args.only} if args.only else set(names)
    out_dir = Path(args.out_dir)
    if any(out_dir.resolve() == Path(c).resolve().parent for c in args.clip):
        sys.exit("--out-dir is the folder the clips are in: the locked clips would be written over their sources")
    for n in names:
        if n not in only:
            continue
        fr, t = frames[n], tr[n]
        out, worst = np.empty_like(fr), 0.0
        for i in range(len(fr)):
            z = float(np.clip(U / t[i, 2], 1.0, 1.7))
            dx, dy = T[0] - W / 2 - (t[i, 0] - W / 2) * z, T[1] - H / 2 - (t[i, 1] - H / 2) * z
            lim = (W * (z - 1) / 2, H * (z - 1) / 2)          # how far a frame at this zoom can move and stay covered
            worst = max(worst, abs(dx) - lim[0], abs(dy) - lim[1])
            out[i] = clips.view(fr[i], z, float(np.clip(dx, -lim[0], lim[0])), float(np.clip(dy, -lim[1], lim[1])))
        clips.write(out_dir / n, out, fps=args.fps)
        print(f"{out_dir / n}: locked, zoom {U / np.median(t[:, 2]):.2f}x"
              + (f", short of the mark by up to {worst:.0f} px (frame edge)" if worst > 1 else ""), flush=True)
    print(f"eyes at ({T[0]:.0f},{T[1]:.0f}), eye-to-mouth {U:.1f} px")


if __name__ == "__main__":
    main()
