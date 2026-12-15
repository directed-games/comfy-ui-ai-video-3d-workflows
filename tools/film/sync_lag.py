"""Lipsync, measured: is the mouth early or late against the voice, and does the singer stop singing?

    python tools/film/sync_lag.py take.mp4 fed_audio.wav [--start 1.5] [--seconds 2.4] [--range 10] [--models DIR]

take         a raw lipsync take
fed_audio    the audio it was rendered from, starting where the take starts (lead_in_audio.py writes it)
--start      seconds into the take where the shot begins (the lead-in); --seconds its length. Only that window is
             judged: what happens in the handles is cut away.

The mouth opening is read in every frame (InsightFace's 106 landmarks, as a share of face height) and laid against the
loudness of the audio, frame by frame.

  lag      frames the MOUTH is behind the voice at the best fit (+ = mouth late, - = mouth early). At 24 fps two
           frames are 83 ms.
  r0       fit with no shift;  rbest  fit at the best shift. A take is suspect (<<<) when the lag is 3 frames or more
           AND rbest is clearly above r0. A flat curve (r0 about equal to rbest) says nothing either way.
  dead     share of the voiced frames where the mouth is near closed AND not moving. A held open note does not count.
  longest  the longest such stretch, in seconds
  range    how far the mouth opens over the shot (share of face height); tiny = mumbling
  FLAG     longest >= 0.7 s, or dead >= 0.35, or range < 0.02: look at this take, or roll another seed

Loudness is not the mouth: a loud held vowel with a still open mouth is good singing and a poor fit. So this is a
pointer for which takes to look at, not a judge. A take that is consistently late by a few frames is fixed without a
re-render by cutting the shot that many frames later in the take.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clips  # noqa: E402
import faces  # noqa: E402


def bgr_frames(path, fps):
    info = clips.probe(path)
    w, h = info["width"], info["height"]
    proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={fps}", "-f", "rawvideo", "-pix_fmt",
                             "bgr24", "-"], stdout=subprocess.PIPE)
    while True:
        b = proc.stdout.read(w * h * 3)
        if len(b) < w * h * 3:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
    proc.wait()


def aperture(app, path, fps):
    """Mouth opening per frame as a share of face height (NaN where no face is found)."""
    lms, boxes = [], []
    for img in bgr_frames(path, fps):
        f = faces.biggest(app, img)
        lms.append(None if f is None else f.landmark_2d_106)
        boxes.append(None if f is None else f.bbox)
    ok = [i for i, l in enumerate(lms) if l is not None]
    ap = np.full(len(lms), np.nan)
    if len(ok) < 8:
        return ap
    rel = np.stack([(lms[i][:, 1] - boxes[i][1]) / (boxes[i][3] - boxes[i][1]) for i in ok])
    cand = np.arange(33, 106)
    mouth = cand[np.argsort(rel[:, cand].mean(0))[-20:]]       # the 20 inner landmarks lowest on the face = the mouth
    for i in ok:
        ys = lms[i][mouth, 1]
        ap[i] = (ys.max() - ys.min()) / (boxes[i][3] - boxes[i][1])
    return ap


def loudness(wav, n, fps):
    y, sr = sf.read(str(wav), always_2d=True)
    y = y.mean(1)
    out = np.zeros(n)
    for i in range(n):
        seg = y[int(i / fps * sr):int((i + 1) / fps * sr)]
        out[i] = np.sqrt(np.mean(seg ** 2)) if len(seg) else 0.0
    return np.convolve(out, np.ones(3) / 3, mode="same")


def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("take"), p.add_argument("audio")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--seconds", type=float)
    p.add_argument("--range", type=int, default=10, help="frames to slide either way")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--models", help="InsightFace model folder (default: INSIGHTFACE_HOME, then ~/.insightface)")
    args = p.parse_args()
    fps = args.fps
    app = faces.load(["detection", "landmark_2d_106"], root=args.models)
    ap = aperture(app, args.take, fps)
    env = loudness(args.audio, len(ap), fps)
    f0 = int(round(args.start * fps))
    f1 = min(len(ap), int(round((args.start + args.seconds) * fps))) if args.seconds else len(ap)
    name = Path(args.take).name
    found = ~np.isnan(ap)
    if found[f0:f1].mean() < 0.5 or found.sum() < 12:
        print(f"{name}: face found in {found[f0:f1].mean():.0%} of the shot's frames - not measured")
        return
    idx = np.arange(len(ap))
    apf = np.convolve(np.interp(idx, idx[found], ap[found]), np.ones(3) / 3, mode="same")
    fit = {}
    for lag in range(-args.range, args.range + 1):
        x = apf[max(0, f0 + lag):f1 + lag]
        y = env[max(0, f0 + lag) - lag:f1]
        n = min(len(x), len(y))
        if n > 12 and x[:n].std() > 1e-9 and y[:n].std() > 1e-9:
            fit[lag] = float(np.corrcoef(x[:n], y[:n])[0, 1])
    if 0 not in fit:
        print(f"{name}: the window is too short, or silent - not measured")
        return
    best = max(fit, key=fit.get)
    suspect = abs(best) >= 3 and fit[best] - fit[0] > 0.08
    print(f"{name}: lag {best:+d} frames ({best / fps * 1000:+.0f} ms)  r0 {fit[0]:.2f}  rbest {fit[best]:.2f}{'  <<<' if suspect else ''}")
    w_ap, w_env = ap[f0:f1], env[f0:f1]
    lo, hi = np.nanpercentile(ap, 5), np.nanpercentile(ap, 95)
    norm = (w_ap - lo) / max(hi - lo, 1e-6)
    voiced = w_env > 0.15 * max(w_env.max(), 1e-9)
    act = np.array([np.nanmax(norm[max(0, i - 6):i + 7]) - np.nanmin(norm[max(0, i - 6):i + 7])
                    if np.any(~np.isnan(norm[max(0, i - 6):i + 7])) else np.nan for i in range(len(norm))])
    dead = voiced & (np.nan_to_num(norm, nan=0.0) < 0.35) & (np.nan_to_num(act, nan=0.0) < 0.25)
    share, longest = float(dead.sum() / max(voiced.sum(), 1)), longest_run(dead) / fps
    rng = float(np.nanpercentile(w_ap, 95) - np.nanpercentile(w_ap, 5))
    flag = longest >= 0.7 or share >= 0.35 or rng < 0.02
    print(f"{name}: dead {share:.2f}  longest {longest:.2f}s  range {rng:.3f}  voiced {voiced.mean():.2f}  "
          f"face {found[f0:f1].mean():.2f}{'  FLAG' if flag else ''}")


if __name__ == "__main__":
    main()
