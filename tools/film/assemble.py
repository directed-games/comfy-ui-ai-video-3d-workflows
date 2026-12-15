"""The edit, as a file: shots in order, laid against the song, encoded once.

    python tools/film/assemble.py edit.json film.mp4 [--draft] [--from 60] [--to 90]

edit.json:
    {"fps": 24, "size": [1280, 720],
     "audio": "song.wav",            the song; picture time 0 is song time "audio_start" (default 0)
     "silence_at": 227.46,           optional: the sound is faded out here (30 ms) and stays silent
     "grain": 2.6,                   optional: film grain laid over every frame (standard deviation, 0-255)
     "shots": [{"clip": "takes/a.mp4", "to": 2.40},                    a trimmed shot, played from its first frame
               {"clip": "takes/b.mp4", "to": 4.10, "start": 0.5},      ... or from `start` seconds into the clip
               {"still": "frames/c.png", "to": 5.00},                  a picture, held
               {"black": true, "to": 5.50}],
     "card": {"seconds": 6.0, "lines": [["directed by", 26], ["A Name", 96], ["a line under it", 26]]}}

Each shot runs until its "to", in seconds of the film: the cut points are the edit, and they come from the song
(listen.py). Frame counts are taken from those times, not added up from lengths, so the picture cannot drift off the
music however many shots there are. A clip that is too short holds its last frame, and the tool says so. Paths are
relative to the edit file. The card is an end credit over black: it follows the last shot, fades up and down (0.4 s of
black at each end), and is centred; a line is [text, size] or [text, size, font file].

--draft        half size and fast: for looking at a cut, not for showing
--from --to    only the shots that fall in this stretch of the film, with their sound, for checking one passage

Everything is decoded to frames and encoded once (H.264 CRF 15, AAC 256k), so a shot is never re-compressed on its way
into the film. Effects that belong to one film (a glitch on a word, text typed in time with a voice) are per-frame
functions in that film's own copy of this script, placed by song time.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clips  # noqa: E402


def still(path, size):
    im = Image.open(path).convert("RGB")
    s = max(size[0] / im.width, size[1] / im.height)
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    x, y = (im.width - size[0]) // 2, (im.height - size[1]) // 2
    return np.asarray(im.crop((x, y, x + size[0], y + size[1])))


def card_frames(card, size, fps):
    w, h = size
    layer = Image.new("RGB", size, (0, 0, 0))
    d = ImageDraw.Draw(layer)
    rows = []
    for line in card["lines"]:
        text, px = line[0], int(line[1])
        try:
            font = ImageFont.truetype(line[2], px) if len(line) > 2 else clips.label_font(px)
        except OSError:
            sys.exit(f"font not found: {line[2]}")
        box = d.textbbox((0, 0), text, font=font)
        rows.append((text, font, box[2] - box[0], int(px * 1.45)))
    y = (h - sum(r[3] for r in rows)) // 2
    for text, font, tw, lh in rows:
        d.text(((w - tw) // 2, y), text, font=font, fill=(236, 232, 224))
        y += lh
    full = np.asarray(layer).astype(np.float32)
    n, edge, fade = int(round(card["seconds"] * fps)), int(round(0.4 * fps)), int(round(0.7 * fps))
    for i in range(n):
        k = min((i - edge) / fade, (n - 1 - edge - i) / fade)
        k = float(np.clip(k, 0, 1))
        yield np.uint8(full * (k * k * (3 - 2 * k)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("edit"), p.add_argument("out")
    p.add_argument("--draft", action="store_true")
    p.add_argument("--from", dest="t_from", type=float, default=0.0)
    p.add_argument("--to", dest="t_to", type=float, default=1e9)
    args = p.parse_args()
    edit_path = Path(args.edit).resolve()
    edit = json.loads(edit_path.read_text(encoding="utf-8"))
    base, fps = edit_path.parent, int(edit.get("fps", 24))
    W, H = edit.get("size", [1280, 720])
    fi = lambda t: int(round(t * fps))                                        # noqa: E731
    shots, t = [], 0.0
    for s in edit["shots"]:
        if s["to"] <= t:
            sys.exit(f"shot ending at {s['to']} does not come after {t}: the 'to' times must rise")
        if s["to"] > args.t_from and t < args.t_to:
            shots.append((t, s))
        t = s["to"]
    if not shots:
        sys.exit("no shot in that stretch")
    start = shots[0][0]
    whole = shots[-1][1] is edit["shots"][-1]
    ow, oh = (W // 2, H // 2) if args.draft else (W, H)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-"]
    if edit.get("audio"):
        af = "apad"
        if edit.get("silence_at") is not None:
            af = f"afade=t=out:st={edit['silence_at'] - 0.03 - fi(start) / fps:.4f}:d=0.03,apad"
        cmd += ["-ss", f"{edit.get('audio_start', 0.0) + fi(start) / fps:.4f}", "-i", str(base / edit["audio"]),
                "-map", "0:v", "-map", "1:a", "-af", af, "-c:a", "aac", "-b:a", "256k", "-shortest"]
    cmd += ["-vf", f"scale={ow}:{oh}", "-c:v", "libx264", "-crf", "23" if args.draft else "15", "-preset",
            "veryfast" if args.draft else "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    rng, grain, total, short = np.random.default_rng(1), float(edit.get("grain", 0)), 0, []

    def put(frame):
        if grain:
            frame = np.uint8(np.clip(frame.astype(np.float32) + rng.normal(0, grain, (H, W, 1)).astype(np.float32), 0, 255))
        enc.stdin.write(frame.tobytes())

    for t0, s in shots:
        n = fi(s["to"]) - fi(t0)
        if s.get("clip"):
            frames = clips.read(base / s["clip"], size=(W, H), fps=fps, start=float(s.get("start", 0.0)), frames=n)
            if len(frames) < n:
                short.append(f"{s['clip']} ({len(frames)} of {n} frames)")
            frames = clips.hold(frames, n) if len(frames) else np.zeros((n, H, W, 3), np.uint8)
        elif s.get("still"):
            frames = np.repeat(still(base / s["still"], (W, H))[None], n, axis=0)
        else:
            frames = np.zeros((n, H, W, 3), np.uint8)
        for f in frames:
            put(f)
        total += n
    if edit.get("card") and whole:
        for f in card_frames(edit["card"], (W, H), fps):
            put(f)
            total += 1
    enc.stdin.close()
    if enc.wait():
        sys.exit("ffmpeg failed")
    print(f"{args.out}: {len(shots)} shot(s), {total} frames, {total / fps:.2f}s{' (draft)' if args.draft else ''}")
    if short:
        print("held on their last frame (clip shorter than the shot): " + ", ".join(short))


if __name__ == "__main__":
    main()
