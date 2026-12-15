"""Which takes have a frozen background?

    python tools/film/background_motion.py take_a.mp4 take_b.mp4 ... [--map out.jpg] [--json out.json]

A lipsync model that is driven by a voice tends to move the singer and nothing else: the crowd, the lights and the rain
behind her stand still, and asking for movement in the prompt does not change it. This finds those takes so their
background can be shot separately (matte.py, plate.py, comp.py).

For each clip: how much each pixel's brightness changes through the take (standard deviation over time, at 160x90),
read in the two side strips of the frame, where a medium shot or close-up shows background and not the subject.

  side    median change in the side strips, 0-255. A background that is alive (beams sweeping, a crowd, rain) reads 4
          and up; a frozen one sits at the video's own noise, about 1 or below.
  still   share of the side strips that does not change at all (below 1.2)
  middle  the same median in the middle third, for comparison: the subject is moving
  STILL BACKGROUND   side < 1.5

--map writes one small picture per take where bright = moving. Clips are listed stillest first.
A wide shot, or a subject at the edge of frame, puts the subject in the side strips: read the map before trusting it.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clips  # noqa: E402

W, H = 160, 90


def measure(path):
    f = clips.read(path, size=(W, H), gray=True).astype(np.float32)
    if len(f) < 6:
        return None, None
    f = (f[:-1] + f[1:]) / 2                       # pair up frames: halves the codec's flicker
    sd = f.std(0)
    k = int(W * 0.2)
    side = np.concatenate([sd[:, :k].ravel(), sd[:, -k:].ravel()])
    row = {"clip": "/".join(Path(path).parts[-2:]), "frames": int(len(f) + 1), "side": round(float(np.median(side)), 2),
           "still": round(float((side < 1.2).mean()), 2), "middle": round(float(np.median(sd[:, W // 3:2 * W // 3])), 2)}
    row["still_background"] = bool(row["side"] < 1.5)
    return row, sd


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("clip", nargs="+")
    p.add_argument("--map", help="write the motion maps to this picture")
    p.add_argument("--json", help="write the rows to this file")
    args = p.parse_args()
    rows, tiles = [], []
    for clip in args.clip:
        row, sd = measure(clip)
        if row is None:
            print(f"{Path(clip).name}: too short to measure")
            continue
        rows.append(row)
        im = Image.fromarray(np.uint8(np.clip(sd * 16, 0, 255))).resize((W * 2, H * 2), Image.NEAREST).convert("RGB")
        ImageDraw.Draw(im).text((3, 2), f"{row['clip'][:30]} side {row['side']}", fill=(255, 220, 60), font=clips.label_font(11))
        tiles.append((row["side"], im))
    rows.sort(key=lambda r: r["side"])
    for r in rows:
        print(f"{r['clip'][:44]:44} side {r['side']:5.2f}  still {r['still']:.2f}  middle {r['middle']:5.2f}"
              f"{'  STILL BACKGROUND' if r['still_background'] else ''}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    if args.map and tiles:
        tiles = [t for _, t in sorted(tiles, key=lambda t: t[0])]
        cols = min(6, len(tiles))
        sheet = Image.new("RGB", (cols * W * 2, ((len(tiles) + cols - 1) // cols) * H * 2), (20, 20, 20))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * W * 2, (i // cols) * H * 2))
        sheet.save(args.map, quality=88)
        print(f"{args.map}: {len(tiles)} map(s), bright = moving")


if __name__ == "__main__":
    main()
