"""Contact sheet: n frames across each clip, one row per clip, to look at takes without playing them.

    python tools/film/sheet.py sheet.jpg take_a.mp4 take_b.mp4 [--n 6] [--tile 420] [--crop 0.5,0.3,0.12]

--crop cx,cy,half (fractions of the width, the height and the width) adds a row under each clip with that square
enlarged: a face, a hand, the corner where something drifted in. Each tile is labelled with its time in the clip.

A sheet answers "what happens in this take" and "is it still the same person". It does not show pace or lipsync;
those are measured (walk_cadence.py, sync_lag.py) or watched.
"""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clips  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("clip", nargs="+")
    p.add_argument("--n", type=int, default=6, help="frames per clip")
    p.add_argument("--tile", type=int, default=420, help="tile width in pixels")
    p.add_argument("--crop", help="cx,cy,half: an enlarged square under each frame")
    args = p.parse_args()
    crop = [float(v) for v in args.crop.split(",")] if args.crop else None
    font, rows = clips.label_font(13), []
    for clip in args.clip:
        info = clips.probe(clip)
        frames = clips.read(clip)
        w, h, tile = info["width"], info["height"], args.tile
        th = int(tile * h / w)
        row = Image.new("RGB", (tile * args.n, th + 16 + (tile if crop else 0)), (18, 18, 18))
        d = ImageDraw.Draw(row)
        for k in range(args.n):
            i = int(round(k * (len(frames) - 1) / max(1, args.n - 1)))
            im = Image.fromarray(frames[i])
            row.paste(im.resize((tile, th)), (k * tile, 16))
            d.text((k * tile + 4, 1), f"{Path(clip).name[:34]} {i / info['fps']:.2f}s", fill=(255, 230, 120), font=font)
            if crop:
                cx, cy, half = crop[0] * w, crop[1] * h, crop[2] * w
                box = (int(cx - half), int(cy - half), int(cx + half), int(cy + half))
                row.paste(im.crop(box).resize((tile, tile), Image.LANCZOS), (k * tile, 16 + th))
        rows.append(row)
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), (18, 18, 18))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    sheet.save(args.out, quality=90)
    print(f"{args.out}: {sheet.width}x{sheet.height}, {len(rows)} clip(s)")


if __name__ == "__main__":
    main()
