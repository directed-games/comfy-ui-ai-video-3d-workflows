"""Is it still the same person? Every picture or take against the character's reference headshot.

    python tools/film/likeness.py reference.png sheet.jpg frame_a.png take_b.mp4 ... [--n 3] [--models DIR]

For each picture, and for --n frames spread across each clip:

  like   cosine similarity of the face to the reference (InsightFace ArcFace). Close-ups of the same character sit
         around 0.6 to 0.8; a shot where the face has drifted to somebody else drops well below that.
  face   face height in pixels of a 1344-wide frame. Under about 110 px an image model is drawing the face from the
         prompt alone, whatever reference it was given: wide shots are where identity drifts, and where a head pass
         (regenerate the head at close-up size from the reference, lay it back in) earns its time.
  eyes   median colour of the iris ring: hue in degrees and saturation 0-1 (needs eyes about 10 px across or more).
         Video models pull pale eyes toward blue (hue 190 to 250).

Writes the sheet (face and eye crops beside each row, to look at) and the rows as <sheet>.json. The sheet must be a
.jpg that is not one of the inputs. The score is a pointer for which pictures to look at: the reference decides, by
eye. A stylised or non-human character scores lower across the board and may not be found at all in profile; compare
its numbers with each other, not with these ranges.
"""
import argparse
import colorsys
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faces  # noqa: E402

TILE_H = 150
STILLS = {".png", ".jpg", ".jpeg", ".webp"}


def iris(img, eye, ipd):
    """Median colour of the iris ring around one eye centre -> (rgb, hue in degrees, saturation) or None."""
    r0, r1 = 0.035 * ipd, 0.085 * ipd
    if r1 < 3.0:
        return None
    x, y = eye
    yy, xx = np.mgrid[int(y - r1) - 1:int(y + r1) + 2, int(x - r1) - 1:int(x + r1) + 2]
    ok = (yy >= 0) & (yy < img.shape[0]) & (xx >= 0) & (xx < img.shape[1])
    d = np.hypot(xx - x, yy - y)
    ring = ok & (d >= r0) & (d <= r1) & (np.abs(yy - y) <= 0.05 * ipd)      # a band through the middle: lids cut the rest
    px = img[yy[ring], xx[ring]].astype(np.float32)[:, ::-1]
    if len(px) < 6:
        return None
    lum = px.mean(1)
    keep = px[(lum > np.percentile(lum, 25)) & (lum < np.percentile(lum, 90))]     # drop pupil, lashes and catchlights
    rgb = np.median(keep if len(keep) >= 4 else px, 0)
    h, s, _ = colorsys.rgb_to_hsv(*(rgb / 255.0))
    return [int(v) for v in rgb], round(h * 360), round(s, 2)


def measure(app, img, ref):
    f = faces.biggest(app, img)
    if f is None:
        return None
    y0, y1 = f.bbox[1], f.bbox[3]
    le, re = f.kps[0], f.kps[1]
    ipd = float(np.hypot(*(re - le)))
    row = {"like": round(float(np.dot(f.normed_embedding, ref)), 2), "face": round(float(y1 - y0) * 1344 / img.shape[1]),
           "bbox": [float(v) for v in f.bbox], "kps": f.kps.tolist(), "ipd": ipd}
    eyes = [e for e in (iris(img, le, ipd), iris(img, re, ipd)) if e]
    if eyes:
        rgb = np.mean([e[0] for e in eyes], 0)
        h, s, _ = colorsys.rgb_to_hsv(*(rgb / 255.0))
        row.update(eye_rgb=[int(v) for v in rgb], hue=round(h * 360), sat=round(s, 2))
    return row


def crop(img, cx, cy, w, h, size):
    m = np.float32([[size[0] / w, 0, size[0] / 2 - cx * size[0] / w], [0, size[1] / h, size[1] / 2 - cy * size[1] / h]])
    return cv2.warpAffine(img, m, size, flags=cv2.INTER_CUBIC if size[0] / w > 1 else cv2.INTER_AREA, borderValue=(20, 20, 20))


def tile(img, row, label):
    w = 620
    out = np.full((TILE_H + 22, w, 3), 20, np.uint8)
    cv2.putText(out, label[:86], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
    if row is None:
        small = cv2.resize(img, (int(TILE_H * img.shape[1] / img.shape[0]), TILE_H), interpolation=cv2.INTER_AREA)
        out[22:, :min(w, small.shape[1])] = small[:, :w]
        return out
    x0, y0, x1, y1 = row["bbox"]
    cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2 - 0.12 * (y1 - y0), 1.9 * max(x1 - x0, y1 - y0)
    out[22:, :TILE_H] = crop(img, cx, cy, side, side, (TILE_H, TILE_H))
    ex, ey = (np.array(row["kps"][0]) + np.array(row["kps"][1])) / 2
    out[22:, TILE_H + 6:TILE_H + 406] = crop(img, ex, ey, 2.3 * row["ipd"], 2.3 * row["ipd"] * TILE_H / 400, (400, TILE_H))
    if "eye_rgb" in row:
        out[22:, TILE_H + 412:TILE_H + 464] = row["eye_rgb"][::-1]
    return out


def clip_frames(path, n):
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                               capture_output=True, text=True).stdout.strip() or 0)
    for k in range(n):
        t = dur * (k + 0.5) / n
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1", "-f",
                              "image2pipe", "-vcodec", "png", "-"], capture_output=True).stdout
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
        if img is not None:
            yield round(t, 2), img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference", help="the character's headshot")
    p.add_argument("sheet", help="the sheet to write (.jpg)")
    p.add_argument("item", nargs="+", help="pictures and clips")
    p.add_argument("--n", type=int, default=3, help="frames looked at in each clip")
    p.add_argument("--models", help="InsightFace model folder (default: INSIGHTFACE_HOME, then ~/.insightface)")
    args = p.parse_args()
    sheet = Path(args.sheet)
    if sheet.suffix.lower() != ".jpg" or str(sheet) in args.item or args.sheet == args.reference:
        sys.exit("the sheet is a new .jpg, never one of the pictures: likeness.py <reference> <sheet.jpg> <pictures and clips>")
    app = faces.load(["detection", "recognition"], det_size=(1280, 736), det_thresh=0.35, root=args.models)
    ref_img = cv2.imread(args.reference)
    if ref_img is None:
        sys.exit(f"cannot read the reference {args.reference}")
    ref_face = faces.biggest(app, ref_img)
    if ref_face is None:
        sys.exit(f"no face found in the reference {args.reference}")
    ref = ref_face.normed_embedding
    items = []
    for item in args.item:
        if Path(item).suffix.lower() in STILLS:
            img = cv2.imread(item)
            if img is None:
                sys.exit(f"cannot read {item}")
            items.append((Path(item).name, img, {"file": item}))
        else:
            items += [(f"{Path(item).name} @{t}s", img, {"file": item, "t": t}) for t, img in clip_frames(item, args.n)]
    rows, tiles = [], []
    for label, img, meta in items:
        row = measure(app, img, ref)
        if row is None:
            text = f"{label}  no face found"
            rows.append({**meta, "face": None})
        else:
            eye = f"eyes hue {row['hue']} sat {row['sat']}" if "hue" in row else "eyes too small"
            text = f"{label}  like {row['like']:.2f}  face {row['face']}px  {eye}"
            rows.append({**meta, **{k: row[k] for k in ("like", "face", "hue", "sat", "eye_rgb") if k in row}})
        print(text, flush=True)
        tiles.append(tile(img, row, text))
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 20))
    cv2.imwrite(str(sheet), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    sheet.with_suffix(".json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{sheet}: {len(rows)} row(s); rows in {sheet.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
