"""Two layers: the singer from her lipsync take, laid over a background that was shot on its own and moves.

    python tools/film/comp.py take.mp4 matte.mp4 background.mp4 out.mp4 [--fps 24] [--size 1280x720]
                              [--bg-start 0.8] [--push 0.035] [--freeze-at 2.1] [--bg-zoom 1.0,1.04]

take         the trimmed lipsync take (trim.py)
matte        her cut-out from that same take (matte.py)
background   the plate set in motion by an image-to-video workflow (plate.py, then e.g. movement-pikah3 with no end
             frame and a prompt that describes only what the place does), or a still picture for a world that stands
out           the composite, as long as the take

The matte is steadied through time (3 frames), pulled in one pixel so none of the take's old background rides along on
her edge, and softened. The background is read from --bg-start seconds in: the first moments of a generated clip are
where it is still waking up.

--push P       a slow push-in the take never made: she grows by P over the shot and the world behind her by 0.4 P, so
               she comes forward faster than the background, as she would under a real lens
--freeze-at T  the background stops on its frame at T seconds and holds (the band drops out, the world stops, she
               does not)
--bg-zoom a,b  a slow move on the background alone, from a to b times closer
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clips  # noqa: E402

STILLS = {".png", ".jpg", ".jpeg", ".webp"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("take"), p.add_argument("matte"), p.add_argument("background"), p.add_argument("out")
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--size", default="1280x720")
    p.add_argument("--bg-start", type=float, default=0.0)
    p.add_argument("--push", type=float, default=0.0)
    p.add_argument("--freeze-at", type=float)
    p.add_argument("--bg-zoom")
    args = p.parse_args()
    size = tuple(int(v) for v in args.size.split("x"))
    fg = clips.read(args.take, size=size, fps=args.fps)
    n = len(fg)
    a = clips.read(args.matte, size=size, fps=args.fps, gray=True)
    if abs(len(a) - n) > 2:
        sys.exit(f"the matte has {len(a)} frames and the take {n}: it was made from another take")
    a = clips.hold(a, n).astype(np.float32) / 255.0
    if Path(args.background).suffix.lower() in STILLS:
        im = Image.open(args.background).convert("RGB")
        s = max(size[0] / im.width, size[1] / im.height)
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        x, y = (im.width - size[0]) // 2, (im.height - size[1]) // 2
        bg = np.repeat(np.asarray(im.crop((x, y, x + size[0], y + size[1])))[None], n, axis=0)
    else:
        bg = clips.read(args.background, size=size, fps=args.fps, start=args.bg_start)
        if len(bg) < n:
            print(f"the background is {len(bg)} frames, the take {n}: its last frame is held for {n - len(bg)}")
        bg = clips.hold(bg, n)
    if args.freeze_at is not None:
        k = int(round(args.freeze_at * args.fps))
        bg = np.concatenate([bg[:k], np.repeat(bg[k:k + 1], n - k, axis=0)])
    if args.bg_zoom:
        z0, z1 = (float(v) for v in args.bg_zoom.split(","))
        bg = np.stack([clips.view(bg[i], z0 + (z1 - z0) * i / max(1, n - 1)) for i in range(n)])
    a = ndimage.uniform_filter1d(a, 3, axis=0, mode="nearest")
    a = np.stack([ndimage.gaussian_filter(ndimage.minimum_filter(f, 3), 1.1) for f in a])
    a = np.clip((a - 0.06) / 0.88, 0, 1)
    out = np.empty_like(fg)
    for i in range(n):
        t = i / max(1, n - 1)
        f, m, g = fg[i], a[i], bg[i]
        if args.push:
            f = clips.view(f, 1 + args.push * t)
            m = clips.view(np.uint8(m * 255), 1 + args.push * t, resample=Image.BILINEAR).astype(np.float32) / 255.0
            g = clips.view(g, 1 + args.push * 0.4 * t)
        m3 = m[..., None]
        out[i] = np.uint8(np.clip(f.astype(np.float32) * m3 + g.astype(np.float32) * (1 - m3), 0, 255))
    clips.write(args.out, out, fps=args.fps)
    print(f"{args.out}: {n} frames, she covers {float((a > 0.5).mean()):.0%} of the frame"
          f"{', with a push-in' if args.push else ''}{', the world stops at ' + str(args.freeze_at) + ' s' if args.freeze_at is not None else ''}")


if __name__ == "__main__":
    main()
