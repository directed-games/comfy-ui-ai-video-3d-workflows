"""One shot out of two takes: the first frames from one take, the rest from a take that was started on its last frame.

    python tools/film/join.py first.mp4 --handover handover.png --at 13 [--first-start 36]
    python tools/film/join.py first.mp4 second.mp4 out.mp4 --at 13 [--first-start 36] [--frames 54] [--speed 1.0]
                              [--skip 0] [--sheet check.jpg] [--size 1280x720] [--fps 24]

The case it was written for: a lipsync take sings the word but cannot move the arm, and a movement take moves the arm
but cannot sing. Take the lipsync frames up to the end of the word (--at frames, counted from --first-start), save the
next frame as a picture (--handover), render the movement take FROM that picture, and join the two here. Both takes
are fitted to --size the same way the handover picture was, so the two halves sit on each other to the pixel: take the
picture with this tool and the same --size, not with a screenshot.

An image-to-video model hands its start frame back a touch darker and cooler than it was given, so a straight join
shows as a small colour step. The whole second take is brought back to the handover frame first (gain and offset per
channel, from the mean and spread of the two frames); the tool prints them, and the change per frame around the join,
the join itself in brackets, so a step can be seen in numbers. A join that did not show on screen read 9.6 among
neighbours of 4 to 6; the same join without the two takes fitted to one size read 16.

--speed  plays the second take faster (an even 2,1,2,1 cadence at 1.5). Leave it at 1.0 for a take that was prompted
         as one calm movement: sped-up generated motion reads as erratic.
--skip   frames of the second take to pass over before the join.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clips  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("first"), p.add_argument("second", nargs="?"), p.add_argument("out", nargs="?")
    p.add_argument("--handover", help="write the frame the second take is to be rendered from, and stop")
    p.add_argument("--size", default="1280x720")
    p.add_argument("--at", type=int, required=True, help="frames kept from the first take")
    p.add_argument("--first-start", type=int, default=0, help="frame of the first take where the shot begins")
    p.add_argument("--frames", type=int, help="length of the shot in frames (default: all the second take gives)")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--sheet", help="write 18 frames across the join to this picture")
    p.add_argument("--fps", type=int, default=24)
    args = p.parse_args()
    size = tuple(int(v) for v in args.size.split("x"))
    a = clips.read(args.first, size=size, fps=args.fps)
    k0, at = args.first_start, args.at
    if k0 + at >= len(a):
        sys.exit(f"the first take has {len(a)} frames: no frame {k0 + at} to hand over on")
    if args.handover:
        Image.fromarray(a[k0 + at]).save(args.handover)
        print(f"{args.handover}: frame {k0 + at} of {Path(args.first).name} at {size[0]}x{size[1]}")
        return
    if not (args.second and args.out):
        p.error("the second take and the output are needed (or --handover)")
    b = clips.read(args.second, size=size, fps=args.fps)
    rest = args.frames - at if args.frames else int((len(b) - 1 - args.skip) / args.speed) + 1
    idx = [args.skip + int(j * args.speed + 0.5) for j in range(rest)]
    if idx[-1] >= len(b):
        sys.exit(f"the second take has {len(b)} frames: frame {idx[-1]} is needed")
    hand, start = a[k0 + at].astype(np.float32), b[0].astype(np.float32)
    gain = hand.std((0, 1)) / np.maximum(start.std((0, 1)), 1e-6)
    off = hand.mean((0, 1)) - gain * start.mean((0, 1))
    b = np.clip(b.astype(np.float32) * gain + off, 0, 255).astype(np.uint8)
    out = np.concatenate([a[k0:k0 + at], b[idx]])
    diff = float(np.abs(hand - b[0].astype(np.float32)).mean())
    step = [float(np.abs(out[i + 1].astype(np.float32) - out[i].astype(np.float32)).mean()) for i in range(len(out) - 1)]
    print("colour match: gain", " ".join(f"{v:.3f}" for v in gain), " offset", " ".join(f"{v:+.1f}" for v in off))
    print(f"handover frame against the second take's first frame: differs {diff:.1f} (0-255)")
    print("change per frame around the join:", " ".join(("[%.1f]" if i == at - 1 else "%.1f") % step[i]
                                                         for i in range(max(0, at - 5), min(len(step), at + 5))))
    clips.write(args.out, out, fps=args.fps)
    print(f"{args.out}: {at} frames of {Path(args.first).name} + {rest} of {Path(args.second).name} at {args.speed}x")
    if args.sheet:
        tiles = [Image.fromarray(out[i]).resize((427, 240)) for i in np.linspace(0, len(out) - 1, 18).astype(int)]
        sheet = Image.new("RGB", (427 * 6, 240 * 3))
        for k, t in enumerate(tiles):
            sheet.paste(t, ((k % 6) * 427, (k // 6) * 240))
        sheet.save(args.sheet, quality=88)
        print(f"{args.sheet}: 18 frames across the shot")


if __name__ == "__main__":
    main()
