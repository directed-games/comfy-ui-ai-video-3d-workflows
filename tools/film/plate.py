"""The empty background of a shot (a "plate"): the start frame with the subject taken out, to be set in motion on its own.

    python tools/film/plate.py wipe   frame.png mask.png rough.png [--hole hole.png]
    python tools/film/plate.py finish frame.png hole.png repainted.png plate.png

Asking an image model to "remove the person" tends to return the same picture with the person still in it. So the
subject is cut out first (matte.py on the still gives mask.png), the hole is filled in roughly from the background around
it (wipe), and the image-edit workflow (image-ideogram46-edit, with rough.png as its only picture) is asked only to
repaint that smeared patch as more of the same place. A prompt that worked:

    Recreate this picture exactly - the same place, the same lights, colours, lens, depth of field and framing. The
    soft smeared patch in the middle is <what is behind the subject: the back wall of the club and its crowd>. Nobody is
    in the foreground and no person walks into the frame.

finish then keeps the frame's own pixels everywhere outside the hole, so the plate lines up with the take exactly, and
says how far the repaint moved the rest of the picture (mean difference outside the hole, 0-255):
  under 14   a good repaint
  14 to 22   usable: the frame's own pixels are still kept outside the hole
  over 22    the model painted another picture; the repaint is used whole (try another seed first)

For a frame where the mask also swallowed a prop that must stay, make the mask from the take instead: the brightest
value of matte.py's clip over time is everywhere the subject ever is, and nothing more.
"""
import argparse
import sys

import numpy as np
from PIL import Image, ImageFilter


def wipe(args):
    import cv2
    rgb = np.asarray(Image.open(args.frame).convert("RGB"))
    mask = np.asarray(Image.open(args.mask).convert("L").resize((rgb.shape[1], rgb.shape[0]), Image.BILINEAR))
    h, w = mask.shape
    k = int(w * 0.035) | 1                               # widen the hole past her edge and the light she throws
    hole = cv2.dilate(np.uint8(mask > 100) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    sw, sh = w // 3, h // 3
    fill = cv2.inpaint(cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA),
                       cv2.resize(hole, (sw, sh), interpolation=cv2.INTER_NEAREST), 7, cv2.INPAINT_TELEA)
    fill = cv2.resize(cv2.GaussianBlur(fill, (0, 0), 5), (w, h), interpolation=cv2.INTER_CUBIC)
    soft = (cv2.GaussianBlur(hole, (0, 0), w * 0.008).astype(np.float32) / 255.0)[..., None]
    Image.fromarray(np.uint8(rgb * (1 - soft) + fill * soft)).save(args.rough)
    hole_path = args.hole or args.rough.rsplit(".", 1)[0] + "_hole.png"
    Image.fromarray(hole).save(hole_path)
    print(f"{args.rough}: the subject wiped ({(hole > 127).mean():.0%} of the frame); hole -> {hole_path}")


def finish(args):
    rgb = np.asarray(Image.open(args.frame).convert("RGB")).astype(np.float32)
    size = (rgb.shape[1], rgb.shape[0])
    hole = Image.open(args.hole).convert("L").resize(size, Image.BILINEAR)
    new = np.asarray(Image.open(args.repainted).convert("RGB").resize(size, Image.LANCZOS)).astype(np.float32)
    drift = float(np.abs(new - rgb)[np.asarray(hole) < 128].mean())
    if drift < 22:
        soft = (np.asarray(hole.filter(ImageFilter.GaussianBlur(10))).astype(np.float32) / 255.0)[..., None]
        plate, how = new * soft + rgb * (1 - soft), "the frame's own pixels kept outside the hole"
    else:
        plate, how = new, "ALL repainted: the model moved the rest of the picture, try another seed"
    Image.fromarray(np.uint8(np.clip(plate, 0, 255))).save(args.plate)
    print(f"{args.plate}: the rest of the frame moved {drift:.1f}; {how}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("wipe", help="fill the subject in roughly from the background around it")
    a.add_argument("frame"), a.add_argument("mask"), a.add_argument("rough"), a.add_argument("--hole")
    a.set_defaults(fn=wipe)
    b = sub.add_parser("finish", help="keep the frame's own pixels outside the hole of a repainted plate")
    b.add_argument("frame"), b.add_argument("hole"), b.add_argument("repainted"), b.add_argument("plate")
    b.set_defaults(fn=finish)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
