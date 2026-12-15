"""Steps per second of a walking take, from the bob of the walker's head (one bob per step).

    python tools/film/walk_cadence.py take.mp4 0.42,0.10,0.58,0.36

The box is the head in the first frame: left,top,right,bottom as fractions of the frame. It is followed through the
take by template matching, the slow drift is taken out, and the strongest rhythm between 0.7 and 3.5 a second is read
off.

People walk at about 1.7 to 2.0 steps a second. Image-to-video models often give 0.7 to 1.4: slow motion that nobody
asked for, and one of the things that makes a generated walk look generated. Play the take faster with trim.py
--speed, but not by the whole difference: three takes that walked at 0.7 were played at 1.55 to 1.75x (1.1 to 1.25
steps a second) and read as a calm walk; faster than that, the cloth, the hair and the people behind her give the
speed-up away. A run takes less than a walk: 1.5x on a run read as too fast.

  strength   how far the rhythm stands above the rest of the band; under about 3 there is no clear step (the head was
             lost, or nobody is walking) and the number means nothing

A singer swaying on the spot has a rhythm too. This is for takes in which somebody walks.
"""
import argparse
import sys

import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("take")
    p.add_argument("head", help="left,top,right,bottom of the head in the first frame, as fractions")
    args = p.parse_args()
    cap = cv2.VideoCapture(args.take)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(f, (640, 360)), cv2.COLOR_BGR2GRAY))
    if len(frames) < 24:
        sys.exit("under a second of picture: too short to find a rhythm in")
    x0, y0, x1, y1 = (float(v) for v in args.head.split(","))
    bx, by, bw, bh = int(x0 * 640), int(y0 * 360), int((x1 - x0) * 640), int((y1 - y0) * 360)
    tpl = frames[0][by:by + bh, bx:bx + bw]
    ys = []
    for f in frames:
        sx0, sy0 = max(0, bx - 24), max(0, by - 24)
        win = f[sy0:by + bh + 24, sx0:bx + bw + 24]
        _, _, _, loc = cv2.minMaxLoc(cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED))
        bx, by = sx0 + loc[0], sy0 + loc[1]
        now = f[by:by + bh, bx:bx + bw]
        if now.shape == tpl.shape:                       # the head turns and grows: let the template follow slowly
            tpl = cv2.addWeighted(tpl, 0.8, now, 0.2, 0)
        ys.append(by)
    y = np.array(ys, float)
    t = np.arange(len(y)) / fps
    y = y - np.polyval(np.polyfit(t, y, 3), t)
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)), 2048))
    freq = np.fft.rfftfreq(2048, 1 / fps)
    band = (freq > 0.7) & (freq < 3.5)
    k = int(np.argmax(spec[band]))
    pace, strength = float(freq[band][k]), float(spec[band][k] / spec[band].mean())
    print(f"{len(frames)} frames at {fps:.0f} fps: {pace:.2f} steps a second (strength {strength:.1f}), "
          f"head bob {y.max() - y.min():.1f} px of 360" + ("" if strength >= 3 else "  - no clear step"))
    if strength >= 3 and pace < 1.6:
        speed = min(1.85 / pace, 1.75)
        print(f"slower than a walk (1.7 to 2.0): trim.py --speed {speed:.2f} gives {pace * speed:.2f} steps a second")


if __name__ == "__main__":
    main()
