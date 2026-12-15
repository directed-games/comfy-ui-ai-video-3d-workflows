"""The audio a lipsync take is rendered from: the vocal of one shot, with a handle before and after it.

    python tools/film/lead_in_audio.py vocals.wav shot.wav --from 71.52 --to 73.94 [--pre 1.5] [--post 1.5]
                                       [--only 71.90,73.20]

vocals.wav   the song's vocal stem (the film's stems came from Demucs, htdemucs_ft). The full mix drives the mouth
             with the drums; the stem drives it with the voice.
--from --to  where the shot sits in the song, in seconds
--pre        seconds of vocal before the shot. A lipsync take needs a moment to start singing; with a lead-in the
             mouth is already moving on the first frame that is kept. The shot then starts --pre seconds into the
             take (trim.py --start).
--post       seconds after the shot, so the take does not close its mouth on the last frame. Use 1.0 when the take
             has an end frame to land on.
--only a,b   silence outside this window of the song (30 ms ramps): for a shot that starts on another singer's line,
             or a line that must not be mouthed.

The slice is peak-normalised (up to 6x), so a quiet line still drives the mouth, and its ends are faded over 10 ms.
Outside the song it is silence. Prints one line of JSON: the length, and where the shot starts in it.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("vocals"), p.add_argument("out")
    p.add_argument("--from", dest="t0", type=float, required=True)
    p.add_argument("--to", dest="t1", type=float, required=True)
    p.add_argument("--pre", type=float, default=1.5)
    p.add_argument("--post", type=float, default=1.5)
    p.add_argument("--only")
    args = p.parse_args()
    warnings.simplefilter("ignore", wavfile.WavFileWarning)        # extra chunks in a WAV header are not a problem
    sr, y = wavfile.read(args.vocals)
    y = y.astype(np.float32) / (32768.0 if y.dtype == np.int16 else 2147483648.0 if y.dtype == np.int32 else 1.0)
    y = y if y.ndim == 2 else y[:, None]
    a, b = int(round((args.t0 - args.pre) * sr)), int(round((args.t1 + args.post) * sr))
    out = np.zeros((b - a, y.shape[1]), np.float32)
    lo, hi = max(a, 0), min(b, len(y))
    if hi > lo:
        out[lo - a:hi - a] = y[lo:hi]
    if args.only:
        k0, k1 = (int(round((float(t) - args.t0 + args.pre) * sr)) for t in args.only.split(","))
        env = np.zeros(len(out), np.float32)
        env[max(k0, 0):k1] = 1.0
        ramp = int(0.03 * sr)
        out *= np.convolve(env, np.ones(ramp, np.float32) / ramp, mode="same")[:, None]
    peak = float(np.abs(out).max())
    gain = min(0.9 / peak, 6.0) if peak > 1e-4 else 1.0
    out *= gain
    fade = int(0.01 * sr)
    out[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)[:, None]
    out[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(args.out, sr, (out * 32767).astype(np.int16))
    print(json.dumps({"out": args.out, "seconds": round(len(out) / sr, 3), "shot_starts_at": args.pre,
                      "shot_seconds": round(args.t1 - args.t0, 3), "gain": round(gain, 2), "silent": peak <= 1e-4}))


if __name__ == "__main__":
    main()
