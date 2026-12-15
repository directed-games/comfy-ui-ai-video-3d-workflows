"""Listen to a song before boarding it: when every word is sung, where the beats and bars fall, how loud each part is.

    python tools/film/listen.py words vocals.wav words.json [--model turbo] [--language en] [--hint lyrics.txt]
    python tools/film/listen.py beats song.wav beats.json [--vocals vocals.wav] [--band no_vocals.wav]
    python tools/film/listen.py align lyrics.txt words.json lyrics_timed.json

words   Whisper on the vocal stem, with word timestamps: [{"w", "t0", "t1", "p"}]. --hint is a text file with a few
        lines of the lyrics, which keeps the spelling of names and made-up words. Prints the words in phrases.
beats   tempo, every beat and every bar line (the bar phase is taken from the low band: the beat of four that carries
        most kick), and with the stems a loudness curve per half second for the mix, the vocals, the band and its low
        end. The curve finds the drops: where the band falls out is where a picture can stop too.
align   gives every line of the known lyrics a start and an end by matching them against Whisper's words in order
        (a global alignment, so repeated choruses stay in sequence; misheard words match by likeness, missing words
        are bridged). Lines in [SQUARE BRACKETS] are section names. Each line says how it was timed: "5/6 words",
        or "unmatched" - wordless runs, spoken parts and ad-libs come out unmatched or wrong and are set by ear or
        from a spectrogram afterwards. Whisper writes numbers as digits: spell them its way in the lyrics file.

A shot list cut to these times lands on the words. Cut a few frames BEFORE a word, not on it: the mouth opens ahead
of the sound. words needs the openai-whisper package, beats needs librosa; align needs neither.
"""
import argparse
import difflib
import json
import re
from pathlib import Path

import numpy as np


def words(args):
    import whisper
    hint = Path(args.hint).read_text(encoding="utf-8")[:800] if args.hint else None
    r = whisper.load_model(args.model).transcribe(args.vocals, word_timestamps=True, language=args.language,
                                                  initial_prompt=hint, condition_on_previous_text=False,
                                                  no_speech_threshold=0.5)
    out = [{"w": w["word"].strip(), "t0": round(float(w["start"]), 3), "t1": round(float(w["end"]), 3),
            "p": round(float(w.get("probability", 0)), 2)} for seg in r["segments"] for w in seg.get("words", [])]
    Path(args.out).write_text(json.dumps(out, indent=0, ensure_ascii=False), encoding="utf-8")
    print(f"{args.model}: {len(out)} words -> {args.out}")
    line, last = [], None
    for w in out + [None]:
        if w is None or (last is not None and w["t0"] - last > 0.9 and line):
            if line:
                print(f"{line[0]['t0']:7.2f}-{line[-1]['t1']:7.2f}  " + " ".join(x["w"] for x in line))
            line = []
        if w:
            line.append(w)
            last = w["t1"]


def beats(args):
    import librosa
    y, sr = librosa.load(args.song, sr=22050, mono=True)
    hop = 512
    onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tempo, bf = librosa.beat.beat_track(onset_envelope=onset, sr=sr, hop_length=hop, units="frames")
    tempo = float(np.atleast_1d(tempo)[0])
    bt = librosa.frames_to_time(bf, sr=sr, hop_length=hop)
    low = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, fmax=200)
    phase = int(np.argmax([float(low[bf[k::4]].mean()) for k in range(4)]))
    bars = bt[phase::4]
    info = {"tempo_bpm": round(tempo, 2), "beat_s": round(60 / tempo, 4), "first_beat_s": round(float(bt[0]), 3),
            "phase": phase, "beats": [round(float(t), 3) for t in bt], "bars": [round(float(t), 3) for t in bars],
            "duration_s": round(len(y) / sr, 3)}
    print(f"tempo {tempo:.2f} BPM, {len(bt)} beats, first beat {bt[0]:.3f}s, {len(bars)} bars, first bar {bars[0]:.3f}s")

    def rms(path, fmax=None):
        a, _ = librosa.load(path, sr=sr, mono=True)
        if fmax:
            spec = np.abs(librosa.stft(a, n_fft=2048, hop_length=hop))
            return np.sqrt((spec[librosa.fft_frequencies(sr=sr, n_fft=2048) <= fmax] ** 2).mean(axis=0))
        return librosa.feature.rms(y=a, frame_length=2048, hop_length=hop)[0]

    step = int(round(0.5 * sr / hop))

    def per(v):
        return [round(float(v[i:i + step].mean()), 4) for i in range(0, len(v), step)]

    energy = {"step_s": 0.5, "mix": per(rms(args.song))}
    if args.vocals:
        energy["vocals"] = per(rms(args.vocals))
    if args.band:
        energy["band"], energy["low"] = per(rms(args.band)), per(rms(args.band, 150))
    info["energy"] = energy
    Path(args.out).write_text(json.dumps(info), encoding="utf-8")
    keys = [k for k in ("mix", "vocals", "band", "low") if k in energy]
    top = {k: max(energy[k]) or 1 for k in keys}
    print("t(s)    " + "       ".join(keys) + "   (0-9, one row per 2 s)")
    for i in range(0, len(energy["mix"]), 4):
        row = [int(round(9 * float(np.mean(energy[k][i:i + 4])) / top[k])) for k in keys]
        print(f"{i * 0.5:6.1f}  " + "  ".join("#" * r + "." * (9 - r) for r in row))
    print(f"-> {args.out}")


def norm(w):
    return re.sub(r"[^a-z0-9]", "", w.lower())


def align(args):
    heard = json.loads(Path(args.words).read_text(encoding="utf-8"))
    hw = [norm(w["w"]) for w in heard]
    lines, section = [], None
    for raw in Path(args.lyrics).read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if raw.startswith("[") and raw.endswith("]"):
            section = raw.strip("[]")
        elif raw:
            lines.append({"section": section, "text": raw})
    lw, owner = [], []
    for i, ln in enumerate(lines):
        for w in ln["text"].split():
            if norm(w):
                lw.append(norm(w))
                owner.append(i)

    def score(a, b):
        if a == b:
            return 3
        return 1 if difflib.SequenceMatcher(None, a, b).ratio() >= 0.6 else -2

    n, m, gap = len(lw), len(hw), -1
    S = np.zeros((n + 1, m + 1), np.int32)
    S[:, 0], S[0, :] = np.arange(n + 1) * gap, np.arange(m + 1) * gap
    sc = [[score(a, b) for b in hw] for a in lw]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            S[i, j] = max(S[i - 1, j - 1] + sc[i - 1][j - 1], S[i - 1, j] + gap, S[i, j - 1] + gap)
    times = [None] * n
    i, j = n, m
    while i > 0 and j > 0:
        if S[i, j] == S[i - 1, j - 1] + sc[i - 1][j - 1]:
            if sc[i - 1][j - 1] > 0:
                times[i - 1] = (heard[j - 1]["t0"], heard[j - 1]["t1"])
            i, j = i - 1, j - 1
        elif S[i, j] == S[i - 1, j] + gap:
            i -= 1
        else:
            j -= 1
    for i, ln in enumerate(lines):
        mine = [k for k in range(n) if owner[k] == i]
        ts = [times[k] for k in mine if times[k]]
        ln["t0"], ln["t1"] = (ts[0][0], ts[-1][1]) if ts else (None, None)
        ln["how"] = f"{len(ts)}/{len(mine)} words" if ts else "unmatched"
    Path(args.out).write_text(json.dumps(lines, indent=1, ensure_ascii=False), encoding="utf-8")
    section = None
    for ln in lines:
        if ln["section"] != section:
            section = ln["section"]
            print(f"[{section}]")
        t = f"{ln['t0']:7.2f}-{ln['t1']:7.2f}" if ln["t0"] is not None else "   ?   -   ?   "
        print(f"  {t}  {ln['text'][:58]:58} ({ln['how']})")
    unmatched = sum(1 for ln in lines if ln["t0"] is None)
    print(f"{len(lines)} lines, {unmatched} unmatched -> {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("words")
    a.add_argument("vocals"), a.add_argument("out")
    a.add_argument("--model", default="turbo"), a.add_argument("--language", default="en"), a.add_argument("--hint")
    a.set_defaults(fn=words)
    b = sub.add_parser("beats")
    b.add_argument("song"), b.add_argument("out"), b.add_argument("--vocals"), b.add_argument("--band")
    b.set_defaults(fn=beats)
    c = sub.add_parser("align")
    c.add_argument("lyrics"), c.add_argument("words"), c.add_argument("out")
    c.set_defaults(fn=align)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
