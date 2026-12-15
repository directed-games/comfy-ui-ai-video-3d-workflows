"""One picture from GPT image through the Codex CLI: the fallback for a frame the local image workflows cannot hold.

    python tools/film/codex_image.py out.png "what the picture is" reference_1.png [reference_2.png ...]
                                     [--format "wide 16:9 landscape"] [--style "..."] [--dry-run]
    python tools/film/codex_image.py --jobs jobs.json

The local workflows come first (image-ideogram46-t2i and -edit). This is for the frames they keep getting wrong after a
few seeds: a hand on a prop, a wide shot where the face must still be the character's, a costume from one reference on
the face from another. Say which reference is which in the prompt ("the woman's face and hair from reference image 1,
the gown from reference image 2").

It is an OUTSIDE, PAID service: the picture is made on the Codex account that is logged in on this machine, and the
prompt and the reference pictures leave it. Do not put names, project titles or anything private in the prompt, and do
not use it without the say-so of whoever pays for the account.

Codex is run in an empty scratch folder with a read-only sandbox and is asked only to call its image tool. The picture
it makes lands in ~/.codex/generated_images/ and is copied to out.png; out.json keeps the prompt. The picture is found
by what is new in that folder, so two of these must never run at once: use --jobs for several. A jobs file is a list of
{"out": "a.png", "what": "...", "refs": ["..."]}, done in order; a job whose picture exists is skipped, so a later job
can use an earlier job's picture as a reference, and a stopped list can be run again.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

STYLE = ("Photorealistic live-action film still, natural skin and fabric texture, cinematic lighting. No text, no "
         "captions, no logos, no watermark, no borders.")


def make(out, what, refs, fmt, style, dry=False):
    out = Path(out)
    scratch = Path(tempfile.mkdtemp(prefix="codex_image_"))
    attach = []
    for k, r in enumerate(refs):
        p = scratch / f"ref{k + 1}{Path(r).suffix.lower()}"
        shutil.copyfile(r, p)
        attach += ["-i", str(p)]
    prompt = ("Use your image generation tool to make exactly ONE picture and then stop. Do not run shell commands, do "
              "not read or write files, do not ask questions. "
              + (f"The attached pictures are references, numbered in the order attached (reference image 1 to {len(refs)}). "
                 if refs else "")
              + f"The picture: {fmt} format. {what} {style} When the picture is made, answer with the single word DONE.")
    cmd = ["codex", "exec", "--skip-git-repo-check", "-s", "read-only", "-C", str(scratch), "-o", str(scratch / "last.txt")] + attach + ["-"]
    if dry:
        print(" ".join(cmd))
        print(prompt)
        shutil.rmtree(scratch, ignore_errors=True)
        return True
    made_dir = Path.home() / ".codex" / "generated_images"
    before = set(made_dir.rglob("*.png"))
    t0 = time.time()
    r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=900, shell=(os.name == "nt"))
    new = sorted(set(made_dir.rglob("*.png")) - before, key=lambda p: p.stat().st_mtime)
    shutil.rmtree(scratch, ignore_errors=True)
    if not new:
        print(f"{out.name}: NO PICTURE (exit {r.returncode}) {(r.stdout or '')[-400:]} {(r.stderr or '')[-600:]}", flush=True)
        return False
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(new[-1], out)
    out.with_suffix(".json").write_text(json.dumps({"prompt": prompt, "model": "gpt-image via codex",
                                                    "refs": [str(r) for r in refs], "made": len(new)}, indent=1),
                                        encoding="utf-8")
    print(f"{out.name}: made in {time.time() - t0:.0f}s ({len(new)} picture(s) from the run, the last one kept)", flush=True)
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", nargs="?")
    p.add_argument("what", nargs="?")
    p.add_argument("refs", nargs="*")
    p.add_argument("--jobs", help="a JSON list of jobs, done one after another")
    p.add_argument("--format", default="wide 16:9 landscape")
    p.add_argument("--style", default=STYLE)
    p.add_argument("--dry-run", action="store_true", help="print the command and the prompt, send nothing")
    args = p.parse_args()
    if args.jobs:
        base = Path(args.jobs).resolve().parent
        for job in json.loads(Path(args.jobs).read_text(encoding="utf-8")):
            out = base / job["out"]
            if out.is_file():
                print(f"{out.name}: there already", flush=True)
                continue
            refs = [str(base / r) for r in job.get("refs", [])]
            missing = [r for r in refs if not Path(r).is_file()]
            if missing:
                print(f"{out.name}: SKIPPED, missing reference {missing}", flush=True)
                continue
            for _ in (1, 2):                                   # one retry: the tool sometimes answers without a picture
                if make(out, job["what"], refs, job.get("format", args.format), job.get("style", args.style), args.dry_run):
                    break
        return
    if not (args.out and args.what):
        p.error("out and what are needed (or --jobs)")
    missing = [r for r in args.refs if not Path(r).is_file()]
    if missing:
        sys.exit(f"missing reference {missing}")
    sys.exit(0 if make(args.out, args.what, args.refs, args.format, args.style, args.dry_run) else 1)


if __name__ == "__main__":
    main()
