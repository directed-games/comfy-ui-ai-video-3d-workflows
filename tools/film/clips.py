"""Shared by the film tools: clips in and out of numpy through ffmpeg, a contact-sheet label font, and the few calls
to a running ComfyUI that the tools need (queue state, upload, run a graph and fetch what it saved).

Needs ffmpeg and ffprobe on PATH, numpy and Pillow. Not a tool on its own.
"""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont


def probe(path):
    """{'width', 'height', 'fps', 'frames', 'seconds'} of a clip's video stream."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=width,height,r_frame_rate,nb_read_packets:format=duration", "-of", "json", str(path)],
                       capture_output=True, text=True)
    j = json.loads(r.stdout or "{}")
    if r.returncode or not j.get("streams"):
        sys.exit(f"cannot read {path} as a clip")
    s = j["streams"][0]
    num, den = (float(v) for v in s["r_frame_rate"].split("/"))
    return {"width": int(s["width"]), "height": int(s["height"]), "fps": num / den,
            "frames": int(s["nb_read_packets"]), "seconds": float(j["format"]["duration"])}


def read(path, size=None, fps=None, gray=False, start=0.0, frames=None):
    """A clip as uint8 [n, h, w, 3] (or [n, h, w] with gray). size=(w, h) fills that frame, cropping what is over;
    fps resamples; start (seconds) and frames limit what is read."""
    info = probe(path)
    w, h = size or (info["width"], info["height"])
    vf = []
    if fps:
        vf.append(f"fps={fps}")
    if size:
        vf.append(f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}")
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", f"{start:.4f}"] if start else []) + ["-i", str(path)]
    if frames:
        cmd += ["-frames:v", str(frames)]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "gray" if gray else "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape((-1, h, w) if gray else (-1, h, w, 3))


def write(path, frames, fps=24, crf=14, gray=False, preset="medium"):
    """uint8 frames [n, h, w, 3] (or [n, h, w] with gray) -> an H.264 mp4 without sound."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray" if gray else "rgb24",
                            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-an", "-movflags", "+faststart",
                            "-c:v", "libx264", "-crf", str(crf), "-preset", preset, "-pix_fmt", "yuv420p", str(path)],
                           stdin=subprocess.PIPE)
    enc.stdin.write(np.ascontiguousarray(frames).tobytes())
    enc.stdin.close()
    if enc.wait():
        sys.exit(f"ffmpeg could not write {path}")


def hold(frames, n):
    """Exactly n frames: cut, or hold the last one."""
    if len(frames) >= n:
        return frames[:n]
    return np.concatenate([frames, np.repeat(frames[-1:], n - len(frames), axis=0)])


def view(img, z=1.0, dx=0.0, dy=0.0, resample=Image.BICUBIC):
    """The picture seen z times closer and moved (dx, dy) pixels, in sub-pixel steps: a camera move on a frame.
    The move is limited to what the zoom leaves room for, so the frame is always covered."""
    h, w = img.shape[:2]
    cw, ch = w / z, h / z
    x0, y0 = (w - cw) / 2 - dx / z, (h - ch) / 2 - dy / z
    x0, y0 = min(max(x0, 0.0), w - cw), min(max(y0, 0.0), h - ch)
    return np.asarray(Image.fromarray(img).resize((w, h), resample, box=(x0, y0, x0 + cw, y0 + ch)))


def label_font(size=14):
    for name in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


# ------------------------------------------------------------------------------------------------------ ComfyUI
def _get(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def comfy_busy(url):
    q = json.loads(_get(url + "/queue", 15))
    return len(q.get("queue_running", [])) + len(q.get("queue_pending", []))


def comfy_start(url, wait=False):
    """The repository's rule: nothing queues on a ComfyUI that is working on something else, unless asked to wait."""
    while comfy_busy(url):
        if not wait:
            sys.exit("ComfyUI is working on something else: not starting (--wait to queue behind it)")
        time.sleep(5)


def comfy_upload(url, path, subfolder="film"):
    """Put a picture into ComfyUI's input folder; returns the name a LoadImage node takes."""
    path, b = Path(path), uuid.uuid4().hex
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="subfolder"\r\n\r\n{subfolder}\r\n'.encode(),
             f'--{b}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'.encode(),
             (f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{path.name}"\r\n'
              "Content-Type: application/octet-stream\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{b}--\r\n".encode()]
    req = urllib.request.Request(url + "/upload/image", data=b"".join(parts),
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read())
    return f"{d['subfolder']}/{d['name']}" if d.get("subfolder") else d["name"]


def comfy_run(url, graph, timeout=1800):
    """Queue an API graph, wait for it, and return the images it saved as [(filename, bytes)] in name order."""
    req = urllib.request.Request(url + "/prompt", data=json.dumps({"prompt": graph}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            pid = json.loads(r.read())["prompt_id"]
    except urllib.error.HTTPError as e:
        sys.exit("ComfyUI rejected the graph: " + e.read().decode(errors="replace")[:3000])
    t0 = time.time()
    while True:
        entry = json.loads(_get(f"{url}/history/{pid}")).get(pid)
        status = (entry or {}).get("status", {})
        if status.get("status_str") == "error":
            sys.exit("ComfyUI error: " + json.dumps(status.get("messages"))[:3000])
        if status.get("completed"):
            break
        if time.time() - t0 > timeout:
            sys.exit(f"still running after {timeout} s; prompt {pid}")
        time.sleep(1)
    items = [i for out in entry.get("outputs", {}).values() for i in out.get("images", []) if i.get("type") == "output"]
    items.sort(key=lambda i: i["filename"])
    return [(i["filename"], _get(url + "/view?" + urllib.parse.urlencode(
        {k: i.get(k, "") for k in ("filename", "subfolder", "type")}), 180)) for i in items]
