"""Shared by the film tools that look at faces: InsightFace (buffalo_l) on the CPU, so it can run while ComfyUI renders.

Needs the insightface and onnxruntime packages; ComfyUI's own Python environment usually has both, so run these tools
with that interpreter. The model folder is --models, or the INSIGHTFACE_HOME environment variable, or ~/.insightface:
the folder that holds models/buffalo_l/. Not a tool on its own.
"""
import os

import numpy as np


def load(modules, det_size=(640, 640), det_thresh=0.5, root=None):
    """modules: 'detection' plus 'recognition' (who it is) and/or 'landmark_2d_106' (the mouth)."""
    from insightface.app import FaceAnalysis
    root = os.path.expanduser(root or os.environ.get("INSIGHTFACE_HOME") or "~/.insightface")
    app = FaceAnalysis(name="buffalo_l", root=root, allowed_modules=list(modules), providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=det_size, det_thresh=det_thresh)
    return app


def biggest(app, bgr):
    """The largest face in a BGR picture, or None."""
    found = app.get(bgr)
    return max(found, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) if found else None


def eyes_and_size(face):
    """(x, y) of the point between the eyes, and the eye-to-mouth distance: where a face is and how large."""
    k = face.kps
    eyes, mouth = (k[0] + k[1]) / 2, (k[3] + k[4]) / 2
    return float(eyes[0]), float(eyes[1]), float(np.hypot(*(mouth - eyes)))
