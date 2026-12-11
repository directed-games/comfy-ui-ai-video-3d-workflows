"""Deterministic 3D asset QA gate (edge check before any human or LLM visual review).

    python tools/qa_asset.py model.glb --out-dir inspect/ [--views refs/] [--target-length 40] [--max-triangles 80000]

Runs headless tools/blender_inspect.py (metrics + 8 views) and optionally tools/mesh_proportions.py,
evaluates deterministic pass/warn/fail thresholds, writes <stem>.qa.json, and prints one JSON line:
    QA {"verdict": "pass|warn|fail", "fails": [...], "warns": [...], "metrics": {...}, "views_dir": "..."}

Exit code: 0 on pass/warn, 2 on fail, 1 on tool error.
"""
import argparse
import json
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BLENDER_DEFAULT = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"


def run_inspect(blender, glb_path, out_dir, size):
    cmd = [
        blender, "--background", "--factory-startup",
        "--python", os.path.join(HERE, "blender_inspect.py"), "--",
        glb_path, out_dir, "--size", str(size),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("INSPECT ")), None)
    if r.returncode != 0 or not line:
        raise RuntimeError("blender_inspect failed:\n" + (r.stdout + r.stderr)[-2000:])
    return json.loads(line[len("INSPECT "):])


def run_proportions(glb_path, views_dir, axes="xyz"):
    left = os.path.join(views_dir, "left.png")
    front = os.path.join(views_dir, "front.png")
    if not (os.path.isfile(left) and os.path.isfile(front)):
        return None
    cmd = [sys.executable, os.path.join(HERE, "mesh_proportions.py"), "--views", views_dir, "--axes", axes, glb_path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None
    lines = [ln for ln in r.stdout.splitlines() if ln.strip().startswith("{")]
    return json.loads(lines[-1]) if len(lines) >= 2 else None


def read_glb_texture_audit(glb_path):
    """Inspect GLB JSON chunk (no external deps) to verify PBR data maps (normal/ORM) are lossless PNG."""
    try:
        with open(glb_path, "rb") as f:
            hdr = f.read(12)
            if len(hdr) < 12 or hdr[:4] != b"glTF":
                return {}
            chunk_len, chunk_type = struct.unpack("<II", f.read(8))
            if chunk_type != 0x4E4F534A:  # JSON
                return {}
            doc = json.loads(f.read(chunk_len).decode("utf-8"))
    except Exception:
        return {}
    images = doc.get("images") or []
    textures = doc.get("textures") or []
    materials = doc.get("materials") or []
    has_tangents = any("TANGENT" in (prim.get("attributes") or {})
                       for mesh in (doc.get("meshes") or []) for prim in (mesh.get("primitives") or []))

    def mime_of(tex_info):
        if not isinstance(tex_info, dict) or "index" not in tex_info:
            return None
        idx = tex_info["index"]
        if not (0 <= idx < len(textures)):
            return None
        src = textures[idx].get("source")
        if src is None or not (0 <= src < len(images)):
            return None
        return images[src].get("mimeType")

    lossy_data_maps = []
    for mat in materials:
        pbr = mat.get("pbrMetallicRoughness") or {}
        for slot, info in (
            ("normal", mat.get("normalTexture")),
            ("metallicRoughness", pbr.get("metallicRoughnessTexture")),
            ("occlusion", mat.get("occlusionTexture")),
        ):
            mime = mime_of(info)
            if mime and mime != "image/png":
                lossy_data_maps.append(f"{slot}:{mime}")
    return {
        "has_tangents": has_tangents,
        "image_mimes": [im.get("mimeType") for im in images],
        "lossy_data_maps": sorted(set(lossy_data_maps)),
    }


def evaluate(stats, props, args, glb_audit=None):
    fails, warns = [], []
    tris = int(stats.get("triangles", 0))
    if tris <= 0:
        fails.append("empty mesh (0 triangles)")
    if args.max_triangles and tris > args.max_triangles:
        fails.append(f"triangles {tris} > budget {args.max_triangles}")
    mb = float(stats.get("file_mb", 0))
    if args.max_mb and mb > args.max_mb:
        fails.append(f"file size {mb} MB > {args.max_mb} MB")
    elif mb > 12.0:
        warns.append(f"large GLB ({mb} MB)")

    nm = int(stats.get("non_manifold_edges", 0))
    if nm > 0:
        (fails if args.strict_manifold else warns).append(f"{nm} non-manifold edge(s)")

    flipped = int(stats.get("flipped_faces") or 0)
    if flipped > 0:
        warns.append(f"{flipped} flipped face(s)")

    zero_area = int(stats.get("zero_area_faces") or 0)
    if zero_area > 0:
        warns.append(f"{zero_area} zero-area degenerate face(s)")

    floating = stats.get("floating_pieces")
    if isinstance(floating, int) and floating > 0:
        (fails if floating > args.max_loose_fail else warns).append(f"{floating} floating piece(s)")

    loose = int(stats.get("loose_pieces", 0))
    if loose > args.max_loose_fail:
        fails.append(f"{loose} loose pieces (max {args.max_loose_fail})")
    elif loose > 1:
        warns.append(f"{loose} loose pieces")

    if not args.allow_untextured and not stats.get("images"):
        fails.append("no embedded textures found")

    if glb_audit:
        if glb_audit.get("lossy_data_maps"):
            warns.append("lossy data map(s) (normal/ORM should be PNG): " + ", ".join(glb_audit["lossy_data_maps"]))
        if not args.allow_untextured and not glb_audit.get("has_tangents"):
            warns.append("mesh has no exported MikkTSpace tangents")

    if args.target_length:
        longest = max(stats.get("size_width_x", 0), stats.get("size_length_y", 0), stats.get("size_height_z", 0))
        if longest <= 0:
            fails.append("zero bounding box")
        else:
            err = abs(longest - args.target_length) / args.target_length
            if err > 0.02:
                fails.append(f"longest side {longest:.3f}m != target {args.target_length}m ({err*100:.1f}% off)")

    if args.symmetric:
        sym = float(stats.get("symmetry_error_median_pct", 0))
        if sym > 5.0:
            warns.append(f"symmetry median error {sym}% (> 5%)")

    if props:
        perr = float(props.get("error_pct", 0))
        if perr > args.max_prop_error_fail:
            fails.append(f"proportion error {perr}% > {args.max_prop_error_fail}% (len {props.get('length_error_pct')}%, wid {props.get('width_error_pct')}%)")
        elif perr > args.max_prop_error_warn:
            warns.append(f"proportion error {perr}% (len {props.get('length_error_pct')}%, wid {props.get('width_error_pct')}%)")

    verdict = "fail" if fails else ("warn" if warns else "pass")
    return verdict, fails, warns


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("glb", help="path to finished .glb file")
    p.add_argument("--out-dir", help="directory for rendered inspection PNGs (default: <glb_dir>/<stem>.inspect)")
    p.add_argument("--json-out", help="path to write QA JSON report (default: <glb_dir>/<stem>.qa.json)")
    p.add_argument("--views", help="reference views folder (front.png + left.png) for proportion scoring")
    p.add_argument("--axes", choices=["xyz", "principal"], default="xyz")
    p.add_argument("--size", type=int, default=768, help="inspection render resolution")
    p.add_argument("--target-length", type=float, default=0.0, help="expected longest side in metres")
    p.add_argument("--max-triangles", type=int, default=0, help="fail if triangle count exceeds this (0 = off)")
    p.add_argument("--max-mb", type=float, default=25.0, help="fail if GLB size exceeds this MB")
    p.add_argument("--max-loose-fail", type=int, default=5)
    p.add_argument("--max-prop-error-warn", type=float, default=8.0)
    p.add_argument("--max-prop-error-fail", type=float, default=15.0)
    p.add_argument("--strict-manifold", action="store_true")
    p.add_argument("--symmetric", action="store_true")
    p.add_argument("--allow-untextured", action="store_true")
    p.add_argument("--blender", default=os.environ.get("BLENDER", BLENDER_DEFAULT))
    args = p.parse_args()

    glb = os.path.abspath(args.glb)
    if not os.path.isfile(glb):
        sys.exit(f"missing GLB: {glb}")
    stem = os.path.splitext(os.path.basename(glb))[0]
    glb_dir = os.path.dirname(glb)
    out_dir = os.path.abspath(args.out_dir or os.path.join(glb_dir, stem + ".inspect"))
    json_out = os.path.abspath(args.json_out or os.path.join(glb_dir, stem + ".qa.json"))

    stats = run_inspect(args.blender, glb, out_dir, args.size)
    props = run_proportions(glb, args.views, args.axes) if args.views else None
    glb_audit = read_glb_texture_audit(glb)
    verdict, fails, warns = evaluate(stats, props, args, glb_audit=glb_audit)

    report = {
        "verdict": verdict,
        "glb": glb,
        "views_dir": out_dir,
        "fails": fails,
        "warns": warns,
        "metrics": {
            "triangles": stats.get("triangles"),
            "faces": stats.get("faces"),
            "file_mb": stats.get("file_mb"),
            "loose_pieces": stats.get("loose_pieces"),
            "floating_pieces": stats.get("floating_pieces"),
            "open_edges": stats.get("open_edges"),
            "non_manifold_edges": stats.get("non_manifold_edges"),
            "flipped_faces": stats.get("flipped_faces"),
            "zero_area_faces": stats.get("zero_area_faces"),
            "size_xyz": [stats.get("size_width_x"), stats.get("size_length_y"), stats.get("size_height_z")],
            "symmetry_median_pct": stats.get("symmetry_error_median_pct"),
            "texture_count": len(stats.get("images") or []),
            "has_tangents": glb_audit.get("has_tangents"),
            "lossy_data_maps": glb_audit.get("lossy_data_maps"),
            "proportion_error_pct": props.get("error_pct") if props else None,
        },
    }
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("QA " + json.dumps(report))
    sys.exit(2 if verdict == "fail" else 0)


if __name__ == "__main__":
    main()
