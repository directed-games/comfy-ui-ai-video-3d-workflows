"""Apply verified ComfyUI 0.48.2 fidelity fixes to all video workflows and build the MiniMax H3
ref2va / multiframe workflows from ComfyUI 0.48.2 templates.

Run once after merging or updating templates:
    python tools/optimize_video_workflows.py --templates-dir <templates>
"""
import argparse
import copy
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
WF_DIR = os.path.join(REPO, "workflows")

PREFIX_FIXES = {
    "video/movement-pikah3pikah3": "video/movement-pikah3",
    "video/movement-ltx25distilled-flfltx25-flf": "video/movement-ltx25distilled-flf",
    "video/movement-ltx25distilled-i2vltx25-i2v": "video/movement-ltx25distilled-i2v",
    "video/relight-ltx23relit": "video/relight-ltx23",
    "video/relight-ltx23sbs": "video/relight-ltx23_compare",
    "video/relight-ltx23input_with_ball": "video/relight-ltx23_lightball",
}

CLEAN_NEG = (
    "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, "
    "plastic skin, waxy, airbrushed, distorted hands, extra fingers, text, watermark, subtitle, "
    "artifacts, jitter, flicker"
)


def all_scopes(wf):
    yield wf
    for sg in (wf.get("definitions") or {}).get("subgraphs") or []:
        yield sg


def all_nodes(wf):
    for scope in all_scopes(wf):
        for n in scope.get("nodes", []):
            yield scope, n


def sync_wvn(node):
    """If widgets_values_named exists and aligns with widgets_values, keep wvn synced to wv."""
    wv = node.get("widgets_values")
    wvn = node.get("widgets_values_named")
    if isinstance(wv, list) and isinstance(wvn, dict):
        keys = list(wvn.keys())
        if len(keys) == len(wv):
            for k, val in zip(keys, wv):
                wvn[k] = val


def upgrade_save_video(node, crf=15):
    wv = node.get("widgets_values")
    if not isinstance(wv, list) or not wv:
        return
    prefix = str(wv[0])
    prefix = PREFIX_FIXES.get(prefix, prefix)
    node["widgets_values"] = [prefix, "mp4", "h264", "re-encode", crf, "auto"]
    node["widgets_values_named"] = {
        "filename_prefix": prefix,
        "format": "mp4",
        "format.codec": "h264",
        "format.codec.encoding": "re-encode",
        "format.codec.encoding.crf": crf,
        "codec": "auto",
    }


def bypass_and_remove_pass_through(wf, remove_id):
    """Remove a single-input single-output pass-through node (e.g. redundant ResizeImageMaskNode #350/#403)
    by rewiring its upstream source directly into all its downstream consumers."""
    nodes = {n["id"]: n for n in wf["nodes"]}
    if remove_id not in nodes:
        return
    node = nodes[remove_id]
    in_links = [inp["link"] for inp in node.get("inputs", []) if inp.get("link") is not None]
    if len(in_links) != 1:
        return
    links = {lk[0]: lk for lk in wf["links"]}
    in_link = links[in_links[0]]
    src_id, src_slot = in_link[1], in_link[2]
    out_links = list((node.get("outputs") or [{}])[0].get("links") or [])
    # Remove in_link from upstream output and links list
    src_out = nodes[src_id]["outputs"][src_slot]
    if in_link[0] in src_out["links"]:
        src_out["links"].remove(in_link[0])
    wf["links"] = [lk for lk in wf["links"] if lk[0] != in_link[0]]
    # Re-point every outgoing link from remove_id to src_id:src_slot
    for lid in out_links:
        lk = links[lid]
        lk[1], lk[2] = src_id, src_slot
        src_out["links"].append(lid)
    wf["nodes"] = [n for n in wf["nodes"] if n["id"] != remove_id]


def add_wan_s2v_first_frame_fix(wf):
    """Add ComfyUI 0.48.2's 3-node VAE first-frame overbake workaround to sing-wan22-s2v:
    KSampler(#152) -> LatentCut(t, 0, 1) + LatentConcat(t) -> VAEDecode(#148) -> ImageFromBatch(3, 4096) -> CreateVideo(#167)."""
    if any(n["type"] == "LatentCut" for n in wf["nodes"]):
        return
    nodes = {n["id"]: n for n in wf["nodes"]}
    if 152 not in nodes or 148 not in nodes or 167 not in nodes:
        return
    next_nid = max(wf.get("last_node_id", 0), max(nodes)) + 1
    next_lid = max(wf.get("last_link_id", 0), max((lk[0] for lk in wf["links"]), default=0)) + 1

    # Find existing link 152 -> 148 (samples) and 148 -> 167 (images)
    ks_to_vae = next((lk for lk in wf["links"] if lk[1] == 152 and lk[3] == 148), None)
    vae_to_vid = next((lk for lk in wf["links"] if lk[1] == 148 and lk[3] == 167), None)
    if not ks_to_vae or not vae_to_vid:
        return

    cut_id, concat_id, trim_id = next_nid, next_nid + 1, next_nid + 2
    l_ks_cut, l_cut_cat, l_cat_vae, l_vae_trim = next_lid, next_lid + 1, next_lid + 2, next_lid + 3

    vae_pos = nodes[148]["pos"]
    cut_node = {
        "id": cut_id, "type": "LatentCut", "pos": [vae_pos[0] - 420, vae_pos[1] - 130], "size": [210, 106],
        "flags": {}, "order": 12, "mode": 0,
        "inputs": [{"name": "samples", "type": "LATENT", "link": l_ks_cut}],
        "outputs": [{"name": "LATENT", "type": "LATENT", "links": [l_cut_cat]}],
        "properties": {"Node name for S&R": "LatentCut"},
        "title": "First-frame fix: duplicate t=0",
        "widgets_values": ["t", 0, 1],
        "widgets_values_named": {"dim": "t", "index": 0, "amount": 1},
    }
    concat_node = {
        "id": concat_id, "type": "LatentConcat", "pos": [vae_pos[0] - 180, vae_pos[1] - 130], "size": [210, 78],
        "flags": {}, "order": 13, "mode": 0,
        "inputs": [
            {"name": "samples1", "type": "LATENT", "link": l_cut_cat},
            {"name": "samples2", "type": "LATENT", "link": ks_to_vae[0]},
        ],
        "outputs": [{"name": "LATENT", "type": "LATENT", "links": [l_cat_vae]}],
        "properties": {"Node name for S&R": "LatentConcat"},
        "title": "First-frame fix: prepend t=0",
        "widgets_values": ["t"],
        "widgets_values_named": {"dim": "t"},
    }
    trim_node = {
        "id": trim_id, "type": "ImageFromBatch", "pos": [vae_pos[0] + 240, vae_pos[1]], "size": [220, 82],
        "flags": {}, "order": 15, "mode": 0,
        "inputs": [{"name": "image", "type": "IMAGE", "link": l_vae_trim}],
        "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [vae_to_vid[0]]}],
        "properties": {"Node name for S&R": "ImageFromBatch"},
        "title": "First-frame fix: drop 3 overbaked frames",
        "widgets_values": [3, 4096],
        "widgets_values_named": {"batch_index": 3, "length": 4096},
    }

    # Rewire ks_to_vae -> concat.samples2 (slot 1)
    ks_to_vae[3], ks_to_vae[4] = concat_id, 1
    nodes[152]["outputs"][0]["links"].append(l_ks_cut)
    # Rewire vae.samples <- concat
    nodes[148]["inputs"][0]["link"] = l_cat_vae
    # Rewire vae -> trim -> create_video
    nodes[148]["outputs"][0]["links"] = [l_vae_trim]
    vae_to_vid[1], vae_to_vid[2] = trim_id, 0

    wf["nodes"].extend([cut_node, concat_node, trim_node])
    wf["links"].extend([
        [l_ks_cut, 152, 0, cut_id, 0, "LATENT"],
        [l_cut_cat, cut_id, 0, concat_id, 0, "LATENT"],
        [l_cat_vae, concat_id, 0, 148, 0, "LATENT"],
        [l_vae_trim, 148, 0, trim_id, 0, "IMAGE"],
    ])
    wf["last_node_id"] = trim_id
    wf["last_link_id"] = l_vae_trim


def optimize_existing(name, wf):
    # 1. Sync wvn -> wv everywhere FIRST so stale upstream wvn values never override real wv
    for _, n in all_nodes(wf):
        sync_wvn(n)

    # 2. Upgrade every SaveVideo node to high-fidelity H.264 CRF 15 + fix prefix typos
    for _, n in all_nodes(wf):
        if n["type"] == "SaveVideo":
            upgrade_save_video(n, crf=15)

    # 3. LTX-2.5 FLF fixes: nearest-exact -> lanczos, VAEDecodeTiled 512 -> 768
    if name in ("dialogue-ltx25distilled.json", "wide-ltx25distilled.json",
                "dialogue-ltx25dev-latentsync.json", "movement-ltx25distilled-flf.json"):
        for _, n in all_nodes(wf):
            if n["type"] == "ResizeImageMaskNode" and isinstance(n.get("widgets_values"), list):
                n["widgets_values"] = ["lanczos" if x == "nearest-exact" else x for x in n["widgets_values"]]
                sync_wvn(n)
            elif n["type"] == "VAEDecodeTiled" and isinstance(n.get("widgets_values"), list) and n["widgets_values"][0] == 512:
                n["widgets_values"][0] = 768
                sync_wvn(n)

    if name == "dialogue-ltx25distilled.json":
        for _, n in all_nodes(wf):
            if n["id"] == 252 and n.get("title") == "in_prompt":
                txt = ("Medium close-up, 85mm lens, locked off. Warm amber key light from camera left, "
                       "soft dark background. She delivers the line naturally to camera with subtle blinks and eye movement.")
                n["widgets_values"] = [txt]
                sync_wvn(n)

    if name == "movement-ltx25distilled-flf.json":
        for scope, n in all_nodes(wf):
            if scope is wf:
                if n["id"] == 31:
                    n["title"] = "in_start_image"
                    n["widgets_values"][0] = "start.png"
                elif n["id"] == 39:
                    n["title"] = "in_end_image"
                    n["widgets_values"][0] = "end.png"
                elif n["id"] == 68:
                    n["title"] = "out_video"
            else:
                if n["id"] == 206 and n["type"] == "LTXVAddGuide":
                    n["widgets_values"] = [0, 1.0]
                elif n["id"] == 217 and n["type"] == "CLIPTextEncode":
                    n["title"] = "in_negative_prompt"
                    n["widgets_values"] = [CLEAN_NEG]
                elif n["id"] == 222 and n["type"] == "CLIPTextEncode":
                    n["title"] = "in_prompt"
                elif n["id"] == 196 and n["type"] == "RandomNoise":
                    n["title"] = "in_seed"
            sync_wvn(n)

    if name == "movement-ltx25distilled-i2v.json":
        for scope, n in all_nodes(wf):
            if scope is wf:
                if n["id"] == 395:
                    n["title"] = "in_start_image"
                    n["widgets_values"][0] = "start.png"
                elif n["id"] == 75:
                    n["title"] = "out_video"
            else:
                if n["type"] == "VAEDecodeTiled" and n["widgets_values"][0] == 512:
                    n["widgets_values"][0] = 768
                elif n["id"] == 339 and n["type"] == "RandomNoise":
                    n["title"] = "in_seed"
                elif n["id"] == 364 and n["type"] == "CLIPTextEncode":
                    n["title"] = "in_prompt"
                elif n["id"] == 373 and n["type"] == "CLIPTextEncode":
                    n["title"] = "in_negative_prompt"
            sync_wvn(n)

    # 4. LTX-2.3 triple-resampling fix & gemma-3 LoRA model strength -> 0
    if name in ("dialogue-ltx23.json", "dialogue-ltx23-latentsync.json", "wide-ltx23-latentsync.json"):
        bypass_and_remove_pass_through(wf, 350)
        bypass_and_remove_pass_through(wf, 403)
        for _, n in all_nodes(wf):
            if n["id"] == 345 and n["type"] == "LoraLoader":
                n["widgets_values"][1] = 0
                sync_wvn(n)

    # 5. LatentSync sharper teeth/mouth (20 -> 30 steps) + title in_latentsync
    if "latentsync" in name:
        for _, n in all_nodes(wf):
            if n["type"] == "LatentSyncEnhanced" and isinstance(n.get("widgets_values"), list) and len(n["widgets_values"]) >= 4:
                n["widgets_values"][3] = 30
                n["title"] = "in_latentsync"
                sync_wvn(n)

    # 6. relight-ltx23 standardize titles + last_frame_fix=True
    if name == "relight-ltx23.json":
        for _, n in all_nodes(wf):
            if n["id"] == 5001:
                n["title"] = "in_reference_video"
                n["widgets_values"][0] = "input.mp4"
            elif n["id"] == 2483:
                n["title"] = "in_prompt"
            elif n["id"] == 2612:
                n["title"] = "in_negative_prompt"
            elif n["id"] == 4832:
                n["title"] = "in_seed"
            elif n["id"] == 7001:
                n["title"] = "in_relight"
            elif n["id"] == 4852:
                n["title"] = "out_video"
            elif n["id"] == 9908:
                n["title"] = "out_video_compare"
            elif n["id"] == 9903:
                n["title"] = "out_video_lightball"
            elif n["id"] == 5065 and n["type"] == "LTXVTiledVAEDecode":
                n["widgets_values"][3] = True
            sync_wvn(n)

    # 7. movement-pikah3: swap INT8 video VAE -> FP16 video VAE (both inner & promoted subgraph widget!) + titles
    if name == "movement-pikah3.json":
        for scope, n in all_nodes(wf):
            if scope is wf:
                if n["id"] == 148:
                    n["title"] = "in_start_image"
                    n["widgets_values"][0] = "start.png"
                elif n["id"] == 147:
                    n["title"] = "in_end_image"
                    n["widgets_values"][0] = "end.png"
                elif n["id"] == 92:
                    n["title"] = "out_video"
                elif n["id"] == 140 and isinstance(n.get("widgets_values"), list):
                    n["widgets_values"] = [
                        "minimax_h3_video_vae_fp16.safetensors" if x == "minimax_h3_video_vae_int8_convrot.safetensors" else x
                        for x in n["widgets_values"]
                    ]
            else:
                if n["id"] == 119 and n["type"] == "VAELoader":
                    n["widgets_values"] = ["minimax_h3_video_vae_fp16.safetensors"]
                elif n["id"] == 129 and n["type"] == "RandomNoise":
                    n["title"] = "in_seed"
                elif n["id"] == 131 and n["type"] == "MiniMaxH3ImageToVideo":
                    n["title"] = "in_prompt"
                elif n["id"] == 133 and n["type"] == "PrimitiveFloat":
                    n["title"] = "in_seconds"
            sync_wvn(n)

    # 8. sing-wan22-s2v: add official 0.48.2 first-frame overbake fix
    if name == "sing-wan22-s2v.json":
        add_wan_s2v_first_frame_fix(wf)

    # 9. dance-wandancer: expose in_use_lightx2v_global
    if name == "dance-wandancer.json":
        for _, n in all_nodes(wf):
            if n["id"] == 639 and n["type"] == "PrimitiveBoolean":
                n["title"] = "in_use_lightx2v_global"
                sync_wvn(n)

    # 10. motion-wananimate2*: fix non-16-divisible 482x854 / 481x854 -> 480x848 (inner & promoted subgraph widgets!)
    if name in ("motion-wananimate2.json", "motion-wananimate2-distilled.json"):
        for scope, n in all_nodes(wf):
            if n["type"] == "ResizeImageMaskNode" and isinstance(n.get("widgets_values"), list) and len(n["widgets_values"]) >= 5:
                if n["widgets_values"][1] in (481, 482) and n["widgets_values"][2] == 854:
                    n["widgets_values"][1] = 480
                    n["widgets_values"][2] = 848
                    if n["id"] in (590, 244):
                        n["widgets_values"][4] = "lanczos"
                sync_wvn(n)
            elif scope is wf and isinstance(n.get("widgets_values"), list) and isinstance(n.get("widgets_values_named"), dict):
                wvn = n["widgets_values_named"]
                keys = list(wvn.keys())
                if len(keys) == len(n["widgets_values"]):
                    for idx, k in enumerate(keys):
                        if k.startswith("resize_type.width") and n["widgets_values"][idx] in (481, 482):
                            n["widgets_values"][idx] = 480
                        elif k.startswith("resize_type.height") and n["widgets_values"][idx] == 854:
                            n["widgets_values"][idx] = 848
                    sync_wvn(n)
            elif n["id"] == 240 and n["type"] == "LoadVideo":
                n["widgets_values"][0] = "drive.mp4"
                sync_wvn(n)
            elif n["id"] == 189 and n["type"] == "LoadImage":
                n["widgets_values"][0] = "reference.png"
                sync_wvn(n)


def build_ref2va_h3(template):
    wf = copy.deepcopy(template)
    for _, n in all_nodes(wf):
        if n["id"] == 119 and n["type"] == "VAELoader":
            n["widgets_values"] = ["minimax_h3_video_vae_fp16.safetensors"]
        elif n["id"] == 136 and n["type"] == "MiniMaxH3ReferenceToVideo":
            n["widgets_values"][4] = "max"
        elif n["id"] == 149 and n["type"] == "LoadImage":
            n["title"] = "in_reference_image_1"
            n["widgets_values"][0] = "reference.png"
        elif n["id"] == 150 and n["type"] == "LoadImage":
            n["title"] = "in_reference_image_2"
            n["widgets_values"][0] = "reference2.png"
        elif n["id"] == 138 and n["type"] == "PrimitiveStringMultiline":
            n["title"] = "in_prompt"
        elif n["id"] == 132 and n["type"] == "PrimitiveFloat":
            n["title"] = "in_seconds"
        elif n["id"] == 115 and n["type"] == "ResolutionSelector":
            n["title"] = "in_resolution"
        elif n["id"] == 129 and n["type"] == "RandomNoise":
            n["title"] = "in_seed"
        elif n["id"] == 92 and n["type"] == "SaveVideo":
            n["title"] = "out_video"
            n["widgets_values"][0] = "video/ref2va-minimax-h3"
            upgrade_save_video(n, crf=15)
            continue
        sync_wvn(n)
    return wf


def build_multiframe_h3(template):
    wf = copy.deepcopy(template)
    for _, n in all_nodes(wf):
        if n["id"] == 119 and n["type"] == "VAELoader":
            n["widgets_values"] = ["minimax_h3_video_vae_fp16.safetensors"]
        elif n["id"] == 115 and n["type"] == "ResolutionSelector":
            n["title"] = "in_resolution"
            n["widgets_values"][1] = 0.98
        elif n["id"] == 136 and n["type"] == "MiniMaxH3ReferenceToVideo":
            n["widgets_values"][4] = "max"
        elif n["id"] == 164 and n["type"] == "LoadImage":
            n["title"] = "in_start_image"
            n["widgets_values"][0] = "start.png"
        elif n["id"] == 157 and n["type"] == "LoadImage":
            n["title"] = "in_guide_2"
            n["widgets_values"][0] = "guide2.png"
        elif n["id"] == 159 and n["type"] == "LoadImage":
            n["title"] = "in_guide_3"
            n["widgets_values"][0] = "guide3.png"
        elif n["id"] == 167 and n["type"] == "LoadImage":
            n["title"] = "in_end_image"
            n["widgets_values"][0] = "end.png"
        elif n["id"] == 138 and n["type"] == "PrimitiveStringMultiline":
            n["title"] = "in_prompt"
        elif n["id"] == 132 and n["type"] == "PrimitiveFloat":
            n["title"] = "in_seconds"
        elif n["id"] == 129 and n["type"] == "RandomNoise":
            n["title"] = "in_seed"
        elif n["id"] == 146 and n["type"] == "PrimitiveBoolean":
            n["title"] = "in_use_turbo_lora"
        elif n["id"] == 92 and n["type"] == "SaveVideo":
            n["title"] = "out_video"
            n["widgets_values"][0] = "video/multiframe-minimax-h3"
            upgrade_save_video(n, crf=15)
            continue
        sync_wvn(n)
    return wf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates-dir", help="folder holding ComfyUI 0.48.2 workflow templates")
    args = ap.parse_args()

    skip = {"asset3d-pixal3d-multiview-ultrashape.json", "asset3d-single-ultrashape.json",
            "image-ideogram46-t2i.json", "image-ideogram46-edit.json",
            "ref2va-minimax-h3.json", "multiframe-minimax-h3.json"}
    for path in sorted(glob.glob(os.path.join(WF_DIR, "*.json"))):
        name = os.path.basename(path)
        if name in skip:
            continue
        with open(path, encoding="utf-8") as f:
            wf = json.load(f)
        optimize_existing(name, wf)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(wf, f, indent=1, ensure_ascii=False)
            f.write("\n")
        print(f"optimized {name}")

    if args.templates_dir:
        for out_name, tpl_name, fn in (
            ("ref2va-minimax-h3.json", "video_pika_h3_flex_ref2va.json", build_ref2va_h3),
            ("multiframe-minimax-h3.json", "video_minimax_h3_multiframe_reference.json", build_multiframe_h3),
        ):
            tpl_path = os.path.join(args.templates_dir, tpl_name)
            if not os.path.isfile(tpl_path):
                continue
            with open(tpl_path, encoding="utf-8") as f:
                wf = fn(json.load(f))
            out_path = os.path.join(WF_DIR, out_name)
            with open(out_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(wf, f, indent=1, ensure_ascii=False)
                f.write("\n")
            print(f"built {out_name} from {tpl_name}")


if __name__ == "__main__":
    main()
