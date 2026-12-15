"""Export ComfyUI API-format workflows (workflows/api/*.json) from canvas workflows.

Supports:
- Flattening ComfyUI subgraphs (definitions.subgraphs) including promoted subgraph widgets
- Skipping muted/bypassed nodes (mode 2 / mode 4) and pass-through rewiring
- Using either a live ComfyUI /object_info or a cached --schemas JSON (from ComfyUI 0.48.2)
- Emitting programmatic Ideogram 4.6 Dev API graphs (image-ideogram46-t2i.json and image-ideogram46-edit.json
  with in_width/in_height, in_use_magic_prompt, in_use_snapback, in_match_source_size, and in_image_1..5)

Usage:
    python tools/export_api_workflows.py --schemas path/to/comfy_node_schemas.json
"""
import argparse
import copy
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
WF_DIR = os.path.join(REPO, "workflows")
API_DIR = os.path.join(WF_DIR, "api")

UI_ONLY = {"MarkdownNote", "Note", "Reroute", "PrimitiveNode"}
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}

# Fallback widget-key lists for custom/V3 dynamic-combo nodes when widgets_values_named is absent
DYNAMIC_WIDGET_MAPS = {
    "ResizeImageMaskNode": {
        "scale dimensions": ["resize_type", "resize_type.width", "resize_type.height", "resize_type.crop", "scale_method"],
        "scale longer dimension": ["resize_type", "resize_type.longer_size", "scale_method"],
        "scale shorter dimension": ["resize_type", "resize_type.shorter_size", "scale_method"],
        "stretch to multiple": ["resize_type", "resize_type.multiple", "scale_method"],
    },
    "SaveVideo": ["filename_prefix", "format", "format.codec", "format.codec.encoding", "format.codec.encoding.crf", "codec"],
    "CreateVideo": ["fps", "bit_depth", "color_space", "chroma_subsampling", "codec"],
    "ElevenLabsV4TTS": ["text", "voice_id", "seed", "control_after_generate", "stability", "similarity_boost", "speed", "shot_id"],
    "LatentSyncEnhanced": ["seed", "control_after_generate", "lips_expression", "inference_steps", "chunk_frames", "video_fps"],
    "VRAM_Debug": ["empty_cache", "gc_collect", "random_seed_behavior"],
    "CustomCombo": ["choice"],
    "TextGenerateLTX2Prompt": [
        "prompt", "max_length", "sampling_mode", "sampling_mode.temperature", "sampling_mode.top_k",
        "sampling_mode.top_p", "sampling_mode.min_p", "sampling_mode.repetition_penalty",
        "sampling_mode.seed", "sampling_mode.presence_penalty", "thinking", "use_default_template", "mtp",
    ],
}


def schema_widget_order(node_type, schemas):
    """Return ordered list of widget parameter names (including control_after_generate slots) for node_type."""
    spec = schemas.get(node_type)
    if not isinstance(spec, dict) or "error" in spec:
        return []
    order = []
    for section in ("required", "optional"):
        for name, meta in (spec.get(section) or {}).items():
            if not isinstance(meta, dict):
                continue
            t = meta.get("type", "")
            if meta.get("forceInput"):
                continue
            if t in WIDGET_TYPES or t.startswith("COMBO"):
                order.append(name)
                if meta.get("control_after_generate"):
                    order.append("__control_after_generate__")
    return order


def node_widget_dict(node, schemas):
    """Extract {input_name: value} for a canvas node's widgets."""
    t = node["type"]
    wvn = node.get("widgets_values_named")
    if isinstance(wvn, dict) and wvn:
        return {k: v for k, v in wvn.items() if k not in ("control_after_generate", "fixed", "upload") and v is not None}

    wv = node.get("widgets_values")
    if not isinstance(wv, list) or not wv:
        return {}

    if t == "ResizeImageMaskNode" and wv and wv[0] in DYNAMIC_WIDGET_MAPS["ResizeImageMaskNode"]:
        keys = DYNAMIC_WIDGET_MAPS["ResizeImageMaskNode"][wv[0]]
        return {k: v for k, v in zip(keys, wv)}
    if t in DYNAMIC_WIDGET_MAPS and isinstance(DYNAMIC_WIDGET_MAPS[t], list):
        keys = DYNAMIC_WIDGET_MAPS[t]
        return {k: v for k, v in zip(keys, wv) if k not in ("control_after_generate", "upload") and v is not None}

    order = schema_widget_order(t, schemas)
    out = {}
    if order:
        idx = 0
        for val in wv:
            if idx >= len(order):
                break
            k = order[idx]
            idx += 1
            if k == "__control_after_generate__":
                continue
            if val is not None:
                out[k] = val
    # Also ensure linked widget inputs don't keep garbage values; links overwrite these later
    return out


def normalize_links(raw_links):
    """Return dict link_id -> (origin_id, origin_slot, target_id, target_slot, type)."""
    out = {}
    for lk in raw_links or []:
        if isinstance(lk, list):
            out[lk[0]] = (lk[1], lk[2], lk[3], lk[4], lk[5])
        elif isinstance(lk, dict):
            out[lk["id"]] = (lk["origin_id"], lk["origin_slot"], lk["target_id"], lk["target_slot"], lk.get("type", "*"))
    return out


def flatten_graph(wf, schemas):
    """Flatten subgraphs and convert a canvas workflow to ComfyUI API prompt dict."""
    sgs = {sg["id"]: sg for sg in (wf.get("definitions") or {}).get("subgraphs") or []}

    # Build flat list of (flat_id, node_dict, resolved_inputs_map)
    prompt = {}
    output_map = {}  # (scope_prefix, node_id, out_slot) -> (flat_src_id, flat_out_slot)

    def resolve_scope(scope_nodes, scope_links, prefix="", ext_in_links=None, ext_in_widgets=None):
        """Recursively flatten a scope; returns {out_slot: (flat_src_id, flat_out_slot)} for subgraph outputNode."""
        nodes_by_id = {n["id"]: n for n in scope_nodes}
        links = normalize_links(scope_links)
        ext_in_links = ext_in_links or {}
        ext_in_widgets = ext_in_widgets or {}

        # Map link_id -> resolved upstream (flat_src_id, flat_out_slot) or None
        # We resolve nodes in topological order inside this scope.
        sg_outputs = {}

        # Determine dependency order (ignoring inputNode -10 / outputNode -20)
        real_ids = [n["id"] for n in scope_nodes]
        deps = {nid: set() for nid in real_ids}
        for _, (src, _, dst, _, _) in links.items():
            if dst in deps and src in deps:
                deps[dst].add(src)

        ordered = []
        done = set()
        pending = list(real_ids)
        while pending:
            ready = [nid for nid in pending if deps[nid] <= done]
            if not ready:
                ready = [pending[0]]
            for nid in ready:
                ordered.append(nid)
                done.add(nid)
            pending = [nid for nid in pending if nid not in done]

        # Track bypass pass-throughs: node_id -> (src_flat_id, src_slot) for mode==4
        bypass_src = {}
        sg_inst_outputs = {}  # (inst_id, out_slot) -> (flat_src_id, flat_out_slot)

        def lookup_link(lid):
            if lid is None or lid not in links:
                return None
            src, sslot, _, _, _ = links[lid]
            if src == -10:  # subgraph inputNode
                return ext_in_links.get(sslot)
            if src in bypass_src:
                return bypass_src[src]
            if (src, sslot) in sg_inst_outputs:
                return sg_inst_outputs[(src, sslot)]
            src_node = nodes_by_id.get(src)
            if src_node is None or src_node["type"] in UI_ONLY or src_node.get("mode", 0) == 2:
                return None
            return (f"{prefix}{src}", sslot)

        for nid in ordered:
            node = nodes_by_id[nid]
            ntype = node["type"]
            mode = node.get("mode", 0)
            if ntype in UI_ONLY or mode == 2:
                continue

            if mode == 4:
                # Bypassed node: pass first linked input through to slot 0
                for inp in node.get("inputs", []):
                    if inp.get("link") is not None:
                        res = lookup_link(inp["link"])
                        if res:
                            bypass_src[nid] = res
                            break
                continue

            if ntype in sgs:
                # Expand subgraph instance!
                sg = sgs[ntype]
                child_ext_links = {}
                child_ext_widgets = {}
                inst_inputs = node.get("inputs") or []
                inst_wv = node.get("widgets_values") or []
                inst_wvn = node.get("widgets_values_named") or {}
                sg_inputs = sg.get("inputs") or []
                proxy = (node.get("properties") or {}).get("proxyWidgets") or []

                # Map instance links and promoted widget values onto subgraph input slots. An instance lists only
                # the subgraph inputs it shows as sockets, each under the subgraph input's own name, so the two lists
                # are matched by name: by position, an instance that leaves one out (movement-pikah3 leaves out
                # `prompt`) had every later link land one slot early - the frame's width on the prompt, its height
                # on the width. Slot order is kept only for old files whose instance inputs name no subgraph input.
                sg_names = {i.get("name") for i in sg_inputs}
                by_name = {i.get("name"): i for i in inst_inputs if i.get("name") in sg_names}
                positional = len(by_name) != len(inst_inputs)
                wv_cursor = 0
                for slot_i, sg_in in enumerate(sg_inputs):
                    if positional:
                        in_obj = inst_inputs[slot_i] if slot_i < len(inst_inputs) else {}
                    else:
                        in_obj = by_name.get(sg_in.get("name")) or {}
                    lid = in_obj.get("link")
                    if lid is not None:
                        res = lookup_link(lid)
                        if res:
                            child_ext_links[slot_i] = res
                    # Track widget-backed subgraph inputs
                    has_widget = ("widget" in in_obj) or (sg_in.get("type") in WIDGET_TYPES)
                    if has_widget and wv_cursor < len(inst_wv):
                        child_ext_widgets[slot_i] = inst_wv[wv_cursor]
                        wv_cursor += 1
                    elif isinstance(inst_wvn, dict) and sg_in.get("name") in inst_wvn:
                        child_ext_widgets[slot_i] = inst_wvn[sg_in["name"]]

                # Also collect proxyWidget overrides directly targeting inner nodes
                proxy_overrides = {}
                if proxy and inst_wv:
                    for (inner_id_s, wname), val in zip(proxy, inst_wv):
                        proxy_overrides.setdefault(str(inner_id_s), {})[wname] = val

                sub_prefix = f"{prefix}{nid}:"
                sub_outs = resolve_scope(
                    sg.get("nodes", []),
                    sg.get("links", []),
                    prefix=sub_prefix,
                    ext_in_links=child_ext_links,
                    ext_in_widgets=child_ext_widgets,
                )
                # Apply any proxyWidget overrides onto flattened inner nodes
                for inner_id_s, ov in proxy_overrides.items():
                    fid = f"{sub_prefix}{inner_id_s}"
                    if fid in prompt:
                        prompt[fid]["inputs"].update(ov)
                for oslot, target_ref in sub_outs.items():
                    sg_inst_outputs[(nid, oslot)] = target_ref
                continue

            # Regular ComfyUI node
            flat_id = f"{prefix}{nid}"
            inputs = node_widget_dict(node, schemas)
            for inp in node.get("inputs") or []:
                iname = inp["name"]
                if inp.get("type") == "COMFY_AUTOGROW_V3":
                    continue
                lid = inp.get("link")
                if lid is not None and lid in links:
                    src, sslot, _, _, _ = links[lid]
                    if src == -10:
                        if sslot in ext_in_links:
                            res = ext_in_links[sslot]
                            inputs[iname] = [res[0], res[1]]
                        elif sslot in ext_in_widgets:
                            inputs[iname] = ext_in_widgets[sslot]
                    else:
                        res = lookup_link(lid)
                        if res is not None:
                            inputs[iname] = [res[0], res[1]]
            # Drop any None inputs or internal control keys
            clean_inputs = {k: v for k, v in inputs.items() if v is not None}
            prompt[flat_id] = {
                "class_type": ntype,
                "inputs": clean_inputs,
                "_meta": {"title": node.get("title") or ntype},
            }

        # Resolve subgraph outputNode (-20)
        for _, (src, sslot, dst, dslot, _) in links.items():
            if dst == -20:
                if src == -10 and sslot in ext_in_links:
                    sg_outputs[dslot] = ext_in_links[sslot]
                elif src in bypass_src:
                    sg_outputs[dslot] = bypass_src[src]
                elif (src, sslot) in sg_inst_outputs:
                    sg_outputs[dslot] = sg_inst_outputs[(src, sslot)]
                else:
                    sg_outputs[dslot] = (f"{prefix}{src}", sslot)
        return sg_outputs

    resolve_scope(wf["nodes"], wf["links"])

    # Prune broken links referencing omitted nodes (e.g. muted 1080p SR branch in i2v-hunyuan15)
    changed = True
    while changed:
        changed = False
        dead = []
        for fid, entry in list(prompt.items()):
            for k, v in list(entry["inputs"].items()):
                if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str) and v[0] not in prompt:
                    dead.append((fid, k))
        for fid, k in dead:
            del prompt[fid]["inputs"][k]
            changed = True
    return prompt


def build_ideogram46_t2i_api():
    """Programmatic API prompt for Ideogram 4.6 Dev text-to-image (Workbench & Storyboard)."""
    return {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": "ideogram_4.6_int8_convrot.safetensors", "weight_dtype": "default"},
            "_meta": {"title": "UNETLoader"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": "qwen3vl_8b_int8_convrot.safetensors", "type": "ideogram4", "device": "default"},
            "_meta": {"title": "CLIPLoader"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "flux2-vae.safetensors"},
            "_meta": {"title": "VAELoader"},
        },
        "4": {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["1", 0],
                "clip": ["2", 0],
                "lora_name": "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors",
                "strength_model": 0,
                "strength_clip": 1,
            },
            "_meta": {"title": "Magic prompt LoRA (text encoder only)"},
        },
        "5": {
            "class_type": "PrimitiveStringMultiline",
            "inputs": {"value": ""},
            "_meta": {"title": "in_prompt"},
        },
        "6": {
            "class_type": "PrimitiveBoolean",
            "inputs": {"value": True},
            "_meta": {"title": "in_use_magic_prompt"},
        },
        "16": {
            "class_type": "PrimitiveInt",
            "inputs": {"value": 1024},
            "_meta": {"title": "in_width"},
        },
        "17": {
            "class_type": "PrimitiveInt",
            "inputs": {"value": 1024},
            "_meta": {"title": "in_height"},
        },
        "7": {
            "class_type": "Ideogram46MagicPrompt",
            "inputs": {
                "clip": ["4", 1],
                "prompt": ["5", 0],
                "width": ["16", 0],
                "height": ["17", 0],
                "seed": 42,
                "max_length": 8192,
                "temperature": 0.7,
                "top_k": 20,
                "top_p": 0.8,
            },
            "_meta": {"title": "Ideogram46MagicPrompt"},
        },
        "8": {
            "class_type": "ComfySwitchNode",
            "inputs": {"switch": ["6", 0], "on_false": ["5", 0], "on_true": ["7", 0]},
            "_meta": {"title": "Use the magic prompt caption"},
        },
        "9": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": ["8", 0], "clip": ["2", 0]},
            "_meta": {"title": "CLIP Text Encode (no LoRA)"},
        },
        "10": {
            "class_type": "KSamplerSelect",
            "inputs": {"sampler_name": "euler"},
            "_meta": {"title": "KSamplerSelect"},
        },
        "11": {
            "class_type": "RandomNoise",
            "inputs": {"noise_seed": 42},
            "_meta": {"title": "in_seed"},
        },
        "12": {
            "class_type": "BasicGuider",
            "inputs": {"model": ["1", 0], "conditioning": ["9", 0]},
            "_meta": {"title": "BasicGuider"},
        },
        "15": {
            "class_type": "Ideogram4Scheduler",
            "inputs": {
                "steps": 12,
                "width": ["16", 0],
                "height": ["17", 0],
                "mu": 1.25,
                "std": 2.25,
                "alpha": 0.25,
            },
            "_meta": {"title": "in_steps"},
        },
        "19": {
            "class_type": "EmptyFlux2LatentImage",
            "inputs": {"width": ["16", 0], "height": ["17", 0], "batch_size": 1},
            "_meta": {"title": "EmptyFlux2LatentImage"},
        },
        "13": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["11", 0],
                "guider": ["12", 0],
                "sampler": ["10", 0],
                "sigmas": ["15", 0],
                "latent_image": ["19", 0],
            },
            "_meta": {"title": "SamplerCustomAdvanced"},
        },
        "14": {
            "class_type": "VAEDecode",
            "inputs": {"samples": ["13", 0], "vae": ["3", 0]},
            "_meta": {"title": "VAEDecode"},
        },
        "18": {
            "class_type": "SaveImage",
            "inputs": {"images": ["14", 0], "filename_prefix": "image/ideogram46-t2i"},
            "_meta": {"title": "out_image"},
        },
    }


def build_ideogram46_edit_api():
    """Programmatic multi-reference API prompt for Ideogram 4.6 Dev edit / turnaround / character-pack frames.
    Supports up to 5 reference images (in_image_1..in_image_5); callers prune unused in_image_2..5 and their
    resize nodes/references cleanly before queueing."""
    g = {
        "1": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": "ideogram_4.6_int8_convrot.safetensors", "weight_dtype": "default"},
            "_meta": {"title": "UNETLoader"},
        },
        "2": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": "qwen3vl_8b_int8_convrot.safetensors", "type": "ideogram4", "device": "default"},
            "_meta": {"title": "CLIPLoader"},
        },
        "3": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "flux2-vae.safetensors"},
            "_meta": {"title": "VAELoader"},
        },
        "4": {
            "class_type": "LoraLoader",
            "inputs": {
                "model": ["1", 0],
                "clip": ["2", 0],
                "lora_name": "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors",
                "strength_model": 0,
                "strength_clip": 1,
            },
            "_meta": {"title": "Magic prompt LoRA (text encoder only)"},
        },
        "5": {
            "class_type": "PrimitiveStringMultiline",
            "inputs": {"value": ""},
            "_meta": {"title": "in_prompt"},
        },
        "6": {
            "class_type": "PrimitiveBoolean",
            "inputs": {"value": True},
            "_meta": {"title": "in_use_magic_prompt"},
        },
        "62": {
            "class_type": "PrimitiveBoolean",
            "inputs": {"value": True},
            "_meta": {"title": "in_use_snapback"},
        },
        "63": {
            "class_type": "PrimitiveBoolean",
            "inputs": {"value": True},
            "_meta": {"title": "in_match_source_size"},
        },
        "16": {
            "class_type": "PrimitiveInt",
            "inputs": {"value": 1024},
            "_meta": {"title": "in_width"},
        },
        "17": {
            "class_type": "PrimitiveInt",
            "inputs": {"value": 1024},
            "_meta": {"title": "in_height"},
        },
    }
    # 5 reference image loaders (55, 56, 57, 58, 69 — keeping "59" free for ReferenceMultiLatent) + 32px resizers (70..74)
    magic_images = {}
    ref_images = {}
    load_ids = ("55", "56", "57", "58", "69")
    for idx, load_id in enumerate(load_ids):
        rs_id = str(70 + idx)
        g[load_id] = {
            "class_type": "LoadImage",
            "inputs": {"image": "input.png"},
            "_meta": {"title": f"in_image_{idx + 1}"},
        }
        g[rs_id] = {
            "class_type": "ResizeImageMaskNode",
            "inputs": {
                "input": [load_id, 0],
                "resize_type": "stretch to multiple",
                "resize_type.multiple": 32,
                "scale_method": "lanczos",
            },
            "_meta": {"title": f"Resize ref {idx + 1}"},
        }
        magic_images[f"images.image{idx + 1}"] = [load_id, 0]
        ref_images[f"images.image{idx}"] = [rs_id, 0]

    g["60"] = {
        "class_type": "GetImageSize",
        "inputs": {"image": ["70", 0]},
        "_meta": {"title": "Source image size"},
    }
    g["64"] = {
        "class_type": "ComfySwitchNode",
        "inputs": {"switch": ["63", 0], "on_false": ["16", 0], "on_true": ["60", 0]},
        "_meta": {"title": "Switch: target width"},
    }
    g["65"] = {
        "class_type": "ComfySwitchNode",
        "inputs": {"switch": ["63", 0], "on_false": ["17", 0], "on_true": ["60", 1]},
        "_meta": {"title": "Switch: target height"},
    }
    g["7"] = {
        "class_type": "Ideogram46MagicPrompt",
        "inputs": {
            "clip": ["4", 1],
            "prompt": ["5", 0],
            "width": ["64", 0],
            "height": ["65", 0],
            "seed": 42,
            "max_length": 8192,
            "temperature": 0.7,
            "top_k": 20,
            "top_p": 0.8,
            **magic_images,
        },
        "_meta": {"title": "Ideogram46MagicPrompt"},
    }
    g["8"] = {
        "class_type": "ComfySwitchNode",
        "inputs": {"switch": ["6", 0], "on_false": ["5", 0], "on_true": ["7", 0]},
        "_meta": {"title": "Use the magic prompt caption"},
    }
    g["9"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": ["8", 0], "clip": ["2", 0]},
        "_meta": {"title": "CLIP Text Encode (no LoRA)"},
    }
    g["59"] = {
        "class_type": "ReferenceMultiLatent",
        "inputs": {
            "positive": ["9", 0],
            "vae": ["3", 0],
            "resolution": "keep resolution",
            **ref_images,
        },
        "_meta": {"title": "ReferenceMultiLatent"},
    }
    g["19"] = {
        "class_type": "EmptyFlux2LatentImage",
        "inputs": {"width": ["16", 0], "height": ["17", 0], "batch_size": 1},
        "_meta": {"title": "EmptyFlux2LatentImage"},
    }
    g["66"] = {
        "class_type": "ComfySwitchNode",
        "inputs": {"switch": ["63", 0], "on_false": ["19", 0], "on_true": ["59", 2]},
        "_meta": {"title": "Switch: target latent"},
    }
    g["10"] = {
        "class_type": "KSamplerSelect",
        "inputs": {"sampler_name": "euler"},
        "_meta": {"title": "KSamplerSelect"},
    }
    g["11"] = {
        "class_type": "RandomNoise",
        "inputs": {"noise_seed": 42},
        "_meta": {"title": "in_seed"},
    }
    g["12"] = {
        "class_type": "BasicGuider",
        "inputs": {"model": ["1", 0], "conditioning": ["59", 0]},
        "_meta": {"title": "BasicGuider"},
    }
    g["15"] = {
        "class_type": "Ideogram4Scheduler",
        "inputs": {
            "steps": 12,
            "width": ["64", 0],
            "height": ["65", 0],
            "mu": 1.25,
            "std": 2.25,
            "alpha": 0.25,
        },
        "_meta": {"title": "in_steps"},
    }
    g["13"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["11", 0],
            "guider": ["12", 0],
            "sampler": ["10", 0],
            "sigmas": ["15", 0],
            "latent_image": ["66", 0],
        },
        "_meta": {"title": "SamplerCustomAdvanced"},
    }
    g["14"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["13", 0], "vae": ["3", 0]},
        "_meta": {"title": "VAEDecode"},
    }
    g["61"] = {
        "class_type": "Ideogram46Snapback",
        "inputs": {
            "image": ["14", 0],
            "reference": ["55", 0],
            "change_threshold": 15,
            "blur": 8,
            "feather": 60,
            "shade_match": True,
        },
        "_meta": {"title": "Ideogram46Snapback"},
    }
    g["67"] = {
        "class_type": "ComfySwitchNode",
        "inputs": {"switch": ["62", 0], "on_false": ["14", 0], "on_true": ["61", 0]},
        "_meta": {"title": "Switch: Snapback"},
    }
    g["18"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["67", 0], "filename_prefix": "image/ideogram46-edit"},
        "_meta": {"title": "out_image"},
    }
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--schemas", required=True, help="JSON file of ComfyUI node schemas")
    ap.add_argument("--out-dir", default=API_DIR)
    args = ap.parse_args()

    schemas = json.load(open(args.schemas, encoding="utf-8"))
    os.makedirs(args.out_dir, exist_ok=True)

    # 1. Programmatic Ideogram 4.6 Dev API prompts
    for name, fn in (
        ("image-ideogram46-t2i.json", build_ideogram46_t2i_api),
        ("image-ideogram46-edit.json", build_ideogram46_edit_api),
    ):
        prompt = fn()
        out_path = os.path.join(args.out_dir, name)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(prompt, f, indent=1, ensure_ascii=False)
            f.write("\n")
        print(f"api {name}: {len(prompt)} nodes")

    # 2. All other canvas workflows (3D + Video + Audio)
    skip = {"image-ideogram46-t2i.json", "image-ideogram46-edit.json"}
    for path in sorted(glob.glob(os.path.join(WF_DIR, "*.json"))):
        name = os.path.basename(path)
        if name in skip:
            continue
        wf = json.load(open(path, encoding="utf-8"))
        prompt = flatten_graph(wf, schemas)
        out_path = os.path.join(args.out_dir, name)
        with open(out_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(prompt, f, indent=1, ensure_ascii=False)
            f.write("\n")
        titles = sorted(set(v["_meta"]["title"] for v in prompt.values() if v["_meta"]["title"].startswith(("in_", "out_"))))
        print(f"api {name}: {len(prompt)} nodes | {', '.join(titles)}")


if __name__ == "__main__":
    main()
