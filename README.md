# comfy-ui-ai-video-3d-workflows

Production ComfyUI workflows from Directed Games for **AI image generation/editing (Ideogram 4.6 Dev)**, **AI video** (dialogue with lip sync, singing, dance, motion, multi-ref H3, B-roll, relighting, and voice), and **3D game assets** (Pixal3D / TRELLIS.2 + UltraShape 1.0 + Blender finish/retopo/QA). All models are open weights and run locally on an RTX 4090 (24 GB VRAM, 64 GB RAM, ComfyUI `0.48.2`).

Companion tools:
- [comfy-ui-agentic-storyboard](https://github.com/directed-games/comfy-ui-agentic-storyboard) plans shots, generates/revises frames (including Ideogram 4.6 Dev), renders video workflows directly from this repo's `pipeline.json`, generates TTS, and assembles cuts.
- [Directed Workbench](https://github.com/directed-games/Workbench) runs the Ideogram 4.6 image pipeline and 3D asset pipeline from its **New model** screen, finishes and inspects assets in Blender, and loads them straight into the 3D viewer and map editor.

## Workflows

### Image generation & editing (Ideogram 4.6 Dev)

| workflow | what it is for |
|---|---|
| [`image-ideogram46-t2i`](workflows/image-ideogram46-t2i.json) | Ideogram 4.6 Dev text-to-image (9.3B DiT, Qwen3-VL-8B + Magic Prompt LoRA toggle, Flux2 VAE, 12 steps CFG-free). Concept art, hero stills, typography, and 3D front orthographic masters. |
| [`image-ideogram46-edit`](workflows/image-ideogram46-edit.json) | Ideogram 4.6 Dev multi-reference edit with `in_use_magic_prompt` and `in_use_snapback` toggles. Keep Snapback ON for localized/pinned revisions without drift; turn Snapback OFF for camera rotations and 3D orthographic turnarounds. |

### Video: dialogue and lip sync (voice-driven, start + end frame)

| workflow | what it is for |
|---|---|
| [`dialogue-ltx25distilled`](workflows/dialogue-ltx25distilled.json) | LTX-2.5 distilled, audio-driven first/last frame. Best default (~2 min). Lanczos frame resize, 768 VAE tile, CRF 15 H.264. |
| [`dialogue-ltx23`](workflows/dialogue-ltx23.json) | LTX-2.3 audio-driven first/last frame (direct resize without triple-resampling blur). Better on soft or low-res start frames. |
| [`dialogue-ltx23-latentsync`](workflows/dialogue-ltx23-latentsync.json) | LTX-2.3 + LatentSync 1.6 (30 steps for sharper teeth/lips). Close-ups; stage A clip saved for layering. |
| [`dialogue-ltx25dev-latentsync`](workflows/dialogue-ltx25dev-latentsync.json) | LTX-2.5 dev (30 steps) for identity + LatentSync 1.6 (30 steps). Calm lines only; slow (~10 min). |
| [`wide-ltx25distilled`](workflows/wide-ltx25distilled.json) | LTX-2.5 distilled for wide shots (small face in frame). Seed-fragile: render 3 and keep one. |
| [`wide-ltx23-latentsync`](workflows/wide-ltx23-latentsync.json) | LTX-2.3 + LatentSync on wide shots (experimental). |

### Video: singing and dance (music-driven)

| workflow | what it is for |
|---|---|
| [`sing-wan22-s2v`](workflows/sing-wan22-s2v.json) | Wan 2.2 S2V 14B (with ComfyUI 0.48.2's 3-node VAE first-frame overbake fix): start frame + vocal stem -> singing performance. |
| [`dance-wandancer`](workflows/dance-wandancer.json) | Wan-Dancer 14B: reference image + music -> dance video up to 30 s. Exposes `in_use_lightx2v_global` (set false for 25-step hero coherence). |

### Video: motion, multi-ref, B-roll, relighting, and voice

| workflow | what it is for |
|---|---|
| [`movement-ltx25distilled-flf`](workflows/movement-ltx25distilled-flf.json) | LTX-2.5 distilled first/last frame with generated audio (start guide 1.0, Lanczos resize, CRF 15). |
| [`movement-ltx25distilled-i2v`](workflows/movement-ltx25distilled-i2v.json) | LTX-2.5 distilled image-to-video with x2 latent upscaler. |
| [`movement-pikah3`](workflows/movement-pikah3.json) | MiniMax H3 FLF + Pika H3 Flex LoRA (6 steps) upgraded to **FP16 video VAE** (`minimax_h3_video_vae_fp16.safetensors`). |
| [`ref2va-minimax-h3`](workflows/ref2va-minimax-h3.json) | MiniMax H3 Ref2VA + Pika Flex with **FP16 video VAE** and `ref_image_size="max"` for multi-reference character/scene lock + native audio. |
| [`multiframe-minimax-h3`](workflows/multiframe-minimax-h3.json) | MiniMax H3 multi-keyframe timeline guidance (`MiniMaxH3AddGuide`), **FP16 video VAE**, 20-step `res_multistep` max-fidelity default with `in_use_turbo_lora` toggle. |
| [`broll-wan22-flf`](workflows/broll-wan22-flf.json) | Wan 2.2 14B first/last frame, 20 steps, no audio. Walking shots and wides. |
| [`i2v-hunyuan15`](workflows/i2v-hunyuan15.json) | HunyuanVideo 1.5 image-to-video at 720p/24 fps, optional 1080p super-resolution pass. |
| [`motion-wananimate2`](workflows/motion-wananimate2.json) | Wan-Animate-2 auto-loop motion transfer (16-aligned `480x848` default, Lanczos ref resize). |
| [`motion-wananimate2-distilled`](workflows/motion-wananimate2-distilled.json) | Wan-Animate-2 distilled (fixed `wvn` UNet loader sync + 16-aligned `480x848`). |
| [`relight-ltx23`](workflows/relight-ltx23.json) | LTX-2.3 relight IC-LoRA (`last_frame_fix=True`, standardized `in_*`/`out_*`). |
| [`tts-elevenlabs-v4`](workflows/tts-elevenlabs-v4.json) | ElevenLabs Eleven v4 text-to-speech (lossless 44.1 kHz PCM wav + timestamps). |

### 3D game assets (reference views -> PBR GLB)

| workflow | input | generator |
|---|---|---|
| [`asset3d-pixal3d-multiview-ultrashape`](workflows/asset3d-pixal3d-multiview-ultrashape.json) | 4 or 6 orthographic views | Pixal3D multi-view + exact BiRefNet mask view-projection + edge-bled Lanczos framing + 4096 normal / 2048 AO / 8px UV padding + optional UltraShape 1.0 |
| [`asset3d-single-ultrashape`](workflows/asset3d-single-ultrashape.json) | 1 view | Pixal3D or TRELLIS.2 (`in_use_trellis2`) + optional UltraShape 1.0 |

Blender finishing, quad retopology, and QA scripts (`tools/make_asset.py`, `tools/make_batch.py`, `tools/blender_finish.py`, `tools/blender_retopo.py`, `tools/blender_inspect.py`, `tools/qa_asset.py`):
- Export MikkTSpace tangents (`export_tangents=True`) and `AUTO` texture encoding (keeping Normal & packed ORM maps lossless PNG instead of lossy YUV 4:2:0 WebP).
- `blender_retopo.py` auto-selects OPTIX/CUDA GPU baking at 16 AA samples, 32-bit float normal bake buffer, 16 px EXTEND margin, and tighter `0.005` cage extrusion (preventing thin-surface ray bleed-through).
- `qa_asset.py` enforces triangle/size/manifold/loose/floating/flipped/zero-area checks plus GLB tangent & lossless Normal/ORM MIME checks.

## Setup & Model Downloads

See [SETUP-RTX4090.md](SETUP-RTX4090.md) (ComfyUI `0.48.2`, video & Ideogram 4.6) and [SETUP.md](SETUP.md) (3D, UltraShape, Blender).

```bash
# List models and download by group or workflow
python tools/get_models.py --models-dir "C:/path/to/ComfyUI/models" --list
python tools/get_models.py --models-dir "C:/path/to/ComfyUI/models" --group image
python tools/get_models.py --models-dir "C:/path/to/ComfyUI/models" --group 3d
python tools/get_models.py --models-dir "C:/path/to/ComfyUI/models" dialogue-ltx25distilled ref2va-minimax-h3

# Verify models, pins.json, node packs, and patches
python tools/get_models.py --models-dir "C:/path/to/ComfyUI/models" --verify --comfy-dir "C:/path/to/ComfyUI"
```

## Programmatic API (`pipeline.json` + `workflows/api/`)

Every workflow ships a ComfyUI API-format graph under `workflows/api/` (with subgraphs flattened and `in_*`/`out_*` node titles exposed), indexed in [`pipeline.json`](pipeline.json) (`version: 1`) for **Directed Workbench** (`asset3d` + `image`) and **comfy-ui-agentic-storyboard** (`video` + `image`).

## License

The workflows, helper scripts, and custom nodes (`elevenlabs_v4`, `asset3d_ultrashape`) are MIT licensed (see [LICENSE](LICENSE)). Third-party models have their own terms (e.g. Ideogram 4.6 Dev permits commercial use under $1M USD annual gross revenue; UltraShape 1.0 uses the Tencent Hunyuan 3D 2.1 Community License). Check `models.json` before commercial use.
