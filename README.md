# comfy-ui-ai-video-3d-workflows

Production ComfyUI workflows from Directed Games for **AI image generation/editing**, **AI video**, and **3D game assets**, all tested locally on an RTX 4090 (24 GB VRAM, 64 GB RAM, Windows 11).

This repository merges `comfy-ui-video-workflows` and `ai-3d-model-workflows` into one unified ComfyUI stack with one `models.json`, one `pins.json`, one `tools/get_models.py --verify`, and one `pipeline.json`.

Companion tools:
- [comfy-ui-agentic-storyboard](https://github.com/directed-games/comfy-ui-agentic-storyboard) plans and renders video shots from these workflows.
- [Directed Workbench](https://github.com/directed-games/Workbench) runs the image and 3D asset pipelines from its **New model** screen and inspects finished assets in Blender and the 3D viewer.

See [SETUP-RTX4090.md](SETUP-RTX4090.md) for the video/image stack and [SETUP.md](SETUP.md) for the 3D / UltraShape / Blender stack.

## License

The workflows, helper scripts, and custom nodes (`elevenlabs_v4`, `asset3d_ultrashape`) are MIT licensed (see [LICENSE](LICENSE)). Third-party models and node packs carry their own licenses—check `models.json` before commercial use.
