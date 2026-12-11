# Install Blender Agent Skills for Claude Code

Install the 8 Blender skills relevant to `comfy-model-workflows` (mesh cleanup, quad retopo/UV, Cycles PBR baking, asset QA, game optimization, GLB/Unity export, and headless CLI automation) into `.claude/skills/` so Claude Code loads them automatically for this project.

## Skills to Install (8 of 28)

Only install these 8 skills — skip the other 20 (weather FX, VSE video, hair, cloth sim, sculpting, etc.) to keep context usage lean:

1. `blender-core`
2. `blender-asset-qa`
3. `blender-retopology-uv`
4. `blender-texture-baking`
5. `blender-pbr-materials`
6. `blender-game-optimization`
7. `blender-export-pipelines`
8. `blender-pipeline-automation`

## Instructions for Claude

1. Check whether `.agents/skills/` already exists in the `comfy-model-workflows` repo root with the 8 folders above.
   - **If present:** copy those 8 skill folders (and `LICENSE-blender-skills.txt`) directly into `.claude/skills/`.
   - **If not present:** shallow-clone `https://github.com/EL4CTEO/blender-skills.git` to a temporary directory, copy only `skills/<name>` for the 8 skills above plus `LICENSE` (as `LICENSE-blender-skills.txt`) into `.claude/skills/`, and delete the temporary clone.
2. Do **not** install them globally into `~/.claude/skills/` unless explicitly asked — keep them project-local in `comfy-model-workflows/.claude/skills/` so they don't add prompt overhead to unrelated projects.
3. Verify that all 8 `.claude/skills/<name>/SKILL.md` files exist and report back.

> **Note:** These skills target Blender 5.2/5.3 `bpy` APIs. Check the local Blender version (`blender --version`) before running generated scripts if running Blender 4.x.
