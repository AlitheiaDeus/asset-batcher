# asset-batcher

Zero-dependency Python CLI and local web studio for turning a vague style vibe and item list into a cohesive, styled batch of raster assets (tarot/oracle decks, inventory icons, character cards, creatures).

Borrows **LM Studio** (for optional double-pipe prompt writing) and **ComfyUI** (for sequential image baking) over local HTTP—no embedded ML dependencies or plugins required.

## Quick Start (Web Studio)

```powershell
python app.py
```

Open **`http://127.0.0.1:7860/`**:
- **Studio tab:** Edit **Style Vibe** & **Item Ideas**, click **Write Prompts** (Pass 1 style guide → Pass 2 per-item prompts), edit/add/delete/import prompts inline, click **Bake Pending** (auto-unloads LM Studio and launches ComfyUI with thermal cooldowns), and **Rebake Selected** as needed.
- **Gallery tab:** Clean visual contact sheet of generated images (click any card to inspect, copy PNG, or rebake).

## Quick Start (CLI)

```powershell
# 1. Generate frozen style guide + expanded prompts via LM Studio
python batcher.py init

# 2. Or bypass LM Studio completely (agent / external LLM handoff)
python batcher.py import-prompts prompts.json

# 3. Bake all pending items sequentially via ComfyUI
python batcher.py bake

# 4. Rebake specific items with fresh seeds (add --reprompt to rewrite via LLM)
python batcher.py rebake 002 005

# 5. Check current manifest status
python batcher.py status
```

`import-prompts` accepts either a JSON array of `{"id", "raw", "prompt"}` objects or plain prompts separated by blank lines. Matching unchanged IDs are skipped (preserving `done` images); changed IDs flip to `pending`; new entries are appended.

## Files
- `batcher.py` — Core stdlib CLI & pipeline engine (`init`, `import-prompts`, `bake`, `rebake`, `status`).
- `app.py` — Local `ThreadingHTTPServer` (`127.0.0.1:7860`) wrapping `batcher.py`, `lms`, and ComfyUI.
- `index.html` — Single-file dark-mode studio UI (`Studio` | `Gallery` tabs).
- `config.json` — Endpoints, ComfyUI paths, resolution (`576x768`), thinking toggles, and thermal pacing (`cooldown_sec`, `sprint_size`, `sprint_rest_sec`).
- `workflow.json` / `workflow_moss.json` — ComfyUI API-format workflows (Flux2-Klein and MOSS-Image `int8_convrot`).
- `manifest.json` — Runtime state for the current batch (gitignored / untracked).
- `output/` — Generated PNG assets (untracked).
