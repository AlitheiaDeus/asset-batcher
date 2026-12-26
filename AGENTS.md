# AGENTS.md

Minimal, zero-dependency local asset batching studio (`asset-batcher`).

## Entry Points
- `batcher.py` — Stdlib-only CLI (`init`, `import-prompts`, `bake`, `rebake`, `status`).
- `app.py` — Local `ThreadingHTTPServer` on `http://127.0.0.1:7860` serving `index.html` and `/api/*`.
- `index.html` — Single-file dark-mode UI (`Studio` for editing/actions, `Gallery` for read-only contact sheet).
- `config.json` — Endpoints, ComfyUI conda Python path, workflow selection, resolution, thinking toggles, and thermal pacing.

## Fast Agent Bypass (Skip P1/P2)
To inject prompts directly without spinning up LM Studio:
```powershell
python batcher.py import-prompts prompts.json
```
Accepts a JSON array of `{"id", "raw", "prompt"}` objects (or blank-line-separated prompts). Unchanged IDs stay `done`, modified IDs flip to `pending`, new entries are appended.

## Invariants
- Keep `batcher.py` and `app.py` **100% Python stdlib** (no pip/Node/React dependencies).
- `manifest.json` is the single source of truth for batch state (written atomically via `.tmp` + `os.replace`).
- `app.py` unloads and stops LM Studio (`lms unload --all`, `lms server stop`) before starting ComfyUI to protect laptop VRAM.
- `output/` and `manifest.json` are runtime artifacts—do not commit them.
- `.agents/manifest.md` is gitignored (external review digest via `build-manifest`).
