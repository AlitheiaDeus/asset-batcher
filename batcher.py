#!/usr/bin/env python3
"""asset-batcher: lean double-pipe LLM -> ComfyUI batch asset generator (stdlib only)."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

DEFAULT_CONFIG_PATH = "config.json"


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, p)


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 120) -> Any:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_download(url: str, dest: Path, timeout: int = 120) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        dest.write_bytes(resp.read())


def parse_items_file(path: str | Path) -> tuple[str, list[str]]:
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise SystemExit(f"Error: {path} is empty.")
    style_hint = lines[0]
    items: list[str] = []
    for line in lines[1:]:
        cleaned = re.sub(r"^[-*•]\s*", "", line).strip()
        if cleaned:
            items.append(cleaned)
    if not items:
        raise SystemExit(f"Error: no items found in {path} (expected bullet lines after the style line).")
    return style_hint, items


def slugify(text: str, max_len: int = 36) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:max_len].strip("_") or "item"


def llm_chat(
    cfg: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
    enable_thinking: bool = False,
    max_tokens: int | None = None,
) -> str:
    url = cfg["lm_studio_url"]
    is_native = "/api/v1/chat" in url

    if is_native:
        payload: dict[str, Any] = {
            "model": cfg.get("lm_studio_model", "local-model"),
            "system_prompt": system_prompt,
            "input": user_prompt,
            "temperature": cfg.get("temperature", 0.7),
            "reasoning": "on" if enable_thinking else "off",
        }
        if max_tokens is not None:
            payload["max_output_tokens"] = int(max_tokens)
    else:
        payload = {
            "model": cfg.get("lm_studio_model", "local-model"),
            "temperature": cfg.get("temperature", 0.7),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)

    try:
        res = http_json(url, payload=payload, timeout=cfg.get("timeout_sec", 300))
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Could not reach LM Studio at {url}.\n"
            f"Start LM Studio Local Server and load a model first.\nDetails: {e}"
        ) from e

    if is_native:
        chunks = [
            item.get("content", "")
            for item in res.get("output", [])
            if item.get("type") == "message"
        ]
        content = "".join(chunks).strip()
    else:
        content = res["choices"][0]["message"]["content"].strip()

    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    return content


def generate_style_guide(cfg: dict[str, Any], style_hint: str) -> str:
    system = (
        "You are an art director locking in a strict, reusable visual style guide for a batch of unrelated images. "
        "Output ONLY a concise, concrete style guide paragraph (5-7 sentences, no markdown headers, no bullet lists). "
        "Lock down: medium/rendering style, color palette, linework, shading/lighting, full-bleed background framing "
        "(avoid empty voids or excessive blank negative space), and what to strictly avoid "
        "(no borders, no text, no watermarks, no realistic photos). "
        "Do NOT mention specific characters or objects."
    )
    user = f"Human style vibe: {style_hint}\n\nWrite the frozen style guide."
    return llm_chat(
        cfg,
        system,
        user,
        enable_thinking=bool(cfg.get("pass1_thinking", True)),
        max_tokens=cfg.get("pass1_max_tokens", 2048),
    )


def expand_item_prompt(cfg: dict[str, Any], style_guide: str, item_text: str) -> str:
    system = (
        "You are a prompt writer for a local image generation model. "
        "You MUST strictly follow this frozen visual style guide so every asset belongs to the same pack:\n\n"
        f"{style_guide}\n\n"
        "Convert the user's short idea into ONE vivid, natural-language image prompt (2-4 sentences). "
        "Include the subject, exact clothing/props, pose/action, expression/mood, and a concrete illustrated background. "
        "Output ONLY the prompt text—no quotes, no preamble, no explanations."
    )
    user = f"Asset idea: {item_text}"
    return llm_chat(
        cfg,
        system,
        user,
        enable_thinking=bool(cfg.get("pass2_thinking", False)),
        max_tokens=cfg.get("pass2_max_tokens", 300),
    )


def run_init(
    cfg: dict[str, Any],
    style_hint: str,
    raw_items: list[str],
    progress_cb: Callable[[str], None] | None = None,
    stop_event: threading.Event | None = None,
) -> dict[str, Any]:
    log = progress_cb or print
    manifest_path = Path(cfg["manifest_file"])
    log(f"[init] Pass 1 (thinking={'ON' if cfg.get('pass1_thinking', True) else 'OFF'}): locking style guide from: {style_hint!r}")
    style_guide = generate_style_guide(cfg, style_hint)
    log(f"\n--- FROZEN STYLE GUIDE ---\n{style_guide}\n--------------------------\n")

    items = []
    for idx, raw in enumerate(raw_items, start=1):
        if stop_event and stop_event.is_set():
            log("[init] Stopped by user.")
            break
        item_id = f"{idx:03d}_{slugify(raw)}"
        log(f"[init] Pass 2 ({idx}/{len(raw_items)}): expanding {raw!r} ...")
        prompt = expand_item_prompt(cfg, style_guide, raw)
        items.append(
            {
                "id": item_id,
                "raw": raw,
                "prompt": prompt,
                "seed": random.randint(1, 2**31 - 1),
                "status": "pending",
                "output_file": None,
                "error": None,
            }
        )

    manifest = {
        "style_hint": style_hint,
        "style_guide": style_guide,
        "width": int(cfg.get("width", 576)),
        "height": int(cfg.get("height", 768)),
        "items": items,
    }
    save_json(manifest_path, manifest)
    log(f"[init] Saved {len(items)} items to {manifest_path}.")
    return manifest


def cmd_init(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    manifest_path = Path(cfg["manifest_file"])
    if manifest_path.exists() and not args.force:
        raise SystemExit(f"{manifest_path} already exists. Delete it or pass --force to regenerate.")
    style_hint, raw_items = parse_items_file(cfg["items_file"])
    run_init(cfg, style_hint, raw_items)
    print("[init] You can inspect/edit prompts in manifest.json, unload LM Studio, then run: python batcher.py bake")


def inject_workflow(
    workflow: dict[str, Any],
    prompt_text: str,
    seed: int,
    width: int,
    height: int,
    filename_prefix: str,
) -> dict[str, Any]:
    """Patch a ComfyUI API-format workflow JSON in a copy."""
    wf = json.loads(json.dumps(workflow))
    positive_patched = False

    for node in wf.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        for k, v in list(inputs.items()):
            if isinstance(v, str):
                if "{{PROMPT}}" in v:
                    inputs[k] = v.replace("{{PROMPT}}", prompt_text)
                    positive_patched = True
                if "{{PREFIX}}" in v:
                    inputs[k] = v.replace("{{PREFIX}}", filename_prefix)

    for node in wf.values():
        if not isinstance(node, dict):
            continue
        ctype = node.get("class_type", "")
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue

        if ctype in ("KSampler", "KSamplerAdvanced"):
            if "seed" in inputs:
                inputs["seed"] = seed
            if "noise_seed" in inputs:
                inputs["noise_seed"] = seed
        elif ctype == "RandomNoise" and "noise_seed" in inputs:
            inputs["noise_seed"] = seed
        elif ctype in ("EmptyLatentImage", "EmptySD3LatentImage", "EmptyFlux2LatentImage"):
            if "width" in inputs:
                inputs["width"] = width
            if "height" in inputs:
                inputs["height"] = height
        elif ctype == "SaveImage" and "filename_prefix" in inputs:
            inputs["filename_prefix"] = filename_prefix
        elif not positive_patched and ctype == "CLIPTextEncode":
            title = str(node.get("_meta", {}).get("title", "")).lower()
            if "negative" not in title and "text" in inputs and isinstance(inputs["text"], str):
                inputs["text"] = prompt_text
                positive_patched = True

    if not positive_patched:
        raise RuntimeError(
            "Could not locate a positive prompt node in workflow.json. "
            "Put '{{PROMPT}}' in the positive CLIPTextEncode text field."
        )
    return wf


def comfy_run_one(
    cfg: dict[str, Any],
    workflow_template: dict[str, Any],
    item: dict[str, Any],
    width: int,
    height: int,
) -> Path:
    base_url = cfg["comfyui_url"].rstrip("/")
    wf = inject_workflow(
        workflow_template,
        prompt_text=item["prompt"],
        seed=item["seed"],
        width=width,
        height=height,
        filename_prefix=f"asset_batcher/{item['id']}",
    )
    queued = http_json(f"{base_url}/prompt", payload={"prompt": wf}, timeout=60)
    prompt_id = queued.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"ComfyUI did not return prompt_id: {queued}")

    poll_interval = float(cfg.get("poll_interval_sec", 2.0))
    deadline = time.time() + float(cfg.get("timeout_sec", 300))
    while time.time() < deadline:
        history = http_json(f"{base_url}/history/{prompt_id}", timeout=30)
        if prompt_id in history:
            entry = history[prompt_id]
            outputs = entry.get("outputs", {})
            for node_out in outputs.values():
                images = node_out.get("images") or []
                if images:
                    img = images[0]
                    qs = urllib.parse.urlencode(
                        {
                            "filename": img["filename"],
                            "subfolder": img.get("subfolder", ""),
                            "type": img.get("type", "output"),
                        }
                    )
                    ext = Path(img["filename"]).suffix or ".png"
                    dest = Path(cfg["output_dir"]) / f"{item['id']}{ext}"
                    http_download(f"{base_url}/view?{qs}", dest, timeout=120)
                    return dest
            raise RuntimeError(f"ComfyUI finished {prompt_id} but returned no images.")
        time.sleep(poll_interval)
    raise TimeoutError(f"Timed out waiting for ComfyUI job {prompt_id}.")


def sleep_interruptible(seconds: float, stop_event: threading.Event | None = None) -> bool:
    """Sleep in small steps; return True if interrupted by stop_event."""
    end = time.time() + max(0.0, seconds)
    while time.time() < end:
        if stop_event and stop_event.is_set():
            return True
        time.sleep(min(0.5, end - time.time()))
    return False


def run_bake(
    cfg: dict[str, Any],
    only_ids: set[str] | None = None,
    progress_cb: Callable[[str], None] | None = None,
    stop_event: threading.Event | None = None,
    cooldown_cb: Callable[[int], None] | None = None,
) -> None:
    log = progress_cb or print
    manifest_path = Path(cfg["manifest_file"])
    if not manifest_path.exists():
        raise RuntimeError(f"{manifest_path} not found. Run: python batcher.py init")
    wf_path = Path(cfg["workflow_file"])
    if not wf_path.exists():
        raise RuntimeError(
            f"{wf_path} not found.\n"
            "Export a ComfyUI workflow via 'Save (API Format)' and save it as workflow.json."
        )

    manifest = load_json(manifest_path)
    workflow_template = load_json(wf_path)
    width = int(manifest.get("width", cfg.get("width", 576)))
    height = int(manifest.get("height", cfg.get("height", 768)))
    cooldown_sec = float(cfg.get("cooldown_sec", 0))
    sprint_size = int(cfg.get("sprint_size", 0))
    sprint_rest_sec = float(cfg.get("sprint_rest_sec", 0))

    targets = [
        it
        for it in manifest["items"]
        if (only_ids is None and it["status"] != "done") or (only_ids is not None and it["id"] in only_ids)
    ]
    if not targets:
        log("[bake] Nothing pending to bake.")
        return

    log(f"[bake] Queuing {len(targets)} item(s) at {width}x{height} against {cfg['comfyui_url']} ...")
    for idx, item in enumerate(targets, start=1):
        if stop_event and stop_event.is_set():
            log("[bake] Stopped by user.")
            break
        item["status"] = "baking"
        save_json(manifest_path, manifest)
        log(f"[bake] ({idx}/{len(targets)}) {item['id']} (seed={item['seed']}) ...")
        t0 = time.time()
        try:
            out_path = comfy_run_one(cfg, workflow_template, item, width, height)
            elapsed = round(time.time() - t0, 1)
            item["status"] = "done"
            item["output_file"] = str(out_path)
            item["elapsed_sec"] = elapsed
            item["error"] = None
            log(f"       -> saved {out_path} ({elapsed}s)")
        except Exception as e:
            item["status"] = "error"
            item["error"] = str(e)
            log(f"       -> ERROR: {e}")
        save_json(manifest_path, manifest)

        # Thermal pacing between items.
        if idx < len(targets):
            if sprint_size > 0 and sprint_rest_sec > 0 and idx % sprint_size == 0:
                log(f"[cool] Sprint complete ({idx} done). Resting {int(sprint_rest_sec)}s ...")
                if cooldown_cb:
                    cooldown_cb(int(sprint_rest_sec))
                if sleep_interruptible(sprint_rest_sec, stop_event):
                    log("[bake] Stopped during sprint rest.")
                    break
            elif cooldown_sec > 0:
                if cooldown_cb:
                    cooldown_cb(int(cooldown_sec))
                if sleep_interruptible(cooldown_sec, stop_event):
                    log("[bake] Stopped during cooldown.")
                    break
    if cooldown_cb:
        cooldown_cb(0)


def cmd_rebake(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    manifest_path = Path(cfg["manifest_file"])
    manifest = load_json(manifest_path)
    matched: set[str] = set()

    for query in args.ids:
        found = [it for it in manifest["items"] if it["id"] == query or it["id"].startswith(query)]
        if not found:
            print(f"[rebake] Warning: no item matching {query!r}", file=sys.stderr)
        for it in found:
            it["seed"] = random.randint(1, 2**31 - 1)
            it["status"] = "pending"
            it["error"] = None
            if args.reprompt:
                print(f"[rebake] Re-expanding prompt for {it['id']} ...")
                it["prompt"] = expand_item_prompt(cfg, manifest["style_guide"], it["raw"])
            matched.add(it["id"])

    if not matched:
        raise SystemExit("No matching items to rebake.")
    save_json(manifest_path, manifest)
    run_bake(cfg, only_ids=matched)


def cmd_import(cfg: dict[str, Any], args: argparse.Namespace) -> None:
    src = Path(args.file)
    if not src.exists():
        raise SystemExit(f"File not found: {src}")
    txt = src.read_text(encoding="utf-8").strip()
    if not txt:
        raise SystemExit(f"File is empty: {src}")
    if txt.startswith("["):
        incoming = json.loads(txt)
    else:
        incoming = [{"prompt": p.strip()} for p in re.split(r"\n\s*\n", txt) if p.strip()]

    manifest_path = Path(cfg["manifest_file"])
    if manifest_path.exists():
        manifest = load_json(manifest_path)
    else:
        manifest = {
            "style_hint": "",
            "style_guide": "",
            "width": int(cfg.get("width", 576)),
            "height": int(cfg.get("height", 768)),
            "items": [],
        }

    by_id = {it["id"]: it for it in manifest["items"]}
    unchanged = modified = added = 0
    for entry in incoming:
        if isinstance(entry, str):
            eid, eraw, eprompt = None, entry[:60], entry.strip()
        elif isinstance(entry, dict):
            eid = str(entry.get("id") or "").strip() or None
            eprompt = str(entry.get("prompt") or "").strip()
            eraw = str(entry.get("raw") or eprompt[:60]).strip()
        else:
            continue
        if not eprompt:
            continue
        if eid and eid in by_id:
            existing = by_id[eid]
            if existing.get("prompt", "").strip() == eprompt:
                unchanged += 1
            else:
                existing["prompt"] = eprompt
                if eraw:
                    existing["raw"] = eraw
                existing["status"] = "pending"
                existing["error"] = None
                modified += 1
        else:
            next_num = len(manifest["items"]) + 1
            new_id = eid or f"{next_num:03d}_{slugify(eraw or eprompt)}"
            while new_id in by_id:
                next_num += 1
                new_id = f"{next_num:03d}_{slugify(eraw or eprompt)}"
            new_item = {
                "id": new_id,
                "raw": eraw or eprompt[:60],
                "prompt": eprompt,
                "seed": random.randint(1, 2**31 - 1),
                "status": "pending",
                "output_file": None,
                "elapsed_sec": None,
                "error": None,
            }
            manifest["items"].append(new_item)
            by_id[new_id] = new_item
            added += 1

    save_json(manifest_path, manifest)
    print(f"[import] {unchanged} unchanged · {modified} modified · {added} added -> {manifest_path}")


def cmd_status(cfg: dict[str, Any], _args: argparse.Namespace) -> None:
    manifest_path = Path(cfg["manifest_file"])
    if not manifest_path.exists():
        raise SystemExit(f"{manifest_path} not found. Run: python batcher.py init")
    manifest = load_json(manifest_path)
    print(f"Style hint: {manifest['style_hint']}")
    print(f"Items ({len(manifest['items'])}):")
    for it in manifest["items"]:
        print(f"  [{it['status']:7s}] {it['id']}  seed={it['seed']}  raw={it['raw']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="asset-batcher: double-pipe LLM -> ComfyUI asset packer")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.json")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Pass 1+2 via LM Studio to create manifest.json")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing manifest.json")

    sub.add_parser("bake", help="Run pending items through ComfyUI one at a time")

    p_rebake = sub.add_parser("rebake", help="Re-roll seed (and optionally prompt) for specific items")
    p_rebake.add_argument("ids", nargs="+", help="Item IDs or prefixes (e.g. 001 005)")
    p_rebake.add_argument("--reprompt", action="store_true", help="Re-run Pass 2 LLM prompt expansion too")

    p_import = sub.add_parser("import-prompts", help="Bypass Pass 1/2 by importing a JSON array or blank-line-separated prompts")
    p_import.add_argument("file", help="Path to JSON or plain-text prompts file")

    sub.add_parser("status", help="Show manifest status")

    args = parser.parse_args()
    cfg = load_json(args.config)

    if args.cmd == "init":
        cmd_init(cfg, args)
    elif args.cmd == "bake":
        run_bake(cfg)
    elif args.cmd == "rebake":
        cmd_rebake(cfg, args)
    elif args.cmd == "import-prompts":
        cmd_import(cfg, args)
    elif args.cmd == "status":
        cmd_status(cfg, args)


if __name__ == "__main__":
    main()
