#!/usr/bin/env python3
"""asset-batcher: lean double-pipe LLM -> ComfyUI batch asset generator (stdlib only)."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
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


def workflow_has_placeholder(workflow_template: dict[str, Any], placeholder: str) -> bool:
    for node in workflow_template.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        for v in inputs.values():
            if isinstance(v, str) and placeholder in v:
                return True
    return False


def comfy_upload_image(base_url: str, image_path: Path, timeout: int = 60) -> str:
    """Upload a local image to ComfyUI via HTTP POST /upload/image (stdlib multipart)."""
    boundary = f"----assetbatcher{uuid.uuid4().hex}"
    filename = image_path.name
    mime, _ = mimetypes.guess_type(filename)
    content_type = mime or "application/octet-stream"
    file_bytes = image_path.read_bytes()

    parts = [
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\n'
        f"true\r\n".encode("utf-8"),
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"),
        file_bytes,
        f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ]
    body = b"".join(parts)
    url = f"{base_url.rstrip('/')}/upload/image"
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    name = res.get("name") or filename
    subfolder = str(res.get("subfolder") or "").strip("/\\")
    return f"{subfolder}/{name}" if subfolder else name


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


def describe_ref_image(
    cfg: dict[str, Any],
    image_path: Path,
    ref_mode: str = "Character",
    model_override: str | None = None,
    user_hint: str = "",
) -> str:
    """Use an LM Studio vision model (native /api/v1/chat, reasoning off) to caption a reference image."""
    url = cfg["lm_studio_url"]
    if "/api/v1/chat" not in url:
        # Derive native LM Studio endpoint from base URL if configured with /v1/chat/completions
        parsed = urllib.parse.urlparse(url)
        url = f"{parsed.scheme}://{parsed.netloc}/api/v1/chat"

    prompts = {
        "Character": (
            "Describe only the person's physical appearance, hair, glasses/accessories, and outfit "
            "in one concise paragraph for an image generator prompt. Do not describe the background. No preamble."
        ),
        "Style": (
            "Describe only the art style, medium, brushwork/linework, texture, color palette, and lighting "
            "in one concise paragraph for an image generator prompt. Do not describe the specific subject or scene. No preamble."
        ),
        "Character & Style": (
            "Describe both the person's physical appearance/hair/accessories/outfit and the art style/medium/palette/lighting "
            "in one concise paragraph for an image generator prompt. No preamble."
        ),
    }
    mode = ref_mode if ref_mode in prompts else "Character"
    prompt_text = prompts[mode]
    hint = (user_hint or "").strip()
    if hint:
        prompt_text = (
            f"The user gave this specific focus instruction: \"{hint}\"\n"
            f"Follow it strictly and describe ONLY the requested aspects visible in the image "
            f"(omit anything they excluded or didn't ask for, such as background or outfit if not requested). "
            f"Write one concise paragraph for an image generator prompt. No preamble."
        )
    mime, _ = mimetypes.guess_type(str(image_path))
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "model": model_override or cfg.get("vision_model") or cfg.get("lm_studio_model", "local-model"),
        "reasoning": "off",
        "temperature": 0.2,
        "max_output_tokens": 250,
        "input": [
            {"type": "text", "content": prompt_text},
            {"type": "image", "data_url": f"data:{mime or 'image/png'};base64,{b64}"},
        ],
    }
    try:
        res = http_json(url, payload=payload, timeout=cfg.get("timeout_sec", 300))
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"Could not reach LM Studio at {url}.\n"
            f"Start LM Studio Local Server first.\nDetails: {e}"
        ) from e

    chunks = [
        item.get("content", "")
        for item in res.get("output", [])
        if item.get("type") == "message"
    ]
    content = "".join(chunks).strip()
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    return content


def _ref_guidance(stage: str, has_ref: bool, ref_mode: str, ref_note: str) -> str:
    note = (ref_note or "").strip()
    if not has_ref and not note:
        return ""
    mode = ref_mode if ref_mode in ("Character", "Style", "Character & Style") else "Character"
    if stage == "p1":
        rules = {
            "Character": (
                "A character reference image (not visible to you) supplies the subject's face and identity during rendering. "
                "Define only the visual rendering style, palette, lighting, and framing—do not prescribe facial features, hair, or body traits."
            ),
            "Style": (
                "A style reference image (not visible to you) supplies the medium, brushwork, texture, and palette during rendering. "
                "Defer those visual traits to the reference image instead of inventing conflicting linework, mediums, or palettes; "
                "keep the guide focused on full-bleed framing, lighting coherence, and clean composition."
            ),
            "Character & Style": (
                "A reference image (not visible to you) supplies both the character's identity and the visual rendering style during rendering. "
                "Do not prescribe facial features or conflicting rendering rules; focus on full-bleed framing, atmosphere, and composition consistency."
            ),
        }
    else:
        rules = {
            "Character": (
                "A character reference image (not visible to you) supplies the subject's face and identity during rendering. "
                "Describe the pose, action, expression, outfit, lighting, camera framing, and concrete background—do not invent or describe "
                "facial features, hair color, or eye color unless the asset idea explicitly asks to change them."
            ),
            "Style": (
                "A style reference image (not visible to you) supplies the medium, brushwork, texture, and palette during rendering. "
                "Focus vividly on the subject, clothing/props, pose, action, mood, and setting—do not contradict the reference's style."
            ),
            "Character & Style": (
                "A reference image (not visible to you) supplies both the character's identity and the visual style during rendering. "
                "Focus on the pose, action, expression, outfit changes, lighting, and background—do not invent facial features or override the visual style."
            ),
        }
    block = f"\n\nReference mode ({mode}): {rules[mode]}"
    if note:
        block += (
            f"\nReference note (describes the reference image itself, NOT the target scene's camera framing or composition): {note}"
        )
    return block


def generate_style_guide(
    cfg: dict[str, Any],
    style_hint: str,
    ref_note: str = "",
    ref_mode: str = "Character",
    has_ref: bool = False,
) -> str:
    system = (
        "You are an art director writing a reusable visual style guide for a batch of images. "
        "Output ONLY one concise, concrete paragraph (4-6 sentences, no markdown headers, no bullet lists, no meta-commentary). "
        "Cover: medium/rendering approach, color palette, linework/texture, lighting, full-bleed framing "
        "(no empty voids or borders), and avoid text or watermarks. "
        "Write only positive aesthetic direction for the whole pack."
        + _ref_guidance("p1", has_ref, ref_mode, ref_note)
    )
    user = f"Style vibe: {style_hint}\n\nWrite the style guide."
    return llm_chat(
        cfg,
        system,
        user,
        enable_thinking=bool(cfg.get("pass1_thinking", True)),
        max_tokens=cfg.get("pass1_max_tokens", 2048),
    )


def expand_item_prompt(
    cfg: dict[str, Any],
    style_guide: str,
    item_text: str,
    ref_note: str = "",
    ref_mode: str = "Character",
    has_ref: bool = False,
) -> str:
    system = (
        "You are a prompt writer for a local image generation model. "
        "Follow this pack's style guide:\n\n"
        f"{style_guide}\n\n"
        "Turn the user's short idea into ONE vivid, natural-language image prompt (2-4 sentences). "
        "Include the subject, clothing/props, pose/action, expression/mood, lighting, and a concrete background. "
        "Output ONLY the prompt text—no quotes, no preamble, no explanations."
        + _ref_guidance("p2", has_ref, ref_mode, ref_note)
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
    existing_ref_image = None
    existing_ref_note = ""
    existing_ref_mode = "Character"
    if manifest_path.exists():
        try:
            prev = load_json(manifest_path)
            existing_ref_image = prev.get("ref_image")
            existing_ref_note = str(prev.get("ref_note") or "")
            existing_ref_mode = str(prev.get("ref_mode") or "Character")
        except Exception:
            pass
    has_ref = bool(existing_ref_image)
    log(f"[init] Pass 1 (thinking={'ON' if cfg.get('pass1_thinking', True) else 'OFF'}): locking style guide from: {style_hint!r}")
    style_guide = generate_style_guide(
        cfg, style_hint, ref_note=existing_ref_note, ref_mode=existing_ref_mode, has_ref=has_ref
    )
    log(f"\n--- FROZEN STYLE GUIDE ---\n{style_guide}\n--------------------------\n")

    items = []
    for idx, raw in enumerate(raw_items, start=1):
        if stop_event and stop_event.is_set():
            log("[init] Stopped by user.")
            break
        item_id = f"{idx:03d}_{slugify(raw)}"
        log(f"[init] Pass 2 ({idx}/{len(raw_items)}): expanding {raw!r} ...")
        prompt = expand_item_prompt(
            cfg, style_guide, raw, ref_note=existing_ref_note, ref_mode=existing_ref_mode, has_ref=has_ref
        )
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
        "ref_image": existing_ref_image,
        "ref_note": existing_ref_note,
        "ref_mode": existing_ref_mode,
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
    comfy_ref_name: str | None = None,
    ref_mode: str = "Character",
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
                if "{{PREFIX}}" in inputs[k]:
                    inputs[k] = inputs[k].replace("{{PREFIX}}", filename_prefix)
                if "{{REF_MODE}}" in inputs[k]:
                    inputs[k] = inputs[k].replace("{{REF_MODE}}", ref_mode or "Character")
                if "{{REF_IMAGE}}" in inputs[k]:
                    if not comfy_ref_name:
                        raise RuntimeError(
                            "Active workflow requires '{{REF_IMAGE}}', but no global reference image is uploaded. "
                            "Upload a reference image in Studio or switch to a non-ref workflow."
                        )
                    inputs[k] = inputs[k].replace("{{REF_IMAGE}}", comfy_ref_name)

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
    comfy_ref_name: str | None = None,
    ref_mode: str = "Character",
) -> Path:
    base_url = cfg["comfyui_url"].rstrip("/")
    wf = inject_workflow(
        workflow_template,
        prompt_text=item["prompt"],
        seed=item["seed"],
        width=width,
        height=height,
        filename_prefix=f"asset_batcher/{item['id']}",
        comfy_ref_name=comfy_ref_name,
        ref_mode=ref_mode,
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
    ref_image = manifest.get("ref_image")
    wf_ref_setting = str(cfg.get("workflow_ref_file") or "").strip()
    if ref_image and wf_ref_setting:
        wf_path = Path(wf_ref_setting)
        if not wf_path.exists():
            raise RuntimeError(f"Configured workflow_ref_file not found: {wf_path}")
    else:
        wf_path = Path(cfg["workflow_file"])
        if not wf_path.exists():
            raise RuntimeError(
                f"{wf_path} not found.\n"
                "Export a ComfyUI workflow via 'Save (API Format)' and save it as workflow.json."
            )

    workflow_template = load_json(wf_path)
    needs_ref = workflow_has_placeholder(workflow_template, "{{REF_IMAGE}}")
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

    ref_mode = str(manifest.get("ref_mode") or "Character")
    comfy_ref_name: str | None = None
    if ref_image:
        if needs_ref:
            ref_path = Path(cfg.get("refs_dir", "refs")) / Path(ref_image).name
            if not ref_path.is_file():
                raise RuntimeError(f"Reference image not found on disk: {ref_path}")
            comfy_ref_name = comfy_upload_image(cfg["comfyui_url"], ref_path)
            log(f"[bake] Uploaded reference image -> {comfy_ref_name}")
        else:
            log(f"[bake] Note: ref_image is set, but {wf_path.name} has no {{{{REF_IMAGE}}}} node — baking without image conditioning.")
    elif needs_ref:
        raise RuntimeError(
            f"Workflow {wf_path.name} requires '{{{{REF_IMAGE}}}}', but no global reference image is uploaded."
        )

    log(f"[bake] Queuing {len(targets)} item(s) at {width}x{height} using {wf_path.name} against {cfg['comfyui_url']} ...")
    for idx, item in enumerate(targets, start=1):
        if stop_event and stop_event.is_set():
            log("[bake] Stopped by user.")
            break
        item["status"] = "baking"
        save_json(manifest_path, manifest)
        log(f"[bake] ({idx}/{len(targets)}) {item['id']} (seed={item['seed']}) ...")
        t0 = time.time()
        try:
            out_path = comfy_run_one(
                cfg, workflow_template, item, width, height, comfy_ref_name=comfy_ref_name, ref_mode=ref_mode
            )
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
                it["prompt"] = expand_item_prompt(
                    cfg,
                    manifest["style_guide"],
                    it["raw"],
                    ref_note=str(manifest.get("ref_note") or ""),
                    ref_mode=str(manifest.get("ref_mode") or "Character"),
                    has_ref=bool(manifest.get("ref_image")),
                )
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
