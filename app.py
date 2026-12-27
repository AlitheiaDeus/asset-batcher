#!/usr/bin/env python3
"""asset-batcher local web studio server (stdlib only)."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import random
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import batcher

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
INDEX_PATH = ROOT / "index.html"

STATE_LOCK = threading.Lock()
JOB_THREAD: threading.Thread | None = None
STOP_EVENT = threading.Event()
COMFY_PROC: subprocess.Popen[bytes] | None = None

STATUS: dict[str, Any] = {
    "busy": False,
    "task": None,
    "cooldown_remaining": 0,
    "logs": [],
}


def append_log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with STATE_LOCK:
        STATUS["logs"].append(line)
        if len(STATUS["logs"]) > 200:
            STATUS["logs"] = STATUS["logs"][-200:]
    print(line, flush=True)


def set_cooldown(sec: int) -> None:
    with STATE_LOCK:
        STATUS["cooldown_remaining"] = max(0, int(sec))


def is_url_up(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout):
            return True
    except Exception:
        return False


def run_cmd(args: list[str], cwd: Path | None = None, timeout: int = 120) -> str:
    res = subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    out = (res.stdout or "") + (res.stderr or "")
    if res.returncode != 0:
        raise RuntimeError(out.strip() or f"Command failed: {' '.join(args)}")
    return out.strip()


def list_lms_models() -> list[str]:
    try:
        out = run_cmd(["lms", "ls", "--json"], timeout=15)
        data = json.loads(out)
        models = []
        for entry in data:
            key = entry.get("modelKey") or entry.get("path") or entry.get("id")
            etype = str(entry.get("type", "")).lower()
            if key and etype != "embedding":
                models.append(key)
        return models
    except Exception:
        return []


def list_lms_vision_models() -> list[str]:
    try:
        out = run_cmd(["lms", "ls", "--json"], timeout=15)
        data = json.loads(out)
        models = []
        for entry in data:
            key = entry.get("modelKey") or entry.get("path") or entry.get("id")
            etype = str(entry.get("type", "")).lower()
            if key and etype != "embedding" and entry.get("vision") is True:
                models.append(key)
        return models
    except Exception:
        return []


def loaded_lms_models() -> list[str]:
    try:
        out = run_cmd(["lms", "ps", "--json"], timeout=15)
        data = json.loads(out)
        if not isinstance(data, list):
            return []
        return [
            str(e.get("modelKey") or e.get("identifier") or e.get("id") or "")
            for e in data
            if e.get("modelKey") or e.get("identifier") or e.get("id")
        ]
    except Exception:
        return []


def ensure_lms_model_exclusive(target_model: str) -> None:
    """Ensure LM Studio is up and unload any *other* loaded model so two LLMs never stack in laptop VRAM."""
    if not is_url_up("http://localhost:1234/v1/models"):
        append_log("[lms] Starting LM Studio server ...")
        run_cmd(["lms", "server", "start"], timeout=45)
    loaded = loaded_lms_models()
    if any(m != target_model for m in loaded):
        append_log("[lms] Unloading previous model to free VRAM ...")
        subprocess.run(["lms", "unload", "--all"], capture_output=True, timeout=20)
        loaded = []
    if target_model not in loaded:
        append_log(f"[lms] JIT loading {target_model} ...")


def stop_lms() -> None:
    try:
        append_log("[lms] Unloading models & stopping server ...")
        subprocess.run(["lms", "unload", "--all"], capture_output=True, timeout=20)
        subprocess.run(["lms", "server", "stop"], capture_output=True, timeout=20)
    except Exception as e:
        append_log(f"[lms] Stop warning: {e}")


def ensure_comfy_stopped() -> None:
    global COMFY_PROC
    if COMFY_PROC and COMFY_PROC.poll() is None:
        append_log("[comfy] Stopping ComfyUI process ...")
        COMFY_PROC.terminate()
        try:
            COMFY_PROC.wait(timeout=10)
        except subprocess.TimeoutExpired:
            COMFY_PROC.kill()
        COMFY_PROC = None


def start_comfy(cfg: dict[str, Any]) -> None:
    global COMFY_PROC
    comfy_url = cfg["comfyui_url"].rstrip("/")
    if is_url_up(f"{comfy_url}/system_stats"):
        append_log("[comfy] Already running.")
        return
    # Always free VRAM from LM Studio before starting ComfyUI.
    stop_lms()
    comfy_dir = Path(cfg.get("comfyui_dir", ""))
    comfy_py = Path(cfg.get("comfyui_python", "python"))
    if not comfy_dir.exists():
        raise RuntimeError(f"ComfyUI directory not found: {comfy_dir}")
    append_log(f"[comfy] Starting {comfy_py.name} main.py ...")
    COMFY_PROC = subprocess.Popen(
        [str(comfy_py), "main.py"],
        cwd=str(comfy_dir),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(60):
        if is_url_up(f"{comfy_url}/system_stats", timeout=1.0):
            append_log("[comfy] Server is UP.")
            return
        time.sleep(1.0)
    raise RuntimeError("Timed out waiting for ComfyUI to come up on :8188.")


def start_bg(task_name: str, fn) -> bool:
    global JOB_THREAD
    with STATE_LOCK:
        if STATUS["busy"]:
            return False
        STATUS["busy"] = True
        STATUS["task"] = task_name
        STATUS["cooldown_remaining"] = 0
        STOP_EVENT.clear()

    def wrapper() -> None:
        try:
            fn()
        except Exception as e:
            append_log(f"[error] {task_name}: {e}")
        finally:
            with STATE_LOCK:
                STATUS["busy"] = False
                STATUS["task"] = None
                STATUS["cooldown_remaining"] = 0

    JOB_THREAD = threading.Thread(target=wrapper, daemon=True)
    JOB_THREAD.start()
    return True


def load_cfg() -> dict[str, Any]:
    return batcher.load_json(CONFIG_PATH)


def refs_dir(cfg: dict[str, Any]) -> Path:
    return (ROOT / cfg.get("refs_dir", "refs")).resolve()


def active_workflow_has_ref(cfg: dict[str, Any]) -> bool:
    for key in ("workflow_ref_file", "workflow_file"):
        name = str(cfg.get(key) or "").strip()
        if not name:
            continue
        p = ROOT / name
        if p.is_file():
            try:
                if batcher.workflow_has_placeholder(batcher.load_json(p), "{{REF_IMAGE}}"):
                    return True
            except Exception:
                pass
    return False


def empty_manifest(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "style_hint": "",
        "style_guide": "",
        "ref_image": None,
        "ref_note": "",
        "ref_mode": "Character",
        "width": int(cfg.get("width", 576)),
        "height": int(cfg.get("height", 768)),
        "items": [],
    }


def load_manifest(cfg: dict[str, Any]) -> dict[str, Any] | None:
    p = ROOT / cfg["manifest_file"]
    if p.exists():
        m = batcher.load_json(p)
        dirty = False
        for it in m.get("items", []):
            if it.get("status") == "done" and it.get("output_file"):
                if not (ROOT / it["output_file"]).exists():
                    it["status"] = "pending"
                    it["output_file"] = None
                    it["elapsed_sec"] = None
                    dirty = True
        if dirty:
            batcher.save_json(p, m)
        return m
    return None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # quiet access logs
        return

    def send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def read_body_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/":
            raw = INDEX_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/state":
            cfg = load_cfg()
            manifest = load_manifest(cfg)
            comfy_url = cfg["comfyui_url"].rstrip("/")
            with STATE_LOCK:
                st = {
                    "busy": STATUS["busy"],
                    "task": STATUS["task"],
                    "cooldown_remaining": STATUS["cooldown_remaining"],
                    "logs": list(STATUS["logs"][-40:]),
                }
            self.send_json(
                {
                    "config": cfg,
                    "manifest": manifest,
                    "status": st,
                    "workflow_has_ref": active_workflow_has_ref(cfg),
                    "servers": {
                        "lms": is_url_up("http://localhost:1234/v1/models", timeout=0.6),
                        "comfy": is_url_up(f"{comfy_url}/system_stats", timeout=0.6),
                    },
                }
            )
            return

        if path.startswith("/output/"):
            rel = urllib.parse.unquote(path[len("/output/") :])
            target = (ROOT / "output" / Path(rel).name).resolve()
            out_dir = (ROOT / "output").resolve()
            if not str(target).startswith(str(out_dir)) or not target.is_file():
                self.send_error(404)
                return
            mime, _ = mimetypes.guess_type(str(target))
            raw = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime or "image/png")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path.startswith("/refs/"):
            rel = urllib.parse.unquote(path[len("/refs/") :])
            rdir = refs_dir(load_cfg())
            target = (rdir / Path(rel).name).resolve()
            if not str(target).startswith(str(rdir)) or not target.is_file():
                self.send_error(404)
                return
            mime, _ = mimetypes.guess_type(str(target))
            raw = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime or "image/png")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_error(404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        body = self.read_body_json()
        cfg = load_cfg()

        if path == "/api/config":
            for k in (
                "lm_studio_model",
                "vision_model",
                "workflow_ref_file",
                "width",
                "height",
                "pass1_thinking",
                "pass2_thinking",
                "pass1_max_tokens",
                "pass2_max_tokens",
                "cooldown_sec",
                "sprint_size",
                "sprint_rest_sec",
                "temperature",
            ):
                if k in body:
                    cfg[k] = body[k]
            batcher.save_json(CONFIG_PATH, cfg)
            self.send_json({"ok": True, "config": cfg})
            return

        if path == "/api/lms/start":
            def job() -> None:
                append_log("[lms] Starting server ...")
                run_cmd(["lms", "server", "start"], timeout=45)
                models = list_lms_models()
                append_log(f"[lms] Server UP. Found {len(models)} LLM(s).")
            started = start_bg("lms-start", job)
            self.send_json({"ok": started, "models": list_lms_models() if is_url_up("http://localhost:1234/v1/models") else []})
            return

        if path == "/api/lms/models":
            self.send_json({"ok": True, "models": list_lms_models(), "vision_models": list_lms_vision_models()})
            return

        if path == "/api/lms/stop":
            stop_lms()
            self.send_json({"ok": True})
            return

        if path == "/api/comfy/start":
            started = start_bg("comfy-start", lambda: start_comfy(load_cfg()))
            self.send_json({"ok": started})
            return

        if path == "/api/comfy/stop":
            ensure_comfy_stopped()
            self.send_json({"ok": True})
            return

        if path == "/api/init":
            style_hint = str(body.get("style_hint", "")).strip()
            raw_text = str(body.get("items_text", "")).strip()
            raw_items = [ln.lstrip("-*• ").strip() for ln in raw_text.splitlines() if ln.strip()]
            if not style_hint or not raw_items:
                self.send_json({"ok": False, "error": "Style vibe and at least one item are required."}, 400)
                return
            for k in ("lm_studio_model", "width", "height", "pass1_thinking", "pass2_thinking"):
                if k in body:
                    cfg[k] = body[k]
            batcher.save_json(CONFIG_PATH, cfg)

            def job() -> None:
                model = cfg.get("lm_studio_model")
                if model:
                    ensure_lms_model_exclusive(model)
                    if model not in loaded_lms_models():
                        append_log(f"[lms] Loading {model} ...")
                        run_cmd(["lms", "load", model, "--yes"], timeout=120)
                elif not is_url_up("http://localhost:1234/v1/models"):
                    append_log("[lms] Starting LM Studio server ...")
                    run_cmd(["lms", "server", "start"], timeout=45)
                batcher.run_init(cfg, style_hint, raw_items, progress_cb=append_log, stop_event=STOP_EVENT)

            started = start_bg("init", job)
            self.send_json({"ok": started})
            return

        if path == "/api/ref/upload":
            filename = str(body.get("filename") or "").strip()
            data_str = str(body.get("data") or "").strip()
            if not filename or not data_str:
                self.send_json({"ok": False, "error": "Missing filename or image data."}, 400)
                return
            safe_name = Path(filename).name
            ext = Path(safe_name).suffix.lower()
            if ext not in (".png", ".jpg", ".jpeg", ".webp"):
                self.send_json({"ok": False, "error": "Unsupported image type (use PNG, JPG, or WEBP)."}, 400)
                return
            if "," in data_str and data_str.startswith("data:"):
                data_str = data_str.split(",", 1)[1]
            try:
                raw_bytes = base64.b64decode(data_str, validate=True)
            except Exception:
                self.send_json({"ok": False, "error": "Invalid base64 image payload."}, 400)
                return
            if len(raw_bytes) > 20 * 1024 * 1024:
                self.send_json({"ok": False, "error": "Reference image exceeds 20 MB limit."}, 400)
                return
            rdir = refs_dir(cfg)
            rdir.mkdir(parents=True, exist_ok=True)
            (rdir / safe_name).write_bytes(raw_bytes)
            manifest = load_manifest(cfg) or empty_manifest(cfg)
            manifest["ref_image"] = safe_name
            if "ref_note" in body:
                manifest["ref_note"] = str(body["ref_note"])
            batcher.save_json(ROOT / cfg["manifest_file"], manifest)
            append_log(f"[ref] Saved global reference: {safe_name}")
            self.send_json({"ok": True, "ref_image": safe_name})
            return

        if path == "/api/ref/clear":
            manifest = load_manifest(cfg)
            if manifest:
                manifest["ref_image"] = None
                if body.get("clear_note"):
                    manifest["ref_note"] = ""
                batcher.save_json(ROOT / cfg["manifest_file"], manifest)
                append_log("[ref] Cleared global reference.")
            self.send_json({"ok": True})
            return

        if path == "/api/ref/describe":
            manifest = load_manifest(cfg)
            ref_image = manifest.get("ref_image") if manifest else None
            if not ref_image:
                self.send_json({"ok": False, "error": "No global reference image uploaded."}, 400)
                return
            ref_path = refs_dir(cfg) / Path(ref_image).name
            if not ref_path.is_file():
                self.send_json({"ok": False, "error": f"Reference file missing: {ref_path.name}"}, 404)
                return
            vmodel = str(body.get("model") or cfg.get("vision_model") or "").strip()
            if not vmodel:
                vmodels = list_lms_vision_models()
                vmodel = vmodels[0] if vmodels else str(cfg.get("lm_studio_model") or "")
            if not vmodel:
                self.send_json({"ok": False, "error": "No vision model selected or found in LM Studio."}, 400)
                return
            cfg["vision_model"] = vmodel
            batcher.save_json(CONFIG_PATH, cfg)
            ref_mode = str(body.get("ref_mode") or manifest.get("ref_mode") or "Character")
            user_hint = str(body.get("ref_note") if "ref_note" in body else manifest.get("ref_note") or "").strip()

            def job() -> None:
                ensure_lms_model_exclusive(vmodel)
                append_log(f"[ref] Describing {ref_path.name} ({ref_mode}) with {vmodel} ...")
                desc = batcher.describe_ref_image(
                    load_cfg(), ref_path, ref_mode=ref_mode, model_override=vmodel, user_hint=user_hint
                )
                if not desc:
                    raise RuntimeError(f"{vmodel} returned an empty description.")
                m = load_manifest(load_cfg()) or empty_manifest(load_cfg())
                m["ref_note"] = desc
                batcher.save_json(ROOT / cfg["manifest_file"], m)
                append_log(f"[ref] Updated ref_note ({len(desc)} chars).")

            started = start_bg("describe-ref", job)
            self.send_json({"ok": started, "model": vmodel})
            return

        if path == "/api/item/update":
            manifest = load_manifest(cfg)
            if not manifest:
                if "ref_note" in body or "style_guide" in body or "ref_mode" in body:
                    manifest = empty_manifest(cfg)
                else:
                    self.send_json({"ok": False, "error": "No manifest.json"}, 404)
                    return
            if "style_guide" in body:
                manifest["style_guide"] = str(body["style_guide"])
            if "ref_note" in body:
                manifest["ref_note"] = str(body["ref_note"])
            if "ref_mode" in body:
                rm = str(body["ref_mode"]).strip()
                if rm in ("Character", "Style", "Character & Style"):
                    manifest["ref_mode"] = rm
            item_id = body.get("id")
            if item_id:
                for it in manifest["items"]:
                    if it["id"] == item_id:
                        if "raw" in body:
                            it["raw"] = str(body["raw"])
                        if "prompt" in body:
                            it["prompt"] = str(body["prompt"])
                        break
            batcher.save_json(ROOT / cfg["manifest_file"], manifest)
            self.send_json({"ok": True})
            return

        if path == "/api/item/add":
            manifest = load_manifest(cfg)
            if not manifest:
                manifest = {
                    "style_hint": "",
                    "style_guide": "",
                    "width": int(cfg.get("width", 576)),
                    "height": int(cfg.get("height", 768)),
                    "items": [],
                }
            raw_text = str(body.get("raw", "new asset")).strip() or "new asset"
            next_num = len(manifest["items"]) + 1
            item_id = f"{next_num:03d}_{batcher.slugify(raw_text)}"
            existing_ids = {it["id"] for it in manifest["items"]}
            while item_id in existing_ids:
                next_num += 1
                item_id = f"{next_num:03d}_{batcher.slugify(raw_text)}"
            new_item = {
                "id": item_id,
                "raw": raw_text,
                "prompt": str(body.get("prompt", "")).strip(),
                "seed": random.randint(1, 2**31 - 1),
                "status": "pending",
                "output_file": None,
                "elapsed_sec": None,
                "error": None,
            }
            manifest["items"].append(new_item)
            batcher.save_json(ROOT / cfg["manifest_file"], manifest)
            append_log(f"[item] Added {item_id}")
            self.send_json({"ok": True, "item": new_item})
            return

        if path == "/api/item/delete":
            item_id = body.get("id")
            manifest = load_manifest(cfg)
            if not manifest or not item_id:
                self.send_json({"ok": False, "error": "Missing manifest or item id"}, 400)
                return
            manifest["items"] = [it for it in manifest["items"] if it["id"] != item_id]
            batcher.save_json(ROOT / cfg["manifest_file"], manifest)
            append_log(f"[item] Removed {item_id}")
            self.send_json({"ok": True})
            return

        if path == "/api/prompts/import":
            incoming = body.get("items") or []
            if not isinstance(incoming, list):
                self.send_json({"ok": False, "error": "Expected a list of items."}, 400)
                return
            manifest = load_manifest(cfg)
            if not manifest:
                manifest = {
                    "style_hint": "",
                    "style_guide": "",
                    "width": int(cfg.get("width", 576)),
                    "height": int(cfg.get("height", 768)),
                    "items": [],
                }
            by_id = {it["id"]: it for it in manifest["items"]}
            unchanged = 0
            modified = 0
            added = 0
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
                    new_id = eid or f"{next_num:03d}_{batcher.slugify(eraw or eprompt)}"
                    while new_id in by_id:
                        next_num += 1
                        new_id = f"{next_num:03d}_{batcher.slugify(eraw or eprompt)}"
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
            batcher.save_json(ROOT / cfg["manifest_file"], manifest)
            append_log(f"[import] {unchanged} unchanged, {modified} modified, {added} added.")
            self.send_json({"ok": True, "unchanged": unchanged, "modified": modified, "added": added})
            return

        if path == "/api/item/reprompt":
            item_id = body.get("id")
            manifest = load_manifest(cfg)
            if not manifest or not item_id:
                self.send_json({"ok": False, "error": "Missing manifest or item id"}, 400)
                return

            def job() -> None:
                m = load_manifest(cfg)
                for it in m["items"]:
                    if it["id"] == item_id:
                        model = cfg.get("lm_studio_model")
                        if model:
                            ensure_lms_model_exclusive(model)
                        append_log(f"[reprompt] Rewriting {item_id} (thinking={'ON' if cfg.get('pass2_thinking') else 'OFF'}) ...")
                        it["prompt"] = batcher.expand_item_prompt(
                            cfg,
                            m["style_guide"],
                            it["raw"],
                            ref_note=str(m.get("ref_note") or ""),
                            ref_mode=str(m.get("ref_mode") or "Character"),
                            has_ref=bool(m.get("ref_image")),
                        )
                        it["status"] = "pending"
                        batcher.save_json(ROOT / cfg["manifest_file"], m)
                        append_log(f"[reprompt] Updated {item_id}.")
                        return

            started = start_bg("reprompt", job)
            self.send_json({"ok": started})
            return

        if path == "/api/bake":
            only_ids = set(body["ids"]) if body.get("ids") else None

            def job() -> None:
                start_comfy(load_cfg())
                batcher.run_bake(
                    load_cfg(),
                    only_ids=only_ids,
                    progress_cb=append_log,
                    stop_event=STOP_EVENT,
                    cooldown_cb=set_cooldown,
                )

            started = start_bg("bake", job)
            self.send_json({"ok": started})
            return

        if path == "/api/rebake":
            ids = body.get("ids") or []
            reprompt = bool(body.get("reprompt", False))
            if not ids:
                self.send_json({"ok": False, "error": "No item ids provided."}, 400)
                return

            def job() -> None:
                m = load_manifest(cfg)
                if not m:
                    raise RuntimeError("No manifest.json")
                target_set = set()
                for q in ids:
                    for it in m["items"]:
                        if it["id"] == q or it["id"].startswith(q):
                            it["seed"] = random.randint(1, 2**31 - 1)
                            it["status"] = "pending"
                            it["error"] = None
                            if reprompt:
                                model = cfg.get("lm_studio_model")
                                if model:
                                    ensure_lms_model_exclusive(model)
                                append_log(f"[rebake] Rewriting prompt for {it['id']} ...")
                                it["prompt"] = batcher.expand_item_prompt(
                                    cfg,
                                    m["style_guide"],
                                    it["raw"],
                                    ref_note=str(m.get("ref_note") or ""),
                                    ref_mode=str(m.get("ref_mode") or "Character"),
                                    has_ref=bool(m.get("ref_image")),
                                )
                            target_set.add(it["id"])
                batcher.save_json(ROOT / cfg["manifest_file"], m)
                if target_set:
                    start_comfy(load_cfg())
                    batcher.run_bake(
                        load_cfg(),
                        only_ids=target_set,
                        progress_cb=append_log,
                        stop_event=STOP_EVENT,
                        cooldown_cb=set_cooldown,
                    )

            started = start_bg("rebake", job)
            self.send_json({"ok": started})
            return

        if path == "/api/stop":
            STOP_EVENT.set()
            append_log("[stop] Stop requested — finishing current item then pausing.")
            self.send_json({"ok": True})
            return

        self.send_error(404)


def main() -> None:
    os.chdir(ROOT)
    port = 7860
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"asset-batcher studio running at http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ensure_comfy_stopped()


if __name__ == "__main__":
    main()
