"""Dynamic ComfyUI YAML+JSON template loader, Crop&Stitch runner, and async job executor."""

from __future__ import annotations

import copy
import io
import json
import time
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from .db import InspectorDB, to_posix_rel

DEFAULT_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def list_templates(templates_dir: Path | None = None) -> list[dict[str, Any]]:
    """Discover all *.yaml workflow templates in templates_dir."""
    tdir = templates_dir or DEFAULT_TEMPLATES_DIR
    if not tdir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for yp in sorted(tdir.glob("*.yaml")):
        with yp.open("r", encoding="utf-8") as f:
            meta = yaml.safe_load(f) or {}
        api_rel = meta.get("api_json")
        if not api_rel or not (tdir / api_rel).is_file():
            continue
        meta.setdefault("name", yp.stem)
        meta.setdefault("label", meta["name"])
        meta["yaml_path"] = str(yp)
        meta["api_json_path"] = str(tdir / api_rel)
        out.append(meta)
    return out


def get_template(name: str, templates_dir: Path | None = None) -> dict[str, Any]:
    for tpl in list_templates(templates_dir):
        if tpl["name"] == name:
            with Path(tpl["api_json_path"]).open("r", encoding="utf-8") as f:
                tpl["workflow"] = json.load(f)
            return tpl
    raise KeyError(f"Workflow template not found: {name}")


def _build_headers(auth_token: str = "", extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = dict(extra or {})
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}" if not auth_token.startswith(("Bearer ", "Basic ")) else auth_token
    return headers


def check_comfy_models(comfy_url: str, auth_token: str = "", timeout: float = 5.0) -> dict[str, Any]:
    """Query local or remote ComfyUI server for available Checkpoints and LoRAs."""
    base = comfy_url.rstrip("/")
    headers = _build_headers(auth_token)
    try:
        req_ckpt = urllib.request.Request(f"{base}/object_info/CheckpointLoaderSimple", headers=headers)
        with urllib.request.urlopen(req_ckpt, timeout=timeout) as resp:
            ckpt_info = json.loads(resp.read().decode("utf-8"))
        req_lora = urllib.request.Request(f"{base}/object_info/LoraLoader", headers=headers)
        with urllib.request.urlopen(req_lora, timeout=timeout) as resp2:
            lora_info = json.loads(resp2.read().decode("utf-8"))

        ckpts = ckpt_info.get("CheckpointLoaderSimple", {}).get("input", {}).get("required", {}).get("ckpt_name", [[]])[0]
        loras = lora_info.get("LoraLoader", {}).get("input", {}).get("required", {}).get("lora_name", [[]])[0]
        return {"connected": True, "comfy_url": base, "ckpts": list(ckpts), "loras": list(loras), "error": ""}
    except Exception as exc:
        return {"connected": False, "comfy_url": base, "ckpts": [], "loras": [], "error": str(exc)}


def _upload_pil_to_comfy(img: Image.Image, filename: str, comfy_url: str, auth_token: str = "") -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    boundary = f"----InspectorBoundary{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8") + img_bytes + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue'
        f"\r\n--{boundary}--\r\n"
    ).encode("utf-8")

    headers = _build_headers(auth_token, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    req = urllib.request.Request(f"{comfy_url.rstrip('/')}/upload/image", data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return str(res.get("name", filename))


def _execute_comfy_prompt(
    prompt_dict: dict[str, Any],
    comfy_url: str,
    output_node_id: str | None = None,
    auth_token: str = "",
    poll_interval: float = 0.4,
    timeout: float = 300.0,
) -> Image.Image:
    base = comfy_url.rstrip("/")
    client_id = uuid.uuid4().hex
    payload = json.dumps({"prompt": prompt_dict, "client_id": client_id}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/prompt",
        data=payload,
        headers=_build_headers(auth_token, {"Content-Type": "application/json"}),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    prompt_id = res["prompt_id"]

    t0 = time.time()
    while True:
        if time.time() - t0 > timeout:
            raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {timeout}s")
        time.sleep(poll_interval)
        hreq = urllib.request.Request(f"{base}/history/{prompt_id}", headers=_build_headers(auth_token))
        with urllib.request.urlopen(hreq, timeout=30.0) as hresp:
            hist = json.loads(hresp.read().decode("utf-8"))
        if prompt_id not in hist:
            continue
        entry = hist[prompt_id]
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            raise RuntimeError(f"ComfyUI execution error: {status}")
        outputs = entry.get("outputs", {})
        target_node = None
        if output_node_id and str(output_node_id) in outputs and outputs[str(output_node_id)].get("images"):
            target_node = outputs[str(output_node_id)]
        else:
            for node_out in outputs.values():
                if isinstance(node_out, dict) and node_out.get("images"):
                    target_node = node_out
                    break
        if target_node:
            img_meta = target_node["images"][0]
            qs = urllib.parse.urlencode(
                {
                    "filename": img_meta["filename"],
                    "subfolder": img_meta.get("subfolder", ""),
                    "type": img_meta.get("type", "output"),
                }
            )
            vreq = urllib.request.Request(f"{base}/view?{qs}", headers=_build_headers(auth_token))
            with urllib.request.urlopen(vreq, timeout=30.0) as vresp:
                return Image.open(io.BytesIO(vresp.read())).convert("RGB")


def _inject_template_params(
    template: dict[str, Any],
    image_name: str,
    mask_name: str,
    params: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    wf = copy.deepcopy(template["workflow"])
    slots: dict[str, list[str]] = template.get("slots", {})
    defaults: dict[str, Any] = template.get("defaults", {})

    def set_slot(slot_key: str, value: Any) -> None:
        if slot_key not in slots or value is None:
            return
        node_id, field = str(slots[slot_key][0]), str(slots[slot_key][1])
        if node_id in wf and "inputs" in wf[node_id]:
            wf[node_id]["inputs"][field] = value

    set_slot("image", image_name)
    set_slot("mask", mask_name)
    set_slot("seed", int(seed))

    for key, cast in (("ckpt_name", str), ("lora_name", str), ("steps", int), ("cfg", float), ("denoise", float)):
        val = params.get(key, defaults.get(key))
        if val is not None and val != "":
            set_slot(key, cast(val))

    lora_str = params.get("lora_strength", defaults.get("lora_strength"))
    if lora_str is not None and lora_str != "":
        set_slot("lora_strength_model", float(lora_str))
        set_slot("lora_strength_clip", float(lora_str))

    # Append extra_positive / extra_negative if provided
    for slot_key, extra_key in (("positive", "extra_positive"), ("negative", "extra_negative")):
        if slot_key in slots:
            node_id, field = str(slots[slot_key][0]), str(slots[slot_key][1])
            base_text = str(params.get(slot_key) or wf.get(node_id, {}).get("inputs", {}).get(field, ""))
            extra_text = str(params.get(extra_key, "")).strip()
            if extra_text:
                combined = f"{base_text}, {extra_text}" if base_text else extra_text
                set_slot(slot_key, combined)
            elif params.get(slot_key):
                set_slot(slot_key, base_text)

    return wf


def run_template_on_images(
    template: dict[str, Any],
    base_img: Image.Image,
    guided_img: Image.Image | None,
    mask_img: Image.Image,
    comfy_url: str,
    params: dict[str, Any],
    seed: int,
    auth_token: str = "",
) -> tuple[Image.Image, dict[str, Any]]:
    """Run a ComfyUI template with optional automatic Crop-Upscale-Stitch."""
    mask_l = mask_img.convert("L")
    if mask_l.size != base_img.size:
        mask_l = mask_l.resize(base_img.size, Image.Resampling.LANCZOS)
    mask_np = np.array(mask_l, dtype=np.uint8)
    ys, xs = np.where(mask_np > 12)
    if len(xs) == 0:
        return base_img.copy(), {"skipped": True, "reason": "empty_mask"}

    # Apply color hint inside masked region if provided
    if guided_img is not None:
        g_rgb = guided_img.convert("RGB")
        if g_rgb.size != base_img.size:
            g_rgb = g_rgb.resize(base_img.size, Image.Resampling.LANCZOS)
        alpha_full = (mask_np.astype(np.float32) / 255.0)[:, :, None]
        comp_np = (
            np.array(base_img.convert("RGB"), dtype=np.float32) * (1.0 - alpha_full)
            + np.array(g_rgb, dtype=np.float32) * alpha_full
        )
        comp_img = Image.fromarray(np.clip(comp_np, 0, 255).astype(np.uint8))
    else:
        comp_img = base_img.convert("RGB")

    cs_cfg = template.get("crop_stitch", {}) or {}
    use_cs = bool(params.get("crop_stitch_enabled", cs_cfg.get("enabled", True)))
    tag = f"{template['name']}_{seed}_{uuid.uuid4().hex[:6]}"

    if not use_cs:
        img_name = _upload_pil_to_comfy(comp_img, f"_ins_{tag}_in.png", comfy_url, auth_token)
        mask_name = _upload_pil_to_comfy(mask_l.convert("RGB"), f"_ins_{tag}_mask.png", comfy_url, auth_token)
        wf = _inject_template_params(template, img_name, mask_name, params, seed)
        gen = _execute_comfy_prompt(wf, comfy_url, template.get("output_node_id"), auth_token)
        return gen, {"skipped": False, "crop_stitch": False}

    img_w, img_h = base_img.size
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    context_mult = float(params.get("context_mult", cs_cfg.get("context_mult", 3.2)))
    min_crop_px = int(cs_cfg.get("min_crop_px", 256))
    work_size = int(params.get("work_size", cs_cfg.get("work_size", 768)))

    side = int(round(max(bw, bh) * context_mult))
    side = max(min(min_crop_px, min(img_w, img_h)), min(side, min(img_w, img_h)))
    cx0 = max(0, min(img_w - side, int(round(cx - side / 2.0))))
    cy0 = max(0, min(img_h - side, int(round(cy - side / 2.0))))
    cx1, cy1 = cx0 + side, cy0 + side

    crop_img = comp_img.crop((cx0, cy0, cx1, cy1))
    crop_mask = mask_l.crop((cx0, cy0, cx1, cy1))
    ws = max(256, int(round(work_size / 64.0)) * 64)
    up_img = crop_img.resize((ws, ws), Image.Resampling.LANCZOS)
    up_mask = crop_mask.resize((ws, ws), Image.Resampling.LANCZOS)

    img_name = _upload_pil_to_comfy(up_img, f"_ins_{tag}_in.png", comfy_url, auth_token)
    mask_name = _upload_pil_to_comfy(up_mask.convert("RGB"), f"_ins_{tag}_mask.png", comfy_url, auth_token)

    wf = _inject_template_params(template, img_name, mask_name, params, seed)
    gen_up = _execute_comfy_prompt(wf, comfy_url, template.get("output_node_id"), auth_token)
    gen_crop = gen_up.resize((cx1 - cx0, cy1 - cy0), Image.Resampling.LANCZOS)

    out_np = np.array(base_img.convert("RGB"), dtype=np.float32)
    patch_np = np.array(gen_crop, dtype=np.float32)
    alpha_crop = (np.array(crop_mask, dtype=np.float32) / 255.0)[:, :, None]
    out_np[cy0:cy1, cx0:cx1] = out_np[cy0:cy1, cx0:cx1] * (1.0 - alpha_crop) + patch_np * alpha_crop
    out_img = Image.fromarray(np.clip(out_np, 0, 255).astype(np.uint8))

    return out_img, {
        "skipped": False,
        "crop_stitch": True,
        "crop_box": [cx0, cy0, cx1, cy1],
        "zoom": round(ws / float(max(side, 1)), 2),
    }


def _resolve_seeds(params: dict[str, Any], defaults: dict[str, Any]) -> list[int]:
    explicit = params.get("seeds")
    if isinstance(explicit, list) and explicit:
        return [int(s) for s in explicit]
    if isinstance(explicit, str) and explicit.strip():
        return [int(x.strip()) for x in explicit.split(",") if x.strip()]
    base_seed = int(params.get("seed", defaults.get("seed", 123456789)))
    num_seeds = max(1, int(params.get("num_seeds", defaults.get("num_seeds", 1))))
    return [base_seed + i * 1000003 for i in range(num_seeds)]


class ComfyJobManager:
    """Background job runner executing ComfyUI templates asynchronously."""

    def __init__(self, db: InspectorDB, templates_dir: Path | None = None, max_workers: int = 1):
        self.db = db
        self.templates_dir = templates_dir or DEFAULT_TEMPLATES_DIR
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="comfy-job")

    def submit_batch(
        self,
        project_id: int,
        template_name: str,
        comfy_url: str,
        params: dict[str, Any],
        asset_ids: list[int] | None = None,
        target_status: str | None = None,
        auth_token: str = "",
        task_key: str | None = None,
    ) -> dict[str, Any]:
        tk = task_key or self.db.get_default_task_key(project_id)
        template = get_template(template_name, self.templates_dir)
        stage_type = str(template.get("stage_type", "re_add"))
        if asset_ids:
            assets = [self.db.get_asset(aid, include_details=True, task_key=tk) for aid in asset_ids]
            assets = [a for a in assets if a and a["project_id"] == project_id]
        else:
            st = target_status or stage_type
            listed = self.db.list_assets(project_id=project_id, task_key=tk, status=st, limit=10000)
            assets = [self.db.get_asset(a["id"], include_details=True, task_key=tk) for a in listed["items"]]
            assets = [a for a in assets if a]

        seeds = _resolve_seeds(params, template.get("defaults", {}))
        total_steps = len(assets) * len(seeds)

        proj = self.db.get_project(project_id)
        log_path = self.db.resolve_path(proj["storage_rel_dir"]) / "logs" / f"job_{uuid.uuid4().hex[:8]}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_rel = to_posix_rel(log_path, self.db.workspace_dir)

        job = self.db.create_job(
            project_id=project_id,
            job_type=stage_type,
            template_name=template_name,
            params={**params, "seeds": seeds, "asset_count": len(assets), "task_key": tk},
            total=total_steps,
            log_rel_path=log_rel,
            task_key=tk,
        )

        self.executor.submit(
            self._run_job,
            job["id"],
            proj,
            tk,
            template,
            assets,
            seeds,
            comfy_url,
            params,
            auth_token,
            log_path,
        )
        return job

    def _run_job(
        self,
        job_id: int,
        proj: dict[str, Any],
        task_key: str,
        template: dict[str, Any],
        assets: list[dict[str, Any]],
        seeds: list[int],
        comfy_url: str,
        params: dict[str, Any],
        auth_token: str,
        log_path: Path,
    ) -> None:
        stage_type = str(template.get("stage_type", "re_add"))
        inputs_cfg = template.get("inputs", {}) or {}
        base_source = str(inputs_cfg.get("base_source", "pass1_or_current"))
        mask_layer = str(inputs_cfg.get("mask_layer", "add_mask"))
        hint_layer = str(inputs_cfg.get("color_hint_layer", "add_color_hint"))
        proj_dir = self.db.resolve_path(proj["storage_rel_dir"])

        def write_log(line: str) -> None:
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(f"{line}\n")

        self.db.update_job(job_id, status="running", message=f"開始 [{task_key}]: {len(assets)} 枚 × {len(seeds)} シード")
        done = 0
        errors = 0
        auto_prep = bool(params.get("auto_prep_if_missing", False))
        wholebody_cache = None

        try:
            for asset in assets:
                aid = asset["id"]
                active_layers = asset.get("active_layers", {})
                if mask_layer not in active_layers and auto_prep:
                    try:
                        from .prep_runner import ensure_asset_prep_layers, load_wholebody_model

                        if wholebody_cache is None:
                            self.db.update_job(job_id, message="マスク自動生成のため Wholebody 初期化中...")
                            wholebody_cache = load_wholebody_model(params.get("prep_device"))
                        prep_res = ensure_asset_prep_layers(
                            db=self.db,
                            asset=asset,
                            task_key=task_key,
                            params=params,
                            wholebody=wholebody_cache,
                            overwrite=False,
                        )
                        write_log(f"[AUTO-PREP] asset#{aid}: {prep_res}")
                        asset = self.db.get_asset(aid, include_details=True, task_key=task_key) or asset
                        active_layers = asset.get("active_layers", {})
                    except Exception as exc:
                        write_log(f"[AUTO-PREP-ERR] asset#{aid}: {exc}")

                if mask_layer not in active_layers:
                    msg = f"[SKIP] asset#{aid} ({asset['orig_file_name']}): タスク '{task_key}' のマスク '{mask_layer}' が未登録"
                    write_log(msg)
                    done += len(seeds)
                    self.db.update_job(job_id, progress=done, message=msg)
                    continue

                if base_source == "pass1_or_current":
                    base_rel = asset.get("pass1_rel_path") or asset.get("current_rel_path") or asset["orig_rel_path"]
                else:
                    base_rel = asset.get("current_rel_path") or asset["orig_rel_path"]

                base_img = Image.open(self.db.resolve_path(base_rel)).convert("RGB")
                mask_img = Image.open(self.db.resolve_path(active_layers[mask_layer]["rel_path"])).convert("L")
                guided_img = None
                if hint_layer in active_layers:
                    hp = self.db.resolve_path(active_layers[hint_layer]["rel_path"])
                    if hp.is_file():
                        guided_img = Image.open(hp).convert("RGB")

                next_round = int(asset.get("round_count", 0)) + 1
                rev_dir = proj_dir / "revisions" / f"asset_{aid:05d}"
                rev_dir.mkdir(parents=True, exist_ok=True)
                parent_rev_id = asset.get("pass1_rev_id") if base_source == "pass1_or_current" else asset.get("current_rev_id")

                for s_idx, sd in enumerate(seeds):
                    try:
                        out_img, meta = run_template_on_images(
                            template=template,
                            base_img=base_img,
                            guided_img=guided_img,
                            mask_img=mask_img,
                            comfy_url=comfy_url,
                            params=params,
                            seed=sd,
                            auth_token=auth_token,
                        )
                        out_path = rev_dir / f"{task_key}_r{next_round}_{stage_type}_s{sd}_j{job_id}.png"
                        out_img.save(out_path)
                        rel_path = to_posix_rel(out_path, self.db.workspace_dir)
                        self.db.add_revision(
                            asset_id=aid,
                            stage=stage_type,
                            rel_path=rel_path,
                            parent_rev_id=parent_rev_id,
                            round_no=next_round,
                            seed=sd,
                            template_name=template["name"],
                            params={**params, "seed": sd, "task_key": task_key, **meta},
                            job_id=job_id,
                            set_as_current=(s_idx == 0),
                            set_as_pass1=(stage_type == "re_erase" and s_idx == 0),
                            task_key=task_key,
                        )
                        if s_idx == len(seeds) - 1:
                            self.db.update_asset(aid, task_key=task_key, status="pending")
                        msg = f"[OK] [{task_key}] asset#{aid} ({asset['orig_file_name']}) seed={sd}"
                        write_log(msg)
                    except Exception as exc:
                        errors += 1
                        msg = f"[ERR] [{task_key}] asset#{aid} seed={sd}: {exc}"
                        write_log(msg)
                    done += 1
                    self.db.update_job(job_id, progress=done, message=msg)

            final_status = "completed" if errors == 0 else "completed_with_errors"
            self.db.update_job(
                job_id,
                status=final_status,
                progress=done,
                message=f"完了 ({done - errors}/{done} 成功, {errors} エラー)",
                finished=True,
            )
        except Exception as exc:
            write_log(f"[FATAL] {exc}")
            self.db.update_job(job_id, status="failed", message=str(exc), finished=True)
