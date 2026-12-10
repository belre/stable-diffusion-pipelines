"""Local ComfyUI API batch runner with automatic Crop-Upscale-Stitch for braid 2-pass Inpaint.

Solves the distant/full-body low-latent-resolution issue WITHOUT requiring any ComfyUI custom nodes:
1. Crops a context square around each mask (`erase_mask` for Pass 1, `add_mask` for Pass 2),
   upscales to `work_size` (default 768x768) so even a 25px distant braid gets ~70px (~9 latent px).
2. Sends pure built-in ComfyUI core-node API prompts (`DifferentialDiffusion` +
   `InpaintModelConditioning` + `KSampler` + `VAEDecode` + `ImageCompositeMasked`) to local ComfyUI.
3. Downscales and alpha-stitches ONLY the feathered mask area back onto the full-resolution image
   so unmasked pixels stay 100% lossless.
"""

from __future__ import annotations

import base64
import html as html_lib
import io
import json
import shutil
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


DEFAULT_COMFY_URL = "http://127.0.0.1:8188"
DEFAULT_CKPT_NAME = "anikawaxl_v4.safetensors"
DEFAULT_LORA_NAME = "maniol-elvish-v4.safetensors"

DEFAULT_PASS1_POS = (
    "1girl, solo, short light brown hair, simple background, "
    "clean anime lineart, smooth cel shading, seamless background continuation"
)
DEFAULT_PASS1_NEG = (
    "braid, side braid, hair braid, red ribbon, red hair tie, hair ornament, hairband, "
    "ponytail, artifact, blurry, smudge, seam, lowres, worst quality, watermark"
)
DEFAULT_PASS2_POS = (
    "maniol-elvish, 1girl, solo, single side braid, thin side braid, red hair tie, "
    "simple red hair band, light brown hair, elf, pointy ears, clean anime lineart, smooth cel shading"
)
DEFAULT_PASS2_NEG = (
    "ribbon, bow, hair ribbon, hair bow, hairclip, flower, bad anatomy, extra hair, "
    "blurry, smudge, seam, artifact, lowres, worst quality, watermark, signature"
)


def check_comfy_server(comfy_url: str = DEFAULT_COMFY_URL, timeout: float = 5.0) -> dict:
    """ローカル ComfyUI API の疎通確認と利用可能な Checkpoint / LoRA 名一覧を返す。"""
    base = comfy_url.rstrip("/")
    req = urllib.request.Request(f"{base}/object_info/LoraLoader")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        lora_info = json.loads(resp.read().decode("utf-8"))
    req2 = urllib.request.Request(f"{base}/object_info/CheckpointLoaderSimple")
    with urllib.request.urlopen(req2, timeout=timeout) as resp2:
        ckpt_info = json.loads(resp2.read().decode("utf-8"))

    loras = lora_info.get("LoraLoader", {}).get("input", {}).get("required", {}).get("lora_name", [[]])[0]
    ckpts = ckpt_info.get("CheckpointLoaderSimple", {}).get("input", {}).get("required", {}).get("ckpt_name", [[]])[0]
    maniol_loras = [x for x in loras if "maniol" in str(x).lower()]
    print(f"✅ ComfyUI 接続 OK: {base}")
    print(f"   Checkpoints ({len(ckpts)}): {ckpts[:6]}")
    print(f"   maniol 系 LoRA ({len(maniol_loras)}): {maniol_loras}")
    return {"ckpts": ckpts, "loras": loras, "maniol_loras": maniol_loras}


def _upload_pil_to_comfy(img: Image.Image, filename: str, comfy_url: str) -> str:
    """PIL 画像を multipart/form-data で ComfyUI `/upload/image` にアップロードし保存ファイル名を返す。"""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    boundary = f"----AntigravityBoundary{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{filename}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8") + img_bytes + (
        f"\r\n--{boundary}\r\n"
        f'Content-Disposition: form-data; name="overwrite"\r\n\r\ntrue'
        f"\r\n--{boundary}--\r\n"
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{comfy_url.rstrip('/')}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return str(res.get("name", filename))


def _build_single_pass_prompt(
    ckpt_name: str,
    image_name: str,
    mask_name: str,
    positive: str,
    negative: str,
    seed: int,
    steps: int,
    cfg: float,
    denoise: float,
    lora_name: str | None = None,
    lora_strength: float = 0.95,
    sampler_name: str = "dpmpp_2m",
    scheduler: str = "karras",
    filename_prefix: str = "braid_crop_tmp",
) -> dict:
    """標準コアノードのみで 1 パス分の Inpaint API ワークフロー辞書を構築する。"""
    wf: dict[str, dict] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "2": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "3": {"class_type": "LoadImageMask", "inputs": {"image": mask_name, "channel": "red"}},
    }
    if lora_name:
        wf["20"] = {
            "class_type": "LoraLoader",
            "inputs": {
                "lora_name": lora_name,
                "strength_model": float(lora_strength),
                "strength_clip": float(lora_strength),
                "model": ["1", 0],
                "clip": ["1", 1],
            },
        }
        model_ref = ["20", 0]
        clip_ref = ["20", 1]
    else:
        model_ref = ["1", 0]
        clip_ref = ["1", 1]

    wf.update(
        {
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip_ref}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip_ref}},
            "6": {"class_type": "DifferentialDiffusion", "inputs": {"model": model_ref}},
            "7": {
                "class_type": "InpaintModelConditioning",
                "inputs": {
                    "positive": ["4", 0],
                    "negative": ["5", 0],
                    "vae": ["1", 2],
                    "pixels": ["2", 0],
                    "mask": ["3", 0],
                    "noise_mask": True,
                },
            },
            "8": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["6", 0],
                    "positive": ["7", 0],
                    "negative": ["7", 1],
                    "latent_image": ["7", 2],
                    "seed": int(seed),
                    "steps": int(steps),
                    "cfg": float(cfg),
                    "sampler_name": sampler_name,
                    "scheduler": scheduler,
                    "denoise": float(denoise),
                },
            },
            "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}},
            "10": {
                "class_type": "ImageCompositeMasked",
                "inputs": {
                    "destination": ["2", 0],
                    "source": ["9", 0],
                    "x": 0,
                    "y": 0,
                    "resize_source": False,
                    "mask": ["3", 0],
                },
            },
            "11": {
                "class_type": "SaveImage",
                "inputs": {"images": ["10", 0], "filename_prefix": filename_prefix},
            },
        }
    )
    return wf


def _execute_comfy_prompt(prompt_dict: dict, comfy_url: str, poll_interval: float = 0.5, timeout: float = 300.0) -> Image.Image:
    """API プロンプトを ComfyUI に送信し、完了後に SaveImage の出力 PIL 画像を取得する。"""
    base = comfy_url.rstrip("/")
    client_id = uuid.uuid4().hex
    payload = json.dumps({"prompt": prompt_dict, "client_id": client_id}).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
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
        with urllib.request.urlopen(f"{base}/history/{prompt_id}", timeout=30.0) as hresp:
            hist = json.loads(hresp.read().decode("utf-8"))
        if prompt_id not in hist:
            continue
        entry = hist[prompt_id]
        status = entry.get("status", {})
        if status.get("status_str") == "error":
            raise RuntimeError(f"ComfyUI execution error: {status}")
        outputs = entry.get("outputs", {})
        if "11" in outputs and outputs["11"].get("images"):
            img_meta = outputs["11"]["images"][0]
            qs = urllib.parse.urlencode(
                {
                    "filename": img_meta["filename"],
                    "subfolder": img_meta.get("subfolder", ""),
                    "type": img_meta.get("type", "output"),
                }
            )
            with urllib.request.urlopen(f"{base}/view?{qs}", timeout=30.0) as vresp:
                return Image.open(io.BytesIO(vresp.read())).convert("RGB")


def _crop_upscale_inpaint_stitch(
    base_img: Image.Image,
    guided_img: Image.Image,
    mask_img: Image.Image,
    comfy_url: str,
    ckpt_name: str,
    positive: str,
    negative: str,
    seed: int,
    steps: int,
    cfg: float,
    denoise: float,
    lora_name: str | None = None,
    lora_strength: float = 0.95,
    work_size: int = 768,
    context_mult: float = 3.2,
    min_crop_px: int = 256,
    tag: str = "pass",
) -> tuple[Image.Image, bool, dict]:
    """
    マスク周辺を自動クロップ＆ `work_size x work_size` 拡大して ComfyUI で Inpaint し、
    縮小後にフェザーマスク部分だけを `base_img` に無劣化ステッチ合成する。
    """
    mask_l = mask_img.convert("L")
    mask_np = np.array(mask_l, dtype=np.uint8)
    ys, xs = np.where(mask_np > 12)
    if len(xs) == 0:
        return base_img.copy(), False, {"skipped": True}

    img_w, img_h = base_img.size
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    # 遠景でも顔・髪・背景の文脈を含めつつ 2〜3 倍拡大できるよう正方形クロップを計算
    side = int(round(max(bw, bh) * context_mult))
    side = max(min_crop_px, min(side, min(img_w, img_h)))

    cx0 = int(round(cx - side / 2.0))
    cy0 = int(round(cy - side / 2.0))
    cx0 = max(0, min(img_w - side, cx0))
    cy0 = max(0, min(img_h - side, cy0))
    cx1 = cx0 + side
    cy1 = cy0 + side

    # マスク内だけ guided_img（Telea 消去 or カラーヒント）を適用した入力を作成
    alpha_full = (mask_np.astype(np.float32) / 255.0)[:, :, None]
    comp_np = (
        np.array(base_img.convert("RGB"), dtype=np.float32) * (1.0 - alpha_full)
        + np.array(guided_img.convert("RGB"), dtype=np.float32) * alpha_full
    )
    comp_img = Image.fromarray(np.clip(comp_np, 0, 255).astype(np.uint8))

    crop_img = comp_img.crop((cx0, cy0, cx1, cy1))
    crop_mask = mask_l.crop((cx0, cy0, cx1, cy1))

    # work_size は 64 の倍数に揃える
    ws = max(512, int(round(work_size / 64.0)) * 64)
    up_img = crop_img.resize((ws, ws), Image.Resampling.LANCZOS)
    up_mask = crop_mask.resize((ws, ws), Image.Resampling.LANCZOS)

    img_name = _upload_pil_to_comfy(up_img, f"_braid_{tag}_in.png", comfy_url)
    mask_name = _upload_pil_to_comfy(up_mask.convert("RGB"), f"_braid_{tag}_mask.png", comfy_url)

    prompt = _build_single_pass_prompt(
        ckpt_name=ckpt_name,
        image_name=img_name,
        mask_name=mask_name,
        positive=positive,
        negative=negative,
        seed=seed,
        steps=steps,
        cfg=cfg,
        denoise=denoise,
        lora_name=lora_name,
        lora_strength=lora_strength,
        filename_prefix=f"_braid_{tag}_tmp",
    )
    gen_up = _execute_comfy_prompt(prompt, comfy_url=comfy_url)
    gen_crop = gen_up.resize((cx1 - cx0, cy1 - cy0), Image.Resampling.LANCZOS)

    # フェザーマスク部分だけを元画像に無劣化ステッチ合成
    out_np = np.array(base_img.convert("RGB"), dtype=np.float32)
    patch_np = np.array(gen_crop, dtype=np.float32)
    alpha_crop = (np.array(crop_mask, dtype=np.float32) / 255.0)[:, :, None]
    out_np[cy0:cy1, cx0:cx1] = out_np[cy0:cy1, cx0:cx1] * (1.0 - alpha_crop) + patch_np * alpha_crop
    out_img = Image.fromarray(np.clip(out_np, 0, 255).astype(np.uint8))

    meta = {
        "skipped": False,
        "crop_box": (cx0, cy0, cx1, cy1),
        "crop_side": side,
        "zoom": round(ws / float(max(side, 1)), 2),
    }
    return out_img, True, meta


def run_braid_comfy_batch(
    prep_df: pd.DataFrame,
    output_dir: str,
    comfy_url: str = DEFAULT_COMFY_URL,
    ckpt_name: str = DEFAULT_CKPT_NAME,
    lora_name: str = DEFAULT_LORA_NAME,
    lora_strength: float = 0.95,
    pass1_denoise: float = 0.76,
    pass2_denoise: float = 0.58,
    pass1_steps: int = 28,
    pass2_steps: int = 28,
    pass1_cfg: float = 6.0,
    pass2_cfg: float = 6.5,
    pass1_pos: str = DEFAULT_PASS1_POS,
    pass1_neg: str = DEFAULT_PASS1_NEG,
    pass2_pos: str = DEFAULT_PASS2_POS,
    pass2_neg: str = DEFAULT_PASS2_NEG,
    work_size: int = 768,
    context_mult: float = 3.2,
    seeds: list[int] | None = None,
    max_items: int | None = None,
) -> pd.DataFrame:
    """
    `braid_inpaint_prep.csv` の各画像に対して、自動 Crop & Upscale & Stitch 付きの
    2 パス ComfyUI Inpaint（Pass1: 反対側消去 / Pass2: 正解側付与）を一括実行する。
    """
    out_root = Path(output_dir)
    p1_dir = out_root / "pass1_erased"
    final_dir = out_root / "final"
    p1_dir.mkdir(parents=True, exist_ok=True)
    final_dir.mkdir(parents=True, exist_ok=True)

    seed_list = list(seeds) if seeds else [123456789]
    ok_df = prep_df[prep_df["status"] == "ok"].copy()
    if max_items:
        ok_df = ok_df.head(max_items)

    rows = []
    total = len(ok_df)
    for idx, r in enumerate(ok_df.itertuples(index=False), start=1):
        fname = str(r.file_name)
        fpath = str(r.file_path)
        ori = str(getattr(r, "orientation", ""))
        stem = Path(fname).stem
        if not Path(fpath).is_file():
            continue

        orig_img = Image.open(fpath).convert("RGB")
        eg_path = str(getattr(r, "erase_guided_path", ""))
        em_path = str(getattr(r, "erase_mask_path", ""))
        g_path = str(getattr(r, "guided_path", ""))
        m_path = str(getattr(r, "mask_path", ""))

        # --- Pass 1: Opposite-side Erase (once per image) ---
        if eg_path and em_path and Path(eg_path).is_file() and Path(em_path).is_file():
            eg_img = Image.open(eg_path).convert("RGB")
            em_img = Image.open(em_path).convert("L")
            p1_img, p1_ran, p1_meta = _crop_upscale_inpaint_stitch(
                base_img=orig_img,
                guided_img=eg_img,
                mask_img=em_img,
                comfy_url=comfy_url,
                ckpt_name=ckpt_name,
                positive=pass1_pos,
                negative=pass1_neg,
                seed=seed_list[0],
                steps=pass1_steps,
                cfg=pass1_cfg,
                denoise=pass1_denoise,
                lora_name=None,  # Pass 1 は LoRA なしで三つ編み描き戻しを防止
                work_size=work_size,
                context_mult=context_mult,
                tag="p1",
            )
        else:
            p1_img, p1_ran, p1_meta = orig_img.copy(), False, {"skipped": True}

        p1_out = p1_dir / f"{stem}_p1.png"
        p1_img.save(p1_out)

        # --- Pass 2: Correct-side Color-Hint Braid (per seed) ---
        g_img = Image.open(g_path).convert("RGB")
        m_img = Image.open(m_path).convert("L")
        for sd in seed_list:
            final_img, p2_ran, p2_meta = _crop_upscale_inpaint_stitch(
                base_img=p1_img,
                guided_img=g_img,
                mask_img=m_img,
                comfy_url=comfy_url,
                ckpt_name=ckpt_name,
                positive=pass2_pos,
                negative=pass2_neg,
                seed=sd,
                steps=pass2_steps,
                cfg=pass2_cfg,
                denoise=pass2_denoise,
                lora_name=lora_name,
                lora_strength=lora_strength,
                work_size=work_size,
                context_mult=context_mult,
                tag="p2",
            )
            suffix = f"_s{sd}" if len(seed_list) > 1 else ""
            final_out = final_dir / f"{stem}{suffix}.png"
            final_img.save(final_out)

            rows.append(
                {
                    "file_name": fname,
                    "orientation": ori,
                    "seed": sd,
                    "orig_path": fpath,
                    "pass1_path": str(p1_out),
                    "final_path": str(final_out),
                    "pass1_ran": p1_ran,
                    "pass1_zoom": p1_meta.get("zoom", 0.0),
                    "pass2_zoom": p2_meta.get("zoom", 0.0),
                }
            )
        print(
            f"[{idx}/{total}] {fname} | Pass1={'実行' if p1_ran else 'スキップ'}(zoom={p1_meta.get('zoom', '-')})"
            f" | Pass2 zoom={p2_meta.get('zoom', '-')}x"
        )

    res_df = pd.DataFrame(rows)
    print(f"✅ ComfyUI 自動 Crop&Stitch 2パスバッチ完了: {len(res_df)} 枚 -> {final_dir}")
    return res_df


def _to_b64_jpeg(path: str, max_side: int = 480) -> str:
    if not path or not Path(path).is_file():
        return ""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.width, im.height) > max_side:
            sc = max_side / float(max(im.width, im.height))
            im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def export_comfy_batch_comparison_html(
    batch_df: pd.DataFrame,
    output_html: str,
    title: str = "ComfyUI Crop&Stitch 2-Pass Inpaint Comparison (Orig | Pass1 Erased | Final)",
) -> str:
    """元画像 / Pass1 消去後 / Pass2 最終結果の 3 枚並び比較 HTML を生成する。"""
    cards = []
    for r in batch_df.itertuples(index=False):
        cards.append(
            {
                "file_name": str(r.file_name),
                "ori": str(r.orientation),
                "meta": f"seed={r.seed} | Pass1={'実行' if r.pass1_ran else 'スキップ'}({r.pass1_zoom}x) | Pass2 zoom={r.pass2_zoom}x",
                "orig": _to_b64_jpeg(str(r.orig_path)),
                "p1": _to_b64_jpeg(str(r.pass1_path)),
                "final": _to_b64_jpeg(str(r.final_path)),
            }
        )

    safe_title = html_lib.escape(title)
    html_doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<title>{safe_title}</title>
<style>
  body {{ margin:0; font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#12141a; color:#e8ecf2; }}
  header {{ position:sticky; top:0; background:#161922ee; border-bottom:1px solid #2b3242; padding:10px 16px; display:flex; align-items:center; z-index:10; }}
  .list {{ display:flex; flex-direction:column; gap:14px; padding:14px; max-width:1360px; margin:0 auto; }}
  .row {{ background:#1b1f29; border:1px solid #2b3242; border-radius:10px; padding:10px; }}
  .meta {{ font-size:12px; color:#9aa5b5; margin-bottom:8px; }}
  .meta b {{ color:#e8ecf2; }}
  .trio {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; }}
  .pane {{ background:#0b0d12; border-radius:6px; overflow:hidden; text-align:center; }}
  .pane span {{ display:block; font-size:11px; color:#8b949e; padding:4px 0; }}
  .pane img {{ width:100%; max-height:460px; object-fit:contain; }}
</style>
</head>
<body>
<header>
  <b>{safe_title}</b>
  <span style="margin-left:auto;font-size:12px;color:#9aa5b5;">表示: {len(cards)} 枚</span>
</header>
<main class="list" id="list"></main>
<script>
const DATA = {json.dumps(cards, ensure_ascii=False)};
const list = document.getElementById("list");
for (const d of DATA) {{
  const el = document.createElement("div");
  el.className = "row";
  el.innerHTML = `
    <div class="meta"><b>${{d.file_name}}</b> | ${{d.ori}} | ${{d.meta}}</div>
    <div class="trio">
      <div class="pane"><span>1. 元画像</span><img src="${{d.orig}}" loading="lazy"/></div>
      <div class="pane"><span>2. Pass1 反対側消去</span><img src="${{d.p1}}" loading="lazy"/></div>
      <div class="pane"><span>3. Pass2 最終出力 (Crop&Stitch)</span><img src="${{d.final}}" loading="lazy"/></div>
    </div>
  `;
  list.appendChild(el);
}}
</script>
</body>
</html>
"""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    print(f"🌐 ComfyUI Crop&Stitch 比較 HTML を生成しました: {out} ({len(cards)} 枚)")
    return str(out)


def export_comfy_batch_picker_html(
    batch_df: pd.DataFrame,
    output_html: str,
    existing_adopted_csv: str | None = None,
    title: str = "Braid Inpaint 採用 / NG 選別 UI (動画・LoRA 素材収集)",
    download_csv_name: str = "adopted_braid_inpaint.csv",
    storage_key: str = "braid_inpaint_picker_v1",
    max_side: int = 560,
) -> str:
    """
    ComfyUI 2パス Inpaint 結果（元画像 vs 最終出力）をブラウザ上で高速に
    「採用 (adopt) / 再消去 (re_erase) / 再付与 (re_add) / NG」へ仕分けし、CSV を書き出す HTML を生成する。
    """
    prev_decisions: dict[tuple[str, str], str] = {}
    if existing_adopted_csv and Path(existing_adopted_csv).is_file():
        try:
            prev_df = pd.read_csv(existing_adopted_csv)
            for r in prev_df.itertuples(index=False):
                prev_decisions[(str(r.file_name), str(getattr(r, "seed", "")))] = str(getattr(r, "decision", "pending"))
        except Exception:
            pass

    cards = []
    for idx, r in enumerate(batch_df.itertuples(index=False)):
        fname = str(r.file_name)
        seed_s = str(getattr(r, "seed", ""))
        fpath_final = str(r.final_path)
        if not Path(fpath_final).is_file():
            continue
        cards.append(
            {
                "id": idx,
                "key": f"{fname}__{seed_s}",
                "file_name": fname,
                "ori": str(getattr(r, "orientation", "")),
                "seed": seed_s,
                "orig_path": str(getattr(r, "orig_path", "")),
                "pass1_path": str(getattr(r, "pass1_path", "")),
                "final_path": fpath_final,
                "decision": prev_decisions.get((fname, seed_s), "pending"),
                "orig": _to_b64_jpeg(str(getattr(r, "orig_path", "")), max_side=max_side),
                "final": _to_b64_jpeg(fpath_final, max_side=max_side),
            }
        )

    oris = sorted({c["ori"] for c in cards if c["ori"]})
    ori_opts = "".join(f'<option value="{html_lib.escape(o)}">{html_lib.escape(o)}</option>' for o in oris)
    safe_title = html_lib.escape(title)
    safe_dl_name = html_lib.escape(download_csv_name)
    html_doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<title>{safe_title}</title>
<style>
  :root {{ --bg:#12141a; --panel:#1b1f29; --fg:#e8ecf2; --muted:#9aa5b5; --ok:#2ea043; --ng:#da3633; --border:#2b3242; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:var(--bg); color:var(--fg); }}
  header {{ position:sticky; top:0; background:#161922ee; border-bottom:1px solid var(--border); padding:10px 14px; display:flex; flex-wrap:wrap; gap:8px; align-items:center; z-index:20; backdrop-filter:blur(6px); }}
  header b {{ font-size:14px; margin-right:6px; }}
  select, button {{ background:#0f1117; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:5px 10px; font-size:12px; cursor:pointer; font-weight:600; }}
  button:hover {{ border-color:#58a6ff; }}
  button.primary {{ background:#1f6feb; border-color:#388bfd; color:#fff; }}
  .stats {{ margin-left:auto; font-size:12px; color:var(--muted); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(460px, 1fr)); gap:12px; padding:14px; max-width:1560px; margin:0 auto; }}
  .card {{ background:var(--panel); border:2px solid var(--border); border-radius:10px; padding:10px; transition:border-color .15s; }}
  .card.adopt {{ border-color:var(--ok); background:#14231b; }}
  .card.re_erase {{ border-color:#d29922; background:#261f12; }}
  .card.re_add {{ border-color:#8957e5; background:#1e172b; }}
  .card.ng {{ border-color:var(--ng); opacity:0.62; }}
  .card.focused {{ box-shadow:0 0 0 2px #58a6ff; }}
  .top {{ display:flex; align-items:center; gap:8px; margin-bottom:8px; font-size:12px; }}
  .top .name {{ font-weight:700; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
  .top .ori {{ color:var(--muted); font-size:11px; flex-shrink:0; }}
  .pair {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; }}
  .pane {{ background:#0b0d12; border-radius:6px; overflow:hidden; text-align:center; cursor:zoom-in; }}
  .pane span {{ display:block; font-size:10.5px; color:#8b949e; padding:3px 0; }}
  .pane img {{ width:100%; height:310px; object-fit:contain; display:block; }}
  .actions {{ display:flex; gap:5px; margin-top:8px; }}
  .actions button {{ flex:1; padding:6px 4px; font-size:11.5px; }}
  .actions button.on-adopt {{ background:var(--ok); border-color:#4cd97b; color:#fff; }}
  .actions button.on-re_erase {{ background:#b08800; border-color:#f2cc60; color:#fff; }}
  .actions button.on-re_add {{ background:#6e40c9; border-color:#a371f7; color:#fff; }}
  .actions button.on-ng {{ background:var(--ng); border-color:#ff6b6b; color:#fff; }}
  .modal {{ display:none; position:fixed; inset:0; background:#000000dd; z-index:50; align-items:center; justify-content:center; padding:20px; cursor:zoom-out; }}
  .modal.open {{ display:flex; }}
  .modal img {{ max-width:95vw; max-height:92vh; object-fit:contain; border-radius:8px; }}
</style>
</head>
<body>
<header>
  <b>{safe_title}</b>
  <select id="statusFilter">
    <option value="all">すべて表示</option>
    <option value="pending">未確認のみ</option>
    <option value="adopt">採用のみ</option>
    <option value="re_erase">再消去のみ (Pass1やり直し)</option>
    <option value="re_add">再付与のみ (Pass2やり直し)</option>
    <option value="ng">NG のみ</option>
  </select>
  <select id="oriFilter">
    <option value="all">全向き</option>
    {ori_opts}
  </select>
  <button id="adoptAllVisBtn">表示中をすべて採用</button>
  <button class="primary" id="dlBtn">📥 {safe_dl_name} を保存</button>
  <span class="stats" id="st"></span>
</header>
<div class="grid" id="grid"></div>
<div class="modal" id="modal"><img id="modalImg" /></div>
<script>
const STORAGE_KEY = {json.dumps(storage_key)};
const DOWNLOAD_NAME = {json.dumps(download_csv_name)};
const DATA = {json.dumps(cards, ensure_ascii=False)};

try {{
  const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
  for (const d of DATA) {{
    if (saved[d.key]) d.decision = saved[d.key];
  }}
}} catch (e) {{}}

const grid = document.getElementById("grid");
const st = document.getElementById("st");
const statusFilter = document.getElementById("statusFilter");
const oriFilter = document.getElementById("oriFilter");
const modal = document.getElementById("modal");
const modalImg = document.getElementById("modalImg");
modal.onclick = () => modal.classList.remove("open");

let visibleIdx = [];
let focusPos = 0;

function persist() {{
  try {{
    const map = {{}};
    for (const d of DATA) {{
      if (d.decision !== "pending") map[d.key] = d.decision;
    }}
    localStorage.setItem(STORAGE_KEY, JSON.stringify(map));
  }} catch (e) {{}}
}}

function updateStats() {{
  const ad = DATA.filter(d => d.decision === "adopt").length;
  const re = DATA.filter(d => d.decision === "re_erase").length;
  const ra = DATA.filter(d => d.decision === "re_add").length;
  const ng = DATA.filter(d => d.decision === "ng").length;
  const pd = DATA.length - ad - re - ra - ng;
  st.textContent = `計 ${{DATA.length}} | 採用:${{ad}} / 再消去:${{re}} / 再付与:${{ra}} / NG:${{ng}} / 未:${{pd}}（O=採用 R=再消去 G=再付与 X=NG）`;
}}

function setDecision(idx, dec) {{
  DATA[idx].decision = DATA[idx].decision === dec ? "pending" : dec;
  persist();
  render();
}}

function render() {{
  const sf = statusFilter.value;
  const of = oriFilter.value;
  visibleIdx = [];
  grid.innerHTML = "";
  DATA.forEach((d, idx) => {{
    if (sf !== "all" && d.decision !== sf) return;
    if (of !== "all" && d.ori !== of) return;
    visibleIdx.push(idx);
  }});
  if (focusPos >= visibleIdx.length) focusPos = Math.max(0, visibleIdx.length - 1);

  visibleIdx.forEach((idx, pos) => {{
    const d = DATA[idx];
    const el = document.createElement("div");
    el.className = `card ${{d.decision}}${{pos === focusPos ? " focused" : ""}}`;
    el.onclick = (e) => {{
      if (e.target.tagName === "BUTTON" || e.target.tagName === "IMG") return;
      focusPos = pos;
      render();
    }};
    el.innerHTML = `
      <div class="top">
        <span class="name" title="${{d.file_name}}">${{d.file_name}}</span>
        <span class="ori">${{d.ori}} | s=${{d.seed}}</span>
      </div>
      <div class="pair">
        <div class="pane"><span>元画像 (クリック拡大)</span><img src="${{d.orig}}" loading="lazy"/></div>
        <div class="pane"><span>Pass2 最終出力 (クリック拡大)</span><img src="${{d.final}}" loading="lazy"/></div>
      </div>
      <div class="actions">
        <button class="${{d.decision === "adopt" ? "on-adopt" : ""}}" data-act="adopt">✅ 採用 (O)</button>
        <button class="${{d.decision === "re_erase" ? "on-re_erase" : ""}}" data-act="re_erase">🔁 再消去 (R)</button>
        <button class="${{d.decision === "re_add" ? "on-re_add" : ""}}" data-act="re_add">✨ 再付与 (G)</button>
        <button class="${{d.decision === "ng" ? "on-ng" : ""}}" data-act="ng">❌ NG (X)</button>
      </div>
    `;
    const imgs = el.querySelectorAll("img");
    imgs[0].onclick = () => {{ modalImg.src = d.orig; modal.classList.add("open"); }};
    imgs[1].onclick = () => {{ modalImg.src = d.final; modal.classList.add("open"); }};
    el.querySelector('[data-act="adopt"]').onclick = () => {{ focusPos = pos; setDecision(idx, "adopt"); }};
    el.querySelector('[data-act="re_erase"]').onclick = () => {{ focusPos = pos; setDecision(idx, "re_erase"); }};
    el.querySelector('[data-act="re_add"]').onclick = () => {{ focusPos = pos; setDecision(idx, "re_add"); }};
    el.querySelector('[data-act="ng"]').onclick = () => {{ focusPos = pos; setDecision(idx, "ng"); }};
    grid.appendChild(el);
  }});
  updateStats();
}}

statusFilter.onchange = () => {{ focusPos = 0; render(); }};
oriFilter.onchange = () => {{ focusPos = 0; render(); }};

document.getElementById("adoptAllVisBtn").onclick = () => {{
  for (const idx of visibleIdx) DATA[idx].decision = "adopt";
  persist();
  render();
}};

function csvEsc(v) {{
  const s = String(v ?? "");
  return /[",\\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}}

document.getElementById("dlBtn").onclick = () => {{
  const cols = ["file_name", "orientation", "seed", "decision", "orig_path", "pass1_path", "final_path"];
  const lines = [cols.join(",")];
  for (const d of DATA) {{
    lines.push([d.file_name, d.ori, d.seed, d.decision, d.orig_path, d.pass1_path, d.final_path].map(csvEsc).join(","));
  }}
  const blob = new Blob(["\\uFEFF" + lines.join("\\n")], {{ type: "text/csv;charset=utf-8;" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = DOWNLOAD_NAME;
  a.click();
}};

window.addEventListener("keydown", (e) => {{
  if (modal.classList.contains("open")) {{
    if (e.key === "Escape") modal.classList.remove("open");
    return;
  }}
  if (visibleIdx.length === 0) return;
  const k = e.key.toLowerCase();
  if (k === "o") {{
    setDecision(visibleIdx[focusPos], "adopt");
    if (focusPos < visibleIdx.length - 1) {{ focusPos++; render(); }}
  }} else if (k === "r") {{
    setDecision(visibleIdx[focusPos], "re_erase");
    if (focusPos < visibleIdx.length - 1) {{ focusPos++; render(); }}
  }} else if (k === "g") {{
    setDecision(visibleIdx[focusPos], "re_add");
    if (focusPos < visibleIdx.length - 1) {{ focusPos++; render(); }}
  }} else if (k === "x") {{
    setDecision(visibleIdx[focusPos], "ng");
    if (focusPos < visibleIdx.length - 1) {{ focusPos++; render(); }}
  }} else if (e.key === "ArrowRight" || k === "d") {{
    focusPos = Math.min(visibleIdx.length - 1, focusPos + 1);
    render();
  }} else if (e.key === "ArrowLeft" || k === "a") {{
    focusPos = Math.max(0, focusPos - 1);
    render();
  }}
}});

render();
</script>
</body>
</html>
"""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    print(f"🗂️ 採用/NG 選別 HTML を生成しました: {out} ({len(cards)} 枚)")
    return str(out)


def export_adopted_video_keyframes(
    adopted_csv: str,
    export_dir: str,
    confirmed_all_csv: str | None = None,
    include_existing_buckets: tuple[str, ...] = ("both_ok", "hidden_arm_ok"),
) -> pd.DataFrame:
    """
    選別 UI で `decision == "adopt"` とした髪飾り Inpaint 採用画像と、
    既存の人間確定合格画像（`both_ok` / `hidden_arm_ok`）を向き別フォルダへ一括コピーし、
    動画キーフレーム／次期 LoRA 学習にすぐ使える `video_keyframes_manifest.csv` を出力する。
    """
    out_root = Path(export_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    seen_stems: set[str] = set()

    # 1. 髪飾り Inpaint 採用分を優先コピー
    if adopted_csv and Path(adopted_csv).is_file():
        ad_df = pd.read_csv(adopted_csv)
        ad_df = ad_df[ad_df["decision"].astype(str).str.lower() == "adopt"].reset_index(drop=True)
        for r in ad_df.itertuples(index=False):
            src = Path(str(r.final_path))
            if not src.is_file():
                continue
            ori = str(getattr(r, "orientation", "unknown")) or "unknown"
            dst_dir = out_root / ori
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / f"repaired_{src.name}"
            shutil.copy2(src, dst)
            seen_stems.add(Path(str(r.file_name)).stem)
            rows.append(
                {
                    "file_name": dst.name,
                    "orig_file_name": str(r.file_name),
                    "orientation": ori,
                    "source": "braid_inpaint_adopted",
                    "export_path": str(dst.resolve()),
                }
            )

    # 2. 既存の人間確定合格分（both_ok / hidden_arm_ok）を合流
    if confirmed_all_csv and Path(confirmed_all_csv).is_file() and include_existing_buckets:
        cf_df = pd.read_csv(confirmed_all_csv)
        bk_col = "confirmed_bucket" if "confirmed_bucket" in cf_df.columns else "repair_bucket"
        ori_col = "orientation" if "orientation" in cf_df.columns else "label_orientation"
        if bk_col in cf_df.columns:
            clean_df = cf_df[cf_df[bk_col].isin(include_existing_buckets)].reset_index(drop=True)
            for r in clean_df.itertuples(index=False):
                fname = str(r.file_name)
                if Path(fname).stem in seen_stems:
                    continue
                src = Path(str(r.file_path))
                if not src.is_file():
                    continue
                ori = str(getattr(r, ori_col, "unknown")) or "unknown"
                dst_dir = out_root / ori
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / src.name
                shutil.copy2(src, dst)
                seen_stems.add(Path(fname).stem)
                rows.append(
                    {
                        "file_name": dst.name,
                        "orig_file_name": fname,
                        "orientation": ori,
                        "source": str(getattr(r, bk_col)),
                        "export_path": str(dst.resolve()),
                    }
                )

    manifest_df = pd.DataFrame(rows)
    manifest_path = out_root / "video_keyframes_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False, encoding="utf-8-sig")
    print(f"✅ 動画・LoRA 素材フォルダ書き出し完了: {len(manifest_df)} 枚 -> {out_root}")
    if len(manifest_df) > 0:
        print(manifest_df.groupby(["orientation", "source"]).size().unstack(fill_value=0))
    return manifest_df


def run_braid_re_erase_batch(
    adopted_csv: str,
    output_dir: str,
    erase_yolo_weights: str,
    wholebody=None,
    prep_csv: str | None = None,
    comfy_url: str = DEFAULT_COMFY_URL,
    ckpt_name: str = DEFAULT_CKPT_NAME,
    pass1_denoise: float = 0.82,
    pass1_steps: int = 28,
    pass1_cfg: float = 6.0,
    pass1_pos: str = DEFAULT_PASS1_POS,
    pass1_neg: str = DEFAULT_PASS1_NEG,
    yolo_conf: float = 0.15,
    yolo_device: int | str = 0,
    work_size: int = 768,
    context_mult: float = 3.0,
    seed: int = 987654321,
) -> pd.DataFrame:
    """
    選別 UI で `decision == "re_erase"` とした画像だけを対象に、
    すでに綺麗に生成された Pass 2（正解側三つ編み）を保持したまま、
    反対側（左髪留め）を「より低閾値 YOLO (`conf=0.15`) ＋下方向 +28% 拡張丸カプセル＋Telea＋`denoise=0.82`」で再消去する。
    """
    import cv2
    from PIL import ImageFilter
    from ultralytics import YOLO
    from .pose_variables import KP

    ad_df = pd.read_csv(adopted_csv)
    target_df = ad_df[ad_df["decision"].astype(str).str.lower() == "re_erase"].reset_index(drop=True)
    if len(target_df) == 0:
        print("ℹ️ decision == 're_erase' の対象が 0 枚のためスキップしました。")
        return pd.DataFrame()

    # 元々の erase_mask_path をフォールバック用に参照できるようマップ化
    prep_mask_map: dict[str, str] = {}
    if prep_csv and Path(prep_csv).is_file():
        p_df = pd.read_csv(prep_csv)
        for pr in p_df.itertuples(index=False):
            em = str(getattr(pr, "erase_mask_path", ""))
            if em and Path(em).is_file():
                prep_mask_map[str(pr.file_name)] = em

    yolo_model = YOLO(str(erase_yolo_weights))
    out_root = Path(output_dir)
    re_dir = out_root / "re_erased"
    re_mask_dir = out_root / "re_erase_masks"
    re_dir.mkdir(parents=True, exist_ok=True)
    re_mask_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    total = len(target_df)
    for idx, r in enumerate(target_df.itertuples(index=False), start=1):
        fname = str(r.file_name)
        ori = str(getattr(r, "orientation", ""))
        src_path = str(r.final_path)
        if not Path(src_path).is_file():
            continue

        buf = np.fromfile(src_path, dtype=np.uint8)
        img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        img_h, img_w = img_bgr.shape[:2]
        base_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

        # 1. 再消去用マスクを作成（低閾値 YOLO ＋下方向 +28% 拡張丸カプセル）
        res = yolo_model.predict(img_bgr, imgsz=640, conf=yolo_conf, device=yolo_device, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if (res.boxes is not None and len(res.boxes) > 0) else np.empty((0, 4))

        mask_np = np.zeros((img_h, img_w), dtype=np.uint8)
        if len(boxes) > 0:
            for x1, y1, x2, y2 in boxes:
                bw = max(6.0, float(x2 - x1))
                bh = max(6.0, float(y2 - y1))
                cx = int(round(0.5 * (x1 + x2)))
                top_y = int(round(y1 - bh * 0.10))
                bot_y = int(round(y2 + bh * 0.28))
                thickness = max(16, int(round(bw * 1.38)))
                r_cap = max(4, thickness // 2)
                p1_y = min(bot_y, top_y + r_cap)
                p2_y = max(p1_y, bot_y - r_cap)
                cv2.line(mask_np, (cx, p1_y), (cx, p2_y), 255, thickness=thickness)
            mask_source = f"yolo({len(boxes)})"
        elif fname in prep_mask_map:
            # 2回目 YOLO で消えかけの毛先が拾えない場合は、元の消去マスクを少し膨張＋下延長して再利用
            old_m = np.array(Image.open(prep_mask_map[fname]).convert("L"), dtype=np.uint8)
            old_bin = (old_m > 40).astype(np.uint8) * 255
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
            mask_np = cv2.dilate(old_bin, k_dil, iterations=1)
            ys, xs = np.where(mask_np > 0)
            if len(xs) > 0:
                bh_old = int(ys.max() - ys.min())
                shift = max(8, int(round(bh_old * 0.20)))
                shifted = np.zeros_like(mask_np)
                shifted[shift:, :] = mask_np[:-shift, :]
                mask_np = cv2.bitwise_or(mask_np, shifted)
            mask_source = "prev_mask_dilated"
        else:
            print(f"[{idx}/{total}] {fname}: 消去マスクを作成できなかったためスキップ")
            continue

        # 顔中心（両目・鼻・口）は安全ガードで除外
        if wholebody is not None:
            kps, scores = wholebody(img_bgr)
            if kps is not None and len(kps) > 0:
                kp, sc = kps[0], scores[0]
                scale = 100.0
                if sc[KP["right_ear"]] >= 0.25 and sc[KP["right_eye"]] >= 0.25:
                    scale = float(np.hypot(kp[KP["right_ear"]][0] - kp[KP["right_eye"]][0], kp[KP["right_ear"]][1] - kp[KP["right_eye"]][1]))
                for e_idx, r_mult in ((KP["left_eye"], 0.26), (KP["right_eye"], 0.26), (KP["nose"], 0.26)):
                    if sc[e_idx] >= 0.25:
                        cv2.circle(mask_np, (int(round(kp[e_idx][0])), int(round(kp[e_idx][1]))), max(8, int(round(scale * r_mult))), 0, -1)

        telea_bgr = cv2.inpaint(img_bgr, mask_np, inpaintRadius=13, flags=cv2.INPAINT_TELEA)
        telea_img = Image.fromarray(cv2.cvtColor(telea_bgr, cv2.COLOR_BGR2RGB))
        mask_img = Image.fromarray(mask_np, mode="L").filter(ImageFilter.GaussianBlur(radius=6.0))

        stem = Path(fname).stem
        mask_img.save(re_mask_dir / f"{stem}_re_erase_mask.png")

        # 2. ComfyUI Pass 1 のみ再実行（Pass 2 の正解側三つ編みは一切触らず保持）
        cleaned_img, ran, meta = _crop_upscale_inpaint_stitch(
            base_img=base_img,
            guided_img=telea_img,
            mask_img=mask_img,
            comfy_url=comfy_url,
            ckpt_name=ckpt_name,
            positive=pass1_pos,
            negative=pass1_neg,
            seed=seed,
            steps=pass1_steps,
            cfg=pass1_cfg,
            denoise=pass1_denoise,
            lora_name=None,
            work_size=work_size,
            context_mult=context_mult,
            tag="re_p1",
        )
        out_path = re_dir / f"{stem}_re_erased.png"
        cleaned_img.save(out_path)

        rows.append(
            {
                "file_name": fname,
                "orientation": ori,
                "seed": seed,
                "orig_path": src_path,  # 再消去前の Pass2 画像を比較元にする
                "pass1_path": str(out_path),  # 再消去後そのまま Pass2 再付与の土台に使えるようにする
                "final_path": str(out_path),
                "mask_source": mask_source,
                "zoom": meta.get("zoom", 0.0),
            }
        )
        print(f"[{idx}/{total}] {fname} | 再消去完了 ({mask_source}, zoom={meta.get('zoom', '-')}x)")

    res_df = pd.DataFrame(rows)
    print(f"✅ 再消去バッチ完了: {len(res_df)} 枚 -> {re_dir}")
    return res_df


def run_braid_re_add_batch(
    adopted_csv: str,
    prep_csv: str,
    output_dir: str,
    comfy_url: str = DEFAULT_COMFY_URL,
    ckpt_name: str = DEFAULT_CKPT_NAME,
    lora_name: str = DEFAULT_LORA_NAME,
    lora_strength: float = 0.95,
    pass2_denoise: float = 0.60,
    pass2_steps: int = 28,
    pass2_cfg: float = 6.5,
    pass2_pos: str = DEFAULT_PASS2_POS,
    pass2_neg: str = DEFAULT_PASS2_NEG,
    work_size: int = 768,
    context_mult: float = 3.2,
    seeds: list[int] | None = None,
) -> pd.DataFrame:
    """
    選別 UI で `decision == "re_add"` とした画像だけを対象に、
    綺麗に消去できた Pass 1 結果 (`pass1_path`、再消去 CSV 由来の場合は再消去済み `final_path`) を土台にして、
    Pass 2（正解側三つ編み＋赤留め具）だけを別シードで複数回再生成する。
    """
    ad_df = pd.read_csv(adopted_csv)
    target_df = ad_df[ad_df["decision"].astype(str).str.lower() == "re_add"].reset_index(drop=True)
    if len(target_df) == 0:
        print("ℹ️ decision == 're_add' の対象が 0 枚のためスキップしました。")
        return pd.DataFrame()

    prep_df = pd.read_csv(prep_csv)
    prep_map = {str(r.file_name): r for r in prep_df.itertuples(index=False)}

    out_root = Path(output_dir)
    re_add_dir = out_root / "re_added"
    re_add_dir.mkdir(parents=True, exist_ok=True)
    seed_list = list(seeds) if seeds else [223456789, 323456789]

    rows = []
    total = len(target_df)
    for idx, r in enumerate(target_df.itertuples(index=False), start=1):
        fname = str(r.file_name)
        ori = str(getattr(r, "orientation", ""))
        pr = prep_map.get(fname)
        if pr is None:
            continue

        # すでに消去済みの画像（pass1_path または再消去済み final_path）を土台に使う
        p1_path = str(getattr(r, "pass1_path", ""))
        if p1_path == "nan" or not p1_path or not Path(p1_path).is_file():
            fin_p = str(getattr(r, "final_path", ""))
            if fin_p and "re_erased" in fin_p and Path(fin_p).is_file():
                p1_path = fin_p
            else:
                stem = Path(fname).stem
                cand_p1 = out_root / "pass1_erased" / f"{stem}_p1.png"
                p1_path = str(cand_p1) if cand_p1.is_file() else str(getattr(r, "orig_path", ""))
        if not Path(p1_path).is_file():
            continue

        g_path = str(getattr(pr, "guided_path", ""))
        m_path = str(getattr(pr, "mask_path", ""))
        if not (Path(g_path).is_file() and Path(m_path).is_file()):
            continue

        p1_img = Image.open(p1_path).convert("RGB")
        g_img = Image.open(g_path).convert("RGB")
        m_img = Image.open(m_path).convert("L")
        stem = Path(fname).stem

        for sd in seed_list:
            final_img, _, meta = _crop_upscale_inpaint_stitch(
                base_img=p1_img,
                guided_img=g_img,
                mask_img=m_img,
                comfy_url=comfy_url,
                ckpt_name=ckpt_name,
                positive=pass2_pos,
                negative=pass2_neg,
                seed=sd,
                steps=pass2_steps,
                cfg=pass2_cfg,
                denoise=pass2_denoise,
                lora_name=lora_name,
                lora_strength=lora_strength,
                work_size=work_size,
                context_mult=context_mult,
                tag="re_p2",
            )
            out_path = re_add_dir / f"{stem}_s{sd}.png"
            final_img.save(out_path)
            rows.append(
                {
                    "file_name": fname,
                    "orientation": ori,
                    "seed": sd,
                    "orig_path": p1_path,
                    "pass1_path": p1_path,
                    "final_path": str(out_path),
                    "zoom": meta.get("zoom", 0.0),
                }
            )
        print(f"[{idx}/{total}] {fname} | Pass2 再付与完了 ({len(seed_list)} seeds)")

    res_df = pd.DataFrame(rows)
    print(f"✅ 再付与バッチ完了: {len(res_df)} 枚 -> {re_add_dir}")
    return res_df



