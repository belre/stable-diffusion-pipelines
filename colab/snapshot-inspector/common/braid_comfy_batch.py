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
    "maniol-elvish, 1girl, solo, single side braid, thin side braid, (red hair tie:1.25), "
    "vivid red hair band, light brown hair, elf, pointy ears, clean anime lineart, smooth cel shading"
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
    context_mult: float = 2.2,
    min_crop_px: int = 224,
    tag: str = "pass",
) -> tuple[Image.Image, bool, dict]:
    """
    マスク周辺を自動クロップ＆ `work_size x work_size` 拡大して ComfyUI で Inpaint し、
    縮小後にフェザーマスク部分だけを `base_img` に無劣化ステッチ合成する。
    """
    mask_l = mask_img.convert("L")
    mask_np = np.array(mask_l, dtype=np.uint8)
    ys, xs = np.where(mask_np > 128)
    if len(xs) == 0:
        ys, xs = np.where(mask_np > 12)
    if len(xs) == 0:
        return base_img.copy(), False, {"skipped": True}

    img_w, img_h = base_img.size
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    # フェザー外周を除いたコア領域基準で 2〜3 倍拡大できるよう正方形クロップを計算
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
    context_mult: float = 2.2,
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
