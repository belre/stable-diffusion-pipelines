"""Automatic right-cheek side-braid Color-Hint & Stamp-Paste Inpaint preprocessor.

Solves SDXL (`anikawaxlv4`) depth/left-right ambiguity for asymmetric side braids by:
1. Locating the character's anatomical RIGHT ear / cheek via RTMPose WholeBody keypoints.
2. Sampling the character's local hair color directly from the target image.
3. Rendering either:
   - Procedural **Color-Hint** (hair-matched thin braided segments + crimson red hair tie + tapered tip), or
   - Optional **Transparent PNG Stamp** (`RGBA` cutout from a golden `both_ok` image),
   explicitly in front of the near right ear (never under the far chin).
4. Exporting ComfyUI-ready `(guided_image.png, mask.png)` pairs + a 3-panel side-by-side
   HTML preview so placement can be verified before batch Inpainting (`denoise ~ 0.55-0.68`).
"""

from __future__ import annotations

import base64
import html as html_lib
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from .pose_variables import KP


def _estimate_braid_anchor(
    kps: np.ndarray,
    scores: np.ndarray,
    img_w: int,
    img_h: int,
    orientation: str = "",
    side: str = "right",
    min_score: float = 0.25,
) -> dict | None:
    """
    RTMPose キーポイントからキャラ自身の指定側（`side="left"` = 正面から見て画面右側 /
    `side="right"` = 正面から見て画面左側）の三つ編み開始位置 (x_top, y_top) と頭スケール S を推定する。
    """
    if kps is None or len(kps) == 0:
        return None
    kp = kps[0]
    sc = scores[0]

    use_left = str(side).strip().lower() == "left"
    ear_idx = KP["left_ear"] if use_left else KP["right_ear"]
    eye_idx = KP["left_eye"] if use_left else KP["right_eye"]
    other_eye_idx = KP["right_eye"] if use_left else KP["left_eye"]

    ear_ok = sc[ear_idx] >= min_score
    eye_ok = sc[eye_idx] >= min_score
    other_eye_ok = sc[other_eye_idx] >= min_score
    nose_ok = sc[KP["nose"]] >= min_score

    ear = kp[ear_idx]
    eye = kp[eye_idx]
    other_eye = kp[other_eye_idx]
    nose = kp[KP["nose"]]

    # 頭スケール S（おおよそ目〜耳距離）を推定
    scale = None
    if ear_ok and eye_ok:
        scale = float(math.hypot(ear[0] - eye[0], ear[1] - eye[1]))
    elif eye_ok and other_eye_ok:
        scale = float(math.hypot(eye[0] - other_eye[0], eye[1] - other_eye[1]) * 0.95)
    elif eye_ok and nose_ok:
        scale = float(math.hypot(eye[0] - nose[0], eye[1] - nose[1]) * 1.15)
    elif ear_ok and nose_ok:
        scale = float(math.hypot(ear[0] - nose[0], ear[1] - nose[1]) * 0.72)

    if scale is None or scale < 12.0:
        return None

    ori = str(orientation or "").lower()
    # 画面方向サイン: side="left"(画面右側) は耳が目の右(+1)、side="right"(画面左側) は耳が目の左(-1)
    outward_sign = 1.0 if use_left else -1.0

    if ear_ok and eye_ok:
        w_ear = 0.78 if "side_" in ori else 0.72
        x_top = float(w_ear * ear[0] + (1.0 - w_ear) * eye[0])
        y_top = float(ear[1] + 0.06 * scale)
    elif ear_ok:
        x_top = float(ear[0] - 0.22 * scale * outward_sign)
        y_top = float(ear[1] + 0.08 * scale)
    elif eye_ok:
        x_top = float(eye[0] + 0.75 * scale * outward_sign)
        y_top = float(eye[1] + 0.15 * scale)
    else:
        return None

    x_top = max(8.0, min(img_w - 8.0, x_top))
    y_top = max(8.0, min(img_h - 16.0, y_top))

    return {
        "x_top": x_top,
        "y_top": y_top,
        "scale": scale,
        "side": "left" if use_left else "right",
        "ear_ok": bool(ear_ok),
        "eye_ok": bool(eye_ok),
    }


def _sample_local_hair_rgb(rgb_arr: np.ndarray, x_top: float, y_top: float, scale: float) -> tuple[int, int, int]:
    """開始点のすぐ上（こめかみ〜側頭部の髪領域）から中央値 RGB をサンプリングする。"""
    h, w = rgb_arr.shape[:2]
    x0 = max(0, int(round(x_top - 0.35 * scale)))
    x1 = min(w, int(round(x_top + 0.35 * scale)))
    y0 = max(0, int(round(y_top - 0.90 * scale)))
    y1 = min(h, int(round(y_top - 0.20 * scale)))
    if x1 <= x0 or y1 <= y0:
        return (195, 148, 110)

    patch = rgb_arr[y0:y1, x0:x1].reshape(-1, 3)
    # 白背景・極端なハイライト/黒線を除外して髪色中央値を取る
    lum = 0.299 * patch[:, 0] + 0.587 * patch[:, 1] + 0.114 * patch[:, 2]
    valid = patch[(lum > 55) & (lum < 235)]
    if len(valid) < 10:
        valid = patch
    med = np.median(valid, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def _draw_procedural_braid_hint(
    base_rgb: Image.Image,
    x_top: float,
    y_top: float,
    scale: float,
    hair_rgb: tuple[int, int, int],
    orientation: str = "",
    side: str = "right",
    length_mult: float = 1.65,
    width_mult: float = 0.26,
    curve_x_mult: float = 0.12,
    mask_dilate_mult: float = 0.22,
    mask_blur_radius: float = 6.0,
) -> tuple[Image.Image, Image.Image]:
    """
    元画像に「サンプリング髪色の細い三つ編み＋赤い髪留め帯＋毛先」のカラーヒントを描画し、
    (guided_rgb, mask_L) を返す。
    """
    w, h = base_rgb.size
    braid_len = max(24.0, scale * length_mult)
    braid_w = max(6.0, scale * width_mult)

    # 自然な垂れ下がりカーブ（side="left" 画面右側はわずかに左内側へ、side="right" 画面左側はわずかに右内側へ）
    ori = str(orientation or "").lower()
    use_left = str(side).strip().lower() == "left"
    mag = 1.0 if "side_" in ori else 0.7
    curve_dir = -mag if use_left else mag

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    mask_raw = Image.new("L", (w, h), 0)
    mdraw = ImageDraw.Draw(mask_raw)

    hr, hg, hb = hair_rgb
    dark_hair = (max(0, int(hr * 0.62)), max(0, int(hg * 0.58)), max(0, int(hb * 0.55)), 230)
    mid_hair = (hr, hg, hb, 235)
    light_hair = (min(255, int(hr * 1.12)), min(255, int(hg * 1.10)), min(255, int(hb * 1.06)), 230)
    red_tie_main = (196, 36, 44, 245)
    red_tie_dark = (128, 18, 24, 245)

    # 1. 三つ編みの編み目（重なる楕円セグメント）を 0% -> 76% まで描画
    n_segs = max(6, int(round(braid_len / max(braid_w * 0.62, 4.0))))
    for k in range(n_segs):
        t = k / float(max(n_segs - 1, 1))
        y_c = y_top + t * (braid_len * 0.76)
        x_c = x_top + math.sin(t * math.pi * 0.85) * (scale * curve_x_mult * curve_dir)
        seg_rx = braid_w * (0.56 - 0.10 * t)
        seg_ry = braid_w * 0.52
        # 左右交互の編み目オフセット
        side_off = (-0.16 if k % 2 == 0 else 0.16) * braid_w

        # 外周の影線＋本体
        odraw.ellipse(
            [x_c + side_off - seg_rx - 1.2, y_c - seg_ry - 1.0, x_c + side_off + seg_rx + 1.2, y_c + seg_ry + 1.0],
            fill=dark_hair,
        )
        odraw.ellipse(
            [x_c + side_off - seg_rx, y_c - seg_ry, x_c + side_off + seg_rx, y_c + seg_ry],
            fill=mid_hair if k % 2 == 0 else light_hair,
        )
        mdraw.ellipse(
            [x_c - seg_rx * 1.2, y_c - seg_ry * 1.2, x_c + seg_rx * 1.2, y_c + seg_ry * 1.2],
            fill=255,
        )

    # 2. 赤い髪留め帯（74%〜84% 位置）
    t_tie = 0.78
    y_tie = y_top + t_tie * braid_len
    x_tie = x_top + math.sin(t_tie * math.pi * 0.85) * (scale * curve_x_mult * curve_dir)
    tie_rx = braid_w * 0.62
    tie_ry = max(3.5, braid_w * 0.34)
    odraw.rounded_rectangle(
        [x_tie - tie_rx - 1, y_tie - tie_ry - 1, x_tie + tie_rx + 1, y_tie + tie_ry + 1],
        radius=max(2, int(tie_ry * 0.5)),
        fill=red_tie_dark,
    )
    odraw.rounded_rectangle(
        [x_tie - tie_rx, y_tie - tie_ry, x_tie + tie_rx, y_tie + tie_ry],
        radius=max(2, int(tie_ry * 0.45)),
        fill=red_tie_main,
    )
    mdraw.ellipse(
        [x_tie - tie_rx * 1.4, y_tie - tie_ry * 1.6, x_tie + tie_rx * 1.4, y_tie + tie_ry * 1.6],
        fill=255,
    )

    # 3. 赤い留め具の下の毛先タッセル（82%〜100%）
    tip_top_y = y_tie + tie_ry * 0.7
    tip_bot_y = y_top + braid_len
    tip_x_bot = x_tie + scale * 0.04 * curve_dir
    poly = [
        (x_tie - braid_w * 0.38, tip_top_y),
        (x_tie + braid_w * 0.38, tip_top_y),
        (tip_x_bot + braid_w * 0.14, tip_bot_y),
        (tip_x_bot - braid_w * 0.10, tip_bot_y),
    ]
    odraw.polygon(poly, fill=mid_hair, outline=dark_hair)
    mdraw.polygon(poly, fill=255)

    # 軽くぼかして馴染みやすくする
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=0.8))
    guided = Image.alpha_composite(base_rgb.convert("RGBA"), overlay).convert("RGB")

    # マスクを膨張＋フェザー
    mask_np = np.array(mask_raw, dtype=np.uint8)
    dil_px = max(7, int(round(scale * mask_dilate_mult)))
    ksize = dil_px * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask_dil = cv2.dilate(mask_np, kernel, iterations=1)
    mask_img = Image.fromarray(mask_dil, mode="L")
    if mask_blur_radius > 0:
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=float(mask_blur_radius)))

    return guided, mask_img


def _paste_braid_stamp(
    base_rgb: Image.Image,
    stamp_rgba: Image.Image,
    x_top: float,
    y_top: float,
    scale: float,
    length_mult: float = 1.65,
    mask_dilate_mult: float = 0.22,
    mask_blur_radius: float = 6.0,
) -> tuple[Image.Image, Image.Image]:
    """透過 PNG の三つ編みパーツを自動スケーリングして貼り付け、(guided_rgb, mask_L) を返す。"""
    w, h = base_rgb.size
    target_h = max(24, int(round(scale * length_mult)))
    sw, sh = stamp_rgba.size
    target_w = max(8, int(round(sw * (target_h / float(max(sh, 1))))))
    resized = stamp_rgba.resize((target_w, target_h), Image.Resampling.LANCZOS)

    paste_x = int(round(x_top - target_w * 0.5))
    paste_y = int(round(y_top - target_h * 0.05))

    canvas = base_rgb.convert("RGBA")
    canvas.alpha_composite(resized, dest=(paste_x, paste_y))
    guided = canvas.convert("RGB")

    mask_canvas = Image.new("L", (w, h), 0)
    alpha = resized.split()[3]
    mask_canvas.paste(alpha, (paste_x, paste_y))

    mask_np = (np.array(mask_canvas, dtype=np.uint8) > 30).astype(np.uint8) * 255
    dil_px = max(7, int(round(scale * mask_dilate_mult)))
    ksize = dil_px * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask_dil = cv2.dilate(mask_np, kernel, iterations=1)
    mask_img = Image.fromarray(mask_dil, mode="L")
    if mask_blur_radius > 0:
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=float(mask_blur_radius)))

    return guided, mask_img


def prepare_braid_inpaint_batch(
    items_df: pd.DataFrame,
    wholebody,
    output_dir: str,
    side: str = "right",
    stamp_png_path: str | None = None,
    length_mult: float = 1.65,
    width_mult: float = 0.26,
    mask_dilate_mult: float = 0.22,
    mask_blur_radius: float = 6.0,
    max_items: int | None = None,
) -> pd.DataFrame:
    """
    `fix_braid_only` 等の対象画像群に対し、指定側（`side="left"` = キャラ左頬・画面右側 /
    `side="right"` = キャラ右頬・画面左側）の三つ編みカラーヒント（または透過スタンプ）を
    自動配置した `guided/<name>.png` と `masks/<name>_mask.png` を一括生成する。
    """
    out_root = Path(output_dir)
    guided_dir = out_root / "guided"
    mask_dir = out_root / "masks"
    guided_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    stamp_rgba = (
        Image.open(stamp_png_path).convert("RGBA")
        if (stamp_png_path and Path(stamp_png_path).is_file())
        else None
    )
    mode_name = "stamp" if stamp_rgba is not None else "color_hint"

    work_df = items_df.head(max_items) if max_items else items_df
    ori_col = "orientation" if "orientation" in work_df.columns else "label_orientation"
    rows = []

    for r in work_df.itertuples(index=False):
        fpath = str(r.file_path)
        fname = str(r.file_name)
        ori = str(getattr(r, ori_col, ""))
        if not Path(fpath).is_file():
            continue

        buf = np.fromfile(fpath, dtype=np.uint8)
        img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue
        img_h, img_w = img_bgr.shape[:2]
        kps, scores = wholebody(img_bgr)
        anchor = _estimate_braid_anchor(kps, scores, img_w=img_w, img_h=img_h, orientation=ori, side=side)

        if anchor is None:
            rows.append(
                {
                    "file_name": fname,
                    "file_path": fpath,
                    "orientation": ori,
                    "mode": mode_name,
                    "status": "pose_failed",
                    "guided_path": "",
                    "mask_path": "",
                    "x_top": None,
                    "y_top": None,
                    "head_scale": None,
                }
            )
            continue

        rgb_arr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        base_rgb = Image.fromarray(rgb_arr)

        if stamp_rgba is not None:
            guided_img, mask_img = _paste_braid_stamp(
                base_rgb=base_rgb,
                stamp_rgba=stamp_rgba,
                x_top=anchor["x_top"],
                y_top=anchor["y_top"],
                scale=anchor["scale"],
                length_mult=length_mult,
                mask_dilate_mult=mask_dilate_mult,
                mask_blur_radius=mask_blur_radius,
            )
        else:
            hair_rgb = _sample_local_hair_rgb(rgb_arr, anchor["x_top"], anchor["y_top"], anchor["scale"])
            guided_img, mask_img = _draw_procedural_braid_hint(
                base_rgb=base_rgb,
                x_top=anchor["x_top"],
                y_top=anchor["y_top"],
                scale=anchor["scale"],
                hair_rgb=hair_rgb,
                orientation=ori,
                side=side,
                length_mult=length_mult,
                width_mult=width_mult,
                mask_dilate_mult=mask_dilate_mult,
                mask_blur_radius=mask_blur_radius,
            )

        stem = Path(fname).stem
        g_path = guided_dir / f"{stem}.png"
        m_path = mask_dir / f"{stem}_mask.png"
        guided_img.save(g_path)
        mask_img.save(m_path)

        rows.append(
            {
                "file_name": fname,
                "file_path": fpath,
                "orientation": ori,
                "mode": mode_name,
                "status": "ok",
                "guided_path": str(g_path),
                "mask_path": str(m_path),
                "x_top": round(anchor["x_top"], 1),
                "y_top": round(anchor["y_top"], 1),
                "head_scale": round(anchor["scale"], 1),
            }
        )

    res_df = pd.DataFrame(rows)
    ok_cnt = int((res_df["status"] == "ok").sum()) if len(res_df) > 0 else 0
    print(f"✅ 三つ編み Inpaint ガイド生成完了 ({mode_name}): {ok_cnt} / {len(res_df)} 枚 -> {out_root}")
    return res_df


def _pil_to_b64_jpeg(path: str, max_side: int = 340) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if max(im.width, im.height) > max_side:
            sc = max_side / float(max(im.width, im.height))
            im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def export_inpaint_prep_preview_html(
    prep_df: pd.DataFrame,
    output_html: str,
    title: str = "Braid Inpaint Guide Preview (Orig | Color-Hint | Mask)",
    max_items: int = 120,
) -> str:
    """元画像 / カラーヒント適用画像 / Inpaint マスクの 3 枚並びプレビュー HTML を生成する。"""
    ok_df = prep_df[prep_df["status"] == "ok"].head(max_items)
    cards = []
    for r in ok_df.itertuples(index=False):
        cards.append(
            {
                "file_name": str(r.file_name),
                "ori": str(r.orientation),
                "info": f"mode={r.mode} | anchor=({r.x_top}, {r.y_top}) | scale={r.head_scale}",
                "orig": _pil_to_b64_jpeg(str(r.file_path)),
                "guided": _pil_to_b64_jpeg(str(r.guided_path)),
                "mask": _pil_to_b64_jpeg(str(r.mask_path)),
            }
        )

    data_json = json.dumps(cards, ensure_ascii=False)
    safe_title = html_lib.escape(title)
    html_doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<title>{safe_title}</title>
<style>
  body {{ margin:0; font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#12141a; color:#e8ecf2; }}
  header {{ position:sticky; top:0; background:#161922ee; border-bottom:1px solid #2b3242; padding:10px 16px; display:flex; gap:10px; align-items:center; z-index:10; }}
  .list {{ display:flex; flex-direction:column; gap:14px; padding:16px; max-width:1180px; margin:0 auto; }}
  .row {{ background:#1b1f29; border:1px solid #2b3242; border-radius:10px; padding:10px; }}
  .meta {{ font-size:12px; color:#9aa5b5; margin-bottom:8px; }}
  .meta b {{ color:#e8ecf2; }}
  .trio {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:10px; }}
  .pane {{ background:#0b0d12; border-radius:6px; overflow:hidden; text-align:center; }}
  .pane span {{ display:block; font-size:11px; color:#8b949e; padding:4px 0; }}
  .pane img {{ width:100%; max-height:360px; object-fit:contain; }}
</style>
</head>
<body>
<header>
  <b>{safe_title}</b>
  <span style="margin-left:auto;font-size:12px;color:#9aa5b5;">表示: {len(cards)} 枚（ComfyUI 推奨 denoise: 0.55〜0.68）</span>
</header>
<main class="list" id="list"></main>
<script>
const DATA = {data_json};
const list = document.getElementById("list");
for (const d of DATA) {{
  const el = document.createElement("div");
  el.className = "row";
  el.innerHTML = `
    <div class="meta"><b>${{d.file_name}}</b> | ${{d.ori}} | ${{d.info}}</div>
    <div class="trio">
      <div class="pane"><span>1. 元画像</span><img src="${{d.orig}}" loading="lazy"/></div>
      <div class="pane"><span>2. カラーヒント / スタンプ合成 (ComfyUI 入力)</span><img src="${{d.guided}}" loading="lazy"/></div>
      <div class="pane"><span>3. Inpaint マスク</span><img src="${{d.mask}}" loading="lazy"/></div>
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
    print(f"🌐 三つ編み Inpaint ガイドプレビュー HTML を生成しました: {out} ({len(cards)} 枚)")
    return str(out)
