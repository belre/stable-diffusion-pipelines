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
    tie_rx = braid_w * 0.72
    tie_ry = max(4.5, braid_w * 0.44)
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


def _estimate_border_bg_lab(img_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """画像外周（上・左・右）から単純背景の Lab 中央値と背景判定しきい値を推定する。"""
    h, w = img_bgr.shape[:2]
    bw = max(6, min(20, min(h, w) // 32))
    strips = [
        img_bgr[:bw, :, :].reshape(-1, 3),
        img_bgr[:, :bw, :].reshape(-1, 3),
        img_bgr[:, w - bw :, :].reshape(-1, 3),
    ]
    border_bgr = np.concatenate(strips, axis=0)
    border_lab = cv2.cvtColor(border_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    bg_lab = np.median(border_lab, axis=0)
    dists = np.linalg.norm(border_lab - bg_lab[None, :], axis=1)
    p80 = float(np.percentile(dists, 80))
    bg_thresh = float(np.clip(p80 + 10.0, 12.0, 26.0))
    return bg_lab, bg_thresh


def _sample_face_skin_lab(
    img_bgr: np.ndarray,
    kp: np.ndarray,
    sc: np.ndarray,
    scale: float,
) -> np.ndarray:
    """鼻・頬中心付近からキャラクターの肌色 Lab 中央値を推定する。"""
    h, w = img_bgr.shape[:2]
    if sc[KP["nose"]] >= 0.25:
        cx, cy = float(kp[KP["nose"]][0]), float(kp[KP["nose"]][1])
    elif sc[KP["left_eye"]] >= 0.25 and sc[KP["right_eye"]] >= 0.25:
        cx = 0.5 * (float(kp[KP["left_eye"]][0]) + float(kp[KP["right_eye"]][0]))
        cy = 0.5 * (float(kp[KP["left_eye"]][1]) + float(kp[KP["right_eye"]][1])) + 0.35 * scale
    else:
        return np.array([225.0, 134.0, 134.0], dtype=np.float32)

    r = max(8, int(round(scale * 0.20)))
    x0, x1 = max(0, int(round(cx)) - r), min(w, int(round(cx)) + r)
    y0, y1 = max(0, int(round(cy)) - r), min(h, int(round(cy)) + r)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return np.array([225.0, 134.0, 134.0], dtype=np.float32)

    patch_lab = cv2.cvtColor(img_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    bright = patch_lab[patch_lab[:, 0] > 155.0]
    if len(bright) >= 12:
        return np.median(bright, axis=0)
    return np.median(patch_lab, axis=0)


def _build_opposite_braid_erase_guide(
    img_bgr: np.ndarray,
    kps: np.ndarray,
    scores: np.ndarray,
    orientation: str = "",
    correct_side: str = "right",
    ref_scale: float | None = None,
    hair_rgb: tuple[int, int, int] | None = None,
    mask_blur_radius: float = 6.0,
) -> tuple[Image.Image | None, Image.Image | None, bool]:
    """
    反対側の頬（`correct_side="right"` のときはキャラ左頬＝画面右側）にある誤った三つ編み・赤留め具を、
    1. 単純背景の Lab 2値化 + Canny エッジによる前景抽出
    2. 顔（肌色・目・鼻・口）と緑服の除外
    3. 深紅の髪留めシードからの連結成分領域成長（Region Growing）
    で三つ編み＋留め具＋毛先の輪郭どおりに切り出し、OpenCV `INPAINT_TELEA` 事前消去画像と消去マスクを返す。
    """
    if kps is None or len(kps) == 0:
        return None, None, False

    img_h, img_w = img_bgr.shape[:2]
    kp = kps[0]
    sc = scores[0]

    opp_side = "left" if str(correct_side).strip().lower() == "right" else "right"
    outward = 1.0 if opp_side == "left" else -1.0

    opp_eye_idx = KP["left_eye"] if opp_side == "left" else KP["right_eye"]
    opp_ear_idx = KP["left_ear"] if opp_side == "left" else KP["right_ear"]
    opp_sh_idx = KP["left_shoulder"] if opp_side == "left" else KP["right_shoulder"]

    # 手前側の信頼できる頭スケールを優先（遠近法で潰れた反対側耳スケールを使わない）
    scale = float(ref_scale) if (ref_scale is not None and ref_scale >= 12.0) else None
    if scale is None:
        opp_anchor = _estimate_braid_anchor(
            kps, scores, img_w=img_w, img_h=img_h, orientation=orientation, side=opp_side
        )
        if opp_anchor is None:
            return None, None, False
        scale = float(opp_anchor["scale"])

    # 反対側探索の基準点
    if sc[opp_eye_idx] >= 0.25:
        ref_x, ref_y = float(kp[opp_eye_idx][0]), float(kp[opp_eye_idx][1])
    elif sc[opp_ear_idx] >= 0.25:
        ref_x, ref_y = float(kp[opp_ear_idx][0]), float(kp[opp_ear_idx][1])
    elif sc[KP["nose"]] >= 0.25:
        ref_x = float(kp[KP["nose"]][0]) + 0.35 * scale * outward
        ref_y = float(kp[KP["nose"]][1]) - 0.15 * scale
    else:
        return None, None, False

    # 反対側頬の外側〜首横・肩上までの探索 ROI
    if outward > 0:
        x_inner = ref_x + 0.10 * scale
        if sc[KP["nose"]] >= 0.25:
            x_inner = max(x_inner, float(kp[KP["nose"]][0]) + 0.28 * scale)
        x_outer = ref_x + 1.70 * scale
        if sc[opp_sh_idx] >= 0.25:
            x_outer = max(x_outer, float(kp[opp_sh_idx][0]) + 0.65 * scale)
        x0, x1 = max(0, int(round(x_inner))), min(img_w, int(round(x_outer)))
    else:
        x_inner = ref_x - 0.10 * scale
        if sc[KP["nose"]] >= 0.25:
            x_inner = min(x_inner, float(kp[KP["nose"]][0]) - 0.28 * scale)
        x_outer = ref_x - 1.70 * scale
        if sc[opp_sh_idx] >= 0.25:
            x_outer = min(x_outer, float(kp[opp_sh_idx][0]) - 0.65 * scale)
        x0, x1 = max(0, int(round(x_outer))), min(img_w, int(round(x_inner)))

    # 領域成長用の広め縦範囲（こめかみ下〜胸上）と赤留め具シード用の下寄り範囲（顎〜鎖骨）
    y0_grow = max(0, int(round(ref_y + 0.10 * scale)))
    y0_seed = max(0, int(round(ref_y + 0.65 * scale)))
    y1 = min(img_h, int(round(ref_y + 2.85 * scale)))

    if x1 <= x0 + 8 or y1 <= y0_seed + 8:
        orig_rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        return orig_rgb, Image.new("L", (img_w, img_h), 0), False

    # 顔中心（両目・鼻・口）保護マスク
    face_protect = np.zeros((img_h, img_w), dtype=np.uint8)
    for e_idx, r_mult in (
        (KP["left_eye"], 0.30),
        (KP["right_eye"], 0.30),
        (KP["nose"], 0.32),
    ):
        if sc[e_idx] >= 0.25:
            cv2.circle(
                face_protect,
                (int(round(kp[e_idx][0])), int(round(kp[e_idx][1]))),
                max(10, int(round(scale * r_mult))),
                255,
                thickness=-1,
            )
    if sc[KP["nose"]] >= 0.25:
        cv2.circle(
            face_protect,
            (int(round(kp[KP["nose"]][0])), int(round(kp[KP["nose"]][1] + 0.42 * scale))),
            max(12, int(round(scale * 0.36))),
            255,
            thickness=-1,
        )

    # 1. 背景色・肌色・髪色の Lab 基準を推定
    bg_lab, bg_thresh = _estimate_border_bg_lab(img_bgr)
    skin_lab = _sample_face_skin_lab(img_bgr, kp, sc, scale)
    if hair_rgb is not None:
        h_bgr = np.array([[[hair_rgb[2], hair_rgb[1], hair_rgb[0]]]], dtype=np.uint8)
        hair_lab = cv2.cvtColor(h_bgr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    else:
        hair_lab = np.array([165.0, 140.0, 152.0], dtype=np.float32)

    roi_bgr = img_bgr[y0_grow:y1, x0:x1]
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    h_ch, s_ch, v_ch = roi_hsv[:, :, 0], roi_hsv[:, :, 1], roi_hsv[:, :, 2]
    b_ch = roi_bgr[:, :, 0].astype(np.float32)
    g_ch = roi_bgr[:, :, 1].astype(np.float32)
    r_ch = roi_bgr[:, :, 2].astype(np.float32)

    # 2. 単純背景 2値化 + Canny エッジによる前景マスク
    dist_bg = np.linalg.norm(roi_lab - bg_lab[None, None, :], axis=2)
    edges = cv2.Canny(roi_gray, 55, 150)
    edges_dil = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    fg_mask = (dist_bg > bg_thresh) | (edges_dil > 0)

    # 3. 緑服・肌（顎・頬）マスクを除外用に作成
    green_mask = (h_ch >= 30) & (h_ch <= 88) & (s_ch >= 40) & (v_ch >= 30)
    dist_skin = np.linalg.norm(roi_lab - skin_lab[None, None, :], axis=2)
    dist_hair = np.linalg.norm(roi_lab - hair_lab[None, None, :], axis=2)
    skin_mask = (
        ((dist_skin < 24.0) & (dist_skin < dist_hair - 3.0) & (roi_lab[:, :, 0] > 145.0))
        | (face_protect[y0_grow:y1, x0:x1] > 0)
    )
    # 顎ラインの黒線越しに肌へ滲まないよう肌マスクをわずかに膨張
    skin_dil_px = max(3, int(round(scale * 0.04)))
    skin_protect = cv2.dilate(
        skin_mask.astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (skin_dil_px * 2 + 1, skin_dil_px * 2 + 1)),
        iterations=1,
    ) > 0

    # 4. 前景内の深紅〜暗赤の髪留めシードを抽出（茶髪・肌・緑服・背景を除外）
    redness = r_ch - np.maximum(g_ch, b_ch)
    red_bin = (
        fg_mask
        & (~skin_protect)
        & (~green_mask)
        & ((h_ch <= 9) | (h_ch >= 168))
        & (s_ch >= 85)
        & (v_ch >= 30)
        & (r_ch >= np.maximum(g_ch, 1.0) * 1.55)
        & (redness >= 28.0)
        & ((g_ch - b_ch) <= 28.0)
    ).astype(np.uint8) * 255

    # シード探索は顎〜鎖骨ライン（y0_seed 以降）に限定し、頬骨横の髪影誤検出を防ぐ
    seed_y_offset = max(0, y0_seed - y0_grow)
    if seed_y_offset > 0:
        red_bin[:seed_y_offset, :] = 0

    red_bin = cv2.morphologyEx(
        red_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(red_bin, connectivity=8)
    min_area = max(6, int(round((scale * 0.028) ** 2)))
    max_area = int(round((scale * 0.85) ** 2))

    best_score = -1.0
    best_label = -1
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        cx_local, cy_local = float(centroids[lbl][0]), float(centroids[lbl][1])
        mean_red = float(redness[labels == lbl].mean())
        ideal_x = ref_x + 0.65 * scale * outward
        ideal_y = ref_y + 1.55 * scale
        dist = math.hypot((x0 + cx_local) - ideal_x, (y0_grow + cy_local) - ideal_y)
        score = (float(area) * mean_red) / (1.0 + dist / max(scale * 1.2, 1.0))
        if score > best_score:
            best_score = score
            best_label = lbl

    seed_mask_local = None
    best_cx_local = 0.0
    best_cy_local = 0.0
    if best_label > 0:
        best_cx_local = float(centroids[best_label][0])
        best_cy_local = float(centroids[best_label][1])
        seed_mask_local = (labels == best_label).astype(np.uint8) * 255
    else:
        # フォールバック: 赤留め具が極小/暗色（遠景の side_right 等）でも、
        # 顎〜鎖骨の高さに垂れ下がる細い髪色の前景半島があればそれをシードにする
        hair_peninsula = (
            fg_mask & (~skin_protect) & (~green_mask) & (dist_hair < 42.0)
        ).astype(np.uint8) * 255
        fb_y0 = max(0, int(round(ref_y + 0.90 * scale)) - y0_grow)
        fb_y1 = min(hair_peninsula.shape[0], int(round(ref_y + 2.25 * scale)) - y0_grow)
        if fb_y0 > 0:
            hair_peninsula[:fb_y0, :] = 0
        if fb_y1 < hair_peninsula.shape[0]:
            hair_peninsula[fb_y1:, :] = 0
        hair_peninsula = cv2.morphologyEx(
            hair_peninsula, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        fb_n, fb_lbls, fb_stats, fb_cents = cv2.connectedComponentsWithStats(hair_peninsula, connectivity=8)
        fb_min_area = max(30, int(round((scale * 0.12) ** 2)))
        fb_best = -1
        fb_best_score = -1.0
        for lbl in range(1, fb_n):
            area = int(fb_stats[lbl, cv2.CC_STAT_AREA])
            bw = int(fb_stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(fb_stats[lbl, cv2.CC_STAT_HEIGHT])
            if area < fb_min_area or bw > int(round(scale * 0.85)) or bh < int(round(scale * 0.25)):
                continue
            cx_l, cy_l = float(fb_cents[lbl][0]), float(fb_cents[lbl][1])
            ideal_x = ref_x + 0.55 * scale * outward
            ideal_y = ref_y + 1.45 * scale
            dist = math.hypot((x0 + cx_l) - ideal_x, (y0_grow + cy_l) - ideal_y)
            sc_val = float(area) / (1.0 + dist / max(scale * 1.0, 1.0))
            if sc_val > fb_best_score:
                fb_best_score = sc_val
                fb_best = lbl
        if fb_best > 0:
            best_cx_local = float(fb_cents[fb_best][0])
            best_cy_local = float(fb_cents[fb_best][1])
            seed_mask_local = (fb_lbls == fb_best).astype(np.uint8) * 255

    if seed_mask_local is None:
        orig_rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        return orig_rgb, Image.new("L", (img_w, img_h), 0), False

    # 5. シードから「前景かつ非肌・非緑服」の三つ編み本体＋毛先を連結成分で領域成長
    braid_cand = (fg_mask & (~skin_protect) & (~green_mask)).astype(np.uint8) * 255
    # 横・縦の暴走防止コリドー（留め具を中心に三つ編み幅＋毛先長さの範囲内）
    corridor = np.zeros_like(braid_cand)
    cx0 = max(0, int(round(best_cx_local - 0.55 * scale)))
    cx1 = min(braid_cand.shape[1], int(round(best_cx_local + 0.65 * scale)))
    cy0 = max(0, int(round(best_cy_local - 1.20 * scale)))
    cy1 = min(braid_cand.shape[0], int(round(best_cy_local + 0.95 * scale)))
    corridor[cy0:cy1, cx0:cx1] = 255
    braid_cand = cv2.bitwise_and(braid_cand, corridor)

    # シードと近接する三つ編みピクセルが細い線で途切れないよう軽く閉じてから連結成分抽出
    seed_dil = cv2.dilate(
        seed_mask_local, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1
    )
    braid_cand = cv2.bitwise_or(braid_cand, seed_dil)
    close_k = max(7, int(round(scale * 0.10)) | 1)
    braid_cand = cv2.morphologyEx(
        braid_cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    )

    n_cc, cc_labels = cv2.connectedComponents(braid_cand, connectivity=8)
    seed_cc_ids = set(np.unique(cc_labels[seed_mask_local > 0]).tolist())
    seed_cc_ids.discard(0)

    grown_local = np.zeros_like(braid_cand)
    for cid in seed_cc_ids:
        grown_local[cc_labels == cid] = 255

    # 6. 形状補間（中抜き・ギザギザを Convex Hull で滑らかに中埋めして Telea 滲みを防止）
    ys_g, xs_g = np.where(grown_local > 0)
    if len(xs_g) >= 3:
        pts = np.stack([xs_g, ys_g], axis=1).astype(np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(grown_local, hull, 255)

    # 輪郭の黒線（エッジ）まで綺麗に消すため適度に膨張しつつ、肌（顎・頬）は絶対に侵食しない
    dil_px = max(7, int(round(scale * 0.11)))
    grown_local = cv2.dilate(
        grown_local,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_px * 2 + 1, dil_px * 2 + 1)),
        iterations=1,
    )
    grown_local[skin_protect] = 0

    mask_np = np.zeros((img_h, img_w), dtype=np.uint8)
    mask_np[y0_grow:y1, x0:x1] = grown_local
    mask_np[face_protect > 0] = 0

    # OpenCV Telea で反対側の三つ編み・赤留め具を事前消去
    telea_bgr = cv2.inpaint(img_bgr, mask_np, inpaintRadius=11, flags=cv2.INPAINT_TELEA)
    erase_guided = Image.fromarray(cv2.cvtColor(telea_bgr, cv2.COLOR_BGR2RGB))

    erase_mask_img = Image.fromarray(mask_np, mode="L")
    if mask_blur_radius > 0:
        erase_mask_img = erase_mask_img.filter(ImageFilter.GaussianBlur(radius=float(mask_blur_radius)))

    return erase_guided, erase_mask_img, True


def _build_yolo_erase_guide(
    img_bgr: np.ndarray,
    yolo_model,
    kps: np.ndarray,
    scores: np.ndarray,
    ref_scale: float,
    conf: float = 0.25,
    imgsz: int = 640,
    device: int | str = 0,
    pad_ratio: float = 0.12,
    mask_blur_radius: float = 6.0,
) -> tuple[Image.Image, Image.Image, bool]:
    """
    学習済み `left_braid` YOLO11n の検出 BBox から穴のない滑らかな消去マスクと
    OpenCV `INPAINT_TELEA` 事前消去画像を生成する（目・鼻・口は安全ガードで除外）。
    """
    img_h, img_w = img_bgr.shape[:2]
    res = yolo_model.predict(img_bgr, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    boxes = res.boxes.xyxy.cpu().numpy() if (res.boxes is not None and len(res.boxes) > 0) else np.empty((0, 4))

    if len(boxes) == 0:
        orig_rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        return orig_rgb, Image.new("L", (img_w, img_h), 0), False

    mask_np = np.zeros((img_h, img_w), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        bw = max(4.0, float(x2 - x1))
        bh = max(4.0, float(y2 - y1))
        cx = int(round(0.5 * (x1 + x2)))
        # 髪留めの下に広がる毛先が楕円の丸みからハミ出ないよう、下方向を +25% 伸ばした丸カプセルにする
        top_y = int(round(y1 - bh * 0.08))
        bot_y = int(round(y2 + bh * 0.26))
        thickness = max(12, int(round(bw * (1.0 + pad_ratio * 2.0))))
        r_cap = max(4, thickness // 2)
        p1_y = min(bot_y, top_y + r_cap)
        p2_y = max(p1_y, bot_y - r_cap)
        cv2.line(mask_np, (cx, p1_y), (cx, p2_y), 255, thickness=thickness)

    # 目・鼻・口を安全ガードでマスクから除外
    if kps is not None and len(kps) > 0:
        kp, sc = kps[0], scores[0]
        for e_idx, r_mult in ((KP["left_eye"], 0.28), (KP["right_eye"], 0.28), (KP["nose"], 0.28)):
            if sc[e_idx] >= 0.25:
                cv2.circle(
                    mask_np,
                    (int(round(kp[e_idx][0])), int(round(kp[e_idx][1]))),
                    max(8, int(round(ref_scale * r_mult))),
                    0,
                    thickness=-1,
                )
        if sc[KP["nose"]] >= 0.25:
            cv2.circle(
                mask_np,
                (int(round(kp[KP["nose"]][0])), int(round(kp[KP["nose"]][1] + 0.42 * ref_scale))),
                max(10, int(round(ref_scale * 0.30))),
                0,
                thickness=-1,
            )

    telea_bgr = cv2.inpaint(img_bgr, mask_np, inpaintRadius=11, flags=cv2.INPAINT_TELEA)
    erase_guided = Image.fromarray(cv2.cvtColor(telea_bgr, cv2.COLOR_BGR2RGB))
    erase_mask_img = Image.fromarray(mask_np, mode="L")
    if mask_blur_radius > 0:
        erase_mask_img = erase_mask_img.filter(ImageFilter.GaussianBlur(radius=float(mask_blur_radius)))

    return erase_guided, erase_mask_img, True


def prepare_braid_inpaint_batch(
    items_df: pd.DataFrame,
    wholebody,
    output_dir: str,
    side: str = "right",
    stamp_png_path: str | None = None,
    generate_erase_mask: bool = True,
    erase_yolo_weights: str | None = None,
    erase_yolo_conf: float = 0.25,
    erase_yolo_device: int | str = 0,
    length_mult: float = 1.65,
    width_mult: float = 0.26,
    mask_dilate_mult: float = 0.22,
    mask_blur_radius: float = 6.0,
    max_items: int | None = None,
) -> pd.DataFrame:
    """
    `fix_braid_only` 等の対象画像群に対し、
      - Pass 1 (反対側消去): `erase_guided/<name>.png` (Telea 事前消去) + `erase_masks/<name>_erase_mask.png`
      - Pass 2 (正解側付与): `guided/<name>.png` (カラーヒント/スタンプ) + `masks/<name>_mask.png`
    を一括生成する。
    `erase_yolo_weights` に学習済み `braid_left_yolo11n_best.pt` を渡すと YOLO11n で高精度に Pass 1 消去マスクを生成する。
    """
    out_root = Path(output_dir)
    guided_dir = out_root / "guided"
    mask_dir = out_root / "masks"
    erase_guided_dir = out_root / "erase_guided"
    erase_mask_dir = out_root / "erase_masks"
    for _d in (guided_dir, mask_dir, erase_guided_dir, erase_mask_dir):
        _d.mkdir(parents=True, exist_ok=True)

    erase_yolo_model = None
    if generate_erase_mask and erase_yolo_weights and Path(erase_yolo_weights).is_file():
        from ultralytics import YOLO

        erase_yolo_model = YOLO(str(erase_yolo_weights))
        print(f"🎯 Pass 1 消去マスクに学習済み YOLO を使用します: {erase_yolo_weights}")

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
                    "erase_guided_path": "",
                    "erase_mask_path": "",
                    "erase_found_red": False,
                    "x_top": None,
                    "y_top": None,
                    "head_scale": None,
                }
            )
            continue

        rgb_arr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        base_rgb = Image.fromarray(rgb_arr)

        hair_rgb = _sample_local_hair_rgb(rgb_arr, anchor["x_top"], anchor["y_top"], anchor["scale"])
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

        eg_path_str = ""
        em_path_str = ""
        found_red = False
        if generate_erase_mask:
            if erase_yolo_model is not None:
                eg_img, em_img, found_red = _build_yolo_erase_guide(
                    img_bgr=img_bgr,
                    yolo_model=erase_yolo_model,
                    kps=kps,
                    scores=scores,
                    ref_scale=anchor["scale"],
                    conf=erase_yolo_conf,
                    device=erase_yolo_device,
                    mask_blur_radius=mask_blur_radius,
                )
            else:
                eg_img, em_img, found_red = _build_opposite_braid_erase_guide(
                    img_bgr=img_bgr,
                    kps=kps,
                    scores=scores,
                    orientation=ori,
                    correct_side=side,
                    ref_scale=anchor["scale"],
                    hair_rgb=hair_rgb,
                    mask_blur_radius=mask_blur_radius,
                )
            if eg_img is not None and em_img is not None:
                eg_path = erase_guided_dir / f"{stem}.png"
                em_path = erase_mask_dir / f"{stem}_erase_mask.png"
                eg_img.save(eg_path)
                em_img.save(em_path)
                eg_path_str = str(eg_path)
                em_path_str = str(em_path)

        rows.append(
            {
                "file_name": fname,
                "file_path": fpath,
                "orientation": ori,
                "mode": mode_name,
                "status": "ok",
                "guided_path": str(g_path),
                "mask_path": str(m_path),
                "erase_guided_path": eg_path_str,
                "erase_mask_path": em_path_str,
                "erase_found_red": bool(found_red),
                "x_top": round(anchor["x_top"], 1),
                "y_top": round(anchor["y_top"], 1),
                "head_scale": round(anchor["scale"], 1),
            }
        )

    res_df = pd.DataFrame(rows)
    ok_cnt = int((res_df["status"] == "ok").sum()) if len(res_df) > 0 else 0
    red_cnt = int(res_df["erase_found_red"].sum()) if "erase_found_red" in res_df.columns else 0
    print(
        f"✅ 三つ編み Inpaint ガイド生成完了 ({mode_name}): {ok_cnt}/{len(res_df)} 枚 "
        f"| 反対側赤留め具検出: {red_cnt} 枚 -> {out_root}"
    )
    return res_df


def _pil_to_b64_jpeg(path: str, max_side: int = 340) -> str:
    if not path or not Path(path).is_file():
        return ""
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
    title: str = "Braid Inpaint Guide Preview (Erase Pass 1 + Add Pass 2)",
    max_items: int = 120,
) -> str:
    """元画像 / 反対側消去ガイド / 消去マスク / 正解側カラーヒント / 付与マスクのプレビュー HTML を生成する。"""
    ok_df = prep_df[prep_df["status"] == "ok"].head(max_items)
    cards = []
    for r in ok_df.itertuples(index=False):
        found_red = bool(getattr(r, "erase_found_red", False))
        cards.append(
            {
                "file_name": str(r.file_name),
                "ori": str(r.orientation),
                "found_red": found_red,
                "info": (
                    f"mode={r.mode} | anchor=({r.x_top}, {r.y_top}) | scale={r.head_scale} | "
                    f"反対側赤留め具={'検出あり' if found_red else 'なし(Pass1スキップ)'}"
                ),
                "orig": _pil_to_b64_jpeg(str(r.file_path)),
                "erase_guided": _pil_to_b64_jpeg(str(getattr(r, "erase_guided_path", ""))),
                "erase_mask": _pil_to_b64_jpeg(str(getattr(r, "erase_mask_path", ""))),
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
  .list {{ display:flex; flex-direction:column; gap:14px; padding:14px; max-width:1480px; margin:0 auto; }}
  .row {{ background:#1b1f29; border:1px solid #2b3242; border-radius:10px; padding:10px; }}
  .meta {{ font-size:12px; color:#9aa5b5; margin-bottom:8px; }}
  .meta b {{ color:#e8ecf2; }}
  .tag-red {{ background:#da3633; color:#fff; padding:1px 6px; border-radius:4px; font-size:11px; margin-left:6px; }}
  .grid5 {{ display:grid; grid-template-columns:repeat(5, 1fr); gap:8px; }}
  .pane {{ background:#0b0d12; border-radius:6px; overflow:hidden; text-align:center; }}
  .pane span {{ display:block; font-size:11px; color:#8b949e; padding:4px 2px; }}
  .pane img {{ width:100%; max-height:310px; object-fit:contain; }}
</style>
</head>
<body>
<header>
  <b>{safe_title}</b>
  <span style="margin-left:auto;font-size:12px;color:#9aa5b5;">表示: {len(cards)} 枚（Pass1 消去 denoise: 0.65〜0.75 / Pass2 付与 denoise: 0.58〜0.68）</span>
</header>
<main class="list" id="list"></main>
<script>
const DATA = {data_json};
const list = document.getElementById("list");
for (const d of DATA) {{
  const el = document.createElement("div");
  el.className = "row";
  el.innerHTML = `
    <div class="meta"><b>${{d.file_name}}</b> | ${{d.ori}} | ${{d.info}}${{d.found_red ? '<span class="tag-red">反対側赤検出</span>' : ''}}</div>
    <div class="grid5">
      <div class="pane"><span>1. 元画像</span><img src="${{d.orig}}" loading="lazy"/></div>
      <div class="pane"><span>2. Pass1 反対側消去 (Telea)</span><img src="${{d.erase_guided}}" loading="lazy"/></div>
      <div class="pane"><span>3. Pass1 消去マスク</span><img src="${{d.erase_mask}}" loading="lazy"/></div>
      <div class="pane"><span>4. Pass2 正解側ヒント</span><img src="${{d.guided}}" loading="lazy"/></div>
      <div class="pane"><span>5. Pass2 付与マスク</span><img src="${{d.mask}}" loading="lazy"/></div>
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

