"""Right-side / asymmetric accessory consistency inspector for maniol-elvish.

Detects and audits 3 character-specific asymmetric accessories using:
- rtmlib WholeBody (133 keypoints) for bone-normalized ROI extraction
- DINOv2-base embeddings + lightweight HSV color/contrast statistics
- Per-part binary LogisticRegression detectors trained from fast HTML ROI labeling

Golden specification (character's own left/right):
1. Armband: character's LEFT upper arm ONLY (right arm forbidden)
2. Side braid: character's RIGHT cheek side ONLY (with red hair tie)
3. Pouch: character's LEFT hip ONLY (single-side, right hip forbidden)
"""

from __future__ import annotations

import base64
import copy
import hashlib
import html as html_lib
import io
import json
import math
import os
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold

from .pose_variables import KP, _select_primary_person

DEFAULT_RIGHT_ORIENTATIONS: list[str] = [
    "side_right",
    "three_quarter_right",
    "looking_back_right",
]

DEFAULT_ACCESSORY_THRESHOLDS: dict[str, float] = {
    "armband": 0.50,
    "braid": 0.50,
    "pouch": 0.50,
}

ROI_SLOTS: tuple[str, ...] = (
    "arm_left",
    "arm_right",
    "braid_right",
    "braid_left",
    "pouch_left",
    "pouch_right",
)

SLOT_TO_PART: dict[str, str] = {
    "arm_left": "armband",
    "arm_right": "armband",
    "braid_right": "braid",
    "braid_left": "braid",
    "pouch_left": "pouch",
    "pouch_right": "pouch",
}


def _warp_rotated_roi(
    img_bgr: np.ndarray,
    center: tuple[float, float],
    angle_deg: float,
    box_w: float,
    box_h: float,
    out_size: int = 128,
) -> np.ndarray:
    """
    指定中心・角度・幅高さの矩形領域を、回転正規化して `(out_size, out_size, 3)` で切り出す。
    """
    cx, cy = float(center[0]), float(center[1])
    bw = max(float(box_w), 8.0)
    bh = max(float(box_h), 8.0)

    # 中心を原点へ -> -angle_deg 回転 -> (out_size/bw, out_size/bh) スケール -> 出力中心へ
    rad = math.radians(-angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    sx = out_size / bw
    sy = out_size / bh

    m00 = cos_a * sx
    m01 = -sin_a * sx
    m10 = sin_a * sy
    m11 = cos_a * sy
    tx = out_size * 0.5 - (m00 * cx + m01 * cy)
    ty = out_size * 0.5 - (m10 * cx + m11 * cy)

    M = np.array([[m00, m01, tx], [m10, m11, ty]], dtype=np.float32)
    roi = cv2.warpAffine(
        img_bgr,
        M,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return roi


def _in_bounds(pt: np.ndarray, w: int, h: int, margin: float = -10.0) -> bool:
    return (margin <= pt[0] <= w - margin) and (margin <= pt[1] <= h - margin)


def extract_accessory_rois(
    img_bgr: np.ndarray,
    kpts,
    scores,
    kpt_thr: float = 0.35,
    roi_size: int = 128,
) -> dict[str, dict]:
    """
    COCO WholeBody キーポイントから 6 つのボーン正規化 ROI を抽出する。

    Returns
    -------
    dict[slot_name, dict]
        各スロットにつき:
        - `visible`: bool
        - `roi_bgr`: np.ndarray (roi_size, roi_size, 3) or None
        - `center`: (cx, cy) or None
        - `scale`: float (基準ボーン長 / 顔幅 / 腰幅)
        - `kpt_score`: float
    """
    h, w = img_bgr.shape[:2]
    p, s = _select_primary_person(kpts, scores, kpt_thr=kpt_thr)

    empty = {
        slot: {
            "visible": False,
            "roi_bgr": None,
            "center": None,
            "scale": 0.0,
            "kpt_score": 0.0,
        }
        for slot in ROI_SLOTS
    }
    if p is None or s is None:
        return empty

    def valid(name: str, thr: float | None = None) -> bool:
        idx = KP[name]
        t = kpt_thr if thr is None else thr
        return float(s[idx]) >= t and _in_bounds(p[idx], w, h)

    def pt(name: str) -> np.ndarray:
        return p[KP[name]].astype(np.float32)

    def sc(name: str) -> float:
        return float(s[KP[name]])

    out = copy.deepcopy(empty)

    # ------------------------------------------------------------------
    # 1. 上腕 ROI (arm_left, arm_right): shoulder -> elbow を縦軸に回転正規化
    # ------------------------------------------------------------------
    for side, sh_name, el_name in (
        ("arm_left", "left_shoulder", "left_elbow"),
        ("arm_right", "right_shoulder", "right_elbow"),
    ):
        if valid(sh_name) and valid(el_name):
            sh, el = pt(sh_name), pt(el_name)
            vec = el - sh
            bone_len = float(np.linalg.norm(vec))
            if bone_len >= 16.0:
                # 軸が下向き (+y) になる角度を算出
                angle_deg = math.degrees(math.atan2(vec[1], vec[0])) - 90.0
                center = sh + vec * 0.48
                box_w = bone_len * 0.95
                box_h = bone_len * 1.15
                roi = _warp_rotated_roi(
                    img_bgr, (center[0], center[1]), angle_deg, box_w, box_h, out_size=roi_size
                )
                out[side] = {
                    "visible": True,
                    "roi_bgr": roi,
                    "center": (float(center[0]), float(center[1])),
                    "scale": bone_len,
                    "kpt_score": min(sc(sh_name), sc(el_name)),
                }

    # ------------------------------------------------------------------
    # 2. 頬下・三つ編み ROI (braid_right, braid_left): 顔幅スケールで切り出し
    # ------------------------------------------------------------------
    face_pts = [pt(n) for n in ("nose", "left_eye", "right_eye", "left_ear", "right_ear") if valid(n, thr=0.25)]
    if len(face_pts) >= 2:
        # 顔スケール推定
        dists = []
        if valid("left_eye", 0.25) and valid("right_eye", 0.25):
            dists.append(float(np.linalg.norm(pt("left_eye") - pt("right_eye"))) * 2.2)
        if valid("left_ear", 0.25) and valid("right_ear", 0.25):
            dists.append(float(np.linalg.norm(pt("left_ear") - pt("right_ear"))) * 1.1)
        if valid("left_shoulder", 0.25) and valid("right_shoulder", 0.25):
            dists.append(float(np.linalg.norm(pt("left_shoulder") - pt("right_shoulder"))) * 0.75)
        if not dists:
            arr = np.vstack(face_pts)
            dists.append(max(float(arr[:, 0].max() - arr[:, 0].min()), 40.0) * 1.5)
        face_scale = max(float(np.median(dists)), 40.0)

        for side, ear_name, eye_name, sh_name in (
            ("braid_right", "right_ear", "right_eye", "right_shoulder"),
            ("braid_left", "left_ear", "left_eye", "left_shoulder"),
        ):
            anchor = None
            k_score = 0.0
            if valid(ear_name, 0.25):
                anchor = pt(ear_name)
                k_score = sc(ear_name)
                if valid(sh_name, 0.25):
                    # 耳と肩の間（頬下〜鎖骨付近）に中心を寄せる
                    center = anchor * 0.55 + pt(sh_name) * 0.45
                else:
                    center = anchor + np.array([0.0, face_scale * 0.55], dtype=np.float32)
            elif valid(eye_name, 0.25):
                anchor = pt(eye_name)
                k_score = sc(eye_name)
                center = anchor + np.array([0.0, face_scale * 0.65], dtype=np.float32)

            if anchor is not None:
                box_sz = face_scale * 1.15
                roi = _warp_rotated_roi(
                    img_bgr, (center[0], center[1]), 0.0, box_sz, box_sz, out_size=roi_size
                )
                out[side] = {
                    "visible": True,
                    "roi_bgr": roi,
                    "center": (float(center[0]), float(center[1])),
                    "scale": face_scale,
                    "kpt_score": k_score,
                }

    # ------------------------------------------------------------------
    # 3. 腰・ポーチ ROI (pouch_left, pouch_right): 腰キーポイント周辺
    # ------------------------------------------------------------------
    hip_scale = None
    if valid("left_hip", 0.30) and valid("right_hip", 0.30):
        hip_scale = float(np.linalg.norm(pt("left_hip") - pt("right_hip")))
    if hip_scale is None or hip_scale < 25.0:
        if valid("left_shoulder", 0.30) and valid("right_shoulder", 0.30):
            hip_scale = float(np.linalg.norm(pt("left_shoulder") - pt("right_shoulder"))) * 0.85
    if hip_scale is not None and hip_scale >= 20.0:
        box_sz = max(hip_scale * 1.45, 64.0)
        for side, hip_name in (("pouch_left", "left_hip"), ("pouch_right", "right_hip")):
            if valid(hip_name, 0.30):
                hc = pt(hip_name)
                # ベルト〜太もも付け根にかけてポーチがぶら下がるため、やや下にオフセット
                center = hc + np.array([0.0, box_sz * 0.08], dtype=np.float32)
                roi = _warp_rotated_roi(
                    img_bgr, (center[0], center[1]), 0.0, box_sz, box_sz, out_size=roi_size
                )
                out[side] = {
                    "visible": True,
                    "roi_bgr": roi,
                    "center": (float(center[0]), float(center[1])),
                    "scale": hip_scale,
                    "kpt_score": sc(hip_name),
                }

    return out


def extract_roi_color_stats(roi_bgr: np.ndarray) -> np.ndarray:
    """
    maniol-elvish 固有の視覚シグナル（濃茶バンド・白ギザギザ模様・赤留め具・茶革ポーチ）を
    捉える 8 次元の軽量色・コントラスト統計ベクトルを算出する。
    """
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    total = float(roi_bgr.shape[0] * roi_bgr.shape[1])

    # 1. 濃茶（腕飾りベース / 革ベルト・ポーチの影）
    dark_brown = ((h_ch <= 28) & (s_ch >= 50) & (v_ch >= 20) & (v_ch <= 115)).sum() / total
    # 2. 明茶（革ポーチ本体）
    warm_brown = ((h_ch >= 5) & (h_ch <= 25) & (s_ch >= 90) & (v_ch >= 80) & (v_ch <= 200)).sum() / total
    # 3. 高輝度白（腕飾りの白ギザギザ模様）
    bright_white = ((s_ch <= 35) & (v_ch >= 210)).sum() / total
    # 4. 赤留め具（三つ編みの赤い帯）
    red_tie = (((h_ch <= 10) | (h_ch >= 165)) & (s_ch >= 110) & (v_ch >= 60) & (v_ch <= 220)).sum() / total
    # 5. 緑チュニック（背景・衣服比率の基準）
    green_cloth = ((h_ch >= 35) & (h_ch <= 85) & (s_ch >= 60) & (v_ch >= 35)).sum() / total
    # 6. 髪色（ライトブラウン・オレンジ系）
    hair_tone = ((h_ch >= 8) & (h_ch <= 26) & (s_ch >= 45) & (s_ch <= 165) & (v_ch >= 140)).sum() / total

    # 7-8. 水平・垂直エッジ強度（腕飾りのギザギザ帯やポーチ輪郭の指標）
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)).mean()
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)).mean()

    return np.array(
        [dark_brown, warm_brown, bright_white, red_tie, green_cloth, hair_tone, gx, gy],
        dtype=np.float32,
    )


def extract_or_load_accessory_roi_features(
    items_df: pd.DataFrame,
    cache_dir: str,
    pose_model,
    embedder,
    kpt_thr: float = 0.35,
    roi_size: int = 128,
    force_recompute: bool = False,
    cache_prefix: str = "accessory_rois",
    progress_every: int = 100,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    対象画像群から 6 ROI の切り出し・DINOv2 特徴・色統計を一括抽出し、`cache_dir` に保存する。
    各 ROI サムネイルは `cache_dir/roi_thumbs/` に保存し、HTML ラベリング UI で再利用する。

    Returns
    -------
    roi_df : pd.DataFrame
        1 行 = 1 可視 ROI（`image_id`, `file_name`, `file_path`, `slot`, `part_type`, `roi_path`, `scale`, `kpt_score` 等）
    roi_embs : np.ndarray (M, D)
    roi_color_feats : np.ndarray (M, 8)
    """
    cache_root = Path(cache_dir)
    thumb_dir = cache_root / f"{cache_prefix}_thumbs"
    cache_csv = cache_root / f"{cache_prefix}_table.csv"
    cache_npz = cache_root / f"{cache_prefix}_feats.npz"
    cache_meta = cache_root / f"{cache_prefix}_meta.json"

    cache_root.mkdir(parents=True, exist_ok=True)
    thumb_dir.mkdir(parents=True, exist_ok=True)

    file_paths = items_df["file_path"].astype(str).tolist()
    image_ids = items_df["image_id"].astype(str).tolist()
    fast_keys = [f"{iid}:{os.path.getsize(p)}" for iid, p in zip(image_ids, file_paths)]

    if not force_recompute and cache_csv.is_file() and cache_npz.is_file() and cache_meta.is_file():
        meta = json.loads(cache_meta.read_text(encoding="utf-8"))
        if set(fast_keys).issubset(set(meta.get("fast_keys", []))):
            roi_df = pd.read_csv(cache_csv, encoding="utf-8-sig")
            with np.load(cache_npz, allow_pickle=False) as d:
                roi_embs = d["roi_embs"].astype(np.float32)
                roi_colors = d["roi_colors"].astype(np.float32)
            # 対象 image_id のみへ絞り込み
            target_set = set(image_ids)
            keep_mask = roi_df["image_id"].astype(str).isin(target_set).to_numpy()
            roi_df = roi_df[keep_mask].reset_index(drop=True)
            roi_embs = roi_embs[keep_mask]
            roi_colors = roi_colors[keep_mask]
            print(
                f"✅ ROI キャッシュから読み込みました: {len(roi_df)} ROIs "
                f"(対象画像 {len(items_df)} 枚)"
            )
            return roi_df, roi_embs, roi_colors

    rows = []
    emb_list = []
    color_list = []
    n_total = len(items_df)
    t0 = time.perf_counter()

    for idx, row in enumerate(items_df.itertuples(index=False), start=1):
        fpath = str(row.file_path)
        iid = str(row.image_id)
        ori = str(getattr(row, "label_orientation", ""))
        frm = str(getattr(row, "label_framing", ""))
        leaf = str(getattr(row, "leaf_path", getattr(row, "final_leaf", "")))

        raw_bytes = Path(fpath).read_bytes()
        img_bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            continue

        kpts, scores = pose_model(img_bgr)
        rois = extract_accessory_rois(
            img_bgr, kpts, scores, kpt_thr=kpt_thr, roi_size=roi_size
        )

        img_hash = hashlib.md5(iid.encode("utf-8")).hexdigest()[:10]
        for slot in ROI_SLOTS:
            info = rois[slot]
            if not info["visible"] or info["roi_bgr"] is None:
                continue
            roi_bgr = info["roi_bgr"]
            emb = embedder.embed(roi_bgr).astype(np.float32)
            cstats = extract_roi_color_stats(roi_bgr)

            roi_fname = f"{img_hash}_{slot}.jpg"
            roi_path = thumb_dir / roi_fname
            cv2.imwrite(str(roi_path), roi_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

            rows.append(
                {
                    "roi_id": f"{iid}::{slot}",
                    "image_id": iid,
                    "file_name": str(row.file_name),
                    "file_path": fpath,
                    "orientation": ori,
                    "framing": frm,
                    "leaf_path": leaf,
                    "slot": slot,
                    "part_type": SLOT_TO_PART[slot],
                    "roi_path": str(roi_path),
                    "scale": round(float(info["scale"]), 2),
                    "kpt_score": round(float(info["kpt_score"]), 4),
                    "brown_ratio": round(float(cstats[0] + cstats[1]), 4),
                    "red_ratio": round(float(cstats[3]), 4),
                }
            )
            emb_list.append(emb)
            color_list.append(cstats)

        if progress_every and (idx % progress_every == 0 or idx == n_total):
            elapsed = time.perf_counter() - t0
            rate = idx / max(elapsed, 1e-6)
            eta = (n_total - idx) / max(rate, 1e-6)
            print(
                f"  ROI 抽出進捗: {idx}/{n_total} 枚 ({len(rows)} ROIs | "
                f"{elapsed:.1f}s 経過, 残り約 {eta:.0f}s)"
            )

    roi_df = pd.DataFrame(rows)
    roi_embs = np.vstack(emb_list).astype(np.float32) if emb_list else np.zeros((0, 768), dtype=np.float32)
    roi_colors = np.vstack(color_list).astype(np.float32) if color_list else np.zeros((0, 8), dtype=np.float32)

    roi_df.to_csv(cache_csv, index=False, encoding="utf-8-sig")
    np.savez_compressed(cache_npz, roi_embs=roi_embs, roi_colors=roi_colors)
    cache_meta.write_text(
        json.dumps(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "n_images": n_total,
                "n_rois": len(roi_df),
                "fast_keys": fast_keys,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"💾 ROI キャッシュ保存完了: {len(roi_df)} ROIs ({cache_npz})")
    return roi_df, roi_embs, roi_colors


def show_roi_preview(
    image_path: str,
    pose_model,
    kpt_thr: float = 0.35,
    roi_size: int = 128,
) -> None:
    """任意の 1 枚に対して、元画像＋抽出された 6 ROI を並べて可視化確認する。"""
    raw = Path(image_path).read_bytes()
    img_bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img_bgr is not None, f"画像読み込み失敗: {image_path}"
    kpts, scores = pose_model(img_bgr)
    rois = extract_accessory_rois(img_bgr, kpts, scores, kpt_thr=kpt_thr, roi_size=roi_size)

    fig, axes = plt.subplots(1, 7, figsize=(18, 3.4))
    axes[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    axes[0].set_title(Path(image_path).name[:24], fontsize=8)
    axes[0].axis("off")

    for i, slot in enumerate(ROI_SLOTS, start=1):
        ax = axes[i]
        info = rois[slot]
        if info["visible"] and info["roi_bgr"] is not None:
            ax.imshow(cv2.cvtColor(info["roi_bgr"], cv2.COLOR_BGR2RGB))
            ax.set_title(f"{slot}\nsc={info['kpt_score']:.2f} sz={info['scale']:.0f}", fontsize=8)
        else:
            ax.text(0.5, 0.5, "OCCLUDED /\nNOT VISIBLE", ha="center", va="center", fontsize=8)
            ax.set_title(slot, fontsize=8)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def export_roi_labeling_html(
    roi_df: pd.DataFrame,
    output_html: str,
    part_type: str,
    max_items: int = 90,
    seed: int = 42,
) -> str:
    """
    指定パーツ (`armband` / `braid` / `pouch`) の ROI をブラウザ上で 1 クリックラベリング
    (`1: あり` / `0: なし` / `skip: 不明`) し、`roi_labels_{part_type}.csv` を出力する HTML を生成する。
    左右スロットから均等にサンプリングしてバランス良い教師データを作りやすくする。
    """
    sub = roi_df[roi_df["part_type"] == part_type].copy()
    if len(sub) == 0:
        raise ValueError(f"part_type={part_type} の ROI が 0 件です。")

    # スロット（左右）から均等に抽出
    slots = sorted(sub["slot"].unique().tolist())
    per_slot = max(1, max_items // max(len(slots), 1))
    picked = []
    for sl in slots:
        grp = sub[sub["slot"] == sl]
        n_take = min(len(grp), per_slot)
        picked.append(grp.sample(n=n_take, random_state=seed))
    sample_df = pd.concat(picked, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    cards = []
    for idx, row in enumerate(sample_df.itertuples(index=False)):
        b64 = ""
        try:
            b64 = "data:image/jpeg;base64," + base64.b64encode(Path(row.roi_path).read_bytes()).decode("ascii")
        except Exception:
            pass
        cards.append(
            {
                "id": idx,
                "roi_id": str(row.roi_id),
                "file_name": str(row.file_name),
                "slot": str(row.slot),
                "orientation": str(row.orientation),
                "img": b64,
            }
        )

    part_desc = {
        "armband": "腕飾り（茶＋白ギザギザ帯）が写っていれば「あり (1)」、無ければ「なし (0)」",
        "braid": "赤い留め具付きのサイド三つ編みが写っていれば「あり (1)」、無ければ「なし (0)」",
        "pouch": "茶色の革ポーチが写っていれば「あり (1)」、無ければ「なし (0)」",
    }.get(part_type, "対象アイテムが写っていれば 1、無ければ 0")

    data_json = json.dumps(cards, ensure_ascii=False)
    safe_title = html_lib.escape(f"ROI Labeling: {part_type}")
    safe_desc = html_lib.escape(part_desc)

    html_doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<title>{safe_title}</title>
<style>
  :root {{ --bg:#12141a; --card:#1b1f29; --fg:#e8ecf2; --muted:#9aa5b5; --yes:#4cd97b; --no:#ff6b6b; --skip:#6c7789; --border:#2b3242; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:var(--bg); color:var(--fg); }}
  header {{ position:sticky; top:0; z-index:20; background:#161922ee; border-bottom:1px solid var(--border); padding:12px 18px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; }}
  header h1 {{ font-size:16px; margin:0; }}
  .desc {{ font-size:12px; color:var(--muted); width:100%; }}
  button {{ border:none; border-radius:6px; padding:7px 12px; font-weight:700; cursor:pointer; font-size:12px; }}
  .btn-export {{ background:#4ea1ff; color:#0b1018; }}
  .stats {{ margin-left:auto; font-size:12px; color:var(--muted); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(190px, 1fr)); gap:12px; padding:16px; }}
  .card {{ background:var(--card); border:2px solid var(--border); border-radius:10px; overflow:hidden; display:flex; flex-direction:column; }}
  .card.lbl-1 {{ border-color:var(--yes); }}
  .card.lbl-0 {{ border-color:var(--no); }}
  .card.lbl-skip {{ border-color:var(--skip); opacity:0.55; }}
  .card img {{ width:100%; aspect-ratio:1/1; object-fit:contain; background:#0b0d12; }}
  .meta {{ padding:8px; font-size:11px; color:var(--muted); word-break:break-all; }}
  .btns {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:4px; padding:0 8px 8px; }}
  .b1 {{ background:#223d2c; color:var(--yes); }}
  .b0 {{ background:#422327; color:var(--no); }}
  .bs {{ background:#262b36; color:var(--muted); }}
  .card.lbl-1 .b1 {{ background:var(--yes); color:#061a0e; }}
  .card.lbl-0 .b0 {{ background:var(--no); color:#1a0a0a; }}
  .card.lbl-skip .bs {{ background:var(--skip); color:#fff; }}
</style>
</head>
<body>
<header>
  <h1>{safe_title} ({len(cards)} ROIs)</h1>
  <button class="btn-export" id="exportBtn">ラベル CSV 出力 (0/{len(cards)})</button>
  <span class="stats" id="statsText"></span>
  <div class="desc">{safe_desc}</div>
</header>
<main class="grid" id="grid"></main>
<script>
const DATA = {data_json};
const PART = "{part_type}";
const labels = {{}};
const grid = document.getElementById("grid");
const exportBtn = document.getElementById("exportBtn");
const statsText = document.getElementById("statsText");

function updateStats() {{
  let c1 = 0, c0 = 0, cs = 0;
  for (const v of Object.values(labels)) {{
    if (v === "1") c1++; else if (v === "0") c0++; else cs++;
  }}
  const done = c1 + c0 + cs;
  exportBtn.textContent = `ラベル CSV 出力 (${{done}}/${{DATA.length}})`;
  statsText.textContent = `あり(1): ${{c1}} | なし(0): ${{c0}} | skip: ${{cs}}`;
}}

for (const d of DATA) {{
  const card = document.createElement("div");
  card.className = "card";
  card.innerHTML = `
    <img src="${{d.img}}" />
    <div class="meta"><b>${{d.slot}}</b> (${{d.orientation}})<br/>${{d.file_name}}</div>
    <div class="btns">
      <button class="b1">あり (1)</button>
      <button class="b0">なし (0)</button>
      <button class="bs">skip</button>
    </div>
  `;
  const setLbl = (v) => {{
    labels[d.roi_id] = v;
    card.className = "card lbl-" + v;
    updateStats();
  }};
  card.querySelector(".b1").onclick = () => setLbl("1");
  card.querySelector(".b0").onclick = () => setLbl("0");
  card.querySelector(".bs").onclick = () => setLbl("skip");
  grid.appendChild(card);
}}

exportBtn.onclick = () => {{
  const rows = [["roi_id","part_type","slot","file_name","label"]];
  for (const d of DATA) {{
    if (!(d.roi_id in labels)) continue;
    rows.push([d.roi_id, PART, d.slot, d.file_name, labels[d.roi_id]]);
  }}
  const csv = "\\uFEFF" + rows.map(r => r.map(v => `"${{String(v).replace(/"/g, '""')}}"`).join(",")).join("\\n");
  const blob = new Blob([csv], {{ type: "text/csv;charset=utf-8;" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `roi_labels_${{PART}}.csv`;
  a.click();
}};
updateStats();
</script>
</body>
</html>
"""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    print(f"🌐 ROI ラベリング HTML を生成しました: {out} ({len(cards)} ROIs)")
    return str(out)


def _combine_roi_features(embs: np.ndarray, colors: np.ndarray, color_weight: float = 0.5) -> np.ndarray:
    e_norm = embs / np.clip(np.linalg.norm(embs, axis=1, keepdims=True), 1e-8, None)
    c_norm = colors / np.clip(np.linalg.norm(colors, axis=1, keepdims=True), 1e-8, None)
    return np.hstack([e_norm, c_norm * float(color_weight)]).astype(np.float32)


def train_accessory_detectors(
    roi_df: pd.DataFrame,
    roi_embs: np.ndarray,
    roi_colors: np.ndarray,
    label_csvs: dict[str, str],
    model_dir: str | None = None,
    color_weight: float = 0.5,
    random_state: int = 42,
) -> dict:
    """
    `label_csvs = {"armband": "path/to/roi_labels_armband.csv", "braid": ..., "pouch": ...}`
    から各パーツの局所 2 値分類器を 5-fold CV 評価付きで学習する。
    """
    roi_id_to_idx = {str(rid): i for i, rid in enumerate(roi_df["roi_id"].tolist())}
    X_all = _combine_roi_features(roi_embs, roi_colors, color_weight=color_weight)

    detectors: dict[str, object] = {}
    metrics: dict[str, dict] = {}

    for part_type, csv_path in label_csvs.items():
        if not csv_path or not Path(csv_path).is_file():
            print(f"ℹ️ {part_type}: ラベル CSV 未指定/未存在のためスキップ ({csv_path})")
            continue

        ldf = pd.read_csv(csv_path, encoding="utf-8-sig")
        ldf = ldf[ldf["label"].astype(str).isin(["0", "1"])].copy()
        idxs = []
        ys = []
        for r in ldf.itertuples(index=False):
            rid = str(r.roi_id)
            if rid in roi_id_to_idx:
                idxs.append(roi_id_to_idx[rid])
                ys.append(int(r.label))

        if len(ys) < 10 or len(set(ys)) < 2:
            print(f"⚠️ {part_type}: 有効ラベル数が不足しています (n={len(ys)}, classes={set(ys)})")
            continue

        X = X_all[idxs]
        y = np.asarray(ys, dtype=int)
        min_cnt = int(min(np.sum(y == 0), np.sum(y == 1)))
        n_splits = min(5, min_cnt)

        oof_prob = np.zeros(len(y), dtype=np.float32)
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for tr, va in skf.split(X, y):
                    clf_cv = LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced", random_state=random_state)
                    clf_cv.fit(X[tr], y[tr])
                    oof_prob[va] = clf_cv.predict_proba(X[va])[:, 1]
            acc = float(accuracy_score(y, (oof_prob >= 0.5).astype(int)))
            f1 = float(f1_score(y, (oof_prob >= 0.5).astype(int), zero_division=0))
            ap = float(average_precision_score(y, oof_prob))
        else:
            acc = f1 = ap = 0.0

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            final_clf = LogisticRegression(C=5.0, max_iter=1000, class_weight="balanced", random_state=random_state)
            final_clf.fit(X, y)

        detectors[part_type] = final_clf
        metrics[part_type] = {
            "n_samples": int(len(y)),
            "n_pos": int(y.sum()),
            "n_neg": int((y == 0).sum()),
            "cv_acc": round(acc, 4),
            "cv_f1": round(f1, 4),
            "cv_ap": round(ap, 4),
        }
        print(
            f"✅ [{part_type:8s}] n={len(y)} (pos={int(y.sum())}, neg={int((y==0).sum())}) | "
            f"CV acc={acc:.4f}, F1={f1:.4f}, AP={ap:.4f}"
        )

    bundle = {
        "version": "accessory_detectors_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "color_weight": float(color_weight),
        "detectors": detectors,
        "metrics": metrics,
    }
    if model_dir:
        mdir = Path(model_dir)
        mdir.mkdir(parents=True, exist_ok=True)
        out_joblib = mdir / "accessory_detectors.joblib"
        out_meta = mdir / "accessory_detectors_metadata.json"
        joblib.dump(bundle, out_joblib, compress=3)
        out_meta.write_text(
            json.dumps({k: v for k, v in bundle.items() if k != "detectors"}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"💾 パーツ検出器を保存しました: {out_joblib}")
    return bundle


def load_accessory_detectors(model_dir: str) -> dict:
    p = Path(model_dir) / "accessory_detectors.joblib"
    assert p.is_file(), f"モデルが見つかりません: {p}"
    bundle = joblib.load(p)
    for clf in bundle.get("detectors", {}).values():
        if isinstance(clf, LogisticRegression) and not hasattr(clf, "multi_class"):
            clf.multi_class = "deprecated"
    print(f"✅ パーツ検出器を読み込みました: {p} ({list(bundle.get('detectors', {}).keys())})")
    return bundle


def evaluate_golden_accessory_rules(
    probs: dict[str, float | None],
    visible: dict[str, bool],
    orientation: str = "",
    thresholds: dict[str, float] | None = None,
    require_pouch: bool = True,
) -> dict:
    """
    確定したゴールデン仕様（左腕のみ腕飾り・右頬のみ三つ編み・左腰のみポーチ）に基づき、
    1 画像の項目別合否と NG 理由を判定する純粋関数。
    """
    thr = copy.deepcopy(DEFAULT_ACCESSORY_THRESHOLDS)
    if thresholds:
        thr.update(thresholds)

    ng_reasons: list[str] = []

    # 1. 腕飾り（左腕のみ / 右腕厳禁）
    arm_l_vis = bool(visible.get("arm_left", False))
    arm_r_vis = bool(visible.get("arm_right", False))
    p_arm_l = probs.get("arm_left")
    p_arm_r = probs.get("arm_right")
    arm_thr = float(thr["armband"])

    armband_ok = True
    if arm_r_vis and p_arm_r is not None and p_arm_r >= arm_thr:
        armband_ok = False
        ng_reasons.append(f"wrong_right_armband({p_arm_r:.2f})")
    # side_right では左腕が体幹裏で遮蔽されるのが自然なため、左腕可視時のみ欠損チェック
    if arm_l_vis and p_arm_l is not None and p_arm_l < arm_thr and orientation != "side_right":
        armband_ok = False
        ng_reasons.append(f"missing_left_armband({p_arm_l:.2f})")

    # 2. 三つ編み（キャラ右頬側のみ / 左頬側厳禁）
    br_r_vis = bool(visible.get("braid_right", False))
    br_l_vis = bool(visible.get("braid_left", False))
    p_br_r = probs.get("braid_right")
    p_br_l = probs.get("braid_left")
    br_thr = float(thr["braid"])

    braid_ok = True
    if br_r_vis and p_br_r is not None and p_br_r < br_thr:
        braid_ok = False
        ng_reasons.append(f"missing_right_braid({p_br_r:.2f})")
    if br_l_vis and p_br_l is not None and p_br_l >= br_thr and orientation not in ("side_right",):
        braid_ok = False
        ng_reasons.append(f"wrong_left_braid({p_br_l:.2f})")

    # 3. 片側ポーチ（左腰のみ / 右腰厳禁）
    po_l_vis = bool(visible.get("pouch_left", False))
    po_r_vis = bool(visible.get("pouch_right", False))
    p_po_l = probs.get("pouch_left")
    p_po_r = probs.get("pouch_right")
    po_thr = float(thr["pouch"])

    pouch_ok = True
    if po_r_vis and p_po_r is not None and p_po_r >= po_thr:
        pouch_ok = False
        if require_pouch:
            ng_reasons.append(f"wrong_right_pouch({p_po_r:.2f})")
    if po_l_vis and p_po_l is not None and p_po_l < po_thr and orientation != "side_right":
        pouch_ok = False
        if require_pouch:
            ng_reasons.append(f"missing_left_pouch({p_po_l:.2f})")

    pass_core = armband_ok and braid_ok
    pass_all = pass_core and (pouch_ok if require_pouch else True)

    return {
        "pass_all": pass_all,
        "pass_core": pass_core,
        "armband_ok": armband_ok,
        "braid_ok": braid_ok,
        "pouch_ok": pouch_ok,
        "ng_reasons": "; ".join(ng_reasons),
    }


def run_accessory_audit(
    items_df: pd.DataFrame,
    roi_df: pd.DataFrame,
    roi_embs: np.ndarray,
    roi_colors: np.ndarray,
    detector_bundle: dict,
    thresholds: dict[str, float] | None = None,
    require_pouch: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    全対象画像に対してパーツ検出器を推論し、ゴールデン仕様に基づく合格判定と向き別サマリーを返す。
    """
    detectors = detector_bundle.get("detectors", {})
    color_weight = float(detector_bundle.get("color_weight", 0.5))
    X_all = _combine_roi_features(roi_embs, roi_colors, color_weight=color_weight)

    roi_probs = np.full(len(roi_df), np.nan, dtype=np.float32)
    for part_type, clf in detectors.items():
        mask = (roi_df["part_type"] == part_type).to_numpy()
        if np.any(mask):
            roi_probs[mask] = clf.predict_proba(X_all[mask])[:, 1]

    roi_scored = roi_df.copy()
    roi_scored["prob"] = roi_probs

    # image_id ごとに 6 スロットの確率・可視性を集約
    by_img: dict[str, dict] = {}
    for r in roi_scored.itertuples(index=False):
        iid = str(r.image_id)
        entry = by_img.setdefault(iid, {"probs": {}, "vis": {}, "scales": {}})
        entry["vis"][r.slot] = True
        entry["probs"][r.slot] = None if math.isnan(float(r.prob)) else float(r.prob)
        entry["scales"][r.slot] = float(r.scale)

    audit_rows = []
    for row in items_df.itertuples(index=False):
        iid = str(row.image_id)
        ori = str(getattr(row, "label_orientation", ""))
        frm = str(getattr(row, "label_framing", ""))
        leaf = str(getattr(row, "leaf_path", getattr(row, "final_leaf", "")))

        info = by_img.get(iid, {"probs": {}, "vis": {}, "scales": {}})
        judge = evaluate_golden_accessory_rules(
            probs=info["probs"],
            visible=info["vis"],
            orientation=ori,
            thresholds=thresholds,
            require_pouch=require_pouch,
        )

        rec = {
            "image_id": iid,
            "file_name": str(row.file_name),
            "file_path": str(row.file_path),
            "orientation": ori,
            "framing": frm,
            "leaf_path": leaf,
            **judge,
        }
        for slot in ROI_SLOTS:
            rec[f"vis_{slot}"] = bool(info["vis"].get(slot, False))
            p_val = info["probs"].get(slot)
            rec[f"prob_{slot}"] = None if p_val is None else round(float(p_val), 4)
        audit_rows.append(rec)

    audit_df = pd.DataFrame(audit_rows)

    summary_df = (
        audit_df.groupby("orientation")
        .agg(
            total=("image_id", "count"),
            pass_all=("pass_all", "sum"),
            pass_core=("pass_core", "sum"),
            armband_ok=("armband_ok", "sum"),
            braid_ok=("braid_ok", "sum"),
            pouch_ok=("pouch_ok", "sum"),
        )
        .reset_index()
    )
    for col in ("pass_all", "pass_core", "armband_ok", "braid_ok", "pouch_ok"):
        summary_df[f"{col}_pct"] = (summary_df[col] / summary_df["total"] * 100.0).round(1)

    return audit_df, summary_df


def export_accessory_review_html(
    audit_df: pd.DataFrame,
    output_html: str,
    title: str = "Accessory Consistency Audit Review",
    max_items: int = 300,
    thumb_max_width: int = 340,
    jpeg_quality: int = 80,
) -> str:
    """
    `run_accessory_audit` の結果を PASS / NG / 項目別 NG でフィルタしながら
    ブラウザで目視確認できる自己完結型 HTML を生成する。
    """
    work = audit_df.sort_values(["pass_all", "orientation", "file_name"], ascending=[True, True, True]).head(max_items)
    cards = []
    for idx, r in enumerate(work.itertuples(index=False)):
        b64 = ""
        try:
            with Image.open(str(r.file_path)) as im:
                im = im.convert("RGB")
                if im.width > thumb_max_width:
                    nh = max(1, int(im.height * thumb_max_width / im.width))
                    im = im.resize((thumb_max_width, nh), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=jpeg_quality)
                b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            pass

        def fmt(v):
            return "-" if (v is None or (isinstance(v, float) and math.isnan(v))) else f"{float(v):.2f}"

        cards.append(
            {
                "id": idx,
                "file_name": str(r.file_name),
                "leaf": str(r.leaf_path),
                "ori": str(r.orientation),
                "pass_all": bool(r.pass_all),
                "pass_core": bool(r.pass_core),
                "reasons": str(r.ng_reasons or ""),
                "scores": (
                    f"Arm L={fmt(r.prob_arm_left)} R={fmt(r.prob_arm_right)} | "
                    f"Braid R={fmt(r.prob_braid_right)} L={fmt(r.prob_braid_left)} | "
                    f"Pouch L={fmt(r.prob_pouch_left)} R={fmt(r.prob_pouch_right)}"
                ),
                "img": b64,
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
  :root {{ --bg:#12141a; --card:#1b1f29; --fg:#e8ecf2; --muted:#9aa5b5; --ok:#4cd97b; --ng:#ff6b6b; --border:#2b3242; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:var(--bg); color:var(--fg); }}
  header {{ position:sticky; top:0; z-index:20; background:#161922ee; border-bottom:1px solid var(--border); padding:12px 18px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; }}
  header h1 {{ font-size:16px; margin:0; }}
  select, input {{ background:#0f1117; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; }}
  .stats {{ margin-left:auto; font-size:12px; color:var(--muted); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(260px, 1fr)); gap:14px; padding:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; }}
  .thumb {{ position:relative; aspect-ratio:3/4; background:#0b0d12; cursor:zoom-in; }}
  .thumb img {{ width:100%; height:100%; object-fit:contain; }}
  .badge {{ position:absolute; top:8px; left:8px; padding:2px 7px; border-radius:4px; font-size:11px; font-weight:700; }}
  .badge.ok {{ background:var(--ok); color:#061a0e; }}
  .badge.ng {{ background:var(--ng); color:#1a0a0a; }}
  .meta {{ padding:10px; font-size:11.5px; line-height:1.45; color:var(--muted); word-break:break-all; }}
  .meta b {{ color:var(--fg); }}
  .modal {{ position:fixed; inset:0; background:#000000dd; display:none; align-items:center; justify-content:center; z-index:50; }}
  .modal.open {{ display:flex; }}
  .modal img {{ max-width:90vw; max-height:86vh; object-fit:contain; }}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <select id="statusF">
    <option value="all">すべて</option>
    <option value="pass_all">PASS (3点すべて)</option>
    <option value="pass_core">PASS (腕飾り+三つ編み)</option>
    <option value="ng">NG のみ</option>
  </select>
  <input id="qBox" type="text" placeholder="理由/向き/ファイル名で検索 (例: wrong_right_armband)" size="34" />
  <span class="stats" id="st"></span>
</header>
<main class="grid" id="grid"></main>
<div class="modal" id="modal"><img id="mImg" src="" /></div>
<script>
const DATA = {data_json};
const grid = document.getElementById("grid");
const statusF = document.getElementById("statusF");
const qBox = document.getElementById("qBox");
const st = document.getElementById("st");
const modal = document.getElementById("modal");
const mImg = document.getElementById("mImg");

function render() {{
  const sf = statusF.value;
  const q = qBox.value.trim().toLowerCase();
  const list = DATA.filter(d => {{
    if (sf === "pass_all" && !d.pass_all) return false;
    if (sf === "pass_core" && !d.pass_core) return false;
    if (sf === "ng" && d.pass_all) return false;
    if (q && !`${{d.file_name}} ${{d.leaf}} ${{d.ori}} ${{d.reasons}}`.toLowerCase().includes(q)) return false;
    return true;
  }});
  st.textContent = `表示: ${{list.length}} / ${{DATA.length}} 枚`;
  grid.innerHTML = "";
  for (const d of list) {{
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `
      <div class="thumb">
        <img src="${{d.img}}" loading="lazy" />
        <span class="badge ${{d.pass_all ? "ok" : "ng"}}">${{d.pass_all ? "PASS" : "NG"}}</span>
      </div>
      <div class="meta">
        <b>${{d.file_name}}</b><br/>
        ${{d.leaf}}<br/>
        ${{d.scores}}<br/>
        ${{d.reasons ? `<span style="color:#ff8a8a">${{d.reasons}}</span>` : ""}}
      </div>
    `;
    card.querySelector(".thumb").onclick = () => {{ mImg.src = d.img; modal.classList.add("open"); }};
    grid.appendChild(card);
  }}
}}
modal.onclick = () => modal.classList.remove("open");
statusF.onchange = render;
qBox.oninput = render;
render();
</script>
</body>
</html>
"""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    print(f"🌐 合格判定レビュー HTML を生成しました: {out} ({len(cards)} 枚)")
    return str(out)
