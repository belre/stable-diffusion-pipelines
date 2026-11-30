"""Lightweight multi-scale DINOv2 distilled accessory classifier.

Distills structured VLM accessory audit labels (e.g. from Gemini Pro JSONL/CSV)
into fast local classifiers using full-image + upper-half spatial DINOv2 features
and scene orientation metadata — with zero brittle pose-keypoint ROI cropping.

Supports cascade routing:
- Confident PASS (`p_pass_core >= escalate_high`) -> `auto_pass`
- Confident NG   (`p_pass_core <= escalate_low`)  -> `auto_ng`
- Uncertain band (`escalate_low < p < escalate_high`) -> `escalate_vlm`
"""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from .vlm_accessory_inspector import evaluate_vlm_golden_rules

DISTILLED_ACCESSORY_TARGETS: tuple[str, ...] = (
    "armband_left",
    "armband_right",
    "braid_right",
    "braid_right_red_tie",
    "braid_left",
    "pouch_left",
    "pouch_right",
)


def _crop_upper_region(img: Image.Image, height_ratio: float = 0.55, width_ratio: float = 0.85) -> Image.Image:
    """Deterministic upper-body/head crop (no pose keypoint dependency)."""
    w, h = img.size
    crop_h = max(32, int(round(h * height_ratio)))
    crop_w = max(32, int(round(w * width_ratio)))
    x0 = max(0, (w - crop_w) // 2)
    return img.crop((x0, 0, min(w, x0 + crop_w), min(h, crop_h)))


def _crop_mid_region(
    img: Image.Image,
    y_start_ratio: float = 0.20,
    y_end_ratio: float = 0.75,
    width_ratio: float = 0.90,
) -> Image.Image:
    """Deterministic mid-torso / upper-arm band crop (targets armbands & sleeves)."""
    w, h = img.size
    y0 = max(0, int(round(h * y_start_ratio)))
    y1 = min(h, max(y0 + 32, int(round(h * y_end_ratio))))
    crop_w = max(32, int(round(w * width_ratio)))
    x0 = max(0, (w - crop_w) // 2)
    return img.crop((x0, y0, min(w, x0 + crop_w), y1))


def _compute_file_md5(file_path: str) -> str:
    return hashlib.md5(Path(file_path).read_bytes()).hexdigest()


def extract_or_load_multiscale_dino_features(
    items_df: pd.DataFrame,
    dinov2_embedder,
    cache_npz_path: str,
    upper_height_ratio: float = 0.55,
    upper_width_ratio: float = 0.85,
    mid_y_start_ratio: float = 0.20,
    mid_y_end_ratio: float = 0.75,
    mid_width_ratio: float = 0.90,
    progress_every: int = 100,
) -> dict[str, np.ndarray]:
    """
    全画像に対して:
      1) 全体画像の DINOv2 空間特徴 (cls, lr_diff, tb_diff)
      2) 上半身・頭部ズームクロップ (0%〜55%) の DINOv2 空間特徴（髪留め・三つ編み特化）
      3) 胴体・上腕帯クロップ (20%〜75%) の DINOv2 空間特徴（腕飾り・袖特化）
    を抽出し、md5 キーの npz キャッシュに保存・再利用する。
    既存の 2 スケールキャッシュがある場合は full/upper を再利用し mid のみ差分抽出する。
    """
    cache_path = Path(cache_npz_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    all_keys = (
        "full_cls", "full_lr", "full_tb",
        "upper_cls", "upper_lr", "upper_tb",
        "mid_cls", "mid_lr", "mid_tb",
    )
    base_keys = ("full_cls", "full_lr", "full_tb", "upper_cls", "upper_lr", "upper_tb")

    # 既存キャッシュを読み込み（旧 6 キーのみの場合は partial として保持し mid のみ追加抽出）
    cached_by_md5: dict[str, dict[str, np.ndarray]] = {}
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as d:
            c_md5s = d["md5s"]
            present_keys = [k for k in all_keys if k in d]
            if all(k in present_keys for k in base_keys):
                arrays = {k: d[k] for k in present_keys}
                for i, m in enumerate(c_md5s):
                    cached_by_md5[str(m)] = {k: arrays[k][i] for k in present_keys}

    work_md5s: list[str] = []
    work_paths: list[str] = []
    for row in items_df.itertuples(index=False):
        fpath = str(row.file_path)
        m = str(getattr(row, "md5", "") or "") or _compute_file_md5(fpath)
        work_md5s.append(m)
        work_paths.append(fpath)

    need_indices = [
        i for i, m in enumerate(work_md5s)
        if (m not in cached_by_md5) or (not all(k in cached_by_md5[m] for k in all_keys))
    ]
    print(
        f"DINOv2 3スケール特徴 (full/upper/mid): 対象 {len(work_md5s)} 枚 | "
        f"完全キャッシュ済み {len(work_md5s) - len(need_indices)} 枚 | 抽出/補完 {len(need_indices)} 枚"
    )

    if need_indices:
        for done, idx in enumerate(need_indices, start=1):
            fpath = work_paths[idx]
            m = work_md5s[idx]
            entry = cached_by_md5.get(m, {})
            need_full_upper = not all(k in entry for k in base_keys)
            with Image.open(fpath) as im:
                rgb = im.convert("RGB")
                if need_full_upper:
                    upper = _crop_upper_region(
                        rgb,
                        height_ratio=upper_height_ratio,
                        width_ratio=upper_width_ratio,
                    )
                mid = _crop_mid_region(
                    rgb,
                    y_start_ratio=mid_y_start_ratio,
                    y_end_ratio=mid_y_end_ratio,
                    width_ratio=mid_width_ratio,
                )
            if need_full_upper:
                f_sp = dinov2_embedder.embed_spatial(rgb)
                u_sp = dinov2_embedder.embed_spatial(upper)
                entry["full_cls"] = np.asarray(f_sp["cls"], dtype=np.float32)
                entry["full_lr"] = np.asarray(f_sp["lr_diff"], dtype=np.float32)
                entry["full_tb"] = np.asarray(f_sp["tb_diff"], dtype=np.float32)
                entry["upper_cls"] = np.asarray(u_sp["cls"], dtype=np.float32)
                entry["upper_lr"] = np.asarray(u_sp["lr_diff"], dtype=np.float32)
                entry["upper_tb"] = np.asarray(u_sp["tb_diff"], dtype=np.float32)

            m_sp = dinov2_embedder.embed_spatial(mid)
            entry["mid_cls"] = np.asarray(m_sp["cls"], dtype=np.float32)
            entry["mid_lr"] = np.asarray(m_sp["lr_diff"], dtype=np.float32)
            entry["mid_tb"] = np.asarray(m_sp["tb_diff"], dtype=np.float32)
            cached_by_md5[m] = entry

            if progress_every and (done % progress_every == 0 or done == len(need_indices)):
                print(f"  抽出進捗: {done}/{len(need_indices)} 枚")

        # 9 キーすべて揃ったエントリを保存
        complete_md5s = sorted(m for m, e in cached_by_md5.items() if all(k in e for k in all_keys))
        save_dict = {"md5s": np.asarray(complete_md5s)}
        for k in all_keys:
            save_dict[k] = np.stack([cached_by_md5[m][k] for m in complete_md5s])
        np.savez_compressed(cache_path, **save_dict)

    out = {"md5s": np.asarray(work_md5s)}
    for k in all_keys:
        out[k] = np.stack([cached_by_md5[m][k] for m in work_md5s])
    return out


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


def build_distilled_feature_matrix(
    feat_pack: dict[str, np.ndarray],
    orientations: list[str] | pd.Series,
    orientation_vocab: list[str] | None = None,
    upper_weight: float = 1.25,
    mid_weight: float = 1.25,
    orientation_weight: float = 0.0,
) -> tuple[np.ndarray, list[str]]:
    """
    L2 正規化した全体＋上半身(0-55%)＋胴体上腕帯(20-75%)の DINOv2 空間ブロックを連結して特徴行列を作る。
    orientation_weight > 0 の場合のみ向き One-Hot を付与する（デフォルト 0.0 = 純粋視覚特徴のみ）。
    """
    ori_list = [str(o) for o in orientations]
    if orientation_vocab is None:
        orientation_vocab = sorted(set(ori_list))

    blocks = [
        _l2_normalize_rows(feat_pack["full_cls"]),
        _l2_normalize_rows(feat_pack["full_lr"]) * 0.85,
        _l2_normalize_rows(feat_pack["full_tb"]) * 0.50,
        _l2_normalize_rows(feat_pack["upper_cls"]) * upper_weight,
        _l2_normalize_rows(feat_pack["upper_lr"]) * (upper_weight * 0.90),
        _l2_normalize_rows(feat_pack["upper_tb"]) * (upper_weight * 0.50),
    ]
    if "mid_cls" in feat_pack and mid_weight > 0.0:
        blocks.extend(
            [
                _l2_normalize_rows(feat_pack["mid_cls"]) * mid_weight,
                _l2_normalize_rows(feat_pack["mid_lr"]) * (mid_weight * 0.90),
                _l2_normalize_rows(feat_pack["mid_tb"]) * (mid_weight * 0.50),
            ]
        )
    if orientation_weight > 0.0 and orientation_vocab:
        ori_to_idx = {o: i for i, o in enumerate(orientation_vocab)}
        ori_ohe = np.zeros((len(ori_list), len(orientation_vocab)), dtype=np.float32)
        for row_i, o in enumerate(ori_list):
            if o in ori_to_idx:
                ori_ohe[row_i, ori_to_idx[o]] = orientation_weight
        blocks.append(ori_ohe)

    X = np.concatenate(blocks, axis=1).astype(np.float32)
    return X, orientation_vocab


def _fit_cv_logreg_head(
    X: np.ndarray,
    y_raw: list[str],
    c_grid: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0),
    cv_splits: int = 5,
    random_state: int = 42,
) -> dict:
    """
    単一ターゲット列に対し、StratifiedKFold CV で最良の正則化係数 C を選び、
    OOF 予測と全データ学習済みモデルを返す。
    """
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    classes = list(le.classes_)
    n_classes = len(classes)

    if n_classes < 2:
        return {
            "constant_class": classes[0],
            "classes": classes,
            "best_c": None,
            "oof_pred": np.full(len(y), classes[0], dtype=object),
            "oof_proba": np.ones((len(y), 1), dtype=np.float32),
            "cv_acc": 1.0,
            "cv_macro_f1": 1.0,
            "cv_ap": None,
            "model": None,
            "label_encoder": le,
        }

    min_count = int(np.bincount(y).min())
    n_splits = max(2, min(cv_splits, min_count))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    best_score = -1.0
    best_c = c_grid[0]
    best_oof_proba = None
    best_oof_pred_idx = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c_val in c_grid:
            oof_proba = np.zeros((len(y), n_classes), dtype=np.float32)
            for tr_idx, va_idx in skf.split(X, y):
                clf = LogisticRegression(
                    C=c_val,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                )
                clf.fit(X[tr_idx], y[tr_idx])
                oof_proba[va_idx] = clf.predict_proba(X[va_idx])
            pred_idx = np.argmax(oof_proba, axis=1)
            macro_f1 = float(f1_score(y, pred_idx, average="macro", zero_division=0))
            if macro_f1 > best_score:
                best_score = macro_f1
                best_c = c_val
                best_oof_proba = oof_proba
                best_oof_pred_idx = pred_idx

        final_clf = LogisticRegression(
            C=best_c,
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        )
        final_clf.fit(X, y)

    assert best_oof_proba is not None and best_oof_pred_idx is not None
    cv_acc = float(accuracy_score(y, best_oof_pred_idx))
    cv_macro_f1 = float(f1_score(y, best_oof_pred_idx, average="macro", zero_division=0))
    cv_ap = None
    if n_classes == 2:
        pos_label = "True" if "True" in classes else ("present" if "present" in classes else classes[1])
        pos_idx = classes.index(pos_label)
        cv_ap = float(average_precision_score((y == pos_idx).astype(int), best_oof_proba[:, pos_idx]))

    return {
        "constant_class": None,
        "classes": classes,
        "best_c": best_c,
        "oof_pred": le.inverse_transform(best_oof_pred_idx),
        "oof_proba": best_oof_proba,
        "cv_acc": cv_acc,
        "cv_macro_f1": cv_macro_f1,
        "cv_ap": cv_ap,
        "model": final_clf,
        "label_encoder": le,
    }


def compute_cascade_table(
    y_true_pass: np.ndarray,
    p_pass: np.ndarray,
    bands: tuple[tuple[float, float], ...] = (
        (0.10, 0.90),
        (0.15, 0.85),
        (0.20, 0.80),
        (0.25, 0.75),
        (0.30, 0.70),
        (0.50, 0.50),
    ),
) -> pd.DataFrame:
    """
    カスケード運用（確率が低い -> auto_ng / 高い -> auto_pass / 中間 -> VLM エスカレーション）の
    API 削減率・PASS 再現率・自動判定精度を一覧表で返す。
    """
    y_true = np.asarray(y_true_pass, dtype=bool)
    p = np.asarray(p_pass, dtype=float)
    n = len(y_true)
    total_pos = int(y_true.sum())

    rows = []
    for lo, hi in bands:
        auto_ng = p <= lo
        auto_pass = p >= hi
        if lo == hi:
            auto_ng = p < lo
            auto_pass = p >= hi
        escalate = ~(auto_ng | auto_pass)

        auto_decided = auto_ng | auto_pass
        auto_correct = int((auto_pass & y_true).sum() + (auto_ng & ~y_true).sum())
        auto_acc = (auto_correct / int(auto_decided.sum())) if auto_decided.any() else 1.0
        missed_pass = int((auto_ng & y_true).sum())
        false_pass = int((auto_pass & ~y_true).sum())
        pass_recall_kept = ((total_pos - missed_pass) / total_pos) if total_pos > 0 else 1.0

        rows.append(
            {
                "band": f"<= {lo:.2f} / >= {hi:.2f}" if lo < hi else f"threshold {hi:.2f} (no VLM)",
                "local_handled_pct": round(float(auto_decided.sum()) / max(n, 1) * 100.0, 1),
                "vlm_escalate_pct": round(float(escalate.sum()) / max(n, 1) * 100.0, 1),
                "auto_ng_n": int(auto_ng.sum()),
                "auto_pass_n": int(auto_pass.sum()),
                "escalate_n": int(escalate.sum()),
                "local_acc_pct": round(auto_acc * 100.0, 1),
                "missed_pass_n": missed_pass,
                "false_pass_n": false_pass,
                "pass_recall_after_cascade_pct": round(pass_recall_kept * 100.0, 1),
            }
        )
    return pd.DataFrame(rows)


def _eval_within_orientation(
    orientations: list[str],
    y_true_bool: np.ndarray,
    p_pos: np.ndarray,
    head_name: str,
) -> list[dict]:
    rows = []
    ori_arr = np.asarray(orientations)
    for ori in sorted(set(orientations)):
        mask = ori_arr == ori
        yt = y_true_bool[mask]
        pp = p_pos[mask]
        n = int(mask.sum())
        pos = int(yt.sum())
        pred = pp >= 0.5
        acc = float(accuracy_score(yt, pred)) if n > 0 else 0.0
        f1 = float(f1_score(yt, pred, average="macro", zero_division=0)) if n > 0 else 0.0
        ap = float(average_precision_score(yt.astype(int), pp)) if (0 < pos < n) else None
        rows.append(
            {
                "head": head_name,
                "orientation": ori,
                "n": n,
                "pos": pos,
                "cv_acc": round(acc, 4),
                "cv_macro_f1": round(f1, 4),
                "cv_ap": round(ap, 4) if ap is not None else None,
            }
        )
    return rows


def train_distilled_accessory_bundle(
    teacher_df: pd.DataFrame,
    feat_pack: dict[str, np.ndarray],
    target_cols: tuple[str, ...] = DISTILLED_ACCESSORY_TARGETS,
    cv_splits: int = 5,
    orientation_weight: float = 0.0,
    random_state: int = 42,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    VLM 教師データ（CSV / DataFrame）とマルチスケール DINOv2 特徴から、
    部位別マルチヘッド分類器＋独立した `armband_ok` / `braid_ok` / `pass_core` 2値分類器を
    5-fold CV 付きで学習する。
    """
    ori_col = "orientation" if "orientation" in teacher_df.columns else "label_orientation"
    ori_list = [str(o) for o in teacher_df[ori_col]]
    X, orientation_vocab = build_distilled_feature_matrix(
        feat_pack,
        ori_list,
        orientation_weight=orientation_weight,
    )

    heads: dict[str, dict] = {}
    metrics_rows: list[dict] = []
    oof_states: dict[str, np.ndarray] = {}

    for col in target_cols:
        if col not in teacher_df.columns:
            continue
        vals = [str(v).strip().lower() for v in teacher_df[col].fillna("occluded")]
        res = _fit_cv_logreg_head(X, vals, cv_splits=cv_splits, random_state=random_state)
        heads[col] = {
            "constant_class": res["constant_class"],
            "classes": res["classes"],
            "best_c": res["best_c"],
            "model": res["model"],
            "label_encoder": res["label_encoder"],
        }
        oof_states[col] = res["oof_pred"]
        metrics_rows.append(
            {
                "head": col,
                "n_classes": len(res["classes"]),
                "best_c": res["best_c"],
                "cv_acc": round(res["cv_acc"], 4),
                "cv_macro_f1": round(res["cv_macro_f1"], 4),
                "cv_ap": round(res["cv_ap"], 4) if res["cv_ap"] is not None else None,
            }
        )

    # 3 クラス腕飾りヘッド (`armband_status`: ok / hidden / ng)
    arm_status_vals: list[str] | None = None
    if "armband_status" in teacher_df.columns:
        arm_status_vals = [str(v).strip().lower() for v in teacher_df["armband_status"].fillna("ng")]
    elif "armband_ok" in teacher_df.columns and "armband_left" in teacher_df.columns:
        arm_status_vals = [
            ("ng" if not bool(ok) else ("hidden" if str(al).strip().lower() == "occluded" else "ok"))
            for ok, al in zip(teacher_df["armband_ok"], teacher_df["armband_left"])
        ]

    if arm_status_vals is not None and len(set(arm_status_vals)) >= 2:
        as_res = _fit_cv_logreg_head(X, arm_status_vals, cv_splits=cv_splits, random_state=random_state)
        heads["armband_status"] = {
            "constant_class": as_res["constant_class"],
            "classes": as_res["classes"],
            "best_c": as_res["best_c"],
            "model": as_res["model"],
            "label_encoder": as_res["label_encoder"],
        }
        metrics_rows.append(
            {
                "head": "armband_status (3-class: ok/hidden/ng)",
                "n_classes": len(as_res["classes"]),
                "best_c": as_res["best_c"],
                "cv_acc": round(as_res["cv_acc"], 4),
                "cv_macro_f1": round(as_res["cv_macro_f1"], 4),
                "cv_ap": round(as_res["cv_ap"], 4) if as_res["cv_ap"] is not None else None,
            }
        )

    # 独立した 2 値ヘッド: armband_ok / braid_ok / pass_core
    within_ori_rows: list[dict] = []
    oof_binary_probs: dict[str, np.ndarray] = {}
    cascade_by_part: dict[str, pd.DataFrame] = {}

    for bcol in ("armband_ok", "braid_ok", "pass_core"):
        if bcol not in teacher_df.columns:
            continue
        yb = teacher_df[bcol].astype(bool).values
        ys = ["True" if v else "False" for v in yb]
        bres = _fit_cv_logreg_head(X, ys, cv_splits=cv_splits, random_state=random_state)
        pos_idx = bres["classes"].index("True") if "True" in bres["classes"] else 0
        oof_p = (
            bres["oof_proba"][:, pos_idx]
            if bres["constant_class"] is None
            else np.full(len(yb), 1.0 if bres["constant_class"] == "True" else 0.0)
        )
        oof_binary_probs[bcol] = oof_p
        heads[bcol] = {
            "constant_class": bres["constant_class"],
            "classes": bres["classes"],
            "best_c": bres["best_c"],
            "model": bres["model"],
            "label_encoder": bres["label_encoder"],
        }
        label_name = f"{bcol} (independent)" if bcol != "pass_core" else "pass_core (direct)"
        metrics_rows.append(
            {
                "head": label_name,
                "n_classes": len(bres["classes"]),
                "best_c": bres["best_c"],
                "cv_acc": round(bres["cv_acc"], 4),
                "cv_macro_f1": round(bres["cv_macro_f1"], 4),
                "cv_ap": round(bres["cv_ap"], 4) if bres["cv_ap"] is not None else None,
            }
        )
        cascade_by_part[bcol] = compute_cascade_table(yb, oof_p)
        if bcol in ("armband_ok", "braid_ok"):
            within_ori_rows.extend(_eval_within_orientation(ori_list, yb, oof_p, bcol))

    # 独立ヘッド積 (p_armband_ok * p_braid_ok) の pass_core 評価
    y_pass_bool = teacher_df["pass_core"].astype(bool).values
    if "armband_ok" in oof_binary_probs and "braid_ok" in oof_binary_probs:
        oof_p_prod = oof_binary_probs["armband_ok"] * oof_binary_probs["braid_ok"]
        pred_prod = (oof_binary_probs["armband_ok"] >= 0.5) & (oof_binary_probs["braid_ok"] >= 0.5)
        metrics_rows.append(
            {
                "head": "pass_core (armband_ok & braid_ok)",
                "n_classes": 2,
                "best_c": None,
                "cv_acc": round(float(accuracy_score(y_pass_bool, pred_prod)), 4),
                "cv_macro_f1": round(float(f1_score(y_pass_bool, pred_prod, average="macro", zero_division=0)), 4),
                "cv_ap": round(float(average_precision_score(y_pass_bool.astype(int), oof_p_prod)), 4),
            }
        )

    # 部位ヘッド OOF 予測からゴールデンルール合成した pass_core 精度も比較
    if oof_states:
        composed_pass = []
        for i in range(len(teacher_df)):
            pred_dict = {col: str(oof_states[col][i]) for col in oof_states}
            j = evaluate_vlm_golden_rules(pred_dict, require_pouch=False)
            composed_pass.append(bool(j["pass_core"]))
        composed_pass_arr = np.asarray(composed_pass, dtype=bool)
        metrics_rows.append(
            {
                "head": "pass_core (rule-composed)",
                "n_classes": 2,
                "best_c": None,
                "cv_acc": round(float(accuracy_score(y_pass_bool, composed_pass_arr)), 4),
                "cv_macro_f1": round(float(f1_score(y_pass_bool, composed_pass_arr, average="macro", zero_division=0)), 4),
                "cv_ap": None,
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    cascade_df = cascade_by_part.get("pass_core", pd.DataFrame())

    bundle = {
        "version": "distilled_v3",
        "orientation_vocab": orientation_vocab,
        "orientation_weight": float(orientation_weight),
        "target_cols": [c for c in target_cols if c in heads],
        "heads": heads,
        "n_train": len(teacher_df),
        "within_orientation_df": pd.DataFrame(within_ori_rows),
        "cascade_by_part": cascade_by_part,
    }
    return bundle, metrics_df, cascade_df


def save_distilled_accessory_bundle(bundle: dict, output_path: str) -> str:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    return str(out)


def load_distilled_accessory_bundle(bundle_path: str) -> dict:
    bundle = joblib.load(bundle_path)
    # sklearn 1.8+ -> 1.6/1.7 multi_class 互換パッチ
    for h in (bundle.get("heads") or {}).values():
        clf = h.get("model")
        if clf is not None and not hasattr(clf, "multi_class"):
            clf.multi_class = "deprecated"
    return bundle


def _predict_binary_head_prob(head: dict, X: np.ndarray, n: int) -> np.ndarray:
    if head["constant_class"] is not None:
        return np.full(n, 1.0 if head["constant_class"] == "True" else 0.0, dtype=np.float32)
    proba = head["model"].predict_proba(X)
    pos_idx = head["classes"].index("True")
    return proba[:, pos_idx]


def predict_distilled_accessory_batch(
    items_df: pd.DataFrame,
    feat_pack: dict[str, np.ndarray],
    bundle: dict,
    require_pouch: bool = False,
    allow_occluded_left_arm: bool = True,
    allow_occluded_right_braid: bool = False,
    escalate_low: float = 0.35,
    escalate_high: float = 0.65,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    蒸留バンドルで対象画像群をローカル推論し、独立した `armband_status` (ok/hidden/ng) / `braid_ok` 確率・
    ルーティング・補修バケット (`both_ok` / `hidden_arm_ok` / `fix_braid_only` / `fix_armband_only` / `both_ng`) を付与する。
    """
    ori_col = "orientation" if "orientation" in items_df.columns else "label_orientation"
    X, _ = build_distilled_feature_matrix(
        feat_pack,
        items_df[ori_col],
        orientation_vocab=bundle["orientation_vocab"],
        orientation_weight=float(bundle.get("orientation_weight", 0.0)),
    )

    n = len(items_df)
    heads = bundle["heads"]
    pred_states: dict[str, list[str]] = {}
    for col in bundle["target_cols"]:
        h = heads[col]
        if h["constant_class"] is not None:
            pred_states[col] = [str(h["constant_class"])] * n
        else:
            proba = h["model"].predict_proba(X)
            idx = np.argmax(proba, axis=1)
            pred_states[col] = list(h["label_encoder"].inverse_transform(idx))

    # 3 クラス腕飾り予測 (ok / hidden / ng)
    pred_arm_status: list[str] | None = None
    p_arm_hidden: np.ndarray | None = None
    if "armband_status" in heads:
        ah = heads["armband_status"]
        if ah["constant_class"] is not None:
            pred_arm_status = [str(ah["constant_class"])] * n
            p_arm_hidden = np.full(n, 1.0 if ah["constant_class"] == "hidden" else 0.0, dtype=np.float32)
        else:
            ap = ah["model"].predict_proba(X)
            pred_arm_status = list(ah["label_encoder"].inverse_transform(np.argmax(ap, axis=1)))
            if "hidden" in ah["classes"]:
                p_arm_hidden = ap[:, ah["classes"].index("hidden")]

    p_arm = _predict_binary_head_prob(heads["armband_ok"], X, n) if "armband_ok" in heads else None
    p_braid = _predict_binary_head_prob(heads["braid_ok"], X, n) if "braid_ok" in heads else None
    p_pass_direct = _predict_binary_head_prob(heads["pass_core"], X, n) if "pass_core" in heads else None

    def _route(prob: float) -> str:
        if prob >= escalate_high:
            return "auto_pass"
        if prob <= escalate_low:
            return "auto_ng"
        return "escalate_vlm"

    rows = []
    for i, row in enumerate(items_df.itertuples(index=False)):
        st = {col: pred_states[col][i] for col in pred_states}
        judge = evaluate_vlm_golden_rules(
            st,
            require_pouch=require_pouch,
            allow_occluded_left_arm=allow_occluded_left_arm,
            allow_occluded_right_braid=allow_occluded_right_braid,
        )
        pa = float(p_arm[i]) if p_arm is not None else (1.0 if judge["armband_ok"] else 0.0)
        pb = float(p_braid[i]) if p_braid is not None else (1.0 if judge["braid_ok"] else 0.0)
        pp = float(p_pass_direct[i]) if p_pass_direct is not None else (pa * pb)
        phid = float(p_arm_hidden[i]) if p_arm_hidden is not None else 0.0

        if pred_arm_status is not None:
            arm_st = pred_arm_status[i]
        else:
            arm_st = "ok" if pa >= 0.5 else "ng"

        braid_ok_pred = pb >= 0.5
        if arm_st == "ok" and braid_ok_pred:
            bucket = "both_ok"
        elif arm_st == "hidden" and braid_ok_pred:
            bucket = "hidden_arm_ok"
        elif arm_st != "ng" and not braid_ok_pred:
            bucket = "fix_braid_only"
        elif arm_st == "ng" and braid_ok_pred:
            bucket = "fix_armband_only"
        else:
            bucket = "both_ng"

        arm_route = _route(pa)
        braid_route = _route(pb)
        route = _route(pp)

        rows.append(
            {
                "image_id": str(getattr(row, "image_id", i)),
                "file_name": str(row.file_name),
                "file_path": str(row.file_path),
                "orientation": str(getattr(row, ori_col, "")),
                "framing": str(getattr(row, "label_framing", getattr(row, "framing", ""))),
                "leaf_path": str(getattr(row, "leaf_path", getattr(row, "final_leaf", ""))),
                "md5": str(feat_pack["md5s"][i]),
                "armband_status": arm_st,
                "p_armband_ok": round(pa, 4),
                "p_armband_hidden": round(phid, 4),
                "p_braid_ok": round(pb, 4),
                "p_pass_core": round(pp, 4),
                "armband_route": arm_route,
                "braid_route": braid_route,
                "route": route,
                "repair_bucket": bucket,
                **judge,
                "armband_left": st.get("armband_left", ""),
                "armband_right": st.get("armband_right", ""),
                "braid_right": st.get("braid_right", ""),
                "braid_right_red_tie": st.get("braid_right_red_tie", ""),
                "braid_left": st.get("braid_left", ""),
                "pouch_left": st.get("pouch_left", ""),
                "pouch_right": st.get("pouch_right", ""),
                "pouch_count": 0,
                "notes": f"[{bucket}] arm={arm_st} (p_ok={pa:.2f}, p_hid={phid:.2f}) | p_braid={pb:.2f}",
            }
        )

    pred_df = pd.DataFrame(rows)
    summary_df = (
        pred_df.groupby("orientation")
        .agg(
            total=("image_id", "count"),
            both_ok=("repair_bucket", lambda s: int((s == "both_ok").sum())),
            hidden_arm_ok=("repair_bucket", lambda s: int((s == "hidden_arm_ok").sum())),
            fix_braid_only=("repair_bucket", lambda s: int((s == "fix_braid_only").sum())),
            fix_armband_only=("repair_bucket", lambda s: int((s == "fix_armband_only").sum())),
            both_ng=("repair_bucket", lambda s: int((s == "both_ng").sum())),
        )
        .reset_index()
    )
    return pred_df, summary_df
