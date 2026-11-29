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


def _compute_file_md5(file_path: str) -> str:
    return hashlib.md5(Path(file_path).read_bytes()).hexdigest()


def extract_or_load_multiscale_dino_features(
    items_df: pd.DataFrame,
    dinov2_embedder,
    cache_npz_path: str,
    upper_height_ratio: float = 0.55,
    upper_width_ratio: float = 0.85,
    progress_every: int = 100,
) -> dict[str, np.ndarray]:
    """
    全画像に対して:
      1) 全体画像の DINOv2 空間特徴 (cls, lr_diff, tb_diff)
      2) 上半身・頭部ズームクロップの DINOv2 空間特徴 (cls, lr_diff, tb_diff)
    を抽出し、md5 キーの npz キャッシュに保存・再利用する。
    """
    cache_path = Path(cache_npz_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # 既存キャッシュを md5 -> index マップとして読み込み
    cached_by_md5: dict[str, dict[str, np.ndarray]] = {}
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as d:
            c_md5s = d["md5s"]
            keys = ("full_cls", "full_lr", "full_tb", "upper_cls", "upper_lr", "upper_tb")
            arrays = {k: d[k] for k in keys if k in d}
            if len(arrays) == len(keys):
                for i, m in enumerate(c_md5s):
                    cached_by_md5[str(m)] = {k: arrays[k][i] for k in keys}

    work_md5s: list[str] = []
    work_paths: list[str] = []
    for row in items_df.itertuples(index=False):
        fpath = str(row.file_path)
        m = str(getattr(row, "md5", "") or "") or _compute_file_md5(fpath)
        work_md5s.append(m)
        work_paths.append(fpath)

    missing_indices = [i for i, m in enumerate(work_md5s) if m not in cached_by_md5]
    print(
        f"DINOv2 マルチスケール特徴: 対象 {len(work_md5s)} 枚 | "
        f"キャッシュ済み {len(work_md5s) - len(missing_indices)} 枚 | 新規抽出 {len(missing_indices)} 枚"
    )

    if missing_indices:
        for done, idx in enumerate(missing_indices, start=1):
            fpath = work_paths[idx]
            m = work_md5s[idx]
            with Image.open(fpath) as im:
                rgb = im.convert("RGB")
                upper = _crop_upper_region(
                    rgb,
                    height_ratio=upper_height_ratio,
                    width_ratio=upper_width_ratio,
                )
            f_sp = dinov2_embedder.embed_spatial(rgb)
            u_sp = dinov2_embedder.embed_spatial(upper)
            cached_by_md5[m] = {
                "full_cls": np.asarray(f_sp["cls"], dtype=np.float32),
                "full_lr": np.asarray(f_sp["lr_diff"], dtype=np.float32),
                "full_tb": np.asarray(f_sp["tb_diff"], dtype=np.float32),
                "upper_cls": np.asarray(u_sp["cls"], dtype=np.float32),
                "upper_lr": np.asarray(u_sp["lr_diff"], dtype=np.float32),
                "upper_tb": np.asarray(u_sp["tb_diff"], dtype=np.float32),
            }
            if progress_every and (done % progress_every == 0 or done == len(missing_indices)):
                print(f"  抽出進捗: {done}/{len(missing_indices)} 枚")

        # マージ済みキャッシュ全体を保存
        all_md5s = sorted(cached_by_md5.keys())
        np.savez_compressed(
            cache_path,
            md5s=np.asarray(all_md5s),
            full_cls=np.stack([cached_by_md5[m]["full_cls"] for m in all_md5s]),
            full_lr=np.stack([cached_by_md5[m]["full_lr"] for m in all_md5s]),
            full_tb=np.stack([cached_by_md5[m]["full_tb"] for m in all_md5s]),
            upper_cls=np.stack([cached_by_md5[m]["upper_cls"] for m in all_md5s]),
            upper_lr=np.stack([cached_by_md5[m]["upper_lr"] for m in all_md5s]),
            upper_tb=np.stack([cached_by_md5[m]["upper_tb"] for m in all_md5s]),
        )

    return {
        "md5s": np.asarray(work_md5s),
        "full_cls": np.stack([cached_by_md5[m]["full_cls"] for m in work_md5s]),
        "full_lr": np.stack([cached_by_md5[m]["full_lr"] for m in work_md5s]),
        "full_tb": np.stack([cached_by_md5[m]["full_tb"] for m in work_md5s]),
        "upper_cls": np.stack([cached_by_md5[m]["upper_cls"] for m in work_md5s]),
        "upper_lr": np.stack([cached_by_md5[m]["upper_lr"] for m in work_md5s]),
        "upper_tb": np.stack([cached_by_md5[m]["upper_tb"] for m in work_md5s]),
    }


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


def build_distilled_feature_matrix(
    feat_pack: dict[str, np.ndarray],
    orientations: list[str] | pd.Series,
    orientation_vocab: list[str] | None = None,
    upper_weight: float = 1.25,
    orientation_weight: float = 1.0,
) -> tuple[np.ndarray, list[str]]:
    """
    L2 正規化した全体＋上半身 DINOv2 空間ブロックに、向きの One-Hot を連結して特徴行列を作る。
    """
    ori_list = [str(o) for o in orientations]
    if orientation_vocab is None:
        orientation_vocab = sorted(set(ori_list))

    ori_to_idx = {o: i for i, o in enumerate(orientation_vocab)}
    ori_ohe = np.zeros((len(ori_list), len(orientation_vocab)), dtype=np.float32)
    for row_i, o in enumerate(ori_list):
        if o in ori_to_idx:
            ori_ohe[row_i, ori_to_idx[o]] = orientation_weight

    blocks = [
        _l2_normalize_rows(feat_pack["full_cls"]),
        _l2_normalize_rows(feat_pack["full_lr"]) * 0.85,
        _l2_normalize_rows(feat_pack["full_tb"]) * 0.50,
        _l2_normalize_rows(feat_pack["upper_cls"]) * upper_weight,
        _l2_normalize_rows(feat_pack["upper_lr"]) * (upper_weight * 0.90),
        _l2_normalize_rows(feat_pack["upper_tb"]) * (upper_weight * 0.50),
        ori_ohe,
    ]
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


def train_distilled_accessory_bundle(
    teacher_df: pd.DataFrame,
    feat_pack: dict[str, np.ndarray],
    target_cols: tuple[str, ...] = DISTILLED_ACCESSORY_TARGETS,
    cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    VLM 教師データ（CSV / DataFrame）とマルチスケール DINOv2 特徴から、
    部位別マルチヘッド分類器＋直接 `pass_core` 分類器を 5-fold CV 付きで学習する。
    """
    ori_col = "orientation" if "orientation" in teacher_df.columns else "label_orientation"
    X, orientation_vocab = build_distilled_feature_matrix(feat_pack, teacher_df[ori_col])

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

    # 直接 pass_core 2値ヘッド（カスケード確率用）
    y_pass_bool = teacher_df["pass_core"].astype(bool).values
    y_pass_str = ["True" if v else "False" for v in y_pass_bool]
    pass_res = _fit_cv_logreg_head(X, y_pass_str, cv_splits=cv_splits, random_state=random_state)
    pos_idx = pass_res["classes"].index("True") if "True" in pass_res["classes"] else 0
    oof_p_pass = (
        pass_res["oof_proba"][:, pos_idx]
        if pass_res["constant_class"] is None
        else np.full(len(y_pass_bool), 1.0 if pass_res["constant_class"] == "True" else 0.0)
    )

    heads["pass_core"] = {
        "constant_class": pass_res["constant_class"],
        "classes": pass_res["classes"],
        "best_c": pass_res["best_c"],
        "model": pass_res["model"],
        "label_encoder": pass_res["label_encoder"],
    }
    metrics_rows.append(
        {
            "head": "pass_core (direct)",
            "n_classes": len(pass_res["classes"]),
            "best_c": pass_res["best_c"],
            "cv_acc": round(pass_res["cv_acc"], 4),
            "cv_macro_f1": round(pass_res["cv_macro_f1"], 4),
            "cv_ap": round(pass_res["cv_ap"], 4) if pass_res["cv_ap"] is not None else None,
        }
    )

    # 部位ヘッド OOF 予測からゴールデンルール合成した pass_core 精度も比較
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
    cascade_df = compute_cascade_table(y_pass_bool, oof_p_pass)

    bundle = {
        "version": "distilled_v1",
        "orientation_vocab": orientation_vocab,
        "target_cols": [c for c in target_cols if c in heads],
        "heads": heads,
        "n_train": len(teacher_df),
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


def predict_distilled_accessory_batch(
    items_df: pd.DataFrame,
    feat_pack: dict[str, np.ndarray],
    bundle: dict,
    require_pouch: bool = False,
    allow_occluded_left_arm: bool = True,
    allow_occluded_right_braid: bool = False,
    escalate_low: float = 0.20,
    escalate_high: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    蒸留バンドルで対象画像群をローカル推論し、部位予測・pass_core 確率・
    カスケードルーティング (`auto_pass` / `auto_ng` / `escalate_vlm`) を付与して返す。
    """
    ori_col = "orientation" if "orientation" in items_df.columns else "label_orientation"
    X, _ = build_distilled_feature_matrix(
        feat_pack,
        items_df[ori_col],
        orientation_vocab=bundle["orientation_vocab"],
    )

    heads = bundle["heads"]
    pred_states: dict[str, list[str]] = {}
    for col in bundle["target_cols"]:
        h = heads[col]
        if h["constant_class"] is not None:
            pred_states[col] = [str(h["constant_class"])] * len(items_df)
        else:
            proba = h["model"].predict_proba(X)
            idx = np.argmax(proba, axis=1)
            pred_states[col] = list(h["label_encoder"].inverse_transform(idx))

    ph = heads["pass_core"]
    if ph["constant_class"] is not None:
        p_pass = np.full(len(items_df), 1.0 if ph["constant_class"] == "True" else 0.0)
    else:
        proba = ph["model"].predict_proba(X)
        pos_idx = ph["classes"].index("True")
        p_pass = proba[:, pos_idx]

    rows = []
    for i, row in enumerate(items_df.itertuples(index=False)):
        st = {col: pred_states[col][i] for col in pred_states}
        judge = evaluate_vlm_golden_rules(
            st,
            require_pouch=require_pouch,
            allow_occluded_left_arm=allow_occluded_left_arm,
            allow_occluded_right_braid=allow_occluded_right_braid,
        )
        prob = float(p_pass[i])
        if prob >= escalate_high:
            route = "auto_pass"
        elif prob <= escalate_low:
            route = "auto_ng"
        else:
            route = "escalate_vlm"

        rows.append(
            {
                "image_id": str(getattr(row, "image_id", i)),
                "file_name": str(row.file_name),
                "file_path": str(row.file_path),
                "orientation": str(getattr(row, ori_col, "")),
                "framing": str(getattr(row, "label_framing", getattr(row, "framing", ""))),
                "leaf_path": str(getattr(row, "leaf_path", getattr(row, "final_leaf", ""))),
                "md5": str(feat_pack["md5s"][i]),
                "p_pass_core": round(prob, 4),
                "route": route,
                **judge,
                "armband_left": st.get("armband_left", ""),
                "armband_right": st.get("armband_right", ""),
                "braid_right": st.get("braid_right", ""),
                "braid_right_red_tie": st.get("braid_right_red_tie", ""),
                "braid_left": st.get("braid_left", ""),
                "pouch_left": st.get("pouch_left", ""),
                "pouch_right": st.get("pouch_right", ""),
                "pouch_count": 0,
                "notes": f"distilled p_pass_core={prob:.3f} | route={route}",
            }
        )

    pred_df = pd.DataFrame(rows)
    summary_df = (
        pred_df.groupby("orientation")
        .agg(
            total=("image_id", "count"),
            auto_pass=("route", lambda s: int((s == "auto_pass").sum())),
            escalate_vlm=("route", lambda s: int((s == "escalate_vlm").sum())),
            auto_ng=("route", lambda s: int((s == "auto_ng").sum())),
            rule_pass=("pass_core", "sum"),
        )
        .reset_index()
    )
    summary_df["local_saved_pct"] = (
        (summary_df["auto_pass"] + summary_df["auto_ng"]) / summary_df["total"] * 100.0
    ).round(1)
    return pred_df, summary_df
