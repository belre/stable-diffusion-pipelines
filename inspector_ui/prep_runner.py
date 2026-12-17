"""Auto-generation of missing masks & color hints by reusing colab/snapshot-inspector/common/braid_inpaint_prep.py."""

from __future__ import annotations

import shutil
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from .db import InspectorDB, to_posix_rel
from .importer import sha256_file

REPO_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOT_INSPECTOR_DIR = REPO_ROOT / "colab" / "snapshot-inspector"

ALL_PREP_LAYERS = ("erase_mask", "erase_color_hint", "add_mask", "add_color_hint")


def _ensure_common_on_path() -> None:
    p = str(SNAPSHOT_INSPECTOR_DIR)
    if p not in sys.path and SNAPSHOT_INSPECTOR_DIR.is_dir():
        sys.path.insert(0, p)


def discover_default_yolo_weights() -> str:
    """Return a default braid YOLO weights path if present in the repo, else empty string."""
    if not SNAPSHOT_INSPECTOR_DIR.is_dir():
        return ""
    for pat in ("**/braid*yolo*.pt", "**/model/*braid*.pt", "**/*yolo*best.pt"):
        for cand in sorted(SNAPSHOT_INSPECTOR_DIR.glob(pat)):
            if cand.is_file():
                return str(cand)
    return ""


def load_wholebody_model(device: str | None = None):
    """Lazily initialize RTMPose Wholebody from common.models."""
    _ensure_common_on_path()
    try:
        from common.models import init_wholebody
    except ImportError as exc:
        raise RuntimeError(
            f"マスク自動生成には rtmlib / onnxruntime / opencv-python が必要です: {exc}"
        ) from exc
    dev = None if (not device or device == "auto") else device
    return init_wholebody(device=dev)


def _run_braid_prep_batch(
    items_df: pd.DataFrame,
    wholebody: Any,
    output_dir: str,
    params: dict[str, Any],
) -> pd.DataFrame:
    _ensure_common_on_path()
    try:
        from common.braid_inpaint_prep import prepare_braid_inpaint_batch
    except ImportError as exc:
        raise RuntimeError(
            f"braid_inpaint_prep の読み込みに失敗しました (opencv-python 等を確認してください): {exc}"
        ) from exc

    yolo_weights = str(params.get("erase_yolo_weights") or "").strip() or None
    stamp_path = str(params.get("stamp_png_path") or "").strip() or None
    return prepare_braid_inpaint_batch(
        items_df=items_df,
        wholebody=wholebody,
        output_dir=output_dir,
        side=str(params.get("side") or "right"),
        stamp_png_path=stamp_path,
        generate_erase_mask=bool(params.get("generate_erase_mask", True)),
        erase_yolo_weights=yolo_weights,
        erase_yolo_conf=float(params.get("erase_yolo_conf", 0.25)),
        erase_yolo_device=params.get("erase_yolo_device", 0),
        length_mult=float(params.get("length_mult", 1.65)),
        width_mult=float(params.get("width_mult", 0.26)),
        mask_dilate_mult=float(params.get("mask_dilate_mult", 0.22)),
        mask_blur_radius=float(params.get("mask_blur_radius", 6.0)),
    )


def ensure_asset_prep_layers(
    db: InspectorDB,
    asset: dict[str, Any],
    task_key: str,
    params: dict[str, Any] | None = None,
    wholebody: Any = None,
    overwrite: bool = False,
    required_layers: tuple[str, ...] = ALL_PREP_LAYERS,
    prep_fn: Callable[..., pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """
    Generate missing masks/color hints for a single asset using braid_inpaint_prep
    and register them into asset_layers under task_key.
    Existing layers are preserved unless overwrite=True.
    """
    cfg = params or {}
    active = asset.get("active_layers") or db.get_active_layers(asset["id"], task_key=task_key)
    missing = [lt for lt in required_layers if overwrite or lt not in active]
    if not missing:
        return {"status": "skipped_exists", "created": []}

    proj = db.get_project(asset["project_id"])
    proj_dir = db.resolve_path(proj["storage_rel_dir"])
    src_rel = asset.get("current_rel_path") or asset["orig_rel_path"]
    # For initial prep, orig image is the cleanest reference for pose/color sampling
    orig_path = db.resolve_path(asset["orig_rel_path"])
    if not orig_path.is_file():
        orig_path = db.resolve_path(src_rel)

    items_df = pd.DataFrame(
        [
            {
                "file_name": asset["orig_file_name"],
                "file_path": str(orig_path),
                "orientation": asset.get("facing") or "unknown",
            }
        ]
    )

    runner = prep_fn or _run_braid_prep_batch
    with tempfile.TemporaryDirectory(prefix="inspector_prep_") as tmp_dir:
        res_df = runner(items_df=items_df, wholebody=wholebody, output_dir=tmp_dir, params=cfg)
        if res_df is None or len(res_df) == 0:
            return {"status": "empty_result", "created": []}
        row = res_df.iloc[0].to_dict()
        if str(row.get("status", "")) != "ok":
            return {"status": str(row.get("status", "failed")), "created": []}

        col_to_layer = {
            "erase_mask_path": "erase_mask",
            "erase_guided_path": "erase_color_hint",
            "mask_path": "add_mask",
            "guided_path": "add_color_hint",
        }
        asset_layer_dir = proj_dir / "layers" / f"asset_{asset['id']:05d}" / task_key
        asset_layer_dir.mkdir(parents=True, exist_ok=True)

        created: list[str] = []
        for col, ltype in col_to_layer.items():
            if ltype not in missing:
                continue
            raw_p = str(row.get(col) or "").strip()
            if not raw_p:
                continue
            src_file = Path(raw_p)
            if not src_file.is_file():
                continue
            prev = active.get(ltype)
            next_ver = (int(prev["version_no"]) + 1) if prev else 1
            dst = asset_layer_dir / f"{ltype}_v{next_ver}.png"
            shutil.copy2(src_file, dst)
            rel_path = to_posix_rel(dst, db.workspace_dir)
            db.add_layer(
                asset_id=asset["id"],
                layer_type=ltype,
                rel_path=rel_path,
                source="auto_prep",
                sha256=sha256_file(dst),
                mark_manual=False,
                task_key=task_key,
            )
            created.append(ltype)

    return {"status": "ok", "created": created}


class PrepJobManager:
    """Async job manager for batch-generating missing masks and color hints."""

    def __init__(
        self,
        db: InspectorDB,
        wholebody_factory: Callable[[str | None], Any] | None = None,
        prep_fn: Callable[..., pd.DataFrame] | None = None,
    ):
        self.db = db
        self.wholebody_factory = wholebody_factory or load_wholebody_model
        self.prep_fn = prep_fn
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prep-job")

    def submit_prep_job(
        self,
        project_id: int,
        task_key: str | None = None,
        target_statuses: list[str] | None = None,
        asset_ids: list[int] | None = None,
        overwrite: bool = False,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tk = task_key or self.db.get_default_task_key(project_id)
        cfg = dict(params or {})

        if asset_ids:
            assets = [self.db.get_asset(aid, include_details=True, task_key=tk) for aid in asset_ids]
            assets = [a for a in assets if a and a["project_id"] == project_id]
        else:
            statuses = target_statuses or ["re_erase", "re_add"]
            seen: set[int] = set()
            assets = []
            for st in statuses:
                listed = self.db.list_assets(project_id=project_id, task_key=tk, status=st, limit=10000)
                for brief in listed["items"]:
                    if brief["id"] not in seen:
                        seen.add(brief["id"])
                        full = self.db.get_asset(brief["id"], include_details=True, task_key=tk)
                        if full:
                            assets.append(full)

        proj = self.db.get_project(project_id)
        log_path = self.db.resolve_path(proj["storage_rel_dir"]) / "logs" / f"prep_{uuid.uuid4().hex[:8]}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_rel = to_posix_rel(log_path, self.db.workspace_dir)

        job = self.db.create_job(
            project_id=project_id,
            job_type="prep_masks",
            template_name="braid_inpaint_prep",
            params={**cfg, "overwrite": overwrite, "target_statuses": target_statuses, "asset_count": len(assets)},
            total=len(assets),
            log_rel_path=log_rel,
            task_key=tk,
        )

        self.executor.submit(
            self._run_prep_job,
            job["id"],
            tk,
            assets,
            overwrite,
            cfg,
            log_path,
        )
        return job

    def _run_prep_job(
        self,
        job_id: int,
        task_key: str,
        assets: list[dict[str, Any]],
        overwrite: bool,
        params: dict[str, Any],
        log_path: Path,
    ) -> None:
        def write_log(line: str) -> None:
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(f"{line}\n")

        self.db.update_job(job_id, status="running", message=f"マスク自動生成 準備中 [{task_key}] ({len(assets)} 枚)")
        done = 0
        created_assets = 0
        skipped_assets = 0
        failed_assets = 0

        try:
            wholebody = None
            for asset in assets:
                active = asset.get("active_layers", {})
                if not overwrite and all(lt in active for lt in ALL_PREP_LAYERS):
                    skipped_assets += 1
                    done += 1
                    msg = f"[SKIP] asset#{asset['id']} ({asset['orig_file_name']}): 既存レイヤーあり"
                    write_log(msg)
                    self.db.update_job(job_id, progress=done, message=msg)
                    continue

                if wholebody is None:
                    self.db.update_job(job_id, message="RTMPose Wholebody モデルを初期化中...")
                    wholebody = self.wholebody_factory(params.get("device"))

                try:
                    res = ensure_asset_prep_layers(
                        db=self.db,
                        asset=asset,
                        task_key=task_key,
                        params=params,
                        wholebody=wholebody,
                        overwrite=overwrite,
                        prep_fn=self.prep_fn,
                    )
                    if res["status"] == "ok":
                        created_assets += 1
                        msg = f"[OK] asset#{asset['id']} ({asset['orig_file_name']}): {', '.join(res['created'])}"
                    elif res["status"] == "skipped_exists":
                        skipped_assets += 1
                        msg = f"[SKIP] asset#{asset['id']} ({asset['orig_file_name']}): 既存あり"
                    else:
                        failed_assets += 1
                        msg = f"[WARN] asset#{asset['id']} ({asset['orig_file_name']}): {res['status']}"
                    write_log(msg)
                except Exception as exc:
                    failed_assets += 1
                    msg = f"[ERR] asset#{asset['id']}: {exc}"
                    write_log(msg)

                done += 1
                self.db.update_job(job_id, progress=done, message=msg)

            final_status = "completed" if failed_assets == 0 else "completed_with_errors"
            self.db.update_job(
                job_id,
                status=final_status,
                progress=done,
                message=f"完了: 生成 {created_assets} / スキップ {skipped_assets} / 失敗・検出不可 {failed_assets}",
                finished=True,
            )
        except Exception as exc:
            write_log(f"[FATAL] {exc}")
            self.db.update_job(job_id, status="failed", message=str(exc), finished=True)
