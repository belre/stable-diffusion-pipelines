"""Dataset exporter merging auto_adopted + adopt assets into metadata folder hierarchies."""

from __future__ import annotations

import io
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .db import InspectorDB


def _safe_folder(val: str) -> str:
    clean = (val or "unknown").strip().replace("/", "_").replace("\\", "_")
    return clean or "unknown"


def _collect_export_items(
    db: InspectorDB,
    project_id: int,
    task_key: str | None = None,
    include_auto_adopted: bool = True,
    include_adopted: bool = True,
    include_framing: bool = True,
    include_camera_angle: bool = False,
) -> list[dict[str, Any]]:
    statuses: set[str] = set()
    if include_adopted:
        statuses.add("adopt")
    if include_auto_adopted:
        statuses.add("auto_adopted")

    listed = db.list_assets(project_id=project_id, task_key=task_key, limit=100000)
    items: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for asset in listed["items"]:
        if asset["status"] not in statuses:
            continue
        src_rel = asset.get("current_rel_path") or asset["orig_rel_path"]
        src_path = db.resolve_path(src_rel)
        if not src_path.is_file():
            continue

        parts = [_safe_folder(asset.get("facing", "unknown"))]
        if include_framing:
            parts.append(_safe_folder(asset.get("framing", "unknown")))
        if include_camera_angle:
            ca = (asset.get("camera_angle") or "").strip()
            if ca and ca != "unknown":
                parts.append(_safe_folder(ca))

        prefix = "repaired_" if asset["is_repair_target"] else ""
        orig_name = Path(asset["orig_file_name"]).name
        out_name = f"{prefix}{orig_name}"
        if out_name in seen_names:
            stem = Path(out_name).stem
            ext = Path(out_name).suffix or ".png"
            out_name = f"{stem}_a{asset['id']}{ext}"
        seen_names.add(out_name)

        rel_export = "/".join([*parts, out_name])
        items.append(
            {
                "src_path": src_path,
                "export_rel_path": rel_export,
                "row": {
                    "file_name": out_name,
                    "orig_file_name": asset["orig_file_name"],
                    "asset_id": asset["id"],
                    "task_key": asset.get("task_key", "braid"),
                    "status": asset["status"],
                    "source": asset["audit_bucket"] if not asset["is_repair_target"] else "repaired_adopted",
                    "facing": asset.get("facing", "unknown"),
                    "framing": asset.get("framing", "unknown"),
                    "body_facing": asset.get("body_facing", "unknown"),
                    "camera_angle": asset.get("camera_angle", "unknown"),
                    "head_scale": asset.get("head_scale"),
                    "round_count": asset.get("round_count", 0),
                    "has_manual_edit": asset.get("has_manual_edit", False),
                    "current_stage": asset.get("current_stage", "orig"),
                    "export_rel_path": rel_export,
                },
            }
        )
    return items


def export_project_to_dir(
    db: InspectorDB,
    project_id: int,
    output_dir: str | Path | None = None,
    task_key: str | None = None,
    include_auto_adopted: bool = True,
    include_adopted: bool = True,
    include_framing: bool = True,
    include_camera_angle: bool = False,
) -> dict[str, Any]:
    """Export merged dataset to a directory + video_keyframes_manifest.csv."""
    proj = db.get_project(project_id)
    if not proj:
        raise KeyError(f"Project {project_id} not found")

    if output_dir:
        out_root = Path(output_dir).expanduser().resolve()
    else:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_root = db.resolve_path(proj["storage_rel_dir"]) / "exports" / f"export_{ts}"
    out_root.mkdir(parents=True, exist_ok=True)

    items = _collect_export_items(
        db=db,
        project_id=project_id,
        task_key=task_key,
        include_auto_adopted=include_auto_adopted,
        include_adopted=include_adopted,
        include_framing=include_framing,
        include_camera_angle=include_camera_angle,
    )

    rows = []
    for item in items:
        dst = out_root / Path(item["export_rel_path"])
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item["src_path"], dst)
        row = dict(item["row"])
        row["export_path"] = str(dst.resolve())
        rows.append(row)

    manifest_path = out_root / "video_keyframes_manifest.csv"
    df = pd.DataFrame(rows)
    df.to_csv(manifest_path, index=False, encoding="utf-8-sig")

    return {
        "project_id": project_id,
        "output_dir": str(out_root),
        "manifest_path": str(manifest_path),
        "exported_count": len(rows),
        "by_status": df["status"].value_counts().to_dict() if len(df) > 0 else {},
        "by_facing": df["facing"].value_counts().to_dict() if len(df) > 0 else {},
    }


def export_project_zip_bytes(
    db: InspectorDB,
    project_id: int,
    task_key: str | None = None,
    include_auto_adopted: bool = True,
    include_adopted: bool = True,
    include_framing: bool = True,
    include_camera_angle: bool = False,
) -> tuple[bytes, str]:
    """Build an in-memory ZIP archive of the merged dataset + manifest CSV for browser download."""
    proj = db.get_project(project_id)
    if not proj:
        raise KeyError(f"Project {project_id} not found")

    items = _collect_export_items(
        db=db,
        project_id=project_id,
        task_key=task_key,
        include_auto_adopted=include_auto_adopted,
        include_adopted=include_adopted,
        include_framing=include_framing,
        include_camera_angle=include_camera_angle,
    )

    buf = io.BytesIO()
    rows = []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in items:
            zf.write(item["src_path"], arcname=item["export_rel_path"])
            rows.append(item["row"])
        csv_buf = io.StringIO()
        pd.DataFrame(rows).to_csv(csv_buf, index=False)
        zf.writestr("video_keyframes_manifest.csv", csv_buf.getvalue().encode("utf-8-sig"))

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{proj['slug']}_export_{ts}.zip"
    return buf.getvalue(), filename
