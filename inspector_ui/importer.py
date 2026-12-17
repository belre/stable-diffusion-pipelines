"""Snapshot importer: copies images, masks, hints, and revisions into managed workspace."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from .db import InspectorDB, VALID_STATUSES, to_posix_rel

AUTO_ADOPT_BUCKETS = {"both_ok", "hidden_arm_ok", "ok", "clean"}

KNOWN_FACINGS = {
    "front",
    "three_quarter_left",
    "three_quarter_right",
    "side_left",
    "side_right",
    "back",
    "looking_back_left",
    "looking_back_right",
}
KNOWN_FRAMINGS = {"full_body", "cowboy_shot", "upper_body", "portrait", "close_up", "ambiguous"}
KNOWN_CAMERA_ANGLES = {"eye_level", "from_above", "from_below", "dutch_angle", "high_angle", "low_angle"}
KNOWN_BODY_FACINGS = {"front", "back", "looking_back", "side"}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _infer_meta_from_path(path_str: str) -> dict[str, str]:
    parts = [p.lower() for p in Path(path_str.replace("\\", "/")).parts]
    meta = {"facing": "unknown", "framing": "unknown", "body_facing": "unknown", "camera_angle": "unknown"}
    for part in parts:
        if part in KNOWN_FACINGS and meta["facing"] == "unknown":
            meta["facing"] = part
        if part in KNOWN_FRAMINGS and meta["framing"] == "unknown":
            meta["framing"] = part
        if part in KNOWN_CAMERA_ANGLES and meta["camera_angle"] == "unknown":
            meta["camera_angle"] = part
        if part in KNOWN_BODY_FACINGS and meta["body_facing"] == "unknown":
            meta["body_facing"] = part
    return meta


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


def _clean_float(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _resolve_input_file(raw_path: str, base_dirs: list[Path]) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_file():
        return p
    norm = raw_path.replace("\\", "/")
    for base in base_dirs:
        cand = base / norm
        if cand.is_file():
            return cand
        # Fallback: match by basename under base_dir if relocated
        by_name = base / Path(norm).name
        if by_name.is_file():
            return by_name
    return None


def _build_filename_index(search_dirs: list[Path]) -> dict[str, Path]:
    idx: dict[str, Path] = {}
    for d in search_dirs:
        if not d or not d.is_dir():
            continue
        for p in d.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                idx.setdefault(p.name, p)
    return idx


def _copy_managed(src: Path, dst_dir: Path, dst_name: str, workspace_dir: Path) -> str:
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / dst_name
    shutil.copy2(src, dst)
    return to_posix_rel(dst, workspace_dir)


def import_snapshot(
    db: InspectorDB,
    project_name: str = "",
    base_character: str = "",
    source_dir: str | Path | None = None,
    confirmed_csv: str | Path | None = None,
    prep_csv: str | Path | None = None,
    batch_csv: str | Path | None = None,
    adopted_csv: str | Path | None = None,
) -> dict[str, Any]:
    """
    Create a new immutable snapshot project and copy-consolidate all assets,
    layers (masks/color hints), and initial revisions into inspector_workspace/.
    """
    base_dirs: list[Path] = []
    for cand in (source_dir, confirmed_csv, prep_csv, batch_csv, adopted_csv):
        if cand:
            cp = Path(cand)
            if cp.is_dir():
                base_dirs.append(cp)
            elif cp.is_file():
                base_dirs.append(cp.parent)

    # Auto-discover standard CSVs inside source_dir if omitted
    if source_dir and Path(source_dir).is_dir():
        sd = Path(source_dir)
        if not confirmed_csv:
            for name in ("confirmed_merged_all.csv", "audit_results.csv"):
                if (sd / name).is_file():
                    confirmed_csv = sd / name
                    break
        if not prep_csv and (sd / "braid_inpaint_prep.csv").is_file():
            prep_csv = sd / "braid_inpaint_prep.csv"
        if not batch_csv:
            for name in ("comfy_batch_results.csv", "braid_comfy_batch.csv"):
                if (sd / name).is_file():
                    batch_csv = sd / name
                    break
        if not adopted_csv:
            for p in sorted(sd.glob("adopted_*.csv")):
                adopted_csv = p
                break

    proj = db.create_project(
        name=project_name,
        base_character=base_character,
        config={
            "imported_from": str(source_dir or ""),
            "confirmed_csv": str(confirmed_csv or ""),
            "prep_csv": str(prep_csv or ""),
            "batch_csv": str(batch_csv or ""),
            "adopted_csv": str(adopted_csv or ""),
        },
    )
    proj_dir = db.resolve_path(proj["storage_rel_dir"])
    orig_dir = proj_dir / "orig"
    layers_dir = proj_dir / "layers"
    revs_dir = proj_dir / "revisions"

    file_index = _build_filename_index(base_dirs)

    def find_file(raw: str, fallback_name: str = "") -> Path | None:
        p = _resolve_input_file(raw, base_dirs)
        if p:
            return p
        if raw:
            name = Path(raw.replace("\\", "/")).name
            if name in file_index:
                return file_index[name]
        if fallback_name and fallback_name in file_index:
            return file_index[fallback_name]
        return None

    # Merge records keyed by orig_file_name
    records: dict[str, dict[str, Any]] = {}

    def ensure_rec(fname: str) -> dict[str, Any]:
        if fname not in records:
            records[fname] = {
                "orig_file_name": fname,
                "orig_src": None,
                "audit_bucket": "unknown",
                "is_repair_target": True,
                "facing": "unknown",
                "framing": "unknown",
                "body_facing": "unknown",
                "camera_angle": "unknown",
                "head_scale": None,
                "extra_meta": {},
                "status": "pending",
                "layers": {},
                "pass1_src": None,
                "pass2_entries": [],
            }
        return records[fname]

    def apply_meta(rec: dict[str, Any], row: dict[str, Any], src_path: Path | None) -> None:
        inferred = _infer_meta_from_path(str(src_path or row.get("file_path") or row.get("orig_path") or ""))
        for col_candidates, target_key in (
            (("facing", "orientation", "label_orientation"), "facing"),
            (("framing", "shot_type"), "framing"),
            (("body_facing", "shoulder_zone"), "body_facing"),
            (("camera_angle", "camera_angle_zone"), "camera_angle"),
        ):
            val = ""
            for c in col_candidates:
                if c in row and _clean_str(row[c]):
                    val = _clean_str(row[c])
                    break
            if val and rec[target_key] == "unknown":
                rec[target_key] = val
            elif rec[target_key] == "unknown" and inferred[target_key] != "unknown":
                rec[target_key] = inferred[target_key]

        hs = _clean_float(row.get("head_scale"))
        if hs is not None and rec["head_scale"] is None:
            rec["head_scale"] = hs

    # 1. confirmed_merged_all.csv (full audit snapshot)
    if confirmed_csv and Path(confirmed_csv).is_file():
        df = pd.read_csv(confirmed_csv)
        for row in df.to_dict(orient="records"):
            fname = _clean_str(row.get("file_name"))
            if not fname:
                continue
            rec = ensure_rec(fname)
            src = find_file(_clean_str(row.get("file_path")), fname)
            if src:
                rec["orig_src"] = src
            bucket = _clean_str(row.get("confirmed_bucket") or row.get("repair_bucket") or "unknown")
            rec["audit_bucket"] = bucket
            if bucket.lower() in AUTO_ADOPT_BUCKETS:
                rec["is_repair_target"] = False
                rec["status"] = "auto_adopted"
            else:
                rec["is_repair_target"] = True
                rec["status"] = "pending"
            apply_meta(rec, row, src)

    # 2. braid_inpaint_prep.csv (repair targets + masks + color hints)
    if prep_csv and Path(prep_csv).is_file():
        df = pd.read_csv(prep_csv)
        for row in df.to_dict(orient="records"):
            fname = _clean_str(row.get("file_name"))
            if not fname:
                continue
            rec = ensure_rec(fname)
            src = find_file(_clean_str(row.get("file_path")), fname)
            if src and rec["orig_src"] is None:
                rec["orig_src"] = src
            rec["is_repair_target"] = True
            if rec["status"] == "auto_adopted":
                rec["status"] = "pending"
            apply_meta(rec, row, src)

            layer_col_map = {
                "erase_mask": ("erase_mask_path",),
                "erase_color_hint": ("erase_guided_path", "telea_guided_path"),
                "add_mask": ("mask_path", "add_mask_path"),
                "add_color_hint": ("guided_path", "add_guided_path", "color_hint_path"),
            }
            for ltype, cols in layer_col_map.items():
                for c in cols:
                    lp = find_file(_clean_str(row.get(c)))
                    if lp:
                        rec["layers"][ltype] = lp
                        break

    # 3. batch_csv / adopted_csv (Pass1 / Pass2 results and optional decisions)
    for csv_path, is_adopted in ((batch_csv, False), (adopted_csv, True)):
        if not csv_path or not Path(csv_path).is_file():
            continue
        df = pd.read_csv(csv_path)
        for row in df.to_dict(orient="records"):
            fname = _clean_str(row.get("file_name"))
            if not fname:
                continue
            rec = ensure_rec(fname)
            orig_p = find_file(_clean_str(row.get("orig_path")), fname)
            if orig_p and rec["orig_src"] is None:
                rec["orig_src"] = orig_p
            p1_p = find_file(_clean_str(row.get("pass1_path")))
            if p1_p:
                rec["pass1_src"] = p1_p
            fin_p = find_file(_clean_str(row.get("final_path")))
            if fin_p:
                seed_val = row.get("seed")
                seed_int = int(seed_val) if seed_val is not None and not pd.isna(seed_val) else None
                rec["pass2_entries"].append({"path": fin_p, "seed": seed_int})
            if is_adopted:
                dec = _clean_str(row.get("decision")).lower()
                if dec in VALID_STATUSES:
                    rec["status"] = dec
            apply_meta(rec, row, orig_p)

    # 4. Fallback: if no CSVs yielded records, scan source_dir directly for images
    if not records and source_dir and Path(source_dir).is_dir():
        for p in sorted(Path(source_dir).rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                rec = ensure_rec(p.name)
                rec["orig_src"] = p
                apply_meta(rec, {}, p)

    imported_count = 0
    skipped_count = 0

    for idx, (fname, rec) in enumerate(sorted(records.items()), start=1):
        orig_src: Path | None = rec["orig_src"]
        if orig_src is None or not orig_src.is_file():
            skipped_count += 1
            continue

        stem = Path(fname).stem
        ext = orig_src.suffix.lower() or ".png"
        orig_rel = _copy_managed(orig_src, orig_dir, f"{idx:05d}_{stem}{ext}", db.workspace_dir)

        asset_id = db.insert_asset(
            project_id=proj["id"],
            orig_file_name=fname,
            orig_rel_path=orig_rel,
            audit_bucket=rec["audit_bucket"],
            is_repair_target=rec["is_repair_target"],
            facing=rec["facing"],
            framing=rec["framing"],
            body_facing=rec["body_facing"],
            camera_angle=rec["camera_angle"],
            head_scale=rec["head_scale"],
            extra_meta=rec["extra_meta"],
            status=rec["status"],
        )

        # Register orig as revision 0
        orig_rev = db.add_revision(
            asset_id=asset_id,
            stage="orig",
            rel_path=orig_rel,
            round_no=0,
            set_as_current=True,
        )
        parent_id = orig_rev["id"]

        # Copy & register layers
        asset_layer_dir = layers_dir / f"asset_{asset_id:05d}"
        for ltype, lpath in rec["layers"].items():
            lrel = _copy_managed(lpath, asset_layer_dir, f"{ltype}_v1.png", db.workspace_dir)
            db.add_layer(
                asset_id=asset_id,
                layer_type=ltype,
                rel_path=lrel,
                source="import",
                sha256=sha256_file(db.resolve_path(lrel)),
            )

        # Copy & register Pass 1 if present
        asset_rev_dir = revs_dir / f"asset_{asset_id:05d}"
        if rec["pass1_src"] and rec["pass1_src"].is_file():
            p1_rel = _copy_managed(rec["pass1_src"], asset_rev_dir, "r1_pass1.png", db.workspace_dir)
            p1_rev = db.add_revision(
                asset_id=asset_id,
                stage="pass1",
                rel_path=p1_rel,
                parent_rev_id=parent_id,
                round_no=1,
                set_as_current=not bool(rec["pass2_entries"]),
                set_as_pass1=True,
            )
            parent_id = p1_rev["id"]

        # Copy & register Pass 2 revisions if present
        for p2_i, entry in enumerate(rec["pass2_entries"], start=1):
            p2_src = entry["path"]
            if not p2_src.is_file():
                continue
            sd = entry["seed"]
            sd_tag = f"_s{sd}" if sd is not None else f"_{p2_i}"
            p2_rel = _copy_managed(p2_src, asset_rev_dir, f"r1_pass2{sd_tag}.png", db.workspace_dir)
            db.add_revision(
                asset_id=asset_id,
                stage="pass2",
                rel_path=p2_rel,
                parent_rev_id=parent_id,
                round_no=1,
                seed=sd,
                set_as_current=True,
            )

        imported_count += 1

    updated_proj = db.get_project(proj["id"])
    return {
        "project": updated_proj,
        "imported": imported_count,
        "skipped": skipped_count,
    }


def import_snapshot_from_zip(
    db: InspectorDB,
    zip_path: Path,
    project_name: str = "",
    base_character: str = "",
) -> dict[str, Any]:
    """Extract an uploaded ZIP archive into a temp directory and run import_snapshot."""
    with tempfile.TemporaryDirectory(prefix="inspector_zip_import_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                target = (tmp_root / member.filename).resolve()
                if tmp_root.resolve() not in target.parents and target != tmp_root.resolve():
                    raise ValueError(f"Unsafe ZIP entry: {member.filename}")
            zf.extractall(tmp_root)

        # If ZIP wraps everything in a single top-level directory, unwrap it
        entries = [p for p in tmp_root.iterdir() if p.name != "__MACOSX"]
        root_dir = entries[0] if len(entries) == 1 and entries[0].is_dir() else tmp_root

        return import_snapshot(
            db=db,
            project_name=project_name,
            base_character=base_character,
            source_dir=root_dir,
        )
