"""Cross-platform multi-layer PSD writer (pure Python) and reader (psd-tools).

Supports round-trip manual editing with Photocraft / Photoshop / GIMP / CLIP STUDIO:
- Download: bundles orig, base_before_edit, erase_color_hint, erase_mask,
  add_color_hint, add_mask, and an empty manual_edit layer into a single 8-bit RGBA PSD.
- Upload: parses layers by normalized name, detects changed layers via SHA-256 pixel hash,
  and extracts updated masks (grayscale L) / hints & manual_edit (RGB).
"""

from __future__ import annotations

import hashlib
import io
import struct
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from psd_tools import PSDImage

from .db import InspectorDB, to_posix_rel

# Canonical layer names (bottom -> top order in exported PSD)
PSD_LAYER_SPEC = [
    ("orig", "rgb", True, "元画像（最下層・参照用・編集不要）"),
    ("base_before_edit", "rgb", True, "実行前のベース画像（Pass1 または最新）"),
    ("erase_color_hint", "rgb", False, "消去時のカラーヒント（Telea ガイド等）"),
    ("erase_mask", "mask", False, "消去マスク（白＝消去する領域、黒＝保護）"),
    ("add_color_hint", "rgb", False, "付与時のカラーヒント（三つ編み等の色ガイド）"),
    ("add_mask", "mask", False, "付与マスク（白＝付与する領域、黒＝保護）"),
    ("manual_edit", "rgb_optional", False, "完成画像を直接手描き修正した場合のレイヤー（任意）"),
    ("orig_ref_top", "rgb", False, "元画像コピー（最上層・非表示・位置合わせ確認専用・取込時は無視）"),
]

# Layer types stored in asset_layers table
IMPORTABLE_LAYER_TYPES = {
    "erase_mask": "mask",
    "erase_color_hint": "rgb",
    "add_mask": "mask",
    "add_color_hint": "rgb",
    "manual_mask": "mask",
}

LAYER_ALIASES = {
    "erase_mask": "erase_mask",
    "erase-mask": "erase_mask",
    "erasemask": "erase_mask",
    "erase_color_hint": "erase_color_hint",
    "erase-color-hint": "erase_color_hint",
    "erase_guided": "erase_color_hint",
    "telea_guided": "erase_color_hint",
    "add_mask": "add_mask",
    "add-mask": "add_mask",
    "addmask": "add_mask",
    "add_color_hint": "add_color_hint",
    "add-color-hint": "add_color_hint",
    "color_hint": "add_color_hint",
    "add_guided": "add_color_hint",
    "manual_mask": "manual_mask",
    "manual_edit": "manual_edit",
    "manual-edit": "manual_edit",
    "manual": "manual_edit",
}


def _packbits_encode_row(row_bytes: bytes) -> bytes:
    """Adobe PackBits RLE encoder for a single scanline."""
    n = len(row_bytes)
    out = bytearray()
    i = 0
    while i < n:
        # Check for run of identical bytes (length >= 3)
        run_end = i + 1
        b0 = row_bytes[i]
        while run_end < n and run_end - i < 128 and row_bytes[run_end] == b0:
            run_end += 1
        run_len = run_end - i
        if run_len >= 3:
            out.append((257 - run_len) & 0xFF)
            out.append(b0)
            i = run_end
            continue

        # Collect literal bytes until a run of >= 3 or 128 bytes
        lit_start = i
        i += 1
        while i < n and (i - lit_start) < 128:
            if i + 2 < n and row_bytes[i] == row_bytes[i + 1] == row_bytes[i + 2]:
                break
            i += 1
        lit_len = i - lit_start
        out.append((lit_len - 1) & 0xFF)
        out.extend(row_bytes[lit_start:i])
    return bytes(out)


def _encode_channel_rle(ch_2d: np.ndarray) -> bytes:
    """Encode a 2D uint8 channel (H, W) with PSD PackBits RLE (compression=1)."""
    h = ch_2d.shape[0]
    row_chunks: list[bytes] = []
    row_lengths: list[int] = []
    for y in range(h):
        enc = _packbits_encode_row(ch_2d[y].tobytes())
        row_chunks.append(enc)
        row_lengths.append(len(enc))
    header = struct.pack(">H", 1) + struct.pack(f">{h}H", *row_lengths)
    return header + b"".join(row_chunks)


def _pascal_string_padded4(name: str) -> bytes:
    raw = name.encode("ascii", errors="replace")[:255]
    total = 1 + len(raw)
    pad = (4 - (total % 4)) % 4
    return bytes([len(raw)]) + raw + (b"\x00" * pad)


def write_multilayer_psd(
    layers: list[tuple[str, Image.Image, bool]],
    canvas_size: tuple[int, int],
) -> bytes:
    """
    Build a standards-compliant 8-bit RGBA Adobe PSD (Version 1, PackBits RLE)
    from a bottom-to-top list of (name, PIL_Image, visible).
    """
    w, h = canvas_size
    prepared: list[tuple[str, np.ndarray, bool]] = []
    for name, img, visible in layers:
        rgba = img.convert("RGBA")
        if rgba.size != (w, h):
            rgba = rgba.resize((w, h), Image.Resampling.LANCZOS)
        prepared.append((name, np.array(rgba, dtype=np.uint8), visible))

    # Pre-encode all layer channels (channel IDs: -1=A, 0=R, 1=G, 2=B)
    layer_records = bytearray()
    channel_data_blocks = bytearray()

    for name, arr, visible in prepared:
        ch_order = [(-1, arr[:, :, 3]), (0, arr[:, :, 0]), (1, arr[:, :, 1]), (2, arr[:, :, 2])]
        encoded_chs = [(cid, _encode_channel_rle(ch_2d)) for cid, ch_2d in ch_order]

        # Layer bounding box: top, left, bottom, right
        layer_records.extend(struct.pack(">iiii", 0, 0, h, w))
        layer_records.extend(struct.pack(">H", len(encoded_chs)))
        for cid, enc in encoded_chs:
            layer_records.extend(struct.pack(">hI", cid, len(enc)))

        # Blend mode signature + key ('norm'), opacity=255, clipping=0, flags (bit1=hidden), filler=0
        flags = 0 if visible else 2
        layer_records.extend(b"8BIMnorm")
        layer_records.extend(struct.pack(">BBBB", 255, 0, flags, 0))

        # Extra data: mask len (0) + blending ranges len (0) + padded Pascal layer name
        extra = struct.pack(">II", 0, 0) + _pascal_string_padded4(name)
        layer_records.extend(struct.pack(">I", len(extra)))
        layer_records.extend(extra)

        for _, enc in encoded_chs:
            channel_data_blocks.extend(enc)

    # Layer Info section (must be padded to even byte count)
    layer_info_body = struct.pack(">h", len(prepared)) + bytes(layer_records) + bytes(channel_data_blocks)
    if len(layer_info_body) % 2 == 1:
        layer_info_body += b"\x00"

    # Layer and Mask Information = Layer Info + Global Layer Mask Info (len=0)
    layer_and_mask_body = (
        struct.pack(">I", len(layer_info_body))
        + layer_info_body
        + struct.pack(">I", 0)
    )

    # Merged composite preview (bottom-most visible layer or first layer)
    merged = Image.new("RGBA", (w, h), (0, 0, 0, 255))
    for _, arr, visible in prepared:
        if visible:
            merged = Image.alpha_composite(merged, Image.fromarray(arr, mode="RGBA"))
    merged_np = np.array(merged, dtype=np.uint8)

    # Composite Image Data Section (compression=1 PackBits, planar R, G, B, A)
    comp_row_lengths: list[int] = []
    comp_chunks: list[bytes] = []
    for c_idx in (0, 1, 2, 3):
        ch = merged_np[:, :, c_idx]
        for y in range(h):
            enc = _packbits_encode_row(ch[y].tobytes())
            comp_row_lengths.append(len(enc))
            comp_chunks.append(enc)
    image_data_section = (
        struct.pack(">H", 1)
        + struct.pack(f">{len(comp_row_lengths)}H", *comp_row_lengths)
        + b"".join(comp_chunks)
    )

    # Assemble full PSD
    out = bytearray()
    # 1. File Header (26 bytes): 8BPS, version=1, reserved=6B, channels=4, H, W, depth=8, mode=3(RGB)
    out.extend(b"8BPS")
    out.extend(struct.pack(">H6sHIIHH", 1, b"\x00" * 6, 4, h, w, 8, 3))
    # 2. Color Mode Data (0)
    out.extend(struct.pack(">I", 0))
    # 3. Image Resources (0)
    out.extend(struct.pack(">I", 0))
    # 4. Layer and Mask Info
    out.extend(struct.pack(">I", len(layer_and_mask_body)))
    out.extend(layer_and_mask_body)
    # 5. Image Data
    out.extend(image_data_section)
    return bytes(out)


def _image_pixel_sha256(img: Image.Image, mode: str) -> str:
    arr = np.array(img.convert(mode), dtype=np.uint8)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def build_asset_psd(db: InspectorDB, asset_id: int, task_key: str | None = None) -> tuple[bytes, str]:
    """Generate a multi-layer working .psd bundle for the specified asset and target part task."""
    asset = db.get_asset(asset_id, include_details=True, task_key=task_key)
    if not asset:
        raise KeyError(f"Asset {asset_id} not found")
    tk = asset["task_key"]

    orig_path = db.resolve_path(asset["orig_rel_path"])
    orig_img = Image.open(orig_path).convert("RGBA")
    w, h = orig_img.size

    # Choose base_before_edit: prefer task's pass1_rel_path if available, else current_rel_path
    base_rel = asset.get("pass1_rel_path") or asset.get("current_rel_path") or asset["orig_rel_path"]
    base_path = db.resolve_path(base_rel)
    base_img = Image.open(base_path).convert("RGBA") if base_path.is_file() else orig_img.copy()

    active_layers = asset.get("active_layers", {})

    def load_layer_or_blank(layer_type: str, is_mask: bool) -> Image.Image:
        info = active_layers.get(layer_type)
        if info:
            lp = db.resolve_path(info["rel_path"])
            if lp.is_file():
                im = Image.open(lp)
                if is_mask:
                    l_im = im.convert("L")
                    return Image.merge("RGBA", (l_im, l_im, l_im, Image.new("L", l_im.size, 255)))
                return im.convert("RGBA")
        if is_mask:
            return Image.new("RGBA", (w, h), (0, 0, 0, 255))
        return Image.new("RGBA", (w, h), (0, 0, 0, 0))

    layers: list[tuple[str, Image.Image, bool]] = [
        ("orig", orig_img, True),
        ("base_before_edit", base_img, True),
        ("erase_color_hint", load_layer_or_blank("erase_color_hint", False), False),
        ("erase_mask", load_layer_or_blank("erase_mask", True), False),
        ("add_color_hint", load_layer_or_blank("add_color_hint", False), False),
        ("add_mask", load_layer_or_blank("add_mask", True), False),
        ("manual_edit", Image.new("RGBA", (w, h), (0, 0, 0, 0)), False),
        ("orig_ref_top", orig_img.copy(), False),
    ]

    psd_bytes = write_multilayer_psd(layers, (w, h))
    stem = Path(asset["orig_file_name"]).stem
    filename = f"{stem}_asset{asset_id}_{tk}_work.psd"
    return psd_bytes, filename


def parse_psd_filename(filename: str) -> tuple[int | None, str | None]:
    """Extract (asset_id, task_key) from exported filename `<stem>_asset<id>_<task>_work.psd`."""
    import re

    name = Path(filename).name
    m = re.search(r"_asset(\d+)(?:_([a-zA-Z0-9_-]+))?_work\.psd$", name, re.IGNORECASE)
    if not m:
        return None, None
    aid = int(m.group(1))
    tk = m.group(2) if m.group(2) else None
    return aid, tk


def build_bulk_psd_zip(
    db: InspectorDB,
    project_id: int,
    task_key: str | None = None,
    statuses: list[str] | None = None,
) -> tuple[bytes, str, int]:
    """Bundle working .psd files for all assets matching statuses into a single .zip archive."""
    import zipfile
    from datetime import datetime, timezone

    proj = db.get_project(project_id)
    if not proj:
        raise KeyError(f"Project {project_id} not found")
    tk = task_key or db.get_default_task_key(project_id)
    target_statuses = [s.strip() for s in (statuses or ["re_erase", "re_add"]) if s.strip()]
    if not target_statuses:
        target_statuses = ["re_erase", "re_add"]

    seen_ids: set[int] = set()
    target_assets: list[dict[str, Any]] = []
    for st in target_statuses:
        listed = db.list_assets(project_id=project_id, task_key=tk, status=st, limit=10000)
        for item in listed["items"]:
            if item["id"] not in seen_ids:
                seen_ids.add(item["id"])
                target_assets.append(item)

    if not target_assets:
        raise ValueError(f"対象ステータス ({', '.join(target_statuses)}) に該当するアセットが 0 件です")

    buf = io.BytesIO()
    # PSD channels are already PackBits RLE compressed, so ZIP_STORED is fast with minimal overhead
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for asset in target_assets:
            psd_bytes, fname = build_asset_psd(db, asset["id"], task_key=tk)
            zf.writestr(fname, psd_bytes)

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    st_tag = "_".join(target_statuses)
    zip_name = f"{proj['slug']}_{tk}_{st_tag}_psds_{ts}.zip"
    return buf.getvalue(), zip_name, len(target_assets)


def _composite_layer_to_canvas(layer: Any, canvas_size: tuple[int, int]) -> Image.Image:
    """Render a psd-tools layer aligned onto the full canvas size (works even when hidden)."""
    w, h = canvas_size
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    rendered = layer.topil() if hasattr(layer, "topil") else None
    if rendered is None:
        try:
            rendered = layer.composite(force=True)
        except TypeError:
            rendered = layer.composite()
    if rendered is None:
        return canvas
    rendered = rendered.convert("RGBA")
    left = int(getattr(layer, "left", 0))
    top = int(getattr(layer, "top", 0))
    canvas.paste(rendered, (left, top), rendered)
    return canvas


def _iter_leaf_layers(group: Any):
    for layer in group:
        if layer.is_group():
            yield from _iter_leaf_layers(layer)
        else:
            yield layer


def import_asset_psd(
    db: InspectorDB,
    asset_id: int,
    psd_bytes: bytes,
    task_key: str | None = None,
) -> dict[str, Any]:
    """
    Parse an uploaded .psd file, detect changed masks / color hints / manual_edit,
    and persist them as new layer versions / revisions under task_key.
    """
    asset = db.get_asset(asset_id, include_details=True, task_key=task_key)
    if not asset:
        raise KeyError(f"Asset {asset_id} not found")
    tk = asset["task_key"]
    proj = db.get_project(asset["project_id"])
    proj_dir = db.resolve_path(proj["storage_rel_dir"])

    orig_img = Image.open(db.resolve_path(asset["orig_rel_path"])).convert("RGB")
    canvas_size = orig_img.size

    psd = PSDImage.open(io.BytesIO(psd_bytes))
    psd_size = (int(psd.width), int(psd.height))
    active_layers = asset.get("active_layers", {})

    updated_layers: list[dict[str, Any]] = []
    skipped_unchanged: list[str] = []
    unrecognized_layers: list[str] = []
    manual_rev: dict[str, Any] | None = None

    asset_layer_dir = proj_dir / "layers" / f"asset_{asset_id:05d}" / tk
    asset_layer_dir.mkdir(parents=True, exist_ok=True)
    asset_rev_dir = proj_dir / "revisions" / f"asset_{asset_id:05d}"
    asset_rev_dir.mkdir(parents=True, exist_ok=True)

    for layer in _iter_leaf_layers(psd):
        raw_name = str(getattr(layer, "name", "")).strip()
        norm_name = raw_name.lower().replace(" ", "_")
        canonical = LAYER_ALIASES.get(norm_name)
        if not canonical:
            if norm_name not in ("orig", "orig_ref_top", "base_before_edit", "background"):
                unrecognized_layers.append(raw_name)
            continue

        comp_rgba = _composite_layer_to_canvas(layer, psd_size)
        if psd_size != canvas_size:
            comp_rgba = comp_rgba.resize(canvas_size, Image.Resampling.LANCZOS)

        alpha_np = np.array(comp_rgba.getchannel("A"), dtype=np.uint8)
        if int(alpha_np.max()) == 0:
            skipped_unchanged.append(canonical)
            continue

        if canonical == "manual_edit":
            base_rel = asset.get("pass1_rel_path") or asset.get("current_rel_path") or asset["orig_rel_path"]
            base_rgba = Image.open(db.resolve_path(base_rel)).convert("RGBA")
            if base_rgba.size != canvas_size:
                base_rgba = base_rgba.resize(canvas_size, Image.Resampling.LANCZOS)
            merged_rgb = Image.alpha_composite(base_rgba, comp_rgba).convert("RGB")
            next_round = int(asset.get("round_count", 0)) + 1
            existing_revs = len(asset.get("revisions", []))
            out_path = asset_rev_dir / f"{tk}_manual_r{next_round}_{existing_revs + 1}.png"
            merged_rgb.save(out_path)
            rel_path = to_posix_rel(out_path, db.workspace_dir)
            manual_rev = db.add_revision(
                asset_id=asset_id,
                stage="manual_edit",
                rel_path=rel_path,
                parent_rev_id=asset.get("current_rev_id"),
                round_no=next_round,
                params={"source": "psd_upload", "task_key": tk},
                set_as_current=True,
                task_key=tk,
            )
            continue

        kind = IMPORTABLE_LAYER_TYPES[canonical]
        if kind == "mask":
            rgb_np = np.array(comp_rgba.convert("RGB"), dtype=np.float32)
            luma = (0.299 * rgb_np[:, :, 0] + 0.587 * rgb_np[:, :, 1] + 0.114 * rgb_np[:, :, 2])
            mask_np = np.clip(luma * (alpha_np.astype(np.float32) / 255.0), 0, 255).astype(np.uint8)
            out_img = Image.fromarray(mask_np, mode="L")
            new_hash = hashlib.sha256(mask_np.tobytes()).hexdigest()
        else:
            if int(alpha_np.min()) < 255:
                base_rel = asset.get("pass1_rel_path") or asset["orig_rel_path"]
                base_rgba = Image.open(db.resolve_path(base_rel)).convert("RGBA")
                out_img = Image.alpha_composite(base_rgba, comp_rgba).convert("RGB")
            else:
                out_img = comp_rgba.convert("RGB")
            new_hash = _image_pixel_sha256(out_img, "RGB")

        prev_info = active_layers.get(canonical)
        if prev_info:
            prev_path = db.resolve_path(prev_info["rel_path"])
            if prev_path.is_file():
                prev_hash = _image_pixel_sha256(Image.open(prev_path), "L" if kind == "mask" else "RGB")
                if prev_hash == new_hash:
                    skipped_unchanged.append(canonical)
                    continue
        else:
            if kind == "mask" and int(np.array(out_img).max()) == 0:
                skipped_unchanged.append(canonical)
                continue

        next_ver = (int(prev_info["version_no"]) + 1) if prev_info else 1
        out_path = asset_layer_dir / f"{canonical}_v{next_ver}.png"
        out_img.save(out_path)
        rel_path = to_posix_rel(out_path, db.workspace_dir)
        saved = db.add_layer(
            asset_id=asset_id,
            layer_type=canonical,
            rel_path=rel_path,
            source="psd_upload",
            sha256=new_hash,
            mark_manual=True,
            task_key=tk,
        )
        updated_layers.append(saved)

    return {
        "asset": db.get_asset(asset_id, include_details=True, task_key=tk),
        "updated_layers": updated_layers,
        "manual_revision": manual_rev,
        "skipped_unchanged": skipped_unchanged,
        "unrecognized_layers": unrecognized_layers,
    }


def save_single_layer_png(
    db: InspectorDB,
    asset_id: int,
    layer_type: str,
    png_bytes: bytes,
    task_key: str | None = None,
) -> dict[str, Any]:
    """Fallback sub-view upload: replace a single layer or manual_edit directly from PNG."""
    asset = db.get_asset(asset_id, include_details=True, task_key=task_key)
    if not asset:
        raise KeyError(f"Asset {asset_id} not found")
    tk = asset["task_key"]
    proj = db.get_project(asset["project_id"])
    proj_dir = db.resolve_path(proj["storage_rel_dir"])
    orig_size = Image.open(db.resolve_path(asset["orig_rel_path"])).size

    img = Image.open(io.BytesIO(png_bytes))
    if img.size != orig_size:
        img = img.resize(orig_size, Image.Resampling.LANCZOS)

    if layer_type == "manual_edit":
        asset_rev_dir = proj_dir / "revisions" / f"asset_{asset_id:05d}"
        asset_rev_dir.mkdir(parents=True, exist_ok=True)
        next_round = int(asset.get("round_count", 0)) + 1
        existing_revs = len(asset.get("revisions", []))
        out_path = asset_rev_dir / f"{tk}_manual_r{next_round}_{existing_revs + 1}.png"
        img.convert("RGB").save(out_path)
        rel_path = to_posix_rel(out_path, db.workspace_dir)
        rev = db.add_revision(
            asset_id=asset_id,
            stage="manual_edit",
            rel_path=rel_path,
            parent_rev_id=asset.get("current_rev_id"),
            round_no=next_round,
            params={"source": "png_upload", "task_key": tk},
            set_as_current=True,
            task_key=tk,
        )
        return {"asset": db.get_asset(asset_id, include_details=True, task_key=tk), "manual_revision": rev}

    if layer_type not in IMPORTABLE_LAYER_TYPES:
        raise ValueError(f"Unsupported layer_type: {layer_type}")

    kind = IMPORTABLE_LAYER_TYPES[layer_type]
    out_img = img.convert("L") if kind == "mask" else img.convert("RGB")
    new_hash = _image_pixel_sha256(out_img, "L" if kind == "mask" else "RGB")
    prev_info = asset.get("active_layers", {}).get(layer_type)
    next_ver = (int(prev_info["version_no"]) + 1) if prev_info else 1

    asset_layer_dir = proj_dir / "layers" / f"asset_{asset_id:05d}" / tk
    asset_layer_dir.mkdir(parents=True, exist_ok=True)
    out_path = asset_layer_dir / f"{layer_type}_v{next_ver}.png"
    out_img.save(out_path)
    rel_path = to_posix_rel(out_path, db.workspace_dir)
    layer_rec = db.add_layer(
        asset_id=asset_id,
        layer_type=layer_type,
        rel_path=rel_path,
        source="png_upload",
        sha256=new_hash,
        mark_manual=True,
        task_key=tk,
    )
    return {"asset": db.get_asset(asset_id, include_details=True, task_key=tk), "layer": layer_rec}
