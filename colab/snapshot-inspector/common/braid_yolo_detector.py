"""YOLO-based detector for maniol-elvish opposite-side (character's left = viewer-right) braid.

Workflow:
1. Select ~80-90 balanced annotation candidates from `confirmed_merged_all.csv`
   (mostly `braid_ok == False` across `side_right`, `three_quarter_right`, `looking_back_right`
   plus `braid_ok == True` hard negatives where only the correct right-side braid exists).
2. Open a self-contained browser BBox annotator HTML (drag-to-box, `0` key for no-target negative,
   localStorage auto-save, exports `braid_bboxes.json`).
3. Build a 1-class YOLO dataset (`0: left_braid`) and train `yolo11n.pt` with `fliplr=0.0`
   so the model learns strictly the character's LEFT (viewer-right) wrong-side braid.
4. Plug the trained `braid_left_yolo11n_best.pt` into `braid_inpaint_prep.py` for clean,
   hole-free Pass 1 erase masks + Telea pre-erase.
"""

from __future__ import annotations

import base64
import html as html_lib
import io
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from .armband_detector import DEFAULT_YOLO_BASE_MODEL, train_armband_yolo


def _encode_image_jpeg_b64(image_path: str, max_side: int = 960, quality: int = 85) -> tuple[str, int, int]:
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        orig_w, orig_h = im.size
        if max(orig_w, orig_h) > max_side:
            scale = max_side / float(max(orig_w, orig_h))
            im = im.resize(
                (max(1, int(orig_w * scale)), max(1, int(orig_h * scale))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii"), orig_w, orig_h


def select_left_braid_bbox_candidates(
    confirmed_df: pd.DataFrame,
    n_ng_per_ori: int = 20,
    n_ok_per_ori: int = 8,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    人間確定 CSV (`confirmed_merged_all.csv`) から、左髪留め（画面右側・消去対象）YOLO
    アノテーション用のバランス良いスターターセットを抽出する。

    - `braid_ok == False`（特に `fix_braid_only` 優先）: 反対側（画面右側）の三つ編み＋赤留め具がある正例候補
    - `braid_ok == True`: 正解側（画面左側）のみに三つ編みがあるハード負例（`0` キーで確定）
    """
    df = confirmed_df.copy()
    ori_col = "orientation" if "orientation" in df.columns else "label_orientation"
    bk_col = "confirmed_bucket" if "confirmed_bucket" in df.columns else "repair_bucket"

    parts = []
    for ori in sorted(df[ori_col].dropna().unique()):
        sub = df[df[ori_col] == ori]
        ng = sub[~sub["braid_ok"].astype(bool)]
        ok = sub[sub["braid_ok"].astype(bool)]

        # fix_braid_only を優先的に抽出して不足分を他の braid_ok==False から補充
        if len(ng) > 0:
            if bk_col in ng.columns:
                fix_b = ng[ng[bk_col] == "fix_braid_only"]
                other_ng = ng[ng[bk_col] != "fix_braid_only"]
                picked = fix_b.sample(n=min(len(fix_b), n_ng_per_ori), random_state=random_state)
                rem = n_ng_per_ori - len(picked)
                if rem > 0 and len(other_ng) > 0:
                    picked = pd.concat(
                        [picked, other_ng.sample(n=min(len(other_ng), rem), random_state=random_state)],
                        ignore_index=True,
                    )
                parts.append(picked)
            else:
                parts.append(ng.sample(n=min(len(ng), n_ng_per_ori), random_state=random_state))

        if len(ok) > 0 and n_ok_per_ori > 0:
            parts.append(ok.sample(n=min(len(ok), n_ok_per_ori), random_state=random_state))

    if not parts:
        return df.head(80).reset_index(drop=True)

    out = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["file_name"]).reset_index(drop=True)
    # 囲む対象（braid_ok == False）を先頭に並べて作業しやすくする
    out["_ord"] = out["braid_ok"].astype(bool).astype(int)
    out = out.sort_values(["_ord", ori_col, "file_name"]).drop(columns=["_ord"]).reset_index(drop=True)
    return out


def select_left_braid_active_learning_candidates(
    confirmed_df: pd.DataFrame,
    weights_path: str,
    existing_json_path: str,
    conf_thresh: float = 0.35,
    max_new_items: int = 40,
    imgsz: int = 640,
    device: int | str = 0,
) -> tuple[pd.DataFrame, int]:
    """
    既存 `braid_bboxes.json` に未収録の `braid_ok == False` 画像へ現行 YOLO を推論し、
    取りこぼし（`0箱` または `max_conf < conf_thresh`）を優先的に最大 `max_new_items` 枚抽出する。

    返り値の DataFrame は `[新規取りこぼし候補, 既存アノテーション済み全件]` の順で結合されているため、
    そのまま `export_braid_bbox_labeling_html(..., existing_json_path=...)` に渡すと：
      - 先頭から新規取りこぼし分だけをすぐアノテーションできる
      - 保存時に既存アノテーション＋新規分が自動で 1 つの `braid_bboxes.json` に統合される
    """
    from ultralytics import YOLO

    existing_items = []
    existing_names: set[str] = set()
    if existing_json_path and Path(existing_json_path).is_file():
        loaded = json.loads(Path(existing_json_path).read_text(encoding="utf-8"))
        for it in loaded.get("items", []):
            if Path(str(it.get("file_path", ""))).is_file():
                existing_items.append(it)
                existing_names.add(str(it["file_name"]))

    ori_col = "orientation" if "orientation" in confirmed_df.columns else "label_orientation"
    bk_col = "confirmed_bucket" if "confirmed_bucket" in confirmed_df.columns else "repair_bucket"

    unlabeled = confirmed_df[
        (~confirmed_df["braid_ok"].astype(bool))
        & (~confirmed_df["file_name"].astype(str).isin(existing_names))
    ].copy()
    unlabeled = unlabeled[unlabeled["file_path"].apply(lambda p: Path(str(p)).is_file())].reset_index(drop=True)

    model = YOLO(str(weights_path))
    scored_rows = []
    for r in unlabeled.itertuples(index=False):
        fpath = str(r.file_path)
        res = model.predict(fpath, imgsz=imgsz, conf=0.10, device=device, verbose=False)[0]
        max_conf = float(res.boxes.conf.max().item()) if (res.boxes is not None and len(res.boxes) > 0) else 0.0
        if max_conf < conf_thresh:
            is_fix_braid = 0 if (bk_col in unlabeled.columns and str(getattr(r, bk_col, "")) == "fix_braid_only") else 1
            scored_rows.append(
                {
                    "file_name": str(r.file_name),
                    "file_path": fpath,
                    "orientation": str(getattr(r, ori_col, "")),
                    "braid_ok": bool(getattr(r, "braid_ok", False)),
                    "_pri": is_fix_braid,
                    "_conf": max_conf,
                }
            )

    new_df = pd.DataFrame(scored_rows)
    if len(new_df) > 0:
        new_df = (
            new_df.sort_values(["_pri", "_conf", "orientation", "file_name"])
            .head(max_new_items)
            .drop(columns=["_pri", "_conf"])
            .reset_index(drop=True)
        )

    existing_df = pd.DataFrame(
        [
            {
                "file_name": str(it["file_name"]),
                "file_path": str(it["file_path"]),
                "orientation": str(it.get("orientation", "")),
                "braid_ok": bool(it.get("braid_ok", False)),
            }
            for it in existing_items
        ]
    )

    merged_df = pd.concat([new_df, existing_df], ignore_index=True).drop_duplicates(subset=["file_name"]).reset_index(drop=True)
    n_new = int(len(new_df))
    print(
        f"🔍 Active Learning 抽出完了: 新規取りこぼし候補 {n_new} 枚（conf<{conf_thresh}）"
        f" + 既存ラベル済み {len(existing_df)} 枚 = 計 {len(merged_df)} 枚"
    )
    return merged_df, n_new


def export_braid_bbox_labeling_html(
    items_df: pd.DataFrame,
    output_html: str,
    title: str = "Left Side-Braid BBox Annotator (消去対象: キャラ左頬＝画面右側の三つ編み＋赤留め具)",
    existing_json_path: str | None = None,
    max_side: int = 960,
    jpeg_quality: int = 85,
) -> str:
    """
    ブラウザだけで 1 クラス (`0: left_braid` = キャラ左頬・画面右側の誤った三つ編み＋赤留め具＋毛先) の
    矩形アノテーションができる自己完結型 HTML を生成する。
    """
    existing_map: dict[str, dict] = {}
    if existing_json_path and Path(existing_json_path).is_file():
        try:
            loaded = json.loads(Path(existing_json_path).read_text(encoding="utf-8"))
            for item in loaded.get("items", []):
                existing_map[str(item["file_name"])] = item
        except Exception:
            pass

    ori_col = "orientation" if "orientation" in items_df.columns else "label_orientation"
    records = []
    for idx, r in enumerate(items_df.itertuples(index=False)):
        fpath = str(r.file_path)
        if not Path(fpath).is_file():
            continue
        b64, ow, oh = _encode_image_jpeg_b64(fpath, max_side=max_side, quality=jpeg_quality)
        fname = str(r.file_name)
        prev = existing_map.get(fname, {})
        prev_boxes = [
            {
                "cls": 0,
                "xc": float(b["xc"]),
                "yc": float(b["yc"]),
                "w": float(b["w"]),
                "h": float(b["h"]),
            }
            for b in prev.get("boxes", [])
        ]
        records.append(
            {
                "id": idx,
                "file_name": fname,
                "file_path": fpath,
                "ori": str(getattr(r, ori_col, "")),
                "braid_ok": bool(getattr(r, "braid_ok", False)),
                "orig_w": ow,
                "orig_h": oh,
                "boxes": prev_boxes,
                "verified": bool(prev.get("verified", False)),
                "img": "data:image/jpeg;base64," + b64,
            }
        )

    data_json = json.dumps(records, ensure_ascii=False)
    safe_title = html_lib.escape(title)
    html_doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<title>{safe_title}</title>
<style>
  :root {{ --bg:#12141a; --panel:#1b1f29; --fg:#e8ecf2; --muted:#9aa5b5; --ok:#4cd97b; --ng:#ff6b6b; --accent:#388bfd; --border:#2b3242; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:var(--bg); color:var(--fg); height:100vh; display:flex; flex-direction:column; overflow:hidden; }}
  header {{ background:#161922; border-bottom:1px solid var(--border); padding:8px 14px; display:flex; flex-wrap:wrap; gap:7px; align-items:center; }}
  header h1 {{ font-size:14px; margin:0 6px 0 0; }}
  button {{ background:#0f1117; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:5px 9px; font-size:12px; cursor:pointer; font-weight:600; }}
  button:hover {{ border-color:#58a6ff; }}
  button.primary {{ background:#1f6feb; border-color:#388bfd; color:#fff; }}
  button.ok {{ background:#238636; border-color:#2ea043; color:#fff; }}
  button.warn {{ background:#8b2635; border-color:#f85149; color:#fff; }}
  .stats {{ margin-left:auto; font-size:12px; color:var(--muted); }}
  .main {{ flex:1; display:flex; min-height:0; }}
  .sidebar {{ width:275px; border-right:1px solid var(--border); background:var(--panel); overflow-y:auto; padding:8px; display:flex; flex-direction:column; gap:4px; }}
  .item {{ padding:6px 8px; border-radius:6px; font-size:11.5px; cursor:pointer; border:1px solid transparent; display:flex; justify-content:space-between; gap:6px; align-items:center; }}
  .item:hover {{ background:#242a38; }}
  .item.active {{ background:#1f3352; border-color:var(--accent); }}
  .item.done {{ color:#a7f3d0; }}
  .pill {{ font-size:10px; padding:1px 6px; border-radius:99px; background:#2b3242; color:var(--fg); flex-shrink:0; }}
  .pill.box {{ background:#da3633; color:#fff; }}
  .pill.zero {{ background:#6e40c9; color:#fff; }}
  .workspace {{ flex:1; display:flex; flex-direction:column; align-items:center; justify-content:center; padding:12px; min-width:0; position:relative; }}
  .canvas-wrap {{ position:relative; max-width:100%; max-height:calc(100vh - 155px); display:flex; align-items:center; justify-content:center; }}
  canvas {{ max-width:100%; max-height:calc(100vh - 155px); cursor:crosshair; border:1px solid var(--border); border-radius:6px; background:#090b10; }}
  .info-bar {{ margin-top:8px; font-size:12px; color:var(--muted); text-align:center; }}
  .help {{ font-size:11px; color:#8b949e; margin-top:4px; }}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <button id="prevBtn">← 前 (A)</button>
  <button id="nextBtn">次 (D/Space) →</button>
  <button class="ok" id="markZeroBtn">0 個確定 / 左髪留め無し (0)</button>
  <button id="undoBtn">1 箱戻す (Z)</button>
  <button class="warn" id="clearBtn">全消去 (C)</button>
  <button class="primary" id="dlBtn">📥 braid_bboxes.json を保存</button>
  <span class="stats" id="st"></span>
</header>
<div class="main">
  <aside class="sidebar" id="sidebar"></aside>
  <section class="workspace">
    <div class="canvas-wrap"><canvas id="cv"></canvas></div>
    <div class="info-bar" id="infoBar"></div>
    <div class="help">操作: <b>画面右側（キャラ左頬）の消したい三つ編み＋赤留め具＋毛先</b>をドラッグで囲む | 画面右側に無い画像（正解側のみ等）は <b>[0]</b> キーでスキップ確定 | [Z] 1箱戻す / [D or Space] 次へ</div>
  </section>
</div>
<script>
const STORAGE_KEY = "braid_left_bbox_annotator_v1";
const DATA = {data_json};

try {{
  const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
  for (const d of DATA) {{
    if (saved[d.file_name]) {{
      d.boxes = saved[d.file_name].boxes || d.boxes;
      d.verified = !!saved[d.file_name].verified;
    }}
  }}
}} catch (e) {{}}

let cur = 0;
let imgObj = new Image();
let dragging = false;
let sx = 0, sy = 0, cx = 0, cy = 0;

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
const sidebar = document.getElementById("sidebar");
const infoBar = document.getElementById("infoBar");
const st = document.getElementById("st");

function persist() {{
  try {{
    const map = {{}};
    for (const d of DATA) {{
      if (d.verified || (d.boxes && d.boxes.length > 0)) {{
        map[d.file_name] = {{ boxes: d.boxes, verified: d.verified }};
      }}
    }}
    localStorage.setItem(STORAGE_KEY, JSON.stringify(map));
  }} catch (e) {{}}
}}

function updateStats() {{
  const done = DATA.filter(d => d.verified || d.boxes.length > 0).length;
  const pos = DATA.filter(d => d.boxes.length > 0).length;
  const zero = DATA.filter(d => d.verified && d.boxes.length === 0).length;
  st.textContent = `進捗: ${{done}} / ${{DATA.length}} 枚（箱あり: ${{pos}} / 無し確定: ${{zero}}）`;
}}

function renderSidebar() {{
  sidebar.innerHTML = "";
  DATA.forEach((d, i) => {{
    const el = document.createElement("div");
    el.className = "item" + (i === cur ? " active" : "") + ((d.verified || d.boxes.length > 0) ? " done" : "");
    let pill = "";
    if (d.boxes.length > 0) pill = `<span class="pill box">${{d.boxes.length}}箱</span>`;
    else if (d.verified) pill = `<span class="pill zero">0確定</span>`;
    else pill = `<span class="pill">${{d.braid_ok ? "OK" : "NG"}}</span>`;
    el.innerHTML = `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${{i+1}}. ${{d.file_name}}</span>${{pill}}`;
    el.onclick = () => loadIndex(i);
    sidebar.appendChild(el);
  }});
  const act = sidebar.children[cur];
  if (act) act.scrollIntoView({{ block: "nearest" }});
}}

function draw() {{
  if (!imgObj.complete || !imgObj.naturalWidth) return;
  cv.width = imgObj.naturalWidth;
  cv.height = imgObj.naturalHeight;
  ctx.drawImage(imgObj, 0, 0);
  const d = DATA[cur];

  for (const b of d.boxes) {{
    const x = (b.xc - b.w / 2) * cv.width;
    const y = (b.yc - b.h / 2) * cv.height;
    const w = b.w * cv.width;
    const h = b.h * cv.height;
    ctx.strokeStyle = "#ff4d4f";
    ctx.lineWidth = Math.max(2, Math.round(cv.width / 260));
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = "rgba(255, 77, 79, 0.16)";
    ctx.fillRect(x, y, w, h);
  }}

  if (dragging) {{
    const x = Math.min(sx, cx), y = Math.min(sy, cy);
    const w = Math.abs(cx - sx), h = Math.abs(cy - sy);
    ctx.strokeStyle = "#ffd666";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]);
  }}
}}

function loadIndex(i) {{
  if (i < 0 || i >= DATA.length) return;
  cur = i;
  const d = DATA[cur];
  imgObj = new Image();
  imgObj.onload = () => draw();
  imgObj.src = d.img;
  infoBar.textContent = `[${{cur+1}}/${{DATA.length}}] ${{d.file_name}} | orientation=${{d.ori}} | braid_ok=${{d.braid_ok}} | boxes=${{d.boxes.length}}`;
  renderSidebar();
  updateStats();
}}

function canvasPos(e) {{
  const rect = cv.getBoundingClientRect();
  return [
    (e.clientX - rect.left) * (cv.width / rect.width),
    (e.clientY - rect.top) * (cv.height / rect.height),
  ];
}}

cv.onmousedown = (e) => {{
  if (e.button !== 0) return;
  dragging = true;
  [sx, sy] = canvasPos(e);
  cx = sx; cy = sy;
  draw();
}};
cv.onmousemove = (e) => {{
  if (!dragging) return;
  [cx, cy] = canvasPos(e);
  draw();
}};
cv.onmouseup = (e) => {{
  if (!dragging) return;
  dragging = false;
  [cx, cy] = canvasPos(e);
  const w = Math.abs(cx - sx);
  const h = Math.abs(cy - sy);
  if (w >= 6 && h >= 6) {{
    const xc = ((sx + cx) / 2) / cv.width;
    const yc = ((sy + cy) / 2) / cv.height;
    DATA[cur].boxes.push({{ cls: 0, xc, yc, w: w / cv.width, h: h / cv.height }});
    DATA[cur].verified = true;
    persist();
  }}
  draw();
  renderSidebar();
  updateStats();
}};

function markZeroAndNext() {{
  DATA[cur].boxes = [];
  DATA[cur].verified = true;
  persist();
  updateStats();
  if (cur < DATA.length - 1) loadIndex(cur + 1);
  else {{ draw(); renderSidebar(); }}
}}

document.getElementById("prevBtn").onclick = () => loadIndex(cur - 1);
document.getElementById("nextBtn").onclick = () => {{
  DATA[cur].verified = true;
  persist();
  if (cur < DATA.length - 1) loadIndex(cur + 1);
  else {{ draw(); renderSidebar(); updateStats(); }}
}};
document.getElementById("markZeroBtn").onclick = markZeroAndNext;
document.getElementById("undoBtn").onclick = () => {{
  DATA[cur].boxes.pop();
  persist(); draw(); renderSidebar(); updateStats();
}};
document.getElementById("clearBtn").onclick = () => {{
  DATA[cur].boxes = [];
  persist(); draw(); renderSidebar(); updateStats();
}};
document.getElementById("dlBtn").onclick = () => {{
  const payload = {{
    class_names: ["left_braid"],
    items: DATA.filter(d => d.verified || d.boxes.length > 0).map(d => ({{
      file_name: d.file_name,
      file_path: d.file_path,
      orientation: d.ori,
      braid_ok: d.braid_ok,
      verified: true,
      boxes: d.boxes,
    }})),
  }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "braid_bboxes.json";
  a.click();
}};

window.addEventListener("keydown", (e) => {{
  if (e.key === "ArrowLeft" || e.key.toLowerCase() === "a") loadIndex(cur - 1);
  else if (e.key === "ArrowRight" || e.key.toLowerCase() === "d" || e.key === " ") {{
    e.preventDefault();
    DATA[cur].verified = true;
    persist();
    if (cur < DATA.length - 1) loadIndex(cur + 1);
    else {{ draw(); renderSidebar(); updateStats(); }}
  }}
  else if (e.key === "0") markZeroAndNext();
  else if (e.key.toLowerCase() === "z") {{ DATA[cur].boxes.pop(); persist(); draw(); renderSidebar(); updateStats(); }}
  else if (e.key.toLowerCase() === "c") {{ DATA[cur].boxes = []; persist(); draw(); renderSidebar(); updateStats(); }}
}});

if (DATA.length > 0) loadIndex(0);
</script>
</body>
</html>
"""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    print(f"🖍️ 左髪留め (left_braid) BBox アノテーション HTML を生成しました: {out} ({len(records)} 枚)")
    return str(out)


def build_yolo_left_braid_dataset(
    bbox_json_path: str,
    dataset_root: str,
    val_ratio: float = 0.2,
    random_state: int = 42,
) -> tuple[str, dict]:
    """`braid_bboxes.json` から Ultralytics YOLO 形式（1 クラス `0: left_braid`）の学習データセットを生成する。"""
    payload = json.loads(Path(bbox_json_path).read_text(encoding="utf-8"))
    items = [it for it in payload.get("items", []) if Path(str(it.get("file_path", ""))).is_file()]
    assert len(items) >= 10, f"有効なアノテーション画像が少なすぎます: {len(items)} 枚"

    root = Path(dataset_root).resolve()
    if root.exists():
        shutil.rmtree(root)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(random_state)
    pos_items = [it for it in items if len(it.get("boxes", [])) > 0]
    neg_items = [it for it in items if len(it.get("boxes", [])) == 0]
    rng.shuffle(pos_items)
    rng.shuffle(neg_items)

    n_val_pos = max(1, int(round(len(pos_items) * val_ratio))) if len(pos_items) >= 2 else 0
    n_val_neg = max(1, int(round(len(neg_items) * val_ratio))) if len(neg_items) >= 2 else 0
    val_set = pos_items[:n_val_pos] + neg_items[:n_val_neg]
    train_set = pos_items[n_val_pos:] + neg_items[n_val_neg:]

    def _write_split(split_items: list[dict], split_name: str) -> int:
        box_cnt = 0
        for idx, it in enumerate(split_items):
            src = Path(it["file_path"])
            stem = f"{idx:04d}_{src.stem}"
            dst_img = root / "images" / split_name / f"{stem}{src.suffix.lower()}"
            dst_lbl = root / "labels" / split_name / f"{stem}.txt"
            shutil.copy2(src, dst_img)
            lines = []
            for b in it.get("boxes", []):
                xc = min(1.0, max(0.0, float(b["xc"])))
                yc = min(1.0, max(0.0, float(b["yc"])))
                w = min(1.0, max(0.001, float(b["w"])))
                h = min(1.0, max(0.001, float(b["h"])))
                lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                box_cnt += 1
            dst_lbl.write_text("\n".join(lines), encoding="utf-8")
        return box_cnt

    tr_boxes = _write_split(train_set, "train")
    va_boxes = _write_split(val_set, "val")

    yaml_path = root / "data.yaml"
    yaml_text = (
        f"path: {root.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: left_braid\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    stats = {
        "total_images": len(items),
        "train_images": len(train_set),
        "val_images": len(val_set),
        "pos_images": len(pos_items),
        "neg_images": len(neg_items),
        "train_boxes": tr_boxes,
        "val_boxes": va_boxes,
    }
    print(f"✅ YOLO left_braid データセット構築完了: {yaml_path} | {stats}")
    return str(yaml_path), stats


def train_left_braid_yolo(
    data_yaml_path: str,
    project_dir: str,
    run_name: str = "braid_left_yolo11n",
    base_model: str = DEFAULT_YOLO_BASE_MODEL,
    epochs: int = 80,
    imgsz: int = 640,
    batch: int = 16,
    device: int | str = 0,
    fliplr: float = 0.0,
) -> str:
    """
    左髪留め (`left_braid`) 専用 YOLO11n を学習する。
    左右を厳密に区別するためデフォルト `fliplr=0.0`（水平反転なし）。
    """
    return train_armband_yolo(
        data_yaml_path=data_yaml_path,
        project_dir=project_dir,
        run_name=run_name,
        base_model=base_model,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        fliplr=fliplr,
    )


def export_left_braid_yolo_preview_html(
    items_df: pd.DataFrame,
    weights_path: str,
    output_html: str,
    conf: float = 0.25,
    imgsz: int = 640,
    device: int | str = 0,
    max_items: int = 80,
    title: str = "Left Braid YOLO Detection Preview",
) -> str:
    """学習済み `left_braid` YOLO の検出枠を画像に描画した確認用 HTML を生成する。"""
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    sub_df = items_df.head(max_items)
    ori_col = "orientation" if "orientation" in sub_df.columns else "label_orientation"
    cards = []

    for r in sub_df.itertuples(index=False):
        fpath = str(r.file_path)
        if not Path(fpath).is_file():
            continue
        res = model.predict(fpath, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        boxes_xyxy = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.empty((0, 4))
        confs = res.boxes.conf.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else np.empty((0,))

        with Image.open(fpath) as im:
            im = im.convert("RGB")
            draw = ImageDraw.Draw(im)
            lw = max(2, int(round(max(im.width, im.height) / 280.0)))
            for (x1, y1, x2, y2), cf in zip(boxes_xyxy, confs):
                draw.rectangle([float(x1), float(y1), float(x2), float(y2)], outline=(255, 64, 64), width=lw)
                draw.text((float(x1) + 4, max(2.0, float(y1) - 16)), f"left_braid {cf:.2f}", fill=(255, 96, 96))
            if max(im.width, im.height) > 420:
                sc = 420.0 / float(max(im.width, im.height))
                im = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=82)
            b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        cards.append(
            {
                "file_name": str(r.file_name),
                "ori": str(getattr(r, ori_col, "")),
                "n_boxes": int(len(boxes_xyxy)),
                "max_conf": round(float(confs.max()), 3) if len(confs) > 0 else 0.0,
                "img": b64,
            }
        )

    safe_title = html_lib.escape(title)
    det_cnt = sum(1 for c in cards if c["n_boxes"] > 0)
    html_doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<title>{safe_title}</title>
<style>
  body {{ margin:0; font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#12141a; color:#e8ecf2; }}
  header {{ position:sticky; top:0; background:#161922ee; border-bottom:1px solid #2b3242; padding:10px 16px; display:flex; gap:12px; align-items:center; z-index:10; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(220px, 1fr)); gap:12px; padding:14px; }}
  .card {{ background:#1b1f29; border:1px solid #2b3242; border-radius:8px; overflow:hidden; }}
  .card img {{ width:100%; height:280px; object-fit:contain; background:#090b10; display:block; }}
  .meta {{ padding:8px; font-size:11.5px; color:#9aa5b5; }}
  .meta b {{ color:#e8ecf2; display:block; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
  .ok {{ color:#4cd97b; }} .none {{ color:#8b949e; }}
</style>
</head>
<body>
<header>
  <b>{safe_title}</b>
  <span style="margin-left:auto;font-size:12px;color:#9aa5b5;">検出あり: {det_cnt} / {len(cards)} 枚 (conf>={conf})</span>
</header>
<div class="grid" id="grid"></div>
<script>
const CARDS = {json.dumps(cards, ensure_ascii=False)};
const grid = document.getElementById("grid");
for (const c of CARDS) {{
  const el = document.createElement("div");
  el.className = "card";
  el.innerHTML = `<img src="${{c.img}}" loading="lazy"/><div class="meta"><b>${{c.file_name}}</b>${{c.ori}} | <span class="${{c.n_boxes>0?'ok':'none'}}">${{c.n_boxes}}箱 (max=${{c.max_conf}})</span></div>`;
  grid.appendChild(el);
}}
</script>
</body>
</html>
"""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    print(f"🌐 左髪留め YOLO 検出プレビュー HTML を生成しました: {out} ({det_cnt}/{len(cards)} 枚検出)")
    return str(out)
