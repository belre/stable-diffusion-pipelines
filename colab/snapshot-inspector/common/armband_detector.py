"""YOLO-based small object detector for maniol-elvish armband consistency audit.

Workflow:
1. Select a balanced ~60-100 image annotation starter set from confirmed/audited CSV.
2. Open a self-contained browser BBox annotator HTML (drag-to-box, keyboard shortcuts,
   localStorage auto-save, exports `armband_bboxes.json`).
3. Build a YOLO dataset (`images/{train,val}`, `labels/{train,val}`, `data.yaml`) and
   train `yolo11n.pt` at high resolution (640-800px) on local RTX 5060 / Colab / RunPod.
4. Run inference across the dataset, assign detected armband boxes to anatomical
   left vs right arm (using RTMPose upper-arm midpoints with orientation fallback),
   and export an annotated HTML review page showing the detected boxes.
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

from .pose_variables import KP

DEFAULT_YOLO_BASE_MODEL = "yolo11n.pt"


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


def select_armband_bbox_candidates(
    confirmed_df: pd.DataFrame,
    n_pos_per_ori: int = 20,
    n_neg_per_ori: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    人間確定 CSV (`confirmed_merged_all.csv` 等) から、YOLO 矩形アノテーション用の
    バランス良いスターターセット（各向きで ok 優先＋ng/hidden 負例）を抽出する。
    """
    df = confirmed_df.copy()
    if "armband_status" not in df.columns:
        df["armband_status"] = df["armband_ok"].astype(bool).map({True: "ok", False: "ng"})
    ori_col = "orientation" if "orientation" in df.columns else "label_orientation"

    parts = []
    for ori in sorted(df[ori_col].dropna().unique()):
        sub = df[df[ori_col] == ori]
        pos = sub[sub["armband_status"] == "ok"]
        ng = sub[sub["armband_status"] == "ng"]
        hid = sub[sub["armband_status"] == "hidden"]

        if len(pos) > 0:
            parts.append(pos.sample(n=min(len(pos), n_pos_per_ori), random_state=random_state))
        if len(ng) > 0:
            parts.append(ng.sample(n=min(len(ng), max(1, n_neg_per_ori // 2)), random_state=random_state))
        if len(hid) > 0:
            parts.append(hid.sample(n=min(len(hid), max(1, n_neg_per_ori // 2)), random_state=random_state))

    if not parts:
        return df.head(60).reset_index(drop=True)

    out = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["file_name"]).reset_index(drop=True)
    # アノテーションしやすいよう ok (箱を描く対象) を先頭に並べる
    order_map = {"ok": 0, "ng": 1, "hidden": 2}
    out["_ord"] = out["armband_status"].map(order_map).fillna(3)
    out = out.sort_values(["_ord", ori_col, "file_name"]).drop(columns=["_ord"]).reset_index(drop=True)
    return out


def export_bbox_labeling_html(
    items_df: pd.DataFrame,
    output_html: str,
    title: str = "Armband 2-Class BBox Annotator (Left=OK / Right=NG)",
    existing_json_path: str | None = None,
    max_side: int = 960,
    jpeg_quality: int = 85,
) -> str:
    """
    ブラウザだけで腕飾りの 2 クラス矩形アノテーション
    （0: armband_left [緑・左腕 OK] / 1: armband_right [赤・右腕 NG]）ができる自己完結型 HTML を生成する。
    既存の 1 クラス `armband_bboxes.json` もそのまま読み込み、右クリックまたは F キーで左右を反転できる。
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
        prev_boxes = []
        for b in prev.get("boxes", []):
            prev_boxes.append(
                {
                    "cls": int(b.get("cls", 0)),
                    "xc": float(b["xc"]),
                    "yc": float(b["yc"]),
                    "w": float(b["w"]),
                    "h": float(b["h"]),
                }
            )
        records.append(
            {
                "id": idx,
                "file_name": fname,
                "file_path": fpath,
                "ori": str(getattr(r, ori_col, "")),
                "arm_status": str(getattr(r, "armband_status", "")),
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
  header h1 {{ font-size:14.5px; margin:0 6px 0 0; }}
  button {{ background:#0f1117; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:5px 9px; font-size:12px; cursor:pointer; font-weight:600; }}
  button:hover {{ border-color:#58a6ff; }}
  button.primary {{ background:#1f6feb; border-color:#388bfd; color:#fff; }}
  button.cls0-on {{ background:#238636; border-color:#4cd97b; color:#fff; box-shadow:0 0 0 2px #4cd97b55; }}
  button.cls1-on {{ background:#da3633; border-color:#ff6b6b; color:#fff; box-shadow:0 0 0 2px #ff6b6b55; }}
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
  .pill.left {{ background:#238636; color:#fff; }}
  .pill.right {{ background:#da3633; color:#fff; }}
  .pill.both {{ background:#d29922; color:#111; }}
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
  <button id="cls0Btn" class="cls0-on">1: 左腕 OK (緑)</button>
  <button id="cls1Btn">2: 右腕 NG (赤)</button>
  <button id="flipBtn">箱の左右反転 (F / 右クリック)</button>
  <button id="prevBtn">← 前 (A)</button>
  <button id="nextBtn">次 (D/Space) →</button>
  <button class="ok" id="markZeroBtn">0 個確定 (0)</button>
  <button id="undoBtn">1 箱戻す (Z)</button>
  <button class="warn" id="clearBtn">全消去 (C)</button>
  <button class="primary" id="dlBtn">📥 armband_bboxes.json を保存</button>
  <span class="stats" id="st"></span>
</header>
<div class="main">
  <aside class="sidebar" id="sidebar"></aside>
  <section class="workspace">
    <div class="canvas-wrap"><canvas id="cv"></canvas></div>
    <div class="info-bar" id="infoBar"></div>
    <div class="help">操作: [1] 左腕OK(緑) / [2] 右腕NG(赤) を選んでドラッグ描画 | 既存箱を右クリック or [F] で左右反転 | 腕飾り無しは [0]</div>
  </section>
</div>
<script>
const STORAGE_KEY = "armband_bbox_annotator_v2";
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
let activeCls = 0;  // 0: armband_left (OK), 1: armband_right (NG)
let imgObj = new Image();
let dragging = false;
let sx = 0, sy = 0, cx = 0, cy = 0;

const cv = document.getElementById("cv");
const ctx = cv.getContext("2d");
const sidebar = document.getElementById("sidebar");
const infoBar = document.getElementById("infoBar");
const st = document.getElementById("st");
const cls0Btn = document.getElementById("cls0Btn");
const cls1Btn = document.getElementById("cls1Btn");

function setActiveCls(c) {{
  activeCls = c;
  cls0Btn.className = c === 0 ? "cls0-on" : "";
  cls1Btn.className = c === 1 ? "cls1-on" : "";
}}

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
  let ver = 0, lBoxes = 0, rBoxes = 0;
  for (const d of DATA) {{
    if (d.verified) ver++;
    for (const b of d.boxes) {{
      if ((b.cls || 0) === 0) lBoxes++;
      else rBoxes++;
    }}
  }}
  st.textContent = `確定済: ${{ver}}/${{DATA.length}} 枚 | 左腕(緑): ${{lBoxes}}箱 / 右腕(赤): ${{rBoxes}}箱`;
}}

function renderSidebar() {{
  sidebar.innerHTML = "";
  DATA.forEach((d, i) => {{
    const el = document.createElement("div");
    el.className = `item ${{i === cur ? "active" : ""}} ${{d.verified ? "done" : ""}}`;
    const lc = d.boxes.filter(b => (b.cls || 0) === 0).length;
    const rc = d.boxes.filter(b => (b.cls || 0) === 1).length;
    let pillCls = "", pillTxt = "未";
    if (lc > 0 && rc > 0) {{ pillCls = "both"; pillTxt = `L${{lc}} R${{rc}}`; }}
    else if (lc > 0) {{ pillCls = "left"; pillTxt = `L${{lc}}`; }}
    else if (rc > 0) {{ pillCls = "right"; pillTxt = `R${{rc}}`; }}
    else if (d.verified) {{ pillCls = "zero"; pillTxt = "0個"; }}
    el.innerHTML = `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${{i+1}}. ${{d.file_name.slice(-24)}}</span><span class="pill ${{pillCls}}">${{pillTxt}}</span>`;
    el.onclick = () => loadIndex(i);
    sidebar.appendChild(el);
  }});
  const active = sidebar.children[cur];
  if (active) active.scrollIntoView({{ block: "nearest" }});
}}

function draw() {{
  if (!imgObj.complete || !imgObj.naturalWidth) return;
  cv.width = imgObj.naturalWidth;
  cv.height = imgObj.naturalHeight;
  ctx.drawImage(imgObj, 0, 0);
  const d = DATA[cur];
  const lw = Math.max(2, Math.round(cv.width / 240));
  ctx.lineWidth = lw;
  ctx.font = `bold ${{Math.max(13, Math.round(cv.width / 42))}}px sans-serif`;
  for (const b of d.boxes) {{
    const isRight = (b.cls || 0) === 1;
    const x = (b.xc - b.w / 2) * cv.width;
    const y = (b.yc - b.h / 2) * cv.height;
    const w = b.w * cv.width;
    const h = b.h * cv.height;
    ctx.strokeStyle = isRight ? "#ff6b6b" : "#4cd97b";
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = isRight ? "rgba(255, 107, 107, 0.18)" : "rgba(76, 217, 123, 0.16)";
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = isRight ? "#ff6b6b" : "#4cd97b";
    ctx.fillText(isRight ? "R (NG)" : "L (OK)", x + 3, Math.max(16, y - 4));
  }}
  if (dragging) {{
    const x = Math.min(sx, cx), y = Math.min(sy, cy);
    const w = Math.abs(cx - sx), h = Math.abs(cy - sy);
    ctx.strokeStyle = activeCls === 1 ? "#ff6b6b" : "#4cd97b";
    ctx.strokeRect(x, y, w, h);
  }}
  infoBar.textContent = `[${{cur+1}}/${{DATA.length}}] ${{d.file_name}} | 向き: ${{d.ori}} | 既存ラベル: ${{d.arm_status || "-"}} | 描画モード: ${{activeCls === 0 ? "左腕 OK (緑)" : "右腕 NG (赤)"}}`;
}}

function loadIndex(i) {{
  cur = Math.max(0, Math.min(DATA.length - 1, i));
  const d = DATA[cur];
  imgObj = new Image();
  imgObj.onload = () => {{ draw(); renderSidebar(); updateStats(); }};
  imgObj.src = d.img;
}}

function getCanvasCoords(e) {{
  const rect = cv.getBoundingClientRect();
  return [
    (e.clientX - rect.left) * (cv.width / rect.width),
    (e.clientY - rect.top) * (cv.height / rect.height),
  ];
}}

cv.oncontextmenu = (e) => {{
  e.preventDefault();
  const [px, py] = getCanvasCoords(e);
  const d = DATA[cur];
  for (let i = d.boxes.length - 1; i >= 0; i--) {{
    const b = d.boxes[i];
    const x0 = (b.xc - b.w / 2) * cv.width;
    const y0 = (b.yc - b.h / 2) * cv.height;
    if (px >= x0 && px <= x0 + b.w * cv.width && py >= y0 && py <= y0 + b.h * cv.height) {{
      b.cls = (b.cls || 0) === 0 ? 1 : 0;
      d.verified = true;
      persist(); draw(); renderSidebar(); updateStats();
      return;
    }}
  }}
}};

cv.onmousedown = (e) => {{
  if (e.button !== 0) return;
  [sx, sy] = getCanvasCoords(e);
  cx = sx; cy = sy;
  dragging = true;
}};
cv.onmousemove = (e) => {{
  if (!dragging) return;
  [cx, cy] = getCanvasCoords(e);
  draw();
}};
cv.onmouseup = (e) => {{
  if (!dragging) return;
  dragging = false;
  [cx, cy] = getCanvasCoords(e);
  const x0 = Math.min(sx, cx), y0 = Math.min(sy, cy);
  const w = Math.abs(cx - sx), h = Math.abs(cy - sy);
  if (w >= 6 && h >= 6) {{
    const d = DATA[cur];
    d.boxes.push({{
      cls: activeCls,
      xc: (x0 + w / 2) / cv.width,
      yc: (y0 + h / 2) / cv.height,
      w: w / cv.width,
      h: h / cv.height,
    }});
    d.verified = true;
    persist();
    renderSidebar();
    updateStats();
  }}
  draw();
}};

function flipLastBox() {{
  const d = DATA[cur];
  if (d.boxes.length === 0) return;
  const last = d.boxes[d.boxes.length - 1];
  last.cls = (last.cls || 0) === 0 ? 1 : 0;
  d.verified = true;
  persist(); draw(); renderSidebar(); updateStats();
}}

function markZeroAndNext() {{
  DATA[cur].boxes = [];
  DATA[cur].verified = true;
  persist();
  updateStats();
  if (cur < DATA.length - 1) loadIndex(cur + 1);
  else {{ draw(); renderSidebar(); }}
}}

cls0Btn.onclick = () => {{ setActiveCls(0); draw(); }};
cls1Btn.onclick = () => {{ setActiveCls(1); draw(); }};
document.getElementById("flipBtn").onclick = flipLastBox;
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
    class_names: ["armband_left", "armband_right"],
    items: DATA.filter(d => d.verified || d.boxes.length > 0).map(d => ({{
      file_name: d.file_name,
      file_path: d.file_path,
      orientation: d.ori,
      arm_status: d.arm_status,
      verified: true,
      boxes: d.boxes,
    }})),
  }};
  const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "armband_bboxes.json";
  a.click();
}};

window.addEventListener("keydown", (e) => {{
  if (e.key === "1") {{ setActiveCls(0); draw(); }}
  else if (e.key === "2") {{ setActiveCls(1); draw(); }}
  else if (e.key.toLowerCase() === "f") flipLastBox();
  else if (e.key === "ArrowLeft" || e.key.toLowerCase() === "a") loadIndex(cur - 1);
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
    print(f"🖍️ 腕飾り 2 クラス BBox アノテーション HTML を生成しました: {out} ({len(records)} 枚)")
    return str(out)


def build_yolo_armband_dataset(
    bbox_json_path: str,
    dataset_root: str,
    val_ratio: float = 0.2,
    num_classes: int = 1,
    random_state: int = 42,
) -> tuple[str, dict]:
    """
    `armband_bboxes.json` から Ultralytics YOLO 形式の学習データセットを生成する。
    デフォルト `num_classes=1` (`0: armband`) は既存の 2 クラス JSON の箱も自動で `0` に統合する。
    """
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
                cls_id = (1 if int(b.get("cls", 0)) == 1 else 0) if num_classes >= 2 else 0
                xc = min(1.0, max(0.0, float(b["xc"])))
                yc = min(1.0, max(0.0, float(b["yc"])))
                w = min(1.0, max(0.001, float(b["w"])))
                h = min(1.0, max(0.001, float(b["h"])))
                lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                box_cnt += 1
            dst_lbl.write_text("\n".join(lines), encoding="utf-8")
        return box_cnt

    tr_boxes = _write_split(train_set, "train")
    va_boxes = _write_split(val_set, "val")

    yaml_path = root / "data.yaml"
    if num_classes >= 2:
        names_block = "  0: armband_left\n  1: armband_right\n"
    else:
        names_block = "  0: armband\n"
    yaml_text = (
        f"path: {root.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"{names_block}"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    stats = {
        "num_classes": int(num_classes),
        "total_images": len(items),
        "train_images": len(train_set),
        "val_images": len(val_set),
        "train_boxes": tr_boxes,
        "val_boxes": va_boxes,
        "pos_images": len(pos_items),
        "neg_images": len(neg_items),
    }
    print(f"✅ YOLO {num_classes} クラスデータセット構築完了: {yaml_path} | {stats}")
    return str(yaml_path), stats


def train_armband_yolo(
    data_yaml_path: str,
    project_dir: str,
    run_name: str = "armband_yolo11n",
    base_model: str = DEFAULT_YOLO_BASE_MODEL,
    epochs: int = 80,
    imgsz: int = 640,
    batch: int = 16,
    fliplr: float = 0.5,
    device: str | int = 0,
) -> str:
    """
    Ultralytics YOLO (`yolo11n.pt` 等) で腕飾り検出器を学習し、best.pt のパスを返す。
    1 クラス (`armband`) では `fliplr=0.5` でデータ増強を有効化する。
    """
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError("ultralytics が未導入です。`pip install ultralytics` を実行してください。") from e

    model = YOLO(base_model)
    results = model.train(
        data=str(data_yaml_path),
        epochs=int(epochs),
        imgsz=int(imgsz),
        batch=int(batch),
        device=device,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        patience=25,
        fliplr=float(fliplr),
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.35,
        verbose=True,
    )
    save_dir = Path(getattr(results, "save_dir", Path(project_dir) / run_name))
    best_pt = save_dir / "weights" / "best.pt"
    assert best_pt.is_file(), f"学習済みモデルが見つかりません: {best_pt}"
    print(f"✅ 腕飾り YOLO 学習完了: {best_pt}")
    return str(best_pt)


def _assign_arm_side(
    box_xyxy: tuple[float, float, float, float],
    img_w: int,
    orientation: str,
    arm_midpoints: dict[str, tuple[float, float]] | None = None,
) -> str:
    """
    1 クラス互換用の左右割り当てフォールバック（2 クラスモデルでは YOLO のクラス出力を直接使用）。
    """
    x1, y1, x2, y2 = box_xyxy
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    if arm_midpoints and ("left" in arm_midpoints) and ("right" in arm_midpoints):
        lx, ly = arm_midpoints["left"]
        rx, ry = arm_midpoints["right"]
        dl = (cx - lx) ** 2 + (cy - ly) ** 2
        dr = (cx - rx) ** 2 + (cy - ry) ** 2
        return "left" if dl <= dr else "right"

    ori = str(orientation or "").lower()
    is_screen_left = cx < (0.5 * img_w)
    if "looking_back" in ori or ori == "back":
        return "left" if is_screen_left else "right"
    if ori == "side_right":
        return "right" if is_screen_left else "left"
    return "right" if is_screen_left else "left"


def _get_arm_midpoints_from_pose(wholebody, img_bgr: np.ndarray, min_score: float = 0.30) -> dict[str, tuple[float, float]]:
    if wholebody is None:
        return {}
    try:
        kps, scores = wholebody(img_bgr)
        if kps is None or len(kps) == 0:
            return {}
        kp = kps[0]
        sc = scores[0]
        out: dict[str, tuple[float, float]] = {}
        for side, s_idx, e_idx in (
            ("left", KP["left_shoulder"], KP["left_elbow"]),
            ("right", KP["right_shoulder"], KP["right_elbow"]),
        ):
            if sc[s_idx] >= min_score and sc[e_idx] >= min_score:
                out[side] = (
                    float(0.5 * (kp[s_idx][0] + kp[e_idx][0])),
                    float(0.5 * (kp[s_idx][1] + kp[e_idx][1])),
                )
        return out
    except Exception:
        return {}


def run_armband_yolo_audit(
    items_df: pd.DataFrame,
    weights_path: str,
    wholebody=None,
    imgsz: int = 640,
    conf: float = 0.25,
    device: str | int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    学習済み腕飾り YOLO で対象画像群を推論する。
    - 2 クラスモデル (`armband_left` / `armband_right`): YOLO のクラス予測をそのまま左右に採用（RTMPose 不要）
    - 旧 1 クラスモデル (`armband`): RTMPose / 向きルールで左右割り当て
    """
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError("ultralytics が未導入です。`pip install ultralytics` を実行してください。") from e

    import cv2

    model = YOLO(str(weights_path))
    model_names = getattr(model, "names", {}) or {}
    is_two_class = len(model_names) >= 2
    print(f"Loaded YOLO weights: {weights_path} | classes={model_names} (2-class={is_two_class})")

    ori_col = "orientation" if "orientation" in items_df.columns else "label_orientation"
    rows = []

    for i, r in enumerate(items_df.itertuples(index=False)):
        fpath = str(r.file_path)
        ori = str(getattr(r, ori_col, ""))
        with Image.open(fpath) as im:
            img_w, img_h = im.size

        arm_mids = {}
        if (not is_two_class) and (wholebody is not None):
            buf = np.fromfile(fpath, dtype=np.uint8)
            img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if img_bgr is not None:
                arm_mids = _get_arm_midpoints_from_pose(wholebody, img_bgr)

        preds = model.predict(source=fpath, imgsz=int(imgsz), conf=float(conf), device=device, verbose=False)
        boxes_out = []
        left_conf = 0.0
        right_conf = 0.0
        if preds and preds[0].boxes is not None and len(preds[0].boxes) > 0:
            for b in preds[0].boxes:
                xyxy = tuple(float(v) for v in b.xyxy[0].tolist())
                score = float(b.conf[0].item())
                cls_id = int(b.cls[0].item())
                if is_two_class:
                    side = "right" if cls_id == 1 else "left"
                else:
                    side = _assign_arm_side(xyxy, img_w=img_w, orientation=ori, arm_midpoints=arm_mids)
                boxes_out.append({"xyxy": xyxy, "conf": round(score, 4), "side": side})
                if side == "left":
                    left_conf = max(left_conf, score)
                else:
                    right_conf = max(right_conf, score)

        if right_conf >= conf:
            status = "ng"
            reason = "wrong_right_armband"
        elif left_conf >= conf:
            status = "ok"
            reason = ""
        else:
            if ori == "side_right":
                status = "hidden"
                reason = ""
            else:
                status = "ng"
                reason = "missing_left_armband"

        rows.append(
            {
                "image_id": str(getattr(r, "image_id", i)),
                "file_name": str(r.file_name),
                "file_path": fpath,
                "orientation": ori,
                "leaf_path": str(getattr(r, "leaf_path", getattr(r, "final_leaf", ""))),
                "armband_yolo_status": status,
                "armband_yolo_ok": status != "ng",
                "armband_yolo_left_conf": round(left_conf, 4),
                "armband_yolo_right_conf": round(right_conf, 4),
                "armband_yolo_count": len(boxes_out),
                "armband_yolo_reason": reason,
                "boxes_json": json.dumps(boxes_out),
            }
        )

    audit_df = pd.DataFrame(rows)
    summary_df = (
        audit_df.groupby("orientation")
        .agg(
            total=("image_id", "count"),
            ok=("armband_yolo_status", lambda s: int((s == "ok").sum())),
            hidden=("armband_yolo_status", lambda s: int((s == "hidden").sum())),
            ng=("armband_yolo_status", lambda s: int((s == "ng").sum())),
            detected_any=("armband_yolo_count", lambda s: int((s > 0).sum())),
        )
        .reset_index()
    )
    return audit_df, summary_df


def export_armband_yolo_review_html(
    audit_df: pd.DataFrame,
    output_html: str,
    title: str = "Armband YOLO Detection Review",
    max_items: int = 300,
    thumb_max_width: int = 360,
) -> str:
    """
    検出された腕飾り bbox（緑=左腕OK / 赤=右腕NG）を画像上に直接描画した
    目視確認 HTML を生成する。
    """
    work = audit_df.sort_values(
        ["armband_yolo_status", "armband_yolo_left_conf"], ascending=[False, False]
    ).head(max_items)

    cards = []
    for r in work.itertuples(index=False):
        b64 = ""
        try:
            with Image.open(str(r.file_path)) as im:
                im = im.convert("RGB")
                ow, oh = im.size
                scale = min(1.0, thumb_max_width / float(max(ow, oh)))
                if scale < 1.0:
                    im = im.resize((max(1, int(ow * scale)), max(1, int(oh * scale))), Image.Resampling.LANCZOS)
                draw = ImageDraw.Draw(im)
                for b in json.loads(str(r.boxes_json or "[]")):
                    x1, y1, x2, y2 = [v * scale for v in b["xyxy"]]
                    color = "#4cd97b" if b["side"] == "left" else "#ff6b6b"
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                    draw.text((x1 + 2, max(0, y1 - 12)), f"{b['side']} {b['conf']:.2f}", fill=color)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=82)
                b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        except Exception:
            pass
        cards.append(
            {
                "file_name": str(r.file_name),
                "ori": str(r.orientation),
                "status": str(r.armband_yolo_status),
                "l_conf": float(r.armband_yolo_left_conf),
                "r_conf": float(r.armband_yolo_right_conf),
                "reason": str(r.armband_yolo_reason or ""),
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
  body {{ margin:0; font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#12141a; color:#e8ecf2; }}
  header {{ position:sticky; top:0; background:#161922ee; border-bottom:1px solid #2b3242; padding:10px 16px; display:flex; gap:10px; align-items:center; flex-wrap:wrap; z-index:10; }}
  select {{ background:#0f1117; color:#e8ecf2; border:1px solid #2b3242; border-radius:6px; padding:5px 9px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(250px, 1fr)); gap:12px; padding:14px; }}
  .card {{ background:#1b1f29; border:1px solid #2b3242; border-radius:8px; overflow:hidden; }}
  .thumb {{ aspect-ratio:3/4; background:#0b0d12; }}
  .thumb img {{ width:100%; height:100%; object-fit:contain; }}
  .meta {{ padding:8px; font-size:11.5px; color:#9aa5b5; word-break:break-all; }}
  .meta b {{ color:#e8ecf2; }}
</style>
</head>
<body>
<header>
  <b>{safe_title}</b>
  <select id="stF">
    <option value="all">すべて</option>
    <option value="ok">ok のみ</option>
    <option value="hidden">hidden のみ</option>
    <option value="ng">ng のみ</option>
  </select>
  <select id="oriF"><option value="all">向き: すべて</option></select>
  <span id="cnt" style="margin-left:auto;font-size:12px;color:#9aa5b5;"></span>
</header>
<main class="grid" id="grid"></main>
<script>
const DATA = {data_json};
const stF = document.getElementById("stF");
const oriF = document.getElementById("oriF");
const grid = document.getElementById("grid");
const cnt = document.getElementById("cnt");
for (const o of [...new Set(DATA.map(d => d.ori))].sort()) {{
  const opt = document.createElement("option");
  opt.value = o; opt.textContent = "向き: " + o; oriF.appendChild(opt);
}}
function render() {{
  const list = DATA.filter(d => (stF.value === "all" || d.status === stF.value) && (oriF.value === "all" || d.ori === oriF.value));
  cnt.textContent = `表示: ${{list.length}} / ${{DATA.length}} 枚`;
  grid.innerHTML = "";
  for (const d of list) {{
    const div = document.createElement("div");
    div.className = "card";
    div.innerHTML = `<div class="thumb"><img src="${{d.img}}" loading="lazy"/></div><div class="meta"><b>${{d.file_name}}</b><br/>${{d.ori}} | <b>${{d.status}}</b> (L=${{d.l_conf.toFixed(2)}}, R=${{d.r_conf.toFixed(2)}})${{d.reason ? `<br/><span style="color:#ff8a8a">${{d.reason}}</span>` : ""}}</div>`;
    grid.appendChild(div);
  }}
}}
stF.onchange = render; oriF.onchange = render; render();
</script>
</body>
</html>
"""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    print(f"🌐 腕飾り YOLO 検出レビュー HTML を生成しました: {out} ({len(cards)} 枚)")
    return str(out)


def run_hybrid_accessory_audit(
    items_df: pd.DataFrame,
    dinov2_embedder,
    distilled_bundle: dict,
    yolo_weights_path: str,
    dino_cache_npz_path: str,
    wholebody=None,
    yolo_imgsz: int = 640,
    yolo_conf: float = 0.25,
    braid_threshold: float = 0.50,
    device: str | int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    最強ハイブリッド統合推論:
      - 髪飾り (`braid_ok`): 3 スケール DINOv2 蒸留モデル (`p_braid_ok >= braid_threshold`)
      - 腕飾り (`armband_status`): 1 クラス YOLO + RTMPose 左右割り当て (`ok` / `hidden` / `ng`)
    両方を統合し、5 バケット (`both_ok` / `hidden_arm_ok` / `fix_braid_only` / `fix_armband_only` / `both_ng`)
    と HTML レビュー互換の DataFrame を返す。
    """
    from .distilled_accessory_classifier import (
        extract_or_load_multiscale_dino_features,
        predict_distilled_accessory_batch,
    )

    feat_pack = extract_or_load_multiscale_dino_features(
        items_df=items_df,
        dinov2_embedder=dinov2_embedder,
        cache_npz_path=dino_cache_npz_path,
        progress_every=100,
    )
    dino_df, _ = predict_distilled_accessory_batch(
        items_df=items_df,
        feat_pack=feat_pack,
        bundle=distilled_bundle,
        require_pouch=False,
    )
    yolo_df, _ = run_armband_yolo_audit(
        items_df=items_df,
        weights_path=yolo_weights_path,
        wholebody=wholebody,
        imgsz=yolo_imgsz,
        conf=yolo_conf,
        device=device,
    )

    rows = []
    for d_row, y_row in zip(dino_df.itertuples(index=False), yolo_df.itertuples(index=False)):
        arm_st = str(y_row.armband_yolo_status)
        arm_ok = arm_st != "ng"
        p_braid = float(d_row.p_braid_ok)
        braid_ok = p_braid >= braid_threshold

        if arm_st == "ok" and braid_ok:
            bucket = "both_ok"
        elif arm_st == "hidden" and braid_ok:
            bucket = "hidden_arm_ok"
        elif arm_ok and not braid_ok:
            bucket = "fix_braid_only"
        elif (not arm_ok) and braid_ok:
            bucket = "fix_armband_only"
        else:
            bucket = "both_ng"

        ng_reasons = []
        if not arm_ok and y_row.armband_yolo_reason:
            ng_reasons.append(str(y_row.armband_yolo_reason))
        if not braid_ok:
            ng_reasons.append("braid_ng")

        rows.append(
            {
                "image_id": str(d_row.image_id),
                "file_name": str(d_row.file_name),
                "file_path": str(d_row.file_path),
                "orientation": str(d_row.orientation),
                "framing": str(d_row.framing),
                "leaf_path": str(d_row.leaf_path),
                "md5": str(d_row.md5),
                "armband_status": arm_st,
                "armband_ok": arm_ok,
                "braid_ok": braid_ok,
                "pass_core": arm_ok and braid_ok,
                "pass_all": arm_ok and braid_ok,
                "repair_bucket": bucket,
                "p_braid_ok": round(p_braid, 4),
                "p_armband_ok": round(float(d_row.p_armband_ok), 4),
                "armband_yolo_left_conf": float(y_row.armband_yolo_left_conf),
                "armband_yolo_right_conf": float(y_row.armband_yolo_right_conf),
                "armband_yolo_count": int(y_row.armband_yolo_count),
                "boxes_json": str(y_row.boxes_json),
                "ng_reasons": "; ".join(ng_reasons),
                "armband_left": "present" if arm_st == "ok" else ("occluded" if arm_st == "hidden" else "absent"),
                "armband_right": "present" if y_row.armband_yolo_right_conf >= yolo_conf else "absent",
                "braid_right": "present" if braid_ok else "absent",
                "braid_right_red_tie": "present" if braid_ok else "absent",
                "braid_left": "absent",
                "pouch_left": "",
                "pouch_right": "",
                "pouch_count": 0,
                "notes": (
                    f"[{bucket}] YOLO arm={arm_st} (L={y_row.armband_yolo_left_conf:.2f}, "
                    f"R={y_row.armband_yolo_right_conf:.2f}) | DINO p_braid={p_braid:.2f}"
                ),
            }
        )

    hybrid_df = pd.DataFrame(rows)
    summary_df = (
        hybrid_df.groupby("orientation")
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
    return hybrid_df, summary_df

