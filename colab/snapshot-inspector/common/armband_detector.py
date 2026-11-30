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
    title: str = "Armband BBox Annotator (YOLO)",
    existing_json_path: str | None = None,
    max_side: int = 960,
    jpeg_quality: int = 85,
) -> str:
    """
    ブラウザだけで腕飾りの矩形アノテーション（ドラッグで箱描画、キーボード操作、
    localStorage 自動保存、`armband_bboxes.json` 書き出し）ができる自己完結型 HTML を生成する。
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
        records.append(
            {
                "id": idx,
                "file_name": fname,
                "file_path": fpath,
                "ori": str(getattr(r, ori_col, "")),
                "arm_status": str(getattr(r, "armband_status", "")),
                "orig_w": ow,
                "orig_h": oh,
                "boxes": prev.get("boxes", []),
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
  header {{ background:#161922; border-bottom:1px solid var(--border); padding:8px 14px; display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
  header h1 {{ font-size:15px; margin:0 8px 0 0; }}
  button {{ background:#0f1117; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:5px 10px; font-size:12.5px; cursor:pointer; font-weight:600; }}
  button:hover {{ border-color:#58a6ff; }}
  button.primary {{ background:#1f6feb; border-color:#388bfd; color:#fff; }}
  button.ok {{ background:#238636; border-color:#2ea043; color:#fff; }}
  button.warn {{ background:#da3633; border-color:#f85149; color:#fff; }}
  .stats {{ margin-left:auto; font-size:12px; color:var(--muted); }}
  .main {{ flex:1; display:flex; min-height:0; }}
  .sidebar {{ width:260px; border-right:1px solid var(--border); background:var(--panel); overflow-y:auto; padding:8px; display:flex; flex-direction:column; gap:4px; }}
  .item {{ padding:6px 8px; border-radius:6px; font-size:11.5px; cursor:pointer; border:1px solid transparent; display:flex; justify-content:space-between; gap:6px; align-items:center; }}
  .item:hover {{ background:#242a38; }}
  .item.active {{ background:#1f3352; border-color:var(--accent); }}
  .item.done {{ color:#a7f3d0; }}
  .pill {{ font-size:10px; padding:1px 6px; border-radius:99px; background:#2b3242; color:var(--fg); flex-shrink:0; }}
  .pill.has {{ background:#238636; color:#fff; }}
  .pill.zero {{ background:#6e40c9; color:#fff; }}
  .workspace {{ flex:1; display:flex; flex-direction:column; align-items:center; justify-content:center; padding:12px; min-width:0; position:relative; }}
  .canvas-wrap {{ position:relative; max-width:100%; max-height:calc(100vh - 150px); display:flex; align-items:center; justify-content:center; }}
  canvas {{ max-width:100%; max-height:calc(100vh - 150px); cursor:crosshair; border:1px solid var(--border); border-radius:6px; background:#090b10; }}
  .info-bar {{ margin-top:8px; font-size:12px; color:var(--muted); text-align:center; }}
  .help {{ font-size:11px; color:#8b949e; margin-top:4px; }}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <button id="prevBtn">← 前へ (A)</button>
  <button id="nextBtn">次へ (D / Space) →</button>
  <button class="ok" id="markZeroBtn">0 個確定 / 腕飾りなし (0)</button>
  <button id="undoBtn">1 箱戻す (Z)</button>
  <button class="warn" id="clearBtn">この画像の箱を全消去 (C)</button>
  <button class="primary" id="dlBtn">📥 armband_bboxes.json を保存</button>
  <span class="stats" id="st"></span>
</header>
<div class="main">
  <aside class="sidebar" id="sidebar"></aside>
  <section class="workspace">
    <div class="canvas-wrap"><canvas id="cv"></canvas></div>
    <div class="info-bar" id="infoBar"></div>
    <div class="help">操作: 腕飾り（左右問わず見えている腕飾りすべて）をマウスドラッグで囲む / 腕飾りが無い画像は「0 個確定 (0)」または Space で確定して次へ</div>
  </section>
</div>
<script>
const STORAGE_KEY = "armband_bbox_annotator_v1";
const DATA = {data_json};

// localStorage 復元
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
  let ver = 0, boxImgs = 0, totalBoxes = 0;
  for (const d of DATA) {{
    if (d.verified) ver++;
    if (d.boxes.length > 0) {{ boxImgs++; totalBoxes += d.boxes.length; }}
  }}
  st.textContent = `確定済: ${{ver}} / ${{DATA.length}} 枚 | 腕飾りあり: ${{boxImgs}} 枚 (計 ${{totalBoxes}} 箱)`;
}}

function renderSidebar() {{
  sidebar.innerHTML = "";
  DATA.forEach((d, i) => {{
    const el = document.createElement("div");
    el.className = `item ${{i === cur ? "active" : ""}} ${{d.verified ? "done" : ""}}`;
    const pillCls = d.boxes.length > 0 ? "has" : (d.verified ? "zero" : "");
    const pillTxt = d.boxes.length > 0 ? `${{d.boxes.length}}箱` : (d.verified ? "0個" : "未");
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
  ctx.lineWidth = Math.max(2, Math.round(cv.width / 260));
  for (const b of d.boxes) {{
    const x = (b.xc - b.w / 2) * cv.width;
    const y = (b.yc - b.h / 2) * cv.height;
    const w = b.w * cv.width;
    const h = b.h * cv.height;
    ctx.strokeStyle = "#4cd97b";
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = "rgba(76, 217, 123, 0.16)";
    ctx.fillRect(x, y, w, h);
  }}
  if (dragging) {{
    const x = Math.min(sx, cx), y = Math.min(sy, cy);
    const w = Math.abs(cx - sx), h = Math.abs(cy - sy);
    ctx.strokeStyle = "#f2cc60";
    ctx.strokeRect(x, y, w, h);
  }}
  infoBar.textContent = `[${{cur+1}}/${{DATA.length}}] ${{d.file_name}} | 向き: ${{d.ori}} | 既存ラベル: ${{d.arm_status || "-"}} | 現在の箱: ${{d.boxes.length}} 個 | 状態: ${{d.verified ? "確定済" : "未確定"}}`;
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
      cls: 0,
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
    class_names: ["armband"],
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
    print(f"🖍️ 腕飾り BBox アノテーション HTML を生成しました: {out} ({len(records)} 枚)")
    return str(out)


def build_yolo_armband_dataset(
    bbox_json_path: str,
    dataset_root: str,
    val_ratio: float = 0.2,
    random_state: int = 42,
) -> tuple[str, dict]:
    """
    `armband_bboxes.json` から Ultralytics YOLO 形式の学習データセット
    (`images/{train,val}`, `labels/{train,val}`, `data.yaml`) を生成する。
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

    # 正例 (箱あり) と負例 (箱なし) を均等に train/val 分割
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
        f"  0: armband\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    stats = {
        "total_images": len(items),
        "train_images": len(train_set),
        "val_images": len(val_set),
        "train_boxes": tr_boxes,
        "val_boxes": va_boxes,
        "pos_images": len(pos_items),
        "neg_images": len(neg_items),
    }
    print(f"✅ YOLO データセット構築完了: {yaml_path} | {stats}")
    return str(yaml_path), stats


def train_armband_yolo(
    data_yaml_path: str,
    project_dir: str,
    run_name: str = "armband_yolo11n",
    base_model: str = DEFAULT_YOLO_BASE_MODEL,
    epochs: int = 80,
    imgsz: int = 640,
    batch: int = 16,
    device: str | int = 0,
) -> str:
    """
    Ultralytics YOLO (`yolo11n.pt` 等) で腕飾り検出器を学習し、best.pt のパスを返す。
    ※左右反転 augmentation (`fliplr=0.5`) は 1 クラス `armband` 検出の汎化向上に有効。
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
        fliplr=0.5,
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
    検出された腕飾り bbox をキャラ自身の left / right 腕に割り当てる。
    1) RTMPose の左右上腕中点が両方取れていれば距離が近い側を採用
    2) 取れない場合は向き (orientation) と画像左右位置の幾何ルールでフォールバック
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
        # 横向き右は手前が右腕、画面右端奥に突き出る場合のみ左腕の可能性
        return "right" if is_screen_left else "left"
    # front / three_quarter_right: 画面右側がキャラ左腕
    return "right" if is_screen_left else "left"


def _get_arm_midpoints_from_pose(wholebody, img_bgr: np.ndarray, min_score: float = 0.30) -> dict[str, tuple[float, float]]:
    if wholebody is None:
        return {}
    try:
        kps, scores = wholebody(img_bgr)
        if kps is None or len(kps) == 0:
            return {}
        # 最も大きい人物 1 人を採用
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
    学習済み腕飾り YOLO で対象画像群を推論し、検出 bbox をキャラ左右腕に割り当てて
    `armband_yolo_ok` / `armband_yolo_status` (`ok` / `hidden` / `ng`) を判定する。
    """
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError("ultralytics が未導入です。`pip install ultralytics` を実行してください。") from e

    import cv2

    model = YOLO(str(weights_path))
    ori_col = "orientation" if "orientation" in items_df.columns else "label_orientation"
    rows = []

    for i, r in enumerate(items_df.itertuples(index=False)):
        fpath = str(r.file_path)
        ori = str(getattr(r, ori_col, ""))
        with Image.open(fpath) as im:
            img_w, img_h = im.size

        arm_mids = {}
        if wholebody is not None:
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
                side = _assign_arm_side(xyxy, img_w=img_w, orientation=ori, arm_midpoints=arm_mids)
                boxes_out.append({"xyxy": xyxy, "conf": round(score, 4), "side": side})
                if side == "left":
                    left_conf = max(left_conf, score)
                else:
                    right_conf = max(right_conf, score)

        # 判定: 右腕に検出あり -> ng / 左腕に検出あり -> ok / 検出なし -> side_right は hidden, それ以外は ng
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
