"""VLM API-based asymmetric accessory consistency inspector for maniol-elvish.

Supports:
- Gemini API (REST, structured JSON via responseSchema) — default
- OpenAI-compatible Vision API (e.g. Tencent TokenHub free-tier open-weight VLMs)

Features:
- Zero extra SDK dependencies (uses Python stdlib urllib + Pillow)
- Per-image JSONL incremental cache keyed by file md5 (resume-safe, zero wasted API calls)
- Optional golden reference image (1-shot visual grounding)
- Deterministic Python pass/fail rules decoupled from VLM fact extraction
"""

from __future__ import annotations

import base64
import hashlib
import html as html_lib
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from PIL import Image

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_TOKENHUB_BASE_URL = "https://tokenhub-intl.tencentcloudmaas.com/v1"
DEFAULT_TOKENHUB_MODEL = "hy4"
VLM_PROMPT_VERSION = "v5_en"

# Fact extraction only in English for stronger VLM spatial grounding; pass/fail rules stay deterministic in Python.
MANIOL_ELVISH_VLM_SYSTEM_PROMPT = """You are a strict visual consistency auditor for the anime character "maniol-elvish".
Inspect the target image (and optional reference image) and report the exact state of 3 asymmetric accessories using the **CHARACTER'S OWN 3D ANATOMICAL LEFT / RIGHT** (never confuse viewer's left/right with the character's anatomical left/right).

### CRITICAL: Separate BODY orientation from HEAD/FACE orientation!

#### A. BODY (armband & belt pouch) — character's anatomical left/right
- **Front / three-quarter front (`front`, `three_quarter_right`)**:
  - Character's LEFT arm & LEFT hip = **viewer's RIGHT**.
  - Character's RIGHT arm & RIGHT hip = **viewer's LEFT**.
- **Right-facing profile (`side_right`)**:
  - The arm and hip closest to the camera = character's **RIGHT** arm & **RIGHT** hip.
  - Character's LEFT arm & LEFT hip are usually behind the torso (`"occluded"`).
- **Back / looking back over shoulder (`back`, `looking_back_right`)**:
  - The torso faces away from the camera, so character's **LEFT** arm & **LEFT** hip = **viewer's LEFT**, and character's **RIGHT** arm & **RIGHT** hip = **viewer's RIGHT**.
  - **Strict upper-arm visibility rule**: In back / looking-back views, if ANY bare skin of the left upper arm below the green short sleeve is visible on the viewer's left and has NO armband, you MUST output `armband_left = "absent"` (NOT `"occluded"`). Use `"occluded"` ONLY if the upper arm is completely hidden behind the torso or cropped out of frame.

#### B. HEAD / FACE (side braid & red hair tie) — MOST CRITICAL
- **Whenever the character's FACE (eyes/nose/mouth) is visible** — including front, three-quarter, right-facing profile (`side_right`), AND looking back over her right shoulder (`looking_back_right`):
  - Even when the torso faces away (`looking_back_right`), the **head is rotated to face the camera / right**.
  - Therefore, whenever the face is visible:
    - `braid_right` (character's **anatomical RIGHT cheek/ear side**) = on the **viewer's LEFT** side of her face, OR in a right-facing profile, originating directly in front of / right below the **near visible right ear**. If there is no braid on the viewer's-left / near-ear side, mark `braid_right = "absent"`.
    - `braid_left` (character's **anatomical LEFT cheek side**) = on the **viewer's RIGHT** side of her face, OR in a right-facing profile / looking-back view, hanging down from the **far cheek (underneath the chin, in front of the throat, or above the viewer's-right shoulder)**. NEVER mistake a braid hanging under the chin from the far cheek for `braid_right`!
- **Pure back-of-head only (face/eyes completely invisible)**:
  - `braid_right` = viewer's RIGHT side of head; `braid_left` = viewer's LEFT side of head.

#### C. RED HAIR TIE (`braid_right_red_tie`) — DO NOT HALLUCINATE
- Many failed images draw a small bare braid above/beside the ear **WITHOUT** a red hair tie.
- Always judge the braid hair strand (`braid_right`) and the red tie (`braid_right_red_tie`) **independently**.
- **NEVER confuse the pinkish-red inner ear of the pointed elf ear (or skin/shadows) with a red hair tie!**
- Mark `braid_right_red_tie = "present"` ONLY if a distinct **red ribbon, red band, or red cord tied around the braid hair strand itself** is clearly visible. If the braid has no red tie, you MUST mark `braid_right_red_tie = "absent"`.

### Items to inspect
1. **Armband (`armband`)**: Dark brown band with a white zigzag pattern worn on the upper arm just below the green short sleeve.
   - `armband_left`: character's anatomical **LEFT** upper arm (`"present"` / `"absent"` / `"occluded"`)
   - `armband_right`: character's anatomical **RIGHT** upper arm (`"present"` / `"absent"` / `"occluded"`)
2. **Side braid (`braid`) & Red hair tie (`red_tie`)**: A thin side braid hanging beside the cheek/neck, tied with a red band/ribbon.
   - `braid_location_desc`: First, describe factually in 1-2 concise English sentences: (1) where the braid is located relative to the near visible ear vs far cheek/chin/viewer's left-right, and (2) whether a distinct red tie is actually wrapped around the braid (distinct from the pink inner elf ear).
   - `braid_right`: braid hair strand on character's anatomical **RIGHT** cheek/ear (`"present"` / `"absent"` / `"occluded"`)
   - `braid_right_red_tie`: distinct red tie/band wrapped around that right-cheek braid (`"present"` / `"absent"` / `"occluded"`)
   - `braid_left`: braid on character's anatomical **LEFT** cheek (`"present"` / `"absent"` / `"occluded"`)
3. **Belt pouch (`pouch`)**: Brown leather pouch attached to the brown waist belt (do NOT count shoulder straps or background objects).
   - `pouch_left`: character's anatomical **LEFT** hip (`"present"` / `"absent"` / `"occluded"`)
   - `pouch_right`: character's anatomical **RIGHT** hip (`"present"` / `"absent"` / `"occluded"`)
   - `pouch_count`: total number of leather belt pouches visible (integer: 0, 1, 2, ...)

### State definitions
- `"present"`: the item is clearly visible at that anatomical location.
- `"absent"`: the body part (upper arm, cheek, hip, or braid tip) is at least partially visible in frame and the item is clearly NOT there.
- `"occluded"`: that anatomical area is completely hidden behind the body/hair or cropped out of frame.

Output ONLY the JSON object matching the required schema. Do not generate images."""

GEMINI_RESPONSE_SCHEMA: dict = {
    "type": "OBJECT",
    "properties": {
        "braid_location_desc": {"type": "STRING"},
        "armband_left": {"type": "STRING", "enum": ["present", "absent", "occluded"]},
        "armband_right": {"type": "STRING", "enum": ["present", "absent", "occluded"]},
        "braid_right": {"type": "STRING", "enum": ["present", "absent", "occluded"]},
        "braid_right_red_tie": {"type": "STRING", "enum": ["present", "absent", "occluded"]},
        "braid_left": {"type": "STRING", "enum": ["present", "absent", "occluded"]},
        "pouch_left": {"type": "STRING", "enum": ["present", "absent", "occluded"]},
        "pouch_right": {"type": "STRING", "enum": ["present", "absent", "occluded"]},
        "pouch_count": {"type": "INTEGER"},
        "notes": {"type": "STRING"},
    },
    "required": [
        "braid_location_desc",
        "armband_left",
        "armband_right",
        "braid_right",
        "braid_right_red_tie",
        "braid_left",
        "pouch_left",
        "pouch_right",
        "pouch_count",
        "notes",
    ],
}


def _encode_image_jpeg_b64(image_path: str, max_side: int = 768, quality: int = 85) -> str:
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        if max(im.width, im.height) > max_side:
            scale = max_side / float(max(im.width, im.height))
            im = im.resize(
                (max(1, int(im.width * scale)), max(1, int(im.height * scale))),
                Image.Resampling.LANCZOS,
            )
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json_object(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def list_gemini_models(api_key: str, timeout: float = 30.0) -> list[str]:
    """
    指定した Gemini API キーで利用可能な generateContent 対応モデル一覧を返す。
    """
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    models = []
    for m in body.get("models", []):
        methods = m.get("supportedGenerationMethods") or []
        if "generateContent" in methods:
            name = str(m.get("name", "")).replace("models/", "")
            if name:
                models.append(name)
    return sorted(models)


def _call_gemini_vision(
    target_b64: str,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    system_prompt: str = MANIOL_ELVISH_VLM_SYSTEM_PROMPT,
    ref_b64: str | None = None,
    timeout: float = 60.0,
) -> dict:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    parts: list[dict] = []
    if ref_b64:
        parts.append(
            {
                "text": (
                    "Reference image (golden specification): armband on character's LEFT upper arm only, "
                    "side braid with red hair tie on character's RIGHT cheek only, "
                    "single leather belt pouch on character's LEFT hip only."
                )
            }
        )
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": ref_b64}})
        parts.append({"text": "Target image: inspect the 3 accessories and return JSON only."})
    else:
        parts.append({"text": "Target image: inspect the 3 accessories and return JSON only."})
    parts.append({"inline_data": {"mime_type": "image/jpeg", "data": target_b64}})

    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": GEMINI_RESPONSE_SCHEMA,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    candidates = body.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {body}")
    text = candidates[0]["content"]["parts"][0]["text"]
    return _extract_json_object(text)


def _call_openai_compatible_vision(
    target_b64: str,
    api_key: str,
    base_url: str,
    model: str,
    system_prompt: str = MANIOL_ELVISH_VLM_SYSTEM_PROMPT,
    ref_b64: str | None = None,
    reasoning_effort: str | None = None,
    max_tokens: int = 4096,
    timeout: float = 180.0,
) -> dict:
    """
    OpenAI 互換 Vision API（Tencent TokenHub HY4 等の推論 VLM を含む）を呼び出す。
    """
    url = base_url.rstrip("/") + "/chat/completions"
    user_content: list[dict] = []
    if ref_b64:
        user_content.append(
            {
                "type": "text",
                "text": (
                    "Reference image (golden specification): armband on character's LEFT upper arm only, "
                    "side braid with red hair tie on character's RIGHT cheek only, "
                    "single leather belt pouch on character's LEFT hip only."
                ),
            }
        )
        user_content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{ref_b64}"}}
        )
    user_content.append(
        {
            "type": "text",
            "text": (
                "Target image: reply with ONLY a valid JSON object containing these exact keys (no markdown fences or preamble):\n"
                '{"braid_location_desc":"1-2 factual English sentences on braid location and whether a distinct red tie is wrapped around it",'
                '"armband_left":"present|absent|occluded","armband_right":"present|absent|occluded",'
                '"braid_right":"present|absent|occluded","braid_right_red_tie":"present|absent|occluded",'
                '"braid_left":"present|absent|occluded",'
                '"pouch_left":"present|absent|occluded","pouch_right":"present|absent|occluded",'
                '"pouch_count":0,"notes":"concise English summary"}'
            ),
        }
    )
    user_content.append(
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{target_b64}"}}
    )

    payload: dict = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    msg = body["choices"][0]["message"]
    text = msg.get("content") or ""
    return _extract_json_object(text)


def evaluate_vlm_golden_rules(
    vlm_result: dict,
    require_pouch: bool = False,
    allow_occluded_left_arm: bool = True,
    allow_occluded_right_braid: bool = False,
    require_red_tie: bool = True,
) -> dict:
    """
    VLM が抽出した事実 JSON (`present` / `absent` / `occluded`) に対し、
    ゴールデン仕様（左腕のみ腕飾り・右頬のみ赤留め具付き三つ編み・左腰のみポーチ）で合否判定する純粋関数。
    """
    arm_l = str(vlm_result.get("armband_left", "occluded")).lower()
    arm_r = str(vlm_result.get("armband_right", "occluded")).lower()
    br_r = str(vlm_result.get("braid_right", "occluded")).lower()
    br_tie = str(vlm_result.get("braid_right_red_tie", "")).lower()
    br_l = str(vlm_result.get("braid_left", "occluded")).lower()
    po_l = str(vlm_result.get("pouch_left", "occluded")).lower()
    po_r = str(vlm_result.get("pouch_right", "occluded")).lower()
    po_cnt = int(vlm_result.get("pouch_count", 0) or 0)

    ng_reasons: list[str] = []

    # 1. 腕飾り: 左腕のみ / 右腕は厳禁
    armband_ok = True
    if arm_r == "present":
        armband_ok = False
        ng_reasons.append("wrong_right_armband")
    if arm_l == "absent":
        armband_ok = False
        ng_reasons.append("missing_left_armband")
    elif arm_l == "occluded" and not allow_occluded_left_arm:
        armband_ok = False
        ng_reasons.append("occluded_left_armband")

    # 2. 三つ編み: キャラ右頬側のみ（＋赤い髪留め必須） / 左頬側は厳禁
    braid_ok = True
    if br_l == "present":
        braid_ok = False
        ng_reasons.append("wrong_left_braid")
    if br_r == "absent":
        braid_ok = False
        ng_reasons.append("missing_right_braid")
    elif br_r == "occluded" and not allow_occluded_right_braid:
        braid_ok = False
        ng_reasons.append("occluded_right_braid")
    if require_red_tie and br_tie:
        if br_tie == "absent":
            braid_ok = False
            ng_reasons.append("missing_red_tie")
        elif br_tie == "occluded" and not allow_occluded_right_braid:
            braid_ok = False
            ng_reasons.append("occluded_red_tie")

    # 3. 片側ポーチ: 左腰のみ / 右腰・2 個以上は厳禁
    pouch_ok = True
    if po_r == "present":
        pouch_ok = False
        if require_pouch:
            ng_reasons.append("wrong_right_pouch")
    if po_cnt >= 2:
        pouch_ok = False
        if require_pouch:
            ng_reasons.append(f"multiple_pouches({po_cnt})")
    if po_l == "absent":
        pouch_ok = False
        if require_pouch:
            ng_reasons.append("missing_left_pouch")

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


def _load_jsonl_cache(cache_jsonl: Path, prompt_version: str = VLM_PROMPT_VERSION) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if not cache_jsonl.is_file():
        return cache
    with cache_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if "md5" in obj and "result" in obj:
                    if obj.get("prompt_version") == prompt_version:
                        cache[str(obj["md5"])] = obj["result"]
            except Exception:
                continue
    return cache


def run_vlm_accessory_audit(
    items_df: pd.DataFrame,
    cache_jsonl_path: str,
    api_key: str,
    provider: str = "gemini",
    model: str = DEFAULT_GEMINI_MODEL,
    base_url: str | None = None,
    reference_image_path: str | None = None,
    max_side: int = 768,
    max_workers: int = 4,
    max_retries: int = 4,
    require_pouch: bool = False,
    allow_occluded_left_arm: bool = True,
    allow_occluded_right_braid: bool = False,
    progress_every: int = 20,
    prompt_version: str = VLM_PROMPT_VERSION,
    reasoning_effort: str | None = None,
    max_tokens: int = 4096,
    timeout: float = 180.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    VLM API（Gemini / OpenAI 互換）で対象画像群の 3 アイテム状態を抽出し、
    JSONL インクリメンタルキャッシュ＋並列リトライ付きで合格判定を実行する。
    """
    assert api_key, "API キーが未設定です（環境変数 GEMINI_API_KEY 等を確認してください）。"
    if provider == "openai_compatible" and not base_url:
        raise ValueError("provider='openai_compatible' の場合は base_url を指定してください。")

    cache_path = Path(cache_jsonl_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached = _load_jsonl_cache(cache_path, prompt_version=prompt_version)

    ref_b64 = (
        _encode_image_jpeg_b64(reference_image_path, max_side=max_side)
        if reference_image_path and Path(reference_image_path).is_file()
        else None
    )

    # md5 を準備
    work_items = []
    for row in items_df.itertuples(index=False):
        fpath = str(row.file_path)
        md5 = str(getattr(row, "md5", "")) or hashlib.md5(Path(fpath).read_bytes()).hexdigest()
        work_items.append(
            {
                "image_id": str(row.image_id),
                "file_name": str(row.file_name),
                "file_path": fpath,
                "orientation": str(getattr(row, "label_orientation", "")),
                "framing": str(getattr(row, "label_framing", "")),
                "leaf_path": str(getattr(row, "leaf_path", getattr(row, "final_leaf", ""))),
                "md5": md5,
            }
        )

    pending = [it for it in work_items if it["md5"] not in cached]
    print(
        f"対象画像: {len(work_items)} 枚 | キャッシュ済み: {len(work_items) - len(pending)} 枚 | "
        f"API 呼び出し予定: {len(pending)} 枚 (provider={provider}, model={model})"
    )

    def _infer_one(item: dict) -> tuple[str, dict | None, str | None]:
        b64 = _encode_image_jpeg_b64(item["file_path"], max_side=max_side)
        last_err = None
        for attempt in range(max_retries):
            try:
                if provider == "gemini":
                    res = _call_gemini_vision(
                        target_b64=b64,
                        api_key=api_key,
                        model=model,
                        ref_b64=ref_b64,
                        timeout=timeout,
                    )
                elif provider == "openai_compatible":
                    res = _call_openai_compatible_vision(
                        target_b64=b64,
                        api_key=api_key,
                        base_url=str(base_url),
                        model=model,
                        ref_b64=ref_b64,
                        reasoning_effort=reasoning_effort,
                        max_tokens=max_tokens,
                        timeout=timeout,
                    )
                else:
                    raise ValueError(f"Unknown provider: {provider}")
                return item["md5"], res, None
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="ignore")[:200]
                except Exception:
                    pass
                last_err = f"HTTP {e.code}: {err_body}"
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(min(2.0 ** (attempt + 1), 20.0))
                    continue
                break
            except Exception as e:
                last_err = str(e)
                time.sleep(min(2.0 ** attempt, 10.0))
        return item["md5"], None, last_err

    if pending:
        t0 = time.perf_counter()
        done_cnt = 0
        err_cnt = 0
        with cache_path.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
                futs = {ex.submit(_infer_one, it): it for it in pending}
                for fut in as_completed(futs):
                    md5, res, err = fut.result()
                    done_cnt += 1
                    if res is not None:
                        cached[md5] = res
                        fout.write(
                            json.dumps(
                                {
                                    "md5": md5,
                                    "provider": provider,
                                    "model": model,
                                    "prompt_version": prompt_version,
                                    "ts": datetime.now(timezone.utc).isoformat(),
                                    "result": res,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        fout.flush()
                    else:
                        err_cnt += 1
                        print(f"  ⚠️ 推論失敗 ({futs[fut]['file_name']}): {err}")

                    if progress_every and (done_cnt % progress_every == 0 or done_cnt == len(pending)):
                        elapsed = time.perf_counter() - t0
                        rate = done_cnt / max(elapsed, 1e-6)
                        eta = (len(pending) - done_cnt) / max(rate, 1e-6)
                        print(
                            f"  VLM 進捗: {done_cnt}/{len(pending)} 枚 "
                            f"({elapsed:.1f}s 経過, 残り約 {eta:.0f}s | エラー: {err_cnt})"
                        )

    rows = []
    for it in work_items:
        res = cached.get(it["md5"])
        if res is None:
            rows.append(
                {
                    **it,
                    "pass_all": False,
                    "pass_core": False,
                    "armband_ok": False,
                    "braid_ok": False,
                    "pouch_ok": False,
                    "ng_reasons": "api_error",
                    "armband_left": "error",
                    "armband_right": "error",
                    "braid_right": "error",
                    "braid_right_red_tie": "error",
                    "braid_left": "error",
                    "pouch_left": "error",
                    "pouch_right": "error",
                    "pouch_count": -1,
                    "braid_location_desc": "",
                    "notes": "",
                }
            )
            continue

        judge = evaluate_vlm_golden_rules(
            vlm_result=res,
            require_pouch=require_pouch,
            allow_occluded_left_arm=allow_occluded_left_arm,
            allow_occluded_right_braid=allow_occluded_right_braid,
        )
        rows.append(
            {
                **it,
                **judge,
                "armband_left": res.get("armband_left", ""),
                "armband_right": res.get("armband_right", ""),
                "braid_right": res.get("braid_right", ""),
                "braid_right_red_tie": res.get("braid_right_red_tie", ""),
                "braid_left": res.get("braid_left", ""),
                "pouch_left": res.get("pouch_left", ""),
                "pouch_right": res.get("pouch_right", ""),
                "pouch_count": int(res.get("pouch_count", 0) or 0),
                "braid_location_desc": str(res.get("braid_location_desc", "")),
                "notes": str(res.get("notes", "")),
            }
        )

    audit_df = pd.DataFrame(rows)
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


def export_vlm_accessory_review_html(
    audit_df: pd.DataFrame,
    output_html: str,
    title: str = "VLM Accessory Consistency Audit",
    max_items: int = 350,
    thumb_max_width: int = 340,
    jpeg_quality: int = 80,
) -> str:
    """
    VLM 判定結果を PASS / NG / 項目別理由で絞り込みながら
    元画像＋VLM の状態判定＋日本語メモを目視確認できる自己完結型 HTML を生成する。
    """
    work = audit_df.sort_values(
        ["pass_all", "orientation", "file_name"], ascending=[False, True, True]
    ).head(max_items)
    cards = []
    for idx, r in enumerate(work.itertuples(index=False)):
        b64 = ""
        try:
            b64 = "data:image/jpeg;base64," + _encode_image_jpeg_b64(
                str(r.file_path), max_side=thumb_max_width, quality=jpeg_quality
            )
        except Exception:
            pass
        braid_desc = str(getattr(r, "braid_location_desc", "") or "").strip()
        notes_text = str(r.notes or "").strip()
        combined_notes = f"[三つ編み位置] {braid_desc} / {notes_text}" if braid_desc else notes_text
        red_tie = str(getattr(r, "braid_right_red_tie", "") or "")
        tie_str = f", tie={red_tie}" if red_tie else ""
        p_arm_val = getattr(r, "p_armband_ok", None)
        p_braid_val = getattr(r, "p_braid_ok", None)
        raw_arm_status = str(getattr(r, "armband_status", "") or "").strip().lower()
        if raw_arm_status in ("ok", "hidden", "ng"):
            init_arm_status = raw_arm_status
        else:
            init_arm_ok = (
                (float(p_arm_val) >= 0.5)
                if (p_arm_val is not None and p_arm_val == p_arm_val)
                else bool(getattr(r, "armband_ok", False))
            )
            arm_l_raw = str(getattr(r, "armband_left", "") or "").strip().lower()
            if not init_arm_ok:
                init_arm_status = "ng"
            elif arm_l_raw == "occluded":
                init_arm_status = "hidden"
            else:
                init_arm_status = "ok"
        init_braid_ok = (
            (float(p_braid_val) >= 0.5)
            if (p_braid_val is not None and p_braid_val == p_braid_val)
            else bool(getattr(r, "braid_ok", False))
        )
        cards.append(
            {
                "id": idx,
                "file_name": str(r.file_name),
                "file_path": str(r.file_path),
                "leaf": str(r.leaf_path),
                "ori": str(r.orientation),
                "arm_status": init_arm_status,
                "arm_ok": init_arm_status != "ng",
                "braid_ok": init_braid_ok,
                "pass_all": bool(r.pass_all),
                "pass_core": bool(r.pass_core),
                "reasons": str(r.ng_reasons or ""),
                "states": (
                    f"Arm(L={r.armband_left}, R={r.armband_right}) | "
                    f"Braid(R={r.braid_right}{tie_str}, L={r.braid_left}) | "
                    f"Pouch(L={r.pouch_left}, R={r.pouch_right}, n={r.pouch_count})"
                ),
                "notes": combined_notes,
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
  :root {{ --bg:#12141a; --card:#1b1f29; --fg:#e8ecf2; --muted:#9aa5b5; --ok:#4cd97b; --ng:#ff6b6b; --cyan:#58a6ff; --amber:#f0b429; --purple:#a371f7; --border:#2b3242; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:var(--bg); color:var(--fg); }}
  header {{ position:sticky; top:0; z-index:20; background:#161922ee; border-bottom:1px solid var(--border); padding:10px 16px; display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
  header h1 {{ font-size:15px; margin:0 6px 0 0; }}
  select, input, button {{ background:#0f1117; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:5px 9px; font-size:12.5px; }}
  button {{ cursor:pointer; font-weight:600; }}
  button.dl {{ background:#1f6feb; border-color:#388bfd; color:#fff; }}
  button.dl:hover {{ background:#388bfd; }}
  button.dl2 {{ background:#238636; border-color:#2ea043; color:#fff; }}
  button.dl2:hover {{ background:#2ea043; }}
  .stats {{ width:100%; font-size:12px; color:var(--muted); margin-top:2px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(280px, 1fr)); gap:14px; padding:16px; }}
  .card {{ background:var(--card); border:2px solid var(--border); border-radius:10px; overflow:hidden; display:flex; flex-direction:column; }}
  .card.b-both_ok {{ border-color:#2ea043aa; }}
  .card.b-hidden_arm_ok {{ border-color:#a371f7aa; }}
  .card.b-fix_braid_only {{ border-color:#58a6ffaa; }}
  .card.b-fix_armband_only {{ border-color:#f0b429aa; }}
  .card.changed {{ box-shadow:0 0 0 2px #f2cc60cc; }}
  .thumb {{ position:relative; aspect-ratio:3/4; background:#0b0d12; cursor:zoom-in; }}
  .thumb img {{ width:100%; height:100%; object-fit:contain; }}
  .badge {{ position:absolute; top:8px; left:8px; padding:2px 7px; border-radius:4px; font-size:11px; font-weight:700; }}
  .badge.both_ok {{ background:var(--ok); color:#061a0e; }}
  .badge.hidden_arm_ok {{ background:var(--purple); color:#120726; }}
  .badge.fix_braid_only {{ background:var(--cyan); color:#051324; }}
  .badge.fix_armband_only {{ background:var(--amber); color:#1f1300; }}
  .badge.both_ng {{ background:var(--ng); color:#1a0a0a; }}
  .meta {{ padding:10px; font-size:11.5px; line-height:1.45; color:var(--muted); word-break:break-all; flex:1; }}
  .meta b {{ color:var(--fg); }}
  .actions {{ padding:8px 10px; border-top:1px solid var(--border); display:flex; flex-direction:column; gap:6px; }}
  .action-row {{ display:flex; align-items:center; gap:5px; }}
  .action-lbl {{ width:48px; font-size:11.5px; color:var(--muted); font-weight:600; flex-shrink:0; }}
  .action-row button {{ flex:1; padding:5px 4px; font-size:11.5px; }}
  .action-row button.keep-on {{ background:#238636; border-color:#2ea043; color:#fff; }}
  .action-row button.hid-on {{ background:#6e40c9; border-color:#8957e5; color:#fff; }}
  .action-row button.drop-on {{ background:#da3633; border-color:#f85149; color:#fff; }}
  .modal {{ position:fixed; inset:0; background:#000000dd; display:none; align-items:center; justify-content:center; z-index:50; }}
  .modal.open {{ display:flex; }}
  .modal img {{ max-width:90vw; max-height:86vh; object-fit:contain; }}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <select id="oriF"><option value="all">向き: すべて</option></select>
  <select id="armF">
    <option value="all">腕飾り: すべて</option>
    <option value="ok">腕飾り: OK のみ（視認）</option>
    <option value="hidden">腕飾り: 隠れ/枠外 のみ</option>
    <option value="acceptable">腕飾り: OK + 隠れ（許容）</option>
    <option value="ng">腕飾り: NG のみ</option>
  </select>
  <select id="braidF">
    <option value="all">髪留め: すべて</option>
    <option value="ok">髪留め: OK のみ</option>
    <option value="ng">髪留め: NG のみ</option>
  </select>
  <select id="bucketF">
    <option value="all">バケット: すべて</option>
    <option value="both_ok">両方 OK (腕視認+髪OK)</option>
    <option value="hidden_arm_ok">腕隠れ + 髪OK</option>
    <option value="fix_braid_only">髪留めのみ補修</option>
    <option value="fix_armband_only">腕飾りのみ補修</option>
    <option value="both_ng">両方 NG</option>
    <option value="changed">手動変更ありのみ</option>
  </select>
  <input id="qBox" type="text" placeholder="ファイル名/理由/メモで検索" size="22" />
  <button class="dl" id="dlAllBtn">📥 全件確定 CSV</button>
  <button class="dl2" id="dlPassBtn">📥 許容 PASS のみ CSV</button>
  <div class="stats" id="st"></div>
</header>
<main class="grid" id="grid"></main>
<div class="modal" id="modal"><img id="mImg" src="" /></div>
<script>
const DATA = {data_json};
const ARM_ST = new Map(DATA.map(d => [d.id, d.arm_status || (d.arm_ok ? "ok" : "ng")]));
const BRAID_OK = new Map(DATA.map(d => [d.id, !!d.braid_ok]));

const grid = document.getElementById("grid");
const oriF = document.getElementById("oriF");
const armF = document.getElementById("armF");
const braidF = document.getElementById("braidF");
const bucketF = document.getElementById("bucketF");
const qBox = document.getElementById("qBox");
const st = document.getElementById("st");
const modal = document.getElementById("modal");
const mImg = document.getElementById("mImg");
const dlAllBtn = document.getElementById("dlAllBtn");
const dlPassBtn = document.getElementById("dlPassBtn");

for (const ori of [...new Set(DATA.map(d => d.ori))].sort()) {{
  const opt = document.createElement("option");
  opt.value = ori;
  opt.textContent = `向き: ${{ori}}`;
  oriF.appendChild(opt);
}}

function getBucket(armSt, bOk) {{
  if (armSt === "ok" && bOk) return "both_ok";
  if (armSt === "hidden" && bOk) return "hidden_arm_ok";
  if (armSt !== "ng" && !bOk) return "fix_braid_only";
  if (armSt === "ng" && bOk) return "fix_armband_only";
  return "both_ng";
}}

const BUCKET_LABEL = {{
  both_ok: "両方 OK",
  hidden_arm_ok: "腕隠れ+髪OK",
  fix_braid_only: "髪留め補修",
  fix_armband_only: "腕飾り補修",
  both_ng: "両方 NG",
}};

function updateStats(shownCount) {{
  const c = {{ both_ok: 0, hidden_arm_ok: 0, fix_braid_only: 0, fix_armband_only: 0, both_ng: 0 }};
  let armOk = 0, armHid = 0, braidOk = 0, changed = 0;
  for (const d of DATA) {{
    const a = ARM_ST.get(d.id);
    const b = BRAID_OK.get(d.id);
    if (a === "ok") armOk++;
    if (a === "hidden") armHid++;
    if (b) braidOk++;
    if (a !== d.arm_status || b !== !!d.braid_ok) changed++;
    c[getBucket(a, b)]++;
  }}
  st.textContent =
    `表示: ${{shownCount}} / ${{DATA.length}} 枚 | ` +
    `腕(OK:${{armOk}}, 隠れ:${{armHid}}) / 髪OK:${{braidOk}} | ` +
    `両方OK:${{c.both_ok}} / 腕隠れ+髪OK:${{c.hidden_arm_ok}} / 髪補修:${{c.fix_braid_only}} / 腕補修:${{c.fix_armband_only}} / 両方NG:${{c.both_ng}}` +
    (changed ? ` | 手動変更: ${{changed}} 件` : "");
}}

function render() {{
  const ofv = oriF.value;
  const afv = armF.value;
  const bfv = braidF.value;
  const kfv = bucketF.value;
  const q = qBox.value.trim().toLowerCase();
  const list = DATA.filter(d => {{
    const a = ARM_ST.get(d.id);
    const b = BRAID_OK.get(d.id);
    const bk = getBucket(a, b);
    const chg = (a !== d.arm_status) || (b !== !!d.braid_ok);
    if (ofv !== "all" && d.ori !== ofv) return false;
    if (afv === "ok" && a !== "ok") return false;
    if (afv === "hidden" && a !== "hidden") return false;
    if (afv === "acceptable" && a === "ng") return false;
    if (afv === "ng" && a !== "ng") return false;
    if (bfv === "ok" && !b) return false;
    if (bfv === "ng" && b) return false;
    if (kfv === "changed" && !chg) return false;
    if (kfv !== "all" && kfv !== "changed" && bk !== kfv) return false;
    if (q && !`${{d.file_name}} ${{d.leaf}} ${{d.ori}} ${{d.reasons}} ${{d.notes}}`.toLowerCase().includes(q)) return false;
    return true;
  }});
  updateStats(list.length);
  grid.innerHTML = "";
  for (const d of list) {{
    const a = ARM_ST.get(d.id);
    const b = BRAID_OK.get(d.id);
    const bk = getBucket(a, b);
    const chg = (a !== d.arm_status) || (b !== !!d.braid_ok);
    const card = document.createElement("div");
    card.className = `card b-${{bk}} ${{chg ? "changed" : ""}}`;
    card.innerHTML = `
      <div class="thumb">
        <img src="${{d.img}}" loading="lazy" />
        <span class="badge ${{bk}}">${{BUCKET_LABEL[bk]}}</span>
      </div>
      <div class="meta">
        <b>${{d.file_name}}</b><br/>
        ${{d.leaf}}<br/>
        ${{d.states}}<br/>
        ${{d.notes ? `<span style="color:#cfe2ff">${{d.notes}}</span><br/>` : ""}}
        ${{d.reasons ? `<span style="color:#ff8a8a">${{d.reasons}}</span>` : ""}}
      </div>
      <div class="actions">
        <div class="action-row">
          <span class="action-lbl">腕飾り</span>
          <button class="arm-ok ${{a === "ok" ? "keep-on" : ""}}">✅ OK</button>
          <button class="arm-hid ${{a === "hidden" ? "hid-on" : ""}}">🫥 隠れ</button>
          <button class="arm-ng ${{a === "ng" ? "drop-on" : ""}}">❌ NG</button>
        </div>
        <div class="action-row">
          <span class="action-lbl">髪留め</span>
          <button class="br-ok ${{b ? "keep-on" : ""}}">✅ OK</button>
          <button class="br-ng ${{!b ? "drop-on" : ""}}">❌ NG</button>
        </div>
      </div>
    `;
    card.querySelector(".thumb").onclick = () => {{ mImg.src = d.img; modal.classList.add("open"); }};
    card.querySelector(".arm-ok").onclick = () => {{ ARM_ST.set(d.id, "ok"); render(); }};
    card.querySelector(".arm-hid").onclick = () => {{ ARM_ST.set(d.id, "hidden"); render(); }};
    card.querySelector(".arm-ng").onclick = () => {{ ARM_ST.set(d.id, "ng"); render(); }};
    card.querySelector(".br-ok").onclick = () => {{ BRAID_OK.set(d.id, true); render(); }};
    card.querySelector(".br-ng").onclick = () => {{ BRAID_OK.set(d.id, false); render(); }};
    grid.appendChild(card);
  }}
}}

function csvEsc(v) {{
  const s = String(v ?? "");
  return /[",\\n\\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}}

function downloadCsv(rows, filename) {{
  const blob = new Blob(["\\uFEFF" + rows.join("\\r\\n")], {{ type: "text/csv;charset=utf-8;" }});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}}

dlAllBtn.onclick = () => {{
  const header = [
    "file_name", "file_path", "leaf_path", "orientation",
    "pred_armband_status", "pred_braid_ok",
    "armband_status", "armband_ok", "braid_ok", "pass_core", "confirmed_bucket", "changed"
  ];
  const lines = [header.join(",")];
  for (const d of DATA) {{
    const a = ARM_ST.get(d.id);
    const b = BRAID_OK.get(d.id);
    const armAcceptable = (a !== "ng");
    const bk = getBucket(a, b);
    const chg = (a !== d.arm_status) || (b !== !!d.braid_ok);
    lines.push([d.file_name, d.file_path, d.leaf, d.ori, d.arm_status, d.braid_ok, a, armAcceptable, b, (armAcceptable && b), bk, chg].map(csvEsc).join(","));
  }}
  downloadCsv(lines, "confirmed_accessory_labels.csv");
}};

dlPassBtn.onclick = () => {{
  const header = ["file_name", "file_path", "leaf_path", "orientation", "armband_status", "armband_ok", "braid_ok", "confirmed_pass"];
  const lines = [header.join(",")];
  for (const d of DATA) {{
    const a = ARM_ST.get(d.id);
    const b = BRAID_OK.get(d.id);
    if (!(a !== "ng" && b)) continue;
    lines.push([d.file_name, d.file_path, d.leaf, d.ori, a, true, b, true].map(csvEsc).join(","));
  }}
  downloadCsv(lines, "confirmed_pass.csv");
}};

modal.onclick = () => modal.classList.remove("open");
oriF.onchange = render;
armF.onchange = render;
braidF.onchange = render;
bucketF.onchange = render;
qBox.oninput = render;
render();
</script>
</body>
</html>
"""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_doc, encoding="utf-8")
    print(f"🌐 VLM レビュー HTML を生成しました: {out} ({len(cards)} 枚)")
    return str(out)
