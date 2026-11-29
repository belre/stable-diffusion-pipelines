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
VLM_PROMPT_VERSION = "v4"

# 事実抽出のみを VLM に依頼し、合否ルールは後段の Python で決定論的に行う
MANIOL_ELVISH_VLM_SYSTEM_PROMPT = """あなたはアニメキャラクター「maniol-elvish」の服装・小物一貫性を厳密に検査する画像監査員です。
与えられた画像（および任意で提示される基準画像）を見て、**キャラクター自身から見た左右（3D 解剖学的左右）** で以下の 3 アイテムの状態を正確に JSON で返してください。

### 重要: 左右の定義（「体」と「頭（顔）」の向きを分けて判断すること！）

#### A. 体（腕飾り・腰ポーチ）の左右
- **正面〜右斜め前（front / three_quarter_right）**:
  - キャラの**左腕・左腰** ＝ 画面の**右側** / キャラの**右腕・右腰** ＝ 画面の**左側**。
- **真右向き（side_right）**:
  - カメラ手前に見えている腕・腰 ＝ キャラの**右腕・右腰**。左腕・左腰は体幹の奥に隠れる（`occluded`）ことが多い。
- **背面・右振り返り（back / looking_back_right）**:
  - 体は後ろ向きなので、キャラの**左腕・左腰** ＝ 画面の**左側**、キャラの**右腕・右腰** ＝ 画面の**右側**。
  - **注意**: 後ろ姿・振り返りで画面左側の緑の袖の下から**左腕の上腕の肌が少しでも見えている場合**、腕飾りが無ければ `"occluded"` ではなく必ず `"absent"` としてください（上腕が体幹やフレーム外に完全に隠れて一切見えない場合のみ `"occluded"`）。

#### B. 頭・顔（サイド三つ編み & 赤い髪留め）の左右 — 最重要（誤認厳禁！）
- **顔（目・鼻・口）が見えている構図はすべて共通（正面・斜め・横顔 `side_right`・振り返り `looking_back_right` すべて！）**:
  - 振り返り（`looking_back_right`）では体は後ろ向きでも、**頭は回転してカメラ側（正面〜右横向き）を向いています**。
  - したがって、**顔が見えているときは常に**：
    - `braid_right`（キャラ自身の**右頬側**）＝ **画面左側**、または横顔でカメラ手前に見えている**右耳のすぐ前〜手前の頬**にある三つ編み。手前の耳・画面左側の頬に無ければ `"absent"`。
    - `braid_left`（キャラ自身の**左頬側・反対側**）＝ **画面右側**、または**顔の奥側（顎の下・喉の前・右肩寄り）**から垂れている三つ編み。横顔や右振り返りで画面右側（顎の下・右肩の上）に三つ編みが見える場合は、必ず `braid_left = "present"`（手前の耳側に無ければ `braid_right = "absent"`）としてください。
- **完全な後ろ頭（目も顔も一切見えない純粋な `back`）のみ**:
  - キャラの右頬（`braid_right`）＝ 画面の右側、キャラの左頬（`braid_left`）＝ 画面の左側。
- **赤い髪留めの厳密チェック（超重要！）**:
  - 耳の上〜横に「編み込み・三つ編み本体だけ」描かれていて**赤い髪留め（赤い帯・赤い紐・赤いリボン）が欠落している失敗画像が多発**します。
  - **必ず三つ編み本体 (`braid_right`) と赤い髪留め (`braid_right_red_tie`) を別々に判定してください。**
  - **エルフ耳の内側の赤み・ピンク色や影を「赤い髪留め」と絶対に混同しないでください。** 三つ編みの毛束に巻かれた赤い帯・紐・リボンがはっきり視認できる場合のみ `braid_right_red_tie = "present"`、編み込みだけで赤い留め具が見えない場合は必ず `"absent"` としてください。

### 検査対象アイテム（3 点）
1. **腕飾り (armband)**: 緑の半袖のすぐ下の上腕に巻かれた「濃い茶色＋白いギザギザ模様のバンド」
   - `armband_left`: キャラ自身の**左腕**の状態 (`"present"` / `"absent"` / `"occluded"`)
   - `armband_right`: キャラ自身の**右腕**の状態 (`"present"` / `"absent"` / `"occluded"`)
2. **サイド三つ編み (braid) & 赤い髪留め (red_tie)**: 頬〜首横に垂れている「赤い留め具（帯）付きの細い三つ編み」
   - `braid_location_desc`: まず最初に、①三つ編みが画面左側（手前の耳のすぐ前）か画面右側（顔の奥側・顎の下/右肩側）か、②その三つ編みの毛束に「赤い留め具（赤い帯・紐）」が実際に付いているか（耳の赤みと区別して）を 1〜2 文で事実記述してください。
   - `braid_right`: キャラ自身の**右頬側**の三つ編み本体の状態 (`"present"` / `"absent"` / `"occluded"`)
   - `braid_right_red_tie`: キャラ自身の**右頬側三つ編みに付いている赤い髪留め（赤い帯・紐）**の状態 (`"present"` / `"absent"` / `"occluded"`)
   - `braid_left`: キャラ自身の**左頬側**の三つ編みの状態 (`"present"` / `"absent"` / `"occluded"`)
3. **腰ポーチ (pouch)**: 茶色のベルトに付いている「茶色の革ポーチ」
   - `pouch_left`: キャラ自身の**左腰**の状態 (`"present"` / `"absent"` / `"occluded"`)
   - `pouch_right`: キャラ自身の**右腰**の状態 (`"present"` / `"absent"` / `"occluded"`)
   - `pouch_count`: 画像内に見える革ポーチの合計個数 (整数: 0, 1, 2, ...)

### 状態の定義
- `"present"`: 該当部位にそのアイテムがはっきり確認できる
- `"absent"`: 該当部位（上腕・頬・腰・三つ編み先端）が画面内に少しでも見えており、そのアイテムが付いていないことが確認できる
- `"occluded"`: 該当部位が体の裏・髪・フレーム外に完全に隠れていて確認できない

必ず指定の JSON スキーマのみを出力してください。"""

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
                    "【基準画像 (ゴールデン正解例)】"
                    "左腕のみに腕飾り、キャラ右頬側に赤い留め具付き三つ編み、左腰のみにポーチがあります。"
                )
            }
        )
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": ref_b64}})
        parts.append({"text": "【検査対象画像】この画像の 3 アイテム状態を JSON で判定してください。"})
    else:
        parts.append({"text": "この検査対象画像の 3 アイテム状態を JSON で判定してください。"})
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
                "text": "【基準画像】左腕のみに腕飾り、キャラ右頬側に赤い留め具付き三つ編み、左腰のみにポーチがあります。",
            }
        )
        user_content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{ref_b64}"}}
        )
    user_content.append(
        {
            "type": "text",
            "text": (
                "【検査対象画像】以下のキーのみを含む JSON オブジェクトのみで回答してください（マークダウンや前置き不要）:\n"
                '{"braid_location_desc":"三つ編み位置と赤い髪留めの有無の事実記述",'
                '"armband_left":"present|absent|occluded","armband_right":"present|absent|occluded",'
                '"braid_right":"present|absent|occluded","braid_right_red_tie":"present|absent|occluded",'
                '"braid_left":"present|absent|occluded",'
                '"pouch_left":"present|absent|occluded","pouch_right":"present|absent|occluded",'
                '"pouch_count":0,"notes":"簡潔な日本語コメント"}'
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
        cards.append(
            {
                "id": idx,
                "file_name": str(r.file_name),
                "leaf": str(r.leaf_path),
                "ori": str(r.orientation),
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
  :root {{ --bg:#12141a; --card:#1b1f29; --fg:#e8ecf2; --muted:#9aa5b5; --ok:#4cd97b; --ng:#ff6b6b; --border:#2b3242; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:var(--bg); color:var(--fg); }}
  header {{ position:sticky; top:0; z-index:20; background:#161922ee; border-bottom:1px solid var(--border); padding:12px 18px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; }}
  header h1 {{ font-size:16px; margin:0; }}
  select, input {{ background:#0f1117; color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 10px; font-size:13px; }}
  .stats {{ margin-left:auto; font-size:12px; color:var(--muted); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(270px, 1fr)); gap:14px; padding:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; }}
  .thumb {{ position:relative; aspect-ratio:3/4; background:#0b0d12; cursor:zoom-in; }}
  .thumb img {{ width:100%; height:100%; object-fit:contain; }}
  .badge {{ position:absolute; top:8px; left:8px; padding:2px 7px; border-radius:4px; font-size:11px; font-weight:700; }}
  .badge.ok {{ background:var(--ok); color:#061a0e; }}
  .badge.ng {{ background:var(--ng); color:#1a0a0a; }}
  .meta {{ padding:10px; font-size:11.5px; line-height:1.45; color:var(--muted); word-break:break-all; }}
  .meta b {{ color:var(--fg); }}
  .modal {{ position:fixed; inset:0; background:#000000dd; display:none; align-items:center; justify-content:center; z-index:50; }}
  .modal.open {{ display:flex; }}
  .modal img {{ max-width:90vw; max-height:86vh; object-fit:contain; }}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <select id="statusF">
    <option value="all">すべて</option>
    <option value="pass_all">PASS のみ</option>
    <option value="ng">NG のみ</option>
  </select>
  <input id="qBox" type="text" placeholder="理由/向き/メモで検索 (例: wrong_right_armband)" size="36" />
  <span class="stats" id="st"></span>
</header>
<main class="grid" id="grid"></main>
<div class="modal" id="modal"><img id="mImg" src="" /></div>
<script>
const DATA = {data_json};
const grid = document.getElementById("grid");
const statusF = document.getElementById("statusF");
const qBox = document.getElementById("qBox");
const st = document.getElementById("st");
const modal = document.getElementById("modal");
const mImg = document.getElementById("mImg");

function render() {{
  const sf = statusF.value;
  const q = qBox.value.trim().toLowerCase();
  const list = DATA.filter(d => {{
    if (sf === "pass_all" && !d.pass_all) return false;
    if (sf === "ng" && d.pass_all) return false;
    if (q && !`${{d.file_name}} ${{d.leaf}} ${{d.ori}} ${{d.reasons}} ${{d.notes}}`.toLowerCase().includes(q)) return false;
    return true;
  }});
  st.textContent = `表示: ${{list.length}} / ${{DATA.length}} 枚`;
  grid.innerHTML = "";
  for (const d of list) {{
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `
      <div class="thumb">
        <img src="${{d.img}}" loading="lazy" />
        <span class="badge ${{d.pass_all ? "ok" : "ng"}}">${{d.pass_all ? "PASS" : "NG"}}</span>
      </div>
      <div class="meta">
        <b>${{d.file_name}}</b><br/>
        ${{d.leaf}}<br/>
        ${{d.states}}<br/>
        ${{d.notes ? `<span style="color:#cfe2ff">${{d.notes}}</span><br/>` : ""}}
        ${{d.reasons ? `<span style="color:#ff8a8a">${{d.reasons}}</span>` : ""}}
      </div>
    `;
    card.querySelector(".thumb").onclick = () => {{ mImg.src = d.img; modal.classList.add("open"); }};
    grid.appendChild(card);
  }}
}}
modal.onclick = () => modal.classList.remove("open");
statusF.onchange = render;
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
