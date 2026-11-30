# maniol-elvish 非対称小物一貫性チェック・蒸留プロトタイプ 実施メモ（2026-11-29）

シーン分類済みデータセット（`maniol-elvish` 3,200 枚 → シーン分類確定 2,656 枚のうち、破綻が多い `*_right` 系 573 枚: `side_right` 128 枚 / `three_quarter_right` 212 枚 / `looking_back_right` 233 枚）を対象に、非対称小物の自動合格判定と軽量エンコーダ蒸留を検証した記録。

---

## 1. ゴールデン仕様（キャラ自身の 3D 解剖学的左右）

| アイテム | 正解仕様 | NG 例 | 当面の扱い |
|---|---|---|---|
| **① 腕飾り (`armband`)** | キャラ自身の **左腕のみ**（緑の半袖下の濃い茶＋白ギザギザ） | 右腕に装着 (`wrong_right_armband`) / 左腕欠落 (`missing_left_armband`) | **必須** |
| **② サイド三つ編み (`braid` + `red_tie`)** | キャラ自身の **右頬側のみ**（赤い留め具付き） | 左頬側に出現 (`wrong_left_braid`) / 赤い留め具欠落 (`missing_red_tie`) | **必須** |
| **③ 片側腰ポーチ (`pouch`)** | キャラ自身の **左腰のみ**（1 個のみ） | 右腰装着 / 両腰 2 個 | 当面オプション（`require_pouch=False`、抽出自体は実施） |

---

## 2. アプローチ検証の変遷

### Phase A: ポーズキーポイント ROI 切り出し＋局所 2 値分類器（棄却）
- 実装: `common/accessory_inspector.py` + `accessory-right-audit-001.ipynb`
- 手動ラベリング 74 枚での 5-fold CV:
  - `armband`: `acc=0.9595, F1=0.9189, AP=0.9685`
  - `braid`: `acc=0.7838, F1=0.5789, AP=0.5003`（実用不可）
- 課題: 腕・頬がフレーム端や斜め構図になるとボーン基準 ROI がズレてしまい、`looking_back_right` の正常画像でも低スコアが出るなど脆かったため、VLM API 方式へピボット。

### Phase B: VLM API による事実抽出＋Python 決定論ルール判定（実用確認済み）
- 実装: `common/vlm_accessory_inspector.py` + `accessory-vlm-audit-001.ipynb`
- 設計ポイント:
  - **事実抽出と合否判定の分離**: VLM には各部位の `present / absent / occluded` と `pouch_count` のみ出力させ、ルール変更（`require_pouch` 切替等）は追加課金ゼロで Python 側再集計。
  - **JSONL インクリメンタルキャッシュ (`md5` + `prompt_version`)**: 途中中断や再実行での二重課金を防止。
  - **HTML 目視確定 UI**: 各カードに `✅ 採用 / ❌ 除外` トグルと `confirmed_pass.csv` 保存機能を追加し、残る数 % の超難問だけ 1 クリック除外できる構成にした。

#### プロンプト改善の経緯（`v1` → `v5_en`）
| バージョン | 改善内容 | 効果 |
|---|---|---|
| `v1` | 日本語初期版 | 腕飾り・ポーチは高精度だが、`side_right` 横顔の顎下三つ編みを `braid_right` と誤認 |
| `v2` | 横顔の耳・顎下ルール明記＋`braid_location_desc` 先行出力 | 横顔の誤認は改善したが、`looking_back_right`（体は後ろ向き・頭は振り返り）の左右定義を逆に書いてしまい誤通過 |
| `v3` | 「体」と「頭（顔）」の左右定義を分離＋振り返り左腕 `absent` 厳格化 | 振り返りの論理矛盾を解消（ただし `gemini-3.8-flash` は横顔の生え際幻覚が残存） |
| `v4` | **`braid_right`（三つ編み本体）と `braid_right_red_tie`（赤い髪留め）を分離**＋エルフ耳内側の赤みとの混同禁止 | 「編み込みだけあって赤留め具が無い」失敗（`01525_`, `01547_`）を的確に検知可能に |
| `v5_en` | **プロンプト全文を英語化** | 空間前置詞（`viewer's left` vs `anatomical right`, `near visible ear` vs `far cheek underneath chin`）の精度向上 |

#### モデル比較メモ
- **`gemini-3.8-flash`**: コスパは良いが（500 枚体感約 300 円）、横顔の顎下三つ編みを「手前の耳から伸びている」と視覚的に誤認するケースが残った。
- **Tencent TokenHub `hy4`**（`https://tokenhub-intl.tencentcloudmaas.com/v1`, OpenAI 互換）: 3D 左右・木箱や肩紐の除外推論は非常に優秀。ただし `REASONING_EFFORT="medium"` + `MAX_TOKENS=8192` だと `reasoning_content` でトークンを使い切って空レスポンスになるケースあり（`low` + `16384` が安全）。無料枠上限があるため継続運用枠としては注意。
- **`gemini-pro-latest` + `v5_en`**: 精度最良。前屈み横顔の超難問（`01315_`）を除き、赤留め具欠落・反対側三つ編み・腕飾りを高精度に判別。コストは高めなので全件直投げではなく一次フィルタ／カスケード戦略が必要。

---

## 3. `gemini-pro-latest` 75 枚監査の実測結果

対象: `vlm_accessory_audit-70-gemini-pro-latest.csv`（各向き 25 枚 × 3 = 75 枚、`v5_en`）

| 向き | 枚数 | PASS（腕飾り+三つ編み） | PASS 率 | 腕飾り OK | 三つ編み OK | ポーチ OK | 3 点すべて OK |
|---|---:|---:|---:|---:|---:|---:|---:|
| `looking_back_right` | 25 | **0** | **0.0%** | 4.0% | 12.0% | 36.0% | 0 |
| `side_right` | 25 | **5** | **20.0%** | 68.0% | 36.0% | 60.0% | 4 |
| `three_quarter_right` | 25 | **15** | **60.0%** | 76.0% | 80.0% | 36.0% | 7 |
| **合計** | **75** | **20** | **26.7%** | **49.3%** | **42.7%** | **44.0%** | **11** |

- **NG 理由内訳（重複あり）**: `missing_red_tie` (42), `wrong_left_braid` (34), `missing_left_armband` (26), `missing_right_braid` (25), `wrong_right_armband` (16)。
- **LoRA 改善への示唆**:
  - `three_quarter_right` は 60% 合格（212 枚中 120 枚前後回収できる見込み）。
  - `side_right` は 20% 合格（128 枚中 20〜25 枚前後）。
  - **`looking_back_right` は 0%（腕飾り OK 4%・三つ編み OK 12%）でほぼ全滅**。次世代 LoRA 向けの追加生成・Inpaint 補強の最優先ターゲット。

---

## 4. 軽量画像エンコーダ蒸留プロトタイプ（PoC）の結果と課題

- 実装: `common/distilled_accessory_classifier.py` + `accessory-distill-001.ipynb`
- 特徴量: ポーズ ROI 切り出し無しで、**DINOv2 全体画像空間特徴 (`cls/lr_diff/tb_diff`) ＋ 上半身ズーム（上 55% × 中央 85%）空間特徴 ＋ 向き One-Hot**。

### 75 枚での 5-fold CV 結果
| ヘッド | クラス数 | `best_c` | `cv_acc` | `cv_macro_f1` | `cv_ap` |
|---|---:|---:|---:|---:|---:|
| `armband_left` | 3 | 0.1 | 0.7067 | 0.7006 | - |
| `armband_right` | 3 | 10.0 | 0.7200 | 0.6783 | - |
| `braid_right` | 2 | 1.0 | 0.7067 | 0.6908 | **0.8481** |
| `braid_right_red_tie` | 2 | 1.0 | 0.7333 | 0.7251 | **0.7695** |
| `braid_left` | 3 | 0.1 | 0.6667 | 0.6646 | - |
| `pouch_left` | 3 | 10.0 | 0.7733 | 0.7428 | - |
| `pouch_right` | 3 | 10.0 | **0.8133** | **0.7961** | - |
| `pass_core (direct)` | 2 | 0.1 | **0.8000** | **0.7619** | 0.6826 |
| `pass_core (rule-composed)` | 2 | - | 0.7867 | 0.7427 | - |

- ポーズ ROI 方式（`braid` AP = `0.5003`）から **`braid_right` AP = `0.8481`** へ大幅改善し、マルチスケール空間特徴の有効性を確認。

### 全 573 枚推論（`distilled_predictions.csv`）で発見した課題
- `ESCALATE_LOW=0.40, ESCALATE_HIGH=0.65` での振り分け:
  - `looking_back_right` (233): `auto_ng=233`, `p_pass_core` 中央値 `0.291`（最大 `0.382`）
  - `side_right` (128): `escalate_vlm=108`, `auto_ng=20`, `rule_pass=32`, 中央値 `0.435`（最大 `0.525`）
  - `three_quarter_right` (212): `auto_pass=56`, `escalate_vlm=156`, `rule_pass=194`, 中央値 `0.626`（最大 `0.687`）
- **重要な発見（ショートカット学習）**:
  - `orientation` の One-Hot（`weight=1.0`）＋強正則化（`C=0.1`）により、`pass_core (direct)` のスコアが「向きごとの基本合格率（0% / 20% / 60%）」に強く引っ張られていた。
  - 次回は **`orientation_weight = 0.0`（純粋な画像特徴のみ）** にした上で、**各向き内部（`side_right` 内 / `three_quarter_right` 内）での AP / AUC** を計測し直す必要がある。

---

## 5. 規約・運用上の整理 & 次回アクション

### 利用規約面の整理
- 商用プロプライエタリ API（Gemini / OpenAI / Anthropic）の生出力をそのまま大規模蒸留に使うのは規約上グレー〜リスクあり。
- 本格運用時は以下のどちらかでクリーンに設計する：
  1. **Human-in-the-Loop**: VLM は目視確認の補助にとどめ、人間が HTML で確定したラベル（`confirmed_pass.csv` 等）を学習データにする。
  2. **オープンウェイト VLM 教師**: Apache 2.0 等の再学習可能なオープンウェイト VLM（`Qwen2.5-VL` / `Qwen3-VL` 等）を教師にする。

### 次回アクション
1. **蒸留モデルの純粋視覚評価**: `orientation_weight = 0.0` での向き内 AP/AUC 計測 ＋ 色・細部属性に強い `SigLIP` 特徴の併用検討。
2. **コスト最適化（VLM 側）**: Gemini Batch API（50% OFF）や `thinkingBudget` 調整、あるいは TokenHub 無料枠／他オープンウェイト VLM の比較。
3. **`maniol-elvish` データ整備**: `three_quarter_right` / `side_right` の合格画像回収と、合格率 0% だった `looking_back_right` のテコ入れ（追加生成 or Inpaint 方針の検討）。

---

## 6. 2026-11-30 追記: 人間確定ラベル 761 枚による再学習（v3）と方式見直し

### 実施内容
- **独立設計＋腕飾り 3 クラス化**:
  - `armband_ok` / `braid_ok` を独立ヘッド化し、`orientation_weight = 0.0`（純粋視覚特徴のみ・向きショートカット禁止）に変更。
  - 腕飾りを **`ok`（視認） / `hidden`（隠れ・枠外） / `ng`** の 3 クラスに分離し、HTML レビュー UI のトグル・フィルタ・CSV 出力も独立対応。
  - DINOv2 特徴を **3 スケール（`full` + `upper` 0〜55% + `mid` 20〜75%）** に拡張。
- **人間確定データセットの構築（規約 100% クリーン）**:
  - `inspection_002` + `inspection001_selected` の目視確定 CSV を統合し、**全 3 向き計 761 枚**（`looking_back_right` 318 / `side_right` 234 / `three_quarter_right` 209）の人間確定ラベル（`confirmed_merged_all.csv`）を作成。

### 761 枚 5-fold CV 結果（`orientation_weight = 0.0`）
| ヘッド | `cv_acc` | `cv_macro_f1` | `cv_ap` | 向き別内訳（`cv_ap`） |
|---|---:|---:|---:|---|
| `armband_status` (3 クラス: ok/hidden/ng) | 0.7438 | 0.7010 | - | - |
| `armband_ok` (2 値) | 0.7661 | 0.7633 | 0.7866 | `3q_r`: 0.8086 / `side_r`: 0.8192 / `lb_r`: **0.4641** |
| `braid_ok` (2 値) | **0.8607** | **0.8580** | **0.9108** | `3q_r`: **0.9765** / `side_r`: 0.7781 / `lb_r`: **0.8177** |
| `pass_core` (`armband_ok & braid_ok`) | 0.8528 | 0.7897 | 0.6578 | 直接予測（`0.8384`）を上回り独立設計の優位を確認 |

### 結論と次の方式方針（パーツ別適材適所）
- **髪飾り (`braid_ok`)**: 頭の横というほぼ定位置＋赤い留め具の色が効くため、現行の **3 スケール DINOv2 空間特徴分類器**（`AP = 0.911`、カスケード `<=0.20/>=0.80` で 66.5% を精度 93.9% で自動処理）をそのまま実戦投入可能。
- **腕飾り (`armband_ok`)**: ポーズ次第で腕の位置が大きく動き、224px 固定クロップでは細いギザギザ模様が潰れるため、**固定クロップ＋線形分類器では天井が見えた**（特に `looking_back_right` AP `0.464`）。
  - 次フェーズでは腕飾りについて **小物検出（Object Detection: `YOLO11n` 等を高解像度 640〜1024px で 50〜100 枚矩形学習 → 検出 bbox と左右上腕の位置関係で左右判定）** へ切り替える方針を検討する。

