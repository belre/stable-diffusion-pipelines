# ローカル生成・監査・補修パイプライン統合 WebUI 要件定義書

- **対象リポジトリ**: `belre/stable-diffusion-pipelines`
- **作成日**: 2026-12-17
- **想定実行環境**: Windows ローカル（RTX 5060 8GB）＋ ローカル ComfyUI（`http://127.0.0.1:8188`）＋ 外部ペイントツール（Photocraft 等）
- **前提**: 本書は `maniol-elvish` での 1 クール運用（監査 → YOLO 学習 → 2 パス Inpaint → 手動修正 → 動画／LoRA 素材収集）で得られた実体験に基づき、次フェーズで別チャットにて開発するローカル WebUI ツールの要件を定義する。

---

## 1. 背景と課題（ipynb 運用で判明したボトルネック）

1 クール完走により技術的成立性（DINOv2＋YOLO＋RTMPose＋Crop&Stitch 2 パス ComfyUI Inpaint）は確認できたが、Jupyter Notebook（`.ipynb`）＋ 静的 HTML 中心の運用では以下のボトルネックが顕在化した。

1. **作業時間の肥大化とデータ迷子（歩留まり低下の主因）**
   - 元画像・Pass 1 消去後・Pass 2 付与後・各種マスク・Round 2 以降・手動修正版が複数フォルダに分散し、「いまどのファイルが最新か」「外部ツールでどの画像を開けばいいか」が分からなくなる。
2. **外部ペイントツール（Photocraft 等）との受け渡しコスト**
   - Inpaint や手直し自体は Photocraft 等で十分可能だが、元画像・Pass 1・各種マスク・カラーヒント等の **複数レイヤーを 1 セットとして開く導線がファイルブラウザ経由しかなく非常に不便**。
3. **静的 HTML（base64 埋め込み）＋ CSV 手動移動の煩雑さ**
   - 選別結果を CSV ダウンロード → `Downloads` から手動配置 → `ROUND = 2` を書き換え → PNG 差し替え後に HTML を再生成、という手作業が反復ループの足枷になっている。
4. **YOLO アノテーション・推論結果確認の分断**
   - 腕飾り YOLO・左髪留め YOLO の BBox 確認、取りこぼし（Active Learning）の追加アノテーション、再学習が別々の HTML／Notebook に分かれている。
5. **大量データに対する検索・履歴追跡の欠如**
   - 数百〜数千枚を裁くうえで、「どの経緯（何回再消去したか、手動修正済みか、YOLO 低信頼度か等）を辿ったデータか」を検索・追跡する手段がない。
6. **ComfyUI Workflow の動的変化への対応**
   - 今後キャラやパーツ（髪飾り・腕飾り・ベルトポーチ等）が増え、ComfyUI ワークフロー自体が動的に変化するため、コードへの直書きでは保守できない。

---

## 2. システム全体像と責務分離（Notebook × ローカル WebUI）

すべてを WebUI 化するのではなく、**探索・大量生成は Notebook、追跡・選別・反復ループはローカル WebUI** に責務分離する。

| 領域 | 担当 | 主な役割 |
|---|---|---|
| **大量画像生成・キャラ固有探索** | **Jupyter Notebook**（既存資産を継続） | キャラ特性を活かしたプロンプト設計、大量バッチ生成（Colab / RunPod / ローカル）、新キャラ向けの前処理・監査ロジックの実験 |
| **データ追跡・監査・反復補修・選別・書き出し** | **ローカル WebUI**（本要件の対象） | 1 アセット＝1 セット統合管理、外部ペイント連携ガイド、反復ループ実行、YOLO 確認／アノテーション、検索・履歴追跡、動的 ComfyUI Workflow 実行、動画／LoRA 素材書き出し |

### 既存 Python コアモジュール（再利用対象）
WebUI のバックエンドは、以下の既存モジュール（`colab/snapshot-inspector/common/`）をそのままエンジンとして呼び出す構成とする：
- 監査・特徴量: `models.py` (`DINOv2Embedder`, `init_wholebody`), `distilled_accessory_classifier.py`, `armband_detector.py` (`run_hybrid_accessory_audit`)
- 髪飾り YOLO & 前処理: `braid_yolo_detector.py`, `braid_inpaint_prep.py`
- ComfyUI API & Crop&Stitch: `braid_comfy_batch.py`

---

## 3. 機能要件

### FR-1: アセット・系譜（Lineage）統合管理 & レイヤーバンドル
- 1 枚の元画像を 1 つの **`asset_id`** として SQLite に登録し、派生する全ファイルを **1 セット（バンドル）** として紐づけ管理する：
  - 元画像 (`orig`)
  - 各種マスク（`erase_mask`, `add_mask`, `manual_mask` 等）
  - ガイド画像（`telea_erase_guided`, `color_hint_guided` 等）
  - 各ステップ・各ラウンド・各シードの生成物（`pass1`, `pass2`, `re_erase_rN`, `re_add_rN`, `manual_edit`）
- 画面上は base64 埋め込みではなく **ローカルサーバーから実ファイルを直接配信**し、ファイル更新や再生成完了と同時にリアルタイムでサムネイル・比較ビューに反映されること。
- 各アセットの「現在の採用リビジョン（`current_rev_id`）」と過去リビジョン履歴をタイムラインで確認・ロールバックできること。

### FR-2: 外部ペイントツール（Photocraft 等）連携ガイド & 自動取り込み
- ファイルブラウザで探す手間をゼロにするため、アセット詳細画面から **「作業セット（レイヤー一式）を開く」** 操作を提供する：
  - 対象アセットに必要なレイヤー（元画像・最新生成物・Pass1・消去マスク・付与マスク等）を分かりやすい命名で **専用ワークスペースフォルダへ 1 クリック展開**（またはフォルダを OS のエクスプローラーで即開く / 外部アプリ起動）。
  - 画面上に **「どの画像をベースにして、どのマスクを使い、どこに保存すればよいか」の操作ガイド** を明示する。
- **自動追跡・取り込み（Watch / Import）**:
  - 外部ツールで編集・保存されたファイル（監視フォルダまたは上書き検知）を自動で新リビジョン（`source = manual_edit`）として DB に取り込み、系譜履歴に記録する。

### FR-3: 抽象化された反復ループロジック（State Machine）
- 以下の機械学習・補修ループを **特定パーツ（髪飾り）に依存しない共通抽象モデル** として実装する：
  ```text
  [生成 / 描画] → [自動評価 (DINOv2 / YOLO / VLM)] → [人間判定 (採用 / 再消去 / 再付与 / 手動編集 / NG)]
        ↑                                                              │
        └────────── [再描画 / 再学習 (Active Learning / ComfyUI)] ←────┘
  ```
- 複数種類のループ（例：`braid_2pass_loop`, `armband_2pass_loop`, `pouch_loop`, `yolo_active_learning_loop`）をパイプライン定義として切り替え可能にする。
- 判定ボタン（`採用 / 再消去 / 再付与 / 手動 / NG`）はクリック／ショートカットキーで **即座に SQLite へ永続化**（CSV ダウンロード＆手動配置を廃止）。
- 「`再消去` のみ一括実行」「`再付与` のみ別シードで一括実行」を WebUI 上のボタンから非同期ジョブとして実行し、進捗バーと完了後の自動リフレッシュを行う。

### FR-4: YOLO 検出結果確認 & Active Learning アノテーション統合
- 腕飾り YOLO・左髪留め YOLO などの **推論 BBox オーバーレイ確認** と **ブラウザ上での BBox 描画／修正（Active Learning）** を WebUI 内に統合する。
- 「未検出（`0箱`）」「低信頼度（`conf < 0.35`）」で絞り込み → その場で BBox を追加保存 → **ワンクリックでデータセット構築＆ YOLO11n 再学習ジョブ起動** → 新モデルへの切り替えまで同一 UI で完結させる。

### FR-5: 検索・フィルタ・追跡履歴ビュー
- 大量データ（数百〜数千枚）を高速に裁くため、以下の複合検索・フィルタを提供する：
  - **基本属性**: プロジェクト／キャラ、向き（`side_right`, `three_quarter_right`, `looking_back_right`）、解像度・構図スケール（遠景／中景／超アップ = `head_scale` 帯）
  - **ステータス**: `pending`, `adopt`, `re_erase`, `re_add`, `manual_needed`, `ng`
  - **追跡履歴フィルタ**: ラウンド数（`round >= 2`）、手動編集の有無（`has_manual_edit`）、Pass 1 実行有無、YOLO 検出数／信頼度範囲、使用した Workflow 名・LoRA 名
  - **フリーワード検索**: `asset_id`、ファイル名、メモ／タグ

### FR-6: 動的 ComfyUI Workflow 管理（プラグイン化）
- ComfyUI の API 形式 JSON ワークフローをコードにハードコードせず、**Workflow テンプレート（JSON）＋ 差し替えパラメータ定義（YAML/JSON）** として複数登録・切り替えできるようにする。
- 差し替えスロット例：
  - 入力画像ノード ID、入力マスクノード ID
  - Checkpoint / LoRA 名・強度
  - Positive / Negative プロンプト
  - `denoise`, `steps`, `cfg`, `seed`
  - 前処理オプション（Crop & Stitch の有無、`work_size`, `context_mult`）
- 実行時に ComfyUI サーバーから最新の利用可能 Checkpoint / LoRA 一覧を自動取得し、UI 上のドロップダウンから選択できること。

### FR-7: 動画キーフレーム／次期 LoRA 学習用データセット書き出し
- 検索・フィルタ条件（例：`status == adopt` ＋既存 `both_ok` / `hidden_arm_ok`）に合致するアセットの最新採用リビジョンを、向き別フォルダ構造＋マニフェスト CSV（系譜・ソース情報付き）としてワンクリック書き出しできること。

---

## 4. データモデル案（SQLite スキーマ概要）

```mermaid
erDiagram
    PROJECTS ||--o{ ASSETS : contains
    ASSETS ||--o{ ASSET_REVISIONS : has
    ASSETS ||--o{ ASSET_LAYERS : has
    ASSETS ||--o{ AUDIT_RESULTS : evaluated_by
    ASSETS ||--o{ YOLO_ANNOTATIONS : labeled_with
    WORKFLOW_TEMPLATES ||--o{ JOBS : executed_by
    JOBS ||--o{ ASSET_REVISIONS : produces
```

- **`projects`**: `id`, `name`（例: `maniol-elvish`）, `root_dir`, `config_json`, `created_at`
- **`assets`**: `id`, `project_id`, `orig_file_name`, `orig_path`, `orientation`, `head_scale`, `status`（`pending`/`adopt`/`re_erase`/`re_add`/`manual_needed`/`ng`）, `current_rev_id`, `round_count`, `tags_json`, `note`, `updated_at`
- **`asset_revisions`**: `id`, `asset_id`, `parent_rev_id`, `stage`（`orig`/`pass1`/`pass2`/`re_erase`/`re_add`/`manual_edit`）, `round_no`, `file_path`, `workflow_id`, `params_json`（`seed`, `denoise`, `lora` 等）, `created_at`
- **`asset_layers`**: `id`, `asset_id`, `layer_type`（`erase_mask`/`add_mask`/`telea_guided`/`color_hint`/`manual_mask`）, `file_path`, `updated_at`
- **`audit_results`**: `id`, `asset_id`, `rev_id`, `model_name`（`dino_braid`/`yolo_armband`/`yolo_left_braid`）, `score`, `label`, `boxes_json`, `created_at`
- **`yolo_annotations`**: `id`, `asset_id`, `task_name`（`armband`/`left_braid`）, `boxes_json`, `verified`, `updated_at`
- **`workflow_templates`**: `id`, `name`, `stage_type`, `api_json_path`, `slot_mapping_json`, `default_params_json`
- **`jobs`**: `id`, `project_id`, `job_type`（`comfy_batch`/`yolo_train`/`audit`）, `workflow_id`, `status`, `progress`, `total`, `log_path`, `created_at`, `finished_at`

---

## 5. 非機能要件・技術スタック方針

- **ローカルファースト & 既存環境保護**:
  - Windows ローカル（RTX 5060 8GB）で単一コマンド（例：`python -m inspector_ui`）で起動できること。
  - 既存の `torch` / `onnxruntime-gpu` / `ultralytics` 環境を上書き・破壊しない軽量依存構成とすること。
- **推奨技術スタック**:
  - **Backend**: Python + **FastAPI** + **SQLite** + バックグラウンドジョブキュー（`concurrent.futures` / `asyncio`）
  - **Frontend**: 軽量 SPA（Vite + React または素の HTML/JS コンポーネント）— 大量サムネイルでも高速描画（仮想スクロール／サムネイルキャッシュ）
- **Notebook との相互運用**:
  - 既存の `confirmed_merged_all.csv` / `braid_inpaint_prep.csv` / `armband_bboxes.json` / `braid_bboxes.json` をそのままインポートして SQLite に取り込めるマイグレーション／インポート機能を持つこと。

---

## 6. 開発フェーズ案

### Phase 1（MVP — 最優先の痛みを解消）
1. SQLite DB ＋ 既存 CSV（`confirmed_merged_all.csv`, `braid_inpaint_prep.csv`, `adopted_*.csv`）の取り込み
2. アセット一覧・検索フィルタ・4 択選別（即 DB 保存）・リビジョン比較ビュー
3. 外部ペイントツール（Photocraft 等）向け **レイヤー 1 セット展開＆監視フォルダ自動取り込み**
4. 動的 ComfyUI Workflow テンプレート登録 ＋ `再消去` / `再付与` 非同期バッチ実行
5. 動画／LoRA 素材フォルダ書き出し

### Phase 2（YOLO & マルチパーツ抽象化）
1. YOLO 推論枠オーバーレイ確認 ＋ ブラウザ BBox アノテーター統合 ＋ Active Learning 再学習ジョブ
2. 反復ループのパーツ抽象化（髪飾りだけでなく **腕飾り `fix_armband_only`**・ベルトポーチへ横展開）

### Phase 3（動画連携・運用高度化）
1. 動画（I2V）出力フレームの抽出＆既存ハイブリッド監査モデルによるフレーム単位検品ビュー
2. プロジェクト横断検索・統計ダッシュボード（向き別歩留まり推移など）
