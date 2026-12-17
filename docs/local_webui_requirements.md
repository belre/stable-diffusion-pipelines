# ローカル生成・監査・補修パイプライン統合 WebUI 要件定義書

- **対象リポジトリ**: `belre/stable-diffusion-pipelines`
- **作成日**: 2026-12-17
- **想定実行環境**: OS 非依存（Windows ローカル / Linux サーバー / RunPod 等のクラウド GPU 環境）＋ ローカルまたはリモート ComfyUI（例: `http://127.0.0.1:8188` / `https://<pod-id>-8188.proxy.runpod.net`）＋ 外部ペイントツール（Photocraft 等）
- **前提**: 本書は `maniol-elvish` での 1 クール運用（監査 → YOLO 学習 → 2 パス Inpaint → 手動修正 → 動画／LoRA 素材収集）で得られた実体験に基づき、統合 WebUI ツール `inspector_ui` の要件を定義する。

---

## 1. 背景と課題（ipynb 運用で判明したボトルネック）

1 クール完走により技術的成立性（DINOv2＋YOLO＋RTMPose＋Crop&Stitch 2 パス ComfyUI Inpaint）は確認できたが、Jupyter Notebook（`.ipynb`）＋ 静的 HTML 中心の運用では以下のボトルネックが顕在化した。

1. **作業時間の肥大化とデータ迷子（歩留まり低下の主因）**
   - 元画像・Pass 1 消去後・Pass 2 付与後・各種マスク・Round 2 以降・手動修正版が複数フォルダに分散し、「いまどのファイルが最新か」「外部ツールでどの画像を開けばいいか」が分からなくなる。
2. **外部ペイントツール（Photocraft 等）との受け渡しコスト**
   - マスクやカラーヒントの手直し自体は Photocraft 等で十分可能だが、元画像・Pass 1・各種マスク・カラーヒント等の **複数レイヤーを 1 セットとして開く導線がファイルブラウザ経由しかなく非常に不便**。
3. **静的 HTML（base64 埋め込み）＋ CSV 手動移動の煩雑さ**
   - 選別結果を CSV ダウンロード → `Downloads` から手動配置 → `ROUND = 2` を書き換え → PNG 差し替え後に HTML を再生成、という手作業が反復ループの足枷になっている。
4. **YOLO アノテーション・推論結果確認の分断**
   - 腕飾り YOLO・左髪留め YOLO の BBox 確認、取りこぼし（Active Learning）の追加アノテーション、再学習が別々の HTML／Notebook に分かれている。
5. **大量データに対する検索・履歴追跡の欠如**
   - 数百〜数千枚を裁くうえで、「どの経緯（何回再消去したか、手動修正済みか、YOLO 低信頼度か等）を辿ったデータか」を検索・追跡する手段がない。
6. **ComfyUI Workflow の動的変化への対応**
   - 今後キャラやパーツ（髪飾り・腕飾り・ベルトポーチ等）が増え、ComfyUI ワークフロー自体が動的に変化するため、コードへの直書きでは保守できない。

---

## 2. システム全体像と責務分離（Notebook × 統合 WebUI）

すべてを WebUI 化するのではなく、**探索・大量生成は Notebook、追跡・選別・反復ループは統合 WebUI** に責務分離する。

| 領域 | 担当 | 主な役割 |
|---|---|---|
| **大量画像生成・キャラ固有探索** | **Jupyter Notebook**（既存資産を継続） | キャラ特性を活かしたプロンプト設計、大量バッチ生成（Colab / RunPod / ローカル）、新キャラ向けの前処理・監査ロジックの実験 |
| **データ追跡・監査・反復補修・選別・書き出し** | **統合 WebUI (`inspector_ui`)**（本要件の対象） | スナップショット単位のファイル集約管理、PSD 往復による外部ペイント連携、反復ループ実行、YOLO 確認／アノテーション、検索・履歴追跡、動的 ComfyUI Workflow 実行、動画／LoRA 素材書き出し |

### 想定デプロイ構成（OS 非依存）
- **ローカル完結**: 手元 PC（Windows / Linux）で `inspector_ui` + ComfyUI (`127.0.0.1:8188`)
- **ローカル UI × リモート GPU**: 手元で `inspector_ui` を起動し、ComfyUI 接続先のみ RunPod 等のリモートエンドポイントへ接続
- **リモートサーバーホスティング**: Linux サーバー / RunPod 上で `inspector_ui` (`--host 0.0.0.0`) を起動し、手元のペンタブ付き PC ブラウザからアクセス

### 各タスクのデータフロー

```mermaid
flowchart LR
    subgraph NB["Notebook（探索・大量生成・監査）"]
        A1["元画像群 + 監査CSV<br/>(confirmed_merged_all.csv 等)"]
        A2["前処理成果物<br/>(braid_inpaint_prep.csv / マスク / カラーヒント)"]
    end

    subgraph IMP["タスク1: インポート & スナップショット管理"]
        B1["WebUI からフォルダ/CSV または ZIP 指定インポート<br/>(WebUI 管理フォルダへコピー集約)"]
        B2[("SQLite: 監査スナップショット<br/>例: maniol-elvish-revision-001<br/>全アセットを一元登録・常時監視")]
    end

    subgraph Q["ステータス振り分け"]
        C1["補修不要アセット<br/>(both_ok / hidden_arm_ok)<br/>初期状態: auto_adopted<br/>※補修キュー外だが常に監視可能"]
        C2["補修対象アセット<br/>初期状態: pending<br/>※補修ワークフローキューへ投入"]
    end

    subgraph LOOP["タスク2〜4: 反復補修 & 選別ループ"]
        D1["一覧フィルタ → 詳細比較ビュー<br/>(ペンタブ操作最適化 / 5択判定)"]
        D2["ComfyUI テンプレート実行<br/>(YAML+JSON / 複数シード・denoise・LoRA調整)"]
        D3["外部ペイント往復<br/>(PSD DL → Photocraft加工 → 再UL)"]
    end

    subgraph EXP["タスク5: 最終書き出し"]
        E1["書き出しジョブ<br/>auto_adopted + adopt を自動合流"]
        E2["メタデータ階層フォルダ +<br/>マニフェスト CSV (ZIP DL対応)"]
    end

    A1 --> B1
    A2 --> B1
    B1 --> B2
    B2 --> C1
    B2 --> C2
    C2 --> D1
    D1 <--> D2
    D1 <--> D3
    D3 --> D2
    C1 --> E1
    D1 -->|"status = adopt"| E1
    E1 --> E2
```

### 補修・手動加工の状態遷移フロー

```mermaid
flowchart TD
    S0["Pass1 / Pass2 初回結果<br/>(status: pending)"] --> V1{"詳細比較ビューで判定<br/>(元 vs 最新 / Pass1 vs Pass2 / R1 vs R2)"}

    V1 -->|"採用"| AD["adopt"]
    V1 -->|"NG"| NG["ng"]
    V1 -->|"手動 (初回から)"| MN["manual_needed"]
    V1 -->|"再消去"| RE["re_erase キュー"]
    V1 -->|"再付与"| RA["re_add キュー"]

    RE -->|"ComfyUI 再消去バッチ"| V_ER{"Pass1(再消去)結果 +<br/>付与用マスク・カラーヒントを確認"}
    V_ER -->|"消去OK → 付与へ"| RA
    V_ER -->|"マスク/カラーヒント微調整 or 消去やり直し"| MN

    RA -->|"ComfyUI 再付与バッチ"| V_AD{"Pass2(再付与)結果を比較・確認"}
    V_AD -->|"採用 (複数シードから選択)"| AD
    V_AD -->|"再付与 (別条件)"| RA
    V_AD -->|"納得いかない → 素材から手直し"| MN
    V_AD -->|"NG"| NG

    MN -->|"1. 実行前の画像 + マスク + カラーヒントを<br/>マルチレイヤー .psd でダウンロード"| PC["Photocraft 等で手動加工<br/>(ベース / マスク / カラーヒント)"]
    PC -->|"2. 加工済み .psd を WebUI へ再アップロード<br/>(レイヤー自動分解・履歴保存 / 個別PNGサブ画面あり)"| V_MN{"次の実行を選択"}
    V_MN -->|"加工済み素材で 再消去 実行"| RE
    V_MN -->|"加工済み素材で 再付与 実行"| RA
    V_MN -->|"完成画像としてそのまま採用"| AD
```

### 既存 Python コアモジュール（再利用対象）
WebUI のバックエンドは、以下の既存モジュール（`colab/snapshot-inspector/common/`）のロジック・設計をエンジンとして継承・再利用する：
- 監査・特徴量: `models.py` (`DINOv2Embedder`, `init_wholebody`), `distilled_accessory_classifier.py`, `armband_detector.py` (`run_hybrid_accessory_audit`), `taxonomy.py`
- 髪飾り YOLO & 前処理: `braid_yolo_detector.py`, `braid_inpaint_prep.py`
- ComfyUI API & Crop&Stitch: `braid_comfy_batch.py`

---

## 3. 機能要件

### FR-1: スナップショット（プロジェクト）単位の集約管理 & 系譜（Lineage）
- 1 プロジェクトを **`maniol-elvish-revision-001` のようなイミュータブルなスナップショット単位** として WebUI 側で命名・登録する（Colab 側の命名変更不要。追加生成時は新スナップショットを作成し、スナップショット間マージは別ツールで実施）。
- WebUI からフォルダ／CSV 指定（またはリモートホスティング用の ZIP アップロード）で取り込み、対象ファイルを **WebUI 管理フォルダ（`inspector_workspace/projects/<slug>/`）へコピー集約** してスコープを限定する。
- 全監査対象（`both_ok` / `hidden_arm_ok` および補修対象）をスナップショットとして DB に一元登録し、常に監視可能にする。補修不要分は `auto_adopted`、補修対象は `pending` としてキューに投入する。
- 1 アセットに対し、元画像 (`orig`)・各種レイヤー（`erase_mask`, `erase_color_hint`, `add_mask`, `add_color_hint` 等、世代管理）・各リビジョン（`pass1`, `pass2`, `re_erase`, `re_add`, `manual_edit`）を紐づけ、実ファイル直接配信でリアルタイム表示・ロールバックできること。

### FR-2: 外部ペイントツール（Photocraft 等）向け `.psd` 往復連携
- **ダウンロード**: アセット詳細画面から、実行前ベース画像・元画像・消去／付与マスク・消去／付与カラーヒントを 1 つの **マルチレイヤー `.psd` ファイル** として 1 クリックダウンロードできること。
- **再アップロード（自動分解）**: Photocraft 等で加工・保存した `.psd` をブラウザへドラッグ＆ドロップすると、レイヤー名から各マスク・カラーヒント・手動完成画像を自動抽出し、変更があったレイヤーのみを新バージョン／新リビジョンとして DB に履歴保存すること。
- **ヘルプ & フォールバック**: レイヤー名規約と Photocraft 編集手順を説明する **ヘルプモーダル** を常備し、PSD 自動分解がうまくいかないケース向けに **個別 PNG スロット差し替えサブ画面** も併設すること。
- 加工した素材を使った Inpaint やり直しも ComfyUI UI を直接操作せず、本ツールのテンプレート実行に委ねること。

### FR-3: 抽象化された反復ループロジック（State Machine） & ペンタブ最適化 UI
- 一覧（フィルタ絞り込み）⇔ 詳細比較ビュー（`元画像 vs 最新(Pass2)` / `Pass1 vs Pass2` / `Round1 vs Round2` / `複数シード候補比較`、マスク・カラーヒントのオーバーレイ確認）をシームレスに往復でき、**ペンタブで操作しやすい大型ボタン・ツールバー** を備えること。
- 判定ボタンは **5 択（`採用 / 再消去 / 再付与 / 手動 / NG`）** とし、即座に SQLite へ永続化する。
- `再消去` 実行後は自動で Pass 2 へ進まず、**再消去結果と付与用マスク・カラーヒントを同時に目視確認** したうえで、問題なければ `再付与`、微調整が必要なら `手動 (.psd 往復)` へ進めること。
- 「`再消去` 一括実行」「`再付与` 一括実行」および単体実行を非同期ジョブとして実行し、進捗バーと完了後の自動リフレッシュを行う。

### FR-4: YOLO 検出結果確認 & Active Learning アノテーション統合（Phase 2）
- 腕飾り YOLO・左髪留め YOLO などの **推論 BBox オーバーレイ確認** と **ブラウザ上での BBox 描画／修正（Active Learning）** を WebUI 内に統合する。
- 「未検出（`0箱`）」「低信頼度（`conf < 0.35`）」で絞り込み → その場で BBox を追加保存 → ワンクリックでデータセット構築＆ YOLO11n 再学習ジョブ起動 → 新モデルへの切り替えまで同一 UI で完結させる。

### FR-5: 検索・フィルタ・追跡履歴ビュー
- 大量データ（数百〜数千枚）を高速に裁くため、以下の複合検索・フィルタを提供する：
  - **基本属性**: スナップショット、向き（`facing`: `front`, `side_left`, `side_right`, `three_quarter_right` 等）、構図（`framing`: `full_body`, `cowboy_shot`, `upper_body` 等）、カメラアングル（`camera_angle`: `eye_level`, `from_above` 等）、体幹向き（`body_facing`）、構図スケール（`head_scale`）
  - **ステータス**: `auto_adopted`, `pending`, `adopt`, `re_erase`, `re_add`, `manual_needed`, `ng`（補修対象のみ／全件切替）
  - **追跡履歴フィルタ**: ラウンド数（`round >= 2`）、手動編集の有無（`has_manual_edit`）、フリーワード検索（`asset_id`、ファイル名、メモ）

### FR-6: 動的 ComfyUI Workflow 管理（JSON + YAML テンプレート）
- ComfyUI の API 形式 JSON ワークフローをコードにハードコードせず、`inspector_ui/templates/` に **API JSON ＋ スロットマッピング YAML** を配置するだけで UI から複数選択・切り替えできるようにする。
- UI 上から調整可能なパラメータ（優先度高: `denoise`, `LoRA強度`, `1枚あたり複数シード生成` ／ その他: `seed`, `追加プロンプト`, `steps`, `cfg`, Crop & Stitch の `work_size`, `context_mult`）。
- ComfyUI 接続先 URL は UI / CLI / 環境変数から動的に切り替え可能とし（リモート RunPod 等にも対応）、接続先から利用可能な Checkpoint / LoRA 一覧を自動取得してプルダウン選択できること。

### FR-7: 動画キーフレーム／次期 LoRA 学習用データセット書き出し
- `auto_adopted`（`both_ok` / `hidden_arm_ok`）と `adopt` を自動合流し、画像単位のメタデータ（`facing` / `framing`、柔軟な `camera_angle` オプション）に基づくフォルダ構造＋マニフェスト CSV としてワンクリック書き出し（およびリモートホスティング時の **`.zip` ダウンロード**）ができること。

---

## 4. データモデル（SQLite スキーマ概要）

```mermaid
erDiagram
    PROJECTS ||--o{ ASSETS : contains
    ASSETS ||--o{ ASSET_REVISIONS : has
    ASSETS ||--o{ ASSET_LAYERS : has
    JOBS ||--o{ ASSET_REVISIONS : produces
    PROJECTS ||--o{ JOBS : runs
```

- **`projects`**: `id`, `slug`, `name`（例: `maniol-elvish-revision-001`）, `base_character`, `revision_label`, `storage_dir`, `config_json`, `created_at`
- **`assets`**: `id`, `project_id`, `orig_file_name`, `orig_rel_path`, `audit_bucket`, `is_repair_target`, `facing`, `framing`, `body_facing`, `camera_angle`, `head_scale`, `extra_meta_json`, `status`, `current_rev_id`, `pass1_rev_id`, `round_count`, `has_manual_edit`, `note`, `updated_at`
- **`asset_revisions`**: `id`, `asset_id`, `parent_rev_id`, `stage`（`orig`/`pass1`/`pass2`/`re_erase`/`re_add`/`manual_edit`）, `round_no`, `seed`, `rel_path`, `template_name`, `params_json`, `job_id`, `created_at`
- **`asset_layers`**: `id`, `asset_id`, `layer_type`（`erase_mask`/`erase_color_hint`/`add_mask`/`add_color_hint`）, `version_no`, `source`（`import`/`psd_upload`/`png_upload`）, `rel_path`, `is_active`, `created_at`
- **`jobs`**: `id`, `project_id`, `job_type`（`re_erase`/`re_add`/`export`/`import`）, `template_name`, `params_json`, `status`, `progress`, `total`, `message`, `log_path`, `created_at`, `finished_at`

---

## 5. 非機能要件・技術スタック方針

- **OS 非依存 & 既存環境保護**:
  - Windows / Linux / RunPod 問わず単一コマンド（`python -m inspector_ui`）で起動できること。
  - DB 内パスはすべて POSIX 相対パス（`/` 区切り）で保存し、OS 固有 API を使わないこと。
  - 既存の `torch` / `onnxruntime-gpu` / `ultralytics` 環境を上書き・破壊しない軽量依存構成とすること。
- **技術スタック**:
  - **Backend**: Python + **FastAPI** + **SQLite** + `psd-tools` + pure Python PSD ライター + `ThreadPoolExecutor` 非同期ジョブ
  - **Frontend**: ビルド不要の HTML + CSS + ES Modules JS SPA（ペンタブ最適化・サムネイルキャッシュ）
- **Notebook との相互運用**:
  - 既存の `confirmed_merged_all.csv` / `braid_inpaint_prep.csv` / `adopted_*.csv` / バッチ結果 CSV をそのままインポートして SQLite＋管理フォルダへ集約できること。

---

## 6. 開発フェーズ

### Phase 1（MVP — 最優先の痛みを解消）
1. SQLite DB ＋ スナップショット単位（`*-revision-001`）のコピー集約インポート（パス指定 & ZIP アップロード、監査 OK 含む一元管理）
2. ペンタブ最適化アセット一覧・複合フィルタ・5 択選別（即 DB 保存）・詳細比較ビュー（マスク／カラーヒント確認・ロールバック）
3. 外部ペイントツール向け **マルチレイヤー `.psd` ダウンロード＆再アップロード自動分解**（ヘルプモーダル＋個別 PNG 差し替えサブ画面）
4. 動的 ComfyUI Workflow テンプレート（JSON + YAML）＋ `再消去` / `再付与` 非同期バッチ実行（`denoise` / `LoRA強度` / `複数シード`・リモート URL 対応）
5. `auto_adopted` + `adopt` 自動合流によるメタデータ階層フォルダ＋マニフェスト CSV 書き出し（ZIP ダウンロード対応）

### Phase 2（YOLO & マルチパーツ抽象化）
1. YOLO 推論枠オーバーレイ確認 ＋ ブラウザ BBox アノテーター統合 ＋ Active Learning 再学習ジョブ
2. 反復ループのパーツ抽象化（髪飾りだけでなく **腕飾り `fix_armband_only`**・ベルトポーチへ横展開）
3. 複数スナップショット間のマージ専用ツール

### Phase 3（動画連携・運用高度化）
1. 動画（I2V）出力フレームの抽出＆既存ハイブリッド監査モデルによるフレーム単位検品ビュー
2. プロジェクト横断検索・統計ダッシュボード（向き別歩留まり推移など）
