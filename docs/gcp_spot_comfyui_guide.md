# GCP Spot L4 ComfyUI 運用ガイド（月 \$10 クレジット枠・実質 \$0 構成）

手元の PC の GPU を占有せず、**Google AI Pro の月 \$10 相当 Google Cloud クレジット枠内** で NVIDIA L4（24GB VRAM）上の ComfyUI を `inspector_ui` から直接叩くための構築・運用ガイドです。

---

## 構成とコスト目安

- **VM**: `g2-standard-4`（NVIDIA L4 24GB VRAM / 4 vCPU / 16GB RAM）— **Spot VM**
- **リージョン / ゾーン**: デフォルト `us-central1-a`（最安・在庫豊富）
- **ディスク固定費**: `pd-standard`（HDD）50GB ≒ **約 \$2.00 / 月**（停止中も課金）
- **GPU 稼働費**: Spot L4 ≒ **約 \$0.22〜\$0.28 / 時間**（残り約 \$8/月で **約 30 時間 ≒ 2.5 万回以上の Inpaint 生成** が可能）
- **接続方式**: SSH ローカルポートフォワード（`127.0.0.1:8188`）。外部ポート公開なし・`inspector_ui` 側の設定変更なし。
- **消し忘れ防止**: VM 内の `comfyui-idle-watchdog.service` が、ComfyUI キュー空＋GPU 使用率 5% 未満が **30 分連続** した時点で自動 `poweroff` します。

---

## 1. 初回事前準備（1 回だけ）

### 1-1. `gcloud` CLI のインストールとログイン
1. [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) をインストール。
2. ログイン＆使用する GCP プロジェクトを設定：
   ```powershell
   gcloud auth login
   gcloud config set project <あなたのGCPプロジェクトID>
   gcloud services enable compute.googleapis.com
   ```

### 1-2. L4 Spot GPU クォータの確認（重要）
新規 GCP プロジェクトでは GPU クォータが `0` の場合があります。Google Cloud Console の **IAM と管理 → 割り当てとシステム上限** で以下を確認し、`0` の場合は `1` 以上へ増加申請してください（通常数時間〜1 日で承認されます）：
- `Preemptible NVIDIA L4 GPUs`（リージョン：`us-central1`）
- （念のため）`GPUs (all regions)` が `1` 以上であること

---

## 2. 初回 VM 作成 & セットアップ（1 回だけ）

### Windows PowerShell の場合
```powershell
# 1. Spot L4 VM を作成（pd-standard 50GB）
.\scripts\gcp_comfy\gcp_comfy.ps1 create

# 2. NVIDIA ドライバ初期化のため 1〜2 分待ってから ComfyUI + 自動停止ウォッチドッグを導入
.\scripts\gcp_comfy\gcp_comfy.ps1 setup
```

### Linux / macOS の場合
```bash
chmod +x scripts/gcp_comfy/gcp_comfy.sh scripts/gcp_comfy/vm_setup.sh
./scripts/gcp_comfy/gcp_comfy.sh create
./scripts/gcp_comfy/gcp_comfy.sh setup
```

---

## 3. モデル（Checkpoint / LoRA）の配置

### 方法 A: ローカル PC から転送（`upload-model`）
```powershell
.\scripts\gcp_comfy\gcp_comfy.ps1 upload-model checkpoints C:\path\to\anikawaxl_v4.safetensors
.\scripts\gcp_comfy\gcp_comfy.ps1 upload-model loras C:\path\to\maniol-elvish-v4.safetensors
```

### 方法 B: VM 上で URL / HuggingFace から直接ダウンロード（`download-model`）
```powershell
# 非公開モデル等で HuggingFace Token が必要な場合のみ:
# $env:HF_TOKEN = "hf_xxxxxxxx"
.\scripts\gcp_comfy\gcp_comfy.ps1 download-model checkpoints "https://huggingface.co/.../resolve/main/model.safetensors" anikawaxl_v4.safetensors
```

---

## 4. 日々の使い方

1. **リモート ComfyUI を起動＆SSH トンネル接続**
   ```powershell
   .\scripts\gcp_comfy\gcp_comfy.ps1 start
   ```
   ※ すでにローカル PC で ComfyUI が `8188` を掴んでいる場合はローカル側を止めるか、`-LocalPort 8189` を指定して `inspector_ui` の接続先を `http://127.0.0.1:8189` に変更してください。

2. **手元の `inspector_ui` で通常どおりバッチ実行**
   - `python -m inspector_ui --port 8765` を起動し、バッチ画面で `http://127.0.0.1:8188` の「保存 & 疎通確認」→ `接続OK` になれば、そのまま L4（24GB）で `再消去` / `再付与` が走ります。
   - この間、**ローカル PC の GPU は 0% のまま**なので Photocraft 等の作業を快適に並行できます。

3. **作業終了時**
   - トンネルのターミナルを `Ctrl+C` で閉じ、すぐ止める場合は以下を実行：
     ```powershell
     .\scripts\gcp_comfy\gcp_comfy.ps1 stop
     ```
   - バッチを投げたまま放置しても、**完了後 30 分の無操作で VM が自動 `poweroff`** されるため消し忘れ課金を防げます。

---

## 5. トラブルシューティング

- **Spot VM の在庫切れ（`ZONE_RESOURCE_POOL_EXHAUSTED`）が出た場合**
  - `us-central1` 内の別ゾーン（`us-central1-b`, `us-central1-c`, `us-central1-f`）を指定して作成できます：
    ```powershell
    .\scripts\gcp_comfy\gcp_comfy.ps1 create -Zone us-central1-b
    ```
- **ComfyUI や自動停止ウォッチドッグのログを確認したい場合**
  ```powershell
  .\scripts\gcp_comfy\gcp_comfy.ps1 logs
  ```
- **ステータス確認**
  ```powershell
  .\scripts\gcp_comfy\gcp_comfy.ps1 status
  ```
