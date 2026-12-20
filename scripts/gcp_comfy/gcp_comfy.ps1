<#
.SYNOPSIS
  Manage a GCP Spot L4 ComfyUI VM (monthly $10 credit friendly) from Windows PowerShell.

.EXAMPLE
  .\scripts\gcp_comfy\gcp_comfy.ps1 create
  .\scripts\gcp_comfy\gcp_comfy.ps1 setup
  .\scripts\gcp_comfy\gcp_comfy.ps1 upload-model checkpoints C:\ComfyUI\models\checkpoints\anikawaxl_v4.safetensors
  .\scripts\gcp_comfy\gcp_comfy.ps1 start
  .\scripts\gcp_comfy\gcp_comfy.ps1 stop
#>

param(
    [Parameter(Position = 0, Mandatory = $true)]
    [ValidateSet("create", "setup", "start", "stop", "status", "upload-model", "download-model", "logs")]
    [string]$Action,

    [Parameter(Position = 1)]
    [string]$Arg1 = "",

    [Parameter(Position = 2)]
    [string]$Arg2 = "",

    [Parameter(Position = 3)]
    [string]$Arg3 = "",

    [string]$Project = $env:GCP_PROJECT,
    [string]$Zone = $(if ($env:GCP_ZONE) { $env:GCP_ZONE } else { "us-central1-a" }),
    [string]$VmName = $(if ($env:GCP_COMFY_VM) { $env:GCP_COMFY_VM } else { "comfyui-spot-l4" }),
    [int]$LocalPort = $(if ($env:GCP_COMFY_PORT) { [int]$env:GCP_COMFY_PORT } else { 8188 }),
    [int]$DiskSizeGb = 50
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
    throw "gcloud CLI が見つかりません。https://cloud.google.com/sdk/docs/install からインストールしてください。"
}

$ProjArgs = @()
if ($Project) {
    $ProjArgs = @("--project", $Project)
}

switch ($Action) {
    "create" {
        Write-Host "Creating Spot L4 VM '$VmName' in $Zone (pd-standard ${DiskSizeGb}GB)..." -ForegroundColor Cyan
        & gcloud compute instances create $VmName `
            @ProjArgs `
            --zone=$Zone `
            --machine-type=g2-standard-4 `
            --provisioning-model=SPOT `
            --instance-termination-action=STOP `
            --maintenance-policy=TERMINATE `
            --boot-disk-type=pd-standard `
            --boot-disk-size="${DiskSizeGb}GB" `
            --image-family=pytorch-latest-gpu `
            --image-project=deeplearning-platform-release `
            --metadata="install-nvidia-driver=True"
        Write-Host "VM 作成完了。ドライバ初期化のため 1〜2 分待ってから 'setup' を実行してください。" -ForegroundColor Green
    }

    "setup" {
        $SetupScript = Join-Path $ScriptDir "vm_setup.sh"
        Write-Host "Uploading and running vm_setup.sh on '$VmName'..." -ForegroundColor Cyan
        & gcloud compute scp $SetupScript "${VmName}:~/vm_setup.sh" @ProjArgs --zone=$Zone
        & gcloud compute ssh $VmName @ProjArgs --zone=$Zone --command="chmod +x ~/vm_setup.sh && ~/vm_setup.sh"
    }

    "start" {
        $st = (& gcloud compute instances describe $VmName @ProjArgs --zone=$Zone --format="value(status)").Trim()
        if ($st -ne "RUNNING") {
            Write-Host "Starting Spot VM '$VmName' (current: $st)..." -ForegroundColor Cyan
            & gcloud compute instances start $VmName @ProjArgs --zone=$Zone
            Write-Host "Waiting 20s for SSH & ComfyUI service..." -ForegroundColor Yellow
            Start-Sleep -Seconds 20
        }
        Write-Host "Opening SSH tunnel: http://127.0.0.1:${LocalPort} -> ${VmName}:8188" -ForegroundColor Green
        Write-Host "Inspector WebUI はそのまま http://127.0.0.1:${LocalPort} で接続できます（終了は Ctrl+C）。" -ForegroundColor Green
        & gcloud compute ssh $VmName @ProjArgs --zone=$Zone -- -N -L "${LocalPort}:127.0.0.1:8188"
    }

    "stop" {
        Write-Host "Stopping VM '$VmName'..." -ForegroundColor Yellow
        & gcloud compute instances stop $VmName @ProjArgs --zone=$Zone
        Write-Host "停止完了（GPU 課金は停止しました）。" -ForegroundColor Green
    }

    "status" {
        & gcloud compute instances describe $VmName @ProjArgs --zone=$Zone `
            --format="table(name,zone.basename(),machineType.basename(),scheduling.provisioningModel,status,disks[0].diskSizeGb)"
    }

    "upload-model" {
        if ($Arg1 -notin @("checkpoints", "loras", "vae")) {
            throw "使い方: upload-model <checkpoints|loras|vae> <ローカルファイルパス>"
        }
        if (-not (Test-Path $Arg2)) {
            throw "ファイルが見つかりません: $Arg2"
        }
        Write-Host "Uploading $(Split-Path -Leaf $Arg2) -> ${VmName}:~/ComfyUI/models/${Arg1}/" -ForegroundColor Cyan
        & gcloud compute scp $Arg2 "${VmName}:~/ComfyUI/models/${Arg1}/" @ProjArgs --zone=$Zone
        Write-Host "転送完了。" -ForegroundColor Green
    }

    "download-model" {
        if ($Arg1 -notin @("checkpoints", "loras", "vae") -or -not $Arg2) {
            throw "使い方: download-model <checkpoints|loras|vae> <URL> [保存ファイル名]"
        }
        $FileName = if ($Arg3) { $Arg3 } else { Split-Path -Leaf ($Arg2.Split("?")[0]) }
        $AuthOpt = if ($env:HF_TOKEN) { "-H `"Authorization: Bearer $($env:HF_TOKEN)`"" } else { "" }
        $Cmd = "mkdir -p ~/ComfyUI/models/$Arg1 && curl -fL $AuthOpt -o `"~/ComfyUI/models/$Arg1/$FileName`" `"$Arg2`" && ls -lh `"~/ComfyUI/models/$Arg1/$FileName`""
        Write-Host "Downloading $FileName directly on VM '$VmName'..." -ForegroundColor Cyan
        & gcloud compute ssh $VmName @ProjArgs --zone=$Zone --command=$Cmd
    }

    "logs" {
        & gcloud compute ssh $VmName @ProjArgs --zone=$Zone --command="journalctl -u comfyui -u comfyui-idle-watchdog -n 40 --no-pager"
    }
}
