param(
    [string]$Python = "python",
    [string]$ClassifierGpu = "0,1,2,3",
    [string]$MetaGpu = "0,1",
    [string]$TestGpu = "0",
    [switch]$SkipClassifier,
    [switch]$SkipMeta,
    [switch]$SkipTest
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogPath = Join-Path $RepoRoot "run_metabaseline_mini_1shot_gpu.log"

function Write-Log {
    param([string]$Message)
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    $line | Tee-Object -FilePath $LogPath -Append
}

function Invoke-Step {
    param(
        [string]$Title,
        [string]$Exe,
        [string[]]$Arguments
    )
    Write-Log $Title
    Write-Log ("CMD: {0} {1}" -f $Exe, ($Arguments -join ' '))
    $tmpDir = Join-Path $RepoRoot "tmp\ps-run"
    if (-not (Test-Path $tmpDir)) {
        New-Item -ItemType Directory -Path $tmpDir | Out-Null
    }
    $stdoutPath = Join-Path $tmpDir "stdout.txt"
    $stderrPath = Join-Path $tmpDir "stderr.txt"
    if (Test-Path $stdoutPath) { Remove-Item $stdoutPath -Force }
    if (Test-Path $stderrPath) { Remove-Item $stderrPath -Force }

    $proc = Start-Process -FilePath $Exe -ArgumentList $Arguments -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath

    if (Test-Path $stdoutPath) {
        Get-Content $stdoutPath | Tee-Object -FilePath $LogPath -Append | Out-Host
    }
    if (Test-Path $stderrPath) {
        Get-Content $stderrPath | Tee-Object -FilePath $LogPath -Append | Out-Host
    }

    if ($proc.ExitCode -ne 0) {
        throw "$Title failed with exit code $($proc.ExitCode)"
    }
}

function Assert-PathExists {
    param(
        [string]$Path,
        [string]$Label
    )
    if (-not (Test-Path $Path)) {
        throw "$Label not found: $Path"
    }
}

function Assert-CudaAvailable {
    param([string]$GpuSpec)
    $GpuSpecEscaped = $GpuSpec.Replace("'", "''")
    $check = @"
import os
import sys
import torch

gpu_spec = '$GpuSpecEscaped'
if not torch.cuda.is_available():
    raise SystemExit('CUDA is not available in this Python environment.')

gpu_ids = [x.strip() for x in gpu_spec.split(',') if x.strip()]
device_count = torch.cuda.device_count()
for gid in gpu_ids:
    if not gid.isdigit():
        raise SystemExit(f'Invalid GPU id: {gid}')
    if int(gid) >= device_count:
        raise SystemExit(f'Requested GPU {gid}, but only {device_count} CUDA device(s) are visible.')

print(f'CUDA OK. Visible device count: {device_count}. Requested GPUs: {gpu_ids}')
"@
    $checkFile = Join-Path $RepoRoot "tmp\check_cuda_tmp.py"
    $checkDir = Split-Path -Parent $checkFile
    if (-not (Test-Path $checkDir)) {
        New-Item -ItemType Directory -Path $checkDir | Out-Null
    }
    Set-Content -Path $checkFile -Value $check -Encoding UTF8
    $tmpDir = Join-Path $RepoRoot "tmp\ps-run"
    if (-not (Test-Path $tmpDir)) {
        New-Item -ItemType Directory -Path $tmpDir | Out-Null
    }
    $stdoutPath = Join-Path $tmpDir "cuda_stdout.txt"
    $stderrPath = Join-Path $tmpDir "cuda_stderr.txt"
    if (Test-Path $stdoutPath) { Remove-Item $stdoutPath -Force }
    if (Test-Path $stderrPath) { Remove-Item $stderrPath -Force }

    $proc = Start-Process -FilePath $Python -ArgumentList @($checkFile) -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath

    if (Test-Path $stdoutPath) {
        Get-Content $stdoutPath | Tee-Object -FilePath $LogPath -Append | Out-Host
    }
    if (Test-Path $stderrPath) {
        Get-Content $stderrPath | Tee-Object -FilePath $LogPath -Append | Out-Host
    }

    if ($proc.ExitCode -ne 0) {
        throw "GPU/CUDA check failed for GPUs: $GpuSpec"
    }
}

Set-Location $RepoRoot

Write-Log "Preparing official Meta-Baseline miniImageNet 1-shot experiment."
Write-Log "Repo root: $RepoRoot"
Write-Log "Python: $Python"

Assert-PathExists (Join-Path $RepoRoot "materials\mini-imagenet") "miniImageNet materials directory"
Assert-PathExists (Join-Path $RepoRoot "configs\train_classifier_mini_1shot_official.yaml") "official classifier config"
Assert-PathExists (Join-Path $RepoRoot "configs\train_meta_mini_1shot_official.yaml") "official meta config"
Assert-PathExists (Join-Path $RepoRoot "configs\test_few_shot_mini_1shot_official.yaml") "official test config"

Invoke-Step "Checking tensorboardX availability" $Python @("-m", "pip", "install", "tensorboardX")

if (-not $SkipClassifier) {
    Assert-CudaAvailable $ClassifierGpu
    Invoke-Step `
        "Stage 1: train Classifier-Baseline (official miniImageNet setup)" `
        $Python `
        @("train_classifier.py", "--config", "configs/train_classifier_mini_1shot_official.yaml", "--gpu", $ClassifierGpu)
}

$ClassifierCkpt = Join-Path $RepoRoot "save\classifier_mini-imagenet_resnet12\epoch-last.pth"
Assert-PathExists $ClassifierCkpt "Classifier-Baseline checkpoint"

if (-not $SkipMeta) {
    Assert-CudaAvailable $MetaGpu
    Invoke-Step `
        "Stage 2: train Meta-Baseline 1-shot (official miniImageNet setup)" `
        $Python `
        @("train_meta.py", "--config", "configs/train_meta_mini_1shot_official.yaml", "--gpu", $MetaGpu)
}

$MetaCkpt = Join-Path $RepoRoot "save\meta_mini-imagenet-1shot_meta-baseline-resnet12\max-va.pth"
Assert-PathExists $MetaCkpt "Meta-Baseline checkpoint"

if (-not $SkipTest) {
    Assert-CudaAvailable $TestGpu
    Invoke-Step `
        "Stage 3: test Meta-Baseline 1-shot on miniImageNet test split" `
        $Python `
        @("test_few_shot.py", "--config", "configs/test_few_shot_mini_1shot_official.yaml", "--shot", "1", "--gpu", $TestGpu)
}

Write-Log "Official Meta-Baseline miniImageNet 1-shot pipeline finished."
