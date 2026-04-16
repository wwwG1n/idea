param(
    [string]$Python = "D:\conda_envs\pytorch_gpu\python.exe",
    [string]$MetaGpu = "0",
    [string]$TestGpu = "0",
    [string]$MetaTag = "stage2rerun_1shot_gpu",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogPath = Join-Path $RepoRoot "run_metabaseline_mini_1shot_stage2_test_gpu.log"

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
    if ($DryRun) {
        return
    }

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
    $tmpDir = Join-Path $RepoRoot "tmp\ps-run"
    if (-not (Test-Path $tmpDir)) {
        New-Item -ItemType Directory -Path $tmpDir | Out-Null
    }
    $checkFile = Join-Path $tmpDir "check_cuda_tmp.py"
    $stdoutPath = Join-Path $tmpDir "cuda_stdout.txt"
    $stderrPath = Join-Path $tmpDir "cuda_stderr.txt"
    Set-Content -Path $checkFile -Value $check -Encoding UTF8
    if (Test-Path $stdoutPath) { Remove-Item $stdoutPath -Force }
    if (Test-Path $stderrPath) { Remove-Item $stderrPath -Force }

    if ($DryRun) {
        Write-Log "DRY RUN: skip CUDA check for GPUs: $GpuSpec"
        return
    }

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

$ClassifierCkpt = Join-Path $RepoRoot "save\classifier_mini-imagenet_resnet12\epoch-last.pth"
$MetaSaveDir = Join-Path $RepoRoot ("save\meta_mini-imagenet-1shot_meta-baseline-resnet12_{0}" -f $MetaTag)
$MetaCkpt = Join-Path $MetaSaveDir "max-va.pth"
$TmpTestConfig = Join-Path $RepoRoot "tmp\test_few_shot_mini_1shot_stage2rerun.yaml"

Write-Log "Preparing official Meta-Baseline miniImageNet 1-shot stage-2 + test run."
Write-Log "Repo root: $RepoRoot"
Write-Log "Python: $Python"
Write-Log "Meta tag: $MetaTag"

Assert-PathExists $Python "Python executable"
Assert-PathExists (Join-Path $RepoRoot "materials\mini-imagenet") "miniImageNet materials directory"
Assert-PathExists (Join-Path $RepoRoot "configs\train_meta_mini_1shot_official.yaml") "official meta config"
Assert-PathExists (Join-Path $RepoRoot "configs\test_few_shot_mini_1shot_official.yaml") "official test config"
Assert-PathExists $ClassifierCkpt "existing stage-1 classifier checkpoint"

Invoke-Step "Checking tensorboardX availability" $Python @("-m", "pip", "install", "tensorboardX")

Assert-CudaAvailable $MetaGpu
Invoke-Step `
    "Stage 2: train Meta-Baseline 1-shot using existing stage-1 classifier checkpoint" `
    $Python `
    @("train_meta.py", "--config", "configs/train_meta_mini_1shot_official.yaml", "--tag", $MetaTag, "--gpu", $MetaGpu)

if (-not $DryRun) {
    Assert-PathExists $MetaCkpt "stage-2 Meta-Baseline checkpoint"
}

$tmpDir = Split-Path -Parent $TmpTestConfig
if (-not (Test-Path $tmpDir)) {
    New-Item -ItemType Directory -Path $tmpDir | Out-Null
}
@"
dataset: mini-imagenet
dataset_args: {split: test}
num_workers: 0

load: $($MetaCkpt -replace '\\','/')
"@ | Set-Content -Path $TmpTestConfig -Encoding UTF8

Assert-CudaAvailable $TestGpu
Invoke-Step `
    "Stage 3: test Meta-Baseline 1-shot on miniImageNet test split" `
    $Python `
    @("test_few_shot.py", "--config", $TmpTestConfig, "--shot", "1", "--gpu", $TestGpu)

Write-Log "Meta-Baseline miniImageNet 1-shot stage-2 + test run finished."
