param(
    [string]$Python = "D:\conda_envs\pytorch_gpu\python.exe",
    [string]$MetaGpu = "0",
    [string]$TestGpu = "0",
    [string]$RunTag = "official_resdiff_1shot_gpu",
    [string]$EvalMode = "rqro",
    [int]$SamplingSteps = 10,
    [switch]$OverwriteSaveDir,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogPath = Join-Path $RepoRoot "run_metabaseline_resdiff_mini_1shot_stage2_test_gpu.log"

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
$TrainCfgTemplate = Join-Path $RepoRoot "configs\train_meta_mini_resdiff_1shot_official.yaml"
$TestCfgTemplate = Join-Path $RepoRoot "configs\test_few_shot_resdiff_mini_1shot_official.yaml"
$TmpDir = Join-Path $RepoRoot "tmp\resdiff-official-run"
$TrainCfg = Join-Path $TmpDir "train_meta_mini_resdiff_1shot_$RunTag.yaml"
$TestCfg = Join-Path $TmpDir "test_few_shot_resdiff_mini_1shot_$RunTag.yaml"
Write-Log "Preparing innovative resdiff miniImageNet 1-shot stage-2 + test run."
Write-Log "Repo root: $RepoRoot"
Write-Log "Python: $Python"
Write-Log "Run tag: $RunTag"
Write-Log "Eval mode: $EvalMode"
Write-Log "Sampling steps: $SamplingSteps"

Assert-PathExists $Python "Python executable"
Assert-PathExists (Join-Path $RepoRoot "materials\mini-imagenet") "miniImageNet materials directory"
Assert-PathExists $TrainCfgTemplate "official resdiff train config"
Assert-PathExists $TestCfgTemplate "official resdiff test config"
Assert-PathExists $ClassifierCkpt "existing stage-1 classifier checkpoint"

if (-not (Test-Path $TmpDir)) {
    New-Item -ItemType Directory -Path $TmpDir | Out-Null
}

Invoke-Step "Checking tensorboardX availability" $Python @("-m", "pip", "install", "tensorboardX")

$SaveDir = Join-Path $RepoRoot ("save\meta_mini-imagenet-1shot_meta-baseline-resdiff-resnet12_{0}" -f $RunTag)
if ((Test-Path $SaveDir) -and (-not $OverwriteSaveDir)) {
    $timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $RunTag = "{0}_{1}" -f $RunTag, $timestamp
    Write-Log "Save directory already exists; switching to new run tag: $RunTag"
    $SaveDir = Join-Path $RepoRoot ("save\meta_mini-imagenet-1shot_meta-baseline-resdiff-resnet12_{0}" -f $RunTag)
}
$MetaCkpt = Join-Path $SaveDir "max-va.pth"

$ClassifierCkptYaml = $ClassifierCkpt -replace '\\','/'
$SaveDirYaml = $SaveDir -replace '\\','/'
$MetaCkptYaml = $MetaCkpt -replace '\\','/'

@"
train_dataset: mini-imagenet
train_dataset_args: {split: train}
val_dataset: mini-imagenet
val_dataset_args: {split: val}

model: meta-baseline-resdiff
model_args:
    encoder: resnet12
    encoder_args: {}
    method: cos
    temp: 10.0
    temp_learnable: true
    diffusion_args:
        feature_dim: 512
        hidden_dim: 512
        time_embed_dim: 512
        trunk_layers: 2
        trunk_heads: 1
        trunk_ff_dim: 1024
        dropout: 0.0
        train_timesteps: 100
        beta_schedule: linear
        beta_start: 1.0e-4
        beta_end: 2.0e-2

load_encoder: $ClassifierCkptYaml

n_way: 5
n_shot: 1
n_query: 15
train_batches: 200
ep_per_batch: 4
val_batches: 200
val_ep_per_batch: 4
num_workers: 0
freeze_bn: true
max_epoch: 20

teacher_mode: rqro
teacher_args:
    overfit_lr: 1.0e-3
    overfit_steps: 10
    delta_reg_weight: 1.0e-4

loss_args:
    enable_clip: true
    enable_mono: true
    enable_norm: true
    clip_ratio: 0.25
    eps_anchor: 1.0e-6
    w_cls: 1.0
    w_diff: 1.0
    w_res: 1.0
    w_mono: 0.2
    w_norm: 0.1

sampling_args:
    supported_steps: [5, 10, 20]
    default_steps: $SamplingSteps
    rq_weight: 0.6
    ro_weight: 0.4

optimizer: sgd
optimizer_args: {lr: 0.001, weight_decay: 5.e-4}

seed: 0
deterministic: true
cudnn_benchmark: false
cudnn_deterministic: true

disable_save: false
overwrite_save_dir: $($OverwriteSaveDir.ToString().ToLower())
save_dir: $SaveDirYaml
emit_tmp_ckpt: false
visualize_datasets: true
"@ | Set-Content -Path $TrainCfg -Encoding UTF8

@"
dataset: mini-imagenet
dataset_args: {split: test}
num_workers: 0
n_way: 5
n_query: 15
n_batch: 200
ep_per_batch: 4
test_epochs: 10
sampling_steps_default: $SamplingSteps
eval_mode: $EvalMode
deterministic: true
cudnn_benchmark: false
cudnn_deterministic: true

load: $MetaCkptYaml
"@ | Set-Content -Path $TestCfg -Encoding UTF8

Assert-CudaAvailable $MetaGpu
Invoke-Step `
    "Stage 2: train Meta-Baseline-ResDiff 1-shot using existing stage-1 classifier checkpoint" `
    $Python `
    @("train_meta_resdiff.py", "--config", $TrainCfg, "--gpu", $MetaGpu)

if (-not $DryRun) {
    Assert-PathExists $MetaCkpt "stage-2 Meta-Baseline-ResDiff checkpoint"
}

Assert-CudaAvailable $TestGpu
Invoke-Step `
    "Stage 3: test Meta-Baseline-ResDiff 1-shot on miniImageNet test split" `
    $Python `
    @("test_few_shot_resdiff.py", "--config", $TestCfg, "--load", $MetaCkpt, "--shot", "1", "--eval-mode", $EvalMode, "--sampling-steps", "$SamplingSteps", "--gpu", $TestGpu)

Write-Log "Meta-Baseline-ResDiff miniImageNet 1-shot stage-2 + test run finished."
