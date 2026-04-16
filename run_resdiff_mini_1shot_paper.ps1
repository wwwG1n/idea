param(
    [string]$Python = "python",
    [string]$Gpu = "0",
    [switch]$SkipTrain,
    [switch]$SkipTest
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$TrainConfig = "configs/train_meta_mini_resdiff_1shot_paper.yaml"
$TestConfig = "configs/test_few_shot_resdiff_mini_1shot_paper.yaml"
$BaselineCkpt = "save/meta_mini-imagenet-1shot_meta-baseline-resnet12/max-va.pth"
$ResDiffCkpt = "save/meta_mini-imagenet-1shot_meta-baseline-resdiff-resnet12_paper/max-va.pth"

if (-not (Test-Path $BaselineCkpt)) {
    throw "Missing baseline warm-start checkpoint: $BaselineCkpt"
}

if (-not $SkipTrain) {
    & $Python train_meta_resdiff.py --config $TrainConfig --gpu $Gpu
    if ($LASTEXITCODE -ne 0) {
        throw "train_meta_resdiff.py failed with exit code $LASTEXITCODE"
    }
}

if ((-not $SkipTest) -and (-not (Test-Path $ResDiffCkpt))) {
    throw "Missing trained ResDiff checkpoint for test: $ResDiffCkpt"
}

if (-not $SkipTest) {
    & $Python test_few_shot_resdiff.py --config $TestConfig --shot 1 --n-batch 200 --ep-per-batch 4 --test-epochs 10 --gpu $Gpu
    if ($LASTEXITCODE -ne 0) {
        throw "test_few_shot_resdiff.py failed with exit code $LASTEXITCODE"
    }
}
