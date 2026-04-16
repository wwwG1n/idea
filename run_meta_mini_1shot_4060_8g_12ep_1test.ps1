param(
    [string]$Python = "python",
    [string]$Gpu = "0",
    [switch]$SkipTrain,
    [switch]$SkipTest
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$TrainConfig = "configs/train_meta_mini_1shot_4060_8g_12ep_1test.yaml"
$TestConfig = "configs/test_few_shot_mini_1shot_4060_8g_12ep_1test.yaml"
$ClassifierCkpt = "save/classifier_mini-imagenet_resnet12/epoch-last.pth"
$MetaCkpt = "save/meta_mini-imagenet-1shot_meta-baseline-resnet12_4060_8g_12ep_1test/max-va.pth"

if (-not (Test-Path $ClassifierCkpt)) {
    throw "Missing classifier checkpoint: $ClassifierCkpt"
}

if (-not $SkipTrain) {
    & $Python train_meta.py --config $TrainConfig --tag 4060_8g_12ep_1test --gpu $Gpu
    if ($LASTEXITCODE -ne 0) {
        throw "train_meta.py failed with exit code $LASTEXITCODE"
    }
}

if ((-not $SkipTest) -and (-not (Test-Path $MetaCkpt))) {
    throw "Missing trained Meta-Baseline checkpoint for test: $MetaCkpt"
}

if (-not $SkipTest) {
    & $Python test_few_shot.py --config $TestConfig --shot 1 --test-epochs 1 --gpu $Gpu
    if ($LASTEXITCODE -ne 0) {
        throw "test_few_shot.py failed with exit code $LASTEXITCODE"
    }
}
