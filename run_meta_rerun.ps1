$ErrorActionPreference = 'Stop'

$repo = 'D:\few-shot-meta-baseline-master'
$python = 'D:\conda_envs\pytorch_gpu\python.exe'
$log = Join-Path $repo 'run_meta_rerun.log'

Set-Location $repo

function Write-Log($message) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $message
    $line | Tee-Object -FilePath $log -Append
}

Write-Log 'Starting Meta-Baseline rerun with pretrained mini-resnet12.'

& $python -m pip install tensorboardX *>> $log
if ($LASTEXITCODE -ne 0) {
    Write-Log "pip install failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}

Write-Log 'Launching train_meta.py'
& $python train_meta.py --config configs/train_meta_mini.yaml --gpu 0 *>> $log
if ($LASTEXITCODE -ne 0) {
    Write-Log "train_meta.py failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}

Write-Log 'Launching test_few_shot.py'
& $python test_few_shot.py --shot 1 --gpu 0 *>> $log
if ($LASTEXITCODE -ne 0) {
    Write-Log "test_few_shot.py failed with exit code $LASTEXITCODE"
    exit $LASTEXITCODE
}

Write-Log 'Meta-Baseline rerun finished successfully.'
