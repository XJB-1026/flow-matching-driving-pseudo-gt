param(
    [string]$Prefix = "D:\conda-envs\flow-matching-driving-pseudo-gt"
)

$ErrorActionPreference = "Stop"
$Conda = (Get-Command conda -ErrorAction Stop).Source
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$EnvironmentFile = Join-Path $ProjectRoot "environment-gpu.yml"

if (Test-Path -LiteralPath $Prefix) {
    throw "Conda target already exists: $Prefix"
}

& $Conda env create --prefix $Prefix --file $EnvironmentFile
if ($LASTEXITCODE -ne 0) {
    throw "Conda environment creation failed with exit code $LASTEXITCODE"
}

& $Conda run --no-capture-output --prefix $Prefix python -c "import numpy as np, torch; print('torch:', torch.__version__); print('cuda runtime:', torch.version.cuda); print('cuda available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); a=np.ones((8,2)); print('numpy smoke:', (a@np.eye(2)).shape); x=torch.ones((1024,1024), device='cuda'); y=x@x; torch.cuda.synchronize(); print('cuda smoke:', float(y[0,0]))"
if ($LASTEXITCODE -ne 0) {
    throw "CUDA verification failed with exit code $LASTEXITCODE"
}

Write-Host "Environment ready: $Prefix"
Write-Host "Run: conda run --no-capture-output --prefix `"$Prefix`" python run_training_study.py --device cuda"
