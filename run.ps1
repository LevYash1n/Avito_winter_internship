param(
    [string]$DataDir = "data",
    [string]$Output = "answer.csv",
    [ValidateSet("auto", "cuda", "cpu")][string]$Device = "auto",
    [switch]$Evaluate
)

$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (-not (Test-Path .venv/Scripts/python.exe)) {
        py -3.12 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw "Python 3.12 is required to create .venv." }
    }
    $Python = (Resolve-Path .venv/Scripts/python.exe).Path
    $UseCuda = $Device -eq 'cuda' -or ($Device -eq 'auto' -and [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue))
    $Index = if ($UseCuda) { 'cu128' } else { 'cpu' }
    & $Python -m pip install torch==2.8.0 --index-url "https://download.pytorch.org/whl/$Index"
    if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed." }
    & $Python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
    $RunArgs = @('run.py', '--data-dir', $DataDir, '--output', $Output, '--device', $Device)
    if ($Evaluate) { $RunArgs += '--evaluate' }
    & $Python @RunArgs
    if ($LASTEXITCODE -ne 0) { throw "Submission generation failed." }
}
finally {
    Pop-Location
}
