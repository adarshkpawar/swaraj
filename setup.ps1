# Sets up Swaraj to run from source. Only missing things are installed or downloaded.
# (Most people should use Swaraj-Setup.exe or the portable zip instead.)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Test-Path .venv\Scripts\python.exe)) {
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) { throw "Install Python 3.12 from python.org first." }
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Python 3.12 was not found. Install it from python.org." }
}
.\.venv\Scripts\python.exe -m pip install --quiet -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Installing Python packages failed." }

if (-not (Test-Path engines\llama\llama-server.exe) -or -not (Test-Path engines\whisper\whisper-server.exe)) {
    Write-Host "Engines are missing. Copy the 'engines' folder from the portable zip,"
    Write-Host "or build them with packaging\engines.ps1 (needs Visual Studio C++ tools)."
    exit 1
}
if (-not (Test-Path speech\indic-mr\model.mixed.onnx) -or -not (Test-Path speech\indic-hi\model.mixed.onnx)) {
    Write-Host "Speech models are missing. Copy the 'speech' folder from the portable zip,"
    Write-Host "or run: pip install -r requirements-build.txt; python packaging\speech_models.py"
    exit 1
}

if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "Ollama is installed; you may choose it in Settings. Your models are left untouched."
}
.\.venv\Scripts\python.exe run.py --info
.\.venv\Scripts\python.exe run.py --setup-cli
Write-Host "Start Swaraj with start.bat"
