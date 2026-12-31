# Builds the Windows application, portable zip and installer into .\release
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Invoke-Checked($exe, $arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "$exe failed with exit code $LASTEXITCODE" }
}

& "$PSScriptRoot\engines.ps1"
Invoke-Checked python @("-m", "pip", "install", "--quiet", "-r", "requirements-build.txt")
Invoke-Checked python @("packaging\speech_models.py")
Invoke-Checked python @("tools\make_icon.py", "swaraj\swaraj.ico")
Invoke-Checked python @("-m", "PyInstaller", "--noconfirm", "--clean", "packaging\swaraj.spec")

$app = "$root\dist\Swaraj"
Copy-Item "$root\engines" "$app\engines" -Recurse -Force
Copy-Item "$root\speech" "$app\speech" -Recurse -Force
Copy-Item README.md, LICENSE, THIRD_PARTY_LICENSES.md $app

$version = (Get-Content swaraj\__init__.py | Select-String '__version__ = "(.+)"').Matches.Groups[1].Value
New-Item -ItemType Directory -Force release | Out-Null
$zip = "release\Swaraj-$version-portable.zip"
Remove-Item $zip -ErrorAction SilentlyContinue
Compress-Archive -Path $app -DestinationPath $zip -CompressionLevel Optimal

$iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (Test-Path $iscc) {
    Invoke-Checked $iscc @("/Qp", "/DAppVersion=$version", "packaging\installer.iss")
} else {
    Write-Warning "Inno Setup 6 is not installed, so only the portable zip was made."
}
Get-ChildItem release | ForEach-Object { "{0}  {1:N0} MB" -f $_.Name, ($_.Length / 1MB) }
