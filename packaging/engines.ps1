# Builds llama-server and whisper-server from pinned source releases into .\engines.
# Needs Git, CMake and Visual Studio 2022 C++ build tools.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$versions = Get-Content (Join-Path $PSScriptRoot "versions.json") | ConvertFrom-Json
$work = Join-Path $root "build\engines"

function Invoke-Checked($exe, $arguments) {
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw "$exe failed with exit code $LASTEXITCODE" }
}

# Builds every CPU variant and picks the right one at run time, so old and new i3s both work.
$common = @("-A", "x64", "-DGGML_NATIVE=OFF", "-DGGML_BACKEND_DL=ON", "-DGGML_CPU_ALL_VARIANTS=ON",
            "-DBUILD_SHARED_LIBS=ON", "-DGGML_OPENMP=ON")

function Build-Engine($name, $repo, $tag, $target, $extra) {
    $out = Join-Path $root "engines\$name"
    if (Test-Path (Join-Path $out "$target.exe")) { Write-Host "$name engine already built"; return }
    $source = Join-Path $work $name
    if (-not (Test-Path $source)) {
        Invoke-Checked git @("clone", "--depth", "1", "--branch", $tag, $repo, $source)
    }
    Invoke-Checked cmake (@("-S", $source, "-B", "$source\build") + $common + $extra)
    Invoke-Checked cmake @("--build", "$source\build", "--config", "Release", "--parallel", "--target", $target)
    # Backend DLLs (ggml-cpu-*) are separate targets.
    Invoke-Checked cmake @("--build", "$source\build", "--config", "Release", "--parallel")
    New-Item -ItemType Directory -Force $out | Out-Null
    Get-ChildItem "$source\build\bin\Release" -Filter *.dll | Copy-Item -Destination $out
    Copy-Item "$source\build\bin\Release\$target.exe" $out
    Copy-Item "$source\LICENSE" (Join-Path $out "LICENSE.txt")
}

Build-Engine "llama" "https://github.com/ggml-org/llama.cpp" $versions.llama_cpp "llama-server" @(
    "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_UI=OFF")
Build-Engine "whisper" "https://github.com/ggml-org/whisper.cpp" $versions.whisper_cpp "whisper-server" @(
    "-DWHISPER_BUILD_TESTS=OFF")

# Ship the Visual C++ runtime beside the engines so no separate install is needed.
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -property installationPath
$redist = Get-ChildItem "$vs\VC\Redist\MSVC" -Directory | Where-Object Name -match '^\d' |
    Sort-Object Name -Descending | Select-Object -First 1
$dlls = Get-ChildItem "$($redist.FullName)\x64" -Recurse -Include msvcp140.dll, vcruntime140.dll, vcruntime140_1.dll, vcomp140.dll
if (-not $dlls) { throw "Visual C++ runtime files not found" }
foreach ($engine in "llama", "whisper") { $dlls | Copy-Item -Destination (Join-Path $root "engines\$engine") -Force }
