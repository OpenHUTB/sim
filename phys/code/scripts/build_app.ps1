# build_app.ps1
# 用 MSBuild 编译 msvc\vehicle_sim.sln（Release|x64），产出 out\x64\Release\vehicle_sim.exe
#
# 用法:
#   powershell -ExecutionPolicy Bypass -File scripts\build_app.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\build_app.ps1 -Clean
#   powershell -ExecutionPolicy Bypass -File scripts\build_app.ps1 -PhysXSdkDir "D:\PhysX_3.4"
#   powershell -ExecutionPolicy Bypass -File scripts\build_app.ps1 -PlatformToolset v143
#
# 说明:
#   - 只编应用、不编 PhysX。前提是 scripts\build_physx.ps1 已经产出 Lib / Bin。
#   - 运行库固定 /MT、定义 NDEBUG，与 PhysX checked 库（MT_StaticRelease）匹配。

param(
    [switch]$Clean,
    [string]$PhysXSdkDir = "E:\PhysX_3.4",
    [string]$PlatformToolset = ""
)

$ErrorActionPreference = "Stop"
$codeRoot = Split-Path -Parent $PSScriptRoot
$sln      = Join-Path $codeRoot "msvc\vehicle_sim.sln"

if (-not (Test-Path $sln)) { throw "solution not found: $sln" }
if (-not (Test-Path (Join-Path $PhysXSdkDir "PhysX_3.4\Lib\vc15win64"))) {
    throw "PhysX lib not found under $PhysXSdkDir. Run scripts\build_physx.ps1 first, or pass -PhysXSdkDir."
}

# ---- 找 MSBuild --------------------------------------------------------
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$msbuild = $null
if (Test-Path $vswhere) {
    $found = & $vswhere -latest -products * -requires Microsoft.Component.MSBuild `
                        -find "MSBuild\**\Bin\MSBuild.exe" 2>$null
    if ($found) { $msbuild = ($found | Select-Object -First 1) }
}
if (-not $msbuild) {
    $candidates = @(
        "E:\Visual_Studio_Community2022\MSBuild\Current\Bin\MSBuild.exe",
        "${env:ProgramFiles}\Microsoft Visual Studio\2022\Community\MSBuild\Current\Bin\MSBuild.exe"
    )
    foreach ($c in $candidates) { if (Test-Path $c) { $msbuild = $c; break } }
}
if (-not $msbuild) { throw "MSBuild.exe not found. Install Visual Studio with Desktop development with C++." }
Write-Host "msbuild: $msbuild"

if ($Clean) {
    foreach ($d in @("out\x64", "obj\x64")) {
        $p = Join-Path $codeRoot $d
        if (Test-Path $p) { Write-Host "removing $p"; Remove-Item $p -Recurse -Force }
    }
}

# ---- 编译 --------------------------------------------------------------
$msbuildArgs = @($sln, "/p:Configuration=Release", "/p:Platform=x64",
                 "/p:PhysXSdkDir=$PhysXSdkDir", "/v:minimal", "/nologo")
if ($PlatformToolset -ne "") { $msbuildArgs += "/p:PlatformToolset=$PlatformToolset" }

& $msbuild @msbuildArgs
if ($LASTEXITCODE -ne 0) { throw "build failed ($LASTEXITCODE)" }

$exe = Join-Path $codeRoot "out\x64\Release\vehicle_sim.exe"
if (Test-Path $exe) {
    Write-Host ""
    Write-Host "OK: $exe"
    Write-Host "run: `"$exe`" > out\run.csv"
} else {
    throw "build reported success but $exe is missing"
}
