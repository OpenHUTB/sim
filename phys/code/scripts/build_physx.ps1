# 给 PhysX 3.4 工程打 VS2022 兼容补丁并编译（幂等，可重复执行）
# 用法: powershell -ExecutionPolicy Bypass -File scripts\build_physx.ps1 [-Configuration checked]

param(
    [string]$Configuration = 'checked',   # checked | debug | release | profile
    [string]$Platform      = 'x64'
)

$ErrorActionPreference = 'Stop'

$root    = Split-Path -Parent $PSScriptRoot
$physx   = Join-Path $root 'third_party\PhysX-3.4'
$sdkVer  = '10.0.26100.0'
$toolset = 'v141'                          # PhysX3.4 必须用 v141（typeinfo.h）

if (-not (Test-Path $physx)) {
    throw "未找到 $physx，请先执行 scripts\fetch_physx.ps1"
}

# ---------- 1. 找到 MSBuild ----------
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw "找不到 vswhere，请确认已安装 Visual Studio 2022" }

$vsPath = & $vswhere -latest -requires Microsoft.Component.MSBuild -property installationPath
if (-not $vsPath) { throw "未找到 VS 安装路径" }

$msbuild = Join-Path $vsPath 'MSBuild\Current\Bin\MSBuild.exe'
if (-not (Test-Path $msbuild)) { throw "找不到 MSBuild: $msbuild" }
Write-Host "[env] MSBuild : $msbuild"

# ---------- 2. 打补丁：补 WindowsTargetPlatformVersion，工具集统一 v141 ----------
$projDirs = @(
    (Join-Path $physx 'PhysX_3.4\Source\compiler\vc15win64'),
    (Join-Path $physx 'PxShared\src\compiler\vc15win64')
)

$patched = 0
foreach ($dir in $projDirs) {
    if (-not (Test-Path $dir)) { continue }
    foreach ($proj in (Get-ChildItem $dir -Filter *.vcxproj)) {
        $c   = [IO.File]::ReadAllText($proj.FullName)
        $old = $c

        # 工具集统一
        $c = $c -replace '<PlatformToolset>v14\d</PlatformToolset>', "<PlatformToolset>$toolset</PlatformToolset>"

        # 缺 SDK 版本标签时补上（插在 PlatformToolset 之后，属于 Configuration PropertyGroup）
        if ($c -notmatch 'WindowsTargetPlatformVersion') {
            $c = $c -replace '(?m)^([ \t]*)<PlatformToolset>' + $toolset + '</PlatformToolset>',
                              "`$1<PlatformToolset>$toolset</PlatformToolset>`r`n`$1<WindowsTargetPlatformVersion>$sdkVer</WindowsTargetPlatformVersion>"
        }

        if ($c -ne $old) {
            [IO.File]::WriteAllText($proj.FullName, $c, (New-Object Text.UTF8Encoding $true))
            $patched++
        }
    }
}
Write-Host "[patch] 已修改 $patched 个 .vcxproj（工具集=$toolset, SDK=$sdkVer）"

# ---------- 3. 编译 ----------
$sln = Join-Path $physx 'PhysX_3.4\Source\compiler\vc15win64\PhysX.sln'
if (-not (Test-Path $sln)) { throw "找不到解决方案: $sln" }

Write-Host "[build] $sln  ($Configuration|$Platform)"
& $msbuild $sln "/p:Configuration=$Configuration" "/p:Platform=$Platform" /m /t:Rebuild /v:minimal /nologo
if ($LASTEXITCODE -ne 0) { throw "PhysX 编译失败，退出码 $LASTEXITCODE" }

$libDir = Join-Path $physx 'PhysX_3.4\Lib\vc15win64'
$binDir = Join-Path $physx 'PhysX_3.4\Bin\vc15win64'
Write-Host ""
Write-Host "完成。"
Write-Host "  lib: $libDir"
Write-Host "  dll: $binDir"
Write-Host "下一步: powershell -ExecutionPolicy Bypass -File scripts\build_app.ps1"
