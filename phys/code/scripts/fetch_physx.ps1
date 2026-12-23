# 拉取 PhysX 3.4 官方源码到 third_party\（不入库）
# 用法: powershell -ExecutionPolicy Bypass -File scripts\fetch_physx.ps1

$ErrorActionPreference = 'Stop'

$repoUrl  = 'https://github.com/NVIDIAGameWorks/PhysX-3.4.git'
$branch   = '3.4'
$root     = Split-Path -Parent $PSScriptRoot          # code\
$dest     = Join-Path $root 'third_party\PhysX-3.4'

if (Test-Path (Join-Path $dest '.git')) {
    Write-Host "[skip] 已存在: $dest"
    Write-Host "       如需重新拉取，先删除该目录。"
    exit 0
}

if (Test-Path $dest) {
    Write-Host "[error] 目录存在但不是 git 仓库: $dest"
    Write-Host "        请先删除后重试。"
    exit 1
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dest) | Out-Null

Write-Host "[1/2] 克隆 $repoUrl ($branch) ..."
git clone --branch $branch --recurse-submodules $repoUrl $dest
if ($LASTEXITCODE -ne 0) { throw "git clone 失败，退出码 $LASTEXITCODE" }

Write-Host "[2/2] 同步子模块 ..."
Push-Location $dest
try {
    git submodule update --init --recursive
    if ($LASTEXITCODE -ne 0) { throw "submodule 更新失败，退出码 $LASTEXITCODE" }
} finally {
    Pop-Location
}

Write-Host ""
Write-Host "完成: $dest"
Write-Host "下一步: powershell -ExecutionPolicy Bypass -File scripts\build_physx.ps1"
