# 启动 HUTB 仿真后端（CARLA :2000 + AirSim :41451，同一进程）
#   .\start_sim.ps1
#   .\start_sim.ps1 -Map Town03 -Quality Medium
# 换机器：$env:SIM_HUTB_ROOT = 'D:\mcp\mcp\hutb'
param(
    [string]$Map = "Town10HD",
    [string]$Quality = "Low",
    [string]$Res = "1280x720",
    [int]$Port = 2000
)
$ErrorActionPreference = "Stop"
$hutb = if ($env:SIM_HUTB_ROOT) { $env:SIM_HUTB_ROOT } else { "D:\mcp\mcp\hutb" }

if (-not (Test-Path "$hutb\CarlaAir.ps1")) { throw "找不到 $hutb\CarlaAir.ps1，请设置 SIM_HUTB_ROOT" }
if (-not (Test-Path "$hutb\AirSimConfig\settings.json")) {
    Write-Warning "缺少 $hutb\AirSimConfig\settings.json，AirSim 端将无法启动"
}

Write-Host "启动 $Map，等待 2000 / 41451 就绪（首次约 30-90 秒）..."
Push-Location $hutb
try { .\CarlaAir.ps1 $Map --port $Port --quality $Quality --res $Res --no-traffic }
finally { Pop-Location }
