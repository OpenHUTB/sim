# 停止 CARLA / AirSim 后端
$ErrorActionPreference = "Stop"
$hutb = if ($env:SIM_HUTB_ROOT) { $env:SIM_HUTB_ROOT } else { "D:\mcp\mcp\hutb" }
Push-Location $hutb
try { .\CarlaAir.ps1 --kill } finally { Pop-Location }
