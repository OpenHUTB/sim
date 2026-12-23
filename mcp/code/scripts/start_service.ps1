# 启动 MCP 服务
#   .\start_service.ps1           -> HTTP  http://127.0.0.1:8765/mcp
#   .\start_service.ps1 -stdio    -> stdio（给 Claude Desktop / Cursor / Cherry Studio）
# 解释器：优先 SIM_PYTHON 环境变量；否则用 PATH 中的 python（需先激活环境）。
# 端口绝不能用 8000：那是 CARLA TrafficManager 的默认端口。
param([switch]$stdio)
$ErrorActionPreference = "Stop"

$code   = Split-Path -Parent $PSScriptRoot          # -> mcp/code
$py     = if ($env:SIM_PYTHON) { $env:SIM_PYTHON } else { "python" }
$server = Join-Path $code "src\server.py"

if ($py -eq "python") {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $cmd) { throw "未找到 python：先激活 conda 环境，或设置 SIM_PYTHON 指向 python.exe 全路径" }
    $py = $cmd.Source
}
if (-not (Test-Path $py))     { throw "Python 解释器不存在：$py（用 SIM_PYTHON 指定）" }
if (-not (Test-Path $server)) { throw "服务入口不存在：$server" }

Push-Location $code
try {
    if ($stdio) { & $py $server --stdio }
    else        { & $py $server }
}
finally { Pop-Location }
