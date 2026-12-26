#!/usr/bin/env bash
# Kinesis 部署验证快捷脚本：自动使用项目自带的 py_k 虚拟环境运行 verify_kinesis.py
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -x "$ROOT/py_k/bin/python" ]; then
    PY="$ROOT/py_k/bin/python"
else
    PY="${PYTHON:-python3}"
fi

exec "$PY" "$ROOT/code/verify_kinesis.py" "$@"
