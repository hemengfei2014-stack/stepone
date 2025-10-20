#!/usr/bin/env bash
set -euo pipefail

# Resolve project root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "$PROJECT_ROOT"

echo "[1/2] 静态校验：验证 _get_stage_config 重构 (utils + 全项目调用)"
python3 "$PROJECT_ROOT/scripts/verify_stage_configs.py"

echo "[2/2] 语法校验：编译所有 Python 文件（不执行导入）"
python3 - <<'PYCODE'
import compileall, sys
ok = compileall.compile_dir('.', force=True, quiet=1, maxlevels=10)
sys.exit(0 if ok else 1)
PYCODE

echo "\nSmoke 测试通过 ✅"