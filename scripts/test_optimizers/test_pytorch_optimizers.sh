#!/usr/bin/env bash

# test_pytorch_optimizers.sh
# 说明：执行基于标准 PyTorch 的优化器最小示例（非 DeepSpeed）。
# 覆盖：muon_test.py、adafactor_test.py、lion_test.py、sophia_test.py

set -euo pipefail

# 支持从任意工作目录运行：解析脚本所在目录与仓库根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# 确保 Python 可导入项目包
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "[PyTorch Optimizer Tests] Starting..."
echo "Script dir: ${SCRIPT_DIR}"
echo "Repo root: ${REPO_ROOT}"
echo "PYTHONPATH: ${PYTHONPATH}"

run() {
  local name="$1"
  local cmd="$2"
  echo "\n===> Running: ${name}"
  echo "Command: ${cmd}"
  eval "$cmd"
}

# Muon
run "Muon" "python \"${SCRIPT_DIR}/muon_test.py\""

# Adafactor
run "Adafactor" "python \"${SCRIPT_DIR}/adafactor_test.py\""

# Lion
run "Lion" "python \"${SCRIPT_DIR}/lion_test.py\""

# SophiaG
run "SophiaG" "python \"${SCRIPT_DIR}/sophia_test.py\""

echo "\n[PyTorch Optimizer Tests] All done."