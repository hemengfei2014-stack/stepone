#!/usr/bin/env bash
set -euo pipefail

# 用法：
#   bash scripts/model_params_tool/run.sh py
#   bash scripts/model_params_tool/run.sh json
#
# 依赖环境变量（建议设置）
#   TOKEN_DIR=./tokens
#   TOKENIZERS_TYPE=zh_llama
#   PYTHONPATH=.

MODE="${1:-py}"  # 默认 py，可选 json

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TOOL_DIR="${ROOT_DIR}/scripts/model_params_tool"

compute_from_py() {
  echo "[INFO] Compute from Python config..."
  python "${TOOL_DIR}/calc_model_params.py" \
    --config_py "${TOOL_DIR}/stage0_model_config.py" \
    --config_symbol get_config \
    --dtype bf16
}

compute_from_json() {
  echo "[INFO] Compute from JSON config (auto-inject vocab_size)..."
  TMP_JSON="$(mktemp -t stage0_cfg.XXXX.json)"
  python - "$TMP_JSON" <<'PY'
import json, sys
from llm_trainer.tools import TrainerTools

src = "scripts/model_params_tool/stage0_model_config.json"
with open(src, "r", encoding="utf-8") as f:
    raw = json.load(f)

raw["vocab_size"] = TrainerTools().tokenizer.vocab_size

dst = sys.argv[1]
with open(dst, "w", encoding="utf-8") as f:
    json.dump(raw, f, ensure_ascii=False, indent=2)
print(f"[INFO] Injected vocab_size into: {dst}")
PY

  python "${TOOL_DIR}/calc_model_params.py" \
    --config_json "${TMP_JSON}" \
    --dtype fp16

  rm -f "${TMP_JSON}"
}

case "${MODE}" in
  py) compute_from_py ;;
  json) compute_from_json ;;
  *)
    echo "Usage: $0 [py|json]"
    exit 1
    ;;
esac
