#!/usr/bin/env bash
set -uo pipefail

# 日志目录（默认：log/v3），支持通过命令行覆盖
LOG_DIR="log/v3"

# 支持以下用法：
# 1) bash test_deepspeed_optimizers.sh                     # 使用默认 log/v3
# 2) bash test_deepspeed_optimizers.sh log/v4              # 位置参数指定目录
# 3) bash test_deepspeed_optimizers.sh --log-dir log/v4    # 长选项指定目录
# 4) bash test_deepspeed_optimizers.sh -d log/v4           # 短选项指定目录
if [[ $# -ge 1 ]]; then
  case "$1" in
    --log-dir=*)
      LOG_DIR="${1#*=}"
      shift
      ;;
    --log-dir)
      if [[ $# -ge 2 ]]; then
        LOG_DIR="$2"
        shift 2
      else
        echo "[ERROR] --log-dir 需要一个参数" >&2
        exit 1
      fi
      ;;
    -d)
      if [[ $# -ge 2 ]]; then
        LOG_DIR="$2"
        shift 2
      else
        echo "[ERROR] -d 需要一个参数" >&2
        exit 1
      fi
      ;;
    *)
      # 若第一个参数不是选项且为路径，则作为日志目录
      if [[ "$1" != -* ]]; then
        LOG_DIR="$1"
        shift
      fi
      ;;
  esac
fi

# 创建日志目录
mkdir -p "$LOG_DIR"
echo "日志输出目录: $LOG_DIR"

# 需要测试的 DeepSpeed 配置列表
configs=("stage0" "stage1" "stage1-cpuopt" "stage2" "stage2-cpuopt" "stage3" "stage3-cpu" "stage3-cpuopt" "bf16" "fp16")

# 记录结果
declare -a failures=()
declare -a successes=()
total=0

run_one() {
  local opt="$1"      # 优化器名称
  local cfg="$2"      # DS 配置变体
  local extra="$3"    # 额外参数，例如 "--k 10" 或 "--lr 0.001"
  local log="${LOG_DIR}/${opt}_${cfg}.log"

  echo "\n===> Running: ${opt} + ${cfg}"
  echo "Log: ${log}"

  # 使用 pipefail 捕获 deepspeed 的退出码，同时保留日志
  if deepspeed deepspeed_optimizers.py --optimizer "$opt" --epochs 3 --batch-size 64 $extra --ds-config "$cfg" 2>&1 | tee "$log"; then
    successes+=("${opt}:${cfg}")
  else
    failures+=("${opt}:${cfg}")
    echo "[FAIL] ${opt} + ${cfg}"
  fi
  ((total++))
}

# 逐个优化器执行所有配置（失败不终止流程）
for cfg in "${configs[@]}"; do
  run_one "sophia" "$cfg" "--k 10"
done

for cfg in "${configs[@]}"; do
  run_one "muon" "$cfg" "--lr 0.001"
done

for cfg in "${configs[@]}"; do
  run_one "lion" "$cfg" ""
done

for cfg in "${configs[@]}"; do
  run_one "adafactor" "$cfg" "--lr 0.01"
done

# Adam（显式学习率）
for cfg in "${configs[@]}"; do
  run_one "adam" "$cfg" "--lr 0.001"
done

# AdamW（显式学习率）
for cfg in "${configs[@]}"; do
  run_one "adamw" "$cfg" "--lr 0.001"
done

# 汇总报告
summary_file="${LOG_DIR}/_summary.txt"
{
  echo "\n[DeepSpeed Optimizer Tests] Summary"
  echo "Date: $(date)"
  echo "Total cases: ${total}"
  echo "Successes: ${#successes[@]}"
  echo "Failures: ${#failures[@]}"
  if (( ${#failures[@]} > 0 )); then
    echo "Failed cases:"
    for f in "${failures[@]}"; do
      echo " - ${f}"
    done
  else
    echo "No failures."
  fi
} | tee "$summary_file"

echo "\nSummary saved to: ${summary_file}"
exit 0
