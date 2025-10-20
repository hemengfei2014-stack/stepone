#!/usr/bin/env bash
set -uo pipefail

# 记录开始时间
START_TIME=$(date +%s)

# 默认日志目录与可选的 DeepSpeed 配置变体
LOG_DIR="log/lrs_v1"
DS_CFG="stage2"
SCHEDULER_TYPE="all"  # 默认测试所有类型：all, deepspeed, pytorch
# Plateau 评估间隔（每 N 步触发一次 step(metric)）；默认 500
PLATEAU_INTERVAL="500"
# GAS 相关参数：模式与步数（默认自动模式，步数 3，仅手动模式生效）
GAS_MODE="auto"
GAS_STEPS="3"

# 用法示例：
# 1) bash test_deepspeed_schedulers.sh                     # 使用默认 log/lrs_v1 与 stage2，测试所有scheduler
# 2) bash test_deepspeed_schedulers.sh log/lrs_v2          # 位置参数指定日志目录
# 3) bash test_deepspeed_schedulers.sh --log-dir log/lrs_v2 # 长选项指定日志目录
# 4) bash test_deepspeed_schedulers.sh -d log/lrs_v2        # 短选项指定日志目录
# 5) bash test_deepspeed_schedulers.sh --ds-config stage1   # 指定 DeepSpeed 配置变体
# 6) bash test_deepspeed_schedulers.sh -c bf16              # 指定 DeepSpeed 配置变体
# 7) bash test_deepspeed_schedulers.sh --scheduler-type deepspeed  # 只测试 DeepSpeed 原生调度器
# 8) bash test_deepspeed_schedulers.sh --scheduler-type pytorch    # 只测试 PyTorch init-only 调度器
# 9) bash test_deepspeed_schedulers.sh -s pytorch           # 短选项指定调度器类型
# 10) bash test_deepspeed_schedulers.sh --plateau-interval 1000    # 设置 Plateau 每 N 步评估频率

# 解析参数
while [[ $# -ge 1 ]]; do
  case "$1" in
    --log-dir=*)
      LOG_DIR="${1#*=}"
      shift
      ;;
    --log-dir)
      if [[ $# -ge 2 ]]; then
        LOG_DIR="$2"; shift 2
      else
        echo "[ERROR] --log-dir 需要一个参数" >&2; exit 1
      fi
      ;;
    -d)
      if [[ $# -ge 2 ]]; then
        LOG_DIR="$2"; shift 2
      else
        echo "[ERROR] -d 需要一个参数" >&2; exit 1
      fi
      ;;
    --ds-config=*)
      DS_CFG="${1#*=}"; shift
      ;;
    --ds-config)
      if [[ $# -ge 2 ]]; then
        DS_CFG="$2"; shift 2
      else
        echo "[ERROR] --ds-config 需要一个参数" >&2; exit 1
      fi
      ;;
    -c)
      if [[ $# -ge 2 ]]; then
        DS_CFG="$2"; shift 2
      else
        echo "[ERROR] -c 需要一个参数" >&2; exit 1
      fi
      ;;
    --scheduler-type=*)
      SCHEDULER_TYPE="${1#*=}"; shift
      ;;
    --scheduler-type)
      if [[ $# -ge 2 ]]; then
        SCHEDULER_TYPE="$2"; shift 2
      else
        echo "[ERROR] --scheduler-type 需要一个参数" >&2; exit 1
      fi
      ;;
    -s)
      if [[ $# -ge 2 ]]; then
        SCHEDULER_TYPE="$2"; shift 2
      else
        echo "[ERROR] -s 需要一个参数" >&2; exit 1
      fi
      ;;
    --plateau-interval=*)
      PLATEAU_INTERVAL="${1#*=}"; shift
      ;;
    --plateau-interval)
      if [[ $# -ge 2 ]]; then
        PLATEAU_INTERVAL="$2"; shift 2
      else
        echo "[ERROR] --plateau-interval 需要一个参数" >&2; exit 1
      fi
      ;;
    -p)
      if [[ $# -ge 2 ]]; then
        PLATEAU_INTERVAL="$2"; shift 2
      else
        echo "[ERROR] -p 需要一个参数" >&2; exit 1
      fi
      ;;
    --gas-mode=*)
      GAS_MODE="${1#*=}"; shift
      ;;
    --gas-mode)
      if [[ $# -ge 2 ]]; then
        GAS_MODE="$2"; shift 2
      else
        echo "[ERROR] --gas-mode 需要一个参数 (auto|manual)" >&2; exit 1
      fi
      ;;
    -m)
      if [[ $# -ge 2 ]]; then
        GAS_MODE="$2"; shift 2
      else
        echo "[ERROR] -m 需要一个参数 (auto|manual)" >&2; exit 1
      fi
      ;;
    --gas-steps=*)
      GAS_STEPS="${1#*=}"; shift
      ;;
    --gas-steps)
      if [[ $# -ge 2 ]]; then
        GAS_STEPS="$2"; shift 2
      else
        echo "[ERROR] --gas-steps 需要一个整数参数" >&2; exit 1
      fi
      ;;
    -g)
      if [[ $# -ge 2 ]]; then
        GAS_STEPS="$2"; shift 2
      else
        echo "[ERROR] -g 需要一个整数参数" >&2; exit 1
      fi
      ;;
    *)
      # 若第一个非选项参数为路径，则作为日志目录
      if [[ "$1" != -* ]]; then
        LOG_DIR="$1"; shift
      else
        shift
      fi
      ;;
  esac
done

# 创建日志目录
mkdir -p "$LOG_DIR"
echo "日志输出目录: $LOG_DIR"
echo "DeepSpeed 配置: $DS_CFG"
echo "调度器类型: $SCHEDULER_TYPE"
echo "Plateau 评估间隔: $PLATEAU_INTERVAL"
echo "GAS 模式: $GAS_MODE"
echo "GAS 步数: $GAS_STEPS"

# 验证调度器类型参数
case "$SCHEDULER_TYPE" in
  all|deepspeed|pytorch)
    ;;
  *)
    echo "[ERROR] 无效的调度器类型: $SCHEDULER_TYPE. 支持的类型: all, deepspeed, pytorch" >&2
    exit 1
    ;;
esac

# 需要测试的优化器与调度器
optimizers=("sophia" "muon" "lion" "adafactor" "adam" "adamw")
schedulers=("warmup" "warmup_decay" "warmup_cosine" "onecycle")
# 只需初始化传入对象即可使用的 PyTorch 调度器（init-only）
# - sequential: 需要组合多个调度器并设置里程碑
# - chained: 需要按顺序链式多个调度器
torch_schedulers_init_only=("step" "multistep" "exponential" "cosine" "linear" "polynomial" "onecycle" "cosine_restarts" "cyclic" "lambda" "sequential" "chained")

# 需要额外运行时输入或组合的 PyTorch 调度器（needs_extra）
# - plateau: 需要监控指标并在 step(metric) 时传入
torch_schedulers_needs_extra=("plateau")

# 记录结果
declare -a failures=()
declare -a successes=()
total=0

# 获取优化器的额外参数
get_optimizer_extra_args() {
  local opt="$1"
  case "$opt" in
    sophia)
      echo "--k 10"
      ;;
    *)
      echo ""
      ;;
  esac
}

# 统一的测试函数
run_test() {
  local opt="$1"           # 优化器名称
  local sched="$2"         # 调度器名称
  local sched_type="$3"    # 调度器类型标识（用于日志命名）
  
  local extra=$(get_optimizer_extra_args "$opt")
  local log="${LOG_DIR}/${opt}_${sched_type}_${DS_CFG}.log"

  echo "\n===> Running: ${opt} + ${sched_type}=${sched} + cfg=${DS_CFG}"
  echo "Log: ${log}"

  # 使用 deepspeed_lrs.py，选择调度器
  # 若为 Plateau，则附加每 N 步评估参数
  local plateau_arg=""
  if [[ "$sched" == "plateau" ]]; then
    plateau_arg="--plateau-eval-interval ${PLATEAU_INTERVAL}"
  fi

  # GAS 选项传递（不加入引号，避免 argparse 接收到包含引号的字符串）
  local gas_args="--gas-mode ${GAS_MODE} --gas-steps ${GAS_STEPS}"

  if deepspeed deepspeed_lrs.py --optimizer "$opt" --epochs 3 --batch-size 64 $extra --lr-scheduler "$sched" --ds-config "$DS_CFG" ${plateau_arg} ${gas_args} 2>&1 | tee "$log"; then
    successes+=("${opt}:${sched_type}:${DS_CFG}")
  else
    failures+=("${opt}:${sched_type}:${DS_CFG}")
    echo "[FAIL] ${opt} + ${sched_type} + ${DS_CFG}"
  fi
  ((total++))
}

# 运行组合
for opt in "${optimizers[@]}"; do
  # 测试 DeepSpeed 原生调度器
  if [[ "$SCHEDULER_TYPE" == "all" || "$SCHEDULER_TYPE" == "deepspeed" ]]; then
    for sched in "${schedulers[@]}"; do
      run_test "$opt" "$sched" "$sched"
    done
  fi
  
  # 测试 PyTorch init-only 调度器
  if [[ "$SCHEDULER_TYPE" == "all" || "$SCHEDULER_TYPE" == "pytorch" ]]; then
    for ts in "${torch_schedulers_init_only[@]}"; do
      run_test "$opt" "$ts" "torch-${ts}"
    done

    # 额外测试 PyTorch 需要额外输入/组合的调度器（可能按设计失败，用于观察日志与行为）
    for ts in "${torch_schedulers_needs_extra[@]}"; do
      echo "[INFO] 运行 needs_extra 测试: ${opt}:torch-${ts}:${DS_CFG}"
      run_test "$opt" "$ts" "torch-${ts}"
    done
  fi
done

# 计算执行时间
END_TIME=$(date +%s)
EXECUTION_TIME=$((END_TIME - START_TIME))

# 格式化执行时间
format_time() {
  local seconds=$1
  local hours=$((seconds / 3600))
  local minutes=$(((seconds % 3600) / 60))
  local secs=$((seconds % 60))
  
  if [[ $hours -gt 0 ]]; then
    printf "%dh %dm %ds" $hours $minutes $secs
  elif [[ $minutes -gt 0 ]]; then
    printf "%dm %ds" $minutes $secs
  else
    printf "%ds" $secs
  fi
}

# 汇总报告
summary_file="${LOG_DIR}/_summary.txt"
{
  echo "\n[DeepSpeed Scheduler Tests] Summary"
  echo "Date: $(date)"
  echo "DS config: ${DS_CFG}"
  echo "Scheduler type: ${SCHEDULER_TYPE}"
  echo "Total cases: ${total}"
  echo "Successes: ${#successes[@]}"
  echo "Failures: ${#failures[@]}"
  echo "Execution time: $(format_time $EXECUTION_TIME)"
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
