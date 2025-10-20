#!/bin/bash

# 新增：使用 PyTorch 推荐的 NCCL 环境变量名，并增强 TCP 连接稳健性与超时设置
# - TORCH_NCCL_BLOCKING_WAIT/NCCL_BLOCKING_WAIT：在通信异常/挂起时阻塞等待，便于错误显式暴露
# - TORCH_NCCL_ASYNC_ERROR_HANDLING/NCCL_ASYNC_ERROR_HANDLING：异步错误处理，使错误更早被感知
# - NCCL_SOCKET_KEEPALIVE_DISABLE=0：启用 TCP keepalive，避免长时间空闲导致连接中断
# - NCCL_NSOCKS_PERTHREAD/NCCL_SOCKET_NTHREADS：调优 socket 线程数，低端网络环境提升稳定性
# - NCCL_TIMEOUT：通信超时秒数（过小可能导致误报，过大可能延迟错误暴露）
export TORCH_NCCL_BLOCKING_WAIT=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_SOCKET_KEEPALIVE_DISABLE=0
export NCCL_NSOCKS_PERTHREAD=1
export NCCL_SOCKET_NTHREADS=1
export NCCL_TIMEOUT=180

# 如需切换到 IB/RDMA，将 NCCL_IB_DISABLE 置为 0，并正确配置 IB 相关变量（NCCL_IB_HCA/NCCL_IB_GID_INDEX 等）
# export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL  # 训练排查期可保留；正式训练建议降级以减少日志噪音
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_BLOCKING_WAIT=1
export NCCL_IB_DISABLE=1        # 暂时禁用 IB/RDMA，强制走 TCP
export NCCL_SOCKET_IFNAME=eth0	# 配置 NCCL 通信使用的网络接口，根据实际网络环境调整（如 ensX/enoX）

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 为 Python 模块导入增加工程根目录（重复添加无必要，精简为单次）
export PYTHONPATH="$SCRIPT_DIR"

# sudo apt-get update
# sudo apt-get install -y ninja-build

# 从config.py读取LOG_DIR配置（用于统一日志输出目录）
# 直接读取模块化配置 DATA_CONFIG['log_dir']
LOG_DIR_RAW=$(python3 - <<'PY'
try:
    from config import DATA_CONFIG
    print((DATA_CONFIG.get('log_dir') or '').strip())
except Exception as e:
    print(f'PY_ERROR:{e}')
PY
)
if [[ -z "$LOG_DIR_RAW" || "$LOG_DIR_RAW" == PY_ERROR:* ]]; then
  echo "[error] 从 config.py 读取 LOG_DIR 失败，请检查 DATA_CONFIG['log_dir'] 配置"
  echo "[error] Python 输出: $LOG_DIR_RAW"
  exit 1
fi
LOG_DIR="$LOG_DIR_RAW"
mkdir -p "$LOG_DIR" || { echo "[error] 创建日志目录失败: $LOG_DIR"; exit 1; }

# 定义日志函数，将输出同时显示到屏幕和写入日志文件
log_echo() {
    echo "$@" | tee -a "${LOG_DIR}/run.log"
}

# 记录当前 Git 环境快照，便于还原执行环境（项目信息、提交、状态与本地改动）
# 字段说明：
# - branch/commit/subject：当前分支、提交ID与最新提交的标题
# - remote：已配置的远程仓库列表（名与URL）
# - status (porcelain)：工作区变更简洁输出；若存在变更将附加完整 diff 快照
SNAPSHOT_FILE="$LOG_DIR/git_snapshot.txt"
{
  echo "=== Git Snapshot ==="
  echo "timestamp: $(date -Iseconds)"
  echo "cwd: $SCRIPT_DIR"
  echo "branch: $(git -C "$SCRIPT_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo 'N/A')"
  echo "commit: $(git -C "$SCRIPT_DIR" rev-parse HEAD 2>/dev/null || echo 'N/A')"
  echo "subject: $(git -C "$SCRIPT_DIR" log -1 --pretty=%s 2>/dev/null || echo 'N/A')"
  echo "remote:"
  git -C "$SCRIPT_DIR" remote -v 2>/dev/null || true
  echo "status (porcelain):"
  git -C "$SCRIPT_DIR" status --porcelain -uall 2>/dev/null || true
  # 若有本地改动，输出完整 diff；否则提示 clean
  if [ -n "$(git -C "$SCRIPT_DIR" status --porcelain -uall 2>/dev/null)" ]; then
    echo ""
    echo "diff:"
    git -C "$SCRIPT_DIR" --no-pager diff 2>/dev/null || true
  else
    echo ""
    echo "diff: clean (no local changes)"
  fi
} > "$SNAPSHOT_FILE"

# 解析命令行参数
SINGLE_NODE=false
MASTER_ADDR=""
MASTER_PORT="29500"
SHOW_HELP=false
STAGE="pretrain_base"  # 默认训练阶段
REMAINING_ARGS=()

# 解析所有参数
while [[ $# -gt 0 ]]; do
  case $1 in
    -h|--help)
      SHOW_HELP=true
      shift
      ;;
    --single-node)
      SINGLE_NODE=true
      shift
      ;;
    --master_addr=*)
      MASTER_ADDR="${1#*=}"
      shift
      ;;
    --master_port=*)
      MASTER_PORT="${1#*=}"
      shift
      ;;
    pretrain_base|pretrain_long_context|sft_reasoning_cot|rl_grpo|sft_instruction_mix|dpo)
      # 识别训练阶段参数
      STAGE="$1"
      shift
      ;;
    *)
      # 其他参数保留，传递给训练脚本
      REMAINING_ARGS+=("$1")
      shift
      ;;
  esac
done

# 显示帮助信息
if [ "$SHOW_HELP" = true ]; then
  cat << 'EOF'
用法: ./train.sh [STAGE] [选项...]

参数说明:
  STAGE                    训练阶段，默认为 'pretrain_base'
                          可选值: pretrain_base, pretrain_long_context, sft_reasoning_cot, rl_grpo, sft_instruction_mix, dpo

选项:
  -h, --help              显示此帮助信息并退出
  --single-node           使用单机模式运行（不使用hostfile）
  --master_addr=IP        指定主节点IP地址（分布式模式）
                          默认从hostfile中读取第一个节点IP
  --master_port=PORT      指定主节点端口，默认为29500

环境要求:
  - DeepSpeed >= 0.17.6
  - NVIDIA GPU 和 CUDA 支持
  - 分布式模式需要配置hostfile和SSH免密登录

示例:
  # 单机模式运行预训练
  ./train.sh pretrain_base --single-node

  # 分布式模式运行DPO训练，指定主节点
  ./train.sh dpo --master_addr=192.168.1.100 --master_port=29501

  # 使用默认配置运行预训练（从hostfile读取主节点）
  ./train.sh

配置文件:
  - hostfile: 分布式节点配置文件
  - config.py: 环境变量配置文件

EOF
  exit 0
fi

# 允许位置参数作为阶段；先声明可选阶段集合
VALID_STAGES="pretrain_base pretrain_long_context sft_reasoning_cot rl_grpo sft_instruction_mix dpo"

# 重新设置位置参数为剩余参数
set -- "${REMAINING_ARGS[@]}"

# 位置参数阶段解析回退：支持 ./train.sh <stage> 的用法；非法输入直接报错
if [[ $# -gt 0 && "$1" != -* ]]; then
  CANDIDATE_STAGE="$1"
  if [[ " $VALID_STAGES " =~ " $CANDIDATE_STAGE " ]]; then
    STAGE="$CANDIDATE_STAGE"
    shift
  else
    log_echo "[error] 非法的训练阶段: $CANDIDATE_STAGE"
    log_echo "[error] 可选值: $VALID_STAGES"
    exit 1
  fi
fi

# 阶段合法性校验
if ! [[ " $VALID_STAGES " =~ " $STAGE " ]]; then
  log_echo "[error] 非法的训练阶段: $STAGE"
  log_echo "[error] 可选值: $VALID_STAGES"
  exit 1
fi

TRAIN_ENTRY="$SCRIPT_DIR/training/run_training.py"
# 训练入口存在性校验
if [ ! -f "$TRAIN_ENTRY" ]; then
  log_echo "[error] 训练入口不存在: $TRAIN_ENTRY"
  exit 1
fi

# 记录脚本开始执行
log_echo "[info] 训练脚本开始执行，时间: $(date -Iseconds)"
log_echo "[info] 训练阶段: $STAGE"
log_echo "[info] 日志目录: $LOG_DIR"

# DeepSpeed版本检测函数
check_deepspeed_version() {
    log_echo "[info] 检查DeepSpeed安装和版本..."
    
    # 检查DeepSpeed是否安装以及版本是否满足要求
    DEEPSPEED_VERSION_CHECK=$(python3 -c "
try:
    import deepspeed
    from packaging import version
    current_version = deepspeed.__version__
    required_version = '0.17.5'
    
    if version.parse(current_version) >= version.parse(required_version):
        print(f'VERSION_OK:{current_version}')
    else:
        print(f'VERSION_LOW:{current_version}:{required_version}')
except ImportError:
    print('NOT_INSTALLED')
except Exception as e:
    print(f'CHECK_ERROR:{e}')
" 2>/dev/null)
    
    if echo "$DEEPSPEED_VERSION_CHECK" | grep -q "VERSION_OK:"; then
        CURRENT_VERSION=$(echo "$DEEPSPEED_VERSION_CHECK" | cut -d':' -f2)
        log_echo "[info] DeepSpeed版本检测通过: $CURRENT_VERSION"
        return 0
    elif echo "$DEEPSPEED_VERSION_CHECK" | grep -q "VERSION_LOW:"; then
        CURRENT_VERSION=$(echo "$DEEPSPEED_VERSION_CHECK" | cut -d':' -f2)
        REQUIRED_VERSION=$(echo "$DEEPSPEED_VERSION_CHECK" | cut -d':' -f3)
        log_echo "[error] DeepSpeed版本过低！"
        log_echo "[error] 当前版本: $CURRENT_VERSION"
        log_echo "[error] 要求版本: >= $REQUIRED_VERSION"
        log_echo "[error] 请升级DeepSpeed: pip install deepspeed>=$REQUIRED_VERSION"
        return 1
    elif echo "$DEEPSPEED_VERSION_CHECK" | grep -q "NOT_INSTALLED"; then
        log_echo "[error] DeepSpeed未安装！"
        log_echo "[error] 请安装DeepSpeed: pip install deepspeed>=0.17.6"
        return 1
    else
        log_echo "[error] DeepSpeed版本检测失败: $DEEPSPEED_VERSION_CHECK"
        log_echo "[error] 请确保Python环境正确配置"
        return 1
    fi
}

# GPU检测函数
check_gpu_availability() {
    log_echo "[info] 检查GPU可用性..."
    
    # 方法1: 使用nvidia-smi检查NVIDIA GPU
    if command -v nvidia-smi >/dev/null 2>&1; then
        GPU_COUNT=$(nvidia-smi --list-gpus 2>/dev/null | wc -l)
        if [ "$GPU_COUNT" -gt 0 ]; then
            log_echo "[info] 检测到 $GPU_COUNT 个NVIDIA GPU"
            nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null | while read line; do
                log_echo "[info] GPU信息: $line"
            done
            return 0
        else
            log_echo "[warn] nvidia-smi可用但未检测到GPU设备"
        fi
    else
        log_echo "[warn] nvidia-smi命令不可用"
    fi
    
    # 方法2: 使用Python检查PyTorch CUDA可用性
    if command -v python3 >/dev/null 2>&1; then
        CUDA_AVAILABLE=$(python3 -c "
import torch
try:
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f'CUDA_AVAILABLE:{gpu_count}')
        for i in range(gpu_count):
            name = torch.cuda.get_device_name(i)
            memory = torch.cuda.get_device_properties(i).total_memory / (1024**3)
            print(f'GPU_{i}:{name}:{memory:.1f}GB')
    else:
        print('CUDA_AVAILABLE:0')
except Exception as e:
    print(f'CUDA_CHECK_ERROR:{e}')
" 2>/dev/null)
        
        if echo "$CUDA_AVAILABLE" | grep -q "CUDA_AVAILABLE:[1-9]"; then
            GPU_COUNT=$(echo "$CUDA_AVAILABLE" | grep "CUDA_AVAILABLE:" | cut -d':' -f2)
            log_echo "[info] PyTorch检测到 $GPU_COUNT 个CUDA设备"
            echo "$CUDA_AVAILABLE" | grep "GPU_" | while read line; do
                log_echo "[info] $line"
            done
            return 0
        else
            log_echo "[warn] PyTorch未检测到CUDA设备: $CUDA_AVAILABLE"
        fi
    else
        log_echo "[warn] python3命令不可用，无法进行PyTorch CUDA检测"
    fi
    
    # 方法3: 检查/proc/driver/nvidia目录
    if [ -d "/proc/driver/nvidia" ]; then
        if [ -n "$(ls /proc/driver/nvidia/gpus/ 2>/dev/null)" ]; then
            log_echo "[info] 在/proc/driver/nvidia/gpus/中检测到GPU设备"
            return 0
        else
            log_echo "[warn] /proc/driver/nvidia存在但gpus目录为空"
        fi
    else
        log_echo "[warn] /proc/driver/nvidia目录不存在"
    fi
    
    return 1
}

# 执行DeepSpeed版本检测
if ! check_deepspeed_version; then
    log_echo "[error] DeepSpeed版本检测失败，训练脚本退出"
    exit 1
fi

# 执行GPU检测
if ! check_gpu_availability; then
    log_echo "[error] 未检测到可用的GPU设备！"
    log_echo "[error] DeepSpeed训练需要GPU支持，请确保："
    log_echo "[error] 1. 系统安装了NVIDIA GPU驱动"
    log_echo "[error] 2. 安装了CUDA工具包"
    log_echo "[error] 3. PyTorch支持CUDA"
    log_echo "[error] 4. GPU设备正常工作"
    log_echo "[error] 训练脚本退出"
    exit 1
fi

# 根据参数选择执行分布式版本还是单机版本
if [ "$SINGLE_NODE" = true ]; then
  # 单机版 - 输出到配置的LOG_DIR
  DEEPSPEED_CMD="deepspeed \"$TRAIN_ENTRY\" --stage \"$STAGE\" $@"
  log_echo "[info] 执行单机版deepspeed命令: $DEEPSPEED_CMD"
  deepspeed "$TRAIN_ENTRY" --stage "$STAGE" "$@" 2>&1 | tee -a "${LOG_DIR}/run.log"
  TRAIN_EXIT_CODE=${PIPESTATUS[0]}
else
  # 分布式版 - 输出到配置的LOG_DIR
  # hostfile 主节点需要能访问到所有的节点，配置ssh登录到所有节点
  # 主节点也要配置ssh能登陆自己，节点之间也需要能ssh登录到对方
  
  # 如果未指定master_addr，从hostfile读取第一个节点
  if [ -z "$MASTER_ADDR" ]; then
    if [ -f "$SCRIPT_DIR/hostfile" ]; then
      MASTER_ADDR=$(head -n 1 "$SCRIPT_DIR/hostfile" | awk '{print $1}')
      if [ -z "$MASTER_ADDR" ]; then
        log_echo "[error] 无法从hostfile读取主节点地址"
        exit 1
      fi
      log_echo "[info] 从hostfile读取主节点地址: $MASTER_ADDR"
    else
      log_echo "[error] hostfile不存在且未指定master_addr"
      exit 1
    fi
  else
    log_echo "[info] 使用指定的主节点地址: $MASTER_ADDR"
  fi
  
  log_echo "[info] 主节点配置: $MASTER_ADDR:$MASTER_PORT"
  
  DEEPSPEED_CMD="deepspeed --hostfile=\"$SCRIPT_DIR/hostfile\" --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT \"$TRAIN_ENTRY\" --stage \"$STAGE\" $@"
  log_echo "[info] 执行分布式deepspeed命令: $DEEPSPEED_CMD"
  deepspeed --hostfile="$SCRIPT_DIR/hostfile" \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    "$TRAIN_ENTRY" --stage "$STAGE" "$@" 2>&1 | tee -a "${LOG_DIR}/run.log"
  TRAIN_EXIT_CODE=${PIPESTATUS[0]}
fi

if [ "${TRAIN_EXIT_CODE:-0}" -eq 0 ]; then
# 训练完成后：根据 latest 指向的 checkpoint 执行 zero_to_fp32.py 并生成 last_checkpoint.bin
# 说明：
# - DIST_CHECKPOINT_DIR/latest 文件应包含最近一次已完成 checkpoint 的 tag（去除空白换行后使用）
# - zero_to_fp32.py 会将 ZeRO 切分权重合并为 FP32 单文件，以便后续加载使用
DIST_CHECKPOINT_DIR_RAW=$(python3 - <<'PY'
try:
    from config import DATA_CONFIG
    print((DATA_CONFIG.get('dist_checkpoint_dir') or '').strip())
except Exception as e:
    print(f'PY_ERROR:{e}')
PY
)

if [[ -z "$DIST_CHECKPOINT_DIR_RAW" || "$DIST_CHECKPOINT_DIR_RAW" == PY_ERROR:* ]]; then
  log_echo "[warn] 读取 DATA_CONFIG['dist_checkpoint_dir'] 失败或为空，跳过 fp32 提取步骤"
else
  DIST_CHECKPOINT_DIR="$DIST_CHECKPOINT_DIR_RAW"
  LATEST_FILE="$DIST_CHECKPOINT_DIR/latest"
  if [ -f "$LATEST_FILE" ]; then
    TAG=$(cat "$LATEST_FILE" | tr -d ' \n')
    if [ -z "$TAG" ]; then
      log_echo "[warn] latest 文件内容为空，跳过 fp32 提取步骤"
    else
      OUT_DIR="$DIST_CHECKPOINT_DIR/ckpt.pth"
      mkdir -p "$OUT_DIR"
      log_echo "[info] 开始转换：checkpoint_dir=$DIST_CHECKPOINT_DIR, tag=$TAG, out_dir=$OUT_DIR"
      python3 "$SCRIPT_DIR/scripts/zero_to_fp32.py" "$DIST_CHECKPOINT_DIR" "$OUT_DIR" --tag "$TAG" 2>&1 | tee -a "${LOG_DIR}/run.log"
      if [ -f "$OUT_DIR/pytorch_model.bin" ]; then
        cp "$OUT_DIR/pytorch_model.bin" "$SCRIPT_DIR/last_checkpoint.bin"
        log_echo "[info] 已生成并更新 $SCRIPT_DIR/last_checkpoint.bin"
      else
        log_echo "[warn] 未在 $OUT_DIR 下找到 pytorch_model.bin，转换可能失败，请检查日志"
      fi
    fi
  else
    log_echo "[warn] 未找到 $LATEST_FILE，跳过 fp32 提取步骤"
  fi
fi
else
  log_echo "[warn] 训练未正常结束（exit=${TRAIN_EXIT_CODE:-unknown}），跳过 fp32 提取步骤"
fi

log_echo "[info] 训练脚本执行完成，时间: $(date -Iseconds)"
