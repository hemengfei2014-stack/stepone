#!/usr/bin/env bash
set -euo pipefail

DIR="${1:-data}"
RUN_BENCH="${RUN_BENCH:-0}"     # 设为 1 启用简要压测（会写入临时文件，结束后自动删除）
SIZE_GB="${BENCH_SIZE_GB:-1}"   # 压测文件大小（GiB），仅在 RUN_BENCH=1 时生效，默认 1GiB，最大 10GiB

# 规范 SIZE_GB，防止异常值
if ! [[ "$SIZE_GB" =~ ^[0-9]+$ ]]; then SIZE_GB=1; fi
if (( SIZE_GB < 1 ));  then SIZE_GB=1;  fi
if (( SIZE_GB > 10 )); then SIZE_GB=10; fi

# 1) 解析目录与挂载信息（只读）
if ! DIR_ABS="$(realpath -e "$DIR" 2>/dev/null)"; then
  echo "ERROR: path not found: $DIR" >&2
  exit 1
fi

SOURCE="$(findmnt -T "$DIR_ABS" -no SOURCE || true)"
FSTYPE="$(findmnt -T "$DIR_ABS" -no FSTYPE || true)"
TARGET="$(findmnt -T "$DIR_ABS" -no TARGET || true)"

# 将 UUID=/LABEL= 映射到实际块设备（blkid 为只读）
DEV="$SOURCE"
if [[ "$DEV" =~ ^UUID= ]]; then
  DEV="$(blkid -U "${DEV#UUID=}" 2>/dev/null || true)"
elif [[ "$DEV" =~ ^LABEL= ]]; then
  DEV="$(blkid -L "${DEV#LABEL=}" 2>/dev/null || true)"
fi

echo "Path       : $DIR_ABS"
echo "Mount      : TARGET=$TARGET FSTYPE=$FSTYPE SOURCE=$SOURCE"
[[ -n "$DEV" ]] && echo "Device     : $DEV" || echo "Device     : (unknown from findmnt)"

# 2) 判断是否为网络/远程/特殊文件系统（只读）
NETWORK_FS_REGEX='^(nfs|cifs|smbfs|smb3|sshfs|ceph|glusterfs|lustre|afs|davfs|gcsfuse)$'
CLASSIFICATION="unknown"

if [[ "$FSTYPE" =~ $NETWORK_FS_REGEX ]]; then
  echo "Type       : Network/remote filesystem ($FSTYPE) — 性能取决于网络与后端存储"
  CLASSIFICATION="network_fs"
else
  # 3) 找到底层基础块设备（/dev/vdb1 -> vdb；/dev/mapper/lv -> vda/vdb 等）（只读）
  BASE_DEV=""
  if [[ -n "$DEV" && -e "$DEV" ]]; then
    cur="$DEV"
    for _ in {1..10}; do
      pk="$(lsblk -no PKNAME "$cur" 2>/dev/null | head -n1 || true)"
      if [[ -n "$pk" ]]; then
        cur="/dev/$pk"
      else
        base="$(basename "$cur")"
        BASE_DEV="${base%%[0-9]*}"
        break
      fi
    done
  fi

  if [[ -z "$BASE_DEV" ]]; then
    echo "Base Dev   : (unknown) 可能是 overlay/loop 等特殊文件系统"
    CLASSIFICATION="unknown"
  else
    echo "Base Dev   : $BASE_DEV"
    ROTA="$(cat "/sys/block/$BASE_DEV/queue/rotational" 2>/dev/null || echo "?")"
    LSBLK_LINE="$(lsblk -dn -o NAME,ROTA,MODEL,TRAN,SIZE "/dev/$BASE_DEV" 2>/dev/null || true)"
    MODEL="$(awk '{for (i=3;i<=NF-2;i++) printf (i==3?$i:" "$i)}' <<<"$LSBLK_LINE" 2>/dev/null || true)"
    TRAN="$(awk '{print $(NF-1)}' <<<"$LSBLK_LINE" 2>/dev/null || true)"
    SIZE="$(awk '{print $NF}' <<<"$LSBLK_LINE" 2>/dev/null || true)"

    echo "lsblk Info : ${LSBLK_LINE:-N/A}"
    [[ -n "$ROTA" ]] && echo "rotational : $ROTA (0=SSD, 1=HDD)" || true

    if [[ "$ROTA" == "0" ]]; then
      if [[ "$TRAN" == "nvme" ]]; then
        TYPE_STR="Local NVMe SSD (non-rotational)"
        CLASSIFICATION="nvme_ssd"
      elif [[ "$TRAN" == "sata" ]]; then
        TYPE_STR="Local SATA SSD (non-rotational)"
        CLASSIFICATION="sata_ssd"
      else
        TYPE_STR="Local SSD (non-rotational, bus=${TRAN:-unknown/virtio})"
        CLASSIFICATION="ssd_other"
      fi
    elif [[ "$ROTA" == "1" ]]; then
      TYPE_STR="HDD/rotational disk — 相对较慢"
      CLASSIFICATION="hdd"
    else
      TYPE_STR="Unknown (无法读取旋转标志)"
      CLASSIFICATION="unknown"
    fi

    VENDOR="$(tr -d '\n' < /sys/block/$BASE_DEV/device/vendor 2>/dev/null || true)"
    if [[ -n "$VENDOR" ]]; then
      echo "Vendor     : $VENDOR"
    fi

    echo "Type       : $TYPE_STR"
  fi
fi

# 4) 可选压测：仅在 RUN_BENCH=1 时执行；创建唯一临时文件并自动清理；写入前检查空间/可写性
if [[ "$RUN_BENCH" == "1" ]]; then
  if [[ ! -w "$DIR_ABS" ]]; then
    echo "Benchmark  : 目录不可写，跳过压测（不会写入任何文件）"
  else
    AVAIL_GB="$(df -BG --output=avail "$DIR_ABS" | tail -1 | tr -dc 0-9)"
    NEED_GB=$(( SIZE_GB + 1 )) # 预留 1GiB 余量
    if (( AVAIL_GB < NEED_GB )); then
      echo "Benchmark  : 可用空间 ${AVAIL_GB}GiB 不足以进行 ${SIZE_GB}GiB 压测，跳过（不会写入任何文件）"
    else
      TMPFILE="$(mktemp -p "$DIR_ABS" .disk_bench.XXXXXXXX.tmp)"
      CLEANED=0
      cleanup() { [[ $CLEANED -eq 1 ]] || rm -f "$TMPFILE" 2>/dev/null || true; CLEANED=1; }
      trap cleanup EXIT INT TERM

      echo "Benchmark  : 写入 ${SIZE_GB}GiB 测试文件（优先 direct I/O）..."
      if ! time dd if=/dev/zero of="$TMPFILE" bs=1G count="$SIZE_GB" oflag=direct conv=fsync status=progress 2>&1; then
        echo "Benchmark  : direct I/O 不被文件系统支持，回退为常规写入..."
        time dd if=/dev/zero of="$TMPFILE" bs=1G count="$SIZE_GB" conv=fsync status=progress 2>&1
      fi
      sync

      echo "Benchmark  : 顺序读取（优先 direct I/O）..."
      if ! time dd if="$TMPFILE" of=/dev/null bs=1G iflag=direct status=progress 2>&1; then
        echo "Benchmark  : direct I/O 不被文件系统支持，回退为常规读取..."
        time dd if="$TMPFILE" of=/dev/null bs=1G status=progress 2>&1
      fi

      cleanup
      trap - EXIT INT TERM
      echo "Benchmark  : 已清理临时文件"
    fi
  fi
fi

# 5) 总结（只读输出）
echo "Summary    :"
echo "- Path     : $DIR_ABS"
echo "- Mount    : $TARGET ($FSTYPE)"
echo "- Device   : ${DEV:-unknown}"
case "${CLASSIFICATION:-unknown}" in
  nvme_ssd)  echo "- Result   : NVMe SSD（最快，适合 checkpoint 落盘）" ;;
  sata_ssd|ssd_other) echo "- Result   : SSD（较快，通常足够）" ;;
  hdd)       echo "- Result   : HDD/旋转盘（较慢，建议将 ckpt_dir 放到更快的本地 SSD/NVMe）" ;;
  network_fs)echo "- Result   : 网络/远程文件系统（性能受网络与后端影响，checkpoint 可能引入明显停顿）" ;;
  *)         echo "- Result   : 未能可靠判定（可能是 overlay/loop/容器环境），可设 RUN_BENCH=1 做压测确认" ;;
esac
