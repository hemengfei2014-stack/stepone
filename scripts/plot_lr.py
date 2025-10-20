import re
import os
import argparse
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt


def parse_lr_log(log_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    解析 lr 日志，返回 (steps, lrs) 升序数组
    """
    step_list: List[int] = []
    lr_list: List[float] = []

    pattern = re.compile(r"step=(\d+),lr=([0-9eE\+\-\.]+)")
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = pattern.search(line)
            if not m:
                continue
            step = int(m.group(1))
            lr = float(m.group(2))
            step_list.append(step)
            lr_list.append(lr)

    if not step_list:
        raise ValueError(f"未从 {log_path} 解析到任何 step/lr 记录")

    steps = np.array(step_list, dtype=np.int64)
    lrs = np.array(lr_list, dtype=np.float64)

    # 保险起见按 step 排序
    order = np.argsort(steps)
    return steps[order], lrs[order]


def smooth_series(y: np.ndarray, window: int) -> np.ndarray:
    """
    简单移动平均平滑，window 需为奇数，window<=1 时返回原序列
    """
    if window is None or window <= 1:
        return y
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(y, kernel, mode="same")


def plot_lr_curve(steps: np.ndarray,
                  lrs: np.ndarray,
                  out_path: str,
                  smooth_window: int = 51,
                  dpi: int = 150):
    plt.figure(figsize=(10, 5))

    # 原始曲线
    plt.plot(steps, lrs, color="#1f77b4", alpha=0.35, linewidth=1.0, label="lr (raw)")

    # 平滑曲线
    lrs_smooth = smooth_series(lrs, smooth_window)
    if smooth_window and smooth_window > 1:
        plt.plot(steps, lrs_smooth, color="#d62728", linewidth=1.8,
                 label=f"lr (smoothed, window={smooth_window})")

    # 峰值位置（warmup 结束的近似分界）
    idx_max = int(np.argmax(lrs))
    step_peak = int(steps[idx_max])
    lr_peak = float(lrs[idx_max])
    plt.axvline(step_peak, color="#2ca02c", linestyle="--", linewidth=1.5,
                label=f"peak step ≈ {step_peak}, lr ≈ {lr_peak:.6g}")

    # 文本标注 warmup / cosine（近似）
    ymin, ymax = np.min(lrs), np.max(lrs)
    y_text = ymin + 0.85 * (ymax - ymin)
    plt.text(steps[0], y_text, "warmup (approx.) →", color="#2ca02c")
    plt.text(step_peak, y_text, "cosine decay (approx.) →", color="#2ca02c")

    plt.title("Learning Rate Schedule")
    plt.xlabel("Global Step")
    plt.ylabel("LR")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    # 保存与展示
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.savefig(out_path, dpi=dpi)
        print(f"LR 曲线已保存到: {out_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot LR curve from log/lr.txt")
    parser.add_argument("--log", default="log/lr.txt", help="lr 日志路径，默认 log/lr.txt")
    parser.add_argument("--out", default="log/lr_curve.png", help="输出图片路径，默认 log/lr_curve.png")
    parser.add_argument("--smooth", type=int, default=51,
                        help="平滑窗口(奇数，0表示不平滑)，默认 51")
    parser.add_argument("--dpi", type=int, default=150, help="保存图片 dpi，默认 150")
    args = parser.parse_args()

    steps, lrs = parse_lr_log(args.log)
    plot_lr_curve(steps, lrs, out_path=args.out, smooth_window=args.smooth, dpi=args.dpi)


if __name__ == "__main__":
    main()