#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import argparse
from datetime import datetime
import math

"""
日志解析与绘图（支持旧/新两种 KL 格式）。
为降低依赖，matplotlib 在绘图函数内部延迟导入。
"""

# 旧格式：... loss: X, kl_div: Y
LOG_PATTERN_OLD = re.compile(
    r'\[(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]\s*'
    r'epoch:\s*(?P<epoch>\d+),\s*'
    r'(?:file:\s*(?P<file_idx>\d+)/(\d+),\s*)?'
    r'batch:\s*(?P<batch>\d+)/(\d+),\s*'
    r'(?:grpo_step=\d+,\s*)?'
    r'loss:\s*(?P<loss>[-+]?\d+(?:\.\d+)?)'
    r'(?:\s*,\s*kl_div:\s*(?P<kl_div>[-+]?\d+(?:\.\d+)?))?'
)

# 新格式：... loss: X, kl_chosen: A, kl_rejected: B （二者可选）
LOG_PATTERN_NEW = re.compile(
    r'\[(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]\s*'
    r'epoch:\s*(?P<epoch>\d+),\s*'
    r'(?:file:\s*(?P<file_idx>\d+)/(\d+),\s*)?'
    r'batch:\s*(?P<batch>\d+)/(\d+),\s*'
    r'(?:grpo_step=\d+,\s*)?'
    r'loss:\s*(?P<loss>[-+]?\d+(?:\.\d+)?)'
    r'(?:\s*,\s*kl_chosen:\s*(?P<kl_chosen>[-+]?\d+(?:\.\d+)?))?'
    r'(?:\s*,\s*kl_rejected:\s*(?P<kl_rejected>[-+]?\d+(?:\.\d+)?))?'
)

def parse_log(log_path):
    steps = []
    epochs = []
    files = []
    batches = []
    times = []
    losses = []
    kl_divs = []
    kl_chosen = []
    kl_rejected = []

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            # 先判断是否为新格式（包含 kl_chosen/kl_rejected）
            if ("kl_chosen:" in line) or ("kl_rejected:" in line):
                m = LOG_PATTERN_NEW.search(line)
            else:
                m = LOG_PATTERN_OLD.search(line)
            if not m:
                continue
            ts = m.group("ts")
            epoch = int(m.group("epoch"))
            file_idx = m.group("file_idx")
            file_idx = int(file_idx) if file_idx is not None else None
            batch = int(m.group("batch"))
            loss = float(m.group("loss"))

            # KL（旧/新格式）可选
            kl_div_str = m.groupdict().get("kl_div")
            kl_chosen_str = m.groupdict().get("kl_chosen")
            kl_rejected_str = m.groupdict().get("kl_rejected")

            kl_div = float(kl_div_str) if kl_div_str is not None else None
            kl_c = float(kl_chosen_str) if kl_chosen_str is not None else None
            kl_r = float(kl_rejected_str) if kl_rejected_str is not None else None

            steps.append(len(steps))  # 以出现顺序为 x 轴步数
            epochs.append(epoch)
            files.append(file_idx)
            batches.append(batch)
            try:
                times.append(datetime.strptime(ts, "%Y-%m-%d %H:%M:%S"))
            except Exception:
                times.append(None)
            losses.append(loss)
            kl_divs.append(kl_div)
            kl_chosen.append(kl_c)
            kl_rejected.append(kl_r)

    return {
        "steps": steps,
        "epochs": epochs,
        "files": files,
        "batches": batches,
        "times": times,
        "losses": losses,
        "kl_divs": kl_divs,
        "kl_chosen": kl_chosen,
        "kl_rejected": kl_rejected,
    }

def ema_smooth(values, alpha=0.1):
    if not values:
        return []
    s = []
    ema = values[0]
    for v in values:
        ema = alpha * v + (1 - alpha) * ema
        s.append(ema)
    return s

def save_csv(series, out_csv):
    # 轻量 CSV 导出（避免依赖 pandas）
    with open(out_csv, "w", encoding="utf-8") as fw:
        fw.write("step,epoch,file_idx,batch,timestamp,loss,kl_div,kl_chosen,kl_rejected\n")
        for i in range(len(series["steps"])):
            ts = series["times"][i].strftime("%Y-%m-%d %H:%M:%S") if series["times"][i] else ""
            kl_div = series["kl_divs"][i] if series["kl_divs"][i] is not None else ""
            kl_c = series["kl_chosen"][i] if series["kl_chosen"][i] is not None else ""
            kl_r = series["kl_rejected"][i] if series["kl_rejected"][i] is not None else ""
            fw.write("{},{},{},{},{},{},{}\n".format(
                series["steps"][i],
                series["epochs"][i],
                "" if series["files"][i] is None else series["files"][i],
                series["batches"][i],
                ts,
                series["losses"][i] if series["losses"][i] is not None else "",
                kl_div,
                kl_c,
                kl_r
            ))

def plot_loss(series, out_png, alpha=0.1, title="Loss Curve"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = series["steps"]
    losses = series["losses"]
    if not steps:
        raise RuntimeError("未在日志中解析到任何 loss 行，请确认日志格式是否与训练输出一致。")

    plt.figure(figsize=(12, 6), dpi=120)
    plt.plot(steps, losses, color="#66a3ff", linewidth=0.8, alpha=0.6, label="Loss (raw)")

    if alpha is not None and alpha > 0 and alpha < 1:
        smooth = ema_smooth(losses, alpha=alpha)
        plt.plot(steps, smooth, color="#ff7043", linewidth=2.0, label=f"EMA (alpha={alpha})")

    plt.title(title)
    plt.xlabel("Step (log lines with loss)")
    plt.ylabel("Loss")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()

def plot_kl_divergence(series, out_png, alpha=0.1, title="KL Divergence Curve"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = series["steps"]
    kl_divs = series.get("kl_divs", [])
    kl_chosen = series.get("kl_chosen", [])
    kl_rejected = series.get("kl_rejected", [])

    # 判定可用数据：优先绘制新格式（chosen/rejected），否则绘制旧格式（kl_div）
    valid_chosen = [i for i, v in enumerate(kl_chosen) if v is not None]
    valid_rejected = [i for i, v in enumerate(kl_rejected) if v is not None]
    use_new = bool(valid_chosen or valid_rejected)

    plt.figure(figsize=(12, 6), dpi=120)
    if use_new:
        if valid_chosen:
            steps_c = [steps[i] for i in valid_chosen]
            vals_c = [kl_chosen[i] for i in valid_chosen]
            plt.plot(steps_c, vals_c, color="#4caf50", linewidth=0.8, alpha=0.6, label="KL chosen (raw)")
            if alpha is not None and 0 < alpha < 1:
                smooth = ema_smooth(vals_c, alpha=alpha)
                plt.plot(steps_c, smooth, color="#43a047", linewidth=2.0, label=f"KL chosen EMA (alpha={alpha})")
        if valid_rejected:
            steps_r = [steps[i] for i in valid_rejected]
            vals_r = [kl_rejected[i] for i in valid_rejected]
            plt.plot(steps_r, vals_r, color="#ff9800", linewidth=0.8, alpha=0.6, label="KL rejected (raw)")
            if alpha is not None and 0 < alpha < 1:
                smooth = ema_smooth(vals_r, alpha=alpha)
                plt.plot(steps_r, smooth, color="#fb8c00", linewidth=2.0, label=f"KL rejected EMA (alpha={alpha})")
        if not (valid_chosen or valid_rejected):
            print("警告：未找到任何 KL（chosen/rejected）数据，跳过绘制")
            return False
    else:
        valid_old = [i for i, v in enumerate(kl_divs) if v is not None]
        if not valid_old:
            print("警告：未找到任何 KL 散度数据，跳过绘制")
            return False
        steps_o = [steps[i] for i in valid_old]
        vals_o = [kl_divs[i] for i in valid_old]
        plt.plot(steps_o, vals_o, color="#4caf50", linewidth=0.8, alpha=0.6, label="KL Divergence (raw)")
        if alpha is not None and 0 < alpha < 1:
            smooth = ema_smooth(vals_o, alpha=alpha)
            plt.plot(steps_o, smooth, color="#ff9800", linewidth=2.0, label=f"EMA (alpha={alpha})")

    plt.title(title)
    plt.xlabel("Step (log lines with KL divergence)")
    plt.ylabel("KL Divergence")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()
    return True

def plot_combined(series, loss_out_png, kl_out_png, alpha=0.1):
    """绘制组合图表：loss和KL散度在同一图中"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = series["steps"]
    losses = series["losses"]
    kl_divs = series["kl_divs"]

    if not steps:
        raise RuntimeError("未在日志中解析到任何 loss 行，请确认日志格式是否与训练输出一致。")

    # 创建子图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), dpi=120, sharex=True)

    # 绘制Loss曲线
    ax1.plot(steps, losses, color="#66a3ff", linewidth=0.8, alpha=0.6, label="Loss (raw)")
    if alpha is not None and alpha > 0 and alpha < 1:
        smooth = ema_smooth(losses, alpha=alpha)
        ax1.plot(steps, smooth, color="#ff7043", linewidth=2.0, label=f"EMA (alpha={alpha})")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve")
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend()

    # 绘制KL散度曲线
    kl_chosen = series.get("kl_chosen", [])
    kl_rejected = series.get("kl_rejected", [])
    valid_chosen = [i for i, v in enumerate(kl_chosen) if v is not None]
    valid_rejected = [i for i, v in enumerate(kl_rejected) if v is not None]
    if valid_chosen:
        steps_c = [steps[i] for i in valid_chosen]
        vals_c = [kl_chosen[i] for i in valid_chosen]
        ax2.plot(steps_c, vals_c, color="#4caf50", linewidth=0.8, alpha=0.6, label="KL chosen (raw)")
        if alpha is not None and 0 < alpha < 1:
            smooth = ema_smooth(vals_c, alpha=alpha)
            ax2.plot(steps_c, smooth, color="#43a047", linewidth=2.0, label=f"KL chosen EMA (alpha={alpha})")
    if valid_rejected:
        steps_r = [steps[i] for i in valid_rejected]
        vals_r = [kl_rejected[i] for i in valid_rejected]
        ax2.plot(steps_r, vals_r, color="#ff9800", linewidth=0.8, alpha=0.6, label="KL rejected (raw)")
        if alpha is not None and 0 < alpha < 1:
            smooth = ema_smooth(vals_r, alpha=alpha)
            ax2.plot(steps_r, smooth, color="#fb8c00", linewidth=2.0, label=f"KL rejected EMA (alpha={alpha})")
    if not (valid_chosen or valid_rejected):
        valid_old = [i for i, v in enumerate(kl_divs) if v is not None]
        if valid_old:
            steps_o = [steps[i] for i in valid_old]
            vals_o = [kl_divs[i] for i in valid_old]
            ax2.plot(steps_o, vals_o, color="#4caf50", linewidth=0.8, alpha=0.6, label="KL Divergence (raw)")
            if alpha is not None and 0 < alpha < 1:
                smooth = ema_smooth(vals_o, alpha=alpha)
                ax2.plot(steps_o, smooth, color="#ff9800", linewidth=2.0, label=f"EMA (alpha={alpha})")

    ax2.set_xlabel("Step")
    ax2.set_ylabel("KL Divergence")
    ax2.set_title("KL Divergence Curve")
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(loss_out_png.replace('.png', '_combined.png'))
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Parse loss from log and draw curve.")
    parser.add_argument("--log", default="log/log.txt", help="日志路径，默认 log/log.txt")
    parser.add_argument("--outdir", default="log", help="输出目录（PNG/CSV），默认 log/")
    parser.add_argument("--ema", type=float, default=0.1, help="EMA 平滑系数 alpha，默认 0.1；设为 0 关闭平滑")
    parser.add_argument("--title", default="Loss Curve", help="图标题")
    parser.add_argument("--plot-kl", action="store_true", help="同时绘制 KL 散度曲线")
    parser.add_argument("--plot-combined", action="store_true", help="绘制组合图表（loss + KL divergence）")
    args = parser.parse_args()

    log_path = args.log
    outdir = args.outdir

    if not os.path.isfile(log_path):
        raise FileNotFoundError(f"未找到日志文件：{log_path}")

    os.makedirs(outdir, exist_ok=True)
    series = parse_log(log_path)

    # 导出 CSV
    out_csv = os.path.join(outdir, "loss_series.csv")
    save_csv(series, out_csv)

    # 绘制Loss曲线
    out_png = os.path.join(outdir, "loss_curve.png")
    ema_alpha = None if args.ema <= 0 or args.ema >= 1 else args.ema
    plot_loss(series, out_png, alpha=ema_alpha, title=args.title)

    # 绘制KL散度曲线（如果请求）
    kl_plotted = False
    if args.plot_kl or args.plot_combined:
        out_kl_png = os.path.join(outdir, "kl_divergence_curve.png")
        kl_plotted = plot_kl_divergence(series, out_kl_png, alpha=ema_alpha, title="KL Divergence Curve")

    # 绘制组合图表（如果请求）
    if args.plot_combined:
        plot_combined(series, out_png, out_kl_png, alpha=ema_alpha)

    # 打印摘要
    losses = series["losses"]
    kl_divs = [kl for kl in series["kl_divs"] if kl is not None]
    kl_chosen = [kl for kl in series.get("kl_chosen", []) if kl is not None]
    kl_rejected = [kl for kl in series.get("kl_rejected", []) if kl is not None]

    msg = [
        f"解析到 {len(losses)} 条 loss 记录",
        f"初始loss: {losses[0]:.4f}, 最后loss: {losses[-1]:.4f}",
        f"最小loss:  {min(losses):.4f}, 最大loss: {max(losses):.4f}",
        f"曲线保存:   {out_png}",
        f"数据导出:   {out_csv}",
    ]

    if kl_chosen or kl_rejected or kl_divs:
        if kl_chosen:
            msg.extend([
                f"KL(chosen)记录: {len(kl_chosen)} 条",
                f"初始KL(chosen): {kl_chosen[0]:.6f}, 最后KL(chosen): {kl_chosen[-1]:.6f}",
                f"最小KL(chosen): {min(kl_chosen):.6f}, 最大KL(chosen): {max(kl_chosen):.6f}",
            ])
        if kl_rejected:
            msg.extend([
                f"KL(rejected)记录: {len(kl_rejected)} 条",
                f"初始KL(rejected): {kl_rejected[0]:.6f}, 最后KL(rejected): {kl_rejected[-1]:.6f}",
                f"最小KL(rejected): {min(kl_rejected):.6f}, 最大KL(rejected): {max(kl_rejected):.6f}",
            ])
        if (not kl_chosen and not kl_rejected) and kl_divs:
            msg.extend([
                f"KL散度记录: {len(kl_divs)} 条",
                f"初始KL散度: {kl_divs[0]:.6f}, 最后KL散度: {kl_divs[-1]:.6f}",
                f"最小KL散度: {min(kl_divs):.6f}, 最大KL散度: {max(kl_divs):.6f}",
            ])
        if kl_plotted:
            msg.append(f"KL散度曲线: {os.path.join(outdir, 'kl_divergence_curve.png')}")
        if args.plot_combined:
            msg.append(f"组合图表: {os.path.join(outdir, 'loss_curve_combined.png')}")
    else:
        msg.append("未找到 KL 散度数据")

    print("\n".join(msg))

if __name__ == "__main__":
    main()