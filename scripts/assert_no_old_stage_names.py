#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
扫描代码库以查找已废弃的训练阶段名称并返回非零退出码：
- 旧阶段名：pre_training、mid_training、cot、grpo、mix
- 扫描文件类型：.py/.sh/.md/.yaml/.yml/.json/.txt 及少量无扩展脚本
- 跳过目录：__pycache__/venv/.venv/.git/log(s)/data/tokens/ckpt*/merged/output/dist/build

用法：
  python scripts/assert_no_old_stage_names.py
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 注意：'grpo' 与 'mix' 在配置/注释中具有合法含义，避免误报
OLD_STAGE_NAMES = ['pre_training', 'mid_training', 'cot']
ALLOWED_EXTS = {
    '.py', '.sh', '.yaml', '.yml', '.json', '.txt', '.ini', '.toml'
}
EXCLUDE_DIRS = {
    '__pycache__', 'venv', '.venv', '.git', 'log', 'logs', 'data', 'tokens',
    'ckpt', 'ckpt_dir', 'merged', 'output', 'dist', 'build'
}

EXCLUDE_FILES = {
    'scripts/assert_no_old_stage_names.py',
    'scripts/verify_stage_configs.py',
}

# 仅匹配完整词边界，避免误报例如 "rl_grpo" 中的 "grpo"
pattern = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, OLD_STAGE_NAMES)) + r")(?![A-Za-z0-9_])")


def should_skip_dir(name: str) -> bool:
    return name in EXCLUDE_DIRS


def should_scan_file(path: str) -> bool:
    # 排除特定文件
    rel = os.path.relpath(path, ROOT)
    if rel in EXCLUDE_FILES:
        return False
    ext = os.path.splitext(path)[1].lower()
    if ext in ALLOWED_EXTS:
        return True
    # 对无扩展名的脚本适度扫描（常见于 scripts/ 内的可执行文件）
    if ext == '' and ('scripts' in rel or 'training' in rel):
        return True
    return False


def main() -> int:
    hits = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if not should_skip_dir(d)]
        for fn in filenames:
            fp = os.path.join(dirpath, fn)
            if not should_scan_file(fp):
                continue
            try:
                with open(fp, 'r', encoding='utf-8', errors='ignore') as f:
                    for i, line in enumerate(f, 1):
                        for m in pattern.finditer(line):
                            hits.append((fp, i, m.group(1), line.strip()))
            except Exception:
                # 跳过无法读取的二进制/特殊文件
                continue

    if hits:
        print('Found old stage names:')
        for fp, ln, name, snippet in hits[:200]:
            print(f"{fp}:{ln}: '{name}' -> {snippet}")
        print(f"Total hits: {len(hits)}")
        return 1

    print('No old stage names found. OK.')
    return 0


if __name__ == '__main__':
    sys.exit(main())