#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证本次重构是否正确：
1) utils.py 中已删除 get_*(pre|mid|cot|grpo|mix|dpo)_config 包装函数
2) 代码中所有调用均改为直接调用 _get_stage_config('<stage>')

运行：
    python verify_stage_configs.py
退出码：
    0 -> 全部通过
    1 -> 存在失败项
"""
from __future__ import annotations
import os
import re
import sys
import traceback
from typing import List, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
FORBIDDEN_FUNCS = [
    'get_pre_training_config',
    'get_mid_training_config',
    'get_cot_config',
    'get_grpo_config',
    'get_mix_config',
    'get_dpo_config',
    ]

SEARCH_PATTERN = re.compile(r"\bget_(pre|mid|cot|grpo|mix|dpo)_config\b")


def scan_codebase_forbidden_usages(root: str) -> List[Tuple[str, int, str]]:
    violations: List[Tuple[str, int, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        # 跳过常见的无关目录
        if any(skip in dirpath for skip in ['.git', '__pycache__', '.venv', 'venv', '.idea']):
            continue
        for fn in filenames:
            if not fn.endswith('.py'):
                continue
            file_path = os.path.join(dirpath, fn)
            if os.path.abspath(file_path) == os.path.abspath(__file__):
                continue
            try:
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    for lineno, line in enumerate(f, start=1):
                        if SEARCH_PATTERN.search(line):
                            violations.append((file_path, lineno, line.rstrip()))
            except Exception:
                traceback.print_exc()
    return violations


def check_utils_symbols() -> List[str]:
    msgs: List[str] = []
    try:
        import training.config_builders  # type: ignore
    except Exception as e:
        msgs.append(f"[FATAL] 无法导入 training.config_builders 模块: {e}")
        return msgs

    for name in FORBIDDEN_FUNCS:
        if hasattr(training.config_builders, name):
            msgs.append(f"[FAIL] training.config_builders 仍然存在符号: {name}")
    return msgs


def main() -> int:
    print('== 步骤1: 检查 utils 中的包装函数是否已移除 ==')
    msgs = check_utils_symbols()
    if msgs:
        for m in msgs:
            print(m)
    else:
        print('[OK] training.config_builders 中未发现任何已废弃的 get_*_config 符号')

    print('\n== 步骤2: 扫描代码库是否仍有 get_*_config 的使用 ==')
    violations = scan_codebase_forbidden_usages(PROJECT_ROOT)
    if violations:
        print(f"[FAIL] 发现 {len(violations)} 处遗留调用：")
        for path, lineno, content in violations:
            print(f"  - {path}:{lineno}: {content}")
    else:
        print('[OK] 未发现任何 get_*_config 的调用')

    failed = bool(msgs or violations)
    print('\n验证结果:', 'ALL PASSED' if not failed else 'SOME FAILED')
    return 0 if not failed else 1


if __name__ == '__main__':
    raise SystemExit(main())