#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用途:
  从 Hugging Face 模型仓库或本地模型目录中，收集 Qwen 的分词器资产，固化到本地目录，
  并按项目需要补齐/注册特殊 token（pad/unk/eos 和 additional_special_tokens），
  以便后续可以用一行 AutoTokenizer.from_pretrained(local_dir) 加载。

依赖:
  pip install transformers huggingface_hub

基本用法:
    确保能访问 Hugging Face Hub，必要时先登录 token:
    huggingface-cli login
    
  1) 在线从 Hub 下载 Qwen/Qwen2-7B 的分词器资产并固化到 ./tokens/tokens_qwen
     python scripts/build_qwen_tokenizer_dir.py --base Qwen/Qwen2-7B --out ./tokens/tokens_qwen

  2) 使用本地已下载好的模型目录（例如 /path/to/Qwen2-7B）
     python scripts/build_qwen_tokenizer_dir.py --base /path/to/Qwen2-7B --out ./tokens/tokens_qwen

  3) 指定自定义的特殊 token（默认已包含项目常用列表）
     python scripts/build_qwen_tokenizer_dir.py --project-tokens "<pad>" "<unk>" "<user>" "<assistant>"

  4) 指定 pad/unk/eos 的绑定文本
     python scripts/build_qwen_tokenizer_dir.py --pad-token "<pad>" --unk-token "<unk>" --eos-token "</s>"

环境变量（可选）:
  - HF_TOKEN:       访问私有仓库或提速时的 Hugging Face Token
  - HF_ENDPOINT:    若使用镜像（如 https://hf-mirror.com）
  - HF_HOME:        本地缓存目录
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AddedToken


ALLOW_PATTERNS = [
    # 通用 fast/slow 可能涉及的文件
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "spiece.model",
]


def is_local_dir(p: str) -> bool:
    return Path(p).expanduser().resolve().is_dir()


def resolve_base_dir(base: str, offline: bool = False) -> Path:
    """
    - 若 base 是本地目录，直接返回
    - 否则认为是 Hub 仓库 ID，用 snapshot_download 仅下载 tokenizer 相关文件，返回本地缓存目录
    """
    if is_local_dir(base):
        return Path(base).expanduser().resolve()

    # Hub 下载
    print(f"[INFO] Downloading tokenizer assets from Hub repo: {base}")
    cache_dir = snapshot_download(
        repo_id=base,
        allow_patterns=ALLOW_PATTERNS,
        local_files_only=offline,  # 若指定 offline=True 则不触发网络
        # 下面两个参数避免生成软链接，便于后面复制
        local_dir=None,
        local_dir_use_symlinks=False,
        token=os.environ.get("HF_TOKEN", None),
        resume_download=True,
    )
    return Path(cache_dir).resolve()


def copy_tokenizer_files(src_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in ALLOW_PATTERNS:
        src = src_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)
            copied.append(name)
    if not copied:
        raise FileNotFoundError(
            f"No tokenizer files found in {src_dir}. Expected one of: {', '.join(ALLOW_PATTERNS)}"
        )
    print(f"[INFO] Copied files: {copied}")


def unique_keep_order(seq):
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Build a local Qwen tokenizer directory with project special tokens.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/build_qwen_tokenizer_dir.py --base Qwen/Qwen2-7B --out ./tokens/tokens_qwen\n"
            "  python scripts/build_qwen_tokenizer_dir.py --base /path/to/Qwen2-7B --out ./tokens/tokens_qwen\n"
            "  python scripts/build_qwen_tokenizer_dir.py --out ./tokens/tokens_qwen "
            "--project-tokens '<pad>' '<unk>' '<user>' '<assistant>'\n"
        ),
    )
    parser.add_argument("--base", type=str, default=os.environ.get("QWEN_BASE_MODEL", "Qwen/Qwen2-7B"),
                        help="Hugging Face repo id or a local model directory (default: Qwen/Qwen2-7B)")
    parser.add_argument("--out", type=str, default=os.environ.get("QWEN_OUT_DIR", "./tokens/tokens_qwen"),
                        help="Output tokenizer dir (default: ./tokens/tokens_qwen)")
    parser.add_argument("--offline", action="store_true",
                        help="Use local cache only when downloading from Hub (no network)")
    parser.add_argument("--pad-token", type=str, default="<pad>", help="pad_token string")
    parser.add_argument("--unk-token", type=str, default="<unk>", help="unk_token string")
    parser.add_argument("--eos-token", type=str, default="</s>", help="eos_token string")
    parser.add_argument(
        "--project-tokens",
        nargs="*",
        default=[
            "<pad>",
            "<unk>",
            "<user>",
            "<assistant>",
            "<think>",
            "</think>",
            "<system>",
            "<answer>",
            "</answer>",
            "<image>",
            "<unuse_token_1>",
            "<unuse_token_2>",
        ],
        help="Additional special tokens to register",
    )
    args = parser.parse_args()

    base_dir = resolve_base_dir(args.base, offline=args.offline)
    out_dir = Path(args.out).expanduser().resolve()

    print(f"[INFO] Base dir resolved: {base_dir}")
    print(f"[INFO] Output dir: {out_dir}")

    # 1) 复制 tokenizer 相关文件到输出目录
    copy_tokenizer_files(base_dir, out_dir)

    # 2) 在本地目录加载分词器（不触发网络），并注册项目特殊 token
    try:
        tok = AutoTokenizer.from_pretrained(out_dir, local_files_only=True, use_fast=True)
    except Exception as e:
        print("[WARN] Fast load failed, retry without forcing fast:", repr(e))
        tok = AutoTokenizer.from_pretrained(out_dir, local_files_only=True)

    # 收集要注册的特殊 token（去重保序）
    specials = unique_keep_order(
        [args.pad_token, args.unk_token] + args.project_tokens + [args.eos_token]
    )

    # 仅为未知的 token 追加注册，避免重复
    to_add = []
    for s in specials:
        # transformers 的 AddedToken 可以控制空白行为，保持与项目一致
        to_add.append(AddedToken(s, lstrip=False, rstrip=False, special=True))

    # 注册 additional_special_tokens（不会影响 pad/unk/eos 的“角色绑定”，只声明它们为特殊 token）
    # 注意：pad/unk/eos 的角色绑定在下面单独设置
    num_added = tok.add_special_tokens({"additional_special_tokens": to_add}, replace_additional_special_tokens=False)
    print(f"[INFO] add_special_tokens: added {num_added} new tokens")

    # 3) 设置角色绑定
    tok.pad_token = args.pad_token
    tok.unk_token = args.unk_token
    tok.eos_token = args.eos_token

    # 4) 保存到输出目录（会写入 tokenizer_config.json / special_tokens_map.json / added_tokens.json 等）
    tok.save_pretrained(out_dir)
    print(f"[INFO] Saved tokenizer to: {out_dir}")

    # 5) 简单校验：打印若干关键 token 的 id 与分词长度
    check_list = unique_keep_order(
        ["</s>", args.pad_token, args.unk_token] + args.project_tokens
    )
    summary = {
        x: (tok.convert_tokens_to_ids(x), len(tok.encode(x, add_special_tokens=False)))
        for x in check_list
    }
    print("[INFO] Quick check:", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()