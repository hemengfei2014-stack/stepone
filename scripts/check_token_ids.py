#!/usr/bin/env python3
import argparse
import json
from transformers import AutoTokenizer

def main():
    """
    用途:
      读取本地 Hugging Face 分词器目录，打印形如 {token: (id, encode_len_without_special_tokens)} 的结果。
      其中 encode_len_without_special_tokens 表示在 add_special_tokens=False 条件下对该 token 的分词长度。

    依赖:
      pip install transformers

    基本用法:
      python scripts/check_token_ids.py --tokenizer_dir ./tokens
      python scripts/check_token_ids.py --tokens '<pad>' 'opyright' '<user>'

    示例:
      1) 检查默认 tokens（项目常用的特殊标签）
         python scripts/check_token_ids.py

      2) 指定自定义的 tokens
         python scripts/check_token_ids.py --tokens '</s>' '<assistant>' '<image>'

      3) 指定分词器目录
         python scripts/check_token_ids.py --tokenizer_dir /path/to/tokenizer
    """
    parser = argparse.ArgumentParser(
        description=(
            "Print special token ids and encode lengths.\n\n"
            "This script loads a tokenizer from a local directory and prints a map:\n"
            "  {token: (id, encode_len_without_special_tokens)}\n"
            "where encode_len_without_special_tokens is computed with add_special_tokens=False."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python scripts/check_token_ids.py --tokenizer_dir ./tokens\n"
            "  python scripts/check_token_ids.py --tokens '<pad>' 'opyright' '<user>'\n"
            "  python scripts/check_token_ids.py --tokenizer_dir /path/to/tokenizer --tokens '</s>' '<assistant>'\n"
        ),
    )
    parser.add_argument(
        "--tokenizer_dir",
        type=str,
        default="./tokens/tokens_zh_llama/",
        help="Path to the tokenizer directory (default: ./tokens/tokens_zh_llama)",
    )
    parser.add_argument(
        "--tokens",
        nargs="*",
        default=[
            "</s>",
            "<pad>",
            "<unk>",
            "<think>",
            "</think>",
            "<answer>",
            "</answer>",
            "<system>",
            "<user>",
            "<assistant>",
            "<image>",
        ],
        help="Token strings to check",
    )
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    result = {
        x: (
            tok.convert_tokens_to_ids(x),
            len(tok.encode(x, add_special_tokens=False)),
        )
        for x in args.tokens
    }
    # 与终端中打印的风格接近：{token: (id, length)}
    print(result)

if __name__ == "__main__":
    main()