#!/usr/bin/env python3
"""
Verify whether Flash Attention is available and being executed for given shapes/dtype.

Usage examples (run on your GPU machine):
  python scripts/verify_flash_attention.py --dtype bf16 --heads 16 --head-dim 64 --seq 1024
  python scripts/verify_flash_attention.py --dtype fp16 --heads 24 --head-dim 64 --seq 2048 --profile

This script tries three modes:
  - flash_only: allow only FLASH_ATTENTION backend
  - efficient_only: allow only EFFICIENT_ATTENTION backend
  - math_only: allow only MATH backend

If flash_only succeeds, your setup supports Flash Attention for the provided shapes/dtype.
Optionally, --profile prints the top CUDA kernels to help confirm backend.
"""

import argparse
import time
import sys

import torch
import torch.nn.functional as F


def has_new_sdpa_api() -> bool:
    return hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel")


def sdpa_ctx(mode: str):
    """Return a context manager that restricts SDPA backends according to mode.

    For PyTorch>=2.3, uses torch.nn.attention.sdpa_kernel([...]).
    For older versions, uses torch.backends.cuda.sdp_kernel(enable_* flags).
    """
    if has_new_sdpa_api():
        back = torch.nn.attention.SDPBackend
        if mode == "flash_only":
            allowed = [back.FLASH_ATTENTION]
        elif mode == "efficient_only":
            allowed = [back.EFFICIENT_ATTENTION]
        elif mode == "math_only":
            allowed = [back.MATH]
        elif mode == "all":
            allowed = [back.FLASH_ATTENTION, back.EFFICIENT_ATTENTION, back.MATH]
        else:
            raise ValueError(f"Unknown mode: {mode}")
        return torch.nn.attention.sdpa_kernel(allowed)
    else:
        # Old API (PyTorch<2.3). We approximate backend selection via flags.
        if mode == "flash_only":
            return torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=False)
        elif mode == "efficient_only":
            return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=False, enable_mem_efficient=True)
        elif mode == "math_only":
            return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False)
        elif mode == "all":
            return torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True)
        else:
            raise ValueError(f"Unknown mode: {mode}")


def parse_dtype(s: str):
    s = s.lower()
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp16", "float16", "half"):
        return torch.float16
    if s in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported dtype: {s}")


def run_once(q, k, v, mode: str, dropout_p: float = 0.0):
    ok = True
    err = None
    t0 = time.time()
    try:
        with sdpa_ctx(mode):
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, attn_mask=None)
        torch.cuda.synchronize()
    except Exception as e:
        ok = False
        err = e
    dt_ms = (time.time() - t0) * 1000.0
    print(f"[{mode}] ok={ok}, time={dt_ms:.2f} ms")
    if err is not None:
        print(f"  error: {err}")
    return ok, dt_ms


def maybe_profile(q, k, v):
    try:
        from torch.profiler import profile, ProfilerActivity
    except Exception as e:
        print(f"[profile] torch.profiler not available: {e}")
        return
    with sdpa_ctx("flash_only"):
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, attn_mask=None)
            torch.cuda.synchronize()
    try:
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))
    except Exception as e:
        print(f"[profile] printing averages failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Verify Flash Attention availability/execution")
    parser.add_argument("--batch", type=int, default=1, help="batch size")
    parser.add_argument("--heads", type=int, default=16, help="number of attention heads")
    parser.add_argument("--seq", type=int, default=1024, help="sequence length")
    parser.add_argument("--head-dim", type=int, default=64, help="per-head dimension (D)")
    parser.add_argument("--dtype", type=str, default="bf16", help="dtype: bf16|fp16|fp32")
    parser.add_argument("--profile", action="store_true", help="run CUDA profiler for flash_only")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA/GPU is not available. Please run this on your GPU machine.")
        sys.exit(1)

    device = "cuda"
    dtype = parse_dtype(args.dtype)

    B, H, S, D = args.batch, args.heads, args.seq, args.head_dim
    print(f"Config: batch={B}, heads={H}, seq={S}, head_dim={D}, dtype={dtype}")

    # Generate random Q/K/V tensors
    q = torch.randn(B, H, S, D, device=device, dtype=dtype).contiguous()
    k = torch.randn(B, H, S, D, device=device, dtype=dtype).contiguous()
    v = torch.randn(B, H, S, D, device=device, dtype=dtype).contiguous()

    # Try different backend restrictions
    ok_flash, _ = run_once(q, k, v, mode="flash_only", dropout_p=0.0)
    run_once(q, k, v, mode="efficient_only", dropout_p=0.0)
    run_once(q, k, v, mode="math_only", dropout_p=0.0)

    if ok_flash:
        print("Flash Attention: AVAILABLE and EXECUTED for provided shapes/dtype.")
    else:
        print("Flash Attention: NOT AVAILABLE or NOT SELECTED for provided shapes/dtype.")
        print("Hints: use bf16/fp16, head_dim<=128 (multiple of 8), PyTorch>=2.3, standard masks.")

    if args.profile and ok_flash:
        print("\n[Profiler] Top kernels for flash_only:")
        maybe_profile(q, k, v)


if __name__ == "__main__":
    main()