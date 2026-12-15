"""Environment sanity check: GPU, BF16 support and scaled_dot_product_attention backends.

Usage:
    uv run python scripts/check_env.py
"""

import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def report_device() -> None:
    section("Device")
    print(f"PyTorch:        {torch.__version__}")
    print(f"CUDA (wheels):  {torch.version.cuda}")
    print(f"cuDNN:          {torch.backends.cudnn.version()}")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU:            {props.name}")
    print(f"Compute cap.:   sm_{props.major}{props.minor}")
    print(f"VRAM:           {props.total_memory / 2**30:.1f} GiB")
    print(f"SMs:            {props.multi_processor_count}")


def check_bf16() -> None:
    section("BF16")
    print(f"torch.cuda.is_bf16_supported(): {torch.cuda.is_bf16_supported()}")

    # 1) A real BF16 matmul must run and stay numerically close to FP32.
    a = torch.randn(4096, 4096, device="cuda")
    b = torch.randn(4096, 4096, device="cuda")
    ref = a @ b
    out = (a.bfloat16() @ b.bfloat16()).float()
    rel_err = ((out - ref).norm() / ref.norm()).item()
    print(f"BF16 matmul relative error vs FP32: {rel_err:.2e} (expected ~1e-3)")

    # 2) autocast must actually produce BF16 tensors.
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        y = a @ b
    print(f"autocast output dtype: {y.dtype}")

    # 3) Rough throughput comparison (TFLOP/s) FP32 vs TF32 vs BF16.
    n, iters = 8192, 20
    flops = 2 * n**3 * iters
    for label, dtype, tf32 in [
        ("FP32", torch.float32, False),
        ("TF32", torch.float32, True),
        ("BF16", torch.bfloat16, False),
    ]:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        x = torch.randn(n, n, device="cuda", dtype=dtype)
        w = torch.randn(n, n, device="cuda", dtype=dtype)
        x @ w  # warmup
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            x @ w
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"  {label}: {flops / dt / 1e12:7.1f} TFLOP/s")
    torch.backends.cuda.matmul.allow_tf32 = False


def check_sdpa() -> None:
    section("scaled_dot_product_attention backends")
    print(f"flash enabled (global flag):         {torch.backends.cuda.flash_sdp_enabled()}")
    print(f"mem-efficient enabled (global flag): {torch.backends.cuda.mem_efficient_sdp_enabled()}")
    print(f"cuDNN enabled (global flag):         {torch.backends.cuda.cudnn_sdp_enabled()}")
    print(f"math enabled (global flag):          {torch.backends.cuda.math_sdp_enabled()}")

    # GPT-like shape: (batch, heads, seq_len, head_dim)
    B, H, T, D = 8, 12, 1024, 64
    q, k, v = (torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))

    # Force each backend in turn: if it cannot run these inputs, PyTorch raises.
    print(f"\nForcing each backend (B={B}, H={H}, T={T}, D={D}, bf16, causal):")
    ref = None
    for backend in [
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ]:
        try:
            with sdpa_kernel(backend):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(20):
                    F.scaled_dot_product_attention(q, k, v, is_causal=True)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) / 20 * 1e3
            if ref is None:
                ref = out.float()
            err = (out.float() - ref).abs().max().item()
            print(f"  {backend.name:20s} OK   {ms:6.3f} ms/call   max|diff| vs first: {err:.1e}")
        except RuntimeError as e:
            print(f"  {backend.name:20s} FAIL ({str(e).splitlines()[0][:70]})")

    # Which backend does PyTorch pick by default? Look at the kernel names in the profiler.
    print("\nDefault dispatch (kernels seen by the profiler):")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        F.scaled_dot_product_attention(q, k, v, is_causal=True)
        torch.cuda.synchronize()
    names = {evt.key for evt in prof.key_averages()}
    for name in sorted(names):
        print(f"  {name[:110]}")


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available.")
    report_device()
    check_bf16()
    check_sdpa()


if __name__ == "__main__":
    main()
