# Lab journal

Dated log of decisions, problems, surprises and results. Newest entries at the top.

---

## 2026-12-14

- Project kick-off. Repository skeleton created; Python 3.12 + PyTorch 2.15 (CUDA 13.2) managed with uv.
- Environment check on RTX 5080 (`scripts/check_env.py`):
  - BF16 supported; matmul throughput ≈ 41 TFLOP/s FP32, 59 TF32, 119 BF16 (8192² matmul).
  - All SDPA backends available. Causal bf16 attention (B=8, H=12, T=1024, D=64):
    Flash 0.16 ms, cuDNN 0.19 ms, mem-efficient 0.30 ms, math 5.8 ms. Default dispatch picks Flash.
