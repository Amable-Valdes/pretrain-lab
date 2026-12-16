# Lab journal

Dated log of decisions, problems, surprises and results. Newest entries at the top.

---

## 2026-12-16

- Tokenizer: GPT-2 BPE via `tiktoken` (`vocab_size = 50257`). Rationale to be recorded in
  `docs/decisions/0001-tokenizer.md`.
- **Vocab padding micro-benchmark** (`scripts/bench_vocab_padding.py`). Question: does padding
  the vocabulary from 50257 to 50304 (a multiple of 64) speed up the LM head?
  - Setup: RTX 5080, torch 2.15.0+cu132. Isolated LM head only: `hidden @ W.T` under BF16 autocast
    plus FP32 cross-entropy, forward + backward. 8192 tokens/step (batch 16 × seq 512).
    Median of 100 iterations (after 20 warmup), median of 3 repeats.
  - Results:

    | d_model | 50257 (ms) | 50304 (ms) | Speedup |
    |---|---|---|---|
    | 256 | 31.2 | 25.6 | 1.22× |
    | 384 | 36.9 | 28.3 | 1.30× |
    | 768 | 54.9 | 36.6 | 1.50× |

  - Interpretation: 50257 is odd, so the weight matrix rows are not aligned to the sizes
    tensor-core kernels expect; cuBLAS falls back to less efficient kernels. 50304 = 786 × 64
    keeps every dimension aligned. The gain grows with `d_model` because the matmul's share of
    the LM-head time grows (the cross-entropy over 8192 × 50k logits is a fixed cost).
  - Limitations: LM head in isolation. The end-to-end speedup of a full training step will be
    smaller, diluted by attention/MLP time. **To re-measure once the full GPT trains.**
  - Decision: pad `vocab_size` to 50304. The 47 extra rows are never targets; the model learns
    to assign them ~zero probability.

## 2026-12-14

- Project kick-off. Repository skeleton created; Python 3.12 + PyTorch 2.15 (CUDA 13.2) managed with uv.
- Environment check on RTX 5080 (`scripts/check_env.py`):
  - BF16 supported; matmul throughput ≈ 41 TFLOP/s FP32, 59 TF32, 119 BF16 (8192² matmul).
  - All SDPA backends available. Causal bf16 attention (B=8, H=12, T=1024, D=64):
    Flash 0.16 ms, cuDNN 0.19 ms, mem-efficient 0.30 ms, math 5.8 ms. Default dispatch picks Flash.
