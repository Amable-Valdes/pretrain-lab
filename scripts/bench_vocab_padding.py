"""Micro-benchmark: does padding the vocabulary to a multiple of 64 speed up the LM head?

Isolates the only part of a GPT whose cost depends on vocab size: the output projection
(hidden -> logits) plus cross-entropy, forward and backward, in BF16 autocast.

Usage:
    uv run python scripts/bench_vocab_padding.py
"""

import argparse
import statistics
import time

import torch
import torch.nn.functional as F

GPT2_VOCAB = 50257
REAL_VOCAB = GPT2_VOCAB  # targets only ever use the real token ids


def bench(vocab_size: int, n_tokens: int, d_model: int, iters: int, warmup: int) -> list[float]:
    torch.manual_seed(0)
    hidden = torch.randn(n_tokens, d_model, device="cuda", requires_grad=True)
    weight = torch.nn.Parameter(torch.randn(vocab_size, d_model, device="cuda") * 0.02)
    targets = torch.randint(0, REAL_VOCAB, (n_tokens,), device="cuda")

    def step() -> None:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = hidden @ weight.t()
        loss = F.cross_entropy(logits.float(), targets)
        loss.backward()
        hidden.grad = None
        weight.grad = None

    for _ in range(warmup):
        step()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return times


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-tokens", type=int, default=16 * 512, help="batch_size * seq_len")
    parser.add_argument("--d-model", type=int, nargs="+", default=[256, 384, 768])
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__}")
    print(f"tokens/step = {args.n_tokens}, iters = {args.iters}, repeats = {args.repeats}\n")
    print(f"{'d_model':>7} {'vocab':>6} {'median ms':>10} {'tokens/s':>12}")
    for d_model in args.d_model:
        results = {}
        for vocab in (GPT2_VOCAB, 50304):
            medians = [
                statistics.median(bench(vocab, args.n_tokens, d_model, args.iters, args.warmup))
                for _ in range(args.repeats)
            ]
            ms = statistics.median(medians) * 1e3
            results[vocab] = ms
            print(f"{d_model:>7} {vocab:>6} {ms:>10.3f} {args.n_tokens / ms * 1e3:>12,.0f}")
        speedup = results[GPT2_VOCAB] / results[50304]
        print(f"{'':>7} speedup 50304 vs 50257: {speedup:.2f}x\n")


if __name__ == "__main__":
    main()
