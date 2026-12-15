# pretrain-lab

**An experimental framework for studying the efficiency of small-scale language model pretraining.**

> 🚧 Work in progress.

## Research question

How do different Transformer architectures and attention mechanisms compare in
efficiency (throughput, memory, and loss per unit of compute) when pretraining
small GPT-style language models on a single consumer GPU?

The goal is not to build a capable model. It is to implement every core component
from first principles in PyTorch, then run **controlled, reproducible experiments**
and report what was measured, why it happens, and under which conditions it holds.

## Repository layout

| Path | Contents |
|---|---|
| `src/pretrain_lab/` | Library code: data, model, attention variants, training, eval, profiling |
| `configs/` | YAML configs for models, training runs and experiments |
| `scripts/` | Entry points (data preparation, training, benchmarks, environment check) |
| `tests/` | Correctness tests (shapes, causal masking, attention equivalence, overfitting) |
| `experiments/` | One folder per experiment: hypothesis, setup, results, conclusions |
| `reports/` | Final technical write-ups |
| `docs/` | Research plan, lab journal, design decision records |

## Quickstart

```bash
uv sync                                  # install dependencies (Python 3.12, PyTorch + CUDA 13.2)
uv run python scripts/check_env.py       # verify GPU, BF16 and SDPA backends
uv run pytest                            # run tests
```

## Hardware

Experiments are run on a single NVIDIA RTX 5080 (16 GB, Blackwell / sm_120) unless
stated otherwise.

## Experiments

| # | Experiment | Status |
|---|---|---|
| — | *none yet* | |
