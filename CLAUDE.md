# CLAUDE.md

Guidance for AI coding agents working in this repository.

## Project

pretrain-lab: an experimental framework for studying the efficiency of small-scale
LLM pretraining (architectures, attention mechanisms, optimization, GPU performance,
distributed training). The deliverable is **measured, reproducible experiments with
written conclusions**, not a capable model or a chat UI. See `docs/research-plan.md`.

Extra private context about the author and goals may exist in `.private/CONTEXT.md`
(gitignored). Read it if present. Never copy its contents into committed files.

## How to collaborate

- Act as a senior ML research/engineering peer. Work iteratively:
  design → justify → implement → test → measure → document.
- The author wants to deeply understand the core components. For core learning pieces
  (attention, the GPT block, the training loop, optimizer logic), **guide, review and
  question instead of writing the full implementation**, unless explicitly asked to write it.
  Writing infrastructure, tests, benchmarking harnesses and tooling is fine.
- Propose a design before writing significant code.
- Do not overclaim: every performance claim needs a measurement, its conditions, and its limitations.

## Language

Chat may be in Spanish or English. **Everything in the repository is in English**:
code, comments, docstrings, docs, commit messages, experiment write-ups.

## Commands

```bash
uv sync                               # install deps (Python 3.12, torch 2.15 + CUDA 13.2)
uv run pytest                         # tests (GPU-only tests are marked `gpu`)
uv run ruff check . && uv run ruff format .
uv run python scripts/check_env.py    # GPU / BF16 / SDPA sanity check
```

## Conventions

- Library code in `src/pretrain_lab/`; executable entry points in `scripts/`.
- Configs are YAML in `configs/`, loaded into dataclasses. No hard-coded hyperparameters in scripts.
- `data/` and `runs/` are gitignored. Everything in them must be regenerable.
- Each experiment gets `experiments/NNN-name/` following `experiments/README.md`.
- Log notable decisions, problems and results in `docs/journal.md`; bigger design choices
  go in `docs/decisions/`.
- Benchmarks: warm up first, call `torch.cuda.synchronize()` before reading timers,
  report peak memory via `torch.cuda.max_memory_allocated()`.

## Hardware

Single NVIDIA RTX 5080 (16 GB, Blackwell sm_120). BF16, FlashAttention, cuDNN and
mem-efficient SDPA backends all work. Multi-GPU work requires rented cloud GPUs.
