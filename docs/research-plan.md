# Research plan

> Living document. Update it when scope or questions change, and log the reason in
> `docs/journal.md`.

## Central question

How do different architectures and attention mechanisms compare in efficiency when
pretraining small GPT models?

## Candidate research questions

- How much throughput and memory does fused attention (SDPA / FlashAttention) save
  over a manual implementation, as a function of sequence length?
- Which architecture variant reaches the lowest validation loss for a fixed compute budget?
- How do loss and throughput scale with model size (depth, width, heads)?
- What do BF16 mixed precision and gradient checkpointing cost and save (time vs memory)?
- How much of a training step is compute versus overhead (data loading, synchronization, optimizer)?
- How does DDP scale across GPUs, and what is the communication overhead?

## MVP (definition of done)

- [ ] GPT (~10M parameters) implemented from scratch, with hand-written causal multi-head attention.
- [ ] Tests: attention matches `F.scaled_dot_product_attention`; no future-token leakage; overfits a single batch.
- [ ] Training on TinyStories with AdamW, warmup + cosine LR, gradient clipping, checkpointing.
- [ ] Logged metrics: train/val loss, perplexity, tokens/s, peak GPU memory.
- [ ] Experiment 001 completed and written up: manual attention vs SDPA.

## Methodology

- Every experiment states its hypothesis **before** running it.
- Change one variable at a time; keep everything else fixed and recorded in the config.
- Fixed seeds; report variance across seeds when differences are small.
- Warm up before timing; synchronize CUDA before reading timers.
- Report the conditions and limitations of every conclusion.

## Out of scope

Chat interfaces, web demos, large models, and custom tokenizers beyond a learning exercise.
