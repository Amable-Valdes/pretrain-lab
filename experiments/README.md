# Experiments

One folder per experiment: `NNN-short-name/`. Each one contains a `README.md`
following the template below, the exact `config.yaml` used, and a `figures/` folder.
Raw run artifacts (checkpoints, logs) go to `runs/` (gitignored).

```markdown
# NNN. Title

## Question and hypothesis
What we want to know, and what we expect *before* running it (and why).

## Setup
- Commit: <git sha>
- Hardware / software: GPU, PyTorch, CUDA
- Fixed variables:
- Varied variable(s):
- Metrics:
- Seeds / repetitions:

## Results
Tables and figures.

## Analysis
Why do the results look like this? Do they confirm the hypothesis?

## Limitations
Conditions under which the conclusions may not hold.

## Reproduce
Exact commands.
```
