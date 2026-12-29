---
name: verify-llm-from-scratch
description: "Verify the llm-from-scratch Python CLI pipeline (BPE and tiktoken preprocessing, GPT training, and text generation) end to end with isolated fixtures and proof artifacts. Use before submitting PRs or after changing tokenizer.py, preprocess.py, model.py, train.py, or generate.py."
---

# Verify llm-from-scratch

This repo is a Python CLI training pipeline (`preprocess.py`, `train.py`, `generate.py`) built on PyTorch, PyArrow, NumPy, and `tokenizers`, managed by `uv`. There is no long-running server; each user action is a short-lived CLI invocation.

## Launch

Ensure dependencies are synced once from the repo root:

```bash
uv sync
```

Ready state: `uv run python -c "import torch, tokenizers, tiktoken, pyarrow, numpy"` exits `0`. Each verification run uses an isolated disposable directory `/tmp/llm-verify-<run_id>` so concurrent runs never touch `data/openwebtext*` or `model-01/` through `model-08/`.

## Doctor

Run the read-only health check before driving features:

```bash
.cursor/skills/verify-llm-from-scratch/scripts/verify.sh doctor
```

It checks:
- `uv` and Python 3.12+ availability
- core imports (`torch`, `tokenizers`, `tiktoken`, `pyarrow`, `numpy`, `tqdm`)
- accelerator detection (`cuda`, `mps`, or `cpu`)
- required repo entry points (`tokenizer.py`, `preprocess.py`, `model.py`, `train.py`, `generate.py`, `data/shakespeare.txt`)

## Drive

Read [features/README.md](features/README.md) first, then follow the matching feature file:

- [features/preprocess-bpe.md](features/preprocess-bpe.md) — train a BPE tokenizer or use `tiktoken` from Parquet and serialize `.bin` + `.bin.json`
- [features/train-gpt.md](features/train-gpt.md) — train a GPT model on BPE `.bin`, `tiktoken` `.bin`/`.txt`, legacy char `.bin`, and char `.txt` inputs into an isolated `--output-dir`
- [features/generate-text.md](features/generate-text.md) — generate text from BPE, `tiktoken`, and legacy character checkpoints

Or execute the full end-to-end smoke drive with the bundled helper:

```bash
.cursor/skills/verify-llm-from-scratch/scripts/verify.sh drive --evidence-dir /tmp/llm-verify-evidence
```

## Evidence

Save verification evidence outside the scratch directory (for PRs, under `docs/<branch>/`):

- Command transcript with stdout, stderr, and exit codes for every driven feature (`verify_transcript.log`)
- Read-only inspection of generated artifacts: `.bin.json` metadata, `.tokenizer.json` vocab size and round-trip check, `loss_log.json` keys and finite loss progression, and `checkpoint_final.pt` keys
- Visual proof (`.webp` or `.png` plot of loss curves or terminal proof snapshot) when preparing a PR

Proof standards:
- Drive real CLI entry points (`uv run python preprocess.py ...`, `uv run python train.py ...`, `uv run python generate.py ...`), never internal test-only setters.
- Verify on-disk side effects (`.bin`, `.bin.json`, `.tokenizer.json`, `checkpoint_final.pt`, `loss_log.json`) alongside stdout.
- Verify legacy compatibility whenever a checkpoint exists locally (e.g., `model-03/checkpoint_final.pt`).

## Cleanup

Delete only the disposable scratch directory created by the run:

```bash
.cursor/skills/verify-llm-from-scratch/scripts/verify.sh cleanup <scratch_dir>
```

Never kill processes by name, never delete `data/` or `model-0*`, and never delete the evidence directory during cleanup. Confirm evidence files still exist after cleanup.

## Helpers

- `.cursor/skills/verify-llm-from-scratch/scripts/verify.sh` (executable)
  - `verify.sh doctor` — read-only environment and repo health check
  - `verify.sh drive --evidence-dir <dir>` — runs isolated end-to-end BPE and `tiktoken` preprocessing, GPT-2 weight init checks, AMP `bf16` precision and schedule/gradient-accumulation checks, short GPT training across BPE/`tiktoken`/legacy-char/char paths, deterministic generation, CLI error guards, and local checkpoint checks (`model-03`–`model-08` if present), writes transcript into `<dir>`, and cleans up its scratch directory
  - `verify.sh cleanup <scratch_dir>` — removes a `/tmp/llm-verify-*` scratch directory
