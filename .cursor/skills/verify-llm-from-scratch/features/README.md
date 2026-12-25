# llm-from-scratch verification map

This directory is the maintained source for verifying the user-facing CLI workflows of `llm-from-scratch`. Read this index before driving any script, then follow the matching feature file.

## Baseline preconditions

- Run `uv sync` in the repository root.
- Run `.cursor/skills/verify-llm-from-scratch/scripts/verify.sh doctor` and confirm exit code `0`.
- Create an isolated scratch directory `SCRATCH_DIR=/tmp/llm-verify-$RUN_ID` and keep all temporary parquet, `.bin`, checkpoint, and `loss_log.json` outputs inside it.
- Never write over `data/openwebtext*`, `data/shakespeare.txt`, or `model-0*` directories during verification.

## Driving conventions

- Run every user-facing script via `uv run python <script>.py ...`.
- Treat CLI flags as literal.
- Keep verification runs fast by using small synthetic Parquet fixtures (built from `data/shakespeare.txt`) and small `--max-steps` values.
- Remove `SCRATCH_DIR` after verifying, while keeping proof artifacts in the separate evidence directory.

## Proof and skip reporting

- Capture command, stdout, stderr, and exit code for each feature driven.
- Verify created files on disk with a second read-only check (JSON metadata, memmap size, checkpoint load, round-trip encode/decode).
- If a local legacy checkpoint (`model-03/checkpoint_final.pt`) is absent in a fresh clone, report that sub-feature as skipped with the missing precondition rather than claiming it passed.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior, followed by four H2 sections in order:

1. `Sub-features`
2. `How to get to it (user POV)`
3. `Driving it with uv CLI`
4. `Gotchas`

## Features

- [Preprocess Parquet with BPE or Tiktoken](./preprocess-bpe.md) covers training/reusing a byte-level BPE tokenizer or encoding with `--tiktoken gpt2`, writing `.bin` / `.bin.json`, and rejecting `>uint16` vocabs.
- [Train GPT](./train-gpt.md) covers training on BPE `.bin`/`.txt`, `tiktoken` `.bin`/`.txt`, legacy char `.bin`, and plain `.txt` files into `--output-dir`.
- [Generate Text](./generate-text.md) covers sampling from BPE, `tiktoken`, and legacy character-level checkpoints.
