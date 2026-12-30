# Train GPT

Trains the decoder-only GPT model from `model.py` on either a memory-mapped `.bin` dataset or a plain-text file, saving periodic checkpoints, `checkpoint_final.pt`, and `loss_log.json` to `--output-dir`.

## Sub-features

- `train-gpt2-init`: Confirm `GPT` applies GPT-2 weight initialization (`N(0, 0.02)` for linear/embedding weights including `wpe`, zero biases, and `0.02 / sqrt(2 * n_layer)` on residual `c_proj` weights while preserving `wte`/`lm_head` tying).
- `train-amp-bf16`: Verify `--precision` resolution (`auto` selects `bf16` on native-bf16 CUDA and `fp32` otherwise, `bf16`/`fp32` work explicitly, invalid values fail before creating `--output-dir`, and saved checkpoint weights stay `float32`).
- `train-schedule-accum`: Verify `--lr`, `--warmup-steps` (including `0`), `--grad-accum` (micro-batch gradient equivalence), and `--save-every` (periodic vs. `0` disabled), plus CLI validation before `--output-dir` creation.
- `train-bpe-bin`: Train GPT on a BPE `.bin` + `.bin.json` dataset and save a self-contained BPE checkpoint.
- `train-tiktoken-bin`: Train GPT on a `tiktoken` `.bin` + `.bin.json` dataset and save a checkpoint with `tokenizer_type == "tiktoken"` and `encoding_name == "gpt2"`.
- `train-tiktoken-txt`: Train GPT on plain-text `data/shakespeare.txt` with `--tiktoken gpt2`.
- `train-char-txt`: Train GPT on plain-text `data/shakespeare.txt` with default character tokenization.
- `train-loss-log`: Verify `loss_log.json` keeps the exact `{"steps", "train", "val"}` schema with finite floats.

## How to get to it (user POV)

- CLI (`.bin`): `uv run python train.py <dataset.bin> --output-dir <dir> [--max-steps N] [--batch-size B] [--grad-accum G] [--lr LR] [--warmup-steps W] [--save-every K] [--n-layer L] [--n-head H] [--n-embd D] [--block-size T] [--precision auto|bf16|fp32]`
- CLI (plain text): `uv run python train.py data/shakespeare.txt --output-dir <dir> [--tokenizer <path> | --tiktoken gpt2] [--grad-accum G] [--lr LR] [--warmup-steps W] [--save-every K] [--precision auto|bf16|fp32]`

## Driving it with uv CLI

Preconditions: `$SCRATCH_DIR/sample.bin`, `$SCRATCH_DIR/sample.bin.json`, `$SCRATCH_DIR/sample.tokenizer.json`, `$SCRATCH_DIR/sample_gpt2.bin`, and `$SCRATCH_DIR/sample_gpt2.bin.json` exist from `preprocess-bpe`.

- **Train on BPE `.bin` (`train-bpe-bin`):** Run `uv run python train.py "$SCRATCH_DIR/sample.bin" --output-dir "$SCRATCH_DIR/run-bpe" --max-steps 5 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32`. Expect exit code `0`, finite val/train loss printed, and `$SCRATCH_DIR/run-bpe/checkpoint_final.pt` plus `$SCRATCH_DIR/run-bpe/loss_log.json`.
- **Train on `tiktoken` `.bin` (`train-tiktoken-bin`):** Run `uv run python train.py "$SCRATCH_DIR/sample_gpt2.bin" --output-dir "$SCRATCH_DIR/run-gpt2" --max-steps 3 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32`. Expect exit code `0`, `tokenizer_type == "tiktoken"`, `encoding_name == "gpt2"`, and `config.vocab_size == 50257` in `checkpoint_final.pt`.
- **Train on `tiktoken` `.txt` (`train-tiktoken-txt`):** Run `uv run python train.py data/shakespeare.txt --tiktoken gpt2 --output-dir "$SCRATCH_DIR/run-gpt2-txt" --max-steps 2 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32`. Expect exit code `0` and `tokenizer_type == "tiktoken"` in `checkpoint_final.pt`.
- **Inspect checkpoint & loss log (`train-loss-log`):** Load `$SCRATCH_DIR/run-bpe/checkpoint_final.pt` and confirm keys `config`, `model_state_dict`, `tokenizer_type == "bpe"`, and `tokenizer_json`; load `loss_log.json` and confirm `steps == [0, 1, 2, 3, 4]`, `len(train) == 5`, `len(val) == 1`, and all values are finite.
- **Train on Shakespeare `.txt` (`train-char-txt`):** Run `uv run python train.py data/shakespeare.txt --output-dir "$SCRATCH_DIR/run-char" --max-steps 3 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32`. Expect exit code `0` and `tokenizer_type == "char"` with `stoi`/`itos` in `checkpoint_final.pt`.

## Gotchas

- Always pass `--output-dir "$SCRATCH_DIR/..."`; omitting `--output-dir` writes `checkpoint_final.pt` and `loss_log.json` into the repo root.
- Validation split uses the last 10% of tokens, so any tiny fixture must have enough tokens for `block_size` or `get_batch` (in both `load_bin_data` and `load_data`) raises `ValueError`.
- Passing `--tokenizer` or `--tiktoken` with a `.bin` input (or passing both together) raises `ValueError`; tokenizer metadata for `.bin` datasets always comes from `<dataset>.bin.json`.
- `tiktoken` caches encodings in `/tmp` by default (cleared on reboot); set `TIKTOKEN_CACHE_DIR=~/.cache/tiktoken` for offline persistence.
- `--precision auto` defaults to `fp32` on MPS and CPU; explicit `--precision bf16` on MPS depends on macOS and PyTorch support.
