# Train GPT

Trains the decoder-only GPT model from `model.py` on either a memory-mapped `.bin` dataset or a plain-text file, saving periodic checkpoints, `checkpoint_final.pt`, and `loss_log.json` to `--output-dir`.

## Sub-features

- `train-bpe-bin`: Train GPT on a BPE `.bin` + `.bin.json` dataset and save a self-contained BPE checkpoint.
- `train-char-txt`: Train GPT on plain-text `data/shakespeare.txt` with default character tokenization.
- `train-loss-log`: Verify `loss_log.json` keeps the exact `{"steps", "train", "val"}` schema with finite floats.

## How to get to it (user POV)

- CLI (BPE `.bin`): `uv run python train.py <dataset.bin> --output-dir <dir> [--max-steps N] [--batch-size B] [--n-layer L] [--n-head H] [--n-embd D] [--block-size T]`
- CLI (plain text): `uv run python train.py data/shakespeare.txt --output-dir <dir> [--tokenizer <path>]`

## Driving it with uv CLI

Preconditions: `$SCRATCH_DIR/sample.bin`, `$SCRATCH_DIR/sample.bin.json`, and `$SCRATCH_DIR/sample.tokenizer.json` exist from `preprocess-bpe`.

- **Train on BPE `.bin` (`train-bpe-bin`):** Run `uv run python train.py "$SCRATCH_DIR/sample.bin" --output-dir "$SCRATCH_DIR/run-bpe" --max-steps 5 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32`. Expect exit code `0`, finite val/train loss printed, and `$SCRATCH_DIR/run-bpe/checkpoint_final.pt` plus `$SCRATCH_DIR/run-bpe/loss_log.json`.
- **Inspect checkpoint & loss log (`train-loss-log`):** Load `$SCRATCH_DIR/run-bpe/checkpoint_final.pt` and confirm keys `config`, `model_state_dict`, `tokenizer_type == "bpe"`, and `tokenizer_json`; load `loss_log.json` and confirm `steps == [0, 1, 2, 3, 4]`, `len(train) == 5`, `len(val) == 1`, and all values are finite.
- **Train on Shakespeare `.txt` (`train-char-txt`):** Run `uv run python train.py data/shakespeare.txt --output-dir "$SCRATCH_DIR/run-char" --max-steps 3 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32`. Expect exit code `0` and `tokenizer_type == "char"` with `stoi`/`itos` in `checkpoint_final.pt`.

## Gotchas

- Always pass `--output-dir "$SCRATCH_DIR/..."`; omitting `--output-dir` writes `checkpoint_final.pt` and `loss_log.json` into the repo root.
- Validation split uses the last 10% of tokens, so any tiny fixture must have enough tokens for `block_size` or `get_batch` (in both `load_bin_data` and `load_data`) raises `ValueError`.
- Passing `--tokenizer` with a `.bin` input raises `ValueError`; tokenizer metadata for `.bin` datasets always comes from `<dataset>.bin.json`.
