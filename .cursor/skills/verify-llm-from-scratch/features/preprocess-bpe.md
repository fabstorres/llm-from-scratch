# Preprocess Parquet with BPE

Converts a folder of Parquet shards containing a `text` column into a memory-mappable `uint16` token stream (`.bin`), metadata sidecar (`.bin.json`), and saved byte-level BPE tokenizer (`.tokenizer.json`).

## Sub-features

- `bpe-train-and-pack`: Train a byte-level BPE tokenizer from Parquet shards to a requested `--vocab-size` and pack all shards into `.bin` with `<|endoftext|>` delimiters.
- `bpe-reuse-tokenizer`: Encode Parquet shards using an existing `--tokenizer` JSON without retraining.
- `bpe-roundtrip`: Verify the saved tokenizer round-trips ASCII, whitespace, newlines, and Unicode text without loss.

## How to get to it (user POV)

- CLI: `uv run python preprocess.py <folder_path> [--output <path>] [--vocab-size <n>] [--train-shards <n>] [--tokenizer <path>]`

## Driving it with uv CLI

Preconditions: `SCRATCH_DIR=/tmp/llm-verify-$RUN_ID` exists and contains a small Parquet shard under `$SCRATCH_DIR/parquet/shard.parquet` with a `text` column seeded from `data/shakespeare.txt`.

- **Train and pack (`bpe-train-and-pack`):** Run `uv run python preprocess.py "$SCRATCH_DIR/parquet" --output "$SCRATCH_DIR/sample.bin" --vocab-size 512 --train-shards 1`. Expect exit code `0` and files `$SCRATCH_DIR/sample.bin`, `$SCRATCH_DIR/sample.bin.json`, and `$SCRATCH_DIR/sample.tokenizer.json`.
- **Inspect metadata (`bpe-train-and-pack`):** Read `$SCRATCH_DIR/sample.bin.json` and confirm `dtype == "uint16"`, `tokenizer_type == "bpe"`, `vocab_size <= 512`, and `sample.bin` byte size is a non-zero multiple of 2.
- **Reuse tokenizer (`bpe-reuse-tokenizer`):** Run `uv run python preprocess.py "$SCRATCH_DIR/parquet" --output "$SCRATCH_DIR/sample_reuse.bin" --tokenizer "$SCRATCH_DIR/sample.tokenizer.json"`. Expect exit code `0` and identical byte size to `$SCRATCH_DIR/sample.bin`.
- **Verify round-trip (`bpe-roundtrip`):** Load `$SCRATCH_DIR/sample.tokenizer.json` with `BPETokenizer.load(...)` and confirm `decode(encode(text)) == text` on multi-line Unicode text.

## Gotchas

- Never run `preprocess.py` against `data/openwebtext` with default `--output` during quick verification; encoding all 76 shards takes ~45–50 minutes and writes ~19.6 GB.
- `tokenizers` must stay pinned to `<1.0` because `tokenizers 1.0+` removed `BpeTrainer`.
- Vocab sizes above `65536` must fail cleanly because tokens are packed as `uint16`.
