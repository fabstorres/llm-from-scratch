# Generate Text

Loads a saved GPT checkpoint and autoregressively samples text from a prompt using temperature and top-k filtering.

## Sub-features

- `gen-bpe-checkpoint`: Generate deterministic text from a BPE checkpoint using `--seed`.
- `gen-tiktoken-checkpoint`: Generate deterministic text from a `tiktoken` (`gpt2`) checkpoint using `--seed`.
- `gen-legacy-char-checkpoint`: Generate text from an existing character-level checkpoint (`model-03/checkpoint_final.pt` when present) without breaking backwards compatibility.
- `gen-topk-guard`: Handle `--top_k` values larger than `vocab_size` without throwing a PyTorch `topk` runtime error.

## How to get to it (user POV)

- CLI: `uv run python generate.py <checkpoint.pt> [--prompt TEXT] [--max_new_tokens N] [--temperature F] [--top_k K] [--seed S]`

## Driving it with uv CLI

Preconditions: `$SCRATCH_DIR/run-bpe/checkpoint_final.pt`, `$SCRATCH_DIR/run-gpt2/checkpoint_final.pt`, and `$SCRATCH_DIR/run-char/checkpoint_final.pt` exist from `train-gpt`.

- **Generate from BPE checkpoint (`gen-bpe-checkpoint`):** Run `uv run python generate.py "$SCRATCH_DIR/run-bpe/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 20 --seed 42` twice. Expect exit code `0`, output starting with `"To be or not"`, and identical output across both runs.
- **Generate from `tiktoken` checkpoint (`gen-tiktoken-checkpoint`):** Run `uv run python generate.py "$SCRATCH_DIR/run-gpt2/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 20 --seed 42` twice. Expect exit code `0`, output starting with `"To be or not"`, and identical output across both runs.
- **Verify top-k guard (`gen-topk-guard`):** Run `uv run python generate.py "$SCRATCH_DIR/run-char/checkpoint_final.pt" --prompt "To be" --max_new_tokens 10 --top_k 9999 --seed 7`. Expect exit code `0` with no `topk` bounds error.
- **Generate from legacy checkpoint (`gen-legacy-char-checkpoint`):** If `model-03/checkpoint_final.pt` exists, run `uv run python generate.py model-03/checkpoint_final.pt --prompt "The " --max_new_tokens 20 --seed 42`. Expect exit code `0` and decoded text starting with `"The "`. If `model-03/checkpoint_final.pt` is absent, report `gen-legacy-char-checkpoint` as skipped with missing checkpoint precondition.

## Gotchas

- `generate.py` exits cleanly via `parser.error` if `--prompt` produces zero tokens (for example, an empty string or characters missing from a char-level checkpoint's `stoi`).
- Checkpoints store the `GPTConfig` dataclass, so `torch.load(..., weights_only=False)` is required.
- `tiktoken` checkpoints store only `encoding_name` and require `tiktoken`'s cache (set `TIKTOKEN_CACHE_DIR=~/.cache/tiktoken` for offline runs across reboots).
