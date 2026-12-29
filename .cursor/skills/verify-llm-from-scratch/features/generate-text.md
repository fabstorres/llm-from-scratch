# Generate Text

Loads a saved GPT checkpoint and autoregressively samples text from a prompt using temperature, top-k, and nucleus (top-p) filtering.

## Sub-features

- `gen-bpe-checkpoint`: Generate deterministic text from a BPE checkpoint using `--seed`.
- `gen-tiktoken-checkpoint`: Generate deterministic text from a `tiktoken` (`gpt2`) checkpoint using `--seed`.
- `gen-nucleus-top-p`: Generate deterministic text with nucleus sampling (`--top_k 0 --top_p 0.9 --temperature 1.0`), verify ultra-low `--top_p` keeps at least the top-1 token without NaNs, and verify CLI bounds guards for `--top_p`, `--top_k`, and `--temperature`.
- `gen-legacy-char-checkpoint`: Generate text from an existing character-level checkpoint (`model-03/checkpoint_final.pt` when present) without breaking backwards compatibility.
- `gen-topk-guard`: Handle `--top_k` values larger than `vocab_size` without throwing a PyTorch `topk` runtime error.

## How to get to it (user POV)

- CLI: `uv run python generate.py <checkpoint.pt> [--prompt TEXT] [--max_new_tokens N] [--temperature F] [--top_k K] [--top_p P] [--seed S]`

## Driving it with uv CLI

Preconditions: `$SCRATCH_DIR/run-bpe/checkpoint_final.pt`, `$SCRATCH_DIR/run-gpt2/checkpoint_final.pt`, and `$SCRATCH_DIR/run-char/checkpoint_final.pt` exist from `train-gpt`.

- **Generate from BPE checkpoint (`gen-bpe-checkpoint`):** Run `uv run python generate.py "$SCRATCH_DIR/run-bpe/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 20 --seed 42` twice. Expect exit code `0`, output starting with `"To be or not"`, and identical output across both runs.
- **Generate from `tiktoken` checkpoint (`gen-tiktoken-checkpoint`):** Run `uv run python generate.py "$SCRATCH_DIR/run-gpt2/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 20 --seed 42` twice. Expect exit code `0`, output starting with `"To be or not"`, and identical output across both runs.
- **Verify nucleus sampling & CLI guards (`gen-nucleus-top-p`):** Check `filter_logits` invariants (exact cumulative boundary retention, top-1 floor, `top_k`+`top_p` composition, and tiny-temperature `1e-40`/`1e-300` stability), run `uv run python generate.py "$SCRATCH_DIR/run-gpt2/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 20 --temperature 1.0 --top_k 0 --top_p 0.9 --seed 42` twice (expect identical output starting with `"To be or not"`), verify both `--top_k 0 --top_p 1e-6` and `--temperature 1e-40` match greedy `--top_k 1`, and verify invalid `--top_p 0`, `--top_p 1.5`, `--top_k -1`, `--temperature 0`, and `--max_new_tokens -1` exit non-zero via `parser.error`.
- **Verify top-k guard (`gen-topk-guard`):** Run `uv run python generate.py "$SCRATCH_DIR/run-char/checkpoint_final.pt" --prompt "To be" --max_new_tokens 10 --top_k 9999 --seed 7`. Expect exit code `0` with no `topk` bounds error.
- **Generate from legacy checkpoint (`gen-legacy-char-checkpoint`):** If `model-03/checkpoint_final.pt` exists, run `uv run python generate.py model-03/checkpoint_final.pt --prompt "The " --max_new_tokens 20 --seed 42`. Expect exit code `0` and decoded text starting with `"The "`. If `model-03/checkpoint_final.pt` is absent, report `gen-legacy-char-checkpoint` as skipped with missing checkpoint precondition.

## Gotchas

- `generate.py` exits cleanly via `parser.error` if `--prompt` produces zero tokens (for example, an empty string or characters missing from a char-level checkpoint's `stoi`).
- Checkpoints store the `GPTConfig` dataclass, so `torch.load(..., weights_only=False)` is required.
- `tiktoken` checkpoints store only `encoding_name` and require `tiktoken`'s cache (set `TIKTOKEN_CACHE_DIR=~/.cache/tiktoken` for offline runs across reboots).
