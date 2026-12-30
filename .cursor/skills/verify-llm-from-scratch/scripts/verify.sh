#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$REPO_ROOT"

cmd="${1:-}"
shift || true

run_doctor() {
  echo "=== doctor ==="
  command -v uv >/dev/null
  uv --version
  for f in tokenizer.py preprocess.py model.py train.py generate.py data/shakespeare.txt; do
    test -f "$f"
  done
  uv run python -c '
import sys, numpy, pyarrow, tiktoken, tokenizers, torch, tqdm
from train import get_device
assert sys.version_info >= (3, 12), f"Python 3.12+ required, found {sys.version}"
print("python deps OK | python:", sys.version.split()[0], "| tokenizers:", tokenizers.__version__, "| tiktoken:", tiktoken.__version__, "| torch:", torch.__version__, "| device:", get_device())
'
}

run_cleanup() {
  local target="${1:-}"
  if [[ -z "$target" || "$target" != /tmp/llm-verify-* ]]; then
    echo "Refusing to clean path outside /tmp/llm-verify-*: '$target'" >&2
    exit 1
  fi
  rm -rf "$target"
  echo "Cleaned scratch dir: $target"
}

run_drive() {
  local evidence_dir=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --evidence-dir)
        evidence_dir="$2"
        shift 2
        ;;
      *)
        echo "Unknown argument: $1" >&2
        exit 1
        ;;
    esac
  done

  if [[ -z "$evidence_dir" ]]; then
    echo "Usage: verify.sh drive --evidence-dir <dir>" >&2
    exit 1
  fi

  mkdir -p "$evidence_dir"
  local transcript="$evidence_dir/verify_transcript.log"
  local scratch_dir
  scratch_dir="$(mktemp -d /tmp/llm-verify-XXXXXX)"
  trap "run_cleanup '$scratch_dir'" EXIT

  {
    run_doctor

    echo "=== seed synthetic parquet + legacy char .bin fixtures ==="
    mkdir -p "$scratch_dir/parquet"
    uv run python - "$scratch_dir" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

d = Path(sys.argv[1])
text = Path("data/shakespeare.txt").read_text(encoding="utf-8")
chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
pq.write_table(pa.table({"text": chunks}), d / "parquet/shard.parquet")

sample_text = text[:20_000]
vocab = sorted(set(sample_text))
stoi = {c: i for i, c in enumerate(vocab)}
np.asarray([stoi[c] for c in sample_text], dtype=np.uint16).tofile(d / "legacy_char.bin")
(d / "legacy_char.bin.json").write_text(
    json.dumps({"dtype": "uint16", "vocab": vocab}, ensure_ascii=False),
    encoding="utf-8",
)
print(f"Seeded {len(chunks)} parquet docs and {len(sample_text)} legacy char tokens")
PY

    echo "=== feature: preprocess-bpe (train + pack) ==="
    uv run python preprocess.py "$scratch_dir/parquet" --output "$scratch_dir/sample.bin" --vocab-size 512 --train-shards 1

    echo "=== feature: preprocess-bpe (reuse tokenizer) ==="
    uv run python preprocess.py "$scratch_dir/parquet" --output "$scratch_dir/sample_reuse.bin" --tokenizer "$scratch_dir/sample.tokenizer.json"

    echo "=== feature: preprocess-bpe (tiktoken gpt2 pack) ==="
    uv run python preprocess.py "$scratch_dir/parquet" --output "$scratch_dir/sample_gpt2.bin" --tiktoken gpt2

    echo "=== feature: preprocess-bpe (CLI guards) ==="
    if uv run python preprocess.py "$scratch_dir/parquet" --output "$scratch_dir/bad.bin" --tiktoken cl100k_base >/dev/null 2>&1; then
      echo "Expected cl100k_base to fail uint16 guard" >&2
      exit 1
    fi
    test ! -e "$scratch_dir/bad.bin"
    if uv run python preprocess.py "$scratch_dir/parquet" --output "$scratch_dir/empty_tik.bin" --tiktoken "" >/dev/null 2>&1; then
      echo "Expected empty --tiktoken to fail" >&2
      exit 1
    fi
    if uv run python preprocess.py "$scratch_dir/parquet" --output "$scratch_dir/both.bin" --tokenizer "$scratch_dir/sample.tokenizer.json" --tiktoken gpt2 >/dev/null 2>&1; then
      echo "Expected --tokenizer + --tiktoken to fail" >&2
      exit 1
    fi
    echo "preprocess CLI guards OK (cl100k_base uint16, empty --tiktoken, mutual exclusion)"

    echo "=== feature: preprocess-bpe (verify artifacts + roundtrip) ==="
    uv run python - "$scratch_dir" <<'PY'
import json, sys
from pathlib import Path
from tokenizer import BPETokenizer, TiktokenTokenizer

d = Path(sys.argv[1])
meta = json.loads((d / "sample.bin.json").read_text(encoding="utf-8"))
assert meta["dtype"] == "uint16", meta
assert meta["tokenizer_type"] == "bpe", meta
assert meta["vocab_size"] <= 512, meta
b1 = (d / "sample.bin").stat().st_size
b2 = (d / "sample_reuse.bin").stat().st_size
assert b1 > 0 and b1 % 2 == 0 and b1 == b2, (b1, b2)

tok = BPETokenizer.load(d / "sample.tokenizer.json")
probe = "To be, or not to be:\nThat is the question — café!"
assert tok.decode(tok.encode(probe)) == probe

gpt2_meta = json.loads((d / "sample_gpt2.bin.json").read_text(encoding="utf-8"))
assert gpt2_meta["dtype"] == "uint16", gpt2_meta
assert gpt2_meta["tokenizer_type"] == "tiktoken", gpt2_meta
assert gpt2_meta["encoding_name"] == "gpt2", gpt2_meta
assert gpt2_meta["vocab_size"] == 50257, gpt2_meta
b_gpt2 = (d / "sample_gpt2.bin").stat().st_size
assert b_gpt2 > 0 and b_gpt2 % 2 == 0
assert not (d / "sample_gpt2.tokenizer.json").exists()

t_gpt2 = TiktokenTokenizer("gpt2")
assert t_gpt2.decode(t_gpt2.encode(probe)) == probe
print(f"preprocess verified: bpe_tokens={b1 // 2}, gpt2_tokens={b_gpt2 // 2}")
PY

    echo "=== feature: train-gpt (GPT-2 weight init invariants) ==="
    uv run python - <<'PY'
import math
import torch
from model import GPT, GPTConfig

torch.manual_seed(0)
cfg = GPTConfig(vocab_size=50257, block_size=256, n_layer=6, n_head=6, n_embd=384)
m = GPT(cfg)
assert m.transformer.wte.weight is m.lm_head.weight
wte_std = m.transformer.wte.weight.std().item()
wpe_std = m.transformer.wpe.weight.std().item()
assert 0.018 < wte_std < 0.022, wte_std
assert 0.018 < wpe_std < 0.022, wpe_std
expected_proj_std = 0.02 / math.sqrt(2 * cfg.n_layer)
proj_count = 0
linear_count = 0
for name, param in m.named_parameters():
    if name.endswith("c_proj.weight"):
        proj_count += 1
        s = param.std().item()
        assert abs(s - expected_proj_std) / expected_proj_std < 0.15, (name, s, expected_proj_std)
    elif name.endswith(("c_attn.weight", "c_fc.weight")):
        linear_count += 1
        s = param.std().item()
        assert 0.018 < s < 0.022, (name, s)
    elif name.endswith(".bias") and "ln_" not in name:
        assert torch.all(param == 0), name
assert proj_count == 2 * cfg.n_layer, proj_count
assert linear_count == 2 * cfg.n_layer, linear_count
print(f"GPT-2 init OK | wte_std={wte_std:.4f} | wpe_std={wpe_std:.4f} | linear_layers={linear_count} | c_proj_expected={expected_proj_std:.4f} ({proj_count} layers)")
PY

    echo "=== feature: train-gpt (CLI guards) ==="
    if uv run python train.py "$scratch_dir/sample_gpt2.bin" --tiktoken gpt2 --output-dir "$scratch_dir/rejected-dir" --max-steps 1 >/dev/null 2>&1; then
      echo "Expected .bin + --tiktoken to fail" >&2
      exit 1
    fi
    test ! -e "$scratch_dir/rejected-dir"
    if uv run python train.py data/shakespeare.txt --precision fp16 --output-dir "$scratch_dir/rejected-prec" --max-steps 1 >/dev/null 2>&1; then
      echo "Expected invalid --precision fp16 to fail" >&2
      exit 1
    fi
    test ! -e "$scratch_dir/rejected-prec"
    for bad_train_args in "--lr 0" "--lr=-1e-3" "--lr nan" "--lr inf" "--warmup-steps -1" "--grad-accum 0" "--save-every -1"; do
      if bad_err="$(uv run python train.py data/shakespeare.txt $bad_train_args --output-dir "$scratch_dir/rejected-sched" --max-steps 1 2>&1)"; then
        echo "Expected train.py to reject: $bad_train_args" >&2
        exit 1
      fi
      grep -q "must be" <<<"$bad_err"
      test ! -e "$scratch_dir/rejected-sched"
    done
    echo "train CLI guards OK (.bin + --tiktoken, invalid --precision, and schedule/accum bounds rejected before mkdir)"

    echo "=== feature: train-gpt (AMP bf16 precision invariants) ==="
    uv run python - <<'PY'
import torch
import train as train_mod
from train import cuda_supports_bf16, get_autocast_context, resolve_precision

assert resolve_precision(torch.device("cpu"), "auto") == "fp32"
assert resolve_precision(torch.device("cpu"), None) == "fp32"
assert resolve_precision(torch.device("cpu"), "fp32") == "fp32"
assert resolve_precision(torch.device("cpu"), "bf16") == "bf16"
assert resolve_precision(torch.device("mps"), "auto") == "fp32"
expected_cuda = "bf16" if cuda_supports_bf16() else "fp32"
assert resolve_precision(torch.device("cuda"), "auto") == expected_cuda
assert resolve_precision(torch.device("cuda"), "fp32") == "fp32"

orig_cuda_bf16 = train_mod.cuda_supports_bf16
try:
    train_mod.cuda_supports_bf16 = lambda: False
    assert resolve_precision(torch.device("cuda"), "auto") == "fp32"
    try:
        resolve_precision(torch.device("cuda"), "bf16")
        raise AssertionError("Expected bf16 on non-native CUDA to fail")
    except ValueError:
        pass
finally:
    train_mod.cuda_supports_bf16 = orig_cuda_bf16

try:
    resolve_precision(torch.device("cpu"), "fp16")
    raise AssertionError("Expected unsupported precision to fail")
except ValueError:
    pass
ctx_bf16 = get_autocast_context(torch.device("cpu"), "bf16")
with ctx_bf16:
    out = torch.randn(4, 4) @ torch.randn(4, 4)
    assert out.dtype == torch.bfloat16
print(f"AMP precision invariants OK | cuda_auto={expected_cuda}")
PY

    echo "=== feature: train-gpt (explicit --precision fp32 and --precision bf16) ==="
    out_fp32="$(uv run python train.py "$scratch_dir/sample_gpt2.bin" --output-dir "$scratch_dir/run-fp32" --max-steps 2 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32 --precision fp32 2>&1)"
    echo "$out_fp32"
    grep -q "(precision: fp32)" <<<"$out_fp32"
    out_bf16="$(uv run python train.py "$scratch_dir/sample_gpt2.bin" --output-dir "$scratch_dir/run-bf16" --max-steps 2 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32 --precision bf16 2>&1)"
    echo "$out_bf16"
    grep -q "(precision: bf16)" <<<"$out_bf16"

    echo "=== feature: train-gpt (LR schedule, grad-accum equivalence, save-every) ==="
    uv run python - "$scratch_dir" <<'PY'
import json, math, sys
from pathlib import Path
import torch
import train as train_mod
from tokenizer import CharTokenizer
from train import get_lr, train, validate_training_params

assert math.isclose(get_lr(0, 0, 10, 6e-4, 6e-5), 6e-4, rel_tol=1e-9)
assert math.isclose(get_lr(10, 0, 10, 6e-4, 6e-5), 6e-5, rel_tol=1e-9)
assert math.isclose(get_lr(0, 500, 25000, 6e-4, 6e-5), 6e-4 / 500, rel_tol=1e-9)
assert math.isclose(get_lr(499, 500, 25000, 6e-4, 6e-5), 6e-4, rel_tol=1e-9)
for bad in [(0.0, 10, 1, 100), (float("inf"), 10, 1, 100), (1e-3, -1, 1, 100), (1e-3, 10, 0, 100), (1e-3, 10, 1, -5)]:
    try:
        validate_training_params(*bad)
        raise AssertionError(f"Expected validate_training_params to reject {bad}")
    except ValueError:
        pass

scratch = Path(sys.argv[1])
tok = CharTokenizer.from_vocab([chr(ord("a") + i) for i in range(32)])
torch.manual_seed(123)
fixed_x = torch.randint(0, 32, (4, 16))
fixed_y = torch.randint(0, 32, (4, 16))

def run_stubbed(bs, accum, tag):
    idx = {"i": 0}
    norms = []
    orig_dev = train_mod.get_device
    orig_load = train_mod.load_data
    orig_clip = torch.nn.utils.clip_grad_norm_

    def stub_load(filepath, block_size, batch_size, device, tokenizer=None):
        def get_train():
            start = idx["i"] * batch_size
            idx["i"] += 1
            return fixed_x[start:start + batch_size].to(device), fixed_y[start:start + batch_size].to(device)
        def get_val():
            return fixed_x[:batch_size].to(device), fixed_y[:batch_size].to(device)
        return get_train, get_val, tok

    def spy_clip(parameters, max_norm):
        norm = orig_clip(parameters, max_norm)
        norms.append(float(norm))
        return norm

    try:
        train_mod.get_device = lambda: torch.device("cpu")
        train_mod.load_data = stub_load
        torch.nn.utils.clip_grad_norm_ = spy_clip
        torch.manual_seed(7)
        out_dir = scratch / f"equiv-{tag}"
        train(
            "stub.txt",
            max_steps=1,
            batch_size=bs,
            n_layer=2,
            n_head=2,
            n_embd=32,
            block_size=16,
            output_dir=out_dir,
            precision="fp32",
            lr=6e-4,
            warmup_steps=0,
            grad_accum=accum,
            save_every=0,
        )
        log = json.loads((out_dir / "loss_log.json").read_text(encoding="utf-8"))
        return norms[0], log["train"][0]
    finally:
        train_mod.get_device = orig_dev
        train_mod.load_data = orig_load
        torch.nn.utils.clip_grad_norm_ = orig_clip

norm_full, loss_full = run_stubbed(4, 1, "4x1")
norm_acc, loss_acc = run_stubbed(2, 2, "2x2")
assert math.isclose(norm_full, norm_acc, rel_tol=1e-5, abs_tol=1e-5), (norm_full, norm_acc)
assert math.isclose(loss_full, loss_acc, rel_tol=1e-5, abs_tol=1e-5), (loss_full, loss_acc)
print(f"Schedule & train() grad-accum invariants OK | norm {norm_full:.5f} vs {norm_acc:.5f} | loss {loss_full:.5f} vs {loss_acc:.5f}")
PY
    uv run python train.py "$scratch_dir/sample_gpt2.bin" --output-dir "$scratch_dir/run-accum" --max-steps 5 --batch-size 2 --grad-accum 2 --lr 6e-4 --warmup-steps 2 --save-every 2 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32
    test -f "$scratch_dir/run-accum/checkpoint_2.pt"
    test -f "$scratch_dir/run-accum/checkpoint_4.pt"
    test -f "$scratch_dir/run-accum/checkpoint_final.pt"
    uv run python train.py "$scratch_dir/sample_gpt2.bin" --output-dir "$scratch_dir/run-nosave" --max-steps 3 --batch-size 2 --grad-accum 2 --lr 6e-4 --warmup-steps 0 --save-every 0 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32
    test ! -e "$scratch_dir/run-nosave/checkpoint_1.pt"
    test ! -e "$scratch_dir/run-nosave/checkpoint_2.pt"
    test -f "$scratch_dir/run-nosave/checkpoint_final.pt"
    echo "grad-accum & save-every CLI runs OK (save_every=2 wrote ckpt 2,4,final; save_every=0 wrote final only)"

    echo "=== feature: train-gpt (BPE .bin) ==="
    uv run python train.py "$scratch_dir/sample.bin" --output-dir "$scratch_dir/run-bpe" --max-steps 5 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32

    echo "=== feature: train-gpt (tiktoken gpt2 .bin) ==="
    uv run python train.py "$scratch_dir/sample_gpt2.bin" --output-dir "$scratch_dir/run-gpt2" --max-steps 3 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32

    echo "=== feature: train-gpt (tiktoken gpt2 .txt) ==="
    uv run python train.py data/shakespeare.txt --tiktoken gpt2 --output-dir "$scratch_dir/run-gpt2-txt" --max-steps 2 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32

    echo "=== feature: train-gpt (BPE .txt via --tokenizer) ==="
    uv run python train.py data/shakespeare.txt --tokenizer "$scratch_dir/sample.tokenizer.json" --output-dir "$scratch_dir/run-bpe-txt" --max-steps 2 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32

    echo "=== feature: train-gpt (legacy char .bin) ==="
    uv run python train.py "$scratch_dir/legacy_char.bin" --output-dir "$scratch_dir/run-legacy-bin" --max-steps 2 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32

    echo "=== feature: train-gpt (char .txt) ==="
    uv run python train.py data/shakespeare.txt --output-dir "$scratch_dir/run-char" --max-steps 3 --batch-size 4 --n-layer 2 --n-head 2 --n-embd 64 --block-size 32

    echo "=== feature: train-gpt (verify checkpoints + loss_log) ==="
    uv run python - "$scratch_dir" <<'PY'
import json, math, sys
from pathlib import Path
import torch

d = Path(sys.argv[1])
bpe_ckpt = torch.load(d / "run-bpe/checkpoint_final.pt", map_location="cpu", weights_only=False)
assert bpe_ckpt["tokenizer_type"] == "bpe" and "tokenizer_json" in bpe_ckpt
bpe_log = json.loads((d / "run-bpe/loss_log.json").read_text(encoding="utf-8"))
assert bpe_log["steps"] == [0, 1, 2, 3, 4]
assert len(bpe_log["train"]) == 5 and len(bpe_log["val"]) == 1
assert all(math.isfinite(v) for v in bpe_log["train"] + bpe_log["val"])

gpt2_ckpt = torch.load(d / "run-gpt2/checkpoint_final.pt", map_location="cpu", weights_only=False)
assert gpt2_ckpt["tokenizer_type"] == "tiktoken" and gpt2_ckpt["encoding_name"] == "gpt2"
assert gpt2_ckpt["config"].vocab_size == 50257

for prec_dir in ("run-fp32", "run-bf16"):
    p_ckpt = torch.load(d / prec_dir / "checkpoint_final.pt", map_location="cpu", weights_only=False)
    assert all(t.dtype == torch.float32 for t in p_ckpt["model_state_dict"].values()), prec_dir
    p_log = json.loads((d / prec_dir / "loss_log.json").read_text(encoding="utf-8"))
    assert len(p_log["train"]) == 2 and all(math.isfinite(v) for v in p_log["train"] + p_log["val"]), prec_dir

gpt2_txt_ckpt = torch.load(d / "run-gpt2-txt/checkpoint_final.pt", map_location="cpu", weights_only=False)
assert gpt2_txt_ckpt["tokenizer_type"] == "tiktoken" and gpt2_txt_ckpt["encoding_name"] == "gpt2"

bpe_txt_ckpt = torch.load(d / "run-bpe-txt/checkpoint_final.pt", map_location="cpu", weights_only=False)
assert bpe_txt_ckpt["tokenizer_type"] == "bpe"

legacy_ckpt = torch.load(d / "run-legacy-bin/checkpoint_final.pt", map_location="cpu", weights_only=False)
assert legacy_ckpt["tokenizer_type"] == "char" and "stoi" in legacy_ckpt

char_ckpt = torch.load(d / "run-char/checkpoint_final.pt", map_location="cpu", weights_only=False)
assert char_ckpt["tokenizer_type"] == "char" and "stoi" in char_ckpt and "itos" in char_ckpt
print("train-gpt verified: BPE, tiktoken gpt2, legacy char .bin, and char .txt OK")
PY

    echo "=== feature: generate-text (BPE deterministic + prompt prefix) ==="
    out1="$(uv run python generate.py "$scratch_dir/run-bpe/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 20 --seed 42)"
    out2="$(uv run python generate.py "$scratch_dir/run-bpe/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 20 --seed 42)"
    test "$out1" = "$out2"
    [[ "$out1" == "To be or not"* ]]
    echo "BPE output: $out1"

    echo "=== feature: generate-text (tiktoken gpt2 deterministic + prompt prefix) ==="
    g1="$(uv run python generate.py "$scratch_dir/run-gpt2/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 20 --seed 42)"
    g2="$(uv run python generate.py "$scratch_dir/run-gpt2/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 20 --seed 42)"
    test "$g1" = "$g2"
    [[ "$g1" == "To be or not"* ]]
    echo "Tiktoken output: $g1"

    echo "=== feature: generate-text (nucleus top_p invariants + CLI guards) ==="
    uv run python - <<'PY'
import torch
from generate import filter_logits, resolve_sampling_params

assert resolve_sampling_params() == (0.8, 40, None)
assert resolve_sampling_params(top_p=0.9) == (1.0, 0, 0.9)
assert resolve_sampling_params(top_k=0, temperature=0.7) == (0.7, 0, None)

try:
    resolve_sampling_params(top_k=40, top_p=0.9)
    raise AssertionError("Expected top_k + top_p to fail")
except ValueError:
    pass

probs = torch.tensor([[0.55, 0.30, 0.10, 0.05]])
logits = torch.log(probs)

f80 = filter_logits(logits, top_p=0.80)
assert torch.isfinite(f80[0, 0]) and torch.isfinite(f80[0, 1])
assert torch.isinf(f80[0, 2]) and torch.isinf(f80[0, 3])

equal_logits = torch.zeros((1, 4))
f_eq = filter_logits(equal_logits, top_p=0.50)
assert int(torch.isfinite(f_eq).sum().item()) == 2

f10 = filter_logits(logits, top_p=0.10)
assert torch.isfinite(f10[0, 0]) and torch.all(torch.isinf(f10[0, 1:]))

for tiny_temp in (1e-40, 1e-300):
    f_tiny = filter_logits(torch.tensor([[10.0, 9.0, 8.0]]), temperature=tiny_temp, top_p=0.9)
    probs_tiny = torch.softmax(f_tiny, dim=-1)
    assert torch.all(torch.isfinite(probs_tiny))
    assert probs_tiny[0, 0].item() == 1.0 and probs_tiny[0, 1:].sum().item() == 0.0
print("filter_logits nucleus invariants OK (mutual exclusion, default temp, exact boundary, top-1 floor, tiny-temp stability)")
PY
    p1="$(uv run python generate.py "$scratch_dir/run-gpt2/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 20 --top_p 0.9 --seed 42)"
    p2="$(uv run python generate.py "$scratch_dir/run-gpt2/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 20 --top_p 0.9 --temperature 1.0 --seed 42)"
    test "$p1" = "$p2"
    [[ "$p1" == "To be or not"* ]]
    p_tiny="$(uv run python generate.py "$scratch_dir/run-gpt2/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 15 --top_p 1e-6 --seed 42)"
    p_greedy="$(uv run python generate.py "$scratch_dir/run-gpt2/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 15 --temperature 1.0 --top_k 1 --seed 42)"
    test "$p_tiny" = "$p_greedy"
    p_tiny_temp="$(uv run python generate.py "$scratch_dir/run-gpt2/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 15 --temperature 1e-40 --top_p 0.9 --seed 42)"
    test "$p_tiny_temp" = "$p_greedy"
    p_temp_only="$(uv run python generate.py "$scratch_dir/run-gpt2/checkpoint_final.pt" --prompt "To be or not" --max_new_tokens 15 --top_k 0 --temperature 0.8 --seed 42)"
    [[ "$p_temp_only" == "To be or not"* ]]
    for bad_args in "--top_k 40 --top_p 0.9" "--top_k 0 --top_p 0.9" "--top_p 0" "--top_p 1.5" "--top_k -1" "--temperature 0" "--max_new_tokens -1"; do
      if uv run python generate.py "$scratch_dir/run-gpt2/checkpoint_final.pt" --prompt "To be" $bad_args >/dev/null 2>&1; then
        echo "Expected generate.py to reject: $bad_args" >&2
        exit 1
      fi
    done
    echo "Nucleus top_p output: $p1"
    echo "generate CLI guards OK (top_k/top_p mutual exclusion, top_p default temp=1.0, bounds, tiny top_p & tiny temp == greedy)"

    echo "=== feature: generate-text (top_k > vocab_size guard) ==="
    out_tk="$(uv run python generate.py "$scratch_dir/run-char/checkpoint_final.pt" --prompt "To be" --max_new_tokens 10 --top_k 9999 --seed 7)"
    [[ "$out_tk" == "To be"* ]]
    echo "top_k guard output: $out_tk"

    for ckpt_dir in model-03 model-04 model-05 model-06 model-07 model-08; do
      if [[ -f "$ckpt_dir/checkpoint_final.pt" ]]; then
        echo "=== feature: generate-text (local $ckpt_dir checkpoint) ==="
        out_local="$(uv run python generate.py "$ckpt_dir/checkpoint_final.pt" --prompt "The " --max_new_tokens 12 --seed 42)"
        [[ "$out_local" == "The "* ]]
        echo "$ckpt_dir output: $out_local"
      else
        echo "=== feature: generate-text ($ckpt_dir skipped: checkpoint missing) ==="
      fi
    done

    echo "=== ALL VERIFICATION CHECKS PASSED ==="
  } 2>&1 | sed -E 's/^.*\r//; s/[[:space:]]+$//' | tee "$transcript"
}

case "$cmd" in
  doctor)
    run_doctor
    ;;
  drive)
    run_drive "$@"
    ;;
  cleanup)
    run_cleanup "$@"
    ;;
  *)
    echo "Usage: verify.sh {doctor|drive --evidence-dir <dir>|cleanup <scratch_dir>}" >&2
    exit 1
    ;;
esac
