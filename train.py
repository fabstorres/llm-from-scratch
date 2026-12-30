import argparse
import contextlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from generate import generate
from model import GPT, GPTConfig
from tokenizer import (
    BPETokenizer,
    CharTokenizer,
    TiktokenTokenizer,
    serialize_tokenizer,
)


def load_data(filepath, block_size, batch_size, device, tokenizer=None):
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    active_tokenizer = (
        CharTokenizer.from_text(text) if tokenizer is None else tokenizer
    )
    tokens = torch.tensor(active_tokenizer.encode(text), dtype=torch.long)
    print(f"Dataset: {len(tokens):,} tokens, vocab size: {active_tokenizer.vocab_size}")

    def get_batch(split_tokens):
        if len(split_tokens) <= block_size + 1:
            raise ValueError(
                f"Split has {len(split_tokens):,} tokens but block size is {block_size}"
            )
        ix = torch.randint(len(split_tokens) - block_size - 1, (batch_size,))
        x = torch.stack([split_tokens[i:i + block_size] for i in ix]).to(device)
        y = torch.stack([split_tokens[i + 1:i + block_size + 1] for i in ix]).to(device)
        return x, y

    n = int(0.9 * len(tokens))
    get_train = lambda: get_batch(tokens[:n])
    get_val = lambda: get_batch(tokens[n:])
    return get_train, get_val, active_tokenizer


def load_bin_data(filepath, block_size, batch_size, device):
    bin_path = Path(filepath)
    metadata_path = Path(f"{filepath}.json")
    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    if metadata["dtype"] != "uint16":
        raise ValueError(f"Unsupported token dtype: {metadata['dtype']}")

    tokenizer_type = metadata.get("tokenizer_type")
    if tokenizer_type == "tiktoken":
        tokenizer = TiktokenTokenizer(metadata["encoding_name"])
    elif tokenizer_type == "bpe":
        tokenizer_ref = Path(metadata["tokenizer_file"])
        tokenizer_path = (
            tokenizer_ref
            if tokenizer_ref.is_absolute()
            else bin_path.parent / tokenizer_ref
        )
        tokenizer = BPETokenizer.load(tokenizer_path)
    else:
        tokenizer = CharTokenizer.from_vocab(metadata["vocab"])

    expected_vocab = metadata.get("vocab_size")
    if expected_vocab is not None and tokenizer.vocab_size != expected_vocab:
        raise ValueError(
            f"Tokenizer vocab size ({tokenizer.vocab_size}) does not match "
            f"metadata ({expected_vocab})"
        )

    tokens = np.memmap(filepath, dtype=np.uint16, mode="r")
    print(f"Dataset: {len(tokens):,} tokens, vocab size: {tokenizer.vocab_size}")

    def get_batch(start, end):
        if end - start <= block_size:
            raise ValueError(
                f"Split has {end - start:,} tokens but block size is {block_size}"
            )

        starts = np.random.randint(start, end - block_size, size=batch_size)
        offsets = np.arange(block_size + 1)
        batch = tokens[starts[:, None] + offsets].astype(np.int64)
        batch = torch.from_numpy(batch)

        x = batch[:, :-1].to(device)
        y = batch[:, 1:].to(device)
        return x, y

    n = int(0.9 * len(tokens))
    get_train = lambda: get_batch(0, n)
    get_val = lambda: get_batch(n, len(tokens))
    return get_train, get_val, tokenizer


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def cuda_supports_bf16():
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported(
        including_emulation=False
    )


def resolve_precision(device, precision="auto"):
    requested = "auto" if precision is None else precision
    if requested not in ("auto", "bf16", "fp32"):
        raise ValueError(f"Unsupported precision: {requested}")
    if requested == "auto":
        if device.type == "cuda" and cuda_supports_bf16():
            return "bf16"
        return "fp32"
    if requested == "bf16" and device.type == "cuda" and not cuda_supports_bf16():
        raise ValueError(
            "bf16 precision requires a CUDA device with native bfloat16 support"
        )
    return requested


def get_autocast_context(device, precision):
    if precision == "bf16":
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def validate_training_params(lr, warmup_steps, grad_accum, save_every):
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be a finite number > 0")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be >= 0")
    if grad_accum < 1:
        raise ValueError("grad_accum must be >= 1")
    if save_every < 0:
        raise ValueError("save_every must be >= 0")


def get_lr(step, warmup_steps, max_steps, max_lr, min_lr):
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def train(
    data_path,
    max_steps=5000,
    batch_size=16,
    n_layer=6,
    n_head=6,
    n_embd=384,
    block_size=256,
    output_dir=".",
    tokenizer_path=None,
    tiktoken_encoding=None,
    precision="auto",
    lr=1e-3,
    warmup_steps=100,
    grad_accum=1,
    save_every=1000,
):
    if tokenizer_path is not None and tiktoken_encoding is not None:
        raise ValueError("Specify either --tokenizer or --tiktoken, not both")

    validate_training_params(lr, warmup_steps, grad_accum, save_every)
    device = get_device()
    resolved_precision = resolve_precision(device, precision)
    print(f"Using device: {device} (precision: {resolved_precision})")

    if str(data_path).endswith(".bin"):
        if tokenizer_path is not None or tiktoken_encoding is not None:
            raise ValueError(
                "--tokenizer and --tiktoken cannot be used with .bin inputs; "
                "tokenizer metadata is read from <dataset>.bin.json"
            )
        get_train_batch, get_val_batch, tokenizer = load_bin_data(
            data_path, block_size, batch_size, device
        )
    else:
        if tiktoken_encoding is not None:
            custom_tokenizer = TiktokenTokenizer(tiktoken_encoding)
        elif tokenizer_path is not None:
            custom_tokenizer = BPETokenizer.load(tokenizer_path)
        else:
            custom_tokenizer = None
        get_train_batch, get_val_batch, tokenizer = load_data(
            data_path, block_size, batch_size, device, tokenizer=custom_tokenizer
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
    )
    model = GPT(config).to(device)
    max_lr = lr
    min_lr = max_lr * 0.1
    effective_tokens = batch_size * grad_accum * block_size
    print(
        f"Model: {n_layer}L/{n_head}H/{n_embd}D, "
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params | "
        f"batch {batch_size}x{grad_accum} ({effective_tokens:,} tok/step), "
        f"lr {max_lr:.2e} (warmup {warmup_steps}), save_every {save_every}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.01)

    loss_log = {"steps": [], "train": [], "val": []}
    tokenizer_state = serialize_tokenizer(tokenizer)

    pbar = tqdm(range(max_steps), desc="Training")
    for step in pbar:
        if step % 100 == 0:
            model.eval()
            with torch.no_grad():
                val_losses = []
                for _ in range(20):
                    x, y = get_val_batch()
                    with get_autocast_context(device, resolved_precision):
                        _, loss = model(x, y)
                    val_losses.append(loss.item())
                val_loss = sum(val_losses) / len(val_losses)
                tqdm.write(f"Step {step:5d} | val loss: {val_loss:.4f}")
            model.train()

        step_lr = get_lr(step, warmup_steps, max_steps, max_lr, min_lr)
        for param_group in optimizer.param_groups:
            param_group["lr"] = step_lr

        optimizer.zero_grad()
        step_loss = torch.zeros((), device=device)
        for _ in range(grad_accum):
            x, y = get_train_batch()
            with get_autocast_context(device, resolved_precision):
                _, loss = model(x, y)
            (loss / grad_accum).backward()
            step_loss += loss.detach() / grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        step_loss_value = step_loss.item()
        pbar.set_postfix(loss=f"{step_loss_value:.4f}", lr=f"{step_lr:.2e}")

        loss_log["steps"].append(step)
        loss_log["train"].append(step_loss_value)
        if step % 100 == 0:
            loss_log["val"].append(val_loss)

        if step > 0 and step % 100 == 0:
            model.eval()
            sample = generate(
                model,
                "To be or not",
                tokenizer,
                max_new_tokens=100,
                temperature=0.8,
            )
            tqdm.write(f"\n--- Step {step} sample ---\n{sample}\n---\n")
            model.train()

        if save_every > 0 and step > 0 and step % save_every == 0:
            torch.save(
                {
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    **tokenizer_state,
                },
                out_dir / f"checkpoint_{step}.pt",
            )

    torch.save(
        {
            "step": max_steps,
            "model_state_dict": model.state_dict(),
            "config": config,
            **tokenizer_state,
        },
        out_dir / "checkpoint_final.pt",
    )

    with (out_dir / "loss_log.json").open("w", encoding="utf-8") as f:
        json.dump(loss_log, f)

    return model, tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a GPT model from scratch")
    parser.add_argument("data_path", nargs="?", default="./data/shakespeare.txt")
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-layer", type=int, default=6)
    parser.add_argument("--n-head", type=int, default=6)
    parser.add_argument("--n-embd", type=int, default=384)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--tiktoken", default=None)
    parser.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp32"),
        default="auto",
        help="Training precision: auto uses bf16 AMP on native CUDA, else fp32",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=1000)
    args = parser.parse_args()
    train(
        args.data_path,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        block_size=args.block_size,
        output_dir=args.output_dir,
        tokenizer_path=args.tokenizer,
        tiktoken_encoding=args.tiktoken,
        precision=args.precision,
        lr=args.lr,
        warmup_steps=args.warmup_steps,
        grad_accum=args.grad_accum,
        save_every=args.save_every,
    )
