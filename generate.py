import argparse
import math

import torch

from model import GPT
from tokenizer import load_tokenizer_from_checkpoint


def validate_sampling_params(temperature, top_k, top_p):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite number > 0")
    if top_k < 0:
        raise ValueError("top_k must be >= 0")
    if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be a finite number in (0.0, 1.0]")


def filter_logits(logits, temperature=0.8, top_k=40, top_p=1.0):
    validate_sampling_params(temperature, top_k, top_p)
    shifted_logits = logits - logits.amax(dim=-1, keepdim=True)
    min_temp = torch.finfo(shifted_logits.dtype).tiny
    if temperature < min_temp:
        scaled_logits = torch.where(
            shifted_logits == 0,
            torch.zeros_like(shifted_logits),
            torch.full_like(shifted_logits, float("-inf")),
        )
    else:
        scaled_logits = shifted_logits / temperature

    if top_k > 0:
        effective_top_k = min(top_k, scaled_logits.size(-1))
        values, _ = torch.topk(scaled_logits, effective_top_k)
        scaled_logits = scaled_logits.masked_fill(
            scaled_logits < values[:, -1:], float("-inf")
        )

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_tokens_to_remove = cumulative_probs >= top_p
        sorted_tokens_to_remove[:, 1:] = sorted_tokens_to_remove[:, :-1].clone()
        sorted_tokens_to_remove[:, 0] = False

        tokens_to_remove = torch.zeros_like(
            sorted_tokens_to_remove, dtype=torch.bool
        ).scatter(1, sorted_indices, sorted_tokens_to_remove)
        scaled_logits = scaled_logits.masked_fill(tokens_to_remove, float("-inf"))

    return scaled_logits


@torch.no_grad()
def generate(
    model,
    prompt,
    tokenizer,
    max_new_tokens=200,
    temperature=0.8,
    top_k=40,
    top_p=1.0,
):
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    validate_sampling_params(temperature, top_k, top_p)

    device = next(model.parameters()).device
    tokens = tokenizer.encode(prompt)
    if not tokens:
        raise ValueError("Prompt produced zero tokens with the active tokenizer")
    idx = torch.tensor([tokens], dtype=torch.long, device=device)

    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.config.block_size:]
        logits, _ = model(idx_cond)
        filtered_logits = filter_logits(
            logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p
        )
        probs = torch.softmax(filtered_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_token], dim=1)

    return tokenizer.decode(idx[0].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate text from a trained GPT checkpoint")
    parser.add_argument("checkpoint", help="Path to checkpoint file (e.g. checkpoint_final.pt)")
    parser.add_argument("--prompt", default="To be or not", help="Starting text for generation")
    parser.add_argument("--max_new_tokens", type=int, default=200, help="Number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (lower = more deterministic)")
    parser.add_argument("--top_k", type=int, default=40, help="Only sample from top-k most likely tokens (0 disables)")
    parser.add_argument("--top_p", type=float, default=1.0, help="Nucleus sampling cumulative probability threshold in (0, 1]")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    try:
        if args.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")
        validate_sampling_params(args.temperature, args.top_k, args.top_p)
    except ValueError as exc:
        parser.error(str(exc))

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    tokenizer = load_tokenizer_from_checkpoint(checkpoint)

    model = GPT(config)
    model.load_state_dict(checkpoint["model_state_dict"])

    try:
        output = generate(
            model,
            args.prompt,
            tokenizer,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(output)
