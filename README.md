# Train an LLM From Scratch

> **Original work and attribution:** This repository began with the workshop created by [Angelos Perivolaropoulos](https://github.com/angelos-p) in [`angelos-p/llm-from-scratch`](https://github.com/angelos-p/llm-from-scratch). It was detached from the fork network because my work increasingly diverged through additional model experiments, analysis, and large-dataset tooling—not to erase the project’s origin or attribution.

This repository documents my progression from the original Shakespeare workshop model toward training small GPT models on larger datasets. It contains the original workshop material, a runnable reference implementation, eight training runs (up through full GPT-2 Small at `124.4M` parameters), and the BPE / `tiktoken` preprocessing pipeline developed for OpenWebText.

## Experiment Progression

All experiments share the same decoder-only GPT implementation (`model.py`). Models 01–06 ran for 5,000 optimizer steps in fp32, Model-06 was retrained to 25,000 steps (`model-06-25k`), Model-07 scaled to `10L / 10H / 640D` (`81.56M`) with `bfloat16` AMP, and Model-08 scaled to full **GPT-2 Small** (`12L / 12H / 768D`, `124.44M`, `1024`-token context) with AMP `bf16`, `lr=6e-4`, `warmup=500`, and `4×` gradient accumulation (`8,192` tok/step). The runs differ in model capacity, context length, dataset, tokenizer/vocabulary size, effective batch size, weight initialization, LR schedule, precision, and token budget.

| Run | Dataset | Tokenizer / Vocab | Architecture | Batch | Steps | Parameters | Best recorded validation loss | Result |
|-----|---------|------------------:|--------------|------:|------:|-----------:|------------------------------:|--------|
| **model-01** | Shakespeare | Char (65) | 6 layers, 6 heads, width 384 | 64 | 5,000 | 10,770,816 | 1.5748 at step 1,400 | Strong overfitting after the minimum |
| **model-02** | Shakespeare | Char (65) | 3 layers, 4 heads, width 112 | 64 | 5,000 | 492,128 | 1.7436 at step 4,900 | Continued generalization through the run |
| **model-03** | OpenWebText | Char (30,993) | 3 layers, 4 heads, width 112 | 16 | 5,000 | 3,956,064 | 2.3595 at step 4,400 | Large improvement followed by a late plateau |
| **model-04** | OpenWebText | Byte-level BPE (10,000) | 6 layers, 6 heads, width 384 | 16 | 5,000 | 14,585,856 | 5.9770 at step 4,800 | Steady drop through the run; English words and punctuation, no sentence-level coherence yet |
| **model-05** | OpenWebText | `tiktoken` GPT-2 (50,257) | 6 layers, 6 heads, width 384 | 16 | 5,000 | 30,044,544 | 6.1052 at step 4,700 | Steady drop through the run; cleaner phrasing and quote structure, held back by default `wpe` init and 5K-step budget |
| **model-06** | OpenWebText | `tiktoken` GPT-2 (50,257) | 6 layers, 6 heads, width 384 + GPT-2 init | 16 | 5,000 | 30,044,544 | 4.8664 at step 4,800 | Beats Model-05's 5K best by step 700; 3.45× lower perplexity (`129.9` vs `448.2`) and coherent multi-sentence paragraphs |
| **model-06 (25K)** | OpenWebText | `tiktoken` GPT-2 (50,257) | 6 layers, 6 heads, width 384 + GPT-2 init | 16 | 25,000 | 30,044,544 | 4.1087 at step 24,600 | Pure `--max-steps 25000` retrain; beats 5K best at step 5,200, cuts perplexity 2.13× (`60.9` vs `129.9`), still descending with no overfitting |
| **model-07** | OpenWebText | `tiktoken` GPT-2 (50,257) | 10 layers, 10 heads, width 640 + AMP `bf16` | 16 | 25,000 | 81,564,800 | 4.2825 at step 24,600 | AMP `bf16` fits 2.71× params (4.63× MLP, 60.4% blocks) in the same ~5.6 GiB VRAM; lags early under fixed `lr=1e-3`, then descends 29–36% faster than M6-25k past 10K |
| **model-08** | OpenWebText | `tiktoken` GPT-2 (50,257) | 12L / 12H / 768D (GPT-2 Small), `T=1024`, AMP `bf16`, `lr=6e-4` | 2×4 | 25,000 | 124,439,808 | 3.7388 at step 22,100 | Full GPT-2 Small (`68.4%` blocks, `7.99×` M6 MLP) in `~4.9 GiB` VRAM; beats M6-25k on matched 256-ctx (`4.0136` vs `4.1862`) and hits `3.8879` (`PPL 48.8`) on 1024-ctx |

Validation is evaluated every 100 steps, so the table reports the best **recorded** validation value rather than a continuously observed minimum. Loss values across different tokenizers (characters vs. 10K BPE vs. 50,257 GPT-2 `tiktoken`) are not directly comparable because larger vocabularies predict longer subword chunks per token (~3.82 chars/tok for 10K BPE, ~4.36 chars/tok for GPT-2 `tiktoken`). In addition, Model-08's logged validation evaluates `20 × 2 = 40` sequences of `1,024` tokens (vs. `20 × 16 = 320` sequences of `256` tokens for Models 06–07), making its logged validation ~2.2× noisier and on longer context—use the fixed-seed 409.6K-token validation tables below for direct comparisons.

The experiment artifacts live locally under `model-01/` through `model-08/` (including `model-06-25k/`). Checkpoints and loss logs are intentionally ignored by Git; `model-01` through `model-03` curves are plotted in [`analysis.ipynb`](analysis.ipynb), while `model-04` through `model-08` summaries live under [`docs/feature/bpe-tokenizer/model-04-results.webp`](docs/feature/bpe-tokenizer/model-04-results.webp), [`docs/feature/tiktoken-gpt2/model-05-results.webp`](docs/feature/tiktoken-gpt2/model-05-results.webp), [`docs/feature/gpt2-weight-init/model-06-results.webp`](docs/feature/gpt2-weight-init/model-06-results.webp), [`docs/feat/retrain-model6-checkpoints/model-06-25k-results.webp`](docs/feat/retrain-model6-checkpoints/model-06-25k-results.webp), [`docs/feat/amp-bf16-model-07/model-07-results.webp`](docs/feat/amp-bf16-model-07/model-07-results.webp), and [`docs/feat/gpt2-small-grad-accum/model-08-results.webp`](docs/feat/gpt2-small-grad-accum/model-08-results.webp).

### Model 01: The Original Workshop Model

Model-01 is the first model created by following the original workshop. It uses the workshop’s default medium configuration:

```text
Dataset:       Shakespeare
Vocabulary:    65 characters
Architecture:  6 layers / 6 heads / 384 embedding dimensions
Context:       256 characters
Batch size:    64
Parameters:    10,770,816
Steps:         5,000
```

The model learned the training set aggressively. Its best recorded validation loss was **1.5748 at step 1,400**, but training loss continued falling while validation loss rose to **3.9216 at step 4,900**. This is the clearest overfitting run in the project: the model had enough capacity to increasingly memorize the approximately 1.1-million-character Shakespeare corpus instead of continuing to generalize.

### Model 02: Testing a Smaller Model

The workshop suggests that a model around 0.5M parameters may be better matched to the small Shakespeare dataset. Model-02 was my attempt to reproduce and analyze that claim while keeping the dataset, tokenizer, context length, optimizer, batch size, and training duration consistent with model-01.

The workshop uses 2 layers, 2 heads, and width 128 as an illustrative ~0.5M configuration. The actual model-02 experiment instead uses a custom architecture that reaches approximately the same parameter target:

```text
Dataset:       Shakespeare
Vocabulary:    65 characters
Architecture:  3 layers / 4 heads / 112 embedding dimensions
Context:       256 characters
Batch size:    64
Parameters:    492,128
Steps:         5,000
```

Model-02 learned more slowly than model-01, but its validation loss continued trending downward throughout the run. Its best and last recorded validation value was **1.7436 at step 4,900**, without the large train/validation divergence seen in model-01.

This run supports the practical lesson that model capacity needs to be matched to the amount of available data. The larger model reached a lower validation loss earlier, but the smaller model generalized much more consistently over the full training run.

### Model 03: Scaling the Dataset

Model-03 explores the other side of that relationship: instead of making the model smaller for Shakespeare, what happens if the small model is given substantially more data?

The experiment uses the transformer-body configuration from model-02 and attempts to train on [Skylion007/OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext), an open replication of the WebText dataset used in the development of GPT-2.

#### Preparing a dataset that does not fit in RAM

The downloaded Parquet shards totaled roughly **24 GB** locally and could not be loaded into RAM as one in-memory token array. To make step-based random sampling possible, I added [`preprocess.py`](preprocess.py).

The preprocessing pipeline:

1. recursively discovers Parquet files;
2. reads their `text` columns in batches;
3. builds a sorted vocabulary from every distinct character;
4. converts each Unicode character to a `uint16` token ID;
5. writes the tokens to a `.bin` file; and
6. writes the dtype and vocabulary to an adjacent `.bin.json` metadata file.

[`train.py`](train.py) detects `.bin` input and opens it with a NumPy memory map. This keeps the full token dataset on disk while copying only sampled training and validation batches into RAM and GPU memory.

```bash
uv run python preprocess.py data/openwebtext --output data/openwebtext.bin
uv run python train.py data/openwebtext.bin
```

The raw OpenWebText data and generated binary files are not included in this repository.

#### The character-vocabulary problem

Using the original character tokenizer on OpenWebText expanded the vocabulary from **65 Shakespeare characters to 30,993 distinct Unicode characters**. Although model-03 kept model-02’s 3-layer, 4-head, width-112 transformer body, the much larger tied token-embedding/output matrix increased the complete model from **492,128 to 3,956,064 parameters**.

The first batch-64 attempt ran out of CUDA memory on my **NVIDIA GeForce RTX 3060 Ti with 8 GB of VRAM**. Reducing the batch size to 16 allowed the experiment to run:

```text
Dataset:       locally prepared OpenWebText
Vocabulary:    30,993 characters
Architecture:  3 layers / 4 heads / 112 embedding dimensions
Context:       256 characters
Batch size:    16
Parameters:    3,956,064
Steps:         5,000
```

Model-03 clearly learned during the run. Validation loss fell from **10.5259 at initialization to 2.3595 at step 4,400**. The last recorded value was **2.3629 at step 4,900**, a very small increase from the minimum. I interpret this as a late plateau rather than the severe overfitting seen in model-01.

This was only a short exploratory run. Five thousand random-batch steps expose the model to a tiny fraction of a dataset this large, so model-03 should not be considered a fully trained OpenWebText model.

#### Current hypothesis

My current hypothesis is that model-03 has the opposite capacity mismatch from model-01:

- model-01 had too many model parameters for the amount of training data;
- model-03 may have too many vocabulary entries for the useful capacity of its small transformer body.

The 30,993-character vocabulary includes rare Unicode characters that may receive very little training signal while still consuming embedding capacity and expanding the next-token prediction space. The vocabulary increase alone accounts for most of the jump from the 0.49M model to the 3.96M model.

This is a working theory, not a conclusion established by the current run. The model may also benefit from substantially more optimization steps, improved document boundaries, or a different validation split.

### Model 04: 10K Byte-Level BPE & Scaling Back Up to 6L/6H/384D

Model-04 replaces the raw 30,993-character vocabulary with a **10,000-token byte-level BPE tokenizer** trained on the first 4 of 76 OpenWebText Parquet shards (`tokenizer.py` + `preprocess.py`) and scales the transformer body back up to `6 layers / 6 heads / 384 width`:

```text
Dataset:       locally prepared OpenWebText (10K BPE, 9.80B tokens)
Vocabulary:    10,000 byte-level BPE tokens (including <|endoftext|> doc boundary)
Architecture:  6 layers / 6 heads / 384 embedding dimensions
Context:       256 tokens (~978 characters effective context)
Batch size:    16
Parameters:    14,585,856 (26.3% token embeddings / 73.0% transformer blocks)
Steps:         5,000 (~5m 34s on RTX 3060 Ti)
```

Encoding all 7.61M OpenWebText documents with the 10K BPE tokenizer shrank the binary dataset from **37.4B characters (74.8 GB)** to **9.80B tokens (~19.6 GB)** — a **3.82× compression ratio** — while inserting `<|endoftext|>` between documents.

Validation loss fell steadily from **9.3662 at initialization to 5.9770 at step 4,800** (`5.9927` at step 4,900) with no overfitting. Because 5,000 steps at batch size 16 only covers 20.5M tokens (~0.2% of OpenWebText), the model is still clearly undertrained and descending at the end of the run. Note that `preprocess.py` now writes BPE or `tiktoken` `.bin` files, while `train.py` still loads legacy character `.bin` files such as `data/openwebtext.bin`.

### Model 05: GPT-2 `tiktoken` (50,257 Vocab) at 6L/6H/384D

Model-05 swaps out the custom 10K BPE tokenizer for OpenAI's standard **GPT-2 `tiktoken` encoding (`50,257` tokens)** while keeping the exact same `6L / 6H / 384D` transformer body, context length, batch size, and 5,000-step budget as Model-04:

```text
Dataset:       locally prepared OpenWebText (tiktoken gpt2, 8.59B tokens)
Vocabulary:    50,257 GPT-2 BPE tokens (including <|endoftext|> = ID 50256)
Architecture:  6 layers / 6 heads / 384 embedding dimensions
Context:       256 tokens (~1,115 characters effective context)
Batch size:    16
Parameters:    30,044,544 (64.2% token embeddings / 35.4% transformer blocks)
Steps:         5,000 (~10m 41s on RTX 3060 Ti, ~4.6 GiB PyTorch reserved VRAM)
```

Encoding all 7.61M OpenWebText documents with `tiktoken` (`encode_ordinary_batch`) finished in **17m 05s** and produced **8,589,485,105 tokens (~17.18 GB)** — a **4.36× compression ratio** over raw characters (and 12.3% fewer tokens than Model-04's 10K BPE).

Validation loss dropped from **10.9886 at initialization to 6.1052 at step 4,700** (`6.1547` at step 4,900) with no overfitting. Even with a 5× larger prediction vocabulary, best recorded validation loss landed only `+0.13` nats above Model-04 (`6.1052` vs. `5.9770`; `+0.16` at step 4,900) while covering ~14% more text per token, producing visibly cleaner English phrasing and news-style quotation structure — though 5,000 steps (20.48M tokens, ~0.24% of OpenWebText) still leaves the 30M model heavily undertrained.

### Model 06: GPT-2 Weight Initialization A/B Test

Model-06 keeps **every single hyperparameter identical to Model-05** (`6L / 6H / 384D`, `tiktoken` GPT-2 `50,257` vocab, `block_size=256`, `batch_size=16`, `5,000` steps, `data/openwebtext_gpt2.bin`) and changes only weight initialization in [`model.py`](model.py) to match Section 2.3 of the GPT-2 paper:

- `N(0, 0.02)` on all `nn.Linear` and `nn.Embedding` weights (including `wpe` and tied `wte`/`lm_head`);
- zero initialization on `nn.Linear` biases; and
- residual output projection scaling `std = 0.02 / sqrt(2 * n_layer)` on every attention and MLP `c_proj.weight`.

Previously, PyTorch initialized `wpe` with `std = 1.0` while weight tying overwrote `wte` with `lm_head`'s Kaiming `std ≈ 0.029`, leaving position noise **34× louder** than token identity at initialization (and still `19.0×` larger across the full tables at step 5,000 in Model-05, accounting for ~99.7% of full-table embedding variance and ~99.5% of input variance on a validation batch).

```text
Dataset:       locally prepared OpenWebText (tiktoken gpt2, 8.59B tokens)
Vocabulary:    50,257 GPT-2 BPE tokens (including <|endoftext|> = ID 50256)
Architecture:  6 layers / 6 heads / 384 embedding dimensions (GPT-2 weight init)
Context:       256 tokens (~1,115 characters effective context)
Batch size:    16
Parameters:    30,044,544 (unchanged)
Steps:         5,000 (~10m 44s on RTX 3060 Ti)
```

Fixing initialization alone dropped best recorded validation loss from **6.1052** (Model-05, step 4,700) to **4.8664** at step 4,800 (`4.9323` at step 4,900) — a **`-1.24` nat improvement** (**3.45× lower perplexity**, `129.9` vs. `448.2`; `1.61` vs. `2.02` bits/char). Model-06 surpassed Model-05's entire 5,000-step best by **step 700** (`6.0099`), balanced trained embedding scales (`wpe/wte` ratio `0.78×` vs. `19.0×`), and shifted generated text from word fragments into coherent multi-sentence paragraphs while still seeing only 20.48M tokens (~0.24% of OpenWebText).

#### Model 06 Extended Retrain: 5K → 25K Steps

To isolate step budget from every other variable, Model-06 was retrained from scratch into `model-06-25k/` with **no code or hyperparameter changes** other than `--max-steps 25000`:

```text
Steps:         25,000 (5× the 5K run; ~54m 52s on RTX 3060 Ti)
Tokens seen:   102.4M tokens (~1.19% of OpenWebText; ~3.4 tokens/param)
Checkpoints:   25 files (checkpoint_1000.pt .. checkpoint_24000.pt + checkpoint_final.pt, 3.01 GB)
```

Best recorded validation loss dropped from **4.8664** (5K run, step 4,800) to **4.1087** at step 24,600 (`4.1777` at step 24,900; last-100-step mean training loss `4.1470`) — a **`-0.76` nat improvement** (**2.13× lower perplexity**, `60.9` vs. `129.9`; `1.36` vs. `1.61` bits/char) with no sign of overfitting.

Evaluating the saved `.pt` checkpoints on the same fixed-seed validation sample (**100 batches × `batch_size=16` × `block_size=256` = 409,600 tokens**, sampled from the last 10% validation split via `np.random.default_rng(12345).integers(int(0.9 * len(tokens)), len(tokens) - 256, size=(100, 16))`; BPC uses the exact OpenWebText corpus ratio `4.357` chars/tok = `37,424,840,511 / 8,589,485,105`) directly compares the 5K and 25K runs across checkpoints:

| Checkpoint | Tokens seen | Fixed val loss | Δ vs. prior 5K | Perplexity | BPC | `wpe / wte` | Weight L2 norm |
|------------|------------:|---------------:|---------------:|-----------:|----:|------------:|---------------:|
| `model-06` · `checkpoint_1000.pt` | 4.1M | 5.7982 | — | 329.7 | 1.92 | 0.73× | 217.3 |
| `model-06` · `checkpoint_2000.pt` | 8.2M | 5.4006 | — | 221.5 | 1.79 | 0.77× | 255.6 |
| `model-06` · `checkpoint_3000.pt` | 12.3M | 5.1499 | — | 172.4 | 1.71 | 0.78× | 273.9 |
| `model-06` · `checkpoint_4000.pt` | 16.4M | 4.9881 | — | 146.7 | 1.65 | 0.78× | 280.0 |
| `model-06` · `checkpoint_final.pt` (5K) | 20.5M | **4.9029** | baseline | 134.7 | 1.62 | 0.78× | 281.5 |
| `model-06-25k` · `checkpoint_5000.pt` | 20.5M | 4.9207 | +0.0178 vs. 5K | 137.1 | 1.63 | 0.80× | 376.7 |
| `model-06-25k` · `checkpoint_10000.pt` | 41.0M | 4.5451 | -0.3756 | 94.2 | 1.50 | 0.81× | 469.5 |
| `model-06-25k` · `checkpoint_15000.pt` | 61.4M | 4.3551 | -0.1899 | 77.9 | 1.44 | 0.80× | 501.9 |
| `model-06-25k` · `checkpoint_20000.pt` | 81.9M | 4.2408 | -0.1143 | 69.5 | 1.40 | 0.79× | 507.6 |
| `model-06-25k` · `checkpoint_final.pt` (25K) | 102.4M | **4.1862** | -0.0547 | 65.8 | 1.39 | 0.79× | 506.9 |

Key takeaways from the checkpoint comparison:

- **Cosine LR schedule effect (steps 1K–5K):** Because `get_lr` decays cosine over `max_steps`, the 5K run anneals LR early (`1.89e-4` at step 4,000) while the 25K run stays near peak LR (`9.47e-4` at step 4,000; `9.17e-4` at step 5,000). On the fixed validation set, the 25K run tracks slightly behind at matched early steps (`5.8122` at 1K, `5.4278` at 2K, `5.2080` at 3K, `5.0594` at 4K — peaking `+0.0713` nats above 5K at 4K) and finishes step 5,000 marginally behind (`4.9207` vs. `4.9029`), before overtaking 5K's best logged val at **step 5,200** (`4.8591`) and pulling away by **`-0.72` nats** (`2.05×` lower fixed-val perplexity) by step 25,000.
- **Smooth power-law diminishing returns:** Each additional 5,000-step (+20.5M token) block yields `-0.3756`, `-0.1899`, `-0.1143`, and `-0.0547` nats on the fixed validation set — still descending cleanly at 25K steps (~1/6th of a ~600M-token Chinchilla budget for 30M parameters).
- **Stable embedding balance:** After settling from `0.72×` at step 1,000, the `wpe / wte` standard-deviation ratio stays locked between `0.78×` and `0.81×` from step 2,000 all the way through step 25,000 (`0.79×` final), confirming GPT-2 initialization remains well-conditioned at 5× longer training.

See [`docs/feat/retrain-model6-checkpoints/model-06-25k-results.webp`](docs/feat/retrain-model6-checkpoints/model-06-25k-results.webp) for loss curves, matched-step LR zoom, checkpoint metrics, and side-by-side CLI generation samples.

#### Model 06 Decoding & Attention-Head Diagnostics (Nucleus Sampling vs. Top-k)

To investigate repetition loops (`"the second largest ... the second largest"`) and immediate word stutters (`"campaign campaign"`, `"future future"`) in Model-06's samples — and test whether the `6L / 6H / 384D` attention heads still have headroom — [`generate.py`](generate.py) now supports nucleus sampling (`--top_p`, via `filter_logits`), mutually exclusive with `--top_k` and defaulting `--temperature` to `1.0` so `--top_p 0.9` runs pure Holtzman nucleus sampling out of the box.

Evaluating **100 held-out OpenWebText validation prefixes** (16 tokens without `<|endoftext|>` → 200 generated tokens, sampled via `np.random.default_rng(12345)` from the last 10% split; CUDA `bs=25`, `seed=42`) on `model-06-25k/checkpoint_final.pt` reproduces the core dynamics of Holtzman et al. (*The Curious Case of Neural Text Degeneration*, 2019):

| Decoding Config | End Loop (Fig. 9) | Any 3× Loop | 4-gram Rep | Iso Word Stut (/1k) | Gen PPL (Gold = 63.1) | Median `k_eff` |
|-----------------|------------------:|------------:|-----------:|--------------------:|----------------------:|---------------:|
| **Human Gold** | **0.0%** | **0.0%** | **2.15%** | **0.89** | **63.1** | — |
| Greedy (`k=1, t=1.0`) | 91.0% | 96.0% | 85.99% | 1.37 | 1.7 | 1 |
| `top_p=0.5, t=1.0` | 28.0% | 33.0% | 29.12% | 1.37 | 4.9 | 3 |
| `top_k=40, t=0.7` | 6.0% | 17.0% | 21.37% | 2.48 | 5.6 | 40 |
| `top_p=0.9, t=0.8` | 7.0% | 13.0% | 14.52% | 1.34 | 8.4 | 16 |
| `top_k=40, t=0.8` (old default) | 5.0% | 12.0% | 12.97% | 1.98 | 7.8 | 40 |
| `top_k=40, t=1.0` | 3.0% | 7.0% | 4.98% | 1.42 | 13.3 | 40 |
| `top_p=0.8, t=1.0` | 3.0% | 4.0% | 3.24% | 1.63 | 20.1 | 54 |
| `top_p=0.9, t=1.0` | 3.0% | 5.0% | 3.19% | 1.68 | 34.0 | 270 |
| **`top_p=0.95, t=1.0`** | **0.0%** | **0.0%** | **0.89%** | **1.39** | **50.1** | **984** |
| Pure sampling (`t=1.0`) | 0.0% | 0.0% | 0.26% | 0.94 | 85.1 | 50,257 |

Key findings from the decoding sweep, checkpoint trajectory, and 36-head attention / logit-lens analysis (50 validation sequences of `block_size=256`, `np.random.default_rng(12345)`):

- **Temperature `0.8` was the primary loop trigger — and stacks badly with `top_p`:** Raising temperature from `0.8` → `1.0` at `top_k=40` alone cuts 4-gram repetition `2.6×` (`12.97%` → `4.98%`). Combining `top_p=0.9` with `t=0.8` actually *worsens* loops (`7.0%` end loops, `14.52%` 4-gram rep) because `t=0.8` collapses median nucleus size `k_eff` from `270` down to `16`.
- **Small-model nucleus calibration:** At `t=1.0`, `top_p=0.95` produced `0.0%` end/any-3× loops on this 100-prompt evaluation (`0.89%` 4-gram rep) and brings generation perplexity closest to human gold (`50.1` vs. `63.1`), while `top_p=0.9` (`median k_eff = 270`) and `top_k=40, t=1.0` trade a small loop rate (`3.0%`) for tighter tail control while Model-06 still sits at validation PPL `65.8`.
- **The 5K → 25K repetition paradox:** Across `model-06-25k` checkpoints (`5K → 10K → 15K → 20K → 25K`), isolated word stutters dropped nearly in half relative to `model-06` 5K (`3.87/1k` → `1.98/1k` under `k=40, t=0.8`), **yet 4-gram repetition climbed from `5.46%` → `12.97%`** under `k=40, t=0.8` (while remaining substantially lower — `0.46%` → `3.19%` — under `top_p=0.9, t=1.0`). As the model got sharper and built stronger copy circuits, `t=0.8` amplified those circuits into runaway loops.
- **Attention-head circuits & remaining headroom:** All 36 heads (`6L × 6H`) show healthy circuit formation — two previous-token heads led by `L0H2` (`0.506` at 5K → `0.684` at 25K), four induction heads (`L1H0 = 0.351`, `L3H5 = 0.256`, `L4H3 = 0.227`, `L5H2 = 0.164`), and spontaneous position-0 attention sinks up to `0.395` (`L3H5`). At the same time, **5 early-layer heads remain 87%–98% uniform** (`L0H4: 0.978`, `L0H3: 0.961`, `L1H2: 0.908`, `L1H4: 0.897`, `L0H0: 0.874`), and logit-lens probing shows tied `wte`/`lm_head` alpha-word self-echo dropping 700× across Block 0 (`99.50%` → `0.141%`) down to `0.044%` at Layer 4 and **`0.068%` at Layer 5** (roughly `6.9×` the observed OpenWebText sample rate of `0.010%` — `1` immediate repeat across `10,055` eligible alpha-word tokens, so the exact multiplier has wide sample variance). Combined with the still-diffuse early heads, `L0H2` continuing to sharpen through step 25K, and `102.4M` tokens remaining well below Chinchilla optimal, the `6L / 6H / 384D` attention body shows clear headroom for longer training.

See [`docs/feat/nucleus-sampling-diagnostics/nucleus-diagnostics-results.webp`](docs/feat/nucleus-sampling-diagnostics/nucleus-diagnostics-results.webp) for the decoding sweep, 5K → 25K trajectory, 6×6 attention-head heatmap, logit-lens echo curve, and side-by-side CLI samples.

### Model 07: AMP `bfloat16` & Rebalancing Capacity Toward MLPs (`10L/10H/640D`)

In Model-06 (`6L / 6H / 384D`), **64.2%** of all parameters (`19.30M / 30.04M`) lived inside the single tied token-embedding matrix (`wte` ≡ `lm_head`), leaving only **23.6%** (`7.09M`) for MLPs and **11.8%** (`3.55M`) for attention. Adding `bfloat16` automatic mixed precision (`--precision auto|bf16|fp32`, defaulting to `bf16` on native-bf16 CUDA GPUs and `fp32` elsewhere while keeping fp32 master weights, AdamW states, and saved checkpoints) to [`train.py`](train.py) freed ~1 GiB of VRAM and sped up `6L/6H/384D` by ~1.8× in a matched RTX 3060 Ti `bs=16, T=256` microbenchmark (`4.59 → 3.62 GiB` PyTorch reserved, `109 → 61 ms/step`).

Model-07 reinvests that freed ~1 GiB directly into transformer depth and width (`10L / 10H / 640D`, `head_dim=64`), shifting the parameter majority away from token embeddings and into the transformer blocks (**60.4%** blocks, with **40.2% MLPs overtaking 39.4% `wte`**) while holding the dataset, batch size, optimizer, and 25,000-step budget identical to `model-06-25k`:

```text
Dataset:       locally prepared OpenWebText (tiktoken gpt2, 8.59B tokens)
Vocabulary:    50,257 GPT-2 BPE tokens (including <|endoftext|> = ID 50256)
Architecture:  10 layers / 10 heads / 640 embedding dimensions (GPT-2 weight init)
Precision:     AMP bfloat16 (--precision auto -> bf16; fp32 master weights & checkpoints)
Context:       256 tokens
Batch size:    16
Parameters:    81,564,800 (40.2% MLP / 39.4% wte / 20.1% attn; 4.63× Model-06 MLP)
Steps:         25,000 (1h 03m 08s on RTX 3060 Ti, ~5.66 GiB total GPU VRAM)
Tokens seen:   102.4M tokens (~1.19% of OpenWebText; ~1.25 tokens/param)
Checkpoints:   25 files (311.2 MiB each, 7.60 GiB in model-07/)
```

Evaluating the saved `.pt` checkpoints on the exact same fixed-seed validation sample (**100 batches × `batch_size=16` × `block_size=256` = 409,600 tokens**, `np.random.default_rng(12345)`) against `model-06-25k`:

| Checkpoint | Tokens seen | Fixed val loss | Δ / 5K | vs. M6-25k | Perplexity | BPC | `wpe / wte` | Weight L2 norm |
|------------|------------:|---------------:|-------:|-----------:|-----------:|----:|------------:|---------------:|
| `model-07` · `checkpoint_5000.pt` | 20.5M | 5.1920 | — | +0.2713 | 179.8 | 1.72 | 0.81× | 566.9 |
| `model-07` · `checkpoint_10000.pt` | 41.0M | 4.8206 | -0.3714 | +0.2755 | 124.0 | 1.60 | 0.81× | 738.5 |
| `model-07` · `checkpoint_15000.pt` | 61.4M | 4.5751 | -0.2455 | +0.2200 | 97.0 | 1.51 | 0.82× | 789.3 |
| `model-07` · `checkpoint_20000.pt` | 81.9M | 4.4195 | -0.1556 | +0.1787 | 83.1 | 1.46 | 0.83× | 795.9 |
| `model-07` · `checkpoint_final.pt` (25K) | 102.4M | **4.3464** | -0.0731 | +0.1602 | 77.2 | 1.44 | 0.84× | 793.4 |
| `model-06-25k` · `checkpoint_final.pt` (ref) | 102.4M | **4.1862** | -0.0547 | baseline | 65.8 | 1.39 | 0.79× | 506.9 |

Key findings from Model-07:

- **AMP `bf16` fits the larger model cleanly inside 8 GB VRAM:** Fitting `2.71×` more parameters (`4.63×` larger MLP blocks) landed at `~5.66 GiB` total GPU VRAM (matching FP32 Model-06's `~5.63 GiB`) and finished 25,000 steps in `1h 03m 08s` (only `+15%` longer than Model-06-25k's `54m 52s`). Evaluating `model-07/checkpoint_final.pt` in `bf16` vs. `fp32` matched within `0.0001` nats (`4.3465` vs. `4.3464`), and `wpe / wte` stayed well-conditioned (`0.81×–0.84×`) throughout.
- **Why Model-07 trailed Model-06-25k at 25K steps (`4.2825` vs. `4.1087` best logged val):** Holding `train.py`'s fixed `max_lr = 1e-3`, `warmup_steps = 100`, and `batch_size = 16` constant suggests two likely scaling bottlenecks (hypotheses not yet isolated by an LR ablation):
  1. **Possibly hot LR for `640D` / `10L`:** During steps 0–10K (`lr` between `1e-3` and `6.92e-4`), Model-07 fell `+0.2755` nats behind `model-06-25k` on fixed val. Once cosine decay cooled `lr` below `~6.9e-4` (steps 10K–25K), Model-07 dropped **29%–36% faster per 5K steps** than `model-06-25k` (`-0.2455` vs. `-0.1899`, `-0.1556` vs. `-0.1143`, `-0.0731` vs. `-0.0547`), narrowing the gap from `+0.2755` down to `+0.1602`. Width-scaled (μP) heuristics suggest `640D` may prefer `~6e-4` peak LR (matching GPT-2 Small) and longer warmup.
  2. **Severe undertraining at `1.25` tokens/param:** `102.4M` tokens is ~16× below Chinchilla optimal (`~1.63B` tokens) for an `81.6M` model, leaving its `4.63×` larger MLP body still steeply descending at step 25,000.

See [`docs/feat/amp-bf16-model-07/model-07-results.webp`](docs/feat/amp-bf16-model-07/model-07-results.webp) for the 25K loss curves, parameter budget rebalance, M7 − M6-25k validation gap trajectory, checkpoint metrics, and side-by-side CLI samples.

### Model 08: Full GPT-2 Small (`12L/12H/768D`, `T=1024`) with Gradient Accumulation & Tuned LR

To act directly on the Model-07 findings—and train a full **GPT-2 Small (`124.44M` parameters, `1024`-token context)** on the 8 GB RTX 3060 Ti—[`train.py`](train.py) now exposes `--lr`, `--warmup-steps`, `--grad-accum`, and `--save-every` (all backwards-compatible with earlier defaults). Using micro-batch size `2` with `4×` gradient accumulation (`8,192` tokens/step) keeps peak GPU VRAM at a comfortable **`~4.93 GiB`** (`2.7 GiB` headroom), while lowering peak LR to `6e-4` (the GPT-3 125M Table 2.1 / nanoGPT GPT-2 Small default) with `500`-step warmup and scaling to `204.8M` tokens (`2×` Model-06-25k and Model-07) shifts **68.4%** of parameters into the transformer blocks (**45.5% MLP**, `7.99×` Model-06's MLP; `wte` down to `31.0%`):

```bash
uv run python train.py data/openwebtext_gpt2.bin \
  --n-layer 12 --n-head 12 --n-embd 768 --block-size 1024 \
  --batch-size 2 --grad-accum 4 --lr 6e-4 --warmup-steps 500 \
  --max-steps 25000 --save-every 5000 --output-dir model-08
```

```text
Dataset:       locally prepared OpenWebText (tiktoken gpt2, 8.59B tokens)
Vocabulary:    50,257 GPT-2 BPE tokens (including <|endoftext|> = ID 50256)
Architecture:  12 layers / 12 heads / 768 embedding dimensions (GPT-2 Small + GPT-2 init)
Precision:     AMP bfloat16 (--precision auto -> bf16; fp32 master weights & checkpoints)
Context:       1,024 tokens (4× Models 01–07)
Batch size:    2 micro-batch × 4 grad_accum = 8 sequences (8,192 tokens/step)
LR schedule:   max_lr=6e-4, min_lr=6e-5, warmup_steps=500, cosine decay
Parameters:    124,439,808 (45.5% MLP / 31.0% wte / 22.8% attn; 4.14× M6 total, 7.99× M6 MLP)
Steps:         25,000 (2h 43m 57s on RTX 3060 Ti, ~4.93 GiB total GPU VRAM)
Tokens seen:   204.8M tokens (~2.38% of OpenWebText; ~1.65 tokens/param)
Checkpoints:   5 files (--save-every 5000; 474.8 MiB each, 2.32 GiB in model-08/)
```

Evaluating the saved `.pt` checkpoints on **both** the exact matched `256`-token fixed validation set (`100 × 16 × 256 = 409,600` tokens, identical to `model-06-25k` and `model-07`) and a native `1024`-token fixed validation set (`100 × 4 × 1024 = 409,600` tokens, `np.random.default_rng(12345)`):

| Checkpoint | Tokens seen | Fixed val (256) | PPL (256) | Fixed val (1024) | PPL (1024) | BPC (1024) | `wpe / wte` | Weight L2 norm |
|------------|------------:|----------------:|----------:|-----------------:|-----------:|-----------:|------------:|---------------:|
| `model-08` · `checkpoint_5000.pt` | 41.0M | 5.0055 | 149.2 | 4.9571 | 142.2 | 1.64 | 0.82× | 448.9 |
| `model-08` · `checkpoint_10000.pt` | 81.9M | 4.4468 | 85.3 | 4.3379 | 76.5 | 1.44 | 0.70× | 560.5 |
| `model-08` · `checkpoint_15000.pt` | 122.9M | 4.2113 | 67.4 | 4.0902 | 59.8 | 1.35 | 0.67× | 604.1 |
| `model-08` · `checkpoint_20000.pt` | 163.8M | 4.0776 | 59.0 | 3.9547 | 52.2 | 1.31 | 0.67× | 614.0 |
| `model-08` · `checkpoint_final.pt` (25K) | 204.8M | **4.0136** | **55.3** | **3.8879** | **48.8** | **1.29** | 0.67× | 614.7 |
| `model-06-25k` · `checkpoint_final.pt` (ref) | 102.4M | 4.1862 | 65.8 | — | — | 1.39 (256) | 0.79× | 506.9 |
| `model-07` · `checkpoint_final.pt` (ref) | 102.4M | 4.3464 | 77.2 | — | — | 1.44 (256) | 0.84× | 793.4 |

Key findings from Model-08 (noting that this run scales architecture, context length, LR/warmup, effective batch size, and token budget together rather than isolating a single variable):

- **Beats Model-06-25k even on matched 256-token windows:** On the exact same `256`-token validation sample, Model-08 reaches **`4.0136`** (`PPL 55.3`, `BPC 1.33`)—**`-0.1726` nats** (`1.19×` lower perplexity) below `model-06-25k` (`4.1862`) and **`-0.3328` nats** (`1.39×` lower perplexity) below `model-07` (`4.3464`).
- **Genuine 1024-token context utilization:** Evaluating at native `1024`-token context gives **`3.8879`** (`PPL 48.8`, `BPC 1.29`; best logged 40-sequence val `3.7388` at step 22,100; last-100-step mean train `3.8305`)—**`-0.1257` nats** below the separate 256-token fixed-val set (`4.0136`) and **`-0.1441` nats** like-for-like against positions `0–255` within the exact same 1024-token windows. Breaking down `model-08/checkpoint_final.pt`'s loss across those 1024-token windows shows monotonic improvement through the full context: **`4.0320`** (`pos 0–255`) → **`3.8610`** (`256–511`) → **`3.8452`** (`512–767`) → **`3.8135`** (`768–1023`, **`-0.2185` nats** vs. early positions).
- **Well-conditioned weights under `lr=6e-4` + `grad_accum=4`:** Despite having `1.53×` more parameters than Model-07, Model-08 finished with a **smaller** total weight L2 norm (`614.7` vs. Model-07's `793.4`), stable `wpe / wte` (`0.67×`), and near-exact `bf16` vs. `fp32` eval parity (`3.8882` vs. `3.8879`, Δ `+0.0003` nats). Multi-paragraph samples hold named entities and journalistic structure cleanly across paragraphs without the repetition loops seen at earlier scales.

See [`docs/feat/gpt2-small-grad-accum/model-08-results.webp`](docs/feat/gpt2-small-grad-accum/model-08-results.webp) for the 25K loss curves, 3-generation parameter rebalance, 1024-token position-bucket gains, checkpoint metrics, and CLI generation samples.

### Model 09: Planned Next Steps

Pushing GPT-2 Small (`124.4M`) closer to Chinchilla scaling (`~2.5B` tokens): resuming training from saved checkpoints (with optimizer state), `torch.compile` + TF32 / fused AdamW speedups, decoupled weight decay (`0.1` on 2D weights, `0.0` on biases/LayerNorms), and longer token budgets (500M–2.5B tokens).

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- macOS, Linux, or Windows
- Apple Silicon GPU (MPS), NVIDIA GPU (CUDA), or CPU
- [Jupyter Notebook](https://jupyter.org/) to view and run [`analysis.ipynb`](analysis.ipynb)

Training selects MPS, CUDA, or CPU automatically. Jupyter is only needed for the analysis notebook, not for training or generation.

## Quick Start

Clone the repository and install its dependencies:

```bash
git clone https://github.com/fabstorres/llm-from-scratch.git
cd llm-from-scratch
uv sync
```

### Train on Shakespeare

```bash
uv run python train.py data/shakespeare.txt
```

The data path is optional; without one, `train.py` uses `./data/shakespeare.txt`. The default executable configuration is `6L / 6H / 384D` (`block_size=256`, `batch_size=16`, `max_steps=5000`, `--lr 1e-3`, `--warmup-steps 100`, `--grad-accum 1`, `--save-every 1000`, `--precision auto` which uses `bf16` AMP on native-bf16 CUDA GPUs and `fp32` on MPS/CPU; explicit `--precision bf16` on MPS depends on macOS and PyTorch support), and all hyperparameters plus `--output-dir` can be overridden via CLI flags.

During training, the script:

- evaluates validation loss every 100 steps;
- prints a generated sample every 100 steps;
- saves `checkpoint_<step>.pt` every `--save-every` steps (`1,000` by default; `0` disables periodic checkpoints);
- saves the final model as `checkpoint_final.pt`; and
- writes training history to `loss_log.json`.

### Generate Text

```bash
# Default top-k + temperature sampling
uv run python generate.py checkpoint_final.pt \
  --prompt "To be or not" \
  --max_new_tokens 200 \
  --temperature 0.8 \
  --top_k 40 \
  --seed 42

# Pure nucleus (top-p) sampling (--top_p defaults temperature to 1.0; mutually exclusive with --top_k)
uv run python generate.py checkpoint_final.pt \
  --prompt "The United States" \
  --max_new_tokens 200 \
  --top_p 0.9 \
  --seed 42

# Pure temperature sampling (disable top-k with --top_k 0)
uv run python generate.py checkpoint_final.pt \
  --prompt "The United States" \
  --max_new_tokens 200 \
  --top_k 0 \
  --temperature 0.9 \
  --seed 42
```

| Option | Description |
|--------|-------------|
| `--prompt` | Starting text for generation |
| `--max_new_tokens` | Number of tokens to generate |
| `--temperature` | Sampling temperature (`> 0`; defaults to `1.0` with `--top_p`, else `0.8`) |
| `--top_k` | Sample only from the `k` most likely next tokens (default `40` when `--top_p` is omitted; `0` disables) |
| `--top_p` | Nucleus sampling cumulative probability threshold in `(0, 1]` (mutually exclusive with `--top_k`) |
| `--seed` | Optional random seed for reproducible sampling |

## Current Data Pipeline

Plain-text files are loaded into memory and tokenized directly (character-level by default, or BPE / `tiktoken` when `--tokenizer` or `--tiktoken` is passed). Paths ending in `.bin` use the memory-mapped dataset loader and require adjacent metadata at `<dataset>.bin.json` (supporting custom BPE `.bin` files, `tiktoken` `.bin` files, and legacy character `.bin` files).

For a folder of Parquet files containing a `text` column:

```bash
# Train a 10K byte-level BPE tokenizer and pack OpenWebText
uv run python preprocess.py data/openwebtext --output data/openwebtext_bpe10k.bin --vocab-size 10000
uv run python train.py data/openwebtext_bpe10k.bin --output-dir model-04

# Or pack directly with OpenAI's GPT-2 tiktoken encoding (50,257 vocab)
uv run python preprocess.py data/openwebtext --output data/openwebtext_gpt2.bin --tiktoken gpt2
uv run python train.py data/openwebtext_gpt2.bin --output-dir model-05
```

OpenWebText, generated `.bin` files, checkpoints, loss logs, plots, and model artifacts are intentionally excluded from Git and must be downloaded or generated locally.

## Tokenization

[`tokenizer.py`](tokenizer.py) provides `BPETokenizer` (custom byte-level BPE via `tokenizers<1.0`), `TiktokenTokenizer` (OpenAI `tiktoken` encodings such as `gpt2`, `50,257` vocab, with `<|endoftext|>` document boundaries), and `CharTokenizer` for plain-text Shakespeare runs and backwards compatibility with earlier model-01 through model-03 checkpoints. Checkpoints embed their tokenizer metadata so [`generate.py`](generate.py) decodes all three formats automatically. Set `TIKTOKEN_CACHE_DIR=~/.cache/tiktoken` if you want `tiktoken` encodings cached across reboots (by default `tiktoken` caches under `/tmp`).

## Workshop: Build It Step by Step

The original guided workshop remains available under [`docs/`](docs/). To recreate the pipeline yourself without modifying the reference implementation:

```bash
uv sync
mkdir scratchpad
cd scratchpad
```

Work through the material in order:

| Part | What You'll Write | Concepts |
|------|-------------------|----------|
| [Part 1: Tokenization](docs/01-tokenization.md) | Character-level tokenizer | Character encoding, vocabulary construction, subword-tokenization trade-offs |
| [Part 2: The Transformer](docs/02-the-transformer.md) | Full GPT model architecture | Embeddings, self-attention, layer normalization, MLP blocks |
| [Part 3: The Training Loop](docs/03-training-loop.md) | Complete training pipeline | Loss functions, AdamW, gradient clipping, learning-rate scheduling |
| [Part 4: Text Generation](docs/04-text-generation.md) | Inference and sampling | Temperature, top-k, autoregressive decoding |
| [Part 5: Putting It All Together](docs/05-putting-it-together.md) | Train on real data and experiment | Loss curves, scaling experiments, next steps |
| [Part 6: Competition](docs/06-competition.md) | Train the best AI poet | Find datasets, scale up, submit your best poem |

The original workshop says that no previous machine-learning experience is required. In my experience, however, it was difficult to follow without some background knowledge, so I recommend learning the fundamentals before starting. [3Blue1Brown's Neural Networks playlist](https://www.youtube.com/watch?v=aircAruvnKk&list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) is an excellent visual introduction to neural networks, gradient descent, and backpropagation. You should also be comfortable reading Python code.

## Architecture: GPT at a Glance

```text
Input Text
    │
    ▼
┌─────────────────┐
│   Tokenizer     │  characters → dataset-specific token IDs
└────────┬────────┘
         ▼
┌─────────────────┐
│  Token Embed +  │  token IDs → vectors (n_embd dimensions)
│  Position Embed │  + positional information
└────────┬────────┘
         ▼
┌─────────────────┐
│  Transformer    │  × n_layer
│  Block:         │
│  ┌────────────┐ │
│  │ LayerNorm  │ │
│  │ Self-Attn  │ │  n_head parallel attention heads
│  │ + Residual │ │
│  ├────────────┤ │
│  │ LayerNorm  │ │
│  │ MLP (FFN)  │ │  expand 4×, GELU, project back
│  │ + Residual │ │
│  └────────────┘ │
└────────┬────────┘
         ▼
┌─────────────────┐
│   LayerNorm     │
│ Linear → logits │  vocabulary scores for the next token
└─────────────────┘
```

## References and Acknowledgements

- [angelos-p/llm-from-scratch](https://github.com/angelos-p/llm-from-scratch) — the original workshop and codebase from which this repository evolved
- [Skylion007/OpenWebText](https://huggingface.co/datasets/Skylion007/openwebtext) — the dataset used for the model-03 experiment
- [Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762) — the original transformer paper
- [GPT-2 paper (2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) — language models as unsupervised multitask learners
