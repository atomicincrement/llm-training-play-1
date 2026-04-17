# LLM Training from Scratch in Rust

A complete, from-scratch implementation of a transformer language model in Rust using only [`ndarray`](https://docs.rs/ndarray) — no autograd, no ML framework. Every forward pass, backward pass, and optimizer step is implemented by hand.

The architecture follows **Qwen2.5** design decisions throughout (GQA, SwiGLU, RMSNorm, RoPE, no biases).

---

## Result

After training for 50 000 steps on "If" by Rudyard Kipling:

```
=== Step 13: Inference / Nucleus Sampling ===
Prompt : "If you can keep your head when all"
Generated (t=0.8, top_p=0.9): " about you\n    Are losing theirs and blaming it on you,\nIf you can trust yourself when all"
(Model trained for 50000 steps on "If" by Rudyard Kipling.)
```

The model has memorised the poem well enough to continue it coherently from a prompt.

---

## Project structure

```
src/
  config.rs       — hyperparameters (Config struct)
  tokeniser.rs    — Qwen2.5 BPE tokeniser wrapper
  datapipeline.rs — BatchSampler and enwik8 text extraction
  embeddings.rs   — token embedding table + forward/backward
  attention.rs    — causal self-attention with RoPE and GQA
  ffn.rs          — SwiGLU feed-forward block
  rmsnorm.rs      — RMSNorm
  block.rs        — transformer block (pre-norm residual)
  model.rs        — full model: embed → blocks → norm → LM head
  loss.rs         — cross-entropy loss
  optimizer.rs    — AdamW + cosine LR schedule
  main.rs         — step-by-step demo and training loop
data/
  qwen_tokenizer.json   — Qwen2.5 BPE vocab (download separately)
  enwik8                — first 100 MB of Wikipedia XML (download separately)
```

---

## How to run

```bash
# 1. Get the tokeniser
wget -O data/qwen_tokenizer.json \
  https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/tokenizer.json

# 2. Get the dataset (only needed for the enwik8 demo sections)
wget http://mattmahoney.net/dc/enwik8.zip && unzip enwik8.zip -d data/

# 3. Build and run
cargo run --release
```

---

## Step-by-step walkthrough

### Step 1 — Tokenisation (`tokeniser.rs`)

Wraps the HuggingFace `tokenizers` crate to load the Qwen2.5 BPE vocabulary (~151 643 tokens). Exposes `encode`, `decode`, `id_to_token`, and `vocab_size`.

### Step 2 — Data pipeline (`datapipeline.rs`)

Loads the enwik8 Wikipedia dump (raw XML), extracts plain text from `<text>` elements using a streaming XML parser, and tokenises the result into a flat `Vec<u32>`.

`BatchSampler` turns this sequence into `(input, target)` pairs using a sliding window of length `seq_len + 1`, where `input = window[..seq_len]` and `target = window[1..]` (next-token prediction). At end-of-data it wraps back to the start, so training runs for as many steps as desired.

### Step 3 — Embeddings (`embeddings.rs`)

A weight matrix `E` of shape `[vocab_size, d_model]`, initialised with N(0, 0.02).

**Forward**: row lookup — for each token ID, copy row `E[id, :]` into the output `[seq_len, d_model]`.

**Backward**: scatter-add — for each position, add the upstream gradient into `grad[id, :]`.

Qwen2.5 does **not** tie the LM-head weights to `E`.

### Step 4 — Causal self-attention with RoPE and GQA (`attention.rs`)

**RoPE (Rotary Position Embeddings)**: positions are encoded by rotating pairs of Q/K dimensions:

$$[x_0, x_1] \;\to\; [x_0 \cos\theta - x_1 \sin\theta,\; x_0 \sin\theta + x_1 \cos\theta]$$

where $\theta_i = \text{rope\_theta}^{-2i/d_\text{head}}$. The cos/sin tables are pre-computed once for `max_seq_len` positions.

**GQA (Grouped Query Attention)**: Q has `n_heads_q` heads; K and V have `n_heads_kv` heads. Each KV head is shared by `n_heads_q / n_heads_kv` Q heads, reducing the KV memory footprint.

**Forward**:
1. Project input to Q `[seq_len, n_heads_q · d_head]`, K and V `[seq_len, n_heads_kv · d_head]`
2. Apply RoPE to Q and K
3. For each Q head, compute scaled dot-product attention with its paired KV head:
   $$\text{scores} = \frac{Q K^\top}{\sqrt{d_\text{head}}}, \quad \text{apply causal mask}, \quad \text{softmax}$$
4. Weighted sum over V, concatenate heads, apply output projection

**Backward**: reverse each operation — unrotate Q/K gradients through RoPE, accumulate softmax/attention gradients, sum Q-head gradients back into shared KV-head gradients.

No biases anywhere on Q, K, V, or output projections (Qwen2.5 style).

### Step 5 — Feed-forward block with SwiGLU (`ffn.rs`)

Three weight matrices: `W_gate`, `W_up` `[d_model, ffn_hidden]`, and `W_down` `[ffn_hidden, d_model]`.

**Forward**:
$$\text{output} = \bigl(\text{SiLU}(x W_\text{gate}) \odot (x W_\text{up})\bigr) W_\text{down}$$

where $\text{SiLU}(x) = x \cdot \sigma(x)$.

**Backward**: chain rule through `W_down`, then through the element-wise gate product, then through SiLU:
$$\frac{d}{dx}[x \sigma(x)] = \sigma(x) + x\,\sigma(x)(1 - \sigma(x))$$

No biases (Qwen2.5 style).

### Step 6 — RMSNorm (`rmsnorm.rs`)

$$\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_i x_i^2 + \varepsilon}, \qquad \hat{x} = \frac{x}{\text{RMS}(x)} \odot w$$

where `w` is a learned per-dimension scale initialised to 1. There is no learned bias and no mean subtraction (unlike LayerNorm).

Applied before attention and FFN (pre-norm), and once after the final block.

### Step 7 — Transformer block (`block.rs`)

Pre-norm residual layout:

```
x = x + Attention(RMSNorm(x))
x = x + FFN(RMSNorm(x))
```

`n_layers` identical blocks are stacked.

### Step 8 — Language model head (`model.rs`)

After the final block, apply one more RMSNorm, then a linear projection `[d_model] → [vocab_size]` to produce unnormalised logits. Weights are not shared with the embedding table.

### Step 9 — Cross-entropy loss (`loss.rs`)

For each sequence position, the loss is the negative log-probability assigned to the target token:

$$\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})$$

Numerically stabilised by subtracting `max(logits)` before `exp`.

### Step 10 — Manual backpropagation

Since ndarray has no autograd, every backward pass is derived and implemented by hand.

Key gradients:

| Layer | Gradient |
|---|---|
| Softmax + cross-entropy (combined) | $d_\text{logits} = \text{softmax}(\text{logits}) - \mathbf{1}[\text{target}]$ |
| Linear `y = xW` | $dW = x^\top \, d_y$, $\;dx = d_y \, W^\top$ |
| SiLU | $\sigma(x) + x\,\sigma(x)(1-\sigma(x))$ |
| SwiGLU | chain rule through gate and up paths, then through `W_down` |
| RMSNorm | gradient through the normalisation and scale weight |
| RoPE | unrotate Q/K gradients using the same cos/sin tables |

Gradients are accumulated into arrays matching each parameter's shape, then zeroed before each step.

### Step 11 — AdamW optimizer (`optimizer.rs`)

Standard AdamW with decoupled weight decay. Per-parameter first and second moment estimates:

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$
$$\theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon} - \alpha\lambda\,\theta_{t-1}$$

Learning rate follows a cosine decay with linear warm-up over `warmup_steps`.

Weight decay is not applied to RMSNorm scale weights (Qwen2.5 convention).

### Step 12 — Training loop (`main.rs`)

For each step:
1. Sample a `(input, target)` sequence from the data
2. Forward pass → logits
3. Cross-entropy loss
4. Backward pass → gradients
5. Gradient clipping (max L2 norm 1.0)
6. AdamW step with cosine LR

Loss and bits-per-byte are logged every 100 steps. The sampler wraps back to the start of the training data at end-of-epoch, so training runs for exactly the requested number of steps.

### Step 13 — Inference / nucleus sampling (`model.rs`)

Autoregressive generation: the model consumes its own previous output one token at a time, sampling the next token from the output distribution.

Temperature `t` sharpens or flattens the distribution: $p_i \propto \exp(\text{logit}_i / t)$.

Top-p (nucleus) sampling: sort tokens by probability, keep the smallest set whose cumulative mass exceeds `top_p`, then sample uniformly from that set.

### Step 14 — Evaluation

Perplexity and bits-per-byte on a held-out slice:

$$\text{PPL} = \exp(\bar{\mathcal{L}}), \qquad \text{bpb} = \bar{\mathcal{L}} / \ln 2$$

A well-trained model on enwik8 reaches ~1.0 bpb.

---

## Model configuration

The demo training loop uses a tiny config to run quickly on CPU:

| Hyperparameter | Tiny (demo) | Small | Qwen2.5-0.5B ref |
|---|---|---|---|
| `d_model` | 32 | 512 | 896 |
| `n_heads_q` | 2 | 8 | 14 |
| `n_heads_kv` | 1 | 2 | 2 |
| `d_head` | 16 | 64 | 64 |
| `n_layers` | 1 | 8 | 24 |
| `ffn_hidden` | 64 | 1 376 | 4 864 |
| `max_seq_len` | 16 | 512 | 32 768 |
| `vocab_size` | 151 643 | 151 643 | 151 643 |

---

## Dependencies

- [`ndarray`](https://docs.rs/ndarray) — n-dimensional arrays (the only numerics crate)
- [`tokenizers`](https://docs.rs/tokenizers) — HuggingFace BPE tokeniser
- [`quick-xml`](https://docs.rs/quick-xml) — streaming XML parser for enwik8
- [`rand`](https://docs.rs/rand) — random number generation
