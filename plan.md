# Plan for a project to learn LLM training from scratch.

I want to learn how to train a LLM using only ndarray.
Architecture follows **Qwen2.5** design decisions throughout.

## Model config (small, trainable on CPU/single GPU)
| Hyperparameter | Value | Qwen2.5-0.5B reference |
|---|---|---|
| `vocab_size` | 151 643 | 151 643 |
| `d_model` | 512 | 896 |
| `n_heads_q` | 8 | 14 |
| `n_heads_kv` | 2 | 2 (GQA) |
| `d_head` | 64 | 64 |
| `n_layers` | 8 | 24 |
| `ffn_hidden` | 1 376 | 4 864 |
| `max_seq_len` | 512 | 32 768 |
| `rope_theta` | 1 000 000 | 1 000 000 |

## Steps

### 1. Tokenization - tokeniser.rs ✅
- **Scheme**: Qwen2.5 BPE loaded from `data/qwen_tokenizer.json` via the HuggingFace `tokenizers` crate
  - Download: `wget -O data/qwen_tokenizer.json https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/tokenizer.json`
- Vocabulary: ~151 643 tokens (tiktoken-style byte-level BPE)
- API: `Tokeniser::from_file`, `encode`, `decode`, `id_to_token`, `token_to_id`, `vocab_size`
- Special tokens available: `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`

### 2. Data Pipeline - datapipeline.rs ✅
- **Dataset: [enwik8](http://mattmahoney.net/dc/enwik8.zip)** — first 100 MB of English Wikipedia (raw XML)
  - Download: `wget http://mattmahoney.net/dc/enwik8.zip && unzip enwik8.zip -d data/`
- Parse with `quick-xml` (streaming, event-driven); extract only the content of `<text>` elements (article wikitext), discarding all other XML tags (`<title>`, `<revision>`, etc.)
- Articles are separated by `\n`; the result is tokenized as one flat sequence
- Split by token count: first 90 % → train, next 5 % → val, last 5 % → test
- Write a batch sampler that produces `(input, target)` pairs of length `max_seq_len` using a sliding window

### 3. Embeddings - embeddings.rs ✅
- Token embedding matrix `E` of shape `[vocab_size, d_model]` — the only embedding table (no learned positional embeddings; position is handled by RoPE in the attention layer)
- Initialised with N(0, 0.02) via Box-Muller transform (no extra crates)
- `Config::small()` in `config.rs` holds all hyperparameters (vocab_size, d_model, n_heads_q/kv, d_head, n_layers, ffn_hidden, max_seq_len, rope_theta, rms_norm_eps)
- `Embedding::forward(&[u32]) -> Array2<f32>`: row lookup → `[seq_len, d_model]`
- `Embedding::backward(&[u32], &Array2<f32>)`: scatter-add upstream grad into `self.grad[token_id, :]`
- `zero_grad`, `apply_sgd`, `weight_norm`, `grad_norm` helpers
- Qwen2.5 does **not** tie the LM-head weights to `E`

### 4. Attention Mechanism - attention.rs ✅
- **RoPE (Rotary Position Embeddings)** instead of additive positional embeddings:
  - Pre-compute `cos`/`sin` tables of shape `[max_seq_len, d_head/2]` using `rope_theta = 1_000_000`
  - Apply to Q and K by rotating pairs of dimensions: `[x0,x1] → [x0·cos−x1·sin, x0·sin+x1·cos]`
- **GQA (Grouped Query Attention)**:
  - Q projection: `[seq_len, d_model] → [seq_len, n_heads_q * d_head]`
  - K, V projections: `[seq_len, d_model] → [seq_len, n_heads_kv * d_head]`
  - Each KV head is shared by `n_heads_q / n_heads_kv = 4` Q heads
- Scaled dot-product: `scores = Q @ K^T / sqrt(d_head)`, causal mask, softmax, `@ V`
- Output projection: `[seq_len, n_heads_q * d_head] → [seq_len, d_model]`
- **No bias** on Q/K/V or output projections (Qwen2.5 style)

### 5. Feed-Forward Block - ffn.rs ✅
- **SwiGLU** activation (not GELU):
  - Three weight matrices: `W_gate [d_model, ffn_hidden]`, `W_up [d_model, ffn_hidden]`, `W_down [ffn_hidden, d_model]`
  - Forward: `output = (SiLU(x @ W_gate) * (x @ W_up)) @ W_down`
  - `SiLU(x) = x * sigmoid(x)`
- **No bias** on any FFN weight (Qwen2.5 style)

### 6. RMSNorm - rmsnorm.rs ✅
- Qwen2.5 uses **RMSNorm** (not LayerNorm — no mean subtraction):
  - `rms = sqrt(mean(x^2) + eps)`, then `out = x / rms * weight`
  - Learned per-dimension scale `weight` initialised to 1, no bias
- Applied before attention and FFN (pre-norm), and once after the final block

### 7. Transformer Block - block.rs ✅
- **Pre-norm** residual layout (same as Qwen2.5):
  - `x = x + Attention(RMSNorm(x))`
  - `x = x + FFN(RMSNorm(x))`
- Stack `n_layers = 8` identical blocks

### 8. Language Model Head - model.rs ✅
- Final `RMSNorm` applied to the last hidden state
- Linear projection `[d_model] → [vocab_size]` (unshared; separate weight from embedding table)
- Produces unnormalized logits for the next token

### 9. Loss Function ✅
- Cross-entropy over the shifted sequence:
  - Logits: `[batch, seq_len, vocab_size]`, targets: `[batch, seq_len]` (input shifted by 1)
  - numerically stable: subtract `max(logits)` before `exp`
- Average over all non-padding positions in the batch

### 10. Backpropagation (Manual) ✅
- Since ndarray has no autograd, implement backward passes by hand for each operation:
  - **Cross-entropy + softmax**: combined gradient `dL/dlogits = softmax(logits) − one_hot(target)`
  - **Linear layer**: `dL/dW = input^T @ dL/dout`, `dL/dinput = dL/dout @ W^T`
  - **SiLU**: `d/dx [x·σ(x)] = σ(x) + x·σ(x)·(1−σ(x))`
  - **SwiGLU**: chain rule through the gate and up paths, then back through `W_down`
  - **RMSNorm**: gradient through the RMS normalization and scale weight
  - **RoPE**: unrotate Q/K gradients using the same cos/sin tables
  - **GQA attention**: sum Q-head gradients into shared KV-head gradients
- Accumulate gradients into arrays matching each parameter's shape

### 11. Optimizer ✅
- **AdamW** (same as Qwen training):
  - Maintain `m` (first moment) and `v` (second moment) arrays per parameter
  - Weight decay applied directly to weights (decoupled, not via gradient)
  - No weight decay on `RMSNorm` scale weights or embedding table
  - Cosine learning-rate schedule with linear warm-up

### 12. Training Loop ✅
- For each iteration: sample a batch → forward → loss → backward → clip gradients → AdamW step
- Log loss and bits-per-byte every N steps
- Save checkpoints as `.npz`-style binary blobs (one file per parameter array)

### 13. Inference / Sampling ✅
- Implement temperature sampling and top-p (nucleus) sampling — the same defaults Qwen uses
- Run the forward pass autoregressively: feed the model its own output one token at a time
- Decode the output token IDs back to text with `Tokeniser::decode`

### 14. Evaluation ✅
- Measure perplexity on the enwik8 validation split: `exp(average cross-entropy loss)`
- Report bits-per-byte: `loss / ln(2)` (standard enwik8 metric)
- Spot-check generated text quality

