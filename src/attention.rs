/// Causal Self-Attention — Step 4.
///
/// Implements Qwen2.5-style attention:
///   - **RoPE** rotary position embeddings (applied to Q and K, not V)
///   - **GQA** grouped query attention (`n_heads_kv` < `n_heads_q`)
///   - **No bias** on any projection weight
///   - Causal (autoregressive) mask — token i cannot attend to token j > i
///
/// ## Layout
/// All weight matrices are `[in_features, out_features]` (row = input dim).
/// Gradients are accumulated into matching `*_grad` arrays and zeroed by
/// `zero_grad` before each forward/backward pair.
///
/// ## Forward cache
/// The forward pass stores all intermediate values needed by `backward`.
/// Call `forward` once, then `backward` exactly once before calling `zero_grad`.

use ndarray::{s, Array2};
use rand::Rng;

use crate::config::Config;
use crate::embeddings::normal_array2;

// ─── RoPE tables ─────────────────────────────────────────────────────────────

/// Pre-computed cosine and sine tables for Rotary Position Embeddings.
///
/// Shape: `[max_seq_len, d_head / 2]`.
///
/// For position `t` and frequency index `i`:
///   `theta_i = rope_theta ^ (-2i / d_head)`
///   `cos_table[t, i] = cos(t * theta_i)`
///   `sin_table[t, i] = sin(t * theta_i)`
pub struct RopeTable {
    pub cos: Array2<f32>, // [max_seq_len, d_head/2]
    pub sin: Array2<f32>, // [max_seq_len, d_head/2]
}

impl RopeTable {
    pub fn new(max_seq_len: usize, d_head: usize, rope_theta: f32) -> Self {
        let half = d_head / 2;
        let mut cos = Array2::<f32>::zeros([max_seq_len, half]);
        let mut sin = Array2::<f32>::zeros([max_seq_len, half]);
        for t in 0..max_seq_len {
            for i in 0..half {
                let theta = (t as f32) * rope_theta.powf(-(2.0 * i as f32 / d_head as f32));
                cos[[t, i]] = theta.cos();
                sin[[t, i]] = theta.sin();
            }
        }
        Self { cos, sin }
    }

    /// Apply RoPE **in-place** to a `[seq_len, n_heads * d_head]` matrix.
    ///
    /// Each head's `d_head` columns are treated independently; pairs of
    /// adjacent dimensions `(x_{2i}, x_{2i+1})` are rotated by position `t`.
    pub fn apply(&self, x: &mut Array2<f32>, n_heads: usize, d_head: usize) {
        let seq_len = x.nrows();
        let half = d_head / 2;
        for h in 0..n_heads {
            let base = h * d_head;
            for t in 0..seq_len {
                for i in 0..half {
                    let c = self.cos[[t, i]];
                    let s = self.sin[[t, i]];
                    let x0 = x[[t, base + 2 * i]];
                    let x1 = x[[t, base + 2 * i + 1]];
                    x[[t, base + 2 * i]] = x0 * c - x1 * s;
                    x[[t, base + 2 * i + 1]] = x0 * s + x1 * c;
                }
            }
        }
    }

    /// Backward through RoPE: apply the **inverse** rotation (transpose of the
    /// rotation matrix = same cos, negated sin).
    pub fn apply_backward(&self, grad: &mut Array2<f32>, n_heads: usize, d_head: usize) {
        let seq_len = grad.nrows();
        let half = d_head / 2;
        for h in 0..n_heads {
            let base = h * d_head;
            for t in 0..seq_len {
                for i in 0..half {
                    let c = self.cos[[t, i]];
                    let s = self.sin[[t, i]]; // same tables, but rotation is transposed
                    let dy0 = grad[[t, base + 2 * i]];
                    let dy1 = grad[[t, base + 2 * i + 1]];
                    // inverse rotation: [dy0*cos + dy1*sin, -dy0*sin + dy1*cos]
                    grad[[t, base + 2 * i]] = dy0 * c + dy1 * s;
                    grad[[t, base + 2 * i + 1]] = -dy0 * s + dy1 * c;
                }
            }
        }
    }
}

// ─── forward cache ────────────────────────────────────────────────────────────

struct Cache {
    /// Input to the attention block. [seq_len, d_model]
    x: Array2<f32>,
    /// V projection (RoPE is not applied to V). [seq_len, n_heads_kv * d_head]
    v_proj: Array2<f32>,
    /// Q,K *after* RoPE. [seq_len, n_heads_q * d_head] / [seq_len, n_heads_kv * d_head]
    q_rope: Array2<f32>,
    k_rope: Array2<f32>,
    /// Softmax attention weights per Q head. [n_heads_q] × [seq_len, seq_len]
    attn: Vec<Array2<f32>>,
    /// Concatenated per-head context. [seq_len, n_heads_q * d_head]
    ctx: Array2<f32>,
}

// ─── CausalSelfAttention ─────────────────────────────────────────────────────

pub struct CausalSelfAttention {
    // ── weights ──────────────────────────────────────────────────────────────
    /// [d_model, n_heads_q * d_head]
    pub w_q: Array2<f32>,
    /// [d_model, n_heads_kv * d_head]
    pub w_k: Array2<f32>,
    /// [d_model, n_heads_kv * d_head]
    pub w_v: Array2<f32>,
    /// [n_heads_q * d_head, d_model]
    pub w_o: Array2<f32>,

    // ── gradients (same shapes) ───────────────────────────────────────────────
    pub w_q_grad: Array2<f32>,
    pub w_k_grad: Array2<f32>,
    pub w_v_grad: Array2<f32>,
    pub w_o_grad: Array2<f32>,

    // ── hyper-parameters ─────────────────────────────────────────────────────
    pub n_heads_q: usize,
    pub n_heads_kv: usize,
    pub d_head: usize,

    // ── forward cache (filled by forward, consumed by backward) ──────────────
    cache: Option<Box<Cache>>,
}

impl CausalSelfAttention {
    pub fn new(cfg: &Config, rng: &mut impl Rng) -> Self {
        let std = 0.02_f32;
        let kv_dim = cfg.n_heads_kv * cfg.d_head;
        let q_dim = cfg.n_heads_q * cfg.d_head;
        Self {
            w_q: normal_array2(cfg.d_model, q_dim, std, rng),
            w_k: normal_array2(cfg.d_model, kv_dim, std, rng),
            w_v: normal_array2(cfg.d_model, kv_dim, std, rng),
            w_o: normal_array2(q_dim, cfg.d_model, std, rng),
            w_q_grad: Array2::zeros([cfg.d_model, q_dim]),
            w_k_grad: Array2::zeros([cfg.d_model, kv_dim]),
            w_v_grad: Array2::zeros([cfg.d_model, kv_dim]),
            w_o_grad: Array2::zeros([q_dim, cfg.d_model]),
            n_heads_q: cfg.n_heads_q,
            n_heads_kv: cfg.n_heads_kv,
            d_head: cfg.d_head,
            cache: None,
        }
    }

    // ── forward ──────────────────────────────────────────────────────────────

    /// Forward pass.
    ///
    /// `x`: `[seq_len, d_model]`
    /// `rope`: pre-built RoPE tables
    ///
    /// Returns `[seq_len, d_model]`.
    pub fn forward(&mut self, x: &Array2<f32>, rope: &RopeTable) -> Array2<f32> {
        let seq_len = x.nrows();
        let nq = self.n_heads_q;
        let nkv = self.n_heads_kv;
        let dh = self.d_head;
        let gqa = nq / nkv; // Q heads per KV head

        // ── projections ───────────────────────────────────────────────────────
        let q_proj = x.dot(&self.w_q); // [seq, nq*dh]
        let k_proj = x.dot(&self.w_k); // [seq, nkv*dh]
        let v_proj = x.dot(&self.w_v); // [seq, nkv*dh]

        // ── RoPE ─────────────────────────────────────────────────────────────
        let mut q_rope = q_proj.clone();
        let mut k_rope = k_proj.clone();
        rope.apply(&mut q_rope, nq, dh);
        rope.apply(&mut k_rope, nkv, dh);

        // ── per-head scaled dot-product attention ─────────────────────────────
        let scale = (dh as f32).sqrt().recip();
        let mut attn_cache: Vec<Array2<f32>> = Vec::with_capacity(nq);
        let mut ctx = Array2::<f32>::zeros([seq_len, nq * dh]);

        for h in 0..nq {
            let kv_h = h / gqa;
            let q_h = q_rope.slice(s![.., h * dh..(h + 1) * dh]).to_owned(); // [seq, dh]
            let k_h = k_rope.slice(s![.., kv_h * dh..(kv_h + 1) * dh]).to_owned(); // [seq, dh]
            let v_h = v_proj.slice(s![.., kv_h * dh..(kv_h + 1) * dh]).to_owned(); // [seq, dh]

            // scores = Q @ K^T / sqrt(d_head)  [seq, seq]
            let mut scores = q_h.dot(&k_h.t().to_owned()) * scale;

            // causal mask: positions j > i get -inf
            apply_causal_mask(&mut scores);

            // softmax over last axis (each row = one query position)
            let attn_w = row_softmax(&scores); // [seq, seq]

            // context = attn @ V  [seq, dh]
            let ctx_h = attn_w.dot(&v_h);

            ctx.slice_mut(s![.., h * dh..(h + 1) * dh]).assign(&ctx_h);
            attn_cache.push(attn_w);
        }

        // ── output projection ─────────────────────────────────────────────────
        let out = ctx.dot(&self.w_o); // [seq, d_model]

        self.cache = Some(Box::new(Cache {
            x: x.clone(),
            v_proj,
            q_rope,
            k_rope,
            attn: attn_cache,
            ctx,
        }));

        out
    }

    // ── backward ─────────────────────────────────────────────────────────────

    /// Backward pass.
    ///
    /// `grad_out`: upstream gradient `dL/dout`, shape `[seq_len, d_model]`.
    ///
    /// Accumulates into `w_*_grad`. Returns `dL/dx` of shape `[seq_len, d_model]`.
    pub fn backward(&mut self, grad_out: &Array2<f32>, rope: &RopeTable) -> Array2<f32> {
        let cache = self.cache.take().expect("backward called before forward");
        let nq = self.n_heads_q;
        let nkv = self.n_heads_kv;
        let dh = self.d_head;
        let gqa = nq / nkv;
        let scale = (dh as f32).sqrt().recip();
        let seq_len = grad_out.nrows();

        // ── output projection backward ────────────────────────────────────────
        // out = ctx @ w_o   [seq, d_model]
        // d_ctx = grad_out @ w_o^T   [seq, nq*dh]
        // d_w_o += ctx^T @ grad_out  [nq*dh, d_model]
        let d_ctx = grad_out.dot(&self.w_o.t().to_owned());
        self.w_o_grad += &cache.ctx.t().to_owned().dot(grad_out);

        // ── per-head backward ─────────────────────────────────────────────────
        let mut d_q_rope = Array2::<f32>::zeros(cache.q_rope.raw_dim());
        let mut d_k_rope = Array2::<f32>::zeros(cache.k_rope.raw_dim());
        let mut d_v_proj = Array2::<f32>::zeros(cache.v_proj.raw_dim());

        for h in 0..nq {
            let kv_h = h / gqa;
            let d_ctx_h = d_ctx.slice(s![.., h * dh..(h + 1) * dh]).to_owned(); // [seq, dh]
            let attn_w = &cache.attn[h]; // [seq, seq]
            let v_h = cache.v_proj.slice(s![.., kv_h * dh..(kv_h + 1) * dh]).to_owned(); // [seq, dh]
            let q_h = cache.q_rope.slice(s![.., h * dh..(h + 1) * dh]).to_owned(); // [seq, dh]
            let k_h = cache.k_rope.slice(s![.., kv_h * dh..(kv_h + 1) * dh]).to_owned(); // [seq, dh]

            // ctx_h = attn_w @ v_h
            // d_attn_w = d_ctx_h @ v_h^T   [seq, seq]
            // d_v_h += attn_w^T @ d_ctx_h  [seq, dh]
            let d_attn_w = d_ctx_h.dot(&v_h.t().to_owned()); // [seq, seq]
            let d_v_h = attn_w.t().to_owned().dot(&d_ctx_h); // [seq, dh]
            d_v_proj
                .slice_mut(s![.., kv_h * dh..(kv_h + 1) * dh])
                .scaled_add(1.0, &d_v_h);

            // softmax backward: for each row i,
            //   d_scores[i, :] = a[i, :] * (d_attn[i, :] - dot(a[i,:], d_attn[i,:]))
            let mut d_scores = Array2::<f32>::zeros([seq_len, seq_len]);
            for i in 0..seq_len {
                let a = attn_w.row(i);
                let da = d_attn_w.row(i);
                let dot: f32 = a.iter().zip(da.iter()).map(|(ai, dai)| ai * dai).sum();
                for j in 0..seq_len {
                    if j <= i {
                        // only unmasked positions (j <= i in causal attn)
                        d_scores[[i, j]] = a[j] * (da[j] - dot);
                    }
                    // j > i was masked to -inf → softmax output 0 → gradient 0
                }
            }

            // scores = Q_h @ K_h^T * scale
            // d_Q_h = d_scores @ K_h * scale   [seq, dh]
            // d_K_h += d_scores^T @ Q_h * scale [seq, dh]
            let d_q_h = d_scores.dot(&k_h) * scale;
            let d_k_h = d_scores.t().to_owned().dot(&q_h) * scale;

            d_q_rope
                .slice_mut(s![.., h * dh..(h + 1) * dh])
                .assign(&d_q_h);
            d_k_rope
                .slice_mut(s![.., kv_h * dh..(kv_h + 1) * dh])
                .scaled_add(1.0, &d_k_h);
        }

        // ── RoPE backward (inverse rotation) ─────────────────────────────────
        rope.apply_backward(&mut d_q_rope, nq, dh);
        rope.apply_backward(&mut d_k_rope, nkv, dh);

        // ── projection backward ───────────────────────────────────────────────
        // Q_proj = x @ w_q      K_proj = x @ w_k      V_proj = x @ w_v
        // d_w_q += x^T @ d_Q    d_x_q = d_Q @ w_q^T   (etc.)
        let x_t = cache.x.t().to_owned();
        self.w_q_grad += &x_t.dot(&d_q_rope);
        self.w_k_grad += &x_t.dot(&d_k_rope);
        self.w_v_grad += &x_t.dot(&d_v_proj);

        let d_x = d_q_rope.dot(&self.w_q.t().to_owned())
            + d_k_rope.dot(&self.w_k.t().to_owned())
            + d_v_proj.dot(&self.w_v.t().to_owned());

        d_x
    }

    /// Zero all gradient accumulators.
    pub fn zero_grad(&mut self) {
        self.w_q_grad.fill(0.0);
        self.w_k_grad.fill(0.0);
        self.w_v_grad.fill(0.0);
        self.w_o_grad.fill(0.0);
    }

    /// Total number of trainable parameters.
    pub fn num_params(&self) -> usize {
        self.w_q.len() + self.w_k.len() + self.w_v.len() + self.w_o.len()
    }

    /// Apply a vanilla SGD step to all weights.
    /// (Stochastic Gradient Descent with learning rate `lr` and no momentum or weight decay.)
    pub fn apply_sgd(&mut self, lr: f32) {
        self.w_q.scaled_add(-lr, &self.w_q_grad);
        self.w_k.scaled_add(-lr, &self.w_k_grad);
        self.w_v.scaled_add(-lr, &self.w_v_grad);
        self.w_o.scaled_add(-lr, &self.w_o_grad);
    }
}

// ─── helpers ─────────────────────────────────────────────────────────────────

/// Set `scores[i, j] = -inf` for all j > i (upper-triangular mask).
pub fn apply_causal_mask(scores: &mut Array2<f32>) {
    let n = scores.nrows();
    for i in 0..n {
        for j in (i + 1)..n {
            scores[[i, j]] = f32::NEG_INFINITY;
        }
    }
}

/// Numerically-stable row-wise softmax: `exp(x - max(x)) / sum(...)`.
pub fn row_softmax(x: &Array2<f32>) -> Array2<f32> {
    let mut out = x.clone();
    for mut row in out.rows_mut() {
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        row.mapv_inplace(|v| (v - max).exp());
        let sum: f32 = row.iter().sum();
        row.mapv_inplace(|v| v / sum);
    }
    out
}

// ─── tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    fn small_cfg() -> Config {
        Config {
            vocab_size: 64,
            d_model: 16,
            n_heads_q: 4,
            n_heads_kv: 2,
            d_head: 4,
            n_layers: 2,
            ffn_hidden: 32,
            max_seq_len: 8,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
        }
    }

    // ── RoPE ──────────────────────────────────────────────────────────────────

    #[test]
    fn rope_table_shape() {
        let cfg = small_cfg();
        let rope = RopeTable::new(cfg.max_seq_len, cfg.d_head, cfg.rope_theta);
        assert_eq!(rope.cos.shape(), &[8, 2]);
        assert_eq!(rope.sin.shape(), &[8, 2]);
    }

    #[test]
    fn rope_position_zero_is_identity() {
        // At t=0 all angles are 0, so cos=1 sin=0 → x unchanged.
        let cfg = small_cfg();
        let rope = RopeTable::new(cfg.max_seq_len, cfg.d_head, cfg.rope_theta);
        let mut x = Array2::<f32>::zeros([1, cfg.d_head]);
        x[[0, 0]] = 1.0;
        x[[0, 1]] = 2.0;
        x[[0, 2]] = 3.0;
        x[[0, 3]] = 4.0;
        let orig = x.clone();
        rope.apply(&mut x, 1, cfg.d_head);
        // row 0 (position 0) should be unchanged
        for d in 0..cfg.d_head {
            assert!((x[[0, d]] - orig[[0, d]]).abs() < 1e-6, "d={d}");
        }
    }

    #[test]
    fn rope_forward_backward_inverse() {
        // apply then apply_backward should recover the original values.
        let cfg = small_cfg();
        let rope = RopeTable::new(cfg.max_seq_len, cfg.d_head, cfg.rope_theta);
        let orig: Array2<f32> =
            Array2::from_shape_fn([cfg.max_seq_len, cfg.n_heads_q * cfg.d_head], |(i, j)| {
                (i * 7 + j * 3) as f32 * 0.1
            });
        let mut x = orig.clone();
        rope.apply(&mut x, cfg.n_heads_q, cfg.d_head);
        rope.apply_backward(&mut x, cfg.n_heads_q, cfg.d_head);
        for ((i, j), v) in orig.indexed_iter() {
            assert!(
                (x[[i, j]] - v).abs() < 1e-5,
                "mismatch at ({i},{j}): got {} expected {v}",
                x[[i, j]]
            );
        }
    }

    // ── softmax ───────────────────────────────────────────────────────────────

    #[test]
    fn softmax_rows_sum_to_one() {
        let x = Array2::from_shape_vec([3, 4], vec![1., 2., 3., 4., 0., -1., 2., 5., 3., 3., 3., 3.])
            .unwrap();
        let s = row_softmax(&x);
        for i in 0..3 {
            let sum: f32 = s.row(i).iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "row {i} sum={sum}");
        }
    }

    #[test]
    fn softmax_handles_neg_inf() {
        let x = Array2::from_shape_vec([1, 3], vec![1.0, f32::NEG_INFINITY, 2.0]).unwrap();
        let s = row_softmax(&x);
        assert_eq!(s[[0, 1]], 0.0, "masked position should be 0");
        assert!((s.row(0).iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    // ── causal mask ───────────────────────────────────────────────────────────

    #[test]
    fn causal_mask_upper_triangle() {
        let mut s = Array2::<f32>::ones([4, 4]);
        apply_causal_mask(&mut s);
        for i in 0..4 {
            for j in 0..4 {
                if j > i {
                    assert_eq!(s[[i, j]], f32::NEG_INFINITY, "({i},{j})");
                } else {
                    assert_eq!(s[[i, j]], 1.0, "({i},{j})");
                }
            }
        }
    }

    // ── forward shape ─────────────────────────────────────────────────────────

    #[test]
    fn forward_output_shape() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut attn = CausalSelfAttention::new(&cfg, &mut rng);
        let rope = RopeTable::new(cfg.max_seq_len, cfg.d_head, cfg.rope_theta);
        let x = Array2::<f32>::ones([cfg.max_seq_len, cfg.d_model]);
        let out = attn.forward(&x, &rope);
        assert_eq!(out.shape(), &[cfg.max_seq_len, cfg.d_model]);
    }

    #[test]
    fn forward_is_causal() {
        // Changing token at position t should not affect output at positions < t.
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut attn = CausalSelfAttention::new(&cfg, &mut rng);
        let rope = RopeTable::new(cfg.max_seq_len, cfg.d_head, cfg.rope_theta);

        let x1 = Array2::<f32>::zeros([4, cfg.d_model]);
        let mut x2 = x1.clone();
        // Perturb position 2
        for d in 0..cfg.d_model {
            x2[[2, d]] = 1.0;
        }

        // Clone the attention weights to share state.
        let out1 = attn.forward(&x1, &rope);
        // re-create with same weights (can't easily clone the struct, so just re-run)
        let mut attn2 = CausalSelfAttention::new(&cfg, &mut rand::rng());
        // copy weights
        attn2.w_q.assign(&attn.w_q);
        attn2.w_k.assign(&attn.w_k);
        attn2.w_v.assign(&attn.w_v);
        attn2.w_o.assign(&attn.w_o);
        let out2 = attn2.forward(&x2, &rope);

        // positions 0 and 1 (before the perturbation) must be unaffected
        for t in 0..2 {
            for d in 0..cfg.d_model {
                assert!(
                    (out1[[t, d]] - out2[[t, d]]).abs() < 1e-5,
                    "causality violated at t={t} d={d}"
                );
            }
        }
    }

    // ── backward ─────────────────────────────────────────────────────────────

    #[test]
    fn backward_output_shape() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut attn = CausalSelfAttention::new(&cfg, &mut rng);
        let rope = RopeTable::new(cfg.max_seq_len, cfg.d_head, cfg.rope_theta);
        let x = Array2::<f32>::ones([4, cfg.d_model]);
        attn.forward(&x, &rope);
        let grad_out = Array2::<f32>::ones([4, cfg.d_model]);
        let d_x = attn.backward(&grad_out, &rope);
        assert_eq!(d_x.shape(), &[4, cfg.d_model]);
    }

    #[test]
    fn backward_grad_check_w_o() {
        // Numerical gradient check on w_o using central differences.
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut attn = CausalSelfAttention::new(&cfg, &mut rng);
        let rope = RopeTable::new(cfg.max_seq_len, cfg.d_head, cfg.rope_theta);
        let x = Array2::from_shape_fn([3, cfg.d_model], |(i, j)| ((i + j) as f32) * 0.1);
        let target = Array2::<f32>::zeros([3, cfg.d_model]);

        // Analytic gradient
        attn.zero_grad();
        let out = attn.forward(&x, &rope);
        // MSE loss = mean((out - target)^2)
        let loss_grad = (&out - &target) * (2.0 / out.len() as f32);
        attn.backward(&loss_grad, &rope);
        let analytic = attn.w_o_grad[[0, 0]];

        // Numerical gradient (central difference, epsilon = 1e-3)
        let eps = 1e-3_f32;
        let saved = attn.w_o[[0, 0]];

        attn.w_o[[0, 0]] = saved + eps;
        let out_p = attn.forward(&x, &rope);
        let _ = attn.cache.take(); // consume cache so we can re-forward cleanly
        let loss_p: f32 = (&out_p - &target).iter().map(|v| v * v).sum::<f32>() / out_p.len() as f32;

        attn.w_o[[0, 0]] = saved - eps;
        let out_m = attn.forward(&x, &rope);
        let _ = attn.cache.take();
        let loss_m: f32 = (&out_m - &target).iter().map(|v| v * v).sum::<f32>() / out_m.len() as f32;

        attn.w_o[[0, 0]] = saved;
        let numerical = (loss_p - loss_m) / (2.0 * eps);
        let rel_err = (analytic - numerical).abs() / (numerical.abs().max(analytic.abs()) + 1e-8);
        assert!(
            rel_err < 0.01,
            "w_o grad check failed: analytic={analytic:.6} numerical={numerical:.6} rel_err={rel_err:.4}"
        );
    }

    #[test]
    fn num_params_correct() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let attn = CausalSelfAttention::new(&cfg, &mut rng);
        let expected = cfg.d_model * cfg.n_heads_q * cfg.d_head   // W_q
            + cfg.d_model * cfg.n_heads_kv * cfg.d_head            // W_k
            + cfg.d_model * cfg.n_heads_kv * cfg.d_head            // W_v
            + cfg.n_heads_q * cfg.d_head * cfg.d_model;            // W_o
        assert_eq!(attn.num_params(), expected);
    }
}
