/// Language Model Head + full model — Step 8.
///
/// Assembles:
/// - Token [`Embedding`]
/// - `n_layers` × [`Block`] (pre-norm transformer blocks)
/// - Final [`RMSNorm`]
/// - LM head: linear projection `[d_model, vocab_size]` (no bias, weight not
///   tied to the embedding table — Qwen2.5 style)
///
/// ## Forward
/// ```text
/// h = Embedding(token_ids)          [seq_len, d_model]
/// for each block:
///     h = Block(h)                  [seq_len, d_model]
/// h = RMSNorm(h)                    [seq_len, d_model]
/// logits = h @ W_head               [seq_len, vocab_size]
/// ```
///
/// ## Backward
/// Upstream gradient `dL/dlogits` flows back through the head projection,
/// final norm, every block in reverse order, and finally into the embedding
/// gradient table.

use ndarray::Array2;
use rand::Rng;

use crate::attention::RopeTable;
use crate::block::Block;
use crate::config::Config;
use crate::embeddings::{normal_array2, Embedding};
use crate::rmsnorm::RMSNorm;

// ─── forward cache ────────────────────────────────────────────────────────────

struct Cache {
    /// Token ids seen in the last forward pass.
    token_ids: Vec<u32>,
    /// Hidden state after the final RMSNorm. `[seq_len, d_model]`
    normed: Array2<f32>,
}

// ─── Model ────────────────────────────────────────────────────────────────────

pub struct Model {
    pub embedding: Embedding,
    pub blocks: Vec<Block>,
    pub final_norm: RMSNorm,
    /// LM head weight. `[d_model, vocab_size]`
    pub w_head: Array2<f32>,
    /// LM head gradient. `[d_model, vocab_size]`
    pub w_head_grad: Array2<f32>,

    rope: RopeTable,
    cache: Option<Box<Cache>>,
}

impl Model {
    /// Create a new model with all weights initialised from N(0, 0.02).
    pub fn new(cfg: &Config, rng: &mut impl Rng) -> Self {
        let blocks = (0..cfg.n_layers).map(|_| Block::new(cfg, rng)).collect();
        let rope = RopeTable::new(cfg.max_seq_len, cfg.d_head, cfg.rope_theta);
        Self {
            embedding: Embedding::new(cfg, rng),
            blocks,
            final_norm: RMSNorm::new(cfg),
            w_head: normal_array2(cfg.d_model, cfg.vocab_size, 0.02, rng),
            w_head_grad: Array2::zeros([cfg.d_model, cfg.vocab_size]),
            rope,
            cache: None,
        }
    }

    // ── forward ───────────────────────────────────────────────────────────────

    /// Forward pass.
    ///
    /// `token_ids`: slice of token IDs, length `seq_len`.
    ///
    /// Returns logits of shape `[seq_len, vocab_size]`.
    pub fn forward(&mut self, token_ids: &[u32]) -> Array2<f32> {
        let mut h = self.embedding.forward(token_ids);

        for block in &mut self.blocks {
            h = block.forward(&h, &self.rope);
        }

        let normed = self.final_norm.forward(&h);
        let logits = normed.dot(&self.w_head); // [seq_len, vocab_size]

        self.cache = Some(Box::new(Cache {
            token_ids: token_ids.to_vec(),
            normed,
        }));

        logits
    }

    // ── backward ──────────────────────────────────────────────────────────────

    /// Backward pass.
    ///
    /// `grad_logits`: upstream gradient `dL/dlogits`, shape `[seq_len, vocab_size]`.
    ///
    /// Accumulates into all inner `*_grad` arrays.
    pub fn backward(&mut self, grad_logits: &Array2<f32>) {
        let cache = self.cache.take().expect("backward called before forward");

        // ── LM head backward ──────────────────────────────────────────────────
        // logits = normed @ w_head
        // d_w_head += normed^T @ grad_logits   [d_model, vocab_size]
        // d_normed  = grad_logits @ w_head^T   [seq_len, d_model]
        self.w_head_grad += &cache.normed.t().dot(grad_logits);
        let d_normed = grad_logits.dot(&self.w_head.t());

        // ── final norm backward ───────────────────────────────────────────────
        let mut d_h = self.final_norm.backward(&d_normed);

        // ── blocks backward (reverse order) ───────────────────────────────────
        for block in self.blocks.iter_mut().rev() {
            d_h = block.backward(&d_h, &self.rope);
        }

        // ── embedding backward ────────────────────────────────────────────────
        self.embedding.backward(&cache.token_ids, &d_h);
    }

    // ── helpers ───────────────────────────────────────────────────────────────

    pub fn zero_grad(&mut self) {
        self.embedding.zero_grad();
        for block in &mut self.blocks {
            block.zero_grad();
        }
        self.final_norm.zero_grad();
        self.w_head_grad.fill(0.0);
    }

    pub fn num_params(&self) -> usize {
        self.embedding.weight.len()
            + self.blocks.iter().map(|b| b.num_params()).sum::<usize>()
            + self.final_norm.num_params()
            + self.w_head.len()
    }

    pub fn apply_sgd(&mut self, lr: f32) {
        self.embedding.apply_sgd(lr);
        for block in &mut self.blocks {
            block.apply_sgd(lr);
        }
        self.final_norm.apply_sgd(lr);
        self.w_head.scaled_add(-lr, &self.w_head_grad);
    }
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

    // ── forward ───────────────────────────────────────────────────────────────

    #[test]
    fn forward_output_shape() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut model = Model::new(&cfg, &mut rng);
        let ids: Vec<u32> = (0..4).map(|i| i as u32).collect();
        let logits = model.forward(&ids);
        assert_eq!(logits.shape(), &[4, cfg.vocab_size]);
    }

    #[test]
    fn forward_is_causal() {
        // Perturbing token at position 2 must not affect logits at positions 0 or 1.
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut model = Model::new(&cfg, &mut rng);
        let ids1: Vec<u32> = vec![0, 1, 2, 3];
        let ids2: Vec<u32> = vec![0, 1, 5, 3]; // different token at position 2

        let logits1 = model.forward(&ids1);
        let logits2 = model.forward(&ids2);

        for t in 0..2 {
            for v in 0..cfg.vocab_size {
                assert!(
                    (logits1[[t, v]] - logits2[[t, v]]).abs() < 1e-5,
                    "causality violated at t={t} v={v}"
                );
            }
        }
    }

    // ── backward ─────────────────────────────────────────────────────────────

    #[test]
    fn backward_grad_shapes() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut model = Model::new(&cfg, &mut rng);
        let ids: Vec<u32> = vec![1, 2, 3];
        model.zero_grad();
        let logits = model.forward(&ids);
        let grad_logits = Array2::<f32>::ones(logits.raw_dim());
        model.backward(&grad_logits);

        assert_eq!(model.w_head_grad.shape(), &[cfg.d_model, cfg.vocab_size]);
        assert_eq!(model.final_norm.weight_grad.shape(), &[cfg.d_model]);
        assert_eq!(model.embedding.grad.shape(), &[cfg.vocab_size, cfg.d_model]);
    }

    // ── parameter count ───────────────────────────────────────────────────────

    #[test]
    fn num_params_correct() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let model = Model::new(&cfg, &mut rng);

        let per_block = 2 * cfg.d_model                          // norm1 + norm2
            + cfg.d_model * cfg.n_heads_q * cfg.d_head           // W_q
            + cfg.d_model * cfg.n_heads_kv * cfg.d_head          // W_k
            + cfg.d_model * cfg.n_heads_kv * cfg.d_head          // W_v
            + cfg.n_heads_q * cfg.d_head * cfg.d_model           // W_o
            + 2 * cfg.d_model * cfg.ffn_hidden                   // W_gate + W_up
            + cfg.ffn_hidden * cfg.d_model;                      // W_down
        let expected = cfg.vocab_size * cfg.d_model               // embedding
            + cfg.n_layers * per_block
            + cfg.d_model                                         // final_norm
            + cfg.d_model * cfg.vocab_size;                       // w_head
        assert_eq!(model.num_params(), expected);
    }

    /// Numerical gradient check on w_head using MSE loss + central differences.
    #[test]
    fn grad_check_w_head() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut model = Model::new(&cfg, &mut rng);
        let ids: Vec<u32> = vec![1, 2, 3];
        let target = Array2::<f32>::zeros([ids.len(), cfg.vocab_size]);

        model.zero_grad();
        let out = model.forward(&ids);
        let loss_grad = (&out - &target) * (2.0 / out.len() as f32);
        model.backward(&loss_grad);
        let analytic = model.w_head_grad[[0, 0]];

        let eps = 1e-3_f32;
        let saved = model.w_head[[0, 0]];

        model.w_head[[0, 0]] = saved + eps;
        let out_p = model.forward(&ids);
        let loss_p: f32 = (&out_p - &target).iter().map(|v| v * v).sum::<f32>() / out_p.len() as f32;

        model.w_head[[0, 0]] = saved - eps;
        let out_m = model.forward(&ids);
        let loss_m: f32 = (&out_m - &target).iter().map(|v| v * v).sum::<f32>() / out_m.len() as f32;

        model.w_head[[0, 0]] = saved;
        let numerical = (loss_p - loss_m) / (2.0 * eps);
        let abs_err = (analytic - numerical).abs();
        let rel_err = abs_err / (numerical.abs().max(analytic.abs()) + 1e-8);
        assert!(
            rel_err < 0.02 || abs_err < 1e-5,
            "w_head grad check: analytic={analytic:.6} numerical={numerical:.6} rel_err={rel_err:.4}"
        );
    }
}
