/// Transformer Block — Step 7.
///
/// Pre-norm residual layout (Qwen2.5 style):
///
/// ```text
/// x = x + Attention(RMSNorm₁(x))
/// x = x + FFN(RMSNorm₂(x))
/// ```
///
/// ## Backward
/// For a residual branch `out = x + F(norm(x))`, the upstream gradient
/// `d_out` flows along two paths:
/// - **Identity branch**: `+d_out` added directly to `d_x`
/// - **Sub-block branch**: `d_out → backward_F → backward_norm → d_x`
///
/// Both contributions are summed, giving the total `d_x`.

use ndarray::Array2;
use rand::Rng;

use crate::attention::{CausalSelfAttention, RopeTable};
use crate::config::Config;
use crate::ffn::FeedForward;
use crate::rmsnorm::RMSNorm;

pub struct Block {
    pub norm1: RMSNorm,
    pub attn: CausalSelfAttention,
    pub norm2: RMSNorm,
    pub ffn: FeedForward,
}

impl Block {
    pub fn new(cfg: &Config, rng: &mut impl Rng) -> Self {
        Self {
            norm1: RMSNorm::new(cfg),
            attn: CausalSelfAttention::new(cfg, rng),
            norm2: RMSNorm::new(cfg),
            ffn: FeedForward::new(cfg, rng),
        }
    }

    // ── forward ───────────────────────────────────────────────────────────────

    /// Forward pass.
    ///
    /// `x`: `[seq_len, d_model]`
    ///
    /// Returns `[seq_len, d_model]`.
    pub fn forward(&mut self, x: &Array2<f32>, rope: &RopeTable) -> Array2<f32> {
        // x = x + Attention(RMSNorm₁(x))
        let normed1 = self.norm1.forward(x);
        let attn_out = self.attn.forward(&normed1, rope);
        let x = x + &attn_out;

        // x = x + FFN(RMSNorm₂(x))
        let normed2 = self.norm2.forward(&x);
        let ffn_out = self.ffn.forward(&normed2);
        let x = &x + &ffn_out;

        x
    }

    // ── backward ──────────────────────────────────────────────────────────────

    /// Backward pass.
    ///
    /// `grad_out`: upstream gradient `dL/dout`, shape `[seq_len, d_model]`.
    ///
    /// Accumulates into all inner `*_grad` arrays.
    /// Returns `dL/dx` of shape `[seq_len, d_model]`.
    pub fn backward(&mut self, grad_out: &Array2<f32>, rope: &RopeTable) -> Array2<f32> {
        // ── FFN branch ────────────────────────────────────────────────────────
        // out2 = x1 + FFN(norm2(x1))
        // d_ffn_out = grad_out (identity skip)
        // d_x1_from_ffn = d_ffn_out + backward_norm2(backward_ffn(d_ffn_out))
        let d_ffn_in = self.ffn.backward(grad_out);
        let d_x1_from_norm2 = self.norm2.backward(&d_ffn_in);
        let d_x1 = grad_out + &d_x1_from_norm2;

        // ── Attention branch ──────────────────────────────────────────────────
        // out1 = x + Attention(norm1(x))
        // d_attn_out = d_x1 (identity skip)
        // d_x = d_x1 + backward_norm1(backward_attn(d_x1))
        let d_attn_in = self.attn.backward(&d_x1, rope);
        let d_x_from_norm1 = self.norm1.backward(&d_attn_in);
        let d_x = &d_x1 + &d_x_from_norm1;

        d_x
    }

    // ── helpers ───────────────────────────────────────────────────────────────

    pub fn zero_grad(&mut self) {
        self.norm1.zero_grad();
        self.attn.zero_grad();
        self.norm2.zero_grad();
        self.ffn.zero_grad();
    }

    pub fn num_params(&self) -> usize {
        self.norm1.num_params()
            + self.attn.num_params()
            + self.norm2.num_params()
            + self.ffn.num_params()
    }

    pub fn apply_sgd(&mut self, lr: f32) {
        self.norm1.apply_sgd(lr);
        self.attn.apply_sgd(lr);
        self.norm2.apply_sgd(lr);
        self.ffn.apply_sgd(lr);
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
        let mut block = Block::new(&cfg, &mut rng);
        let rope = RopeTable::new(cfg.max_seq_len, cfg.d_head, cfg.rope_theta);
        let x = Array2::<f32>::ones([4, cfg.d_model]);
        let out = block.forward(&x, &rope);
        assert_eq!(out.shape(), &[4, cfg.d_model]);
    }

    #[test]
    fn forward_is_causal() {
        // Changing token t should not affect outputs at positions < t.
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut block = Block::new(&cfg, &mut rng);
        let rope = RopeTable::new(cfg.max_seq_len, cfg.d_head, cfg.rope_theta);

        let x1 = Array2::<f32>::zeros([4, cfg.d_model]);
        let mut x2 = x1.clone();
        for d in 0..cfg.d_model {
            x2[[2, d]] = 1.0; // perturb position 2
        }

        let out1 = block.forward(&x1, &rope);
        // reset caches by building a fresh block with same weights
        let mut block2 = Block::new(&cfg, &mut rand::rng());
        block2.norm1.weight.assign(&block.norm1.weight);
        block2.norm2.weight.assign(&block.norm2.weight);
        block2.attn.w_q.assign(&block.attn.w_q);
        block2.attn.w_k.assign(&block.attn.w_k);
        block2.attn.w_v.assign(&block.attn.w_v);
        block2.attn.w_o.assign(&block.attn.w_o);
        block2.ffn.w_gate.assign(&block.ffn.w_gate);
        block2.ffn.w_up.assign(&block.ffn.w_up);
        block2.ffn.w_down.assign(&block.ffn.w_down);
        let out2 = block2.forward(&x2, &rope);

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
        let mut block = Block::new(&cfg, &mut rng);
        let rope = RopeTable::new(cfg.max_seq_len, cfg.d_head, cfg.rope_theta);
        let x = Array2::<f32>::ones([4, cfg.d_model]);
        block.forward(&x, &rope);
        let grad_out = Array2::<f32>::ones([4, cfg.d_model]);
        let d_x = block.backward(&grad_out, &rope);
        assert_eq!(d_x.shape(), &[4, cfg.d_model]);
    }

    #[test]
    fn num_params_correct() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let block = Block::new(&cfg, &mut rng);
        let expected = 2 * cfg.d_model                           // norm1 + norm2 weights
            + cfg.d_model * cfg.n_heads_q * cfg.d_head           // W_q
            + cfg.d_model * cfg.n_heads_kv * cfg.d_head          // W_k
            + cfg.d_model * cfg.n_heads_kv * cfg.d_head          // W_v
            + cfg.n_heads_q * cfg.d_head * cfg.d_model           // W_o
            + 2 * cfg.d_model * cfg.ffn_hidden                   // W_gate + W_up
            + cfg.ffn_hidden * cfg.d_model;                      // W_down
        assert_eq!(block.num_params(), expected);
    }

    /// Numerical gradient check on the input x through the full block.
    #[test]
    fn grad_check_input() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut block = Block::new(&cfg, &mut rng);
        let rope = RopeTable::new(cfg.max_seq_len, cfg.d_head, cfg.rope_theta);
        let x = Array2::from_shape_fn([3, cfg.d_model], |(i, j)| ((i + j) as f32) * 0.1);
        let target = Array2::<f32>::zeros([3, cfg.d_model]);

        // Analytic gradient
        block.zero_grad();
        let out = block.forward(&x, &rope);
        let loss_grad = (&out - &target) * (2.0 / out.len() as f32);
        let d_x = block.backward(&loss_grad, &rope);
        let analytic = d_x[[0, 1]]; // [0,0] is near zero; pick a more interesting element

        let eps = 1e-3_f32;
        let mut x_p = x.clone();
        x_p[[0, 1]] += eps;
        let out_p = block.forward(&x_p, &rope);
        let loss_p: f32 = (&out_p - &target).iter().map(|v| v * v).sum::<f32>() / out_p.len() as f32;

        let mut x_m = x.clone();
        x_m[[0, 1]] -= eps;
        let out_m = block.forward(&x_m, &rope);
        let loss_m: f32 = (&out_m - &target).iter().map(|v| v * v).sum::<f32>() / out_m.len() as f32;

        let numerical = (loss_p - loss_m) / (2.0 * eps);
        let abs_err = (analytic - numerical).abs();
        let rel_err = abs_err / (numerical.abs().max(analytic.abs()) + 1e-8);
        assert!(
            rel_err < 0.02 || abs_err < 1e-5,
            "input grad check: analytic={analytic:.6} numerical={numerical:.6} rel_err={rel_err:.4}"
        );
    }
}
