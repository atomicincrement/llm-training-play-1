/// Token embedding table — Step 3.
///
/// A simple lookup table of shape `[vocab_size, d_model]`.  Given a sequence
/// of token IDs it returns the corresponding row vectors, stacked into an
/// array of shape `[seq_len, d_model]`.
///
/// Qwen2.5 uses **no** learned positional embeddings — position is encoded by
/// RoPE inside the attention layers (step 4).  The LM-head weight is a
/// **separate** matrix and is not tied to this table.
///
/// ## Initialisation
/// Weights are drawn from N(0, 0.02), matching the GPT / Qwen convention.
///
/// ## Gradient
/// During backprop the upstream gradient `dL/dout` of shape `[seq_len, d_model]`
/// is scatter-added back into `grad[token_id, :]` for each position.  Multiple
/// positions that share the same token ID accumulate their gradients (correct
/// for weight-tying / shared tokens within a sequence).

use ndarray::{Array1, Array2, Axis};
use rand::Rng;
use std::f32::consts::PI;

use crate::config::Config;

// ─── normal initialisation ────────────────────────────────────────────────────

/// Box-Muller transform: two independent U(0,1) samples → one N(0,1) sample.
fn randn(rng: &mut impl Rng) -> f32 {
    let u1: f32 = rng.random::<f32>().max(1e-38); // avoid ln(0)
    let u2: f32 = rng.random::<f32>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

/// Fill an `Array2` with samples from N(0, std).
pub fn normal_array2(rows: usize, cols: usize, std: f32, rng: &mut impl Rng) -> Array2<f32> {
    Array2::from_shape_fn([rows, cols], |_| randn(rng) * std)
}

// ─── Embedding ────────────────────────────────────────────────────────────────

pub struct Embedding {
    /// Learnable weight matrix, shape `[vocab_size, d_model]`.
    pub weight: Array2<f32>,
    /// Gradient accumulator — same shape as `weight`, zeroed by `zero_grad`.
    pub grad: Array2<f32>,
}

impl Embedding {
    /// Create a new embedding table initialised with N(0, 0.02).
    pub fn new(cfg: &Config, rng: &mut impl Rng) -> Self {
        let weight = normal_array2(cfg.vocab_size, cfg.d_model, 0.02, rng);
        let grad = Array2::zeros([cfg.vocab_size, cfg.d_model]);
        Self { weight, grad }
    }

    /// Forward pass: look up each token ID and return `[seq_len, d_model]`.
    ///
    /// Panics if any token ID ≥ vocab_size.
    pub fn forward(&self, token_ids: &[u32]) -> Array2<f32> {
        let seq_len = token_ids.len();
        let d_model = self.weight.ncols();
        let mut out = Array2::<f32>::zeros([seq_len, d_model]);
        for (t, &id) in token_ids.iter().enumerate() {
            let id = id as usize;
            debug_assert!(
                id < self.weight.nrows(),
                "token id {id} >= vocab_size {}",
                self.weight.nrows()
            );
            out.row_mut(t).assign(&self.weight.row(id));
        }
        out
    }

    /// Backward pass: scatter-add `grad_out[t, :]` into `self.grad[token_ids[t], :]`.
    ///
    /// `grad_out` must have shape `[seq_len, d_model]` matching the output of
    /// a prior `forward` call with the same `token_ids`.
    ///
    /// Call `zero_grad` before each forward/backward pair to prevent
    /// accumulation across batches.
    pub fn backward(&mut self, token_ids: &[u32], grad_out: &Array2<f32>) {
        debug_assert_eq!(grad_out.nrows(), token_ids.len());
        debug_assert_eq!(grad_out.ncols(), self.weight.ncols());
        for (t, &id) in token_ids.iter().enumerate() {
            let id = id as usize;
            let mut row = self.grad.row_mut(id);
            row += &grad_out.row(t);
        }
    }

    /// Zero the gradient accumulator. Call before each new forward/backward pair.
    pub fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }

    /// Apply a gradient update: `weight -= lr * grad`.
    /// (Full AdamW update is handled by the Optimizer in step 11.)
    pub fn apply_sgd(&mut self, lr: f32) {
        self.weight.scaled_add(-lr, &self.grad);
    }

    /// Parameters as a flat slice (for the optimizer to iterate).
    pub fn weight(&self) -> &Array2<f32> {
        &self.weight
    }

    /// Gradient as a flat slice (for the optimizer to iterate).
    pub fn weight_grad(&self) -> &Array2<f32> {
        &self.grad
    }

    /// L2 norm of the weight matrix (useful for logging).
    pub fn weight_norm(&self) -> f32 {
        self.weight.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    /// L2 norm of the gradient (useful for logging / gradient clipping).
    pub fn grad_norm(&self) -> f32 {
        self.grad.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    /// Mean of the absolute values of the embedding vectors for a batch of
    /// token IDs (useful for sanity-checking scale after training).
    pub fn mean_abs_activation(&self, token_ids: &[u32]) -> f32 {
        if token_ids.is_empty() {
            return 0.0;
        }
        let out = self.forward(token_ids);
        out.iter().map(|x| x.abs()).sum::<f32>() / out.len() as f32
    }

    /// Number of parameters.
    pub fn num_params(&self) -> usize {
        self.weight.len()
    }
}

// ─── convenience: sum over seq_len axis (needed by attention backward) ────────

/// Reduce a `[seq_len, d_model]` gradient to a `[d_model]` vector by summing
/// over positions (used when testing with a scalar loss).
pub fn sum_over_seq(grad: &Array2<f32>) -> Array1<f32> {
    grad.sum_axis(Axis(0))
}

// ─── tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;

    fn make(vocab: usize, d: usize) -> Embedding {
        let mut cfg = Config::small();
        cfg.vocab_size = vocab;
        cfg.d_model = d;
        cfg.n_heads_q = d / 64;
        cfg.d_head = 64;
        let mut rng = rand::rng();
        Embedding::new(&cfg, &mut rng)
    }

    #[test]
    fn forward_shape() {
        let emb = make(256, 64);
        let ids: Vec<u32> = vec![0, 1, 2, 3];
        let out = emb.forward(&ids);
        assert_eq!(out.shape(), &[4, 64]);
    }

    #[test]
    fn forward_same_id_same_vector() {
        let emb = make(256, 64);
        let out = emb.forward(&[7, 42, 7]);
        // rows 0 and 2 (both id=7) must be identical
        assert_eq!(out.row(0).to_vec(), out.row(2).to_vec());
        // row 1 (id=42) must differ
        assert_ne!(out.row(0).to_vec(), out.row(1).to_vec());
    }

    #[test]
    fn backward_accumulates_grad() {
        let mut emb = make(256, 64);
        emb.zero_grad();
        let ids: Vec<u32> = vec![3, 3]; // same id twice
        // upstream gradient is all-ones
        let grad_out = Array2::ones([2, 64]);
        emb.backward(&ids, &grad_out);
        // grad[3, :] should be 2.0 (accumulated from two positions)
        let g3: Vec<f32> = emb.grad.row(3).to_vec();
        assert!(g3.iter().all(|&v| (v - 2.0).abs() < 1e-6), "{g3:?}");
        // grad for all other ids should stay zero
        let g0: Vec<f32> = emb.grad.row(0).to_vec();
        assert!(g0.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn zero_grad_clears_accumulator() {
        let mut emb = make(256, 64);
        let ids: Vec<u32> = vec![0, 1];
        let grad_out = Array2::ones([2, 64]);
        emb.backward(&ids, &grad_out);
        emb.zero_grad();
        let total: f32 = emb.grad.iter().sum();
        assert_eq!(total, 0.0);
    }

    #[test]
    fn sgd_step_reduces_weight_in_grad_direction() {
        let mut emb = make(256, 64);
        emb.zero_grad();
        let ids: Vec<u32> = vec![5];
        let before: Vec<f32> = emb.weight.row(5).to_vec();
        // set grad for id 5 to all +1
        let grad_out = Array2::ones([1, 64]);
        emb.backward(&ids, &grad_out);
        emb.apply_sgd(0.1);
        let after: Vec<f32> = emb.weight.row(5).to_vec();
        // weight should decrease by 0.1
        for (b, a) in before.iter().zip(after.iter()) {
            assert!((b - a - 0.1).abs() < 1e-5, "b={b} a={a}");
        }
    }

    #[test]
    fn init_mean_near_zero() {
        // Use a small vocab to keep the test fast (~2M floats = 8 MB).
        let emb = make(4096, 512);
        let mean: f32 = emb.weight.iter().sum::<f32>() / emb.weight.len() as f32;
        assert!(mean.abs() < 5e-3, "mean={mean}");
    }

    #[test]
    fn init_std_near_002() {
        let emb = make(4096, 512);
        let n = emb.weight.len() as f32;
        let mean = emb.weight.iter().sum::<f32>() / n;
        let var = emb.weight.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n;
        let std = var.sqrt();
        assert!((std - 0.02).abs() < 2e-3, "std={std}");
    }

    #[test]
    fn num_params_correct() {
        let emb = make(100, 32);
        assert_eq!(emb.num_params(), 100 * 32);
    }
}
