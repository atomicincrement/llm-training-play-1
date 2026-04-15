/// Feed-Forward Block — Step 5.
///
/// Implements the **SwiGLU** FFN used by Qwen2.5:
///
/// ```text
/// gate_proj = x @ W_gate          [seq, ffn_hidden]
/// up_proj   = x @ W_up            [seq, ffn_hidden]
/// hidden    = SiLU(gate_proj) * up_proj
/// output    = hidden @ W_down     [seq, d_model]
/// ```
///
/// where `SiLU(z) = z * sigmoid(z)`.
///
/// ## Weights
/// All three matrices have **no bias** (Qwen2.5 style):
/// - `W_gate`  `[d_model, ffn_hidden]`
/// - `W_up`    `[d_model, ffn_hidden]`
/// - `W_down`  `[ffn_hidden, d_model]`
///
/// ## Gradients
/// Gradient accumulators (`*_grad`) mirror the weight shapes and are zeroed
/// by `zero_grad`. Call `forward` then `backward` then `zero_grad` (or an
/// optimizer step) in that order.

use ndarray::Array2;
use rand::Rng;

use crate::config::Config;
use crate::embeddings::normal_array2;

// ─── forward cache ────────────────────────────────────────────────────────────

struct Cache {
    /// Input to the FFN. `[seq_len, d_model]`
    x: Array2<f32>,
    /// Raw gate pre-activation `x @ W_gate`. `[seq_len, ffn_hidden]`
    gate_proj: Array2<f32>,
    /// SiLU-activated gate `SiLU(gate_proj)`. `[seq_len, ffn_hidden]`
    gate_act: Array2<f32>,
    /// Raw up projection `x @ W_up`. `[seq_len, ffn_hidden]`
    up_proj: Array2<f32>,
    /// Fused hidden `gate_act * up_proj`. `[seq_len, ffn_hidden]`
    hidden: Array2<f32>,
}

// ─── FeedForward ─────────────────────────────────────────────────────────────

pub struct FeedForward {
    // ── weights ───────────────────────────────────────────────────────────────
    /// `[d_model, ffn_hidden]`
    pub w_gate: Array2<f32>,
    /// `[d_model, ffn_hidden]`
    pub w_up: Array2<f32>,
    /// `[ffn_hidden, d_model]`
    pub w_down: Array2<f32>,

    // ── gradient accumulators (same shapes) ───────────────────────────────────
    pub w_gate_grad: Array2<f32>,
    pub w_up_grad: Array2<f32>,
    pub w_down_grad: Array2<f32>,

    // ── forward cache ─────────────────────────────────────────────────────────
    cache: Option<Box<Cache>>,
}

impl FeedForward {
    /// Create a new FFN block with N(0, 0.02) initialised weights.
    pub fn new(cfg: &Config, rng: &mut impl Rng) -> Self {
        let std = 0.02_f32;
        Self {
            w_gate: normal_array2(cfg.d_model, cfg.ffn_hidden, std, rng),
            w_up: normal_array2(cfg.d_model, cfg.ffn_hidden, std, rng),
            w_down: normal_array2(cfg.ffn_hidden, cfg.d_model, std, rng),
            w_gate_grad: Array2::zeros([cfg.d_model, cfg.ffn_hidden]),
            w_up_grad: Array2::zeros([cfg.d_model, cfg.ffn_hidden]),
            w_down_grad: Array2::zeros([cfg.ffn_hidden, cfg.d_model]),
            cache: None,
        }
    }

    // ── forward ───────────────────────────────────────────────────────────────

    /// Forward pass.
    ///
    /// `x`: `[seq_len, d_model]`
    ///
    /// Returns `[seq_len, d_model]`.
    pub fn forward(&mut self, x: &Array2<f32>) -> Array2<f32> {
        let gate_proj = x.dot(&self.w_gate); // [seq, ffn_hidden]
        let up_proj = x.dot(&self.w_up);     // [seq, ffn_hidden]

        let gate_act = gate_proj.mapv(silu); // SiLU(gate_proj)
        let hidden = &gate_act * &up_proj;   // element-wise product

        let output = hidden.dot(&self.w_down); // [seq, d_model]

        self.cache = Some(Box::new(Cache {
            x: x.clone(),
            gate_proj,
            gate_act,
            up_proj,
            hidden,
        }));

        output
    }

    // ── backward ──────────────────────────────────────────────────────────────

    /// Backward pass.
    ///
    /// `grad_out`: upstream gradient `dL/dout`, shape `[seq_len, d_model]`.
    ///
    /// Accumulates into `w_*_grad`. Returns `dL/dx` of shape `[seq_len, d_model]`.
    pub fn backward(&mut self, grad_out: &Array2<f32>) -> Array2<f32> {
        let cache = self.cache.take().expect("backward called before forward");

        // ── output projection backward ─────────────────────────────────────────
        // output = hidden @ W_down
        // d_hidden      = grad_out @ W_down^T   [seq, ffn_hidden]
        // d_W_down     += hidden^T @ grad_out   [ffn_hidden, d_model]
        let d_hidden = grad_out.dot(&self.w_down.t());
        self.w_down_grad += &cache.hidden.t().dot(grad_out);

        // ── SwiGLU backward ────────────────────────────────────────────────────
        // hidden = gate_act * up_proj
        // d_gate_act = d_hidden * up_proj   [seq, ffn_hidden]
        // d_up_proj  = d_hidden * gate_act  [seq, ffn_hidden]
        let d_gate_act = &d_hidden * &cache.up_proj;
        let d_up_proj = &d_hidden * &cache.gate_act;

        // SiLU backward: d/dz [z * σ(z)] = σ(z) + z * σ(z) * (1 − σ(z))
        //                                 = σ(z) * (1 + z * (1 − σ(z)))
        let d_gate_proj = {
            let silu_grad = cache.gate_proj.mapv(silu_grad);
            &d_gate_act * &silu_grad // [seq, ffn_hidden]
        };

        // ── projection backward ───────────────────────────────────────────────
        // gate_proj = x @ W_gate  →  d_W_gate += x^T @ d_gate_proj
        // up_proj   = x @ W_up   →  d_W_up   += x^T @ d_up_proj
        let x_t = cache.x.t();
        self.w_gate_grad += &x_t.dot(&d_gate_proj);
        self.w_up_grad += &x_t.dot(&d_up_proj);

        // d_x = d_gate_proj @ W_gate^T + d_up_proj @ W_up^T
        let d_x = d_gate_proj.dot(&self.w_gate.t()) + d_up_proj.dot(&self.w_up.t());

        d_x
    }

    // ── helpers ───────────────────────────────────────────────────────────────

    /// Zero all gradient accumulators.
    pub fn zero_grad(&mut self) {
        self.w_gate_grad.fill(0.0);
        self.w_up_grad.fill(0.0);
        self.w_down_grad.fill(0.0);
    }

    /// Total number of trainable parameters.
    pub fn num_params(&self) -> usize {
        self.w_gate.len() + self.w_up.len() + self.w_down.len()
    }

    /// Apply a vanilla SGD step to all weights.
    pub fn apply_sgd(&mut self, lr: f32) {
        self.w_gate.scaled_add(-lr, &self.w_gate_grad);
        self.w_up.scaled_add(-lr, &self.w_up_grad);
        self.w_down.scaled_add(-lr, &self.w_down_grad);
    }
}

// ─── activation helpers ───────────────────────────────────────────────────────

/// SiLU (Sigmoid Linear Unit): `x * σ(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Derivative of SiLU: `σ(x) * (1 + x * (1 − σ(x)))`.
#[inline]
pub fn silu_grad(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp()); // sigmoid(x)
    s * (1.0 + x * (1.0 - s))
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

    // ── SiLU ──────────────────────────────────────────────────────────────────

    #[test]
    fn silu_at_zero() {
        // SiLU(0) = 0 * sigmoid(0) = 0 * 0.5 = 0
        assert!((silu(0.0)).abs() < 1e-6);
    }

    #[test]
    fn silu_positive_large() {
        // For large x, SiLU(x) ≈ x
        let x = 10.0_f32;
        assert!((silu(x) - x).abs() < 0.01);
    }

    #[test]
    fn silu_grad_at_zero() {
        // SiLU'(0) = σ(0) * (1 + 0) = 0.5
        assert!((silu_grad(0.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn silu_grad_numerical() {
        // Check SiLU gradient against central differences at a few points.
        for &x in &[-2.0_f32, -0.5, 0.0, 0.5, 1.5, 3.0] {
            let eps = 1e-4;
            let numerical = (silu(x + eps) - silu(x - eps)) / (2.0 * eps);
            let analytic = silu_grad(x);
            assert!(
                (analytic - numerical).abs() < 1e-3,
                "x={x}: analytic={analytic:.6} numerical={numerical:.6}"
            );
        }
    }

    // ── forward shape ─────────────────────────────────────────────────────────

    #[test]
    fn forward_output_shape() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut ffn = FeedForward::new(&cfg, &mut rng);
        let x = Array2::<f32>::ones([4, cfg.d_model]);
        let out = ffn.forward(&x);
        assert_eq!(out.shape(), &[4, cfg.d_model]);
    }

    // ── backward shape ────────────────────────────────────────────────────────

    #[test]
    fn backward_output_shape() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut ffn = FeedForward::new(&cfg, &mut rng);
        let x = Array2::<f32>::ones([4, cfg.d_model]);
        ffn.forward(&x);
        let grad_out = Array2::<f32>::ones([4, cfg.d_model]);
        let d_x = ffn.backward(&grad_out);
        assert_eq!(d_x.shape(), &[4, cfg.d_model]);
    }

    // ── num_params ────────────────────────────────────────────────────────────

    #[test]
    fn num_params_correct() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let ffn = FeedForward::new(&cfg, &mut rng);
        let expected = cfg.d_model * cfg.ffn_hidden  // W_gate
            + cfg.d_model * cfg.ffn_hidden            // W_up
            + cfg.ffn_hidden * cfg.d_model;           // W_down
        assert_eq!(ffn.num_params(), expected);
    }

    // ── gradient check ────────────────────────────────────────────────────────

    /// Numerical gradient check on W_gate using MSE loss and central differences.
    #[test]
    fn grad_check_w_gate() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut ffn = FeedForward::new(&cfg, &mut rng);
        let x = Array2::from_shape_fn([3, cfg.d_model], |(i, j)| ((i + j) as f32) * 0.1);
        let target = Array2::<f32>::zeros([3, cfg.d_model]);

        // Analytic gradient
        ffn.zero_grad();
        let out = ffn.forward(&x);
        let loss_grad = (&out - &target) * (2.0 / out.len() as f32);
        ffn.backward(&loss_grad);
        let analytic = ffn.w_gate_grad[[0, 0]];

        // Numerical gradient (central differences)
        let eps = 1e-3_f32;
        let saved = ffn.w_gate[[0, 0]];

        ffn.w_gate[[0, 0]] = saved + eps;
        let out_p = ffn.forward(&x);
        let _ = ffn.cache.take();
        let loss_p: f32 = (&out_p - &target).iter().map(|v| v * v).sum::<f32>() / out_p.len() as f32;

        ffn.w_gate[[0, 0]] = saved - eps;
        let out_m = ffn.forward(&x);
        let _ = ffn.cache.take();
        let loss_m: f32 = (&out_m - &target).iter().map(|v| v * v).sum::<f32>() / out_m.len() as f32;

        ffn.w_gate[[0, 0]] = saved;
        let numerical = (loss_p - loss_m) / (2.0 * eps);
        let rel_err = (analytic - numerical).abs() / (numerical.abs().max(analytic.abs()) + 1e-8);
        assert!(
            rel_err < 0.01,
            "W_gate grad check: analytic={analytic:.6} numerical={numerical:.6} rel_err={rel_err:.4}"
        );
    }

    /// Numerical gradient check on W_down.
    #[test]
    fn grad_check_w_down() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut ffn = FeedForward::new(&cfg, &mut rng);
        let x = Array2::from_shape_fn([3, cfg.d_model], |(i, j)| ((i + j) as f32) * 0.1);
        let target = Array2::<f32>::zeros([3, cfg.d_model]);

        ffn.zero_grad();
        let out = ffn.forward(&x);
        let loss_grad = (&out - &target) * (2.0 / out.len() as f32);
        ffn.backward(&loss_grad);
        let analytic = ffn.w_down_grad[[0, 0]];

        let eps = 1e-3_f32;
        let saved = ffn.w_down[[0, 0]];

        ffn.w_down[[0, 0]] = saved + eps;
        let out_p = ffn.forward(&x);
        let _ = ffn.cache.take();
        let loss_p: f32 = (&out_p - &target).iter().map(|v| v * v).sum::<f32>() / out_p.len() as f32;

        ffn.w_down[[0, 0]] = saved - eps;
        let out_m = ffn.forward(&x);
        let _ = ffn.cache.take();
        let loss_m: f32 = (&out_m - &target).iter().map(|v| v * v).sum::<f32>() / out_m.len() as f32;

        ffn.w_down[[0, 0]] = saved;
        let numerical = (loss_p - loss_m) / (2.0 * eps);
        let rel_err = (analytic - numerical).abs() / (numerical.abs().max(analytic.abs()) + 1e-8);
        assert!(
            rel_err < 0.01,
            "W_down grad check: analytic={analytic:.6} numerical={numerical:.6} rel_err={rel_err:.4}"
        );
    }

    /// Numerical gradient check on the input x.
    #[test]
    fn grad_check_input() {
        let cfg = small_cfg();
        let mut rng = rand::rng();
        let mut ffn = FeedForward::new(&cfg, &mut rng);
        let x = Array2::from_shape_fn([3, cfg.d_model], |(i, j)| ((i + j) as f32) * 0.1);
        let target = Array2::<f32>::zeros([3, cfg.d_model]);

        ffn.zero_grad();
        let out = ffn.forward(&x);
        let loss_grad = (&out - &target) * (2.0 / out.len() as f32);
        let d_x = ffn.backward(&loss_grad);
        let analytic = d_x[[0, 0]];

        let eps = 1e-3_f32;
        let mut x_p = x.clone();
        x_p[[0, 0]] += eps;
        let out_p = ffn.forward(&x_p);
        let _ = ffn.cache.take();
        let loss_p: f32 = (&out_p - &target).iter().map(|v| v * v).sum::<f32>() / out_p.len() as f32;

        let mut x_m = x.clone();
        x_m[[0, 0]] -= eps;
        let out_m = ffn.forward(&x_m);
        let _ = ffn.cache.take();
        let loss_m: f32 = (&out_m - &target).iter().map(|v| v * v).sum::<f32>() / out_m.len() as f32;

        let numerical = (loss_p - loss_m) / (2.0 * eps);
        let rel_err = (analytic - numerical).abs() / (numerical.abs().max(analytic.abs()) + 1e-8);
        assert!(
            rel_err < 0.01,
            "input grad check: analytic={analytic:.6} numerical={numerical:.6} rel_err={rel_err:.4}"
        );
    }
}
