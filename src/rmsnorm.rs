/// RMSNorm — Step 6.
///
/// Qwen2.5 uses Root Mean Square Layer Normalization (no mean subtraction):
///
/// ```text
/// rms  = sqrt( mean(x²) + eps )          scalar per position
/// out  = (x / rms) * weight              element-wise scale
/// ```
///
/// ## Parameters
/// - `weight`: per-dimension scale, shape `[d_model]`, initialised to **1**.
/// - No bias (Qwen2.5 style).
///
/// ## Backward pass
/// For position `t`, dimension `i`, with $D$ = `d_model`:
///
/// $$\frac{\partial L}{\partial x_{t,i}} =
///     \frac{g_i \cdot \partial L/\partial o_{t,i}}{r_t}
///   - \frac{x_{t,i}}{D \, r_t^3}
///       \sum_j \frac{\partial L}{\partial o_{t,j}} \cdot g_j \cdot x_{t,j}$$
///
/// $$\frac{\partial L}{\partial g_i} =
///     \sum_t \frac{\partial L}{\partial o_{t,i}} \cdot \frac{x_{t,i}}{r_t}$$

use ndarray::{Array1, Array2};

use crate::config::Config;

// ─── forward cache ────────────────────────────────────────────────────────────

struct Cache {
    /// Input. `[seq_len, d_model]`
    x: Array2<f32>,
    /// Per-position RMS values. `[seq_len]`
    rms: Array1<f32>,
}

// ─── RMSNorm ─────────────────────────────────────────────────────────────────

pub struct RMSNorm {
    /// Learnable per-dimension scale. `[d_model]`
    pub weight: Array1<f32>,
    /// Gradient accumulator — same shape as `weight`.
    pub weight_grad: Array1<f32>,
    /// RMSNorm epsilon.
    eps: f32,

    cache: Option<Box<Cache>>,
}

impl RMSNorm {
    /// Create a new RMSNorm with `weight` initialised to 1.
    pub fn new(cfg: &Config) -> Self {
        Self {
            weight: Array1::ones(cfg.d_model),
            weight_grad: Array1::zeros(cfg.d_model),
            eps: cfg.rms_norm_eps,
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
        let (seq_len, d_model) = x.dim();
        let mut rms = Array1::<f32>::zeros(seq_len);

        for t in 0..seq_len {
            let row = x.row(t);
            let mean_sq: f32 = row.iter().map(|v| v * v).sum::<f32>() / d_model as f32;
            rms[t] = (mean_sq + self.eps).sqrt();
        }

        // out[t, i] = x[t, i] / rms[t] * weight[i]
        let mut out = Array2::<f32>::zeros([seq_len, d_model]);
        for t in 0..seq_len {
            let r = rms[t];
            for i in 0..d_model {
                out[[t, i]] = x[[t, i]] / r * self.weight[i];
            }
        }

        self.cache = Some(Box::new(Cache { x: x.clone(), rms }));
        out
    }

    // ── backward ──────────────────────────────────────────────────────────────

    /// Backward pass.
    ///
    /// `grad_out`: upstream gradient `dL/dout`, shape `[seq_len, d_model]`.
    ///
    /// Accumulates into `weight_grad`. Returns `dL/dx` of shape `[seq_len, d_model]`.
    pub fn backward(&mut self, grad_out: &Array2<f32>) -> Array2<f32> {
        let cache = self.cache.take().expect("backward called before forward");
        let (seq_len, d_model) = grad_out.dim();
        let d = d_model as f32;

        let mut d_x = Array2::<f32>::zeros([seq_len, d_model]);

        for t in 0..seq_len {
            let r = cache.rms[t];
            let r3 = r * r * r;

            // dot = sum_j( grad_out[t,j] * weight[j] * x[t,j] )
            let dot: f32 = (0..d_model)
                .map(|j| grad_out[[t, j]] * self.weight[j] * cache.x[[t, j]])
                .sum();

            for i in 0..d_model {
                // d_weight[i] += grad_out[t,i] * x[t,i] / rms[t]
                self.weight_grad[i] += grad_out[[t, i]] * cache.x[[t, i]] / r;

                // d_x[t,i] = weight[i]*grad_out[t,i]/r - x[t,i]*dot/(D*r³)
                d_x[[t, i]] =
                    self.weight[i] * grad_out[[t, i]] / r - cache.x[[t, i]] * dot / (d * r3);
            }
        }

        d_x
    }

    // ── helpers ───────────────────────────────────────────────────────────────

    /// Zero all gradient accumulators.
    pub fn zero_grad(&mut self) {
        self.weight_grad.fill(0.0);
    }

    /// Total number of trainable parameters.
    pub fn num_params(&self) -> usize {
        self.weight.len()
    }

    /// Apply a vanilla SGD step.
    pub fn apply_sgd(&mut self, lr: f32) {
        self.weight.scaled_add(-lr, &self.weight_grad);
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
        let mut norm = RMSNorm::new(&cfg);
        let x = Array2::<f32>::ones([4, cfg.d_model]);
        let out = norm.forward(&x);
        assert_eq!(out.shape(), &[4, cfg.d_model]);
    }

    #[test]
    fn forward_unit_weight_normalises_rms() {
        // With weight=1, each row of the output should have RMS = 1.
        let cfg = small_cfg();
        let mut norm = RMSNorm::new(&cfg);
        let x = Array2::from_shape_fn([3, cfg.d_model], |(i, j)| ((i * 5 + j) as f32) + 1.0);
        let out = norm.forward(&x);
        for t in 0..3 {
            let row = out.row(t);
            let rms = (row.iter().map(|v| v * v).sum::<f32>() / cfg.d_model as f32).sqrt();
            assert!((rms - 1.0).abs() < 1e-5, "row {t} rms={rms}");
        }
    }

    #[test]
    fn forward_scales_with_weight() {
        // With a constant weight=2, each output element should be 2× the unit-weight result.
        let cfg = small_cfg();
        let mut norm1 = RMSNorm::new(&cfg);
        let mut norm2 = RMSNorm::new(&cfg);
        norm2.weight.fill(2.0);
        let x = Array2::from_shape_fn([2, cfg.d_model], |(i, j)| (i + j + 1) as f32);
        let out1 = norm1.forward(&x);
        let out2 = norm2.forward(&x);
        for t in 0..2 {
            for i in 0..cfg.d_model {
                assert!(
                    (out2[[t, i]] - 2.0 * out1[[t, i]]).abs() < 1e-5,
                    "mismatch at ({t},{i})"
                );
            }
        }
    }

    // ── backward shape ────────────────────────────────────────────────────────

    #[test]
    fn backward_output_shape() {
        let cfg = small_cfg();
        let mut norm = RMSNorm::new(&cfg);
        let x = Array2::<f32>::ones([4, cfg.d_model]);
        norm.forward(&x);
        let grad_out = Array2::<f32>::ones([4, cfg.d_model]);
        let d_x = norm.backward(&grad_out);
        assert_eq!(d_x.shape(), &[4, cfg.d_model]);
    }

    // ── numerical gradient checks ─────────────────────────────────────────────

    fn mse_loss(out: &Array2<f32>) -> f32 {
        out.iter().map(|v| v * v).sum::<f32>() / out.len() as f32
    }

    /// Check d_x gradient numerically.
    #[test]
    fn grad_check_input() {
        let cfg = small_cfg();
        let mut norm = RMSNorm::new(&cfg);
        let x = Array2::from_shape_fn([3, cfg.d_model], |(i, j)| ((i + j) as f32) * 0.3 + 0.1);

        norm.zero_grad();
        let out = norm.forward(&x);
        let loss_grad = &out * (2.0 / out.len() as f32);
        let d_x = norm.backward(&loss_grad);
        let analytic = d_x[[0, 0]];

        let eps = 1e-3_f32;
        let mut x_p = x.clone();
        x_p[[0, 0]] += eps;
        let loss_p = mse_loss(&norm.forward(&x_p));
        let _ = norm.cache.take();

        let mut x_m = x.clone();
        x_m[[0, 0]] -= eps;
        let loss_m = mse_loss(&norm.forward(&x_m));
        let _ = norm.cache.take();

        let numerical = (loss_p - loss_m) / (2.0 * eps);
        let abs_err = (analytic - numerical).abs();
        let rel_err = abs_err / (numerical.abs().max(analytic.abs()) + 1e-8);
        assert!(
            rel_err < 0.01 || abs_err < 1e-5,
            "input grad check: analytic={analytic:.6} numerical={numerical:.6} rel_err={rel_err:.4}"
        );
    }

    /// Check weight gradient numerically.
    #[test]
    fn grad_check_weight() {
        let cfg = small_cfg();
        let mut norm = RMSNorm::new(&cfg);
        let x = Array2::from_shape_fn([3, cfg.d_model], |(i, j)| ((i + j) as f32) * 0.3 + 0.1);

        norm.zero_grad();
        let out = norm.forward(&x);
        let loss_grad = &out * (2.0 / out.len() as f32);
        norm.backward(&loss_grad);
        let analytic = norm.weight_grad[0];

        let eps = 1e-3_f32;
        let saved = norm.weight[0];

        norm.weight[0] = saved + eps;
        let loss_p = mse_loss(&norm.forward(&x));
        let _ = norm.cache.take();

        norm.weight[0] = saved - eps;
        let loss_m = mse_loss(&norm.forward(&x));
        let _ = norm.cache.take();

        norm.weight[0] = saved;
        let numerical = (loss_p - loss_m) / (2.0 * eps);
        let rel_err = (analytic - numerical).abs() / (numerical.abs().max(analytic.abs()) + 1e-8);
        assert!(
            rel_err < 0.01,
            "weight grad check: analytic={analytic:.6} numerical={numerical:.6} rel_err={rel_err:.4}"
        );
    }

    #[test]
    fn num_params_correct() {
        let cfg = small_cfg();
        let norm = RMSNorm::new(&cfg);
        assert_eq!(norm.num_params(), cfg.d_model);
    }
}
