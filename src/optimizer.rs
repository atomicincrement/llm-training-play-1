/// AdamW Optimizer + Cosine LR Schedule — Step 11.
///
/// Implements AdamW (Adam with decoupled weight decay) as used by Qwen2.5:
///
/// ```text
/// m_t = β₁ m_{t-1} + (1 − β₁) g_t
/// v_t = β₂ v_{t-1} + (1 − β₂) g_t²
/// m̂_t = m_t / (1 − β₁ᵗ)          bias-corrected first moment
/// v̂_t = v_t / (1 − β₂ᵗ)          bias-corrected second moment
/// w_t = w_{t-1} − lr · (m̂_t / (√v̂_t + ε) + λ w_{t-1})
/// ```
///
/// Weight decay `λ` is **not** applied to RMSNorm scale weights or the
/// embedding table (Qwen2.5 convention); callers control this via
/// `Model::adamw_step`.
///
/// ## Learning-rate schedule
/// Linear warm-up for `warmup_steps`, then cosine decay to `lr_min`:
/// ```text
/// if step < warmup: lr = lr_max * step / warmup_steps
/// else:             lr = lr_min + 0.5 (lr_max − lr_min)(1 + cos(π·progress))
/// ```

use std::f32::consts::PI;

// ─── Cosine schedule ─────────────────────────────────────────────────────────

/// Compute the learning rate at the given step.
pub fn cosine_lr(
    step: usize,
    warmup_steps: usize,
    total_steps: usize,
    lr_max: f32,
    lr_min: f32,
) -> f32 {
    if total_steps == 0 {
        return lr_max;
    }
    if step < warmup_steps {
        lr_max * step as f32 / warmup_steps.max(1) as f32
    } else {
        let progress =
            (step - warmup_steps) as f32 / (total_steps - warmup_steps).max(1) as f32;
        let progress = progress.min(1.0);
        lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (PI * progress).cos())
    }
}

// ─── AdamW ────────────────────────────────────────────────────────────────────

/// AdamW optimizer state.
///
/// Moment buffers are stored as flat `Vec<f32>` indexed by a monotonically
/// increasing parameter index.  The index assignment is determined entirely by
/// the order in which `step_slice` is called; `Model::adamw_step` hard-codes
/// the traversal order so it stays consistent across training steps.
pub struct AdamW {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Current time-step (incremented once per call to `Model::adamw_step`).
    pub t: usize,

    /// Per-tensor first moments (lazily initialised to zeros).
    ms: Vec<Vec<f32>>,
    /// Per-tensor second moments.
    vs: Vec<Vec<f32>>,
}

impl AdamW {
    /// Create a new AdamW state.  Typical Qwen defaults: β₁=0.9, β₂=0.95,
    /// ε=1e-8, weight_decay=0.1.
    pub fn new(lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32) -> Self {
        Self {
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            t: 0,
            ms: Vec::new(),
            vs: Vec::new(),
        }
    }

    /// Advance the time-step counter.  Call once per optimiser step, before
    /// iterating over parameters.
    pub fn increment_step(&mut self) {
        self.t += 1;
    }

    /// Apply one AdamW update to a parameter slice.
    ///
    /// - `w`: parameter slice (mutated in place)
    /// - `g`: gradient slice (same length as `w`)
    /// - `idx`: unique tensor index (must be called with the same `idx` each step)
    /// - `apply_wd`: whether to apply weight decay (false for norms / embedding)
    pub fn step_slice(&mut self, w: &mut [f32], g: &[f32], idx: usize, apply_wd: bool) {
        debug_assert_eq!(w.len(), g.len());
        let n = w.len();

        // Lazily grow the moment buffer vecs.
        while self.ms.len() <= idx {
            self.ms.push(Vec::new());
            self.vs.push(Vec::new());
        }
        if self.ms[idx].is_empty() {
            self.ms[idx] = vec![0.0_f32; n];
            self.vs[idx] = vec![0.0_f32; n];
        }

        let m = &mut self.ms[idx];
        let v = &mut self.vs[idx];
        let b1 = self.beta1;
        let b2 = self.beta2;
        let eps = self.eps;
        let lr = self.lr;
        let wd = if apply_wd { self.weight_decay } else { 0.0 };
        let t = self.t as i32;
        let bc1 = 1.0 - b1.powi(t);
        let bc2 = 1.0 - b2.powi(t);

        for i in 0..n {
            m[i] = b1 * m[i] + (1.0 - b1) * g[i];
            v[i] = b2 * v[i] + (1.0 - b2) * g[i] * g[i];
            let m_hat = m[i] / bc1;
            let v_hat = v[i] / bc2;
            w[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * w[i]);
        }
    }
}

// ─── tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── cosine schedule ───────────────────────────────────────────────────────

    #[test]
    fn warmup_starts_at_zero() {
        let lr = cosine_lr(0, 100, 1000, 1e-3, 1e-4);
        assert_eq!(lr, 0.0);
    }

    #[test]
    fn warmup_ends_at_lr_max() {
        let lr = cosine_lr(100, 100, 1000, 1e-3, 1e-4);
        assert!((lr - 1e-3).abs() < 1e-7, "lr={lr}");
    }

    #[test]
    fn cosine_ends_at_lr_min() {
        let lr = cosine_lr(1000, 100, 1000, 1e-3, 1e-4);
        assert!((lr - 1e-4).abs() < 1e-7, "lr={lr}");
    }

    #[test]
    fn cosine_midpoint_is_average() {
        // At halfway through the cosine phase, cos(π/2)=0, so lr = (max+min)/2.
        let lr_max = 1e-3_f32;
        let lr_min = 1e-4_f32;
        let lr = cosine_lr(550, 100, 1000, lr_max, lr_min);
        let expected = (lr_max + lr_min) / 2.0;
        assert!((lr - expected).abs() < 1e-6, "lr={lr} expected={expected}");
    }

    // ── AdamW ─────────────────────────────────────────────────────────────────

    #[test]
    fn adamw_moves_in_gradient_direction() {
        let mut opt = AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0);
        let mut w = vec![1.0_f32];
        let g = vec![1.0_f32]; // positive gradient → w should decrease
        opt.increment_step();
        opt.step_slice(&mut w, &g, 0, false);
        assert!(w[0] < 1.0, "w={}", w[0]);
    }

    #[test]
    fn adamw_weight_decay_shrinks_weights() {
        // With a small lr and zero gradient, WD should shrink the weight.
        let mut opt_wd = AdamW::new(0.1, 0.9, 0.999, 1e-8, 0.1);
        let mut opt_no = AdamW::new(0.1, 0.9, 0.999, 1e-8, 0.0);
        let mut w_wd = vec![1.0_f32];
        let mut w_no = vec![1.0_f32];
        let g = vec![0.0_f32]; // zero gradient — only WD moves
        opt_wd.increment_step();
        opt_no.increment_step();
        opt_wd.step_slice(&mut w_wd, &g, 0, true);
        opt_no.step_slice(&mut w_no, &g, 0, false);
        assert!(w_wd[0] < w_no[0], "wd={} no_wd={}", w_wd[0], w_no[0]);
    }

    #[test]
    fn adamw_converges_on_quadratic() {
        // Minimise f(w) = w² by gradient descent: g = 2w.
        let mut opt = AdamW::new(0.1, 0.9, 0.999, 1e-8, 0.0);
        let mut w = vec![5.0_f32];
        for _ in 0..500 {
            let g = vec![2.0 * w[0]];
            opt.increment_step();
            opt.step_slice(&mut w, &g, 0, false);
        }
        assert!(w[0].abs() < 0.01, "w={}", w[0]);
    }
}
