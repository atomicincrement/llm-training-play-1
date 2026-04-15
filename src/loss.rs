/// Cross-entropy loss — Step 9.
///
/// Computes the numerically-stable softmax cross-entropy loss over a single
/// sequence and its combined gradient (the "softmax − one-hot" trick).
///
/// ## Input
/// - `logits`: unnormalized scores, shape `[seq_len, vocab_size]`
/// - `targets`: ground-truth token IDs, shape `[seq_len]`
///   Typically `targets[t] = input[t + 1]` (next-token prediction).
///
/// ## Output
/// `(loss, grad_logits)` where:
/// - `loss` — scalar mean cross-entropy over all positions
/// - `grad_logits` — `dL/dlogits`, shape `[seq_len, vocab_size]`
///   Combined softmax + cross-entropy gradient:
///   `grad[t, v] = (softmax(logits[t])[v] − 1{v == target[t]}) / seq_len`
///
/// ## Numerical stability
/// Before computing `exp`, subtract `max(logits[t])` from each row.
/// This leaves softmax values unchanged but prevents overflow.

use ndarray::Array2;

/// Returns `(mean_loss, grad_logits)`.
pub fn cross_entropy(logits: &Array2<f32>, targets: &[u32]) -> (f32, Array2<f32>) {
    let (seq_len, vocab_size) = logits.dim();
    debug_assert_eq!(targets.len(), seq_len, "targets length must equal seq_len");

    let mut grad = Array2::<f32>::zeros([seq_len, vocab_size]);
    let mut total_loss = 0.0_f32;

    for t in 0..seq_len {
        let row = logits.row(t);

        // Numerically stable: subtract row max before exp.
        let max_v = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut exps: Vec<f32> = row.iter().map(|&x| (x - max_v).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for e in &mut exps {
            *e /= sum; // softmax probability
        }

        let target_idx = targets[t] as usize;
        debug_assert!(target_idx < vocab_size, "target id {target_idx} >= vocab_size {vocab_size}");
        total_loss -= exps[target_idx].max(1e-38).ln(); // cross-entropy

        // grad[t, :] = softmax - one_hot(target)
        for v in 0..vocab_size {
            grad[[t, v]] = exps[v];
        }
        grad[[t, target_idx]] -= 1.0;
    }

    let scale = 1.0 / seq_len as f32;
    total_loss *= scale;
    grad *= scale;

    (total_loss, grad)
}

// ─── tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_prediction_loss_is_zero() {
        // If logits heavily favour the correct token, loss → 0.
        let mut logits = Array2::<f32>::zeros([1, 4]);
        logits[[0, 2]] = 100.0; // token 2 is massively preferred
        let targets = vec![2u32];
        let (loss, _) = cross_entropy(&logits, &targets);
        assert!(loss < 1e-4, "loss={loss}");
    }

    #[test]
    fn uniform_logits_loss_is_log_vocab() {
        // Uniform logits → loss = ln(vocab_size).
        let vocab = 8;
        let logits = Array2::<f32>::zeros([1, vocab]);
        let targets = vec![0u32];
        let (loss, _) = cross_entropy(&logits, &targets);
        let expected = (vocab as f32).ln();
        assert!(
            (loss - expected).abs() < 1e-5,
            "loss={loss} expected={expected}"
        );
    }

    #[test]
    fn grad_shape() {
        let logits = Array2::<f32>::zeros([3, 8]);
        let targets = vec![0u32, 3, 7];
        let (_, grad) = cross_entropy(&logits, &targets);
        assert_eq!(grad.shape(), &[3, 8]);
    }

    #[test]
    fn grad_rows_sum_to_zero() {
        // Each grad row sums to 0: sum(softmax) - 1 = 0.
        let logits = Array2::from_shape_fn([2, 5], |(i, j)| (i * 3 + j) as f32 * 0.5);
        let targets = vec![1u32, 4];
        let (_, grad) = cross_entropy(&logits, &targets);
        for t in 0..2 {
            let row_sum: f32 = grad.row(t).iter().sum();
            assert!(row_sum.abs() < 1e-6, "row {t} grad sum={row_sum}");
        }
    }

    #[test]
    fn grad_check_numerical() {
        // Central-difference gradient check.
        let logits = Array2::from_shape_fn([2, 4], |(i, j)| (i + j) as f32 * 0.3);
        let targets = vec![1u32, 2];
        let (_, grad) = cross_entropy(&logits, &targets);
        let analytic = grad[[0, 1]];

        let eps = 1e-3_f32;
        let mut lp = logits.clone();
        lp[[0, 1]] += eps;
        let (loss_p, _) = cross_entropy(&lp, &targets);
        let mut lm = logits.clone();
        lm[[0, 1]] -= eps;
        let (loss_m, _) = cross_entropy(&lm, &targets);
        let numerical = (loss_p - loss_m) / (2.0 * eps);
        let rel_err =
            (analytic - numerical).abs() / (numerical.abs().max(analytic.abs()) + 1e-8);
        assert!(
            rel_err < 0.01,
            "grad check: analytic={analytic:.6} numerical={numerical:.6} rel_err={rel_err:.4}"
        );
    }
}
