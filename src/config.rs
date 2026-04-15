/// Model hyperparameters.
///
/// Our small config mirrors the *shape* of Qwen2.5-0.5B but at a fraction
/// of the scale so it can train on CPU / a single consumer GPU.
///
/// | Param        | Ours  | Qwen2.5-0.5B |
/// |---|---|---|
/// | vocab_size   | 151 665 | 151 665 |
/// | d_model      | 512   | 896          |
/// | n_heads_q    | 8     | 14           |
/// | n_heads_kv   | 2     | 2 (GQA)      |
/// | d_head       | 64    | 64           |
/// | n_layers     | 8     | 24           |
/// | ffn_hidden   | 1 376 | 4 864        |
/// | max_seq_len  | 512   | 32 768       |
/// | rope_theta   | 1e6   | 1e6          |

#[derive(Debug, Clone)]
pub struct Config {
    /// Vocabulary size — must match the tokenizer's vocab_size().
    pub vocab_size: usize,
    /// Hidden / model dimension.
    pub d_model: usize,
    /// Number of query heads.
    pub n_heads_q: usize,
    /// Number of key/value heads (< n_heads_q for GQA).
    pub n_heads_kv: usize,
    /// Dimension of each attention head (d_model / n_heads_q).
    pub d_head: usize,
    /// Number of transformer blocks.
    pub n_layers: usize,
    /// Inner dimension of the SwiGLU FFN (≈ 8/3 * d_model rounded to multiple of 32).
    pub ffn_hidden: usize,
    /// Maximum sequence length (context window).
    pub max_seq_len: usize,
    /// RoPE base frequency.
    pub rope_theta: f32,
    /// RMSNorm epsilon for numerical stability.
    pub rms_norm_eps: f32,
}

impl Config {
    /// The small training config used throughout this project.
    pub fn small() -> Self {
        let d_model = 512;
        let n_heads_q = 8;
        Self {
            vocab_size: 151_665, // actual Qwen2.5 vocab size (tokenizer reports 151 665)
            d_model,
            n_heads_q,
            n_heads_kv: 2,
            d_head: d_model / n_heads_q, // 64
            n_layers: 8,
            ffn_hidden: 1_376, // closest multiple of 32 to 8/3 * 512 ≈ 1365
            max_seq_len: 512,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d_head_divides_evenly() {
        let c = Config::small();
        assert_eq!(c.d_model % c.n_heads_q, 0);
        assert_eq!(c.d_model / c.n_heads_q, c.d_head);
    }

    #[test]
    fn gqa_ratio_is_integer() {
        let c = Config::small();
        assert_eq!(c.n_heads_q % c.n_heads_kv, 0, "n_heads_q must be divisible by n_heads_kv");
    }

    #[test]
    fn ffn_hidden_is_multiple_of_32() {
        let c = Config::small();
        assert_eq!(c.ffn_hidden % 32, 0);
    }
}
