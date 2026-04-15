/// Qwen-compatible BPE tokeniser.
///
/// Wraps the HuggingFace `tokenizers` crate loaded from Qwen2.5's
/// `tokenizer.json`.  The vocabulary has ~150k tokens (tiktoken-style byte-level
/// BPE), the same scheme used by Qwen2 / Qwen2.5 models.
///
/// # Loading
/// ```no_run
/// let tok = Tokeniser::from_file("data/qwen_tokenizer.json").unwrap();
/// let ids = tok.encode("Hello, world!");
/// let text = tok.decode(&ids);
/// ```

use tokenizers::Tokenizer;

pub struct Tokeniser {
    inner: Tokenizer,
}

impl Tokeniser {
    /// Load from a `tokenizer.json` produced by the HuggingFace tokenizers
    /// library (e.g. downloaded from `Qwen/Qwen2.5-0.5B`).
    pub fn from_file(path: &str) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let inner = Tokenizer::from_file(path)
            .map_err(|e| format!("failed to load tokenizer from {path:?}: {e}"))?;
        Ok(Self { inner })
    }

    /// Number of tokens in the vocabulary (including added special tokens).
    pub fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    /// Encode a string into a sequence of token IDs.
    ///
    /// Special tokens are NOT automatically added (no `<|im_start|>` etc.);
    /// call [`encode_with_special`] if you need them.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.inner
            .encode(text, false)
            .expect("tokenizer encode failed")
            .get_ids()
            .to_vec()
    }

    /// Encode and prepend/append the Qwen chat special tokens
    /// `<|im_start|>` … `<|im_end|>`.
    pub fn encode_with_special(&self, text: &str) -> Vec<u32> {
        self.inner
            .encode(text, true)
            .expect("tokenizer encode failed")
            .get_ids()
            .to_vec()
    }

    /// Decode a sequence of token IDs back to a UTF-8 string.
    ///
    /// `skip_special_tokens = true` so control tokens don't appear in output.
    pub fn decode(&self, ids: &[u32]) -> String {
        self.inner
            .decode(ids, true)
            .expect("tokenizer decode failed")
    }

    /// Convert a single token ID to its surface-form string.
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id)
    }

    /// Convert a surface-form string to its token ID (if it exists).
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load() -> Tokeniser {
        Tokeniser::from_file("data/qwen_tokenizer.json")
            .expect("run `wget … data/qwen_tokenizer.json` first")
    }

    #[test]
    fn vocab_size_is_large() {
        // Qwen2.5 has 151 643 tokens + added specials → at least 150 000
        assert!(load().vocab_size() > 150_000);
    }

    #[test]
    fn round_trip_ascii() {
        let tok = load();
        let text = "The quick brown fox jumps over the lazy dog.";
        assert_eq!(tok.decode(&tok.encode(text)), text);
    }

    #[test]
    fn round_trip_unicode() {
        let tok = load();
        let text = "héllo wörld — 日本語テスト";
        assert_eq!(tok.decode(&tok.encode(text)), text);
    }

    #[test]
    fn encode_is_subword() {
        let tok = load();
        // "Hello" is a common word; a subword BPE should encode it as 1–2 tokens,
        // never one token per character like a byte-level scheme would.
        let ids = tok.encode("Hello");
        assert!(ids.len() <= 2, "expected ≤2 tokens, got {}", ids.len());
    }

    #[test]
    fn id_to_token_round_trip() {
        let tok = load();
        let ids = tok.encode("Rust");
        for &id in &ids {
            assert!(tok.id_to_token(id).is_some(), "id {id} has no surface form");
        }
    }
}

