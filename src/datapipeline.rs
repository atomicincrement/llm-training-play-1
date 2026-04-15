/// Data pipeline for enwik8.
///
/// enwik8 is exactly 100 000 000 bytes of UTF-8 Wikipedia XML.
/// We parse it with `quick-xml`, extract the content of every `<text>` element
/// (the actual article wikitext), concatenate them, and tokenize the result.
///
/// The flat token array is then split by token count:
///
///   train : first 90 %
///   val   : next   5 %
///   test  : last   5 %
///
/// Each split is stored as a flat `Vec<u32>` of Qwen BPE token IDs.
/// The `BatchSampler` converts this into `(input, target)` pairs of shape
/// `[batch_size, seq_len]` as ndarray `Array2<u32>`.

use ndarray::Array2;
use quick_xml::events::Event;
use quick_xml::Reader;
use std::fs;
use std::path::Path;

use crate::tokeniser::Tokeniser;

// ─── token-count split fractions ─────────────────────────────────────────────

const TRAIN_FRAC: f64 = 0.90;
const VAL_FRAC: f64 = 0.95;

// ─── Split ────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    Train,
    Val,
    Test,
}

impl std::fmt::Display for Split {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Split::Train => write!(f, "train"),
            Split::Val => write!(f, "val"),
            Split::Test => write!(f, "test"),
        }
    }
}

// ─── Dataset ─────────────────────────────────────────────────────────────────

/// Holds the tokenized enwik8 corpus split into train / val / test.
pub struct Dataset {
    pub train: Vec<u32>,
    pub val: Vec<u32>,
    pub test: Vec<u32>,
}

impl Dataset {
    /// Load enwik8 from `path`, extract `<text>` elements, tokenize, and split.
    ///
    /// Only the wikitext content inside `<text>` tags is kept — XML markup,
    /// `<page>`, `<title>`, `<revision>` etc. are discarded.  Articles are
    /// separated by a newline so the BPE tokenizer sees clean sentence breaks.
    ///
    /// Tokenization takes ~30–60 s in debug mode on the full corpus.
    pub fn from_file(path: impl AsRef<Path>, tok: &Tokeniser) -> std::io::Result<Self> {
        let path = path.as_ref();
        eprintln!("[datapipeline] reading {} …", path.display());
        let bytes = fs::read(path)?;
        eprintln!("[datapipeline] corpus size: {} bytes", bytes.len());

        eprintln!("[datapipeline] extracting <text> elements …");
        let text = extract_text_tags(&bytes);
        eprintln!("[datapipeline] extracted {} chars of wikitext", text.len());

        eprintln!("[datapipeline] tokenizing …");
        let all_tokens = tok.encode(&text);
        let n = all_tokens.len();
        eprintln!("[datapipeline] total tokens: {n}");

        let train_end = (n as f64 * TRAIN_FRAC) as usize;
        let val_end = (n as f64 * VAL_FRAC) as usize;

        let train = all_tokens[..train_end].to_vec();
        let val = all_tokens[train_end..val_end].to_vec();
        let test = all_tokens[val_end..].to_vec();
        eprintln!(
            "[datapipeline] split → train {} / val {} / test {} tokens",
            train.len(), val.len(), test.len()
        );

        Ok(Self { train, val, test })
    }

    /// Return the token slice for a given split.
    pub fn tokens(&self, split: Split) -> &[u32] {
        match split {
            Split::Train => &self.train,
            Split::Val => &self.val,
            Split::Test => &self.test,
        }
    }

    /// Number of complete windows of length `seq_len + 1` available in `split`.
    pub fn num_windows(&self, split: Split, seq_len: usize) -> usize {
        let n = self.tokens(split).len();
        if n <= seq_len { 0 } else { n - seq_len }
    }
}

// ─── helpers ─────────────────────────────────────────────────────────────────

/// Walk the enwik8 XML stream and return a `String` containing only the
/// unescaped text content of every `<text>` element, separated by `'\n'`.
///
/// quick-xml is used in buffered reader mode so the full file does not need to
/// be held in two places at once (we already read it into `bytes` above).
pub fn extract_text_tags(bytes: &[u8]) -> String {
    let mut reader = Reader::from_reader(bytes);
    // Keep whitespace exactly as-is inside text nodes.
    reader.config_mut().trim_text(false);

    let mut out = String::with_capacity(bytes.len() / 3);
    let mut buf = Vec::new();
    let mut in_text = false;

    loop {
        buf.clear();
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) if e.name().as_ref() == b"text" => {
                in_text = true;
            }
            Ok(Event::End(e)) if e.name().as_ref() == b"text" => {
                in_text = false;
                out.push('\n'); // article separator
            }
            Ok(Event::Text(e)) if in_text => {
                if let Ok(decoded) = e.decode() {
                    out.push_str(&decoded);
                } else {
                    out.push_str(&String::from_utf8_lossy(e.as_ref()));
                }
            }
            // Entity references (&amp; &lt; &#123; etc.) fire as a separate event.
            Ok(Event::GeneralRef(e)) if in_text => {
                match e.as_ref() {
                    b"amp" => out.push('&'),
                    b"lt" => out.push('<'),
                    b"gt" => out.push('>'),
                    b"apos" => out.push('\''),
                    b"quot" => out.push('"'),
                    name => {
                        // Numeric refs (&#123;) and unknown named refs: keep literally.
                        out.push('&');
                        out.push_str(&String::from_utf8_lossy(name));
                        out.push(';');
                    }
                }
            }
            Ok(Event::CData(e)) if in_text => {
                out.push_str(&String::from_utf8_lossy(e.as_ref()));
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }

    out
}

// ─── BatchSampler ─────────────────────────────────────────────────────────────

/// Produces `(input, target)` mini-batches from a flat token array.
///
/// Each window has length `seq_len + 1`; input is `window[..seq_len]` and
/// target is `window[1..]` (next-token prediction).
///
/// Sampling strategy: sequential with wrap-around so every token is seen once
/// per epoch before the cursor resets.
pub struct BatchSampler<'a> {
    data: &'a [u32],
    seq_len: usize,
    batch_size: usize,
    /// Current start position (in tokens) of the next batch.
    pos: usize,
}

impl<'a> BatchSampler<'a> {
    pub fn new(data: &'a [u32], seq_len: usize, batch_size: usize) -> Self {
        assert!(seq_len >= 1, "seq_len must be ≥ 1");
        assert!(batch_size >= 1, "batch_size must be ≥ 1");
        assert!(
            data.len() > seq_len,
            "data ({} tokens) must be longer than seq_len ({})",
            data.len(),
            seq_len
        );
        Self { data, seq_len, batch_size, pos: 0 }
    }

    /// How many complete windows exist in this dataset.
    pub fn num_windows(&self) -> usize {
        self.data.len() - self.seq_len
    }

    /// Returns `true` if at least one full batch remains before the end of the epoch.
    pub fn has_next(&self) -> bool {
        self.pos + self.seq_len < self.data.len()
    }

    /// Reset to the start of the data (new epoch).
    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// Return the next `(input, target)` batch, both of shape `[batch_size, seq_len]`.
    ///
    /// Returns `None` when fewer than `batch_size` complete windows remain
    /// (i.e. end of epoch). Call [`reset`] to start a new epoch.
    pub fn next_batch(&mut self) -> Option<(Array2<u32>, Array2<u32>)> {
        let window_len = self.seq_len + 1;
        // Check that there is room for at least one full batch.
        if self.pos + window_len + (self.batch_size - 1) > self.data.len() {
            return None;
        }

        let mut inp = Array2::<u32>::zeros([self.batch_size, self.seq_len]);
        let mut tgt = Array2::<u32>::zeros([self.batch_size, self.seq_len]);

        for b in 0..self.batch_size {
            let start = self.pos + b; // stride-1 sliding window across the batch
            let window = &self.data[start..start + window_len];
            for t in 0..self.seq_len {
                inp[[b, t]] = window[t];
                tgt[[b, t]] = window[t + 1];
            }
        }

        // Advance by batch_size so the next call starts at the next non-overlapping block.
        self.pos += self.batch_size;
        Some((inp, tgt))
    }

    /// Number of full batches per epoch.
    pub fn batches_per_epoch(&self) -> usize {
        self.num_windows() / self.batch_size
    }
}

// ─── tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_data(n: usize) -> Vec<u32> {
        (0..n as u32).collect()
    }

    #[test]
    fn batch_shape() {
        let data = dummy_data(1000);
        let mut sampler = BatchSampler::new(&data, 32, 4);
        let (inp, tgt) = sampler.next_batch().unwrap();
        assert_eq!(inp.shape(), &[4, 32]);
        assert_eq!(tgt.shape(), &[4, 32]);
    }

    #[test]
    fn next_token_prediction_offset() {
        // target should be input shifted by 1 within each row
        let data = dummy_data(200);
        let mut sampler = BatchSampler::new(&data, 8, 1);
        let (inp, tgt) = sampler.next_batch().unwrap();
        for t in 0..8 {
            assert_eq!(inp[[0, t]] + 1, tgt[[0, t]], "at position {t}");
        }
    }

    #[test]
    fn batch_advances_position() {
        let data = dummy_data(100);
        let mut sampler = BatchSampler::new(&data, 4, 2);
        let (inp1, _) = sampler.next_batch().unwrap();
        let (inp2, _) = sampler.next_batch().unwrap();
        // Second batch starts 2 tokens later (stride = batch_size = 2)
        assert_eq!(inp2[[0, 0]], inp1[[0, 0]] + 2);
    }

    #[test]
    fn returns_none_at_epoch_end() {
        let data = dummy_data(20);
        let mut sampler = BatchSampler::new(&data, 8, 4);
        // num_windows = 20 - 8 = 12; batches_per_epoch = 12 / 4 = 3
        for _ in 0..3 {
            assert!(sampler.next_batch().is_some());
        }
        assert!(sampler.next_batch().is_none());
    }

    #[test]
    fn reset_restarts_epoch() {
        let data = dummy_data(20);
        let mut sampler = BatchSampler::new(&data, 8, 4);
        let (inp_a, _) = sampler.next_batch().unwrap();
        // drain remaining
        while sampler.next_batch().is_some() {}
        sampler.reset();
        let (inp_b, _) = sampler.next_batch().unwrap();
        assert_eq!(inp_a, inp_b);
    }

    #[test]
    fn extract_text_tags_basic() {
        let xml = br#"<mediawiki>
            <page><text>Hello world</text></page>
            <page><text>Another article</text></page>
        </mediawiki>"#;
        let result = extract_text_tags(xml);
        assert!(result.contains("Hello world"), "got: {result:?}");
        assert!(result.contains("Another article"), "got: {result:?}");
    }

    #[test]
    fn extract_text_tags_ignores_other_tags() {
        let xml = br#"<mediawiki>
            <page>
                <title>My Title</title>
                <revision><text>Article body</text></revision>
            </page>
        </mediawiki>"#;
        let result = extract_text_tags(xml);
        assert!(result.contains("Article body"));
        assert!(!result.contains("My Title"), "title should be excluded");
    }

    #[test]
    fn extract_text_tags_unescapes_xml_entities() {
        let xml = br#"<mediawiki><page><text>a &amp; b &lt; c</text></page></mediawiki>"#;
        let result = extract_text_tags(xml);
        assert!(result.contains("a & b < c"), "got: {result:?}");
    }

    #[test]
    fn extract_text_tags_empty_corpus() {
        let xml = b"<mediawiki></mediawiki>";
        assert_eq!(extract_text_tags(xml).trim(), "");
    }
}
