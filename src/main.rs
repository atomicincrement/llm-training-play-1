pub mod attention;
pub mod block;
pub mod config;
pub mod datapipeline;
pub mod embeddings;
pub mod ffn;
pub mod model;
pub mod rmsnorm;
pub mod tokeniser;

fn main() {
    // ── Step 1: Qwen BPE tokeniser ───────────────────────────────────────────
    let tok = tokeniser::Tokeniser::from_file("data/qwen_tokenizer.json")
        .expect("run `wget … data/qwen_tokenizer.json` first — see plan.md step 1");

    println!("=== Step 1: Tokeniser ===");
    let text = "Hello from the LLM trainer!";
    let ids = tok.encode(text);
    println!("Text       : {text}");
    println!(
        "Token strs : {:?}",
        ids.iter()
            .map(|&id| tok.id_to_token(id).unwrap())
            .collect::<Vec<_>>()
    );
    println!("Decoded    : {}", tok.decode(&ids));
    println!("Vocab size : {}", tok.vocab_size());

    // ── Step 2: Data pipeline ────────────────────────────────────────────────
    println!("\n=== Step 2: Data Pipeline (1 MB demo slice) ===");

    let demo_bytes = std::fs::read("data/enwik8")
        .expect("run `wget http://mattmahoney.net/dc/enwik8.zip && unzip …` first");

    let demo_xml = &demo_bytes[..1_000_000.min(demo_bytes.len())];
    let wikitext = datapipeline::extract_text_tags(demo_xml);
    println!("1 MB of enwik8 XML → {} chars of wikitext", wikitext.len());

    let demo_tokens = tok.encode(&wikitext);
    println!("{} chars → {} tokens", wikitext.len(), demo_tokens.len());

    let seq_len = 64;
    let batch_size = 4;
    let mut sampler = datapipeline::BatchSampler::new(&demo_tokens, seq_len, batch_size);
    println!(
        "BatchSampler: seq_len={seq_len}, batch_size={batch_size}, batches/epoch={}",
        sampler.batches_per_epoch()
    );
    let (inp, _tgt) = sampler.next_batch().unwrap();
    println!("First batch shapes: input={:?}", inp.shape());

    // ── Step 3: Embeddings ───────────────────────────────────────────────────
    println!("\n=== Step 3: Embeddings ===");

    let cfg = config::Config::small();
    println!(
        "Config: vocab={} d_model={} n_layers={} heads={}/{} ffn={}",
        cfg.vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads_q, cfg.n_heads_kv, cfg.ffn_hidden
    );

    let mut rng = rand::rng();
    let mut emb = embeddings::Embedding::new(&cfg, &mut rng);
    println!("Embedding params : {:.2}M", emb.num_params() as f32 / 1e6);
    println!("Weight init norm : {:.4}", emb.weight_norm());

    // Forward: embed the first row of the batch.
    let first_seq: Vec<u32> = inp.row(0).to_vec();
    let embedded = emb.forward(&first_seq);
    println!("forward({seq_len} tokens) → shape {:?}", embedded.shape());
    println!("embedded[0, ..4] = {:?}", &embedded.row(0).to_vec()[..4]);

    // Backward: pretend the upstream gradient is all-ones.
    emb.zero_grad();
    let grad_out = ndarray::Array2::ones([seq_len, cfg.d_model]);
    emb.backward(&first_seq, &grad_out);
    println!("grad norm after backward: {:.4}", emb.grad_norm());

    // ── Step 4: Attention ────────────────────────────────────────────────────
    println!("\n=== Step 4: Causal Self-Attention ===");

    let rope = attention::RopeTable::new(cfg.max_seq_len, cfg.d_head, cfg.rope_theta);
    let mut attn = attention::CausalSelfAttention::new(&cfg, &mut rng);
    println!("Attention params: {:.2}M", attn.num_params() as f32 / 1e6);

    // Forward: embed the first sequence, then apply attention.
    let embedded = emb.forward(&first_seq);
    let attn_out = attn.forward(&embedded, &rope);
    println!("forward({seq_len} tokens) → shape {:?}", attn_out.shape());
    println!("attn_out[0, ..4] = {:?}", &attn_out.row(0).to_vec()[..4]);

    // Backward: all-ones upstream gradient.
    attn.zero_grad();
    let grad_out = ndarray::Array2::<f32>::ones([seq_len, cfg.d_model]);
    let d_x = attn.backward(&grad_out, &rope);
    println!("d_x shape: {:?}", d_x.shape());
    println!(
        "w_q_grad norm: {:.4}",
        attn.w_q_grad.iter().map(|x| x * x).sum::<f32>().sqrt()
    );
}
