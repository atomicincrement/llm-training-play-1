pub mod attention;
pub mod block;
pub mod config;
pub mod datapipeline;
pub mod embeddings;
pub mod ffn;
pub mod loss;
pub mod model;
pub mod optimizer;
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

    // ── Steps 9/10: Loss + manual backprop ───────────────────────────────────
    println!("\n=== Steps 9/10: Cross-Entropy Loss & Manual Backpropagation ===");

    let logits_ex = ndarray::Array2::from_shape_fn([4, cfg.vocab_size], |(i, j)| {
        (i as f32 * 0.1 + j as f32 * 0.01).sin()
    });
    let targets_ex: Vec<u32> = vec![1, 5, 12, 0];
    let (ce_loss, ce_grad) = loss::cross_entropy(&logits_ex, &targets_ex);
    println!("Cross-entropy loss (random logits): {ce_loss:.4}");
    println!("Grad shape: {:?}", ce_grad.shape());
    println!(
        "Expected ~ln({}) = {:.4}",
        cfg.vocab_size,
        (cfg.vocab_size as f32).ln()
    );

    // ── Step 11: AdamW optimizer ─────────────────────────────────────────────
    println!("\n=== Step 11: AdamW Optimizer ===");

    let lr_max = 3e-4_f32;
    let lr_min = 3e-5_f32;
    let warmup = 100usize;
    let total_steps = 1000usize;
    println!(
        "LR at step   0 (warmup start): {:.2e}",
        optimizer::cosine_lr(0, warmup, total_steps, lr_max, lr_min)
    );
    println!(
        "LR at step 100 (warmup end)  : {:.2e}",
        optimizer::cosine_lr(100, warmup, total_steps, lr_max, lr_min)
    );
    println!(
        "LR at step 550 (mid cosine)  : {:.2e}",
        optimizer::cosine_lr(550, warmup, total_steps, lr_max, lr_min)
    );
    println!(
        "LR at step 999 (end cosine)  : {:.2e}",
        optimizer::cosine_lr(999, warmup, total_steps, lr_max, lr_min)
    );

    // ── Step 12: Training loop (short demo on 1 MB slice) ────────────────────
    println!("\n=== Step 12: Training Loop (50-step demo) ===");

    // Use a tiny config so the demo runs quickly.
    let tiny_cfg = config::Config {
        vocab_size: cfg.vocab_size,
        d_model: 64,
        n_heads_q: 4,
        n_heads_kv: 2,
        d_head: 16,
        n_layers: 2,
        ffn_hidden: 128,
        max_seq_len: 32,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
    };
    let demo_seq_len = tiny_cfg.max_seq_len;
    let mut train_model = model::Model::new(&tiny_cfg, &mut rng);
    let mut adam = optimizer::AdamW::new(3e-4, 0.9, 0.95, 1e-8, 0.1);
    let max_grad_norm = 1.0_f32;
    let train_steps = 50usize;
    let warmup_steps = 10usize;
    let total_train_steps = train_steps;

    // Use the already-loaded demo tokens, capped at a manageable slice.
    let train_tokens: Vec<u32> = demo_tokens
        .iter()
        .copied()
        .take(demo_tokens.len().min(5000))
        .collect();
    let mut train_sampler =
        datapipeline::BatchSampler::new(&train_tokens, demo_seq_len, 1);

    let mut losses = Vec::with_capacity(train_steps);
    for step in 1..=train_steps {
        let Some((inp_batch, tgt_batch)) = train_sampler.next_batch() else {
            break;
        };
        let input_seq: Vec<u32> = inp_batch.row(0).to_vec();
        let target_seq: Vec<u32> = tgt_batch.row(0).to_vec();

        // Forward.
        train_model.zero_grad();
        let logits = train_model.forward(&input_seq);
        let (step_loss, grad_logits) = loss::cross_entropy(&logits, &target_seq);
        losses.push(step_loss);

        // Backward.
        train_model.backward(&grad_logits);

        // Gradient clipping.
        let gnorm = train_model.grad_l2_norm();
        if gnorm > max_grad_norm {
            train_model.scale_grads(max_grad_norm / gnorm);
        }

        // AdamW with cosine LR.
        let lr = optimizer::cosine_lr(step, warmup_steps, total_train_steps, 3e-4, 3e-5);
        adam.lr = lr;
        adam.increment_step();
        train_model.adamw_step(&mut adam);

        if step % 10 == 0 {
            let bpb = step_loss / std::f32::consts::LN_2;
            println!("  step {step:>3} | loss {step_loss:.4} | bpb {bpb:.4} | lr {lr:.2e} | gnorm {gnorm:.3}");
        }
    }
    let mean_loss: f32 = losses.iter().sum::<f32>() / losses.len() as f32;
    println!(
        "Mean loss over {train_steps} steps: {mean_loss:.4} ({:.4} bpb)",
        mean_loss / std::f32::consts::LN_2
    );
    println!("(Use Config::small() + full enwik8 dataset for real training.)");

    // ── Step 13: Inference / sampling ────────────────────────────────────────
    println!("\n=== Step 13: Inference / Nucleus Sampling ===");

    // Sample a short prompt from the demo tokens.
    let prompt_len = 8.min(train_tokens.len());
    let prompt_ids: Vec<u32> = train_tokens[..prompt_len].to_vec();
    let prompt_text = tok.decode(&prompt_ids);
    println!("Prompt : {prompt_text:?}");

    let generated = train_model.generate(&prompt_ids, 20, 0.8, 0.9, &mut rng);
    let generated_text = tok.decode(&generated);
    println!("Generated (t=0.8, top_p=0.9): {generated_text:?}");
    println!("(Model is untrained beyond 50 steps — output is random-ish.)");

    // ── Step 14: Evaluation — bits-per-byte on a held-out slice ──────────────
    println!("\n=== Step 14: Evaluation ===");

    // Held-out slice: last 200 tokens of the demo.
    let val_tokens: Vec<u32> = demo_tokens
        .iter()
        .copied()
        .skip(demo_tokens.len().saturating_sub(200))
        .collect();
    let eval_seq_len = demo_seq_len;
    let mut val_sampler = datapipeline::BatchSampler::new(&val_tokens, eval_seq_len, 1);

    let mut total_loss_eval = 0.0_f32;
    let mut n_batches = 0usize;
    while let Some((inp_batch, tgt_batch)) = val_sampler.next_batch() {
        let input_seq: Vec<u32> = inp_batch.row(0).to_vec();
        let target_seq: Vec<u32> = tgt_batch.row(0).to_vec();
        let logits = train_model.forward(&input_seq);
        let (step_loss, _) = loss::cross_entropy(&logits, &target_seq);
        total_loss_eval += step_loss;
        n_batches += 1;
    }
    if n_batches > 0 {
        let mean_eval = total_loss_eval / n_batches as f32;
        let perplexity = mean_eval.exp();
        let bpb = mean_eval / std::f32::consts::LN_2;
        println!("Val loss       : {mean_eval:.4}");
        println!("Perplexity     : {perplexity:.2}");
        println!("Bits-per-byte  : {bpb:.4}");
        println!("(Reference: well-trained models reach ~1.0 bpb on enwik8.)");
    } else {
        println!("(Not enough val tokens for evaluation at seq_len={eval_seq_len}.)");
    }
}
