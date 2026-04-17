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

    // ── Step 12: Training loop ("If" by Rudyard Kipling) ─────────────────────
    println!("\n=== Step 12: Training Loop (5000 steps, no timeout) ===");

    // Use a tiny config so the demo runs quickly.
    let tiny_cfg = config::Config {
        vocab_size: cfg.vocab_size,
        d_model: 32,
        n_heads_q: 2,
        n_heads_kv: 1,
        d_head: 16,
        n_layers: 1,
        ffn_hidden: 64,
        max_seq_len: 16,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
    };
    let demo_seq_len = tiny_cfg.max_seq_len;
    let mut train_model = model::Model::new(&tiny_cfg, &mut rng);
    let mut adam = optimizer::AdamW::new(3e-4, 0.9, 0.95, 1e-8, 0.1);
    let max_grad_norm = 1.0_f32;
    let warmup_steps = 100usize;
    let total_train_steps = 5_0000usize;

    // "If" by Rudyard Kipling as training data.
    let if_poem = "\
If you can keep your head when all about you
    Are losing theirs and blaming it on you,
If you can trust yourself when all men doubt you,
    But make allowance for their doubting too;
If you can wait and not be tired by waiting,
    Or being lied about, don't deal in lies,
Or being hated, don't give way to hating,
    And yet don't look too good, nor talk too wise:

If you can dream—and not make dreams your master;
    If you can think—and not make thoughts your aim;
If you can meet with Triumph and Disaster
    And treat those two impostors just the same;
If you can bear to hear the truth you've spoken
    Twisted by knaves to make a trap for fools,
Or watch the things you gave your life to, broken,
    And stoop and build 'em up with worn-out tools:

If you can make one heap of all your winnings
    And risk it on one turn of pitch-and-toss,
And lose, and start again at your beginnings
    And never breathe a word about your loss;
If you can force your heart and nerve and sinew
    To serve your turn long after they are gone,
And so hold on when there is nothing in you
    Except the Will which says to them: 'Hold on!'

If you can talk with crowds and keep your virtue,
    Or walk with Kings—nor lose the common touch,
If neither foes nor loving friends can hurt you,
    If all men count with you, but none too much;
If you can fill the unforgiving minute
    With sixty seconds' worth of distance run,
Yours is the Earth and everything that's in it,
    And—which is more—you'll be a Man, my son!\
";
    let train_tokens: Vec<u32> = tok.encode(if_poem);
    println!("Poem tokenised to {} tokens", train_tokens.len());
    let mut train_sampler =
        datapipeline::BatchSampler::new(&train_tokens, demo_seq_len, 1);

    let mut losses = Vec::new();
    let loop_start = std::time::Instant::now();
    let mut step = 0usize;
    while step < total_train_steps {
        step += 1;
        let (inp_batch, tgt_batch) = match train_sampler.next_batch() {
            Some(b) => b,
            None => {
                train_sampler.reset();
                train_sampler.next_batch().expect("poem too short for seq_len")
            }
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

        if step % 100 == 0 {
            let bpb = step_loss / std::f32::consts::LN_2;
            let elapsed = loop_start.elapsed();
            let ms_per_step = elapsed.as_secs_f64() * 1000.0 / step as f64;
            let steps_left = total_train_steps.saturating_sub(step);
            let eta_secs = ms_per_step * steps_left as f64 / 1000.0;
            println!(
                "  step {step:>6} | loss {step_loss:.4} | bpb {bpb:.4} | lr {lr:.2e} | gnorm {gnorm:.3} | {ms_per_step:.1} ms/step | ETA {eta_secs:.0}s"
            );
        }
    }
    let total_elapsed = loop_start.elapsed();
    let ms_per_step = total_elapsed.as_secs_f64() * 1000.0 / step.max(1) as f64;
    let mean_loss: f32 = losses.iter().sum::<f32>() / losses.len().max(1) as f32;
    println!(
        "Mean loss over {step} steps: {mean_loss:.4} ({:.4} bpb)",
        mean_loss / std::f32::consts::LN_2
    );
    println!(
        "Timing: {:.2}s total | {ms_per_step:.1} ms/step | throughput {:.0} steps/min",
        total_elapsed.as_secs_f64(),
        60_000.0 / ms_per_step
    );
    println!("(Use Config::small() + full enwik8 dataset for real training.)");

    // ── Step 13: Inference / sampling ────────────────────────────────────────
    println!("\n=== Step 13: Inference / Nucleus Sampling ===");

    // Sample a short prompt from the poem tokens.
    let prompt_len = 8.min(train_tokens.len());
    let prompt_ids: Vec<u32> = train_tokens[..prompt_len].to_vec();
    let prompt_text = tok.decode(&prompt_ids);
    println!("Prompt : {prompt_text:?}");

    let generated = train_model.generate(&prompt_ids, 20, 0.8, 0.9, &mut rng);
    let generated_text = tok.decode(&generated);
    println!("Generated (t=0.8, top_p=0.9): {generated_text:?}");
    println!("(Model trained for {total_train_steps} steps on \"If\" by Rudyard Kipling.)");

    // ── Step 14: Evaluation — bits-per-byte on a held-out slice ──────────────
    println!("\n=== Step 14: Evaluation ===");

    // Held-out slice: last 200 tokens of the poem.
    let val_tokens: Vec<u32> = train_tokens
        .iter()
        .copied()
        .skip(train_tokens.len().saturating_sub(200))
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
