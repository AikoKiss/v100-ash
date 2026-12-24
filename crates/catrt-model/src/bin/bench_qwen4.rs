use catrt_model::weights::EOS_TOKEN_ID;
use catrt_model::Tp2Engine;
use std::time::Instant;

fn run_prompt(eng: &mut Tp2Engine, prompt: &[i32], n_gen: usize, trace: bool, label: &str) -> Result<Vec<i32>, String> {
    println!("=== {label} ({} tok): {:?} ===", prompt.len(), prompt);
    eng.reset()?;
    let t0 = Instant::now();
    let mut prev_ctx = [EOS_TOKEN_ID, EOS_TOKEN_ID];
    let mut pos = 0i32;
    let mut next_tok = 0i32;
    let mut i = 0usize;
    while i < prompt.len() {
        let end = (i + 8).min(prompt.len());
        let chunk = &prompt[i..end];
        let out = eng.forward_tokens_trace(chunk, pos, prev_ctx, trace && i == 0)?;
        next_tok = *out.last().unwrap();
        let len = chunk.len();
        if len >= 2 {
            prev_ctx = [chunk[len - 2], chunk[len - 1]];
        } else {
            prev_ctx = [prev_ctx[1], chunk[0]];
        }
        pos += len as i32;
        i = end;
    }
    let ttft_ms = t0.elapsed().as_secs_f32() * 1000.0;
    println!("TTFT (unoptimized chunk-8): {:.2} ms | first_tok={next_tok}", ttft_ms);

    let mut out_toks = vec![next_tok];
    let td = Instant::now();
    for _ in 0..(n_gen - 1) {
        let out = eng.forward_tokens(&[next_tok], pos, prev_ctx)?;
        prev_ctx = [prev_ctx[1], next_tok];
        next_tok = out[0];
        out_toks.push(next_tok);
        pos += 1;
    }
    let dec_ms = td.elapsed().as_secs_f32() * 1000.0;
    println!("Generated {n_gen} tok in {:.2} ms ({:.1} tok/s non-spec M=1 eager)", dec_ms, (n_gen as f32 - 1.0) * 1000.0 / dec_ms);
    if n_gen <= 64 {
        println!("  tokens: {:?}", out_toks);
    }
    Ok(out_toks)
}

fn check_match(ref_toks: &[i32], got_toks: &[i32], label: &str) {
    let mut m = 0usize;
    while m < ref_toks.len() && m < got_toks.len() && ref_toks[m] == got_toks[m] {
        m += 1;
    }
    if m == ref_toks.len() && got_toks.len() == ref_toks.len() {
        println!("  [{label}] EXACT MATCH {m}/{}!!", ref_toks.len());
    } else {
        println!(
            "  [{label}] MISMATCH at {m}/{}! ref={:?} got={:?}",
            ref_toks.len(),
            ref_toks.get(m),
            got_toks.get(m)
        );
    }
}

fn main() -> Result<(), String> {
    let model_dir = "/opt/serve/models/qwen4-35b-a3b-asi-v2-nvfp4-qat";
    let dflash_dir = "/opt/serve/models/qwen4-dflash2-asi-v2";
    let cubin = "/dev/shm/catrt-rs-cubin/catrt_kernels_sm70.cubin";
    let args: Vec<String> = std::env::args().skip(1).collect();
    let trace = args.iter().any(|a| a == "--trace");
    let do_profile = args.iter().any(|a| a == "--profile");
    let do_prompt2 = args.iter().any(|a| a == "--prompt2");
    let do_spec_sweep = args.iter().any(|a| a == "--spec-sweep");
    let trace_draft = args.iter().any(|a| a == "--trace-draft");
    let do_prof_df = args.iter().any(|a| a == "--profile-dflash");
    let do_non_causal = args.iter().any(|a| a == "--non-causal");
    let do_prefill = args.iter().any(|a| a == "--bench-prefill");
    let do_prof_prefill = args.iter().any(|a| a == "--profile-prefill");
    let do_prof_ttft = args.iter().any(|a| a == "--profile-ttft");
    let do_test_4c = args.iter().any(|a| a == "--test-4c");
    let num_blocks = if do_test_4c { 64 } else { 16 };
    let mut eng = Tp2Engine::load(model_dir, cubin, num_blocks)?;
    let is_causal = if do_non_causal { 0i32 } else { 1i32 };

    let p1 = vec![760, 6511, 314, 9338, 369];
    let p2 = vec![7734, 264, 12654, 709, 310, 12204, 76938, 4947, 25];
    // Exact chat-formatted Fibonacci prompt from bench_ttft_full.py
    let p3_chat = vec![
        248045, 846, 198, 7734, 264, 12654, 709, 1510, 72758, 1393, 44646,
        13064, 279, 307, 7324, 76938, 1324, 5199, 7638, 13, 248046, 198,
        248045, 74455, 198,
    ];


    if do_test_4c {
        eng.init_prefix_cache(32)?;
        eng.load_dflash("/opt/serve/models/qwen4-dflash2-asi-v2")?;
        eng.r0.ctx.bind()?;
        let (f0, _) = eng.r0.ctx.mem_info()?;
        eng.r1.ctx.bind()?;
        let (f1, _) = eng.r1.ctx.mem_info()?;
        println!("VRAM free (64 KV blocks + 32 prefix slots + DFlash2): GPU0={:.2} GiB GPU1={:.2} GiB", f0 as f64 / 1e9, f1 as f64 / 1e9);

        // 1. Prefix cache tests: 1500+64, 4096+64, 8192+64
        println!("\n=== Prefix Cache Tests (exact match + TTFT vs 1Cat-vLLM) ===");
        for (plen, vllm_ms) in [(1500usize, 244.4f32), (4096, 165.4), (8192, 177.8)] {
            let full: Vec<i32> = (0..(plen + 64)).map(|i| p3_chat[(i + plen) % p3_chat.len()]).collect();
            let prefix = &full[..plen];
            // Uncached baseline of full prompt
            eng.reset()?;
            let t0 = std::time::Instant::now();
            let (tok_ref, bt_ref, cl0, _) = eng.prefill_with_cache(0, &full, true, false)?;
            let uncached_ms = t0.elapsed().as_secs_f32() * 1000.0;
            eng.release_blocks(&bt_ref);
            // Warm cache with prefix ONLY (clear previous full entry so we test prefix hit cleanly!)
            eng.reset()?;
            let (_, bt_p, _, _) = eng.prefill_with_cache(0, prefix, false, false)?;
            eng.release_blocks(&bt_p);
            // Now cached hit on full prompt (DO NOT call reset() — use slot 1!)
            let t1 = std::time::Instant::now();
            let (tok_hit, bt_hit, cl_hit, _) = eng.prefill_with_cache(1, &full, true, false)?;
            let cached_ms = t1.elapsed().as_secs_f32() * 1000.0;
            eng.release_blocks(&bt_hit);
            let ok = if tok_ref == tok_hit && cl_hit == plen { "EXACT MATCH!!" } else { "MISMATCH!!" };
            println!(
                "  {plen}+64: uncached={uncached_ms:.2} ms (cl={cl0}) | cached={cached_ms:.2} ms (cl={cl_hit}, vLLM={vllm_ms:.1} ms, {:.2}x) | ref={tok_ref} hit={tok_hit} [{ok}]",
                vllm_ms / cached_ms.max(0.01)
            );
            assert_eq!(tok_ref, tok_hit, "prefix cache mismatch at {plen}+64");
        }

        // 2. Multi-seq batched decode (N=1, 4, 8): 64 tokens each, bit-exact vs single-seq!
        println!("\n=== Multi-Seq Batched Decode (N=1, 4, 8, 64 tok/seq) ===");
        let make_prompt = |id: usize| -> Vec<i32> {
            let mut v = p3_chat.clone();
            v[4] = 264 + (id as i32) * 3;
            v[8] = 72758 - (id as i32) * 7;
            v
        };
        let mut refs: Vec<Vec<i32>> = Vec::new();
        for id in 0..8 {
            eng.reset()?;
            let p = make_prompt(id);
            let mut bt = [-1i32; 32];
            eng.ensure_kv_block(&mut bt, 0)?;
            let (mut tok, mut pctx) = eng.prefill_tokens_slot(0, &p, 0, [248046, 248046], &bt, true, false)?;
            let mut seq = vec![tok];
            let mut pos = p.len() as i32;
            for _ in 1..64 {
                let it = catrt_model::BatchDecodeItem { slot: 0, token: tok, pos, prev_ctx: pctx, block_table: bt };
                let nx = eng.forward_batch_decode(&[it], false)?;
                pctx = [pctx[1], tok];
                tok = nx[0];
                seq.push(tok);
                pos += 1;
            }
            refs.push(seq);
        }
        for batch_n in [1usize, 4, 8] {
            eng.reset()?;
            let mut items = Vec::new();
            let mut gens: Vec<Vec<i32>> = vec![Vec::new(); batch_n];
            for id in 0..batch_n {
                let p = make_prompt(id);
                let mut bt = [-1i32; 32];
                eng.ensure_kv_block(&mut bt, 0)?;
                let (tok, pctx) = eng.prefill_tokens_slot(id, &p, 0, [248046, 248046], &bt, true, false)?;
                gens[id].push(tok);
                items.push(catrt_model::BatchDecodeItem { slot: id, token: tok, pos: p.len() as i32, prev_ctx: pctx, block_table: bt });
            }
            let mut step0 = eng.forward_batch_decode(&items, false)?;
            for id in 0..batch_n {
                gens[id].push(step0[id]);
                items[id].prev_ctx = [items[id].prev_ctx[1], items[id].token];
                items[id].token = step0[id];
                items[id].pos += 1;
            }
            let td = std::time::Instant::now();
            for _ in 2..64 {
                step0 = eng.forward_batch_decode(&items, false)?;
                for id in 0..batch_n {
                    gens[id].push(step0[id]);
                    items[id].prev_ctx = [items[id].prev_ctx[1], items[id].token];
                    items[id].token = step0[id];
                    items[id].pos += 1;
                }
            }
            let ms = td.elapsed().as_secs_f32() * 1000.0;
            let agg_tps = (batch_n * 62) as f32 * 1000.0 / ms;
            let mut exact = 0usize;
            for id in 0..batch_n {
                if gens[id] == refs[id] { exact += 1; }
                else {
                    let first_diff = gens[id].iter().zip(&refs[id]).position(|(a, b)| a != b);
                    println!("    MISMATCH seq {id} at {first_diff:?}: got {:?} vs ref {:?}", &gens[id][..8], &refs[id][..8]);
                }
            }
            println!("  N={batch_n}: {agg_tps:.1} tok/s ({:.2} ms/step) | bit-exact {exact}/{batch_n}", ms / 62.0);
        }

        // 3. Lossless Sampled DFlash2 (temp=1.0, top_p=0.95, seed=42, 256t)
        println!("\n=== Lossless Sampled DFlash2 (temp=1.0, top_p=0.95, seed=42, 256t, k=5) ===");
        let sp = catrt_model::SamplingParams { temperature: 1.0, top_p: 0.95, seed: Some(42), ..Default::default() };
        let (toks, st) = eng.generate_sampled_spec(&p3_chat, 256, 5, &sp)?;
        let uniq: std::collections::HashSet<i32> = toks.iter().copied().collect();
        println!(
            "  tok/s={:.1} (vLLM=192.7) | TTFT={:.2} ms | mean_al={:.3} | tgt={:.2} dft={:.2} cmt={:.2} ms | unique={}/{}",
            st.tok_per_s, st.ttft_ms, st.mean_al, st.avg_target_ms, st.avg_draft_ms, st.avg_commit_ms, uniq.len(), toks.len()
        );
        return Ok(());
    }

    if do_prof_ttft {
        // 1. Small-M eager vs CUDA graph (M=1, 8)
        for &m in &[1i32, 8] {
            let g_ms = eng.bench_graph_m(m, 20)?;
            println!("\n=== Small-M CUDA Graph M={m}: {:.3} ms ===", g_ms);
            eng.profile_phases_m(m, 5)?;
        }
        // 2. Prefill chunk profiles across full prompt-length spectrum (warmed once)
        let p_warm: Vec<i32> = (0..64).map(|i| p3_chat[i % p3_chat.len()]).collect();
        eng.reset()?;
        let _ = eng.prefill_tokens(&p_warm, 0, [EOS_TOKEN_ID, EOS_TOKEN_ID])?;
        for &(m_len, start_p) in &[
            (16usize, 0i32),
            (32, 0),
            (64, 0),
            (64, 4096),
            (64, 8192),
            (128, 0),
            (256, 0),
            (512, 0),
            (1024, 0),
            (2048, 0),
            (512, 7680),
        ] {
            let p: Vec<i32> = (0..m_len).map(|i| p3_chat[i % p3_chat.len()]).collect();
            eng.reset()?;
            eng.profile_prefill_chunk(&p, start_p)?;
        }
        return Ok(());
    }

    if do_prof_prefill {
        let p512: Vec<i32> = (0..512).map(|i| p3_chat[i % p3_chat.len()]).collect();
        eng.reset()?;
        eng.profile_prefill_chunk(&p512, 0)?;
        eng.reset()?;
        eng.profile_prefill_chunk(&p512, 3584)?;
        eng.reset()?;
        eng.profile_prefill_chunk(&p512, 7680)?;
        let p1024: Vec<i32> = (0..1024).map(|i| p3_chat[i % p3_chat.len()]).collect();
        eng.reset()?;
        eng.profile_prefill_chunk(&p1024, 0)?;
        let p2048: Vec<i32> = (0..2048).map(|i| p3_chat[i % p3_chat.len()]).collect();
        eng.reset()?;
        eng.profile_prefill_chunk(&p2048, 0)?;
        return Ok(());
    }

    if do_prefill {
        // 1. Parity: P3_CHAT_IDS (25 tok) prefill vs chunk-8 + 32 generated tokens
        let ref_p3 = run_prompt(&mut eng, &p3_chat, 32, false, "Ref_P3chat_chunk8")?;
        eng.reset()?;
        let t0 = Instant::now();
        let first = eng.prefill_tokens(&p3_chat, 0, [EOS_TOKEN_ID, EOS_TOKEN_ID])?;
        let ms25 = t0.elapsed().as_secs_f32() * 1000.0;
        let mut got_p3 = vec![first];
        let mut pos = p3_chat.len() as i32;
        let mut pctx = [p3_chat[p3_chat.len() - 2], p3_chat[p3_chat.len() - 1]];
        let mut nxt = first;
        for _ in 0..31 {
            let out = eng.forward_tokens(&[nxt], pos, pctx)?;
            pctx = [pctx[1], nxt];
            nxt = out[0];
            got_p3.push(nxt);
            pos += 1;
        }
        println!("P3chat prefill (25 tok): {:.2} ms | first_tok={first}", ms25);
        check_match(&ref_p3, &got_p3, "P3chat prefill vs chunk8 (32 tok)");

        // 2. Parity: 64-tok prompt
        let p64: Vec<i32> = (0..64).map(|i| p3_chat[i % p3_chat.len()]).collect();
        let ref64 = run_prompt(&mut eng, &p64, 8, false, "Ref_P64_chunk8")?;
        eng.reset()?;
        let f64 = eng.prefill_tokens(&p64, 0, [EOS_TOKEN_ID, EOS_TOKEN_ID])?;
        let mut got64 = vec![f64];
        let mut pos = 64i32;
        let mut pctx = [p64[62], p64[63]];
        let mut nxt = f64;
        for _ in 0..7 {
            let out = eng.forward_tokens(&[nxt], pos, pctx)?;
            pctx = [pctx[1], nxt];
            nxt = out[0];
            got64.push(nxt);
            pos += 1;
        }
        check_match(&ref64, &got64, "P64 prefill vs chunk8 (8 tok)");

        // 3. Uncached TTFT benchmark across T = 64..16384
        println!("\n=== Uncached Prefill TTFT Benchmark (pure-Rust SM70) ===");
        println!("{:<8} {:<12} {:<12}", "T", "TTFT_ms", "tok/s");
        for &t_len in &[64usize, 256, 512, 1024, 2048, 4096, 8192, 16384] {
            let prompt_t: Vec<i32> = (0..t_len).map(|i| p3_chat[i % p3_chat.len()]).collect();
            eng.reset()?;
            let tp = Instant::now();
            let ft = eng.prefill_tokens(&prompt_t, 0, [EOS_TOKEN_ID, EOS_TOKEN_ID])?;
            let ms = tp.elapsed().as_secs_f32() * 1000.0;
            println!("{:<8} {:<12.2} {:<12.1} (first={ft})", t_len, ms, (t_len as f32) * 1000.0 / ms);
        }

        // 4. 4050 -> 4200 sparse QSA boundary test
        println!("\n=== 4050 -> 4200 Sparse QSA Boundary Test ===");
        let p4050: Vec<i32> = (0..4050).map(|i| p3_chat[i % p3_chat.len()]).collect();
        eng.reset()?;
        let t_b = Instant::now();
        let mut nxt = eng.prefill_tokens(&p4050, 0, [EOS_TOKEN_ID, EOS_TOKEN_ID])?;
        let mut pos = 4050i32;
        let mut pctx = [p4050[4048], p4050[4049]];
        let mut btoks = vec![nxt];
        for _ in 0..150 {
            let out = eng.forward_tokens(&[nxt], pos, pctx)?;
            pctx = [pctx[1], nxt];
            nxt = out[0];
            btoks.push(nxt);
            pos += 1;
        }
        let b_ms = t_b.elapsed().as_secs_f32() * 1000.0;
        let n_uniq = {
            let mut s = btoks.clone();
            s.sort();
            s.dedup();
            s.len()
        };
        println!("4050->4200 OK in {:.1} ms | {} toks | unique={} | first16={:?} | last16={:?}", b_ms, btoks.len(), n_uniq, &btoks[..16], &btoks[btoks.len()-16..]);
        return Ok(());
    }

    if do_spec_sweep {
        eng.load_dflash(dflash_dir)?;
        let (f0, _) = eng.r0.ctx.mem_info()?;
        let (f1, _) = eng.r1.ctx.mem_info()?;
        println!("VRAM free after target + DFlash2: GPU0={:.2} GiB GPU1={:.2} GiB (is_causal={is_causal})", f0 as f64 / 1e9, f1 as f64 / 1e9);

        let ref1 = run_prompt(&mut eng, &p1, 32, false, "Ref_Prompt1")?;
        let ref2 = run_prompt(&mut eng, &p2, 128, false, "Ref_Prompt2_128t")?;

        println!("\n=== DFlash2 Speculative Sweep (is_causal={is_causal}) ===");
        println!("{:<4} {:<6} {:<10} {:<9} {:<8} {:<7} {:<8} {:<8} {:<8}", "k", "graph", "Prompt", "tok/s", "TTFTms", "AL", "tgt_ms", "dft_ms", "cmt_ms");
        let mut ref_p2_spec: Option<Vec<i32>> = None;
        for &k in &[4usize, 5, 6, 7] {
            let (g1g, s1g) = eng.generate_greedy_spec_trace(&p1, 32, k, true, is_causal, trace_draft && k == 4)?;
            println!("{:<4} {:<6} {:<10} {:<9.1} {:<8.2} {:<7.3} {:<8.2} {:<8.2} {:<8.2}", k, "yes", "P1(32)", s1g.tok_per_s, s1g.ttft_ms, s1g.mean_al, s1g.avg_target_ms, s1g.avg_draft_ms, s1g.avg_commit_ms);
            check_match(&ref1, &g1g, &format!("P1 k={k} graph"));

            let (g2g, s2g) = eng.generate_greedy_spec(&p2, 128, k, true, is_causal)?;
            println!("{:<4} {:<6} {:<10} {:<9.1} {:<8.2} {:<7.3} {:<8.2} {:<8.2} {:<8.2}", k, "yes", "P2(128)", s2g.tok_per_s, s2g.ttft_ms, s2g.mean_al, s2g.avg_target_ms, s2g.avg_draft_ms, s2g.avg_commit_ms);
            check_match(&ref2, &g2g, &format!("P2 k={k} vs M=1"));
            if let Some(ref prev_spec) = ref_p2_spec {
                check_match(prev_spec, &g2g, &format!("P2 k={k} vs k=4"));
            } else {
                ref_p2_spec = Some(g2g);
            }

            let (_g256, s256) = eng.generate_greedy_spec(&p2, 256, k, true, is_causal)?;
            println!("{:<4} {:<6} {:<10} {:<9.1} {:<8.2} {:<7.3} {:<8.2} {:<8.2} {:<8.2}", k, "yes", "P2(256)", s256.tok_per_s, s256.ttft_ms, s256.mean_al, s256.avg_target_ms, s256.avg_draft_ms, s256.avg_commit_ms);

            let (_g3, s3) = eng.generate_greedy_spec_trace(&p3_chat, 256, k, true, is_causal, trace_draft && k == 4)?;
            println!("{:<4} {:<6} {:<10} {:<9.1} {:<8.2} {:<7.3} {:<8.2} {:<8.2} {:<8.2}", k, "yes", "P3chat256", s3.tok_per_s, s3.ttft_ms, s3.mean_al, s3.avg_target_ms, s3.avg_draft_ms, s3.avg_commit_ms);
        }
        if do_prof_df {
            eng.profile_dflash_phases(4, 128, 10)?;
            eng.profile_dflash_phases(6, 128, 10)?;
        }
        return Ok(());
    }

    let prompt: Vec<i32> = args.iter().filter_map(|s| s.parse::<i32>().ok()).collect();
    let prompt = if prompt.is_empty() { p1 } else { prompt };

    run_prompt(&mut eng, &prompt, 32, trace, "Prompt1")?;
    if do_prompt2 {
        run_prompt(&mut eng, &p2, 64, false, "Prompt2_Fibonacci")?;
    }

    let g1 = eng.bench_graph_m(1, 20)?;
    let g5 = eng.bench_graph_m(5, 20)?;
    println!("CUDA-Graph FULL 40L Qwen4-35B-A3B TP=2 (target only):");
    println!("  M=1: {:.3} ms/step ({:.1} tok/s non-spec!)", g1, 1000.0 / g1);
    println!("  M=5: {:.3} ms/round (w/ AL=3.0 -> {:.1} tok/s; w/ AL=3.5 -> {:.1} tok/s!)", g5, 3000.0 / g5, 3500.0 / g5);

    if do_profile {
        eng.profile_phases_m(1, 10)?;
        eng.profile_phases_m(5, 10)?;
    }
    Ok(())
}
