//! Dedicated GPU Engine Scheduler Thread:
//! - Single-stream fast path: CUDA-graphed DFlash2 `k=5` (greedy OR lossless GPU-filtered sampled!)
//!   with persistent `r1` worker thread (zero per-round OS thread spawn!)
//! - Multi-stream path: continuous batching up to `MAX_SEQS = 8` via CUDA-graphed
//!   `forward_batch_decode` / `forward_batch_decode_filtered` (<4 KB DtoH vs 3 MB!)
//! - Prefix caching: `4096`-block + COW partial-tail + LCP/1024 checkpoints + `dflash_kv` snapshots
//! - Exact `prompt_logprobs` for `/v1/completions` (prefix-cache accelerated!)

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use catrt_cuda::CudaGraphExec;
use catrt_model::dflash::DF_MASK_TOKEN_ID;
use catrt_model::engine::{BatchDecodeItem, RankState, MAX_SEQS};
use catrt_model::sampler::{
    exact_token_logprob, sample_from_gpu_cands, sample_from_tp2_logits, verify_dflash_sampled,
    verify_dflash_sampled_from_cands, FastRng, SampleOutcome, SamplingParams,
};
use catrt_model::weights::{EOS_TOKEN_ID, QSA_BLOCK_SIZE, VOCAB_LOCAL};
use catrt_model::Tp2Engine;
use tokio::sync::mpsc;

pub const IM_END_TOKEN_ID: i32 = 248046;
pub const ENDOFTEXT_TOKEN_ID: i32 = 248044;

#[derive(Default)]
pub struct SpecMetrics {
    pub accepted_tokens: AtomicU64,
    pub drafts: AtomicU64,
    pub draft_tokens: AtomicU64,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct TokenDelta {
    pub token: i32,
    pub logprob: f32,
    pub top_logprobs: Vec<(i32, f32)>,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub enum EngineEvent {
    Delta(TokenDelta),
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        prompt_logprobs: Option<Vec<Option<(i32, f32)>>>,
        error: Option<String>,
    },
}

pub struct GenRequest {
    pub prompt_tokens: Vec<i32>,
    pub prefix_hint: Option<usize>,
    pub max_tokens: usize,
    pub params: SamplingParams,
    pub ignore_eos: bool,
    pub stop_token_ids: Vec<i32>,
    pub prompt_logprobs: Option<usize>,
    pub tx: mpsc::UnboundedSender<EngineEvent>,
}

pub(crate) struct ActiveSeq {
    pub(crate) slot: usize,
    pub(crate) req: GenRequest,
    pub(crate) block_table: [i32; 32],
    pub(crate) pos: i32,
    pub(crate) prev_ctx: [i32; 2],
    pub(crate) pending_tok: i32,
    pub(crate) emitted: usize,
    pub(crate) token_counts: HashMap<i32, u32>,
    pub(crate) rng: FastRng,
    pub(crate) can_dflash: bool,
}

impl ActiveSeq {
    pub(crate) fn is_eos(&self, tok: i32) -> bool {
        if self.req.ignore_eos {
            return false;
        }
        tok == IM_END_TOKEN_ID
            || tok == ENDOFTEXT_TOKEN_ID
            || self.req.stop_token_ids.contains(&tok)
    }
}

struct SpecGraphs {
    k_steps: usize,
    m_ver: i32,
    v_arg0: CudaGraphExec,
    v_arg1: CudaGraphExec,
    v_log0: CudaGraphExec,
    v_log1: CudaGraphExec,
    vs_arg0: CudaGraphExec,
    vs_arg1: CudaGraphExec,
    vs_log0: CudaGraphExec,
    vs_log1: CudaGraphExec,
    d0_s0: CudaGraphExec,
    d1_s0: CudaGraphExec,
    d0_s1: CudaGraphExec,
    d1_s1: CudaGraphExec,
}

impl SpecGraphs {
    fn capture(eng: &mut Tp2Engine, k_steps: usize) -> Result<Self, String> {
        let m_ver = (k_steps + 1) as i32;
        let ple_ptr = eng.ple_uva.as_ref().unwrap().dev_ptr;
        let dummy = vec![IM_END_TOKEN_ID; m_ver as usize];
        let bt: [i32; 32] = core::array::from_fn(|i| i as i32);

        eng.reset()?;
        if let Some(df) = &eng.r0.dflash {
            eng.r0.ctx.bind()?;
            df.scratch.reset_slot(0, &eng.r0.stream)?;
            df.scratch.reset_slot(1, &eng.r0.stream)?;
            eng.r0.stream.sync()?;
        }
        if let Some(df) = &eng.r1.dflash {
            eng.r1.ctx.bind()?;
            df.scratch.reset_slot(0, &eng.r1.stream)?;
            df.scratch.reset_slot(1, &eng.r1.stream)?;
            eng.r1.stream.sync()?;
        }

        // Capture Draft for slot 0 and slot 1 starting from seq_counter = 0 -> d_seq_end
        let cap_draft_slot = |eng: &mut Tp2Engine, slot: usize| -> Result<(CudaGraphExec, CudaGraphExec, u32), String> {
            eng.reset_peer_flags()?;
            let r0 = &mut eng.r0;
            let r1 = &mut eng.r1;
            let (d0, d1) = std::thread::scope(|sc| {
                let h0 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r0.ctx.bind()?;
                    let df = r0.dflash.as_ref().ok_or("dflash not loaded")?;
                    df.scratch.q_pos0_dev.copy_from_host_async(&[0i32], &r0.stream)?;
                    r0.stream.sync()?;
                    r0.stream.begin_capture()?;
                    catrt_model::dflash::enqueue_propose_kv(
                        &r0.kernels, &r0.stream, df, df.scratch.kv_ptr_for_slot(slot),
                        r0.weights.embed_w.ptr, r0.weights.lm_head_w.ptr, r0.weights.vocab_start as i32,
                        r0.scratch.peer_recv_blk.ptr, r0.peer_recv_blk_ptr,
                        r0.scratch.peer_flag.ptr, r0.peer_flag_ptr,
                        &mut r0.seq_counter, 0, m_ver, k_steps as i32, 1,
                    )?;
                    r0.stream.end_capture()
                });
                let h1 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r1.ctx.bind()?;
                    let df = r1.dflash.as_ref().ok_or("dflash not loaded")?;
                    df.scratch.q_pos0_dev.copy_from_host_async(&[0i32], &r1.stream)?;
                    r1.stream.sync()?;
                    r1.stream.begin_capture()?;
                    catrt_model::dflash::enqueue_propose_kv(
                        &r1.kernels, &r1.stream, df, df.scratch.kv_ptr_for_slot(slot),
                        r1.weights.embed_w.ptr, r1.weights.lm_head_w.ptr, r1.weights.vocab_start as i32,
                        r1.scratch.peer_recv_blk.ptr, r1.peer_recv_blk_ptr,
                        r1.scratch.peer_flag.ptr, r1.peer_flag_ptr,
                        &mut r1.seq_counter, 0, m_ver, k_steps as i32, 1,
                    )?;
                    r1.stream.end_capture()
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            let (d0, d1) = (d0?, d1?);
            assert_eq!(eng.r0.seq_counter, eng.r1.seq_counter, "Draft seq_counter mismatch between TP ranks");
            Ok((d0, d1, eng.r0.seq_counter))
        };

        let (d0_s0, d1_s0, d_seq_end) = cap_draft_slot(eng, 0)?;
        let (d0_s1, d1_s1, d_seq_end_s1) = cap_draft_slot(eng, 1)?;
        assert_eq!(d_seq_end, d_seq_end_s1, "Draft seq_counter mismatch across slots");

        // Capture Verify graphs (slot-aware via seq_slots, both dense & sparse!) starting from d_seq_end
        // so Draft -> Verify runs ZERO-SYNC with no peer_flag reset!
        let cap_verify_seq = |eng: &mut Tp2Engine, use_sparse: bool, compute_logits: bool| -> Result<(CudaGraphExec, CudaGraphExec), String> {
            eng.reset_peer_flags()?;
            eng.r0.seq_counter = d_seq_end;
            eng.r1.seq_counter = d_seq_end;
            if compute_logits {
                let inv_t = [1.0f32; 8];
                let del = [12.0f32; 8];
                eng.r0.ctx.bind()?;
                eng.r0.scratch.lm_row_inv_temp.copy_from_host_async(&inv_t, &eng.r0.stream)?;
                eng.r0.scratch.lm_row_delta.copy_from_host_async(&del, &eng.r0.stream)?;
                eng.r0.stream.sync()?;
                eng.r1.ctx.bind()?;
                eng.r1.scratch.lm_row_inv_temp.copy_from_host_async(&inv_t, &eng.r1.stream)?;
                eng.r1.scratch.lm_row_delta.copy_from_host_async(&del, &eng.r1.stream)?;
                eng.r1.stream.sync()?;
            }
            upload_slot_bt(&eng.r0, 0, &dummy, 0, [EOS_TOKEN_ID, EOS_TOKEN_ID], &bt)?;
            eng.r0.stream.sync()?;
            upload_slot_bt(&eng.r1, 0, &dummy, 0, [EOS_TOKEN_ID, EOS_TOKEN_ID], &bt)?;
            eng.r1.stream.sync()?;
            let r0 = &mut eng.r0;
            let r1 = &mut eng.r1;
            let (g0, g1) = std::thread::scope(|sc| {
                let h0 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r0.ctx.bind()?;
                    r0.stream.begin_capture()?;
                    r0.enqueue_forward_m8_batch(ple_ptr, 1, m_ver, false, true, true, true, use_sparse, compute_logits)?;
                    r0.stream.end_capture()
                });
                let h1 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r1.ctx.bind()?;
                    r1.stream.begin_capture()?;
                    r1.enqueue_forward_m8_batch(ple_ptr, 1, m_ver, false, true, true, true, use_sparse, compute_logits)?;
                    r1.stream.end_capture()
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            Ok((g0?, g1?))
        };
        let (v_arg0, v_arg1) = cap_verify_seq(eng, false, false)?;
        let (v_log0, v_log1) = cap_verify_seq(eng, false, true)?;
        let (vs_arg0, vs_arg1) = cap_verify_seq(eng, true, false)?;
        let (vs_log0, vs_log1) = cap_verify_seq(eng, true, true)?;
        eng.reset()?;
        if let Some(df) = &eng.r0.dflash {
            eng.r0.ctx.bind()?;
            df.scratch.reset_slot(0, &eng.r0.stream)?;
            df.scratch.reset_slot(1, &eng.r0.stream)?;
            eng.r0.stream.sync()?;
        }
        if let Some(df) = &eng.r1.dflash {
            eng.r1.ctx.bind()?;
            df.scratch.reset_slot(0, &eng.r1.stream)?;
            df.scratch.reset_slot(1, &eng.r1.stream)?;
            eng.r1.stream.sync()?;
        }
        Ok(Self {
            k_steps, m_ver,
            v_arg0, v_arg1, v_log0, v_log1,
            vs_arg0, vs_arg1, vs_log0, vs_log1,
            d0_s0, d1_s0, d0_s1, d1_s1,
        })
    }
}

/// Zero-allocation async metadata upload for single-sequence `slot` (`tokens.len() <= 8`).
fn upload_slot_bt(
    r: &RankState,
    slot: usize,
    tokens: &[i32],
    start_pos: i32,
    prev_ctx: [i32; 2],
    bt: &[i32; 32],
) -> Result<(), String> {
    let m = tokens.len();
    debug_assert!(m <= 8);
    let mut pos_arr = [0i32; 8];
    let mut slots = [0i64; 8];
    let mut cslots = [0i64; 8];
    let q2s = [slot as i32; 8];
    let sslots = [slot as i32];
    let mut ng_arr = [0i32; 8];
    for i in 0..m {
        let p = start_pos + (i as i32);
        pos_arr[i] = p;
        let bidx = (p as usize) / QSA_BLOCK_SIZE;
        let boff = (p as usize) % QSA_BLOCK_SIZE;
        slots[i] = (bt[bidx] as i64) * (QSA_BLOCK_SIZE as i64) + (boff as i64);
        cslots[i] = if (p & 3) == 3 {
            (bt[bidx] as i64) * ((QSA_BLOCK_SIZE / 4) as i64) + ((boff >> 2) as i64)
        } else {
            -1
        };
        ng_arr[i] = (p + 1) >> 2;
    }
    let qsl = [0i32, m as i32];
    let d = catrt_cuda::driver()?;
    r.ctx.bind()?;
    r.scratch.peer_flag.zero_async(&r.stream)?;
    r.scratch.tok_ids.copy_from_host_async(tokens, &r.stream)?;
    r.scratch.positions.copy_from_host_async(&pos_arr[..m], &r.stream)?;
    r.scratch.slot_map.copy_from_host_async(&slots[..m], &r.stream)?;
    r.scratch.comp_slot_map.copy_from_host_async(&cslots[..m], &r.stream)?;
    r.scratch.q_to_seq.copy_from_host_async(&q2s[..m], &r.stream)?;
    r.scratch.seq_slots.copy_from_host_async(&sslots, &r.stream)?;
    r.scratch.qsl.copy_from_host_async(&qsl, &r.stream)?;
    r.scratch.ngram_ctx.copy_from_host_async(&prev_ctx, &r.stream)?;
    r.scratch.qsa_num_groups.copy_from_host_async(&ng_arr[..m], &r.stream)?;
    unsafe {
        catrt_cuda::check(
            (d.cuMemcpyHtoDAsync_v2)(
                r.scratch.qsa_block_table.ptr + (slot * 32 * 4) as u64,
                bt.as_ptr() as *const c_void,
                32 * 4,
                r.stream.raw,
            ),
            "upload bt slot",
        )?;
    }
    Ok(())
}

#[inline]
/// Zero-sync dynamic metadata upload for slot 0 during DFlash2 loop.
/// Static `q_to_seq`, `qsl`, `qsa_block_table`, and `lm_row_*` are uploaded once on session entry!
fn upload_slot0_dynamic(
    r: &RankState,
    tokens: &[i32],
    start_pos: i32,
    prev_ctx: [i32; 2],
    bt: &[i32; 32],
) -> Result<(), String> {
    let m = tokens.len();
    debug_assert!(m <= 8);
    let mut pos_arr = [0i32; 8];
    let mut slots = [0i64; 8];
    let mut cslots = [0i64; 8];
    let mut ng_arr = [0i32; 8];
    for i in 0..m {
        let p = start_pos + (i as i32);
        pos_arr[i] = p;
        let bidx = (p as usize) / QSA_BLOCK_SIZE;
        let boff = (p as usize) % QSA_BLOCK_SIZE;
        slots[i] = (bt[bidx] as i64) * (QSA_BLOCK_SIZE as i64) + (boff as i64);
        cslots[i] = if (p & 3) == 3 {
            (bt[bidx] as i64) * ((QSA_BLOCK_SIZE / 4) as i64) + ((boff >> 2) as i64)
        } else {
            -1
        };
        ng_arr[i] = (p + 1) >> 2;
    }
    r.scratch.tok_ids.copy_from_host_async(tokens, &r.stream)?;
    r.scratch.positions.copy_from_host_async(&pos_arr[..m], &r.stream)?;
    r.scratch.slot_map.copy_from_host_async(&slots[..m], &r.stream)?;
    r.scratch.comp_slot_map.copy_from_host_async(&cslots[..m], &r.stream)?;
    r.scratch.ngram_ctx.copy_from_host_async(&prev_ctx, &r.stream)?;
    r.scratch.qsa_num_groups.copy_from_host_async(&ng_arr[..m], &r.stream)?;
    Ok(())
}

fn filter_delta_for_temp(temp: f32) -> f32 {
    (12.0 * temp).clamp(0.5, 24.0)
}

fn finish_seq(eng: &mut Tp2Engine, seq: ActiveSeq, reason: &str) {
    eng.release_blocks(&seq.block_table);
    let _ = seq.req.tx.send(EngineEvent::Done {
        finish_reason: reason.to_string(),
        prompt_tokens: seq.req.prompt_tokens.len(),
        completion_tokens: seq.emitted,
        prompt_logprobs: None,
        error: None,
    });
}

fn handle_prompt_logprobs_req(eng: &mut Tp2Engine, req: GenRequest) {
    let tokens = &req.prompt_tokens;
    let pt_len = tokens.len();
    if pt_len < 2 {
        let _ = req.tx.send(EngineEvent::Done {
            finish_reason: "length".to_string(),
            prompt_tokens: pt_len,
            completion_tokens: 0,
            prompt_logprobs: Some(vec![None; pt_len]),
            error: None,
        });
        return;
    }

    let cached_hint = eng
        .prefix_cache
        .as_mut()
        .and_then(|pc| pc.lookup_longest(&tokens[..pt_len]))
        .map(|e| e.prefix_len)
        .unwrap_or(0);
    let score_end = pt_len;
    let split = if cached_hint > 0 && pt_len.saturating_sub(cached_hint) <= 128 {
        cached_hint.max(1).min(pt_len - 1)
    } else {
        pt_len.saturating_sub(64).max(1)
    };
    let score_start = split - 1;

    let mut bt = [-1i32; 32];
    let res = (|| -> Result<(Vec<Option<(i32, f32)>>, i32), String> {
        let mut token_counts = HashMap::new();
        if req.params.has_penalties() {
            for &t in tokens { *token_counts.entry(t).or_insert(0) += 1; }
        }
        let mut rng = FastRng::from_opt(req.params.seed);
        let mut prev_ctx = if score_start > 0 {
            let (_, cached_bt, _, pctx) = eng.prefill_with_cache(0, &tokens[..score_start], false, false)?;
            bt = cached_bt;
            pctx
        } else {
            eng.reset_slot(0)?;
            eng.ensure_kv_block(&mut bt, 0)?;
            [EOS_TOKEN_ID, EOS_TOKEN_ID]
        };

        let mut plp: Vec<Option<(i32, f32)>> = vec![None; pt_len];
        let mut last_tok = 0i32;
        let mut cur = score_start;
        while cur < score_end {
            if req.tx.is_closed() {
                return Err("client disconnected during prompt_logprobs".into());
            }
            let end = (cur + 8).min(score_end);
            let m = end - cur;
            for p in cur..end {
                eng.ensure_kv_block(&mut bt, p)?;
            }
            let chunk = &tokens[cur..end];
            let is_sparse = (end - 1) >= 3968;
            let ple_ptr = eng.ple_uva.as_ref().unwrap().dev_ptr;
            eng.r0.seq_counter = 0;
            eng.r1.seq_counter = 0;
            let r0 = &mut eng.r0;
            let r1 = &mut eng.r1;
            let bar = Arc::new(Barrier::new(2));
            let b0 = bar.clone();
            let bt_ref = &bt;
            let (e0, e1) = std::thread::scope(|sc| {
                let h0 = sc.spawn(move || -> Result<(), String> {
                    upload_slot_bt(r0, 0, chunk, cur as i32, prev_ctx, bt_ref)?;
                    r0.stream.sync()?;
                    b0.wait();
                    r0.enqueue_forward_m8_batch(ple_ptr, 1, m as i32, false, false, false, true, is_sparse, true)?;
                    r0.stream.sync()
                });
                let h1 = sc.spawn(move || -> Result<(), String> {
                    upload_slot_bt(r1, 0, chunk, cur as i32, prev_ctx, bt_ref)?;
                    r1.stream.sync()?;
                    bar.wait();
                    r1.enqueue_forward_m8_batch(ple_ptr, 1, m as i32, false, false, false, true, is_sparse, true)?;
                    r1.stream.sync()
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            e0?; e1?;
            eng.copy_logits_rows_parallel(m)?;

            let s0 = eng.r0.lm_logits_host.as_slice();
            let s1 = eng.r1.lm_logits_host.as_slice();
            for j in 0..m {
                let r0_row = &s0[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL];
                let r1_row = &s1[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL];
                let target_idx = cur + j + 1;
                if target_idx < pt_len {
                    let t_tok = tokens[target_idx];
                    let lp = exact_token_logprob(r0_row, r1_row, t_tok);
                    plp[target_idx] = Some((t_tok, lp));
                } else if req.max_tokens > 0 {
                    last_tok = sample_from_tp2_logits(r0_row, r1_row, &req.params, &token_counts, &mut rng).token;
                }
            }
            prev_ctx = if m >= 2 { [chunk[m - 2], chunk[m - 1]] } else { [prev_ctx[1], chunk[0]] };
            cur = end;
        }
        Ok((plp, last_tok))
    })();
    eng.release_blocks(&bt);

    match res {
        Ok((plp, first_tok)) => {
            let mut emitted = 0usize;
            if req.max_tokens > 0 {
                let _ = req.tx.send(EngineEvent::Delta(TokenDelta { token: first_tok, logprob: 0.0, top_logprobs: Vec::new() }));
                emitted = 1;
            }
            let _ = req.tx.send(EngineEvent::Done {
                finish_reason: "length".to_string(),
                prompt_tokens: pt_len,
                completion_tokens: emitted,
                prompt_logprobs: Some(plp),
                error: None,
            });
        }
        Err(e) => {
            let _ = req.tx.send(EngineEvent::Done {
                finish_reason: "stop".to_string(),
                prompt_tokens: pt_len,
                completion_tokens: 0,
                prompt_logprobs: None,
                error: Some(e),
            });
        }
    }
}

#[derive(Clone, Copy)]
enum SpecCmd {
    Draft { bonus: i32, pos: i32 },
    Verify { toks: [i32; 8], len: usize, pos: i32, prev_ctx: [i32; 2], compute_logits: bool },
    ReadFilter { n_rows: usize },
    ReadFullLogits { nb: usize },
    CommitPush { matched: usize, pos: i32, n_acc: usize },
    Stop,
}

fn run_dflash_session(
    eng: &mut Tp2Engine,
    sg: &SpecGraphs,
    seq: &mut ActiveSeq,
    rx: &mut mpsc::UnboundedReceiver<GenRequest>,
    pending: &mut VecDeque<GenRequest>,
    metrics: &SpecMetrics,
) -> Result<Option<&'static str>, String> {
    let slot = seq.slot;
    if slot >= 2 {
        return Ok(None);
    }
    let k_steps = sg.k_steps;
    let m_ver = sg.m_ver;
    let mut drafts_buf = [0i32; 8];
    let mut tgt_buf = [0i32; 8];
    let mut bt = seq.block_table;

    // Pre-check KV blocks for the first round before entering worker scope
    let max_pos_limit = 131072i32 - m_ver;
    if seq.pos >= max_pos_limit || seq.req.tx.is_closed() {
        return Ok(None);
    }
    for off in 0..m_ver as usize {
        eng.ensure_kv_block(&mut bt, (seq.pos as usize) + off)?;
    }
    seq.block_table = bt;
    let is_sparse_session = seq.pos >= 3968;

    // Zero peer_flag after prefill AND upload static slot metadata ONCE!
    eng.reset_peer_flags()?;
    let is_greedy_init = seq.req.params.is_greedy_fast();
    let can_gpu_filter_init = !is_greedy_init
        && !seq.req.params.has_penalties()
        && seq.req.params.logprobs.is_none()
        && seq.req.params.temperature > 0.0;
    let init_inv_t = if can_gpu_filter_init { 1.0 / seq.req.params.temperature.max(1e-6) } else { 1.0 };
    let init_del = if can_gpu_filter_init { filter_delta_for_temp(seq.req.params.temperature) } else { 12.0 };
    {
        let d = catrt_cuda::driver()?;
        let q2s = [slot as i32; 8];
        let sslots = [slot as i32];
        let qsl = [0i32, m_ver];
        let it_arr = [init_inv_t; 8];
        let dl_arr = [init_del; 8];
        for r in [&eng.r0, &eng.r1] {
            r.ctx.bind()?;
            r.scratch.q_to_seq.copy_from_host_async(&q2s[..m_ver as usize], &r.stream)?;
            r.scratch.seq_slots.copy_from_host_async(&sslots, &r.stream)?;
            r.scratch.qsl.copy_from_host_async(&qsl, &r.stream)?;
            unsafe {
                catrt_cuda::check(
                    (d.cuMemcpyHtoDAsync_v2)(
                        r.scratch.qsa_block_table.ptr + (slot * 32 * 4) as u64,
                        bt.as_ptr() as *const c_void,
                        32 * 4,
                        r.stream.raw,
                    ),
                    "upload static bt slot",
                )?;
            }
            if !is_greedy_init {
                r.scratch.lm_row_inv_temp.copy_from_host_async(&it_arr[..m_ver as usize], &r.stream)?;
                r.scratch.lm_row_delta.copy_from_host_async(&dl_arr[..m_ver as usize], &r.stream)?;
            }
            r.stream.sync()?;
        }
    }

    let r0 = &mut eng.r0;
    let r1 = &mut eng.r1;
    let (d0r, d1r) = if slot == 0 { (&sg.d0_s0, &sg.d1_s0) } else { (&sg.d0_s1, &sg.d1_s1) };
    let (va0r, va1r, vl0r, vl1r) = if is_sparse_session {
        (&sg.vs_arg0, &sg.vs_arg1, &sg.vs_log0, &sg.vs_log1)
    } else {
        (&sg.v_arg0, &sg.v_arg1, &sg.v_log0, &sg.v_log1)
    };

    let cmd = Mutex::new(SpecCmd::Stop);
    let r1_err: Mutex<Option<String>> = Mutex::new(None);
    let r1_filt_out: Mutex<([f32; 8], [u32; 8], Vec<Vec<(i32, f32)>>)> = Mutex::new(([0.0; 8], [0; 8], Vec::new()));
    let r1_logits_ref: Mutex<Vec<u16>> = Mutex::new(Vec::new());
    let b_start = Barrier::new(2);
    let b_done = Barrier::new(2);

    let cmd_ref = &cmd;
    let r1_err_ref = &r1_err;
    let r1_filt_ref = &r1_filt_out;
    let r1_log_ref = &r1_logits_ref;
    let bs_ref = &b_start;
    let bd_ref = &b_done;

    // Block table covers up through `(seq.pos + m_ver - 1) / QSA_BLOCK_SIZE` allocated above!
    let bt_const = seq.block_table;
    let last_alloc_bidx = ((seq.pos as usize) + (m_ver as usize).saturating_sub(1)) / QSA_BLOCK_SIZE;
    let bt_limit_pos = (last_alloc_bidx + 1) * QSA_BLOCK_SIZE;

    let session_res: Result<Option<&'static str>, String> = std::thread::scope(|sc| {
        let h1 = sc.spawn(move || {
            let bind_res = r1.ctx.bind();
            if let Err(e) = bind_res {
                *r1_err_ref.lock().unwrap() = Some(e);
            }
            let df1 = r1.dflash.as_ref().unwrap();
            let kv1 = df1.scratch.kv_ptr_for_slot(slot);
            loop {
                bs_ref.wait();
                let action = *cmd_ref.lock().unwrap();
                match action {
                    SpecCmd::Stop => break,
                    SpecCmd::Draft { bonus, pos } => {
                        let res = (|| -> Result<(), String> {
                            let mut q_toks = [DF_MASK_TOKEN_ID; 8];
                            q_toks[0] = bonus;
                            df1.scratch.q_tok_ids.copy_from_host_async(&q_toks[..m_ver as usize], &r1.stream)?;
                            df1.scratch.anchor_id.copy_from_host_async(&[bonus], &r1.stream)?;
                            df1.scratch.q_pos0_dev.copy_from_host_async(&[pos], &r1.stream)?;
                            d1r.launch(&r1.stream)?;
                            r1.stream.sync()
                        })();
                        if let Err(e) = res {
                            *r1_err_ref.lock().unwrap() = Some(e);
                        }
                        bd_ref.wait();
                    }
                    SpecCmd::Verify { toks, len, pos, prev_ctx, compute_logits } => {
                        let res = (|| -> Result<(), String> {
                            upload_slot0_dynamic(r1, &toks[..len], pos, prev_ctx, &bt_const)?;
                            let gr = if compute_logits { vl1r } else { va1r };
                            gr.launch(&r1.stream)?;
                            if compute_logits {
                                let d = catrt_cuda::driver()?;
                                unsafe {
                                    catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r1.lm_se_host.host_ptr as *mut c_void, r1.scratch.lm_loc_sumexp.ptr, len * 4, r1.stream.raw), "v1 se")?;
                                    catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r1.lm_cnt_host.host_ptr as *mut c_void, r1.scratch.lm_cand_counts.ptr, len * 4, r1.stream.raw), "v1 cnt")?;
                                }
                                r1.stream.sync()?;
                                let mut g = r1_filt_ref.lock().unwrap();
                                g.0[..len].copy_from_slice(&r1.lm_se_host.as_slice()[..len]);
                                g.1[..len].copy_from_slice(&r1.lm_cnt_host.as_slice()[..len]);
                                Ok(())
                            } else {
                                r1.stream.sync()
                            }
                        })();
                        if let Err(e) = res {
                            *r1_err_ref.lock().unwrap() = Some(e);
                        }
                        bd_ref.wait();
                    }
                    SpecCmd::ReadFilter { n_rows } => {
                        let res = (|| -> Result<(), String> {
                            let d = catrt_cuda::driver()?;
                            let cnt1 = r1_filt_ref.lock().unwrap().1;
                            let max_c = catrt_model::engine::LM_FILTER_MAX_CANDS;
                            for row in 0..n_rows {
                                let c = cnt1[row] as usize;
                                if c > 0 && c <= max_c {
                                    let off = (row * max_c * 4) as u64;
                                    unsafe {
                                        catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r1.lm_cids_host.host_ptr.add(row * max_c) as *mut c_void, r1.scratch.lm_cand_ids.ptr + off, c * 4, r1.stream.raw), "df cids1")?;
                                        catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r1.lm_cvals_host.host_ptr.add(row * max_c) as *mut c_void, r1.scratch.lm_cand_vals.ptr + off, c * 4, r1.stream.raw), "df cvals1")?;
                                    }
                                }
                            }
                            r1.stream.sync()?;
                            let mut rows = Vec::with_capacity(n_rows);
                            let ci = r1.lm_cids_host.as_slice();
                            let cv = r1.lm_cvals_host.as_slice();
                            for row in 0..n_rows {
                                let c = cnt1[row] as usize;
                                if c > 0 && c <= max_c {
                                    let base = row * max_c;
                                    let mut v = Vec::with_capacity(c);
                                    for j in 0..c { v.push((ci[base + j], cv[base + j])); }
                                    rows.push(v);
                                } else {
                                    rows.push(Vec::new());
                                }
                            }
                            r1_filt_ref.lock().unwrap().2 = rows;
                            Ok(())
                        })();
                        if let Err(e) = res {
                            *r1_err_ref.lock().unwrap() = Some(e);
                        }
                        bd_ref.wait();
                    }
                    SpecCmd::ReadFullLogits { nb } => {
                        let res = r1.scratch.lm_logits_f16.copy_to_host(&mut r1.lm_logits_host.as_mut_slice()[..nb]);
                        if let Err(e) = res {
                            *r1_err_ref.lock().unwrap() = Some(e);
                        } else {
                            let mut g = r1_log_ref.lock().unwrap();
                            g.resize(nb, 0);
                            g.copy_from_slice(&r1.lm_logits_host.as_slice()[..nb]);
                        }
                        bd_ref.wait();
                    }
                    SpecCmd::CommitPush { matched, pos, n_acc } => {
                        let res = (|| -> Result<(), String> {
                            let mut cpos = [0i32; 8];
                            for j in 0..n_acc { cpos[j] = pos + (j as i32); }
                            r1.scratch.peer_flag.zero_async(&r1.stream)?;
                            r1.commit_spec_state(slot, matched)?;
                            df1.scratch.ctx_pos.copy_from_host_async(&cpos[..n_acc], &r1.stream)?;
                            catrt_model::dflash::enqueue_push_context_kv(&r1.kernels, &r1.stream, df1, kv1, 0, 0, n_acc as i32)?;
                            r1.stream.sync()
                        })();
                        if let Err(e) = res {
                            *r1_err_ref.lock().unwrap() = Some(e);
                        }
                        bd_ref.wait();
                    }
                }
            }
        });

        let main_res: Result<Option<&'static str>, String> = (|| {
            r0.ctx.bind()?;
            let df0 = r0.dflash.as_ref().unwrap();
            let kv0 = df0.scratch.kv_ptr_for_slot(slot);
            let is_greedy = seq.req.params.is_greedy_fast();
            let has_pen = seq.req.params.has_penalties();
            let can_gpu_filter = !is_greedy
                && !has_pen
                && seq.req.params.logprobs.is_none()
                && seq.req.params.temperature > 0.0;
            let mut done_reason: Option<&'static str> = None;

            loop {
                // Check for newly arrived concurrent requests -> seamlessly switch to batch decode!
                while let Ok(new_req) = rx.try_recv() {
                    pending.push_back(new_req);
                }
                if !pending.is_empty()
                    || seq.req.tx.is_closed()
                    || seq.pos >= max_pos_limit
                    || ((seq.pos >= 3968) != is_sparse_session)
                {
                    break;
                }
                if (seq.pos as usize) + (m_ver as usize) > bt_limit_pos {
                    // Crossed 4096 boundary -> exit inner loop to allocate next KV block cleanly!
                    break;
                }

                let bonus_tok = seq.pending_tok;
                let pos = seq.pos;

                // 1. Draft (ZERO pre-launch sync, ZERO zero_async, fused draft_ids DtoHAsync!)
                let d_drv = catrt_cuda::driver()?;
                *cmd_ref.lock().unwrap() = SpecCmd::Draft { bonus: bonus_tok, pos };
                bs_ref.wait();
                let r0_d_res = (|| -> Result<(), String> {
                    let mut q_toks = [DF_MASK_TOKEN_ID; 8];
                    q_toks[0] = bonus_tok;
                    df0.scratch.q_tok_ids.copy_from_host_async(&q_toks[..m_ver as usize], &r0.stream)?;
                    df0.scratch.anchor_id.copy_from_host_async(&[bonus_tok], &r0.stream)?;
                    df0.scratch.q_pos0_dev.copy_from_host_async(&[pos], &r0.stream)?;
                    d0r.launch(&r0.stream)?;
                    unsafe {
                        catrt_cuda::check((d_drv.cuMemcpyDtoHAsync_v2)(drafts_buf.as_mut_ptr() as *mut c_void, df0.scratch.draft_ids.ptr, k_steps * 4, r0.stream.raw), "df drafts")?;
                    }
                    r0.stream.sync()
                })();
                bd_ref.wait();
                r0_d_res?;
                if let Some(e) = r1_err_ref.lock().unwrap().take() { return Err(e); }

                // 2. Verify (ZERO pre-launch sync, ZERO zero_async, fused output/filter-header DtoHAsync!)
                let mut vtoks = [0i32; 8];
                vtoks[0] = bonus_tok;
                vtoks[1..m_ver as usize].copy_from_slice(&drafts_buf[..k_steps]);
                let pctx = seq.prev_ctx;
                let n_rows = m_ver as usize;
                let mut gm0 = [0.0f32; 8];
                let mut se0 = [0.0f32; 8];
                let mut cnt0 = [0u32; 8];
                *cmd_ref.lock().unwrap() = SpecCmd::Verify {
                    toks: vtoks,
                    len: n_rows,
                    pos,
                    prev_ctx: pctx,
                    compute_logits: !is_greedy,
                };
                bs_ref.wait();
                let r0_v_res = (|| -> Result<(), String> {
                    upload_slot0_dynamic(r0, &vtoks[..n_rows], pos, pctx, &bt_const)?;
                    let gr0 = if is_greedy { va0r } else { vl0r };
                    gr0.launch(&r0.stream)?;
                    if is_greedy {
                        unsafe {
                            catrt_cuda::check((d_drv.cuMemcpyDtoHAsync_v2)(r0.out_tok_host.host_ptr as *mut c_void, r0.scratch.out_tok_ids.ptr, n_rows * 4, r0.stream.raw), "v0 tgt")?;
                        }
                    } else if can_gpu_filter {
                        unsafe {
                            catrt_cuda::check((d_drv.cuMemcpyDtoHAsync_v2)(r0.lm_gmax_host.host_ptr as *mut c_void, r0.scratch.lm_gmax.ptr, n_rows * 4, r0.stream.raw), "v0 gm")?;
                            catrt_cuda::check((d_drv.cuMemcpyDtoHAsync_v2)(r0.lm_se_host.host_ptr as *mut c_void, r0.scratch.lm_loc_sumexp.ptr, n_rows * 4, r0.stream.raw), "v0 se")?;
                            catrt_cuda::check((d_drv.cuMemcpyDtoHAsync_v2)(r0.lm_cnt_host.host_ptr as *mut c_void, r0.scratch.lm_cand_counts.ptr, n_rows * 4, r0.stream.raw), "v0 cnt")?;
                        }
                    }
                    r0.stream.sync()?;
                    if is_greedy {
                        tgt_buf[..n_rows].copy_from_slice(&r0.out_tok_host.as_slice()[..n_rows]);
                    } else if can_gpu_filter {
                        gm0[..n_rows].copy_from_slice(&r0.lm_gmax_host.as_slice()[..n_rows]);
                        se0[..n_rows].copy_from_slice(&r0.lm_se_host.as_slice()[..n_rows]);
                        cnt0[..n_rows].copy_from_slice(&r0.lm_cnt_host.as_slice()[..n_rows]);
                    }
                    Ok(())
                })();
                bd_ref.wait();
                r0_v_res?;
                if let Some(e) = r1_err_ref.lock().unwrap().take() { return Err(e); }

                let (matched, outcomes) = if is_greedy {
                    let mut m = 0usize;
                    let mut outs = Vec::with_capacity(n_rows);
                    while m < k_steps && tgt_buf[m] == drafts_buf[m] {
                        outs.push(SampleOutcome { token: drafts_buf[m], logprob: 0.0, top_logprobs: Vec::new() });
                        m += 1;
                    }
                    outs.push(SampleOutcome { token: tgt_buf[m], logprob: 0.0, top_logprobs: Vec::new() });
                    (m, outs)
                } else {
                    let fast_opt = if can_gpu_filter {
                        // Read compact GPU-filtered candidates in PARALLEL with pinned async DMA!
                        *cmd_ref.lock().unwrap() = SpecCmd::ReadFilter { n_rows };
                        bs_ref.wait();
                        let max_c = catrt_model::engine::LM_FILTER_MAX_CANDS;
                        let mut overflow0 = false;
                        let r0_rf_res = (|| -> Result<Vec<Vec<(i32, f32)>>, String> {
                            for row in 0..n_rows {
                                let c0 = cnt0[row] as usize;
                                if c0 > max_c {
                                    overflow0 = true;
                                } else if c0 > 0 {
                                    let off = (row * max_c * 4) as u64;
                                    unsafe {
                                        catrt_cuda::check((d_drv.cuMemcpyDtoHAsync_v2)(r0.lm_cids_host.host_ptr.add(row * max_c) as *mut c_void, r0.scratch.lm_cand_ids.ptr + off, c0 * 4, r0.stream.raw), "df cids0")?;
                                        catrt_cuda::check((d_drv.cuMemcpyDtoHAsync_v2)(r0.lm_cvals_host.host_ptr.add(row * max_c) as *mut c_void, r0.scratch.lm_cand_vals.ptr + off, c0 * 4, r0.stream.raw), "df cvals0")?;
                                    }
                                }
                            }
                            r0.stream.sync()?;
                            let mut rows0: Vec<Vec<(i32, f32)>> = Vec::with_capacity(n_rows);
                            let ci = r0.lm_cids_host.as_slice();
                            let cv = r0.lm_cvals_host.as_slice();
                            for row in 0..n_rows {
                                let c0 = cnt0[row] as usize;
                                if c0 > 0 && c0 <= max_c {
                                    let base = row * max_c;
                                    let mut v = Vec::with_capacity(c0);
                                    for j in 0..c0 { v.push((ci[base + j], cv[base + j])); }
                                    rows0.push(v);
                                } else {
                                    rows0.push(Vec::new());
                                }
                            }
                            Ok(rows0)
                        })();
                        bd_ref.wait();
                        let rows0 = r0_rf_res?;
                        if let Some(e) = r1_err_ref.lock().unwrap().take() { return Err(e); }
                        let (se1, cnt1, rows1) = {
                            let mut g = r1_filt_ref.lock().unwrap();
                            (g.0, g.1, std::mem::take(&mut g.2))
                        };
                        let overflow = overflow0 || (0..n_rows).any(|row| (cnt1[row] as usize) > max_c);
                        if !overflow {
                            let mut cands_all: Vec<Vec<(i32, f32)>> = Vec::with_capacity(n_rows);
                            let mut z_tot: Vec<f64> = Vec::with_capacity(n_rows);
                            for row in 0..n_rows {
                                let mut mrg = Vec::with_capacity(rows0[row].len() + rows1[row].len());
                                mrg.extend_from_slice(&rows0[row]);
                                mrg.extend_from_slice(&rows1[row]);
                                cands_all.push(mrg);
                                z_tot.push((se0[row] as f64) + (se1[row] as f64));
                            }
                            verify_dflash_sampled_from_cands(&drafts_buf[..k_steps], &gm0[..n_rows], &z_tot, &cands_all, &seq.req.params, &mut seq.rng)
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    if let Some(res_fast) = fast_opt {
                        res_fast
                    } else {
                        // Exact full-row fallback (parallel on r0 & persistent h1!)
                        let nb = (m_ver as usize) * VOCAB_LOCAL;
                        *cmd_ref.lock().unwrap() = SpecCmd::ReadFullLogits { nb };
                        bs_ref.wait();
                        let r0_fl_res = r0.scratch.lm_logits_f16.copy_to_host(&mut r0.lm_logits_host.as_mut_slice()[..nb]);
                        bd_ref.wait();
                        r0_fl_res?;
                        if let Some(e) = r1_err_ref.lock().unwrap().take() { return Err(e); }
                        let s0 = r0.lm_logits_host.as_slice();
                        let s1_guard = r1_log_ref.lock().unwrap();
                        let s1 = s1_guard.as_slice();
                        let rows0: Vec<&[u16]> = (0..m_ver as usize).map(|j| &s0[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL]).collect();
                        let rows1: Vec<&[u16]> = (0..m_ver as usize).map(|j| &s1[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL]).collect();
                        verify_dflash_sampled(&drafts_buf[..k_steps], &rows0, &rows1, &seq.req.params, &seq.token_counts, &mut seq.rng)
                    }
                };

                // 3. Enqueue Commit + push_context on both GPUs asynchronously while CPU emits SSE deltas!
                let n_acc = matched + 1;
                *cmd_ref.lock().unwrap() = SpecCmd::CommitPush { matched, pos, n_acc };
                bs_ref.wait();
                let r0_enq_res = (|| -> Result<(), String> {
                    let mut cpos = [0i32; 8];
                    for j in 0..n_acc { cpos[j] = pos + (j as i32); }
                    r0.scratch.peer_flag.zero_async(&r0.stream)?;
                    r0.commit_spec_state(slot, matched)?;
                    df0.scratch.ctx_pos.copy_from_host_async(&cpos[..n_acc], &r0.stream)?;
                    catrt_model::dflash::enqueue_push_context_kv(&r0.kernels, &r0.stream, df0, kv0, 0, 0, n_acc as i32)
                })();

                metrics.accepted_tokens.fetch_add(matched as u64, Ordering::Relaxed);
                metrics.drafts.fetch_add(1, Ordering::Relaxed);
                metrics.draft_tokens.fetch_add(k_steps as u64, Ordering::Relaxed);

                let prev_last = if matched >= 1 { drafts_buf[matched - 1] } else { bonus_tok };
                let prev_prev = if matched >= 2 {
                    drafts_buf[matched - 2]
                } else if matched == 1 {
                    bonus_tok
                } else {
                    seq.prev_ctx[1]
                };
                seq.prev_ctx = [prev_prev, prev_last];
                seq.pos += n_acc as i32;

                for oc in &outcomes {
                    if seq.is_eos(oc.token) {
                        done_reason = Some("stop");
                        break;
                    }
                    let _ = seq.req.tx.send(EngineEvent::Delta(TokenDelta {
                        token: oc.token,
                        logprob: oc.logprob,
                        top_logprobs: oc.top_logprobs.clone(),
                    }));
                    if has_pen {
                        *seq.token_counts.entry(oc.token).or_insert(0) += 1;
                    }
                    seq.emitted += 1;
                    if seq.emitted >= seq.req.max_tokens {
                        done_reason = Some("length");
                        break;
                    }
                }

                let r0_sync_res = if r0_enq_res.is_ok() { r0.stream.sync() } else { r0_enq_res };
                bd_ref.wait();
                r0_sync_res?;
                if let Some(e) = r1_err_ref.lock().unwrap().take() { return Err(e); }

                if done_reason.is_some() {
                    break;
                }
                seq.pending_tok = outcomes.last().unwrap().token;
            }
            Ok(done_reason)
        })();

        *cmd_ref.lock().unwrap() = SpecCmd::Stop;
        bs_ref.wait();
        let _ = h1.join();
        main_res
    });

    session_res
}


/// Persistent-worker continuous loop for homogeneous multi-seq decode batches (`N = 1..=8`).
/// Eliminates per-step `std::thread::scope` OS thread spawns (768 spawns saved per `cdecode` run!)
/// and uses true async pinned DMA for both greedy tokens and GPU-filtered sampled candidates.
fn run_batch_decode_session(
    eng: &mut Tp2Engine,
    active: &mut Vec<ActiveSeq>,
    rx: &mut mpsc::UnboundedReceiver<GenRequest>,
    pending: &mut VecDeque<GenRequest>,
    is_sparse: bool,
    any_logits: bool,
) -> Result<(), String> {
    let n = active.len();
    let key = (n, is_sparse, any_logits);
    if !eng.r0.batch_graphs.contains_key(&key) || !eng.r1.batch_graphs.contains_key(&key) {
        return Ok(());
    }
    let all_fast_filter = any_logits && active.iter().all(|s| {
        s.req.params.temperature > 0.0 && !s.req.params.has_penalties() && s.req.params.logprobs.is_none()
    });
    if any_logits && !all_fast_filter {
        return Ok(());
    }

    // Upload static slot mapping, qsl, block tables, and inv_temps/deltas ONCE!
    let mut q2s = [0i32; MAX_SEQS];
    let mut seq_slots = [0i32; MAX_SEQS];
    let mut qsl = [0i32; MAX_SEQS + 1];
    let mut inv_temps = [1.0f32; MAX_SEQS];
    let mut deltas = [12.0f32; MAX_SEQS];
    let bt_limits: Vec<usize> = active.iter().map(|s| (((s.pos as usize) / QSA_BLOCK_SIZE) + 1) * QSA_BLOCK_SIZE).collect();
    qsl[0] = 0;
    for (i, s) in active.iter().enumerate() {
        q2s[i] = s.slot as i32;
        seq_slots[i] = s.slot as i32;
        qsl[i + 1] = (i + 1) as i32;
        if any_logits {
            inv_temps[i] = 1.0 / s.req.params.temperature.max(1e-6);
            deltas[i] = filter_delta_for_temp(s.req.params.temperature);
        }
    }
    {
        let d = catrt_cuda::driver()?;
        for r in [&eng.r0, &eng.r1] {
            r.ctx.bind()?;
            r.scratch.q_to_seq.copy_from_host_async(&q2s[..n], &r.stream)?;
            r.scratch.seq_slots.copy_from_host_async(&seq_slots[..n], &r.stream)?;
            r.scratch.qsl.copy_from_host_async(&qsl[..=n], &r.stream)?;
            if any_logits {
                r.scratch.lm_row_inv_temp.copy_from_host_async(&inv_temps[..n], &r.stream)?;
                r.scratch.lm_row_delta.copy_from_host_async(&deltas[..n], &r.stream)?;
            }
            for s in active.iter() {
                unsafe {
                    catrt_cuda::check(
                        (d.cuMemcpyHtoDAsync_v2)(
                            r.scratch.qsa_block_table.ptr + (s.slot * 32 * 4) as u64,
                            s.block_table.as_ptr() as *const c_void,
                            32 * 4,
                            r.stream.raw,
                        ),
                        "batch static bt",
                    )?;
                }
            }
            r.scratch.peer_flag.zero_async(&r.stream)?;
            r.stream.sync()?;
        }
    }

    #[derive(Clone, Copy)]
    enum BatchCmd {
        Step {
            tok_ids: [i32; MAX_SEQS],
            positions: [i32; MAX_SEQS],
            ng_ctx: [i32; MAX_SEQS * 2],
            slot_map: [i64; MAX_SEQS],
            comp_slot_map: [i64; MAX_SEQS],
            ng_vec: [i32; MAX_SEQS],
        },
        Stop,
    }

    let cmd = Mutex::new(BatchCmd::Stop);
    let r1_err: Mutex<Option<String>> = Mutex::new(None);
    let r1_filt: Mutex<([f32; 8], [u32; 8], Vec<Vec<(i32, f32)>>)> = Mutex::new(([0.0; 8], [0; 8], Vec::new()));
    let b_start = Barrier::new(2);
    let b_done = Barrier::new(2);

    let r0 = &mut eng.r0;
    let r1 = &mut eng.r1;
    let cmd_ref = &cmd;
    let r1_err_ref = &r1_err;
    let r1_filt_ref = &r1_filt;
    let bs_ref = &b_start;
    let bd_ref = &b_done;

    let mut finished_out: Vec<(usize, &'static str)> = Vec::new();
    let mut fallback_rows: Vec<usize> = Vec::new();
    let res: Result<(), String> = std::thread::scope(|sc| {
        let h1 = sc.spawn(move || {
            if let Err(e) = r1.ctx.bind() { *r1_err_ref.lock().unwrap() = Some(e); }
            let g1 = r1.batch_graphs.get(&key).unwrap();
            loop {
                bs_ref.wait();
                let act = *cmd_ref.lock().unwrap();
                match act {
                    BatchCmd::Stop => break,
                    BatchCmd::Step { tok_ids, positions, ng_ctx, slot_map, comp_slot_map, ng_vec } => {
                        let er = (|| -> Result<(), String> {
                            let d = catrt_cuda::driver()?;
                            r1.scratch.tok_ids.copy_from_host_async(&tok_ids[..n], &r1.stream)?;
                            r1.scratch.positions.copy_from_host_async(&positions[..n], &r1.stream)?;
                            r1.scratch.slot_map.copy_from_host_async(&slot_map[..n], &r1.stream)?;
                            r1.scratch.comp_slot_map.copy_from_host_async(&comp_slot_map[..n], &r1.stream)?;
                            r1.scratch.ngram_ctx.copy_from_host_async(&ng_ctx[..n * 2], &r1.stream)?;
                            r1.scratch.qsa_num_groups.copy_from_host_async(&ng_vec[..n], &r1.stream)?;
                            g1.launch(&r1.stream)?;
                            if any_logits {
                                unsafe {
                                    catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r1.lm_se_host.host_ptr as *mut c_void, r1.scratch.lm_loc_sumexp.ptr, n * 4, r1.stream.raw), "b1 se")?;
                                    catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r1.lm_cnt_host.host_ptr as *mut c_void, r1.scratch.lm_cand_counts.ptr, n * 4, r1.stream.raw), "b1 cnt")?;
                                }
                            }
                            r1.scratch.peer_flag.zero_async(&r1.stream)?;
                            r1.stream.sync()?;
                            if any_logits {
                                let max_c = catrt_model::engine::LM_FILTER_MAX_CANDS;
                                let cnts = r1.lm_cnt_host.as_slice();
                                let mut any_c = false;
                                for row in 0..n {
                                    let c = cnts[row] as usize;
                                    if c > 0 && c <= max_c {
                                        any_c = true;
                                        let off = (row * max_c * 4) as u64;
                                        unsafe {
                                            catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r1.lm_cids_host.host_ptr.add(row * max_c) as *mut c_void, r1.scratch.lm_cand_ids.ptr + off, c * 4, r1.stream.raw), "b1 cids")?;
                                            catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r1.lm_cvals_host.host_ptr.add(row * max_c) as *mut c_void, r1.scratch.lm_cand_vals.ptr + off, c * 4, r1.stream.raw), "b1 cvals")?;
                                        }
                                    }
                                }
                                if any_c { r1.stream.sync()?; }
                                let mut g = r1_filt_ref.lock().unwrap();
                                g.0[..n].copy_from_slice(&r1.lm_se_host.as_slice()[..n]);
                                g.1[..n].copy_from_slice(&cnts[..n]);
                                let ci = r1.lm_cids_host.as_slice();
                                let cv = r1.lm_cvals_host.as_slice();
                                g.2.clear();
                                for row in 0..n {
                                    let c = g.1[row] as usize;
                                    if c > 0 && c <= max_c {
                                        let base = row * max_c;
                                        let mut v = Vec::with_capacity(c);
                                        for j in 0..c { v.push((ci[base + j], cv[base + j])); }
                                        g.2.push(v);
                                    } else {
                                        g.2.push(Vec::new());
                                    }
                                }
                            }
                            Ok(())
                        })();
                        if let Err(e) = er { *r1_err_ref.lock().unwrap() = Some(e); }
                        bd_ref.wait();
                    }
                }
            }
        });

        let main_r: Result<(), String> = (|| {
            r0.ctx.bind()?;
            let g0 = r0.batch_graphs.get(&key).unwrap();
            let d = catrt_cuda::driver()?;
            loop {
                while let Ok(nr) = rx.try_recv() {
                    pending.push_back(nr);
                }
                if !pending.is_empty() { break; }
                let mut need_break = false;
                for (i, s) in active.iter().enumerate() {
                    if s.req.tx.is_closed()
                        || (s.pos as usize) >= bt_limits[i]
                        || ((s.pos >= 3968) != is_sparse)
                    {
                        need_break = true;
                        break;
                    }
                }
                if need_break { break; }

                let mut tok_ids = [0i32; MAX_SEQS];
                let mut positions = [0i32; MAX_SEQS];
                let mut ng_ctx = [0i32; MAX_SEQS * 2];
                let mut slot_map = [0i64; MAX_SEQS];
                let mut comp_slot_map = [0i64; MAX_SEQS];
                let mut ng_vec = [0i32; MAX_SEQS];
                for (i, s) in active.iter().enumerate() {
                    tok_ids[i] = s.pending_tok;
                    positions[i] = s.pos;
                    ng_ctx[i * 2] = s.prev_ctx[0];
                    ng_ctx[i * 2 + 1] = s.prev_ctx[1];
                    let bidx = (s.pos as usize) / QSA_BLOCK_SIZE;
                    let boff = (s.pos as usize) % QSA_BLOCK_SIZE;
                    slot_map[i] = (s.block_table[bidx] as i64) * (QSA_BLOCK_SIZE as i64) + (boff as i64);
                    comp_slot_map[i] = if (s.pos & 3) == 3 {
                        (s.block_table[bidx] as i64) * ((QSA_BLOCK_SIZE / 4) as i64) + ((boff >> 2) as i64)
                    } else { -1 };
                    ng_vec[i] = (s.pos + 1) >> 2;
                }

                *cmd_ref.lock().unwrap() = BatchCmd::Step { tok_ids, positions, ng_ctx, slot_map, comp_slot_map, ng_vec };
                bs_ref.wait();
                let r0_step_res = (|| -> Result<(), String> {
                    r0.scratch.tok_ids.copy_from_host_async(&tok_ids[..n], &r0.stream)?;
                    r0.scratch.positions.copy_from_host_async(&positions[..n], &r0.stream)?;
                    r0.scratch.slot_map.copy_from_host_async(&slot_map[..n], &r0.stream)?;
                    r0.scratch.comp_slot_map.copy_from_host_async(&comp_slot_map[..n], &r0.stream)?;
                    r0.scratch.ngram_ctx.copy_from_host_async(&ng_ctx[..n * 2], &r0.stream)?;
                    r0.scratch.qsa_num_groups.copy_from_host_async(&ng_vec[..n], &r0.stream)?;
                    g0.launch(&r0.stream)?;
                    if any_logits {
                        unsafe {
                            catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.lm_gmax_host.host_ptr as *mut c_void, r0.scratch.lm_gmax.ptr, n * 4, r0.stream.raw), "b0 gm")?;
                            catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.lm_se_host.host_ptr as *mut c_void, r0.scratch.lm_loc_sumexp.ptr, n * 4, r0.stream.raw), "b0 se")?;
                            catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.lm_cnt_host.host_ptr as *mut c_void, r0.scratch.lm_cand_counts.ptr, n * 4, r0.stream.raw), "b0 cnt")?;
                        }
                    } else {
                        unsafe {
                            catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.out_tok_host.host_ptr as *mut c_void, r0.scratch.out_tok_ids.ptr, n * 4, r0.stream.raw), "b0 otok")?;
                        }
                    }
                    r0.scratch.peer_flag.zero_async(&r0.stream)?;
                    r0.stream.sync()?;
                    if any_logits {
                        let max_c = catrt_model::engine::LM_FILTER_MAX_CANDS;
                        let cnts = r0.lm_cnt_host.as_slice();
                        let mut any_c = false;
                        for row in 0..n {
                            let c = cnts[row] as usize;
                            if c > 0 && c <= max_c {
                                any_c = true;
                                let off = (row * max_c * 4) as u64;
                                unsafe {
                                    catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.lm_cids_host.host_ptr.add(row * max_c) as *mut c_void, r0.scratch.lm_cand_ids.ptr + off, c * 4, r0.stream.raw), "b0 cids")?;
                                    catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.lm_cvals_host.host_ptr.add(row * max_c) as *mut c_void, r0.scratch.lm_cand_vals.ptr + off, c * 4, r0.stream.raw), "b0 cvals")?;
                                }
                            }
                        }
                        if any_c { r0.stream.sync()?; }
                    }
                    Ok(())
                })();
                bd_ref.wait();
                r0_step_res?;
                if let Some(e) = r1_err_ref.lock().unwrap().take() { return Err(e); }

                if !any_logits {
                    let toks = r0.out_tok_host.as_slice();
                    for (i, seq) in active.iter_mut().enumerate() {
                        let tok = toks[i];
                        seq.prev_ctx = [seq.prev_ctx[1], seq.pending_tok];
                        seq.pos += 1;
                        if seq.is_eos(tok) {
                            finished_out.push((i, "stop"));
                            continue;
                        }
                        let _ = seq.req.tx.send(EngineEvent::Delta(TokenDelta { token: tok, logprob: 0.0, top_logprobs: Vec::new() }));
                        if seq.req.params.has_penalties() {
                            *seq.token_counts.entry(tok).or_insert(0) += 1;
                        }
                        seq.emitted += 1;
                        seq.pending_tok = tok;
                        if seq.emitted >= seq.req.max_tokens {
                            finished_out.push((i, "length"));
                        }
                    }
                    if !finished_out.is_empty() { break; }
                } else {
                    let mut gm0 = [0.0f32; 8];
                    let mut se0 = [0.0f32; 8];
                    let mut cnt0 = [0u32; 8];
                    gm0[..n].copy_from_slice(&r0.lm_gmax_host.as_slice()[..n]);
                    se0[..n].copy_from_slice(&r0.lm_se_host.as_slice()[..n]);
                    cnt0[..n].copy_from_slice(&r0.lm_cnt_host.as_slice()[..n]);

                    let max_c = catrt_model::engine::LM_FILTER_MAX_CANDS;

                    let (se1, cnt1, rows1) = {
                        let mut g = r1_filt_ref.lock().unwrap();
                        (g.0, g.1, std::mem::take(&mut g.2))
                    };
                    let ci0 = r0.lm_cids_host.as_slice();
                    let cv0 = r0.lm_cvals_host.as_slice();
                    fallback_rows.clear();
                    for (i, seq) in active.iter_mut().enumerate() {
                        let c0 = cnt0[i] as usize;
                        let c1 = cnt1[i] as usize;
                        if c0 > max_c || c1 > max_c {
                            fallback_rows.push(i);
                            continue;
                        }
                        let mut merged = Vec::with_capacity(c0 + c1);
                        let base = i * max_c;
                        for j in 0..c0 { merged.push((ci0[base + j], cv0[base + j])); }
                        merged.extend_from_slice(&rows1[i]);
                        let zt = (se0[i] as f64) + (se1[i] as f64);
                        if let Some(oc) = sample_from_gpu_cands(gm0[i], zt, &merged, &seq.req.params, &mut seq.rng) {
                            seq.prev_ctx = [seq.prev_ctx[1], seq.pending_tok];
                            seq.pos += 1;
                            let tok = oc.token;
                            if seq.is_eos(tok) {
                                finished_out.push((i, "stop"));
                                continue;
                            }
                            let _ = seq.req.tx.send(EngineEvent::Delta(TokenDelta { token: tok, logprob: oc.logprob, top_logprobs: oc.top_logprobs }));
                            if seq.req.params.has_penalties() {
                                *seq.token_counts.entry(tok).or_insert(0) += 1;
                            }
                            seq.emitted += 1;
                            seq.pending_tok = tok;
                            if seq.emitted >= seq.req.max_tokens {
                                finished_out.push((i, "length"));
                            }
                        } else {
                            fallback_rows.push(i);
                        }
                    }
                    if !fallback_rows.is_empty() || !finished_out.is_empty() {
                        break;
                    }
                }
            }
            Ok(())
        })();

        *cmd_ref.lock().unwrap() = BatchCmd::Stop;
        bs_ref.wait();
        let _ = h1.join();
        main_r
    });

    res?;
    for i in fallback_rows {
        eng.copy_single_logit_row(i)?;
        let s0 = eng.r0.lm_logits_host.as_slice();
        let s1 = eng.r1.lm_logits_host.as_slice();
        let seq = &mut active[i];
        let r0_row = &s0[i * VOCAB_LOCAL..(i + 1) * VOCAB_LOCAL];
        let r1_row = &s1[i * VOCAB_LOCAL..(i + 1) * VOCAB_LOCAL];
        let oc = sample_from_tp2_logits(r0_row, r1_row, &seq.req.params, &seq.token_counts, &mut seq.rng);
        seq.prev_ctx = [seq.prev_ctx[1], seq.pending_tok];
        seq.pos += 1;
        let tok = oc.token;
        if seq.is_eos(tok) {
            finished_out.push((i, "stop"));
            continue;
        }
        let _ = seq.req.tx.send(EngineEvent::Delta(TokenDelta { token: tok, logprob: oc.logprob, top_logprobs: oc.top_logprobs }));
        *seq.token_counts.entry(tok).or_insert(0) += 1;
        seq.emitted += 1;
        seq.pending_tok = tok;
        if seq.emitted >= seq.req.max_tokens {
            finished_out.push((i, "length"));
        }
    }
    finished_out.sort_unstable_by_key(|&(i, _)| std::cmp::Reverse(i));
    for (i, reason) in finished_out {
        let s = active.remove(i);
        finish_seq(eng, s, reason);
    }
    Ok(())
}

pub fn run_engine_loop(
    mut eng: Tp2Engine,
    spec_k: usize,
    mut rx: mpsc::UnboundedReceiver<GenRequest>,
    metrics: Arc<SpecMetrics>,
) {
    let spec_graphs = if spec_k > 0 && eng.r0.dflash.is_some() {
        match SpecGraphs::capture(&mut eng, spec_k) {
            Ok(sg) => {
                eprintln!("[scheduler] DFlash2 CUDA graphs captured (k={spec_k}, greedy + GPU-filtered sampled!)");
                Some(sg)
            }
            Err(e) => {
                eprintln!("[scheduler] WARNING: DFlash2 graph capture failed ({e}), running batch decode only");
                None
            }
        }
    } else {
        None
    };
    let spec_graphs2 = if spec_k > 0 && eng.r0.dflash.is_some() {
        match crate::dflash2_batch::SpecGraphs2::capture(&mut eng) {
            Ok(sg2) => {
                eprintln!("[scheduler] DFlash2 N=2 batched CUDA graphs captured (k=3, M=8!)");
                Some(sg2)
            }
            Err(e) => {
                eprintln!("[scheduler] WARNING: DFlash2 N=2 graph capture failed ({e}), N=2 uses batch decode");
                None
            }
        }
    } else {
        None
    };
    match eng.warmup_prefill_m8_graphs() {
        Ok(()) => eprintln!("[scheduler] Small-M prefill CUDA graphs pre-captured (m=1..=8, greedy+sampled!)"),
        Err(e) => eprintln!("[scheduler] WARNING: small-M prefill graph warmup failed ({e})"),
    }

    let mut active: Vec<ActiveSeq> = Vec::new();
    let mut pending: VecDeque<GenRequest> = VecDeque::new();

    loop {
        if active.is_empty() && pending.is_empty() {
            match rx.blocking_recv() {
                Some(req) => pending.push_back(req),
                None => break,
            }
        }
        while let Ok(req) = rx.try_recv() {
            pending.push_back(req);
        }

        // Admit pending requests into free slots
        while active.len() < MAX_SEQS && !pending.is_empty() {
            let req = pending.pop_front().unwrap();
            if req.tx.is_closed() {
                continue;
            }
            if req.prompt_logprobs.is_some() {
                if active.is_empty() {
                    handle_prompt_logprobs_req(&mut eng, req);
                    continue;
                } else {
                    pending.push_front(req);
                    break;
                }
            }
            let used: [bool; MAX_SEQS] = {
                let mut u = [false; MAX_SEQS];
                for s in &active { u[s.slot] = true; }
                u
            };
            let slot = (0..MAX_SEQS).find(|&i| !used[i]).unwrap();
            let pt_len = req.prompt_tokens.len();
            if req.max_tokens == 0 {
                // Warm prefix cache / verify prompt without emitting an unwanted completion token!
                let res0 = eng.prefill_with_cache_hint(
                    slot,
                    &req.prompt_tokens,
                    false,
                    false,
                    false,
                    req.prefix_hint,
                    || req.tx.is_closed(),
                );
                match res0 {
                    Ok((_, bt, _, _, _)) => {
                        eng.release_blocks(&bt);
                        let _ = req.tx.send(EngineEvent::Done {
                            finish_reason: "length".to_string(),
                            prompt_tokens: pt_len,
                            completion_tokens: 0,
                            prompt_logprobs: None,
                            error: None,
                        });
                    }
                    Err(e) => {
                        let _ = req.tx.send(EngineEvent::Done {
                            finish_reason: "stop".to_string(),
                            prompt_tokens: pt_len,
                            completion_tokens: 0,
                            prompt_logprobs: None,
                            error: Some(e),
                        });
                    }
                }
                continue;
            }

            let is_greedy_fast = req.params.is_greedy_fast();
            let use_df_admit = slot < 2
                && active.len() < 2
                && spec_graphs.is_some()
                && pt_len + spec_k + 1 < 131072
                && req.max_tokens > 1;

            let admit_res = (|| -> Result<(SampleOutcome, [i32; 32], [i32; 2], bool, Option<catrt_model::engine::PendingDFlashPush>, HashMap<i32, u32>, FastRng), String> {
                let mut token_counts = HashMap::new();
                if req.params.has_penalties() {
                    for &t in &req.prompt_tokens { *token_counts.entry(t).or_insert(0) += 1; }
                }
                let mut rng = FastRng::from_opt(req.params.seed);

                // Clean fast prefill WITH full-prompt DFlash2 aux capture, prefix_hint, disconnect cancellation,
                // and deferred final DFlash2 context KV push (first token emitted BEFORE DFlash2 KV push!).
                let (arg, bt, _, prev_ctx, df_ready, pending_df) = eng.prefill_with_cache_deferred(
                    slot,
                    &req.prompt_tokens,
                    is_greedy_fast,
                    !is_greedy_fast,
                    use_df_admit,
                    req.prefix_hint,
                    true,
                    || req.tx.is_closed(),
                )?;
                let outcome = if is_greedy_fast {
                    SampleOutcome { token: arg, logprob: 0.0, top_logprobs: Vec::new() }
                } else {
                    let r0s = &eng.r0.lm_logits_host.as_slice()[..VOCAB_LOCAL];
                    let r1s = &eng.r1.lm_logits_host.as_slice()[..VOCAB_LOCAL];
                    sample_from_tp2_logits(r0s, r1s, &req.params, &token_counts, &mut rng)
                };
                Ok((outcome, bt, prev_ctx, use_df_admit && df_ready, pending_df, token_counts, rng))
            })();

            match admit_res {
                Ok((outcome, bt, prev_ctx, can_df, pending_df, mut token_counts, rng)) => {
                    let first_tok = outcome.token;
                    if req.params.has_penalties() {
                        *token_counts.entry(first_tok).or_insert(0) += 1;
                    }
                    let mut seq = ActiveSeq {
                        slot,
                        req,
                        block_table: bt,
                        pos: pt_len as i32,
                        prev_ctx,
                        pending_tok: first_tok,
                        emitted: 0,
                        token_counts,
                        rng,
                        can_dflash: can_df,
                    };
                    if seq.is_eos(first_tok) {
                        finish_seq(&mut eng, seq, "stop");
                        continue;
                    }
                    let _ = seq.req.tx.send(EngineEvent::Delta(TokenDelta {
                        token: first_tok,
                        logprob: outcome.logprob,
                        top_logprobs: outcome.top_logprobs,
                    }));
                    seq.emitted = 1;
                    if seq.emitted >= seq.req.max_tokens {
                        finish_seq(&mut eng, seq, "length");
                    } else {
                        if let Err(e) = eng.flush_pending_dflash_push(pending_df) {
                            eng.release_blocks(&seq.block_table);
                            let _ = seq.req.tx.send(EngineEvent::Done {
                                finish_reason: "stop".to_string(),
                                prompt_tokens: pt_len,
                                completion_tokens: seq.emitted,
                                prompt_logprobs: None,
                                error: Some(e),
                            });
                            continue;
                        }
                        active.push(seq);
                    }
                }
                Err(e) => {
                    let _ = req.tx.send(EngineEvent::Done {
                        finish_reason: "stop".to_string(),
                        prompt_tokens: pt_len,
                        completion_tokens: 0,
                        prompt_logprobs: None,
                        error: Some(e),
                    });
                }
            }
        }

        if active.is_empty() {
            continue;
        }

        // Prune disconnected clients
        let mut i = 0usize;
        while i < active.len() {
            if active[i].req.tx.is_closed() {
                let s = active.remove(i);
                eng.release_blocks(&s.block_table);
            } else {
                i += 1;
            }
        }
        if active.is_empty() {
            continue;
        }

        // FAST PATH: single active seq (slot 0 OR surviving slot 1, dense <4K AND sparse >=4K!)
        if active.len() == 1
            && active[0].slot < 2
            && active[0].can_dflash
            && active[0].pos < (131072 - (spec_k as i32) - 1)
            && pending.is_empty()
        {
            if let Some(ref sg) = spec_graphs {
                match run_dflash_session(&mut eng, sg, &mut active[0], &mut rx, &mut pending, &metrics) {
                    Ok(Some(reason)) => {
                        let s = active.remove(0);
                        finish_seq(&mut eng, s, reason);
                    }
                    Ok(None) => {
                        // Exited cleanly (new request arrived, client closed, or crossed 4096 boundary)
                    }
                    Err(e) => {
                        let s = active.remove(0);
                        eng.release_blocks(&s.block_table);
                        let _ = s.req.tx.send(EngineEvent::Done {
                            finish_reason: "stop".into(),
                            prompt_tokens: s.req.prompt_tokens.len(),
                            completion_tokens: s.emitted,
                            prompt_logprobs: None,
                            error: Some(e),
                        });
                    }
                }
                continue;
            }
        }

        // FAST PATH N=2: Batched DFlash2 (k=3 -> 2x4=8 tokens in ONE target CUDA graph pass!)
        if active.len() == 2
            && pending.is_empty()
            && active[0].can_dflash
            && active[1].can_dflash
            && active[0].pos < 3960
            && active[1].pos < 3960
            && ((active[0].slot == 0 && active[1].slot == 1) || (active[0].slot == 1 && active[1].slot == 0))
        {
            if let Some(ref sg2) = spec_graphs2 {
                match crate::dflash2_batch::run_dflash_batch2_session(&mut eng, sg2, &mut active, &mut rx, &mut pending, &metrics) {
                    Ok(mut fin) => {
                        if !fin.is_empty() {
                            fin.sort_unstable_by_key(|&(i, _)| std::cmp::Reverse(i));
                            for (i, reason) in fin {
                                let s = active.remove(i);
                                finish_seq(&mut eng, s, reason);
                            }
                            continue;
                        }
                        // If empty (exited due to new req, pos>=3960, or mixed greedy+sampled), fall through!
                    }
                    Err(e) => {
                        let drained: Vec<ActiveSeq> = active.drain(..).collect();
                        for s in drained {
                            eng.release_blocks(&s.block_table);
                            let _ = s.req.tx.send(EngineEvent::Done {
                                finish_reason: "stop".into(),
                                prompt_tokens: s.req.prompt_tokens.len(),
                                completion_tokens: s.emitted,
                                prompt_logprobs: None,
                                error: Some(e.clone()),
                            });
                        }
                        continue;
                    }
                }
                if !pending.is_empty() || active.iter().any(|s| s.req.tx.is_closed()) {
                    continue;
                }
            }
        }

        // MULTI-SEQ BATCHED DECODE PATH (CUDA-graphed N=1..8, dense + sparse + mixed!)
        let mut bi = 0usize;
        while bi < active.len() {
            active[bi].can_dflash = false;
            let next_pos = active[bi].pos as usize;
            if let Err(e) = eng.ensure_kv_block(&mut active[bi].block_table, next_pos) {
                let s = active.remove(bi);
                eng.release_blocks(&s.block_table);
                let _ = s.req.tx.send(EngineEvent::Done {
                    finish_reason: "length".into(),
                    prompt_tokens: s.req.prompt_tokens.len(),
                    completion_tokens: s.emitted,
                    prompt_logprobs: None,
                    error: Some(e),
                });
            } else {
                bi += 1;
            }
        }
        if active.is_empty() {
            continue;
        }
        let n = active.len();
        let mut items = Vec::with_capacity(n);
        let any_logits = active.iter().any(|s| !s.req.params.is_greedy_fast());
        let all_sparse = active.iter().all(|s| s.pos >= 3968);
        let all_dense = active.iter().all(|s| s.pos < 3968);
        if (all_sparse || all_dense) && pending.is_empty() {
            let key = (n, all_sparse, any_logits);
            if eng.r0.batch_graphs.contains_key(&key) && eng.r1.batch_graphs.contains_key(&key) {
                let all_fast_f = !any_logits || active.iter().all(|s| {
                    s.req.params.temperature > 0.0 && !s.req.params.has_penalties() && s.req.params.logprobs.is_none()
                });
                if all_fast_f {
                    if let Err(e) = run_batch_decode_session(&mut eng, &mut active, &mut rx, &mut pending, all_sparse, any_logits) {
                        let drained: Vec<ActiveSeq> = active.drain(..).collect();
                        for s in drained {
                            eng.release_blocks(&s.block_table);
                            let _ = s.req.tx.send(EngineEvent::Done {
                                finish_reason: "stop".into(),
                                prompt_tokens: s.req.prompt_tokens.len(),
                                completion_tokens: s.emitted,
                                prompt_logprobs: None,
                                error: Some(e.clone()),
                            });
                        }
                    }
                    continue;
                }
            }
        }
        for s in &active {
            items.push(BatchDecodeItem {
                slot: s.slot,
                token: s.pending_tok,
                pos: s.pos,
                prev_ctx: s.prev_ctx,
                block_table: s.block_table,
            });
        }

        if any_logits {
            let mut inv_temps = [1.0f32; MAX_SEQS];
            let mut deltas = [12.0f32; MAX_SEQS];
            for (i, s) in active.iter().enumerate() {
                if s.req.params.temperature > 0.0 {
                    inv_temps[i] = 1.0 / s.req.params.temperature.max(1e-6);
                    deltas[i] = filter_delta_for_temp(s.req.params.temperature);
                }
            }
            match eng.forward_batch_decode_filtered(&items, &inv_temps[..n], &deltas[..n]) {
                Ok(cands_vec) => {
                    let mut finished = Vec::new();
                    for (i, seq) in active.iter_mut().enumerate() {
                        let p = &seq.req.params;
                        let fast_opt = if p.temperature > 0.0 && !p.has_penalties() && p.logprobs.is_none() {
                            if let Some(Some((gm, zt, cands))) = cands_vec.get(i) {
                                sample_from_gpu_cands(*gm, *zt, cands, p, &mut seq.rng)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        let outcome = if let Some(oc) = fast_opt {
                            oc
                        } else {
                            // Copy only this single row for exact fallback!
                            if let Err(e) = eng.copy_single_logit_row(i) {
                                finished.push((i, "stop"));
                                let _ = seq.req.tx.send(EngineEvent::Done {
                                    finish_reason: "stop".into(),
                                    prompt_tokens: seq.req.prompt_tokens.len(),
                                    completion_tokens: seq.emitted,
                                    prompt_logprobs: None,
                                    error: Some(e),
                                });
                                continue;
                            }
                            let s0 = eng.r0.lm_logits_host.as_slice();
                            let s1 = eng.r1.lm_logits_host.as_slice();
                            let r0_row = &s0[i * VOCAB_LOCAL..(i + 1) * VOCAB_LOCAL];
                            let r1_row = &s1[i * VOCAB_LOCAL..(i + 1) * VOCAB_LOCAL];
                            sample_from_tp2_logits(r0_row, r1_row, p, &seq.token_counts, &mut seq.rng)
                        };
                        seq.prev_ctx = [seq.prev_ctx[1], seq.pending_tok];
                        seq.pos += 1;
                        let tok = outcome.token;
                        if seq.is_eos(tok) {
                            finished.push((i, "stop"));
                            continue;
                        }
                        let _ = seq.req.tx.send(EngineEvent::Delta(TokenDelta {
                            token: tok,
                            logprob: outcome.logprob,
                            top_logprobs: outcome.top_logprobs,
                        }));
                        if seq.req.params.has_penalties() {
                            *seq.token_counts.entry(tok).or_insert(0) += 1;
                        }
                        seq.emitted += 1;
                        seq.pending_tok = tok;
                        if seq.emitted >= seq.req.max_tokens {
                            finished.push((i, "length"));
                        }
                    }
                    for (i, reason) in finished.into_iter().rev() {
                        let s = active.remove(i);
                        finish_seq(&mut eng, s, reason);
                    }
                }
                Err(e) => {
                    let drained: Vec<ActiveSeq> = active.drain(..).collect();
                    for s in drained {
                        eng.release_blocks(&s.block_table);
                        let _ = s.req.tx.send(EngineEvent::Done {
                            finish_reason: "stop".into(),
                            prompt_tokens: s.req.prompt_tokens.len(),
                            completion_tokens: s.emitted,
                            prompt_logprobs: None,
                            error: Some(e.clone()),
                        });
                    }
                }
            }
        } else {
            match eng.forward_batch_decode(&items, false) {
                Ok(arg_toks) => {
                    let mut finished = Vec::new();
                    for (i, seq) in active.iter_mut().enumerate() {
                        let tok = arg_toks[i];
                        seq.prev_ctx = [seq.prev_ctx[1], seq.pending_tok];
                        seq.pos += 1;
                        if seq.is_eos(tok) {
                            finished.push((i, "stop"));
                            continue;
                        }
                        let _ = seq.req.tx.send(EngineEvent::Delta(TokenDelta {
                            token: tok,
                            logprob: 0.0,
                            top_logprobs: Vec::new(),
                        }));
                        if seq.req.params.has_penalties() {
                            *seq.token_counts.entry(tok).or_insert(0) += 1;
                        }
                        seq.emitted += 1;
                        seq.pending_tok = tok;
                        if seq.emitted >= seq.req.max_tokens {
                            finished.push((i, "length"));
                        }
                    }
                    for (i, reason) in finished.into_iter().rev() {
                        let s = active.remove(i);
                        finish_seq(&mut eng, s, reason);
                    }
                }
                Err(e) => {
                    let drained: Vec<ActiveSeq> = active.drain(..).collect();
                    for s in drained {
                        eng.release_blocks(&s.block_table);
                        let _ = s.req.tx.send(EngineEvent::Done {
                            finish_reason: "stop".into(),
                            prompt_tokens: s.req.prompt_tokens.len(),
                            completion_tokens: s.emitted,
                            prompt_logprobs: None,
                            error: Some(e.clone()),
                        });
                    }
                }
            }
        }
    }
}
