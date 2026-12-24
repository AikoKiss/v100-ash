//! Batched N=2 DFlash2 speculative decoding (`k_steps=3, m_ver=4, M=8`) for `catrt-server`.
//! Zero-sync `d_s0 -> d_s1 -> v2` pipeline using chained `seq_counter`!

use crate::scheduler::{ActiveSeq, EngineEvent, SpecMetrics, TokenDelta};
use catrt_cuda::CudaGraphExec;
use catrt_model::dflash::DF_MASK_TOKEN_ID;
use catrt_model::engine::{RankState, LM_FILTER_MAX_CANDS};
use catrt_model::sampler::{
    verify_dflash_sampled, verify_dflash_sampled_from_cands, SampleOutcome,
};
use catrt_model::weights::{QSA_BLOCK_SIZE, VOCAB_LOCAL};
use catrt_model::Tp2Engine;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Barrier, Mutex};
use tokio::sync::mpsc;

pub struct SpecGraphs2 {
    pub k_steps: usize,
    pub m_ver: i32,
    pub d0_s0: CudaGraphExec,
    pub d1_s0: CudaGraphExec,
    pub d0_s1: CudaGraphExec,
    pub d1_s1: CudaGraphExec,
    pub v_arg0: CudaGraphExec,
    pub v_arg1: CudaGraphExec,
    pub v_log0: CudaGraphExec,
    pub v_log1: CudaGraphExec,
}

fn filter_delta_for_temp(temp: f32) -> f32 {
    (12.0 * temp).clamp(0.5, 24.0)
}

fn upload_batch2_dynamic_no_toks(
    r: &RankState,
    pos0: i32,
    ctx0: [i32; 2],
    bt0: &[i32; 32],
    pos1: i32,
    ctx1: [i32; 2],
    bt1: &[i32; 32],
) -> Result<(), String> {
    let mut pos = [0i32; 8];
    let mut slots = [0i64; 8];
    let mut cslots = [0i64; 8];
    let mut ng = [0i32; 8];
    let ctx = [ctx0[0], ctx0[1], ctx1[0], ctx1[1]];
    for i in 0..4 {
        let p = pos0 + (i as i32);
        pos[i] = p;
        let bi = (p as usize) / QSA_BLOCK_SIZE;
        let bo = (p as usize) % QSA_BLOCK_SIZE;
        slots[i] = (bt0[bi] as i64) * (QSA_BLOCK_SIZE as i64) + (bo as i64);
        cslots[i] = if (p & 3) == 3 {
            (bt0[bi] as i64) * ((QSA_BLOCK_SIZE / 4) as i64) + ((bo >> 2) as i64)
        } else {
            -1
        };
        ng[i] = (p + 1) >> 2;
    }
    for i in 0..4 {
        let p = pos1 + (i as i32);
        pos[4 + i] = p;
        let bi = (p as usize) / QSA_BLOCK_SIZE;
        let bo = (p as usize) % QSA_BLOCK_SIZE;
        slots[4 + i] = (bt1[bi] as i64) * (QSA_BLOCK_SIZE as i64) + (bo as i64);
        cslots[4 + i] = if (p & 3) == 3 {
            (bt1[bi] as i64) * ((QSA_BLOCK_SIZE / 4) as i64) + ((bo >> 2) as i64)
        } else {
            -1
        };
        ng[4 + i] = (p + 1) >> 2;
    }
    r.scratch.positions.copy_from_host_async(&pos, &r.stream)?;
    r.scratch.slot_map.copy_from_host_async(&slots, &r.stream)?;
    r.scratch.comp_slot_map.copy_from_host_async(&cslots, &r.stream)?;
    r.scratch.ngram_ctx.copy_from_host_async(&ctx, &r.stream)?;
    r.scratch.qsa_num_groups.copy_from_host_async(&ng, &r.stream)?;
    Ok(())
}

impl SpecGraphs2 {
    pub fn capture(eng: &mut Tp2Engine) -> Result<Self, String> {
        let k_steps = 3usize;
        let m_ver = 4i32;
        let ple_ptr = eng.ple_uva.as_ref().unwrap().dev_ptr;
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

        let cap_draft = |eng: &mut Tp2Engine, slot: usize, start_seq: u32| -> Result<(CudaGraphExec, CudaGraphExec, u32), String> {
            eng.reset_peer_flags()?;
            eng.r0.seq_counter = start_seq;
            eng.r1.seq_counter = start_seq;
            let r0 = &mut eng.r0;
            let r1 = &mut eng.r1;
            let (g0, g1) = std::thread::scope(|sc| {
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
            let (g0, g1) = (g0?, g1?);
            assert_eq!(eng.r0.seq_counter, eng.r1.seq_counter);
            Ok((g0, g1, eng.r0.seq_counter))
        };

        let (d0_s0, d1_s0, d1_end) = cap_draft(eng, 0, 0)?;
        let (d0_s1, d1_s1, d2_end) = cap_draft(eng, 1, d1_end)?;

        let cap_ver = |eng: &mut Tp2Engine, compute_logits: bool| -> Result<(CudaGraphExec, CudaGraphExec), String> {
            eng.reset_peer_flags()?;
            eng.r0.seq_counter = d2_end;
            eng.r1.seq_counter = d2_end;
            let q2s = [0i32, 0, 0, 0, 1, 1, 1, 1];
            let sslots = [0i32, 1];
            let qsl = [0i32, 4, 8];
            let dummy = [crate::scheduler::IM_END_TOKEN_ID; 4];
            let inv_t = [1.0f32; 8];
            let del = [12.0f32; 8];
            let d = catrt_cuda::driver()?;
            for r in [&eng.r0, &eng.r1] {
                r.ctx.bind()?;
                r.scratch.q_to_seq.copy_from_host_async(&q2s, &r.stream)?;
                r.scratch.seq_slots.copy_from_host_async(&sslots, &r.stream)?;
                r.scratch.qsl.copy_from_host_async(&qsl, &r.stream)?;
                unsafe {
                    catrt_cuda::check((d.cuMemcpyHtoDAsync_v2)(r.scratch.qsa_block_table.ptr, bt.as_ptr() as *const c_void, 32 * 4, r.stream.raw), "cap2 bt0")?;
                    catrt_cuda::check((d.cuMemcpyHtoDAsync_v2)(r.scratch.qsa_block_table.ptr + 32 * 4, bt.as_ptr() as *const c_void, 32 * 4, r.stream.raw), "cap2 bt1")?;
                }
                if compute_logits {
                    r.scratch.lm_row_inv_temp.copy_from_host_async(&inv_t, &r.stream)?;
                    r.scratch.lm_row_delta.copy_from_host_async(&del, &r.stream)?;
                }
                r.scratch.tok_ids.copy_from_host_async(&[dummy[0]; 8], &r.stream)?;
                upload_batch2_dynamic_no_toks(r, 0, [crate::scheduler::ENDOFTEXT_TOKEN_ID; 2], &bt, 0, [crate::scheduler::ENDOFTEXT_TOKEN_ID; 2], &bt)?;
                r.stream.sync()?;
            }
            let r0 = &mut eng.r0;
            let r1 = &mut eng.r1;
            let (g0, g1) = std::thread::scope(|sc| {
                let h0 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r0.ctx.bind()?;
                    r0.stream.begin_capture()?;
                    r0.enqueue_forward_m8_batch(ple_ptr, 2, m_ver, false, true, true, true, false, compute_logits)?;
                    r0.stream.end_capture()
                });
                let h1 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r1.ctx.bind()?;
                    r1.stream.begin_capture()?;
                    r1.enqueue_forward_m8_batch(ple_ptr, 2, m_ver, false, true, true, true, false, compute_logits)?;
                    r1.stream.end_capture()
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            Ok((g0?, g1?))
        };

        let (v_arg0, v_arg1) = cap_ver(eng, false)?;
        let (v_log0, v_log1) = cap_ver(eng, true)?;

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

        Ok(Self { k_steps, m_ver, d0_s0, d1_s0, d0_s1, d1_s1, v_arg0, v_arg1, v_log0, v_log1 })
    }
}

/// Run batched N=2 DFlash2 (`k=3 -> 2x4=8` tokens!) with persistent `r1` worker thread!
/// Caller guarantees `active.len() == 2` and `{active[0].slot, active[1].slot} == {0, 1}`.
pub fn run_dflash_batch2_session(
    eng: &mut Tp2Engine,
    sg: &SpecGraphs2,
    active: &mut [ActiveSeq],
    rx: &mut mpsc::UnboundedReceiver<crate::scheduler::GenRequest>,
    pending: &mut std::collections::VecDeque<crate::scheduler::GenRequest>,
    metrics: &Arc<SpecMetrics>,
) -> Result<Vec<(usize, &'static str)>, String> {
    let k_steps = sg.k_steps; // 3
    let m_ver = sg.m_ver as usize; // 4
    let max_pos_limit = 3960i32;

    // Map slot 0 -> i0, slot 1 -> i1
    let (i0, i1) = if active[0].slot == 0 { (0, 1) } else { (1, 0) };
    let is_both_greedy = active[i0].req.params.is_greedy_fast() && active[i1].req.params.is_greedy_fast();
    let is_both_fast_filter = !is_both_greedy
        && active[i0].req.params.temperature > 0.0
        && active[i1].req.params.temperature > 0.0
        && !active[i0].req.params.has_penalties()
        && !active[i1].req.params.has_penalties()
        && active[i0].req.params.logprobs.is_none()
        && active[i1].req.params.logprobs.is_none();
    if !is_both_greedy && !is_both_fast_filter {
        return Ok(Vec::new());
    }

    let bt0 = active[i0].block_table;
    let bt1 = active[i1].block_table;
    let bt_lim0 = (((active[i0].pos as usize) / QSA_BLOCK_SIZE) + 1) * QSA_BLOCK_SIZE;
    let bt_lim1 = (((active[i1].pos as usize) / QSA_BLOCK_SIZE) + 1) * QSA_BLOCK_SIZE;

    // Static metadata upload once on session entry
    {
        let d = catrt_cuda::driver()?;
        let q2s = [0i32, 0, 0, 0, 1, 1, 1, 1];
        let sslots = [0i32, 1];
        let qsl = [0i32, 4, 8];
        let inv0 = if is_both_fast_filter { 1.0 / active[i0].req.params.temperature.max(1e-6) } else { 1.0 };
        let inv1 = if is_both_fast_filter { 1.0 / active[i1].req.params.temperature.max(1e-6) } else { 1.0 };
        let del0 = if is_both_fast_filter { filter_delta_for_temp(active[i0].req.params.temperature) } else { 12.0 };
        let del1 = if is_both_fast_filter { filter_delta_for_temp(active[i1].req.params.temperature) } else { 12.0 };
        let it_arr = [inv0, inv0, inv0, inv0, inv1, inv1, inv1, inv1];
        let dl_arr = [del0, del0, del0, del0, del1, del1, del1, del1];
        for r in [&eng.r0, &eng.r1] {
            r.ctx.bind()?;
            r.scratch.q_to_seq.copy_from_host_async(&q2s, &r.stream)?;
            r.scratch.seq_slots.copy_from_host_async(&sslots, &r.stream)?;
            r.scratch.qsl.copy_from_host_async(&qsl, &r.stream)?;
            unsafe {
                catrt_cuda::check((d.cuMemcpyHtoDAsync_v2)(r.scratch.qsa_block_table.ptr, bt0.as_ptr() as *const c_void, 32 * 4, r.stream.raw), "b2 bt0")?;
                catrt_cuda::check((d.cuMemcpyHtoDAsync_v2)(r.scratch.qsa_block_table.ptr + 32 * 4, bt1.as_ptr() as *const c_void, 32 * 4, r.stream.raw), "b2 bt1")?;
            }
            if is_both_fast_filter {
                r.scratch.lm_row_inv_temp.copy_from_host_async(&it_arr, &r.stream)?;
                r.scratch.lm_row_delta.copy_from_host_async(&dl_arr, &r.stream)?;
            }
            r.scratch.peer_flag.zero_async(&r.stream)?;
            r.stream.sync()?;
        }
    }

    #[derive(Clone, Copy)]
    enum Cmd2 {
        StepRound {
            commit: Option<(usize, usize)>, // (m0, m1)
        },
        ReadFull,
        CommitOnly { p0: i32, p1: i32, m0: usize, m1: usize },
        Stop,
    }

    let r0 = &mut eng.r0;
    let r1 = &mut eng.r1;
    let hm_ref = eng.host_meta.as_ref().unwrap();
    let cmd = Mutex::new(Cmd2::Stop);
    let r1_err: Mutex<Option<String>> = Mutex::new(None);
    let r1_filt: Mutex<([f32; 8], [u32; 8], Vec<Vec<(i32, f32)>>)> = Mutex::new(([0.0; 8], [0; 8], Vec::new()));
    let r1_log: Mutex<Vec<u16>> = Mutex::new(Vec::new());
    let b_start = Barrier::new(2);
    let b_done = Barrier::new(2);

    let cmd_ref = &cmd;
    let err_ref = &r1_err;
    let filt_ref = &r1_filt;
    let log_ref = &r1_log;
    let bs_ref = &b_start;
    let bd_ref = &b_done;

    let d0_s0 = &sg.d0_s0; let d1_s0 = &sg.d1_s0;
    let d0_s1 = &sg.d0_s1; let d1_s1 = &sg.d1_s1;
    let va0 = &sg.v_arg0;  let va1 = &sg.v_arg1;
    let vl0 = &sg.v_log0;  let vl1 = &sg.v_log1;

    let mut finished_out: Vec<(usize, &'static str)> = Vec::new();
    let sess_res: Result<(), String> = std::thread::scope(|sc| {
        let h1 = sc.spawn(move || {
            if let Err(e) = r1.ctx.bind() { *err_ref.lock().unwrap() = Some(e); }
            let df1 = r1.dflash.as_ref().unwrap();
            loop {
                bs_ref.wait();
                let c = *cmd_ref.lock().unwrap();
                match c {
                    Cmd2::Stop => break,
                    Cmd2::StepRound { commit } => {
                        let er = (|| -> Result<(), String> {
                            let sm = hm_ref.small_i32.as_slice();
                            if let Some((m0, m1)) = commit {
                                let n0 = m0 + 1;
                                let n1 = m1 + 1;
                                r1.commit_spec_state_batch2(0, m0, 1, m1, m_ver)?;
                                df1.scratch.ctx_pos.copy_from_host_async(&sm[296..304], &r1.stream)?;
                                catrt_model::dflash::enqueue_push_context_kv(&r1.kernels, &r1.stream, df1, df1.scratch.kv_cache_5l.ptr, 0, 0, n0 as i32)?;
                                catrt_model::dflash::enqueue_push_context_kv(&r1.kernels, &r1.stream, df1, df1.scratch.kv_cache_5l_b2.ptr, 4, 4, n1 as i32)?;
                            }
                            r1.scratch.positions.copy_from_host_async(&hm_ref.positions.as_slice()[..8], &r1.stream)?;
                            r1.scratch.slot_map.copy_from_host_async(&hm_ref.slot_map.as_slice()[..8], &r1.stream)?;
                            r1.scratch.comp_slot_map.copy_from_host_async(&hm_ref.comp_slot_map.as_slice()[..8], &r1.stream)?;
                            r1.scratch.ngram_ctx.copy_from_host_async(&sm[20..24], &r1.stream)?;
                            r1.scratch.qsa_num_groups.copy_from_host_async(&hm_ref.qsa_ng.as_slice()[..8], &r1.stream)?;
                            df1.scratch.q_tok_ids.copy_from_host_async(&sm[304..308], &r1.stream)?;
                            df1.scratch.anchor_id.copy_from_host_async(&sm[304..305], &r1.stream)?;
                            df1.scratch.q_pos0_dev.copy_from_host_async(&sm[316..317], &r1.stream)?;
                            d1_s0.launch(&r1.stream)?;
                            {
                                let mut aid = df1.scratch.anchor_id.ptr; let mut did = df1.scratch.draft_ids.ptr;
                                let mut vto = r1.scratch.tok_ids.ptr; let mut doff = 0i32; let mut ks = k_steps as i32;
                                let mut p = [&mut aid as *mut _ as *mut c_void, &mut did as *mut _ as *mut c_void, &mut vto as *mut _ as *mut c_void, &mut doff as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void];
                                unsafe { r1.kernels.dflash_draft_to_verify_toks_i32.launch((1, 1, 1), (32, 1, 1), 0, &r1.stream, &mut p)?; }
                            }
                            df1.scratch.q_tok_ids.copy_from_host_async(&sm[312..316], &r1.stream)?;
                            df1.scratch.anchor_id.copy_from_host_async(&sm[312..313], &r1.stream)?;
                            df1.scratch.q_pos0_dev.copy_from_host_async(&sm[317..318], &r1.stream)?;
                            d1_s1.launch(&r1.stream)?;
                            {
                                let mut aid = df1.scratch.anchor_id.ptr; let mut did = df1.scratch.draft_ids.ptr;
                                let mut vto = r1.scratch.tok_ids.ptr; let mut doff = 4i32; let mut ks = k_steps as i32;
                                let mut p = [&mut aid as *mut _ as *mut c_void, &mut did as *mut _ as *mut c_void, &mut vto as *mut _ as *mut c_void, &mut doff as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void];
                                unsafe { r1.kernels.dflash_draft_to_verify_toks_i32.launch((1, 1, 1), (32, 1, 1), 0, &r1.stream, &mut p)?; }
                            }
                            if is_both_greedy {
                                va1.launch(&r1.stream)?;
                                r1.scratch.peer_flag.zero_async(&r1.stream)?;
                                r1.stream.sync()
                            } else {
                                vl1.launch(&r1.stream)?;
                                r1.enqueue_spec_filter_dtoh(8, false)?;
                                r1.scratch.peer_flag.zero_async(&r1.stream)?;
                                r1.stream.sync()?;
                                let (_gm1, se1, cnt1, rows1) = r1.finish_spec_filter_rows(8, false)?;
                                let mut g = filt_ref.lock().unwrap();
                                g.0 = se1;
                                g.1 = cnt1;
                                g.2 = rows1;
                                Ok(())
                            }
                        })();
                        if let Err(e) = er { *err_ref.lock().unwrap() = Some(e); }
                        bd_ref.wait();
                    }
                    Cmd2::ReadFull => {
                        let nb = 8 * VOCAB_LOCAL;
                        let er = r1.scratch.lm_logits_f16.copy_to_host(&mut r1.lm_logits_host.as_mut_slice()[..nb]);
                        if let Err(e) = er { *err_ref.lock().unwrap() = Some(e); }
                        else {
                            let mut g = log_ref.lock().unwrap();
                            g.resize(nb, 0);
                            g.copy_from_slice(&r1.lm_logits_host.as_slice()[..nb]);
                        }
                        bd_ref.wait();
                    }
                    Cmd2::CommitOnly { p0, p1, m0, m1 } => {
                        let er = (|| -> Result<(), String> {
                            let n0 = m0 + 1;
                            let n1 = m1 + 1;
                            let mut cpos = [0i32; 8];
                            for j in 0..n0 { cpos[j] = p0 + (j as i32); }
                            for j in 0..n1 { cpos[4 + j] = p1 + (j as i32); }
                            r1.commit_spec_state_batch2(0, m0, 1, m1, m_ver)?;
                            df1.scratch.ctx_pos.copy_from_host_async(&cpos, &r1.stream)?;
                            catrt_model::dflash::enqueue_push_context_kv(&r1.kernels, &r1.stream, df1, df1.scratch.kv_cache_5l.ptr, 0, 0, n0 as i32)?;
                            catrt_model::dflash::enqueue_push_context_kv(&r1.kernels, &r1.stream, df1, df1.scratch.kv_cache_5l_b2.ptr, 4, 4, n1 as i32)?;
                            r1.scratch.peer_flag.zero_async(&r1.stream)?;
                            r1.stream.sync()
                        })();
                        if let Err(e) = er { *err_ref.lock().unwrap() = Some(e); }
                        bd_ref.wait();
                    }
                }
            }
        });

        let main_r: Result<(), String> = (|| {
            r0.ctx.bind()?;
            let d = catrt_cuda::driver()?;
            let mut d0_buf = [0i32; 3];
            let mut d1_buf = [0i32; 3];
            let mut tgt_buf = [0i32; 8];
            let mut gm0 = [0.0f32; 8];
            let mut se0 = [0.0f32; 8];
            let mut cnt0 = [0u32; 8];
            let mut pending_commit: Option<(i32, i32, usize, usize)> = None;

            let flush_commit2 = |r0: &RankState, pc: &mut Option<(i32, i32, usize, usize)>| -> Result<(), String> {
                if let Some((pp0, pp1, m0, m1)) = pc.take() {
                    let df0 = r0.dflash.as_ref().unwrap();
                    *cmd_ref.lock().unwrap() = Cmd2::CommitOnly { p0: pp0, p1: pp1, m0, m1 };
                    bs_ref.wait();
                    let r0_c_res = (|| -> Result<(), String> {
                        let n0 = m0 + 1;
                        let n1 = m1 + 1;
                        let mut cpos = [0i32; 8];
                        for j in 0..n0 { cpos[j] = pp0 + (j as i32); }
                        for j in 0..n1 { cpos[4 + j] = pp1 + (j as i32); }
                        r0.commit_spec_state_batch2(0, m0, 1, m1, m_ver)?;
                        df0.scratch.ctx_pos.copy_from_host_async(&cpos, &r0.stream)?;
                        catrt_model::dflash::enqueue_push_context_kv(&r0.kernels, &r0.stream, df0, df0.scratch.kv_cache_5l.ptr, 0, 0, n0 as i32)?;
                        catrt_model::dflash::enqueue_push_context_kv(&r0.kernels, &r0.stream, df0, df0.scratch.kv_cache_5l_b2.ptr, 4, 4, n1 as i32)?;
                        r0.scratch.peer_flag.zero_async(&r0.stream)?;
                        r0.stream.sync()
                    })();
                    bd_ref.wait();
                    r0_c_res?;
                    if let Some(e) = err_ref.lock().unwrap().take() { return Err(e); }
                }
                Ok(())
            };

            loop {
                while let Ok(nr) = rx.try_recv() { pending.push_back(nr); }
                if !pending.is_empty()
                    || active[i0].req.tx.is_closed() || active[i1].req.tx.is_closed()
                    || active[i0].pos >= max_pos_limit || active[i1].pos >= max_pos_limit
                    || (active[i0].pos as usize) + m_ver > bt_lim0
                    || (active[i1].pos as usize) + m_ver > bt_lim1
                {
                    flush_commit2(r0, &mut pending_commit)?;
                    break;
                }
                let b0 = active[i0].pending_tok; let p0 = active[i0].pos; let ctx0 = active[i0].prev_ctx;
                let b1 = active[i1].pending_tok; let p1 = active[i1].pos; let ctx1 = active[i1].prev_ctx;
                let commit_now = pending_commit.take();

                // ZERO-BUBBLE SINGLE-SYNC ROUND: stage all round metadata into page-locked PinnedHostMeta BEFORE bs_ref.wait()!
                unsafe {
                    let sm = std::slice::from_raw_parts_mut(hm_ref.small_i32.host_ptr, hm_ref.small_i32.len);
                    let h_pos = std::slice::from_raw_parts_mut(hm_ref.positions.host_ptr, 8);
                    let h_sl = std::slice::from_raw_parts_mut(hm_ref.slot_map.host_ptr, 8);
                    let h_csl = std::slice::from_raw_parts_mut(hm_ref.comp_slot_map.host_ptr, 8);
                    let h_ng = std::slice::from_raw_parts_mut(hm_ref.qsa_ng.host_ptr, 8);
                    if let Some((pp0, pp1, m0, m1)) = commit_now {
                        for j in 0..8 { sm[296 + j] = 0; }
                        for j in 0..(m0 + 1) { sm[296 + j] = pp0 + (j as i32); }
                        for j in 0..(m1 + 1) { sm[300 + j] = pp1 + (j as i32); }
                    }
                    sm[20] = ctx0[0]; sm[21] = ctx0[1]; sm[22] = ctx1[0]; sm[23] = ctx1[1];
                    sm[304] = b0; sm[305] = DF_MASK_TOKEN_ID; sm[306] = DF_MASK_TOKEN_ID; sm[307] = DF_MASK_TOKEN_ID;
                    sm[312] = b1; sm[313] = DF_MASK_TOKEN_ID; sm[314] = DF_MASK_TOKEN_ID; sm[315] = DF_MASK_TOKEN_ID;
                    sm[316] = p0; sm[317] = p1;
                    for i in 0..4 {
                        let p = p0 + (i as i32);
                        h_pos[i] = p;
                        let bi = (p as usize) / QSA_BLOCK_SIZE;
                        let bo = (p as usize) % QSA_BLOCK_SIZE;
                        h_sl[i] = (bt0[bi] as i64) * (QSA_BLOCK_SIZE as i64) + (bo as i64);
                        h_csl[i] = if (p & 3) == 3 { (bt0[bi] as i64) * ((QSA_BLOCK_SIZE / 4) as i64) + ((bo >> 2) as i64) } else { -1 };
                        h_ng[i] = (p + 1) >> 2;
                    }
                    for i in 0..4 {
                        let p = p1 + (i as i32);
                        h_pos[4 + i] = p;
                        let bi = (p as usize) / QSA_BLOCK_SIZE;
                        let bo = (p as usize) % QSA_BLOCK_SIZE;
                        h_sl[4 + i] = (bt1[bi] as i64) * (QSA_BLOCK_SIZE as i64) + (bo as i64);
                        h_csl[4 + i] = if (p & 3) == 3 { (bt1[bi] as i64) * ((QSA_BLOCK_SIZE / 4) as i64) + ((bo >> 2) as i64) } else { -1 };
                        h_ng[4 + i] = (p + 1) >> 2;
                    }
                }
                let mut rows0: Vec<Vec<(i32, f32)>> = Vec::new();
                *cmd_ref.lock().unwrap() = Cmd2::StepRound { commit: commit_now.map(|(_, _, m0, m1)| (m0, m1)) };
                bs_ref.wait();
                let r0_res = (|| -> Result<(), String> {
                    let df0 = r0.dflash.as_ref().unwrap();
                    let sm = hm_ref.small_i32.as_slice();
                    if let Some((_, _, m0, m1)) = commit_now {
                        let n0 = m0 + 1;
                        let n1 = m1 + 1;
                        r0.commit_spec_state_batch2(0, m0, 1, m1, m_ver)?;
                        df0.scratch.ctx_pos.copy_from_host_async(&sm[296..304], &r0.stream)?;
                        catrt_model::dflash::enqueue_push_context_kv(&r0.kernels, &r0.stream, df0, df0.scratch.kv_cache_5l.ptr, 0, 0, n0 as i32)?;
                        catrt_model::dflash::enqueue_push_context_kv(&r0.kernels, &r0.stream, df0, df0.scratch.kv_cache_5l_b2.ptr, 4, 4, n1 as i32)?;
                    }
                    r0.scratch.positions.copy_from_host_async(&hm_ref.positions.as_slice()[..8], &r0.stream)?;
                    r0.scratch.slot_map.copy_from_host_async(&hm_ref.slot_map.as_slice()[..8], &r0.stream)?;
                    r0.scratch.comp_slot_map.copy_from_host_async(&hm_ref.comp_slot_map.as_slice()[..8], &r0.stream)?;
                    r0.scratch.ngram_ctx.copy_from_host_async(&sm[20..24], &r0.stream)?;
                    r0.scratch.qsa_num_groups.copy_from_host_async(&hm_ref.qsa_ng.as_slice()[..8], &r0.stream)?;
                    df0.scratch.q_tok_ids.copy_from_host_async(&sm[304..308], &r0.stream)?;
                    df0.scratch.anchor_id.copy_from_host_async(&sm[304..305], &r0.stream)?;
                    df0.scratch.q_pos0_dev.copy_from_host_async(&sm[316..317], &r0.stream)?;
                    d0_s0.launch(&r0.stream)?;
                    {
                        let mut aid = df0.scratch.anchor_id.ptr; let mut did = df0.scratch.draft_ids.ptr;
                        let mut vto = r0.scratch.tok_ids.ptr; let mut doff = 0i32; let mut ks = k_steps as i32;
                        let mut p = [&mut aid as *mut _ as *mut c_void, &mut did as *mut _ as *mut c_void, &mut vto as *mut _ as *mut c_void, &mut doff as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void];
                        unsafe { r0.kernels.dflash_draft_to_verify_toks_i32.launch((1, 1, 1), (32, 1, 1), 0, &r0.stream, &mut p)?; }
                    }
                    unsafe {
                        catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.out_tok_host.host_ptr.add(8) as *mut c_void, df0.scratch.draft_ids.ptr, k_steps * 4, r0.stream.raw), "b2 d0")?;
                    }
                    df0.scratch.q_tok_ids.copy_from_host_async(&sm[312..316], &r0.stream)?;
                    df0.scratch.anchor_id.copy_from_host_async(&sm[312..313], &r0.stream)?;
                    df0.scratch.q_pos0_dev.copy_from_host_async(&sm[317..318], &r0.stream)?;
                    d0_s1.launch(&r0.stream)?;
                    {
                        let mut aid = df0.scratch.anchor_id.ptr; let mut did = df0.scratch.draft_ids.ptr;
                        let mut vto = r0.scratch.tok_ids.ptr; let mut doff = 4i32; let mut ks = k_steps as i32;
                        let mut p = [&mut aid as *mut _ as *mut c_void, &mut did as *mut _ as *mut c_void, &mut vto as *mut _ as *mut c_void, &mut doff as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void];
                        unsafe { r0.kernels.dflash_draft_to_verify_toks_i32.launch((1, 1, 1), (32, 1, 1), 0, &r0.stream, &mut p)?; }
                    }
                    unsafe {
                        catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.out_tok_host.host_ptr.add(12) as *mut c_void, df0.scratch.draft_ids.ptr, k_steps * 4, r0.stream.raw), "b2 d1")?;
                    }
                    if is_both_greedy {
                        va0.launch(&r0.stream)?;
                        unsafe {
                            catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.out_tok_host.host_ptr as *mut c_void, r0.scratch.out_tok_ids.ptr, 8 * 4, r0.stream.raw), "b2v0 tgt")?;
                        }
                    } else {
                        vl0.launch(&r0.stream)?;
                        r0.enqueue_spec_filter_dtoh(8, true)?;
                    }
                    r0.scratch.peer_flag.zero_async(&r0.stream)?;
                    r0.stream.sync()?;
                    d0_buf.copy_from_slice(&r0.out_tok_host.as_slice()[8..11]);
                    d1_buf.copy_from_slice(&r0.out_tok_host.as_slice()[12..15]);
                    if is_both_greedy {
                        tgt_buf.copy_from_slice(&r0.out_tok_host.as_slice()[..8]);
                    } else {
                        let (gm, se, cnt, rws) = r0.finish_spec_filter_rows(8, true)?;
                        gm0 = gm; se0 = se; cnt0 = cnt; rows0 = rws;
                    }
                    Ok(())
                })();
                bd_ref.wait();
                r0_res?;
                if let Some(e) = err_ref.lock().unwrap().take() { return Err(e); }

                let ((m0, out0), (m1, out1)) = if is_both_greedy {
                    let mut m0 = 0usize;
                    let mut o0 = Vec::with_capacity(4);
                    while m0 < k_steps && tgt_buf[m0] == d0_buf[m0] {
                        o0.push(SampleOutcome { token: d0_buf[m0], logprob: 0.0, top_logprobs: Vec::new() });
                        m0 += 1;
                    }
                    o0.push(SampleOutcome { token: tgt_buf[m0], logprob: 0.0, top_logprobs: Vec::new() });
                    let mut m1 = 0usize;
                    let mut o1 = Vec::with_capacity(4);
                    while m1 < k_steps && tgt_buf[4 + m1] == d1_buf[m1] {
                        o1.push(SampleOutcome { token: d1_buf[m1], logprob: 0.0, top_logprobs: Vec::new() });
                        m1 += 1;
                    }
                    o1.push(SampleOutcome { token: tgt_buf[4 + m1], logprob: 0.0, top_logprobs: Vec::new() });
                    ((m0, o0), (m1, o1))
                } else {
                    let (se1, cnt1, rows1) = {
                        let mut g = filt_ref.lock().unwrap();
                        (g.0, g.1, std::mem::take(&mut g.2))
                    };
                    let ov = (0..8).any(|row| (cnt0[row] as usize) > LM_FILTER_MAX_CANDS || (cnt1[row] as usize) > LM_FILTER_MAX_CANDS);
                    let res0 = if !ov {
                        let mut ca = Vec::with_capacity(4);
                        let mut zt = Vec::with_capacity(4);
                        for row in 0..4 {
                            let mut mg = Vec::with_capacity(rows0[row].len() + rows1[row].len());
                            mg.extend_from_slice(&rows0[row]);
                            mg.extend_from_slice(&rows1[row]);
                            ca.push(mg);
                            zt.push((se0[row] as f64) + (se1[row] as f64));
                        }
                        verify_dflash_sampled_from_cands(&d0_buf, &gm0[..4], &zt, &ca, &active[i0].req.params, &mut active[i0].rng)
                    } else { None };
                    let res1 = if !ov {
                        let mut ca = Vec::with_capacity(4);
                        let mut zt = Vec::with_capacity(4);
                        for row in 4..8 {
                            let mut mg = Vec::with_capacity(rows0[row].len() + rows1[row].len());
                            mg.extend_from_slice(&rows0[row]);
                            mg.extend_from_slice(&rows1[row]);
                            ca.push(mg);
                            zt.push((se0[row] as f64) + (se1[row] as f64));
                        }
                        verify_dflash_sampled_from_cands(&d1_buf, &gm0[4..8], &zt, &ca, &active[i1].req.params, &mut active[i1].rng)
                    } else { None };
                    if let (Some(a), Some(b)) = (res0, res1) { (a, b) } else {
                        let nb = 8 * VOCAB_LOCAL;
                        *cmd_ref.lock().unwrap() = Cmd2::ReadFull;
                        bs_ref.wait();
                        let r0_fl_res = r0.scratch.lm_logits_f16.copy_to_host(&mut r0.lm_logits_host.as_mut_slice()[..nb]);
                        bd_ref.wait();
                        r0_fl_res?;
                        if let Some(e) = err_ref.lock().unwrap().take() { return Err(e); }
                        let s0 = r0.lm_logits_host.as_slice();
                        let s1g = log_ref.lock().unwrap();
                        let s1 = s1g.as_slice();
                        let rr0: Vec<&[u16]> = (0..4).map(|j| &s0[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL]).collect();
                        let rr1: Vec<&[u16]> = (0..4).map(|j| &s1[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL]).collect();
                        let a = verify_dflash_sampled(&d0_buf, &rr0, &rr1, &active[i0].req.params, &active[i0].token_counts, &mut active[i0].rng);
                        let rr0b: Vec<&[u16]> = (4..8).map(|j| &s0[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL]).collect();
                        let rr1b: Vec<&[u16]> = (4..8).map(|j| &s1[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL]).collect();
                        let b = verify_dflash_sampled(&d1_buf, &rr0b, &rr1b, &active[i1].req.params, &active[i1].token_counts, &mut active[i1].rng);
                        (a, b)
                    }
                };

                metrics.accepted_tokens.fetch_add((m0 + m1) as u64, Ordering::Relaxed);
                metrics.drafts.fetch_add(2, Ordering::Relaxed);
                metrics.draft_tokens.fetch_add((k_steps * 2) as u64, Ordering::Relaxed);

                for (idx, m, outs, drafts, bonus) in [
                    (i0, m0, &out0, &d0_buf, b0),
                    (i1, m1, &out1, &d1_buf, b1),
                ] {
                    let seq = &mut active[idx];
                    let has_pen = seq.req.params.has_penalties();
                    let pl = if m >= 1 { drafts[m - 1] } else { bonus };
                    let pp = if m >= 2 { drafts[m - 2] } else if m == 1 { bonus } else { seq.prev_ctx[1] };
                    seq.prev_ctx = [pp, pl];
                    seq.pos += (m + 1) as i32;
                    let mut done: Option<&'static str> = None;
                    for oc in outs {
                        if seq.is_eos(oc.token) { done = Some("stop"); break; }
                        let _ = seq.req.tx.send(EngineEvent::Delta(TokenDelta { token: oc.token, logprob: oc.logprob, top_logprobs: oc.top_logprobs.clone() }));
                        if has_pen { *seq.token_counts.entry(oc.token).or_insert(0) += 1; }
                        seq.emitted += 1;
                        if seq.emitted >= seq.req.max_tokens { done = Some("length"); break; }
                    }
                    if let Some(rsn) = done {
                        finished_out.push((idx, rsn));
                    } else {
                        seq.pending_tok = outs.last().unwrap().token;
                    }
                }

                pending_commit = Some((p0, p1, m0, m1));
                if !finished_out.is_empty() {
                    if finished_out.len() < 2 {
                        // One sequence survives -> MUST commit its state before returning!
                        flush_commit2(r0, &mut pending_commit)?;
                    }
                    break;
                }
            }
            Ok(())
        })();

        *cmd_ref.lock().unwrap() = Cmd2::Stop;
        bs_ref.wait();
        let _ = h1.join();
        main_r
    });
    sess_res?;
    Ok(finished_out)
}
