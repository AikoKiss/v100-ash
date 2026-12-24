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

fn upload_batch2_dynamic(
    r: &RankState,
    t0: &[i32; 4],
    pos0: i32,
    ctx0: [i32; 2],
    bt0: &[i32; 32],
    t1: &[i32; 4],
    pos1: i32,
    ctx1: [i32; 2],
    bt1: &[i32; 32],
) -> Result<(), String> {
    let mut tok = [0i32; 8];
    let mut pos = [0i32; 8];
    let mut slots = [0i64; 8];
    let mut cslots = [0i64; 8];
    let mut ng = [0i32; 8];
    let ctx = [ctx0[0], ctx0[1], ctx1[0], ctx1[1]];
    for i in 0..4 {
        tok[i] = t0[i];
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
        tok[4 + i] = t1[i];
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
    r.scratch.tok_ids.copy_from_host_async(&tok, &r.stream)?;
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
                upload_batch2_dynamic(r, &dummy, 0, [crate::scheduler::ENDOFTEXT_TOKEN_ID; 2], &bt, &dummy, 0, [crate::scheduler::ENDOFTEXT_TOKEN_ID; 2], &bt)?;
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
        Round {
            b0: i32, p0: i32, ctx0: [i32; 2],
            b1: i32, p1: i32, ctx1: [i32; 2],
            drafts0: [i32; 3],
            drafts1: [i32; 3],
            phase: u8, // 0=drafts, 1=verify, 2=read_filter, 3=read_full, 4=commit
            m0: usize, m1: usize,
        },
        Stop,
    }

    let r0 = &mut eng.r0;
    let r1 = &mut eng.r1;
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
                    Cmd2::Round { b0, p0, b1, p1, phase: 0, .. } => {
                        let er = (|| -> Result<(), String> {
                            let qt0 = [b0, DF_MASK_TOKEN_ID, DF_MASK_TOKEN_ID, DF_MASK_TOKEN_ID];
                            df1.scratch.q_tok_ids.copy_from_host_async(&qt0, &r1.stream)?;
                            df1.scratch.anchor_id.copy_from_host_async(&[b0], &r1.stream)?;
                            df1.scratch.q_pos0_dev.copy_from_host_async(&[p0], &r1.stream)?;
                            d1_s0.launch(&r1.stream)?;
                            let qt1 = [b1, DF_MASK_TOKEN_ID, DF_MASK_TOKEN_ID, DF_MASK_TOKEN_ID];
                            df1.scratch.q_tok_ids.copy_from_host_async(&qt1, &r1.stream)?;
                            df1.scratch.anchor_id.copy_from_host_async(&[b1], &r1.stream)?;
                            df1.scratch.q_pos0_dev.copy_from_host_async(&[p1], &r1.stream)?;
                            d1_s1.launch(&r1.stream)?;
                            r1.stream.sync()
                        })();
                        if let Err(e) = er { *err_ref.lock().unwrap() = Some(e); }
                        bd_ref.wait();
                    }
                    Cmd2::Round { b0, p0, ctx0, b1, p1, ctx1, drafts0, drafts1, phase: 1, .. } => {
                        let er = (|| -> Result<(), String> {
                            let t0 = [b0, drafts0[0], drafts0[1], drafts0[2]];
                            let t1 = [b1, drafts1[0], drafts1[1], drafts1[2]];
                            upload_batch2_dynamic(r1, &t0, p0, ctx0, &bt0, &t1, p1, ctx1, &bt1)?;
                            if is_both_greedy { va1.launch(&r1.stream)?; r1.stream.sync() } else {
                                let d = catrt_cuda::driver()?;
                                vl1.launch(&r1.stream)?;
                                unsafe {
                                    catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r1.lm_se_host.host_ptr as *mut c_void, r1.scratch.lm_loc_sumexp.ptr, 8 * 4, r1.stream.raw), "b2v1 se")?;
                                    catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r1.lm_cnt_host.host_ptr as *mut c_void, r1.scratch.lm_cand_counts.ptr, 8 * 4, r1.stream.raw), "b2v1 cnt")?;
                                }
                                r1.stream.sync()?;
                                let mut g = filt_ref.lock().unwrap();
                                g.0.copy_from_slice(&r1.lm_se_host.as_slice()[..8]);
                                g.1.copy_from_slice(&r1.lm_cnt_host.as_slice()[..8]);
                                Ok(())
                            }
                        })();
                        if let Err(e) = er { *err_ref.lock().unwrap() = Some(e); }
                        bd_ref.wait();
                    }
                    Cmd2::Round { phase: 2, .. } => {
                        let er = (|| -> Result<(), String> {
                            let d = catrt_cuda::driver()?;
                            let cnt1 = filt_ref.lock().unwrap().1;
                            for row in 0..8 {
                                let cnt = cnt1[row] as usize;
                                if cnt > 0 && cnt <= LM_FILTER_MAX_CANDS {
                                    let off = (row * LM_FILTER_MAX_CANDS * 4) as u64;
                                    unsafe {
                                        catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r1.lm_cids_host.host_ptr.add(row * LM_FILTER_MAX_CANDS) as *mut c_void, r1.scratch.lm_cand_ids.ptr + off, cnt * 4, r1.stream.raw), "b2 cids1")?;
                                        catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r1.lm_cvals_host.host_ptr.add(row * LM_FILTER_MAX_CANDS) as *mut c_void, r1.scratch.lm_cand_vals.ptr + off, cnt * 4, r1.stream.raw), "b2 cvals1")?;
                                    }
                                }
                            }
                            r1.stream.sync()?;
                            let ci = r1.lm_cids_host.as_slice();
                            let cv = r1.lm_cvals_host.as_slice();
                            let mut rows = Vec::with_capacity(8);
                            for row in 0..8 {
                                let cnt = cnt1[row] as usize;
                                if cnt > 0 && cnt <= LM_FILTER_MAX_CANDS {
                                    let base = row * LM_FILTER_MAX_CANDS;
                                    let mut v = Vec::with_capacity(cnt);
                                    for j in 0..cnt { v.push((ci[base + j], cv[base + j])); }
                                    rows.push(v);
                                } else { rows.push(Vec::new()); }
                            }
                            filt_ref.lock().unwrap().2 = rows;
                            Ok(())
                        })();
                        if let Err(e) = er { *err_ref.lock().unwrap() = Some(e); }
                        bd_ref.wait();
                    }
                    Cmd2::Round { phase: 3, .. } => {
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
                    Cmd2::Round { p0, p1, m0, m1, phase: 4, .. } => {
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
                    _ => { bd_ref.wait(); }
                }
            }
        });

        let main_r: Result<(), String> = (|| {
            r0.ctx.bind()?;
            let df0 = r0.dflash.as_ref().unwrap();
            let d = catrt_cuda::driver()?;
            let mut d0_buf = [0i32; 3];
            let mut d1_buf = [0i32; 3];
            let mut tgt_buf = [0i32; 8];
            let mut gm0 = [0.0f32; 8];
            let mut se0 = [0.0f32; 8];
            let mut cnt0 = [0u32; 8];

            loop {
                while let Ok(nr) = rx.try_recv() { pending.push_back(nr); }
                if !pending.is_empty()
                    || active[i0].req.tx.is_closed() || active[i1].req.tx.is_closed()
                    || active[i0].pos >= max_pos_limit || active[i1].pos >= max_pos_limit
                    || (active[i0].pos as usize) + m_ver > bt_lim0
                    || (active[i1].pos as usize) + m_ver > bt_lim1
                {
                    break;
                }
                let b0 = active[i0].pending_tok; let p0 = active[i0].pos; let ctx0 = active[i0].prev_ctx;
                let b1 = active[i1].pending_tok; let p1 = active[i1].pos; let ctx1 = active[i1].prev_ctx;

                // 1. Draft slot 0 then slot 1 (ZERO reset/sync between d_s0 -> d_s1 -> v2!)
                *cmd_ref.lock().unwrap() = Cmd2::Round { b0, p0, ctx0, b1, p1, ctx1, drafts0: [0; 3], drafts1: [0; 3], phase: 0, m0: 0, m1: 0 };
                bs_ref.wait();
                let r0_d_res = (|| -> Result<(), String> {
                    let qt0 = [b0, DF_MASK_TOKEN_ID, DF_MASK_TOKEN_ID, DF_MASK_TOKEN_ID];
                    df0.scratch.q_tok_ids.copy_from_host_async(&qt0, &r0.stream)?;
                    df0.scratch.anchor_id.copy_from_host_async(&[b0], &r0.stream)?;
                    df0.scratch.q_pos0_dev.copy_from_host_async(&[p0], &r0.stream)?;
                    d0_s0.launch(&r0.stream)?;
                    unsafe {
                        catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.out_tok_host.host_ptr as *mut c_void, df0.scratch.draft_ids.ptr, k_steps * 4, r0.stream.raw), "b2 d0")?;
                    }
                    let qt1 = [b1, DF_MASK_TOKEN_ID, DF_MASK_TOKEN_ID, DF_MASK_TOKEN_ID];
                    df0.scratch.q_tok_ids.copy_from_host_async(&qt1, &r0.stream)?;
                    df0.scratch.anchor_id.copy_from_host_async(&[b1], &r0.stream)?;
                    df0.scratch.q_pos0_dev.copy_from_host_async(&[p1], &r0.stream)?;
                    d0_s1.launch(&r0.stream)?;
                    unsafe {
                        catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.out_tok_host.host_ptr.add(4) as *mut c_void, df0.scratch.draft_ids.ptr, k_steps * 4, r0.stream.raw), "b2 d1")?;
                    }
                    r0.stream.sync()?;
                    d0_buf.copy_from_slice(&r0.out_tok_host.as_slice()[0..3]);
                    d1_buf.copy_from_slice(&r0.out_tok_host.as_slice()[4..7]);
                    Ok(())
                })();
                bd_ref.wait();
                r0_d_res?;
                if let Some(e) = err_ref.lock().unwrap().take() { return Err(e); }

                // 2. Verify BOTH sequences in ONE M=8 CUDA graph pass!
                *cmd_ref.lock().unwrap() = Cmd2::Round { b0, p0, ctx0, b1, p1, ctx1, drafts0: d0_buf, drafts1: d1_buf, phase: 1, m0: 0, m1: 0 };
                bs_ref.wait();
                let r0_v_res = (|| -> Result<(), String> {
                    let t0 = [b0, d0_buf[0], d0_buf[1], d0_buf[2]];
                    let t1 = [b1, d1_buf[0], d1_buf[1], d1_buf[2]];
                    upload_batch2_dynamic(r0, &t0, p0, ctx0, &bt0, &t1, p1, ctx1, &bt1)?;
                    if is_both_greedy {
                        va0.launch(&r0.stream)?;
                        unsafe {
                            catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.out_tok_host.host_ptr as *mut c_void, r0.scratch.out_tok_ids.ptr, 8 * 4, r0.stream.raw), "b2v0 tgt")?;
                        }
                    } else {
                        vl0.launch(&r0.stream)?;
                        unsafe {
                            catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.lm_gmax_host.host_ptr as *mut c_void, r0.scratch.lm_gmax.ptr, 8 * 4, r0.stream.raw), "b2v0 gm")?;
                            catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.lm_se_host.host_ptr as *mut c_void, r0.scratch.lm_loc_sumexp.ptr, 8 * 4, r0.stream.raw), "b2v0 se")?;
                            catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.lm_cnt_host.host_ptr as *mut c_void, r0.scratch.lm_cand_counts.ptr, 8 * 4, r0.stream.raw), "b2v0 cnt")?;
                        }
                    }
                    r0.stream.sync()?;
                    if is_both_greedy {
                        tgt_buf.copy_from_slice(&r0.out_tok_host.as_slice()[..8]);
                    } else {
                        gm0.copy_from_slice(&r0.lm_gmax_host.as_slice()[..8]);
                        se0.copy_from_slice(&r0.lm_se_host.as_slice()[..8]);
                        cnt0.copy_from_slice(&r0.lm_cnt_host.as_slice()[..8]);
                    }
                    Ok(())
                })();
                bd_ref.wait();
                r0_v_res?;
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
                    *cmd_ref.lock().unwrap() = Cmd2::Round { b0, p0, ctx0, b1, p1, ctx1, drafts0: d0_buf, drafts1: d1_buf, phase: 2, m0: 0, m1: 0 };
                    bs_ref.wait();
                    let mut ov0 = false;
                    let r0_rf_res = (|| -> Result<Vec<Vec<(i32, f32)>>, String> {
                        for row in 0..8 {
                            let c0 = cnt0[row] as usize;
                            if c0 > LM_FILTER_MAX_CANDS { ov0 = true; }
                            else if c0 > 0 {
                                let off = (row * LM_FILTER_MAX_CANDS * 4) as u64;
                                unsafe {
                                    catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.lm_cids_host.host_ptr.add(row * LM_FILTER_MAX_CANDS) as *mut c_void, r0.scratch.lm_cand_ids.ptr + off, c0 * 4, r0.stream.raw), "b2 cids0")?;
                                    catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.lm_cvals_host.host_ptr.add(row * LM_FILTER_MAX_CANDS) as *mut c_void, r0.scratch.lm_cand_vals.ptr + off, c0 * 4, r0.stream.raw), "b2 cvals0")?;
                                }
                            }
                        }
                        r0.stream.sync()?;
                        let ci = r0.lm_cids_host.as_slice();
                        let cv = r0.lm_cvals_host.as_slice();
                        let mut rows0 = Vec::with_capacity(8);
                        for row in 0..8 {
                            let c0 = cnt0[row] as usize;
                            if c0 > 0 && c0 <= LM_FILTER_MAX_CANDS {
                                let base = row * LM_FILTER_MAX_CANDS;
                                let mut v = Vec::with_capacity(c0);
                                for j in 0..c0 { v.push((ci[base + j], cv[base + j])); }
                                rows0.push(v);
                            } else { rows0.push(Vec::new()); }
                        }
                        Ok(rows0)
                    })();
                    bd_ref.wait();
                    let rows0 = r0_rf_res?;
                    if let Some(e) = err_ref.lock().unwrap().take() { return Err(e); }
                    let (se1, cnt1, rows1) = {
                        let mut g = filt_ref.lock().unwrap();
                        (g.0, g.1, std::mem::take(&mut g.2))
                    };
                    let ov = ov0 || (0..8).any(|row| (cnt1[row] as usize) > LM_FILTER_MAX_CANDS);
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
                        *cmd_ref.lock().unwrap() = Cmd2::Round { b0, p0, ctx0, b1, p1, ctx1, drafts0: d0_buf, drafts1: d1_buf, phase: 3, m0: 0, m1: 0 };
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

                // 3. Enqueue Commit BOTH slots + push BOTH DFlash2 KV caches asynchronously while CPU emits SSE deltas!
                *cmd_ref.lock().unwrap() = Cmd2::Round { b0, p0, ctx0, b1, p1, ctx1, drafts0: d0_buf, drafts1: d1_buf, phase: 4, m0, m1 };
                bs_ref.wait();
                let r0_enq_res = (|| -> Result<(), String> {
                    let n0 = m0 + 1;
                    let n1 = m1 + 1;
                    let mut cpos = [0i32; 8];
                    for j in 0..n0 { cpos[j] = p0 + (j as i32); }
                    for j in 0..n1 { cpos[4 + j] = p1 + (j as i32); }
                    r0.commit_spec_state_batch2(0, m0, 1, m1, m_ver)?;
                    df0.scratch.ctx_pos.copy_from_host_async(&cpos, &r0.stream)?;
                    catrt_model::dflash::enqueue_push_context_kv(&r0.kernels, &r0.stream, df0, df0.scratch.kv_cache_5l.ptr, 0, 0, n0 as i32)?;
                    catrt_model::dflash::enqueue_push_context_kv(&r0.kernels, &r0.stream, df0, df0.scratch.kv_cache_5l_b2.ptr, 4, 4, n1 as i32)?;
                    r0.scratch.peer_flag.zero_async(&r0.stream)
                })();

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

                let r0_sync_res = if r0_enq_res.is_ok() { r0.stream.sync() } else { r0_enq_res };
                bd_ref.wait();
                r0_sync_res?;
                if let Some(e) = err_ref.lock().unwrap().take() { return Err(e); }

                if !finished_out.is_empty() { break; }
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
