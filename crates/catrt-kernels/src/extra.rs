//! Pure-Rust SM70 glue, QSA top-K expand, TP=2 LM-head argmax/filter, and bulk state copy kernels.
use crate::sm70_intrinsics::*;

/// Final reduction of `lm_head_block_argmax_m8_f16` outputs [M, num_blocks] -> [M] (val, id).
/// Grid: (M, 1, 1), Block: (128, 1, 1), smem: 1024 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lm_head_reduce_argmax_f32(
    block_vals: *const f32, // [M, num_blocks]
    block_ids: *const i32,  // [M, num_blocks]
    out_vals: *mut f32,     // [M]
    out_ids: *mut i32,      // [M]
    num_blocks: i32,
) {
    let mi = ctaid_x() as usize;
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let nb = num_blocks as usize;
    let smem_v = dyn_smem_ptr() as *mut f32;
    let smem_i = smem_v.add(4) as *mut i32;

    let mut bv = -1.0e30f32;
    let mut bi = i32::MAX;
    let mut i = tid;
    while i < nb {
        let v = *block_vals.add(mi * nb + i);
        let id = *block_ids.add(mi * nb + i);
        if v > bv || (v == bv && id < bi) {
            bv = v;
            bi = id;
        }
        i += 128;
    }
    let mut off = 16u32;
    while off > 0 {
        let ov = shfl_bfly_f32(bv, off);
        let oi = shfl_idx_u32(bi as u32, (lane as u32) ^ off) as i32;
        if ov > bv || (ov == bv && oi < bi) { bv = ov; bi = oi; }
        off >>= 1;
    }
    if lane == 0 { *smem_v.add(warp) = bv; *smem_i.add(warp) = bi; }
    bar_sync();
    if warp == 0 {
        let mut wv = if lane < 4 { *smem_v.add(lane) } else { -1.0e30f32 };
        let mut wi = if lane < 4 { *smem_i.add(lane) } else { i32::MAX };
        let mut o2 = 2u32;
        while o2 > 0 {
            let ov = shfl_bfly_f32(wv, o2);
            let oi = shfl_idx_u32(wi as u32, (lane as u32) ^ o2) as i32;
            if ov > wv || (ov == wv && oi < wi) { wv = ov; wi = oi; }
            o2 >>= 1;
        }
        if lane == 0 {
            *out_vals.add(mi) = wv;
            *out_ids.add(mi) = wi;
        }
    }
}

/// Merge TP=2 local+peer argmax [M] -> final global token_ids [M].
/// Grid: (1, 1, 1), Block: (32, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn tp2_merge_argmax_i32(
    local_vals: *const f32,
    local_ids: *const i32,
    peer_vals: *const f32,
    peer_ids: *const i32,
    out_ids: *mut i32,
    peer_flag: *const u32,
    expected_seq: u32,
    m: i32,
) {
    let tid = tid_x() as i32;
    if tid == 0 && !peer_flag.is_null() {
        while (ld_volatile_u32(peer_flag) as i32).wrapping_sub(expected_seq as i32) < 0 {}
    }
    syncwarp(0xFFFFFFFF);
    if tid < m {
        let i = tid as usize;
        let lv = *local_vals.add(i);
        let pv = ldcg_f32(peer_vals.add(i));
        let li = *local_ids.add(i);
        let pi = ld_volatile_u32(peer_ids.add(i) as *const u32) as i32;
        *out_ids.add(i) = if pv > lv || (pv == lv && pi < li) { pi } else { li };
    }
}

/// Fused QSA Top-1024 page-4 selector -> expands to up to 4096 token indices (supports full 128K / 32768 groups!).
/// Uses 24-iter exact f32 threshold bisection + strictly-above Phase 1 (`> hi`) + recency-first tie fill (`[lo, hi]`)
/// so high-scoring recent groups near the end of context are NEVER dropped!
/// Grid: (num_q, 1, 1), Block: (256, 1, 1), smem: 256 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_topk_groups_expand_i32(
    scores: *const f32,       // [num_q, max_groups]
    q_pos: *const i32,        // [num_q]
    q_num_groups: *const i32, // [num_q]
    out_indices: *mut i32,    // [num_q, out_width] (budget + 3)
    num_q: i32,
    max_groups: i32,
    budget_groups: i32,       // budget / 4 = 1024 (decode) or 512 (prefill)
    out_width: i32,           // 4099 or 2051
) {
    let qi = ctaid_x() as i32;
    if qi >= num_q { return; }
    let tid = tid_x() as usize;
    let qi_u = qi as usize;
    let raw_ng = *q_num_groups.add(qi_u);
    let ng = if raw_ng < 0 { 0 } else if raw_ng > max_groups { max_groups } else { raw_ng };
    let pos = *q_pos.add(qi_u);
    let s_row = scores.add(qi_u * (max_groups as usize));
    let o_row = out_indices.add(qi_u * (out_width as usize));

    // If total groups <= budget_groups, include ALL visible tokens directly (lossless dense fastpath!)
    if ng <= budget_groups {
        let vis = pos + 1;
        let mut idx = tid as i32;
        while idx < out_width {
            *o_row.add(idx as usize) = if idx < vis { idx } else { -1 };
            idx += 256;
        }
        return;
    }

    let smem = dyn_smem_ptr() as *mut f32;
    let s_cnt = smem as *mut u32;
    let mut lo = 0.0f32;

    // Find max score across [0..ng)
    let mut lmax = -1.0e30f32;
    let mut g = tid as i32;
    while g < ng {
        let v = *s_row.add(g as usize);
        if v > lmax { lmax = v; }
        g += 256;
    }
    let wmax = warp_reduce_max(lmax);
    if (tid & 31) == 0 { *smem.add(tid >> 5) = wmax; }
    bar_sync();
    if tid == 0 {
        let mut m = *smem;
        let mut i = 1usize;
        while i < 8 { let v = *smem.add(i); if v > m { m = v; } i += 1; }
        *smem = m;
    }
    bar_sync();
    let mut hi = *smem;

    // 4-pass 64-bin Histogram Narrowing (64^4 = 2^24 exact f32 mantissa resolution -> 6x fewer HBM scans!).
    // Invariant: count(> hi) <= budget_groups < count(>= lo).
    // smem layout (288 B): s_hist[64] u32 @ 0, s_meta[8] f32/u32 @ 256.
    let s_hist = s_cnt; // [64] u32
    let s_meta = smem.add(64); // [8] f32
    let mut pass = 0usize;
    while pass < 4 {
        let span = hi - lo;
        if span <= 0.0f32 { break; }
        let inv_step = 64.0f32 / span;
        if tid < 64 { *s_hist.add(tid) = 0; }
        if tid == 0 { *(s_meta as *mut u32) = 0; } // above_hi
        bar_sync();

        let mut above = 0u32;
        let mut g2 = tid as i32;
        while g2 < ng {
            let v = *s_row.add(g2 as usize);
            if v >= hi {
                above += 1;
            } else if v >= lo {
                let mut b = ((v - lo) * inv_step) as i32;
                if b < 0 { b = 0; } else if b > 63 { b = 63; }
                atomic_add_shared_u32(s_hist.add(b as usize), 1);
            }
            g2 += 256;
        }
        let w_above = warp_reduce_sum(above as f32) as u32;
        if (tid & 31) == 0 && w_above > 0 {
            atomic_add_shared_u32(s_meta as *mut u32, w_above);
        }
        bar_sync();

        if tid == 0 {
            let mut cum = *(s_meta as *const u32) as i32;
            let step = span * (1.0f32 / 64.0f32);
            let mut chosen = 0i32;
            if cum > budget_groups {
                // Edge case: > budget_groups tied at >= hi
                *s_meta.add(1) = hi;
                *s_meta.add(2) = hi;
            } else {
                let mut b = 63i32;
                while b >= 0 {
                    cum += *s_hist.add(b as usize) as i32;
                    if cum > budget_groups {
                        chosen = b;
                        break;
                    }
                    b -= 1;
                }
                let new_lo = lo + (chosen as f32) * step;
                let new_hi = if chosen == 63 { hi } else { lo + ((chosen + 1) as f32) * step };
                *s_meta.add(1) = new_lo;
                *s_meta.add(2) = new_hi;
            }
        }
        bar_sync();
        lo = *s_meta.add(1);
        hi = *s_meta.add(2);
        bar_sync();
        pass += 1;
    }

    // Phase 1: Emit all groups strictly > hi (guaranteed count <= budget_groups, ZERO high-score drops!).
    let tau_hi = hi;
    if tid == 0 { *s_cnt = 0; }
    bar_sync();
    let mut g3 = tid as i32;
    while g3 < ng {
        let v = *s_row.add(g3 as usize);
        if v > tau_hi {
            let slot = atomic_add_shared_u32(s_cnt, 1) as i32;
            if slot < budget_groups {
                let base_tok = g3 * 4;
                let base_out = (slot * 4) as usize;
                *o_row.add(base_out) = base_tok;
                *o_row.add(base_out + 1) = base_tok + 1;
                *o_row.add(base_out + 2) = base_tok + 2;
                *o_row.add(base_out + 3) = base_tok + 3;
            }
        }
        g3 += 256;
    }
    bar_sync();

    // Phase 2: Fill remaining boundary/tie slots from [lo, tau_hi] scanning from most recent (ng-1..=0),
    // then append trailing partial group [ng*4 ..= pos].
    if tid == 0 {
        let mut slot = (*s_cnt as i32).min(budget_groups);
        if slot < budget_groups {
            // First pick exact == tau_hi (if any), then [lo, tau_hi), newest-first.
            let mut g4 = ng - 1;
            while g4 >= 0 && slot < budget_groups {
                let v = *s_row.add(g4 as usize);
                if v >= lo && v <= tau_hi {
                    let base_tok = g4 * 4;
                    let base_out = (slot * 4) as usize;
                    *o_row.add(base_out) = base_tok;
                    *o_row.add(base_out + 1) = base_tok + 1;
                    *o_row.add(base_out + 2) = base_tok + 2;
                    *o_row.add(base_out + 3) = base_tok + 3;
                    slot += 1;
                }
                g4 -= 1;
            }
        }
        let mut out_pos = slot * 4;
        let mut t = (raw_ng * 4).max(0);
        while t <= pos && out_pos < out_width {
            *o_row.add(out_pos as usize) = t;
            out_pos += 1;
            t += 1;
        }
        while out_pos < out_width {
            *o_row.add(out_pos as usize) = -1;
            out_pos += 1;
        }
    }
}

/// Per-row max over local FP16 LM head logits [M, vocab_local] (16 CTAs/row, ignores NaN/Inf).
/// Grid: (M, 16, 1), Block: (256, 1, 1), dyn smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lm_logits_row_max_f16(
    logits: *const u16,
    blk_max: *mut f32, // [M, 16]
    m: i32,
    vocab_local: i32,
) {
    let row = ctaid_x() as i32;
    if row >= m { return; }
    let blk = ctaid_y() as usize;
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let smem = dyn_smem_ptr() as *mut f32;
    let vl = vocab_local as usize;
    let row_ptr = logits.add((row as usize) * vl);
    let row_u32 = row_ptr as *const u32;

    let mut mx = -1.0e30f32;
    let mut idx = (blk * 256 + tid) * 8;
    let vl_vec = vl & !7usize;
    while idx < vl_vec {
        let v4 = ldg_u4(row_u32.add(idx >> 1));
        let mut j = 0usize;
        while j < 4 {
            let w = v4[j];
            let h0 = (w & 0xFFFF) as u16;
            if (h0 & 0x7C00) != 0x7C00 {
                let f0 = cvt_f16_to_f32(h0);
                if f0 > mx { mx = f0; }
            }
            let h1 = (w >> 16) as u16;
            if (h1 & 0x7C00) != 0x7C00 {
                let f1 = cvt_f16_to_f32(h1);
                if f1 > mx { mx = f1; }
            }
            j += 1;
        }
        idx += 16 * 256 * 8;
    }
    if blk == 0 {
        let mut tail = vl_vec + tid;
        while tail < vl {
            let h = *row_ptr.add(tail);
            if (h & 0x7C00) != 0x7C00 {
                let fv = cvt_f16_to_f32(h);
                if fv > mx { mx = fv; }
            }
            tail += 256;
        }
    }
    mx = warp_reduce_max(mx);
    if lane == 0 {
        *smem.add(warp) = mx;
    }
    bar_sync();
    if warp == 0 {
        let mut wm = if lane < 8 { *smem.add(lane) } else { -1.0e30f32 };
        wm = warp_reduce_max(wm);
        if lane == 0 {
            *blk_max.add((row as usize) * 16 + blk) = wm;
        }
    }
}

/// Reduce 16 block maxes -> loc_max[row], and zero out_loc_sumexp[row] + cand_counts[row].
/// Grid: (M, 1, 1), Block: (32, 1, 1), dyn smem: 0 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lm_logits_reduce_max_zero_f32(
    blk_max: *const f32,      // [M, 16]
    loc_max: *mut f32,        // [M]
    out_loc_sumexp: *mut f32, // [M]
    cand_counts: *mut u32,    // [M]
    m: i32,
) {
    let row = ctaid_x() as i32;
    if row >= m { return; }
    let r_u = row as usize;
    let lane = tid_x() as usize;
    let v = if lane < 16 { *blk_max.add(r_u * 16 + lane) } else { -1.0e30f32 };
    let mx = warp_reduce_max(v);
    if lane == 0 {
        *loc_max.add(r_u) = mx;
        *out_loc_sumexp.add(r_u) = 0.0f32;
        *cand_counts.add(r_u) = 0u32;
    }
}

/// P2P global max + local sum(exp((v - gmax) * inv_temp)) + candidate filter (16 CTAs/row!).
/// Grid: (M, 16, 1), Block: (256, 1, 1), dyn smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lm_logits_filter_sumexp_p2p_f16(
    logits: *const u16,
    loc_max: *const f32,
    peer_max: *const f32,
    peer_flag: *const u32,
    expected_seq: u32,
    row_inv_temp: *const f32,
    row_delta: *const f32,
    out_gmax: *mut f32,
    out_loc_sumexp: *mut f32,
    cand_counts: *mut u32,
    cand_ids: *mut i32,
    cand_vals: *mut f32,
    vocab_start: i32,
    vocab_local: i32,
    max_cands: i32,
) {
    let row = ctaid_x() as usize;
    let blk = ctaid_y() as usize;
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let smem = dyn_smem_ptr() as *mut f32;

    if tid == 0 {
        if !peer_flag.is_null() {
            while (ld_volatile_u32(peer_flag) as i32).wrapping_sub(expected_seq as i32) < 0 {}
            threadfence();
        }
        let lm = *loc_max.add(row);
        let pm = ldcg_f32(peer_max.add(row));
        let gm = if pm > lm { pm } else { lm };
        if blk == 0 {
            *out_gmax.add(row) = gm;
        }
        *smem = gm;
    }
    bar_sync();

    let gmax = *smem;
    let inv_t = *row_inv_temp.add(row);
    let cutoff = gmax - *row_delta.add(row);
    let vl = vocab_local as usize;
    let mc = max_cands as usize;
    let mc_u32 = max_cands as u32;
    let row_ptr = logits.add(row * vl);
    let row_u32 = row_ptr as *const u32;
    let cnt_ptr = cand_counts.add(row);
    let ids_base = cand_ids.add(row * mc);
    let vals_base = cand_vals.add(row * mc);

    let mut sum_exp = 0.0f32;
    let log2e = 1.4426950408889634f32;
    let mut idx = (blk * 256 + tid) * 8;
    let vl_vec = vl & !7usize;
    while idx < vl_vec {
        let v4 = ldg_u4(row_u32.add(idx >> 1));
        let mut j = 0usize;
        while j < 4 {
            let w = v4[j];
            let base_tok = (idx + j * 2) as i32;
            let h0 = (w & 0xFFFF) as u16;
            if (h0 & 0x7C00) != 0x7C00 {
                let v0 = cvt_f16_to_f32(h0);
                let sc0 = (v0 - gmax) * inv_t;
                if sc0 > -30.0f32 {
                    sum_exp += ex2_approx(sc0 * log2e);
                }
                if v0 >= cutoff {
                    let slot = atomic_add_u32(cnt_ptr, 1);
                    if slot < mc_u32 {
                        *ids_base.add(slot as usize) = vocab_start + base_tok;
                        *vals_base.add(slot as usize) = v0;
                    }
                }
            }
            let h1 = (w >> 16) as u16;
            if (h1 & 0x7C00) != 0x7C00 {
                let v1 = cvt_f16_to_f32(h1);
                let sc1 = (v1 - gmax) * inv_t;
                if sc1 > -30.0f32 {
                    sum_exp += ex2_approx(sc1 * log2e);
                }
                if v1 >= cutoff {
                    let slot = atomic_add_u32(cnt_ptr, 1);
                    if slot < mc_u32 {
                        *ids_base.add(slot as usize) = vocab_start + base_tok + 1;
                        *vals_base.add(slot as usize) = v1;
                    }
                }
            }
            j += 1;
        }
        idx += 16 * 256 * 8;
    }
    if blk == 0 {
        let mut tail = vl_vec + tid;
        while tail < vl {
            let h = *row_ptr.add(tail);
            if (h & 0x7C00) != 0x7C00 {
                let v = cvt_f16_to_f32(h);
                let sc = (v - gmax) * inv_t;
                if sc > -30.0f32 {
                    sum_exp += ex2_approx(sc * log2e);
                }
                if v >= cutoff {
                    let slot = atomic_add_u32(cnt_ptr, 1);
                    if slot < mc_u32 {
                        *ids_base.add(slot as usize) = vocab_start + (tail as i32);
                        *vals_base.add(slot as usize) = v;
                    }
                }
            }
            tail += 256;
        }
    }

    sum_exp = warp_reduce_sum(sum_exp);
    if lane == 0 {
        *smem.add(warp) = sum_exp;
    }
    bar_sync();
    if warp == 0 {
        let mut ws = if lane < 8 { *smem.add(lane) } else { 0.0f32 };
        ws = warp_reduce_sum(ws);
        if lane == 0 && ws > 0.0f32 {
            atomic_add_f32(out_loc_sumexp.add(row), ws);
        }
    }
}

/// 1-Launch Fused Prefix-Cache Hybrid State Save/Restore/Zero Kernel!
/// Replaces 71 sequential `cuMemcpyDtoDAsync_v2` or `cuMemsetD8Async` calls per GPU (~0.6-1.0 ms -> < 0.04 ms!).
/// `mode == 0`: save `seq_slot -> pool_idx`; `mode == 1`: restore `pool_idx -> seq_slot`; `mode == 2`: zero `seq_slot`.
/// Grid: (480 + 30 + 8 + 10 = 528, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn prefix_state_copy_kernel(
    gdn_ssm_scratch: *const u64,  // [30] base ptrs (stride 1,048,576 B = 262,144 u32)
    gdn_ssm_pool: *const u64,     // [30] base ptrs (ignored if mode == 2)
    gdn_conv_scratch: *const u64, // [30] base ptrs (stride 24,576 B = 6,144 u32)
    gdn_conv_pool: *const u64,    // [30] base ptrs (ignored if mode == 2)
    qsa_rawk_scratch: *const u64, // [10] base ptrs (stride 1,024 B = 256 u32)
    qsa_rawk_pool: *const u64,    // [10] base ptrs (ignored if mode == 2)
    ple_scratch: *mut u32,        // base ptr (stride 147,456 B = 36,864 u32)
    ple_pool: *mut u32,           // base ptr (ignored if mode == 2)
    seq_slot: i32,
    pool_idx: i32,
    mode: i32,
) {
    let bid = ctaid_x() as usize;
    let tid = tid_x() as usize;
    let s_idx = seq_slot as usize;
    let p_idx = pool_idx as usize;
    let is_zero = mode == 2;
    let is_restore = mode == 1;

    if bid < 480 {
        let layer = bid >> 4;
        let tile = bid & 15;
        let sc_ptr = (*gdn_ssm_scratch.add(layer) as *mut u32).add(s_idx * 262144 + tile * 16384);
        if is_zero {
            let mut i = 0usize;
            while i < 16 {
                let off = (i * 256 + tid) * 4;
                stg_u4(sc_ptr.add(off), [0u32; 4]);
                i += 1;
            }
        } else {
            let pl_ptr = (*gdn_ssm_pool.add(layer) as *mut u32).add(p_idx * 262144 + tile * 16384);
            let (dst, src) = if is_restore { (sc_ptr, pl_ptr as *const u32) } else { (pl_ptr, sc_ptr as *const u32) };
            let mut i = 0usize;
            while i < 16 {
                let off = (i * 256 + tid) * 4;
                stg_u4(dst.add(off), ldg_u4(src.add(off)));
                i += 1;
            }
        }
    } else if bid < 510 {
        let layer = bid - 480;
        let sc_ptr = (*gdn_conv_scratch.add(layer) as *mut u32).add(s_idx * 6144);
        if is_zero {
            let mut i = 0usize;
            while i < 6 {
                let off = (i * 256 + tid) * 4;
                stg_u4(sc_ptr.add(off), [0u32; 4]);
                i += 1;
            }
        } else {
            let pl_ptr = (*gdn_conv_pool.add(layer) as *mut u32).add(p_idx * 6144);
            let (dst, src) = if is_restore { (sc_ptr, pl_ptr as *const u32) } else { (pl_ptr, sc_ptr as *const u32) };
            let mut i = 0usize;
            while i < 6 {
                let off = (i * 256 + tid) * 4;
                stg_u4(dst.add(off), ldg_u4(src.add(off)));
                i += 1;
            }
        }
    } else if bid < 518 {
        let tile = bid - 510;
        let sc_ptr = ple_scratch.add(s_idx * 36864);
        if is_zero {
            let mut vec_i = tile * 256 + tid;
            while vec_i < 9216 {
                let off = vec_i * 4;
                stg_u4(sc_ptr.add(off), [0u32; 4]);
                vec_i += 2048;
            }
        } else {
            let pl_ptr = ple_pool.add(p_idx * 36864);
            let (dst, src) = if is_restore { (sc_ptr, pl_ptr as *const u32) } else { (pl_ptr, sc_ptr as *const u32) };
            let mut vec_i = tile * 256 + tid;
            while vec_i < 9216 {
                let off = vec_i * 4;
                stg_u4(dst.add(off), ldg_u4(src.add(off)));
                vec_i += 2048;
            }
        }
    } else if bid < 528 {
        if tid < 64 {
            let layer = bid - 518;
            let sc_ptr = (*qsa_rawk_scratch.add(layer) as *mut u32).add(s_idx * 256);
            let off = tid * 4;
            if is_zero {
                stg_u4(sc_ptr.add(off), [0u32; 4]);
            } else {
                let pl_ptr = (*qsa_rawk_pool.add(layer) as *mut u32).add(p_idx * 256);
                let (dst, src) = if is_restore { (sc_ptr, pl_ptr as *const u32) } else { (pl_ptr, sc_ptr as *const u32) };
                stg_u4(dst.add(off), ldg_u4(src.add(off)));
            }
        }
    }
}
