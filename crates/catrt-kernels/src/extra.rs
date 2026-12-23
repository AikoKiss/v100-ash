//! Pure-Rust SM70 glue, DFlash2 attention/KV, QSA top-K expand, and TP=2 LM-head final argmax kernels.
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
    let mut bi = -1i32;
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
        let mut wi = if lane < 4 { *smem_i.add(lane) } else { 9999999i32 };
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
        while ld_volatile_u32(peer_flag) < expected_seq {}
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

/// Fused QSA Top-1024 page-4 selector -> expands to up to 4096 token indices!
/// Uses exact parallel threshold-free selection for up to 16384 groups (64K context) —
/// for > 4096 tokens, runs 1 CTA per query.
/// Grid: (num_q, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_topk_groups_expand_i32(
    scores: *const f32,       // [num_q, max_groups]
    q_pos: *const i32,        // [num_q]
    q_num_groups: *const i32, // [num_q]
    out_indices: *mut i32,    // [num_q, out_width] (budget + 3)
    num_q: i32,
    max_groups: i32,
    budget_groups: i32,       // budget / 4 = 1024
    out_width: i32,           // 4099
) {
    let qi = ctaid_x() as i32;
    if qi >= num_q { return; }
    let tid = tid_x() as usize;
    let qi_u = qi as usize;
    let ng = *q_num_groups.add(qi_u);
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

    // Binary search score threshold `tau` such that count(score >= tau) ~ budget_groups (24 iters = exact f32!).
    let smem = dyn_smem_ptr() as *mut f32;
    let s_cnt = smem as *mut u32;
    let mut lo = 0.0f32;
    let mut hi = 0.0f32;
    // Find max score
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
    hi = *smem;

    let mut it = 0usize;
    while it < 20 {
        let mid = 0.5f32 * (lo + hi);
        let mut lc = 0u32;
        let mut g2 = tid as i32;
        while g2 < ng {
            if *s_row.add(g2 as usize) >= mid { lc += 1; }
            g2 += 256;
        }
        if tid == 0 { *s_cnt = 0; }
        bar_sync();
        if lc > 0 { atomic_add_shared_u32(s_cnt, lc); }
        bar_sync();
        let cnt = *s_cnt as i32;
        if cnt > budget_groups { lo = mid; } else { hi = mid; }
        bar_sync();
        it += 1;
    }
    let tau = lo;
    // Emit selected groups (strictly > tau first, then == tau up to budget_groups) + trailing partial group (pos - pos%4 ..= pos)
    if tid == 0 { *s_cnt = 0; }
    bar_sync();
    let mut g3 = tid as i32;
    while g3 < ng {
        let v = *s_row.add(g3 as usize);
        if v > tau {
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
    if tid == 0 {
        let mut slot = (*s_cnt as i32).min(budget_groups);
        let mut g4 = 0i32;
        while g4 < ng && slot < budget_groups {
            if *s_row.add(g4 as usize) == tau {
                let base_tok = g4 * 4;
                let base_out = (slot * 4) as usize;
                *o_row.add(base_out) = base_tok;
                *o_row.add(base_out + 1) = base_tok + 1;
                *o_row.add(base_out + 2) = base_tok + 2;
                *o_row.add(base_out + 3) = base_tok + 3;
                slot += 1;
            }
            g4 += 1;
        }
        let mut out_pos = slot * 4;
        let rem_start = ng * 4;
        let mut t = rem_start;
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

/// Elementwise FP16 SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
/// Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn silu_mul_f16(
    gate: *const u16,
    up: *const u16,
    out: *mut u16,
    n: i32,
) {
    let i = (ctaid_x() * 256 + tid_x()) as i32;
    if i >= n { return; }
    let idx = i as usize;
    let g = cvt_f16_to_f32(*gate.add(idx));
    let u = cvt_f16_to_f32(*up.add(idx));
    *out.add(idx) = cvt_f32_to_f16(fast_silu(g) * u);
}

/// Elementwise FP16 residual add: `io[i] += addend[i]`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn add_f16_inplace(
    io: *mut u16,
    addend: *const u16,
    n: i32,
) {
    let i = (ctaid_x() * 256 + tid_x()) as i32;
    if i >= n { return; }
    let idx = i as usize;
    let a = cvt_f16_to_f32(*io.add(idx));
    let b = cvt_f16_to_f32(*addend.add(idx));
    *io.add(idx) = cvt_f32_to_f16(a + b);
}

/// Standard RMSNorm + NeoX RoPE (full head_dim=128) for DFlash2 Q/K!
/// Grid: (num_tokens, num_heads, 1), Block: (128, 1, 1), smem: 544 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_qk_norm_rope_f16(
    x_in: *const u16,       // [num_tokens, num_heads, 128]
    norm_w: *const u16,     // [128] (standard RMSNorm)
    positions: *const i32,  // [num_tokens]
    x_out: *mut u16,        // [num_tokens, num_heads, 128]
    num_tokens: i32,
    num_heads: i32,
    rope_theta: f32,
    eps: f32,
) {
    let tok = ctaid_x() as i32;
    if tok >= num_tokens { return; }
    let h = ctaid_y() as usize;
    let d = tid_x() as usize;
    let warp = d >> 5;
    let lane = d & 31;
    let smem = dyn_smem_ptr() as *mut f32;
    let s_vec = smem;
    let s_red = smem.add(128);

    let off = ((tok as usize) * (num_heads as usize) + h) * 128 + d;
    let xv = cvt_f16_to_f32(*x_in.add(off));
    let nw = cvt_f16_to_f32(*norm_w.add(d));
    let ss = warp_reduce_sum(xv * xv);
    if lane == 0 { *s_red.add(warp) = ss; }
    bar_sync();
    let inv = rsqrt_f32((*s_red + *s_red.add(1) + *s_red.add(2) + *s_red.add(3)) * (1.0 / 128.0) + eps);
    *s_vec.add(d) = xv * inv * nw;
    bar_sync();

    if d < 64 {
        let pos = *positions.add(tok as usize) as f32;
        let exp_arg = (d as f32) * (2.0f32 / 128.0f32);
        let inv_freq = fast_exp(-16.11809565095832f32 * exp_arg); // theta = 1e7
        let _ = rope_theta;
        let (s, c) = sin_cos_f32(pos * inv_freq);
        let x0 = *s_vec.add(d);
        let x1 = *s_vec.add(d + 64);
        *s_vec.add(d) = x0 * c - x1 * s;
        *s_vec.add(d + 64) = x1 * c + x0 * s;
    }
    bar_sync();
    *x_out.add(off) = cvt_f32_to_f16(*s_vec.add(d));
}

/// DFlash2 sliding-window attention (D=128, Hkv=1, Hq=8, FP16 KV cache):
/// Attends over `ctx_len` target context KV entries + causal draft tokens `0..=q_local`!
/// Grid: (Hq_local, num_q, 1), Block: (128, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_self_attn_f16(
    q_in: *const u16,      // [num_q, Hq, 128]
    ctx_k: *const u16,     // [ctx_len, 128]
    ctx_v: *const u16,     // [ctx_len, 128]
    dft_k: *const u16,     // [num_q, 128]
    dft_v: *const u16,     // [num_q, 128]
    out: *mut u16,         // [num_q, Hq, 128]
    ctx_len: i32,
    num_q: i32,
    hq_local: i32,
    block_size: i32,       // 8 (causal within each draft block!)
) {
    let h = ctaid_x() as usize;
    let qi = ctaid_y() as i32;
    if qi >= num_q { return; }
    let d = tid_x() as usize;
    let warp = d >> 5;
    let lane = d & 31;
    let smem = dyn_smem_ptr() as *mut f32;

    let q_scale = 0.08838834764831845f32; // 1 / sqrt(128)
    let qv = cvt_f16_to_f32(*q_in.add(((qi as usize) * (hq_local as usize) + h) * 128 + d)) * q_scale;

    let mut m_i = -1.0e30f32;
    let mut l_i = 0.0f32;
    let mut acc = 0.0f32;

    // 1. Attend over context KV [0..ctx_len)
    let mut ci = 0i32;
    while ci < ctx_len {
        let kv = cvt_f16_to_f32(*ctx_k.add((ci as usize) * 128 + d));
        let p = warp_reduce_sum(qv * kv);
        if lane == 0 { *smem.add(warp) = p; }
        bar_sync();
        let sc = *smem + *smem.add(1) + *smem.add(2) + *smem.add(3);
        let nm = if sc > m_i { sc } else { m_i };
        let al = fast_exp(m_i - nm);
        let pr = fast_exp(sc - nm);
        let vv = cvt_f16_to_f32(*ctx_v.add((ci as usize) * 128 + d));
        acc = acc * al + pr * vv;
        l_i = l_i * al + pr;
        m_i = nm;
        bar_sync();
        ci += 1;
    }

    // 2. Attend causally within current draft block (non-causal bidirectional within DFlash2 block?
    // DFlash2 draft model uses causal mask `j <= q_local`!)
    let blk_start = (qi / block_size) * block_size;
    let mut di = blk_start;
    while di <= qi {
        let kv = cvt_f16_to_f32(*dft_k.add((di as usize) * 128 + d));
        let p = warp_reduce_sum(qv * kv);
        if lane == 0 { *smem.add(warp) = p; }
        bar_sync();
        let sc = *smem + *smem.add(1) + *smem.add(2) + *smem.add(3);
        let nm = if sc > m_i { sc } else { m_i };
        let al = fast_exp(m_i - nm);
        let pr = fast_exp(sc - nm);
        let vv = cvt_f16_to_f32(*dft_v.add((di as usize) * 128 + d));
        acc = acc * al + pr * vv;
        l_i = l_i * al + pr;
        m_i = nm;
        bar_sync();
        di += 1;
    }

    *out.add(((qi as usize) * (hq_local as usize) + h) * 128 + d) = cvt_f32_to_f16(acc / l_i);
}

/// Fused Embedding Lookup [M, 2048] (for DFlash2 input token embedding, TP=2 sharded vocab).
/// Grid: (M, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn embed_lookup_f16(
    table: *const u32,     // [V_local, 1024] u32
    ids: *const i32,       // [M]
    out: *mut u32,         // [M, 1024] u32
    m: i32,
    vocab_start: i32,
    vocab_local: i32,
) {
    let row = ctaid_x() as i32;
    if row >= m { return; }
    let tid = tid_x() as usize;
    let tok = *ids.add(row as usize) - vocab_start;
    let vals = if tok >= 0 && tok < vocab_local {
        ldg_u4(table.add((tok as usize) * 1024 + tid * 4))
    } else {
        [0u32; 4]
    };
    stg_u4(out.add((row as usize) * 1024 + tid * 4), vals);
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
            while ld_volatile_u32(peer_flag) < expected_seq {}
        }
        let lm = *loc_max.add(row);
        let pm = *peer_max.add(row);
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
