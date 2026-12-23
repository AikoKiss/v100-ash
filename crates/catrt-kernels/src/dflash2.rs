//! Pure-Rust SM70 DFlash2 Draft Model kernels!
//! DFlash2 TP=2 shapes (5 sliding_attention layers, window=2048, D=128, Hq=8, Hkv=1, I=3072):
//!   - DFlashGroupedConv (taps=2, group_size=16, num_groups=128, block_size=8)
//!   - Fused TP=2 P2P wait+sum + conv.finish + residual + RMSNorm!
//!   - Context KV post (k_norm + NeoX RoPE 128)
//!   - CandidateSelector edge scoring ([B, k, 16, 16] with predecessor/successor codebooks rank=256)
//!   - On-GPU Greedy Speculative Rejection Sampler (zero per-round host stall!)
use crate::sm70_intrinsics::*;

/// Standard RMSNorm (non-Gemma: `x * rsqrt(var + eps) * w`).
/// Grid: (M, 1, 1), Block: (256, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rms_norm_f16(
    x: *const u32,     // [M, hidden/2] u32
    w: *const u32,     // [hidden/2] u32
    out: *mut u32,     // [M, hidden/2] u32
    m: i32,
    hidden: i32,       // 2048
    eps: f32,
) {
    let row = ctaid_x() as i32;
    if row >= m { return; }
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let h_u32 = (hidden as usize) >> 1;
    let row_off = (row as usize) * h_u32;
    let smem = dyn_smem_ptr() as *mut f32;

    let mut ss = 0.0f32;
    let mut c = tid * 4;
    while c < h_u32 {
        let v = ldg_u4(x.add(row_off + c));
        let (a0,a1)=cvt_f16x2_to_f32x2(v[0]); let (a2,a3)=cvt_f16x2_to_f32x2(v[1]);
        let (a4,a5)=cvt_f16x2_to_f32x2(v[2]); let (a6,a7)=cvt_f16x2_to_f32x2(v[3]);
        ss += a0*a0+a1*a1+a2*a2+a3*a3+a4*a4+a5*a5+a6*a6+a7*a7;
        c += 1024;
    }
    ss = warp_reduce_sum(ss);
    if lane == 0 { *smem.add(warp) = ss; }
    bar_sync();
    if warp == 0 {
        let tot = warp_reduce_sum(if lane < 8 { *smem.add(lane) } else { 0.0 });
        if lane == 0 { *smem = rsqrt_f32(tot / (hidden as f32) + eps); }
    }
    bar_sync();
    let inv = *smem;

    let mut c = tid * 4;
    while c < h_u32 {
        let v = ldg_u4(x.add(row_off + c));
        let wv = ldg_u4(w.add(c));
        let (a0,a1)=cvt_f16x2_to_f32x2(v[0]); let (a2,a3)=cvt_f16x2_to_f32x2(v[1]);
        let (a4,a5)=cvt_f16x2_to_f32x2(v[2]); let (a6,a7)=cvt_f16x2_to_f32x2(v[3]);
        let (w0,w1)=cvt_f16x2_to_f32x2(wv[0]); let (w2,w3)=cvt_f16x2_to_f32x2(wv[1]);
        let (w4,w5)=cvt_f16x2_to_f32x2(wv[2]); let (w6,w7)=cvt_f16x2_to_f32x2(wv[3]);
        stg_u4(out.add(row_off + c), [
            cvt_f32x2_to_f16x2(a0*inv*w0, a1*inv*w1),
            cvt_f32x2_to_f16x2(a2*inv*w2, a3*inv*w3),
            cvt_f32x2_to_f16x2(a4*inv*w4, a5*inv*w5),
            cvt_f32x2_to_f16x2(a6*inv*w6, a7*inv*w7),
        ]);
        c += 1024;
    }
}

/// DFlash2 Grouped Conv (taps=2, group_size=16, num_groups=128, hidden=2048).
/// Grid: (M, 8, 1), Block: (256, 1, 1) (each thread handles 1 channel `d` in 0..2048!).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_grouped_conv_f16(
    x: *const u16,        // [M, 2048] f16
    delta: *const u16,    // [M, 2, 128] f16
    base: *const u16,     // [2, 2048] f16
    out: *mut u16,        // [M, 2048] f16
    m: i32,
    block_size: i32,      // 8
) {
    let row = ctaid_x() as i32;
    let d = (ctaid_y() * 256 + tid_x()) as usize;
    if row >= m || d >= 2048 { return; }
    let r_u = row as usize;
    let g = d >> 4; // group_size = 16
    let pos_in_blk = row & (block_size - 1);

    let c0 = cvt_f16_to_f32(*base.add(d)) + cvt_f16_to_f32(*delta.add(r_u * 256 + g));
    let mut y = c0 * cvt_f16_to_f32(*x.add(r_u * 2048 + d));
    if pos_in_blk >= 1 {
        let c1 = cvt_f16_to_f32(*base.add(2048 + d)) + cvt_f16_to_f32(*delta.add(r_u * 256 + 128 + g));
        y += c1 * cvt_f16_to_f32(*x.add((r_u - 1) * 2048 + d));
    }
    *out.add(r_u * 2048 + d) = cvt_f32_to_f16(y);
}

/// FUSED DFlash2 TP=2 P2P Wait+Sum + conv.finish + residual add + RMSNorm!
/// Eliminates separate AllReduce, conv, residual, and norm launches across all 5 DFlash2 layers!
/// Grid: (M, 1, 1), Block: (256, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_p2p_conv_rmsnorm_f16(
    local_in: *const u16,   // [M, 2048] f16 (local output partial)
    peer_in: *const u16,    // [M, 2048] f16 (peer partial or null)
    delta: *const u16,      // [M, 2, 128] f16
    base: *const u16,       // [2, 2048] f16
    residual_io: *mut u16,  // [M, 2048] f16
    norm_w: *const u16,     // [2048] f16
    norm_out: *mut u16,     // [M, 2048] f16
    peer_flag: *const u32,
    expected_seq: u32,
    m: i32,
    block_size: i32,
    eps: f32,
) {
    let row = ctaid_x() as i32;
    if row >= m { return; }
    let tid = tid_x() as usize;
    if !peer_flag.is_null() {
        if tid == 0 {
            while ld_volatile_u32(peer_flag) < expected_seq {}
        }
        bar_sync();
    }

    let r_u = row as usize;
    let pos_in_blk = row & (block_size - 1);
    let warp = tid >> 5;
    let lane = tid & 31;
    let smem = dyn_smem_ptr() as *mut f32;

    let mut ss = 0.0f32;
    let mut vals = [0.0f32; 8];
    let mut i = 0usize;
    while i < 8 {
        let d = tid + i * 256;
        let g = d >> 4;
        let x_cur = cvt_f16_to_f32(*local_in.add(r_u * 2048 + d))
            + if !peer_in.is_null() { cvt_f16_to_f32(*peer_in.add(r_u * 2048 + d)) } else { 0.0 };
        let c0 = cvt_f16_to_f32(*base.add(d)) + cvt_f16_to_f32(*delta.add(r_u * 256 + g));
        let mut y = c0 * x_cur;
        if pos_in_blk >= 1 {
            let x_prv = cvt_f16_to_f32(*local_in.add((r_u - 1) * 2048 + d))
                + if !peer_in.is_null() { cvt_f16_to_f32(*peer_in.add((r_u - 1) * 2048 + d)) } else { 0.0 };
            let c1 = cvt_f16_to_f32(*base.add(2048 + d)) + cvt_f16_to_f32(*delta.add(r_u * 256 + 128 + g));
            y += c1 * x_prv;
        }
        let r_val = cvt_f16_to_f32(*residual_io.add(r_u * 2048 + d)) + y;
        let r_h = cvt_f32_to_f16(r_val);
        *residual_io.add(r_u * 2048 + d) = r_h;
        let rf = cvt_f16_to_f32(r_h);
        vals[i] = rf;
        ss += rf * rf;
        i += 1;
    }

    ss = warp_reduce_sum(ss);
    if lane == 0 { *smem.add(warp) = ss; }
    bar_sync();
    if warp == 0 {
        let tot = warp_reduce_sum(if lane < 8 { *smem.add(lane) } else { 0.0 });
        if lane == 0 { *smem = rsqrt_f32(tot * (1.0 / 2048.0) + eps); }
    }
    bar_sync();
    let inv = *smem;

    let mut i = 0usize;
    while i < 8 {
        let d = tid + i * 256;
        let nw = cvt_f16_to_f32(*norm_w.add(d));
        *norm_out.add(r_u * 2048 + d) = cvt_f32_to_f16(vals[i] * inv * nw);
        i += 1;
    }
}

/// DFlash2 CandidateSelector edge scoring:
/// `scores[b, l, p, c] = unary[b, l, c] + dot(pred[p_id] * hidden[b, l], succ[c_id])`
/// where `p_id = anchor[b]` if l==0 else `cand_ids[b, l-1, p]`, `c_id = cand_ids[b, l, c]`.
/// Grid: (steps, batch, 1), Block: (256, 1, 1) — 1 thread per (p, c) edge in 16x16!
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_score_edges_f16(
    hidden: *const u16,          // [B, steps, 256] f16
    unary_logits: *const f32,    // [B, steps, 16] f32
    pred_codebook: *const u16,   // [V, 256] f16 (replicated or TP-reduced rows)
    succ_codebook: *const u16,   // [V, 256] f16
    cand_ids: *const i32,        // [B, steps, 16] i32
    anchor_ids: *const i32,      // [B] i32
    scores_out: *mut f32,        // [B, steps, 16, 16] f32
    batch: i32,
    steps: i32,
    vocab_size: i32,
) {
    let l = ctaid_x() as i32;
    let b = ctaid_y() as i32;
    if b >= batch || l >= steps { return; }
    let tid = tid_x() as usize;
    let p = tid >> 4; // 0..15
    let c = tid & 15; // 0..15
    let b_u = b as usize;
    let l_u = l as usize;
    let s_u = steps as usize;
    let v_max = vocab_size - 1;

    let mut p_id = if l == 0 {
        *anchor_ids.add(b_u)
    } else {
        *cand_ids.add((b_u * s_u + (l_u - 1)) * 16 + p)
    };
    if p_id < 0 { p_id = 0; } else if p_id > v_max { p_id = v_max; }

    let mut c_id = *cand_ids.add((b_u * s_u + l_u) * 16 + c);
    if c_id < 0 { c_id = 0; } else if c_id > v_max { c_id = v_max; }

    let h_ptr = hidden.add((b_u * s_u + l_u) * 256);
    let p_ptr = pred_codebook.add((p_id as usize) * 256);
    let s_ptr = succ_codebook.add((c_id as usize) * 256);

    let mut dot = 0.0f32;
    let mut r = 0usize;
    while r < 256 {
        let hv = cvt_f16_to_f32(*h_ptr.add(r));
        let pv = cvt_f16_to_f32(*p_ptr.add(r));
        let sv = cvt_f16_to_f32(*s_ptr.add(r));
        dot += (pv * hv) * sv;
        r += 1;
    }
    let u = *unary_logits.add((b_u * s_u + l_u) * 16 + c);
    *scores_out.add(((b_u * s_u + l_u) * 16 + p) * 16 + c) = u + dot;
}

/// On-GPU Greedy Speculative Verification kernel!
/// Compares target argmax `target_ids[b, 0..k+1]` against `draft_ids[b, 0..k]`.
/// Writes:
///   accepted_tokens[b, 0..k+1] (all accepted drafts + bonus token at position `n_acc`)
///   accepted_len[b]            (1..=k+1: number of valid output tokens produced this round!)
/// Grid: (batch, 1, 1), Block: (1, 1, 1) — runs in < 0.2 us inside the captured CUDA Graph!
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_greedy_verify_i32(
    target_ids: *const i32,    // [B, k + 1]
    draft_ids: *const i32,     // [B, k]
    accepted_out: *mut i32,    // [B, k + 1]
    accepted_len: *mut i32,    // [B]
    batch: i32,
    k: i32,
) {
    let b = ctaid_x() as i32;
    if b >= batch || tid_x() != 0 { return; }
    let b_u = b as usize;
    let kp1 = (k + 1) as usize;
    let t_row = target_ids.add(b_u * kp1);
    let d_row = draft_ids.add(b_u * (k as usize));
    let o_row = accepted_out.add(b_u * kp1);

    let mut i = 0i32;
    while i < k {
        let t_tok = *t_row.add(i as usize);
        *o_row.add(i as usize) = t_tok;
        if t_tok != *d_row.add(i as usize) {
            *accepted_len.add(b_u) = i + 1;
            return;
        }
        i += 1;
    }
    // All k drafts matched -> append bonus token!
    *o_row.add(k as usize) = *t_row.add(k as usize);
    *accepted_len.add(b_u) = k + 1;
}

/// Copy target `blk_in` ([M, 2048] f16) into `aux_tap_buf` ([M, 10240] f16) at tap `tap_idx` (0..4).
/// Grid: (M, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn copy_aux_tap_f16(
    src: *const u32,     // [M, 1024] u32 (= 2048 f16)
    dst: *mut u32,       // [M, 5120] u32 (= 10240 f16)
    m: i32,
    tap_idx: i32,
) {
    let row = ctaid_x() as i32;
    if row >= m { return; }
    let tid = tid_x() as usize; // 0..255 -> 4 u32 = 8 f16 per thread = 2048 f16!
    let r_u = row as usize;
    let v = ldg_u4(src.add(r_u * 1024 + tid * 4));
    stg_u4(dst.add(r_u * 5120 + (tap_idx as usize) * 1024 + tid * 4), v);
}

/// DFlash2 TP=2 sharded embedding lookup (shares target `embed_tokens [V_local, 2048]`).
/// Writes local partial to `local_out` and mirrors to `peer_out` via P2P.
/// Grid: (M, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_embed_lookup_p2p_f16(
    embed_w: *const u32,   // [V_local, 1024] u32 (= 2048 f16)
    tok_ids: *const i32,   // [M]
    local_out: *mut u32,   // [M, 1024] u32
    peer_out: *mut u32,    // [M, 1024] u32
    m: i32,
    vocab_start: i32,
    vocab_local: i32,
) {
    let row = ctaid_x() as i32;
    if row >= m { return; }
    let tid = tid_x() as usize;
    let r_u = row as usize;
    let tok = *tok_ids.add(r_u) - vocab_start;
    let v = if tok >= 0 && tok < vocab_local {
        ldg_u4(embed_w.add((tok as usize) * 1024 + tid * 4))
    } else {
        [0u32; 4]
    };
    let o_off = r_u * 1024 + tid * 4;
    stg_u4(local_out.add(o_off), v);
    if !peer_out.is_null() {
        stwt_u4(peer_out.add(o_off), v);
    }
}

/// DFlash2 TP=2 P2P wait + sum -> FP32 residual init + Standard RMSNorm (`input_layernorm` of layer 0).
/// Grid: (M, 1, 1), Block: (256, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_p2p_init_res_rmsnorm_f16(
    local_x: *const u16,     // [M, 2048] f16
    peer_x: *const u16,      // [M, 2048] f16
    peer_flag: *const u32,   // [1]
    expected_seq: u32,
    res_f32_out: *mut f32,   // [M, 2048] f32
    norm_w: *const u16,      // [2048] f16
    norm_out: *mut u16,      // [M, 2048] f16
    m: i32,
    eps: f32,
) {
    let row = ctaid_x() as i32;
    if row >= m { return; }
    let tid = tid_x() as usize;
    if tid == 0 {
        while (ld_volatile_u32(peer_flag) as i32).wrapping_sub(expected_seq as i32) < 0 {}
    }
    bar_sync();

    let warp = tid >> 5;
    let lane = tid & 31;
    let smem = dyn_smem_ptr() as *mut f32;
    let r_u = row as usize;

    let mut vals = [0.0f32; 8];
    let mut ss = 0.0f32;
    let mut i = 0usize;
    while i < 8 {
        let d = tid + i * 256;
        let off = r_u * 2048 + d;
        let v = cvt_f16_to_f32(*local_x.add(off)) + cvt_f16_to_f32(ldcg_u16(peer_x.add(off)));
        *res_f32_out.add(off) = v;
        vals[i] = v;
        ss += v * v;
        i += 1;
    }
    ss = warp_reduce_sum(ss);
    if lane == 0 { *smem.add(warp) = ss; }
    bar_sync();
    if warp == 0 {
        let tot = warp_reduce_sum(if lane < 8 { *smem.add(lane) } else { 0.0 });
        if lane == 0 { *smem = rsqrt_f32(tot * (1.0f32 / 2048.0f32) + eps); }
    }
    bar_sync();
    let inv = *smem;

    let mut i = 0usize;
    while i < 8 {
        let d = tid + i * 256;
        let w = cvt_f16_to_f32(*norm_w.add(d));
        *norm_out.add(r_u * 2048 + d) = cvt_f32_to_f16(vals[i] * inv * w);
        i += 1;
    }
}

/// DFlash2 GroupedConv side-0 prepare (taps=2, group_size=16, num_groups=128, block_size=8).
/// `coeffs_512`: [M, 512] f16 laid out as [side(2), tap(2), group(128)].
/// Applies optional `out_scale` (1.0 for attn_conv, 1/32.0 for mlp_conv).
/// Grid: (M, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_grouped_conv_prepare_f16(
    x: *const u16,          // [M, 2048] f16
    coeffs_512: *const u16, // [M, 512] f16
    base_s0: *const u16,    // [2, 2048] f16
    out_conv: *mut u16,     // [M, 2048] f16
    m: i32,
    out_scale: f32,
) {
    let row = ctaid_x() as i32;
    if row >= m { return; }
    let r_u = row as usize;
    let pos_in_blk = r_u & 7;
    let tid = tid_x() as usize;
    let c_row = coeffs_512.add(r_u * 512);

    let mut i = 0usize;
    while i < 8 {
        let d = tid + i * 256;
        let g = d >> 4;
        let x0 = cvt_f16_to_f32(*x.add(r_u * 2048 + d));
        let b0 = cvt_f16_to_f32(*base_s0.add(d));
        let d0 = cvt_f16_to_f32(*c_row.add(g));
        let mut y = (b0 + d0) * x0;
        if pos_in_blk >= 1 {
            let x1 = cvt_f16_to_f32(*x.add((r_u - 1) * 2048 + d));
            let b1 = cvt_f16_to_f32(*base_s0.add(2048 + d));
            let d1 = cvt_f16_to_f32(*c_row.add(128 + g));
            y += (b1 + d1) * x1;
        }
        *out_conv.add(r_u * 2048 + d) = cvt_f32_to_f16(y * out_scale);
        i += 1;
    }
}

/// DFlash2 Context KV Standard RMSNorm(k) + NeoX RoPE(128) + Ring KV Cache Store (window=2048).
/// Grid: (num_ctx, 5, 1), Block: (128, 1, 1), smem: 544 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_ctx_kv_norm_rope_store_f16(
    all_kv_flat: *const u16,  // [num_ctx, 5 * 2 * 128] f16
    k_norm_w_5l: *const u16,  // [5, 128] f16
    ctx_positions: *const i32,// [num_ctx]
    inv_freqs: *const f32,    // [64] f32
    kv_cache_5l: *mut u16,    // [5, 2, 2048, 128] f16
    num_ctx: i32,
    window_mask: i32,         // 2047
    eps: f32,
) {
    let ci = ctaid_x() as i32;
    let layer = ctaid_y() as usize;
    if ci >= num_ctx { return; }
    let d = tid_x() as usize; // 0..127
    let warp = d >> 5;
    let lane = d & 31;
    let smem = dyn_smem_ptr() as *mut f32;
    let s_red = smem;          // [4] f32
    let s_k = smem.add(8);     // [128] f32

    let ci_u = ci as usize;
    let pos = *ctx_positions.add(ci_u);
    let slot = (pos as usize) & (window_mask as usize);
    let base_in = all_kv_flat.add(ci_u * 1280 + layer * 256);

    let kv = cvt_f16_to_f32(*base_in.add(d));
    let ss = warp_reduce_sum(kv * kv);
    if lane == 0 { *s_red.add(warp) = ss; }
    bar_sync();
    let inv = rsqrt_f32((*s_red + *s_red.add(1) + *s_red.add(2) + *s_red.add(3)) * (1.0f32 / 128.0f32) + eps);
    let kw = cvt_f16_to_f32(*k_norm_w_5l.add(layer * 128 + d));
    let kn = kv * inv * kw;
    *s_k.add(d) = kn;
    bar_sync();

    let pair = d & 63;
    let mate = if d < 64 { d + 64 } else { d - 64 };
    let other = *s_k.add(mate);
    let ang = (pos as f32) * (*inv_freqs.add(pair));
    let (sn, cs) = sin_cos_f32(ang);
    let rot = kn * cs + (if d < 64 { -other } else { other }) * sn;

    let win_sz = (window_mask as usize) + 1;
    let k_dst = kv_cache_5l.add(((layer * 2 + 0) * win_sz + slot) * 128 + d);
    let v_dst = kv_cache_5l.add(((layer * 2 + 1) * win_sz + slot) * 128 + d);
    *k_dst = cvt_f32_to_f16(rot);
    *v_dst = *base_in.add(128 + d);
}

/// DFlash2 Query Block Q/K Standard RMSNorm + NeoX RoPE(128) + V copy.
/// `qkv_in`: [M, 1280] f16 (q: 0..1024, k: 1024..1152, v: 1152..1280).
/// Grid: (M, 9, 1) (heads 0..7 = Q, head 8 = K+V), Block: (128, 1, 1), smem: 544 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_qkv_norm_rope_f16(
    qkv_in: *const u16,    // [M, 1280] f16
    q_norm_w: *const u16,  // [128] f16
    k_norm_w: *const u16,  // [128] f16
    inv_freqs: *const f32, // [64] f32
    q_out: *mut u16,       // [M, 8, 128] f16
    k_out: *mut u16,       // [M, 128] f16
    v_out: *mut u16,       // [M, 128] f16
    q_pos0_ptr: *const i32,
    m: i32,
    eps: f32,
) {
    let tok = ctaid_x() as i32;
    let head = ctaid_y() as usize;
    if tok >= m { return; }
    let d = tid_x() as usize;
    let warp = d >> 5;
    let lane = d & 31;
    let smem = dyn_smem_ptr() as *mut f32;
    let s_red = smem;
    let s_x = smem.add(8);

    let tok_u = tok as usize;
    let q_pos0 = *q_pos0_ptr;
    let pos = q_pos0 + tok;
    let is_q = head < 8;
    let in_off = tok_u * 1280 + (if is_q { head * 128 } else { 1024 }) + d;
    let xv = cvt_f16_to_f32(*qkv_in.add(in_off));

    let ss = warp_reduce_sum(xv * xv);
    if lane == 0 { *s_red.add(warp) = ss; }
    bar_sync();
    let inv = rsqrt_f32((*s_red + *s_red.add(1) + *s_red.add(2) + *s_red.add(3)) * (1.0f32 / 128.0f32) + eps);
    let wv = cvt_f16_to_f32(*(if is_q { q_norm_w } else { k_norm_w }).add(d));
    let xn = xv * inv * wv;
    *s_x.add(d) = xn;
    bar_sync();

    let pair = d & 63;
    let mate = if d < 64 { d + 64 } else { d - 64 };
    let other = *s_x.add(mate);
    let ang = (pos as f32) * (*inv_freqs.add(pair));
    let (sn, cs) = sin_cos_f32(ang);
    let rot = xn * cs + (if d < 64 { -other } else { other }) * sn;

    if is_q {
        *q_out.add((tok_u * 8 + head) * 128 + d) = cvt_f32_to_f16(rot);
    } else {
        *k_out.add(tok_u * 128 + d) = cvt_f32_to_f16(rot);
        *v_out.add(tok_u * 128 + d) = *qkv_in.add(tok_u * 1280 + 1152 + d);
    }
}

/// DFlash2 Sliding-Window GQA Attention (Hq_local=8, Hkv_local=1, D=128, window=2048).
/// Attends to committed target context ring [max(0, pos_q - (window-1)) .. q_pos0)
/// PLUS query block keys [0 .. is_causal ? qi+1 : M).
/// Divides output by `out_inv_scale` (1/256.0) for exact SM70 BF16-range-preserving `o_proj`!
/// Grid: (8, M, 1), Block: (128, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_sliding_attn_m8_f16(
    q_in: *const u16,        // [M, 8, 128] f16
    q_k: *const u16,         // [M, 128] f16
    q_v: *const u16,         // [M, 128] f16
    ctx_kv_layer: *const u16,// [2, window_size, 128] f16
    out: *mut u16,           // [M, 8, 128] f16
    q_pos0_ptr: *const i32,
    m: i32,
    window_size: i32,        // 2048
    is_causal: i32,          // 1 for qwen4-dflash2-asi-v2
    out_inv_scale: f32,      // 1.0 / 256.0
) {
    let h = ctaid_x() as usize;
    let qi = ctaid_y() as i32;
    if h >= 8 || qi >= m { return; }
    let d = tid_x() as usize; // 0..127
    let warp = d >> 5;
    let lane = d & 31;
    let smem = dyn_smem_ptr() as *mut f32;

    let q_val = cvt_f16_to_f32(*q_in.add(((qi as usize) * 8 + h) * 128 + d));
    let scale = 0.08838834764831845f32; // 1 / sqrt(128)
    let win_u = window_size as usize;
    let win_mask = win_u - 1;
    let k_ring = ctx_kv_layer;
    let v_ring = ctx_kv_layer.add(win_u * 128);

    let q_pos0 = *q_pos0_ptr;
    let pos_q = q_pos0 + qi;
    let mut p_start = pos_q - (window_size - 1);
    if p_start < 0 { p_start = 0; }
    let p_end = q_pos0;

    let mut m_i = -1.0e30f32;
    let mut l_i = 0.0f32;
    let mut o_acc = 0.0f32;

    let mut p = p_start;
    while p + 4 <= p_end {
        let s0 = (p as usize) & win_mask;
        let s1 = ((p + 1) as usize) & win_mask;
        let s2 = ((p + 2) as usize) & win_mask;
        let s3 = ((p + 3) as usize) & win_mask;
        let d0 = warp_reduce_sum(q_val * cvt_f16_to_f32(*k_ring.add(s0 * 128 + d)));
        let d1 = warp_reduce_sum(q_val * cvt_f16_to_f32(*k_ring.add(s1 * 128 + d)));
        let d2 = warp_reduce_sum(q_val * cvt_f16_to_f32(*k_ring.add(s2 * 128 + d)));
        let d3 = warp_reduce_sum(q_val * cvt_f16_to_f32(*k_ring.add(s3 * 128 + d)));
        if lane == 0 {
            let wb = warp * 4;
            *smem.add(wb + 0) = d0; *smem.add(wb + 1) = d1;
            *smem.add(wb + 2) = d2; *smem.add(wb + 3) = d3;
        }
        bar_sync();
        let sc0 = (*smem.add(0) + *smem.add(4) + *smem.add(8) + *smem.add(12)) * scale;
        let sc1 = (*smem.add(1) + *smem.add(5) + *smem.add(9) + *smem.add(13)) * scale;
        let sc2 = (*smem.add(2) + *smem.add(6) + *smem.add(10) + *smem.add(14)) * scale;
        let sc3 = (*smem.add(3) + *smem.add(7) + *smem.add(11) + *smem.add(15)) * scale;
        let mut m_new = m_i;
        if sc0 > m_new { m_new = sc0; }
        if sc1 > m_new { m_new = sc1; }
        if sc2 > m_new { m_new = sc2; }
        if sc3 > m_new { m_new = sc3; }
        let alpha = fast_exp(m_i - m_new);
        let w0 = fast_exp(sc0 - m_new);
        let w1 = fast_exp(sc1 - m_new);
        let w2 = fast_exp(sc2 - m_new);
        let w3 = fast_exp(sc3 - m_new);
        o_acc = o_acc * alpha
            + w0 * cvt_f16_to_f32(*v_ring.add(s0 * 128 + d))
            + w1 * cvt_f16_to_f32(*v_ring.add(s1 * 128 + d))
            + w2 * cvt_f16_to_f32(*v_ring.add(s2 * 128 + d))
            + w3 * cvt_f16_to_f32(*v_ring.add(s3 * 128 + d));
        l_i = l_i * alpha + w0 + w1 + w2 + w3;
        m_i = m_new;
        bar_sync();
        p += 4;
    }
    while p < p_end {
        let slot = (p as usize) & win_mask;
        let kv = cvt_f16_to_f32(*k_ring.add(slot * 128 + d));
        let dot = warp_reduce_sum(q_val * kv);
        if lane == 0 { *smem.add(warp) = dot; }
        bar_sync();
        let score = (*smem + *smem.add(1) + *smem.add(2) + *smem.add(3)) * scale;
        let m_new = if score > m_i { score } else { m_i };
        let alpha = fast_exp(m_i - m_new);
        let p_w = fast_exp(score - m_new);
        let vv = cvt_f16_to_f32(*v_ring.add(slot * 128 + d));
        o_acc = o_acc * alpha + p_w * vv;
        l_i = l_i * alpha + p_w;
        m_i = m_new;
        bar_sync();
        p += 1;
    }

    let q_limit = if is_causal != 0 { qi + 1 } else { m };
    let mut kj = 0i32;
    while kj < q_limit {
        let k_u = kj as usize;
        let kv = cvt_f16_to_f32(*q_k.add(k_u * 128 + d));
        let dot = warp_reduce_sum(q_val * kv);
        if lane == 0 { *smem.add(warp) = dot; }
        bar_sync();
        let score = (*smem + *smem.add(1) + *smem.add(2) + *smem.add(3)) * scale;
        let m_new = if score > m_i { score } else { m_i };
        let alpha = fast_exp(m_i - m_new);
        let p_w = fast_exp(score - m_new);
        let vv = cvt_f16_to_f32(*q_v.add(k_u * 128 + d));
        o_acc = o_acc * alpha + p_w * vv;
        l_i = l_i * alpha + p_w;
        m_i = m_new;
        bar_sync();
        kj += 1;
    }

    let out_val = if l_i > 0.0 { (o_acc / l_i) * out_inv_scale } else { 0.0 };
    *out.add(((qi as usize) * 8 + h) * 128 + d) = cvt_f32_to_f16(out_val);
}

/// DFlash2 Range-Preserving Scaled SwiGLU for SM70 (`i_local = 3072`).
/// `gate = f32(g) * 32.0`, `up = f32(u) * 32.0`, `val = silu(gate) * up`.
/// Computes power-of-2 `row_scale = max(1.0, next_pow2(max_abs / 32752.0))`, writes `val / row_scale` f16.
/// Grid: (M, 1, 1), Block: (256, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_silu_mul_scaled_f16(
    gate_up: *const u16,      // [M, 2 * i_local] f16
    inter_out: *mut u16,      // [M, i_local] f16
    row_scales_out: *mut f32,      // [M] f32
    peer_row_scales_out: *mut f32, // [M] f32 P2P mirror (or null)
    m: i32,
    i_local: i32,                  // 3072
) {
    let row = ctaid_x() as i32;
    if row >= m { return; }
    let r_u = row as usize;
    let il = i_local as usize;
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let smem = dyn_smem_ptr() as *mut f32;

    let gu_row = gate_up.add(r_u * 2 * il);
    let out_row = inter_out.add(r_u * il);

    let mut max_abs = 0.0f32;
    let mut vals = [0.0f32; 12]; // 3072 / 256 = 12 elems/thread
    let mut k = 0usize;
    while k < 12 {
        let col = tid + k * 256;
        let v = if col < il {
            let g = cvt_f16_to_f32(*gu_row.add(col)) * 32.0f32;
            let u = cvt_f16_to_f32(*gu_row.add(il + col)) * 32.0f32;
            let r = fast_silu(g) * u;
            let av = if r < 0.0 { -r } else { r };
            if av > max_abs { max_abs = av; }
            r
        } else {
            0.0f32
        };
        vals[k] = v;
        k += 1;
    }

    let wm = warp_reduce_max(max_abs);
    if lane == 0 { *smem.add(warp) = wm; }
    bar_sync();
    if warp == 0 {
        let mut tot = warp_reduce_max(if lane < 8 { *smem.add(lane) } else { 0.0 });
        if lane == 0 {
            let mut rs = 1.0f32;
            let ratio = tot * (1.0f32 / 32752.0f32);
            if ratio > 1.0f32 {
                // Exact next power of 2 >= ratio via IEEE-754 exponent!
                let bits = ratio.to_bits();
                let exp = (bits >> 23) & 0xFF;
                let mant = bits & 0x007FFFFF;
                let new_exp = if mant != 0 { exp + 1 } else { exp };
                rs = f32::from_bits(new_exp << 23);
            }
            *smem = rs;
            *row_scales_out.add(r_u) = rs;
            if !peer_row_scales_out.is_null() { *peer_row_scales_out.add(r_u) = rs; }
        }
    }
    bar_sync();
    let inv_rs = 1.0f32 / (*smem);

    let mut k = 0usize;
    while k < 12 {
        let col = tid + k * 256;
        if col < il {
            *out_row.add(col) = cvt_f32_to_f16(vals[k] * inv_rs);
        }
        k += 1;
    }
}

/// DFlash2 Fused TP=2 P2P wait+sum + GroupedConv.finish (side 1) + FP32 residual add + Standard RMSNorm!
/// If `row_scales` is null: multiplies `(local + peer)` by `fixed_scale` (256.0 for attn branch).
/// If `row_scales` is non-null: multiplies `(local[r] + peer[r])` by `row_scales[r]` (MLP branch).
/// Grid: (M, 1, 1), Block: (256, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_p2p_finish_res_rmsnorm_f16(
    local_x: *const u16,     // [M, 2048] f16
    peer_x: *const u16,      // [M, 2048] f16
    peer_flag: *const u32,   // [1]
    expected_seq: u32,
    row_scales: *const f32,      // optional local [M] f32 (or null)
    peer_row_scales: *const f32, // optional peer [M] f32 (or null)
    fixed_scale: f32,            // 256.0 when row_scales is null
    coeffs_512: *const u16,  // [M, 512] f16 (reads side1 at +256 / +384)
    base_s1: *const u16,     // [2, 2048] f16
    res_f32_io: *mut f32,    // [M, 2048] f32
    norm_w: *const u16,      // [2048] f16
    norm_out: *mut u16,      // [M, 2048] f16
    m: i32,
    eps: f32,
) {
    let row = ctaid_x() as i32;
    if row >= m { return; }
    let tid = tid_x() as usize;
    if tid == 0 {
        while (ld_volatile_u32(peer_flag) as i32).wrapping_sub(expected_seq as i32) < 0 {}
    }
    bar_sync();

    let warp = tid >> 5;
    let lane = tid & 31;
    let smem = dyn_smem_ptr() as *mut f32;
    let r_u = row as usize;
    let pos_in_blk = r_u & 7;
    let s_loc_cur = if row_scales.is_null() { fixed_scale } else { *row_scales.add(r_u) };
    let s_peer_cur = if peer_row_scales.is_null() { fixed_scale } else { ldcg_f32(peer_row_scales.add(r_u)) };
    let s_loc_prv = if pos_in_blk >= 1 {
        if row_scales.is_null() { fixed_scale } else { *row_scales.add(r_u - 1) }
    } else { 0.0f32 };
    let s_peer_prv = if pos_in_blk >= 1 {
        if peer_row_scales.is_null() { fixed_scale } else { ldcg_f32(peer_row_scales.add(r_u - 1)) }
    } else { 0.0f32 };
    let c_row = coeffs_512.add(r_u * 512);

    let mut vals = [0.0f32; 8];
    let mut ss = 0.0f32;
    let mut i = 0usize;
    while i < 8 {
        let d = tid + i * 256;
        let g = d >> 4;
        let off = r_u * 2048 + d;
        let x_cur = cvt_f16_to_f32(*local_x.add(off)) * s_loc_cur + cvt_f16_to_f32(ldcg_u16(peer_x.add(off))) * s_peer_cur;
        let c0 = cvt_f16_to_f32(*base_s1.add(d)) + cvt_f16_to_f32(*c_row.add(256 + g));
        let mut y = c0 * x_cur;
        if pos_in_blk >= 1 {
            let poff = (r_u - 1) * 2048 + d;
            let x_prv = cvt_f16_to_f32(*local_x.add(poff)) * s_loc_prv + cvt_f16_to_f32(ldcg_u16(peer_x.add(poff))) * s_peer_prv;
            let c1 = cvt_f16_to_f32(*base_s1.add(2048 + d)) + cvt_f16_to_f32(*c_row.add(384 + g));
            y += c1 * x_prv;
        }
        let r_new = *res_f32_io.add(off) + y;
        *res_f32_io.add(off) = r_new;
        vals[i] = r_new;
        ss += r_new * r_new;
        i += 1;
    }

    ss = warp_reduce_sum(ss);
    if lane == 0 { *smem.add(warp) = ss; }
    bar_sync();
    if warp == 0 {
        let tot = warp_reduce_sum(if lane < 8 { *smem.add(lane) } else { 0.0 });
        if lane == 0 { *smem = rsqrt_f32(tot * (1.0f32 / 2048.0f32) + eps); }
    }
    bar_sync();
    let inv = *smem;

    let mut i = 0usize;
    while i < 8 {
        let d = tid + i * 256;
        let w = cvt_f16_to_f32(*norm_w.add(d));
        *norm_out.add(r_u * 2048 + d) = cvt_f32_to_f16(vals[i] * inv * w);
        i += 1;
    }
}

/// DFlash2 LM-head Stage 1 (320-CTA Single-Pass Multi-Token + Parallel Warp-Only Epilogue!):
/// Grid: (320, 1, 1) (4 full waves on 80 SMs, only ~97 rows/warp!), Block: (128, 1, 1), smem: 4096 B.
/// Zero CTA bar_sync() in the epilogue (1 warp extracts Top-16 per token using shfl_bfly only!).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lm_head_block_topk16_m8_f16(
    x: *const u32,          // [M, 1024] u32 (= 2048 f16)
    lm_w: *const u32,       // [V_local, 1024] u32
    block_vals: *mut f32,   // [M, gridDim.x * 16]
    block_ids: *mut i32,    // [M, gridDim.x * 16]
    m: i32,
    v_local: i32,
    vocab_offset: i32,
) {
    let bid = ctaid_x() as usize;
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let m_u = m as usize;
    let v_u = v_local as usize;
    let nb = nctaid_x() as usize;
    let stride = nb * 4;

    let smem = dyn_smem_ptr() as *mut u32;
    let s_vals = smem as *mut f32;             // [8 * 64] = 512 f32 = 2048 B
    let s_ids = smem.add(512) as *mut i32;     // [8 * 64] = 512 i32 = 2048 B

    let mut idx_init = tid;
    while idx_init < 512 {
        *s_vals.add(idx_init) = -1.0e30f32;
        *s_ids.add(idx_init) = -1i32;
        idx_init += 128;
    }
    bar_sync();

    let (mut mv0, mut mv1, mut mv2, mut mv3) = (-1.0e30f32, -1.0e30f32, -1.0e30f32, -1.0e30f32);
    let (mut mv4, mut mv5, mut mv6, mut mv7) = (-1.0e30f32, -1.0e30f32, -1.0e30f32, -1.0e30f32);
    let mut mp_packed = 0u32;

    let mut row = bid * 4 + warp;
    while row < v_u {
        let wp = lm_w.add(row * 1024);
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        macro_rules! pair_it {
            ($it0:expr, $it1:expr) => {{
                let c0 = $it0 * 128 + lane * 4;
                let c1 = $it1 * 128 + lane * 4;
                let w0 = ldcs_u4(wp.add(c0));
                let w1 = ldcs_u4(wp.add(c1));
                if m_u > 0 { a0 = dot16_u4_f16x2_f32(ldg_u4(x.add(0 * 1024 + c0)), w0, ldg_u4(x.add(0 * 1024 + c1)), w1, a0); }
                if m_u > 1 { a1 = dot16_u4_f16x2_f32(ldg_u4(x.add(1 * 1024 + c0)), w0, ldg_u4(x.add(1 * 1024 + c1)), w1, a1); }
                if m_u > 2 { a2 = dot16_u4_f16x2_f32(ldg_u4(x.add(2 * 1024 + c0)), w0, ldg_u4(x.add(2 * 1024 + c1)), w1, a2); }
                if m_u > 3 { a3 = dot16_u4_f16x2_f32(ldg_u4(x.add(3 * 1024 + c0)), w0, ldg_u4(x.add(3 * 1024 + c1)), w1, a3); }
                if m_u > 4 { a4 = dot16_u4_f16x2_f32(ldg_u4(x.add(4 * 1024 + c0)), w0, ldg_u4(x.add(4 * 1024 + c1)), w1, a4); }
                if m_u > 5 { a5 = dot16_u4_f16x2_f32(ldg_u4(x.add(5 * 1024 + c0)), w0, ldg_u4(x.add(5 * 1024 + c1)), w1, a5); }
                if m_u > 6 { a6 = dot16_u4_f16x2_f32(ldg_u4(x.add(6 * 1024 + c0)), w0, ldg_u4(x.add(6 * 1024 + c1)), w1, a6); }
                if m_u > 7 { a7 = dot16_u4_f16x2_f32(ldg_u4(x.add(7 * 1024 + c0)), w0, ldg_u4(x.add(7 * 1024 + c1)), w1, a7); }
            }};
        }
        pair_it!(0, 1); pair_it!(2, 3); pair_it!(4, 5); pair_it!(6, 7);

        let gid = (row as i32) + vocab_offset;
        macro_rules! insert_tok {
            ($mi:expr, $acc:expr, $mv:expr) => {
                if m_u > $mi {
                    let s_val = warp_reduce_sum($acc);
                    if lane == 0 && s_val > $mv {
                        let sh = ($mi * 4) as u32;
                        let mp = ((mp_packed >> sh) & 15) as usize;
                        let base_w = $mi * 64 + warp * 16;
                        *s_vals.add(base_w + mp) = s_val;
                        *s_ids.add(base_w + mp) = gid;
                        let mut nmv = *s_vals.add(base_w);
                        let mut nmp = 0u32;
                        let mut j = 1usize;
                        while j < 16 {
                            let vv = *s_vals.add(base_w + j);
                            if vv < nmv { nmv = vv; nmp = j as u32; }
                            j += 1;
                        }
                        $mv = nmv;
                        mp_packed = (mp_packed & !(15u32 << sh)) | (nmp << sh);
                    }
                }
            };
        }
        insert_tok!(0, a0, mv0); insert_tok!(1, a1, mv1);
        insert_tok!(2, a2, mv2); insert_tok!(3, a3, mv3);
        insert_tok!(4, a4, mv4); insert_tok!(5, a5, mv5);
        insert_tok!(6, a6, mv6); insert_tok!(7, a7, mv7);
        row += stride;
    }
    bar_sync();

    // Parallel warp-only Top-16 extraction: 1 warp per token (mi = warp, warp + 4)!
    // ZERO CTA bar_sync() inside this epilogue!
    let mut mi = warp;
    while mi < m_u {
        let m_base = mi * 64;
        let out_base = (mi * nb + bid) * 16;
        let mut v0 = *s_vals.add(m_base + lane);
        let id0 = *s_ids.add(m_base + lane);
        let mut v1 = *s_vals.add(m_base + lane + 32);
        let id1 = *s_ids.add(m_base + lane + 32);
        let mut k = 0usize;
        while k < 16 {
            let take1 = v1 > v0 || (v1 == v0 && id1 < id0);
            let mut bv = if take1 { v1 } else { v0 };
            let mut bi = if take1 { id1 } else { id0 };
            let mut bslot = (if take1 { lane + 32 } else { lane }) as i32;
            let mut off = 16u32;
            while off > 0 {
                let ov = shfl_bfly_f32(bv, off);
                let oi = shfl_idx_u32(bi as u32, (lane as u32) ^ off) as i32;
                let os = shfl_idx_u32(bslot as u32, (lane as u32) ^ off) as i32;
                if ov > bv || (ov == bv && oi < bi) {
                    bv = ov; bi = oi; bslot = os;
                }
                off >>= 1;
            }
            let win_slot = shfl_idx_u32(bslot as u32, 0) as usize;
            if lane == 0 {
                *block_vals.add(out_base + k) = bv;
                *block_ids.add(out_base + k) = bi;
            }
            if win_slot == lane { v0 = -1.0e30f32; }
            else if win_slot == lane + 32 { v1 = -1.0e30f32; }
            k += 1;
        }
        mi += 4;
    }
}

/// DFlash2 LM-head Stage 2: merge `num_blocks * 16` into local Top-16 and mirror via P2P!
/// Grid: (M, 1, 1), Block: (256, 1, 1), smem: 128 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lm_head_merge_topk16_p2p_f16(
    block_vals: *mut f32,   // [M, num_blocks * 16] (mutated to mask picks)
    block_ids: *const i32,  // [M, num_blocks * 16]
    loc_vals: *mut f32,     // [M, 16]
    loc_ids: *mut i32,      // [M, 16]
    peer_vals: *mut f32,    // [M, 16]
    peer_ids: *mut i32,     // [M, 16]
    m: i32,
    num_blocks: i32,        // 256
) {
    let mi = ctaid_x() as i32;
    if mi >= m { return; }
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let smem = dyn_smem_ptr() as *mut u32;
    let s_v = smem as *mut f32;          // [8]
    let s_i = smem.add(8) as *mut i32;   // [8]
    let s_p = smem.add(16) as *mut i32;  // [8]

    let n_tot = (num_blocks as usize) * 16;
    let bv_row = block_vals.add((mi as usize) * n_tot);
    let bi_row = block_ids.add((mi as usize) * n_tot);

    let mut k = 0usize;
    while k < 16 {
        let mut best_v = -1.0e30f32;
        let mut best_i = -1i32;
        let mut best_p = -1i32;
        let mut idx = tid;
        while idx < n_tot {
            let v = *bv_row.add(idx);
            let id = *bi_row.add(idx);
            if v > best_v || (v == best_v && id < best_i) {
                best_v = v; best_i = id; best_p = idx as i32;
            }
            idx += 256;
        }
        let mut off = 16u32;
        while off > 0 {
            let ov = shfl_bfly_f32(best_v, off);
            let oi = shfl_idx_u32(best_i as u32, (lane as u32) ^ off) as i32;
            let op = shfl_idx_u32(best_p as u32, (lane as u32) ^ off) as i32;
            if ov > best_v || (ov == best_v && oi < best_i) {
                best_v = ov; best_i = oi; best_p = op;
            }
            off >>= 1;
        }
        if lane == 0 {
            *s_v.add(warp) = best_v;
            *s_i.add(warp) = best_i;
            *s_p.add(warp) = best_p;
        }
        bar_sync();
        if tid == 0 {
            let mut wv = *s_v; let mut wi = *s_i; let mut wp = *s_p;
            let mut w = 1usize;
            while w < 8 {
                let v = *s_v.add(w); let id = *s_i.add(w); let p = *s_p.add(w);
                if v > wv || (v == wv && id < wi) { wv = v; wi = id; wp = p; }
                w += 1;
            }
            let out_idx = (mi as usize) * 16 + k;
            *loc_vals.add(out_idx) = wv;
            *loc_ids.add(out_idx) = wi;
            if !peer_vals.is_null() {
                *peer_vals.add(out_idx) = wv;
                *peer_ids.add(out_idx) = wi;
            }
            if wp >= 0 {
                *bv_row.add(wp as usize) = -1.0e30f32;
            }
        }
        bar_sync();
        k += 1;
    }
}

/// DFlash2 LM-head Stage 3: TP=2 wait & merge 16 local + 16 peer = 32 -> global Top-16!
/// Grid: (M, 1, 1), Block: (32, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn tp2_merge_topk16_f16(
    loc_vals: *const f32,    // [M, 16]
    loc_ids: *const i32,     // [M, 16]
    peer_vals: *const f32,   // [M, 16]
    peer_ids: *const i32,    // [M, 16]
    peer_flag: *const u32,   // [1]
    expected_seq: u32,
    out_vals: *mut f32,      // [M, 16]
    out_ids: *mut i32,       // [M, 16]
    m: i32,
    output_multiplier: f32,  // 1.0
) {
    let mi = ctaid_x() as i32;
    if mi >= m { return; }
    let lane = tid_x() as usize; // 0..31
    if lane == 0 {
        while (ld_volatile_u32(peer_flag) as i32).wrapping_sub(expected_seq as i32) < 0 {}
    }
    syncwarp(0xFFFFFFFF);

    let base = (mi as usize) * 16;
    let mut my_v = if lane < 16 { *loc_vals.add(base + lane) } else { *peer_vals.add(base + lane - 16) };
    let my_id = if lane < 16 { *loc_ids.add(base + lane) } else { *peer_ids.add(base + lane - 16) };

    let mut k = 0usize;
    while k < 16 {
        let mut bv = my_v;
        let mut bi = my_id;
        let mut bp = lane as i32;
        let mut off = 16u32;
        while off > 0 {
            let ov = shfl_bfly_f32(bv, off);
            let oi = shfl_idx_u32(bi as u32, (lane as u32) ^ off) as i32;
            let op = shfl_idx_u32(bp as u32, (lane as u32) ^ off) as i32;
            if ov > bv || (ov == bv && oi < bi) {
                bv = ov; bi = oi; bp = op;
            }
            off >>= 1;
        }
        if lane == 0 {
            *out_vals.add(base + k) = bv * output_multiplier;
            *out_ids.add(base + k) = bi;
        }
        if (lane as i32) == bp {
            my_v = -1.0e30f32;
        }
        syncwarp(0xFFFFFFFF);
        k += 1;
    }
}

/// DFlash2 Greedy CandidateSelector Chain Walk (matches `_selector_walk_kernel` for temp=0!).
/// Grid: (1, 1, 1), Block: (32, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_selector_greedy_walk_i32(
    scores: *const f32,       // [steps, 16, 16]
    cand_ids: *const i32,     // [steps, 16]
    draft_ids_out: *mut i32,  // [steps]
    steps: i32,
) {
    let lane = tid_x() as usize;
    let mut prev = 0usize;
    let mut step = 0i32;
    while step < steps {
        let s_u = step as usize;
        let mut bv = if lane < 16 { *scores.add((s_u * 16 + prev) * 16 + lane) } else { -1.0e30f32 };
        let mut bp = lane as i32;
        let mut off = 8u32;
        while off > 0 {
            let ov = shfl_bfly_f32(bv, off);
            let op = shfl_idx_u32(bp as u32, (lane as u32) ^ off) as i32;
            if ov > bv || (ov == bv && op < bp) {
                bv = ov; bp = op;
            }
            off >>= 1;
        }
        let best_c = shfl_idx_u32(bp as u32, 0) as usize;
        if lane == 0 {
            *draft_ids_out.add(s_u) = *cand_ids.add(s_u * 16 + best_c);
        }
        prev = best_c;
        step += 1;
    }
}

/// Fused 1-Launch Speculative State Commit Kernel (replaces 61 DtoD memcpys -> ~0.03 ms!).
/// Grid: (480 + 30 + 8 = 518, 1, 1), Block: (256, 1, 1).
///   - bid 0..480:   30 GDN layers x 16 tiles of 64 KiB (1 MiB SSM state per layer)
///   - bid 480..510: 30 GDN conv states (24 KiB per layer)
///   - bid 510..518: 8 tiles covering PLE conv state (147,456 B = 9216 u4s)
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn commit_spec_gdn_ple_kernel(
    gdn_ssm_dsts: *const u64,
    gdn_ssm_srcs: *const u64,
    gdn_conv_dsts: *const u64,
    gdn_conv_srcs: *const u64,
    ple_dst: *mut u32,
    ple_src: *const u32,
    last_valid_idx: i32,
) {
    let bid = ctaid_x() as usize;
    let tid = tid_x() as usize;
    let idx = last_valid_idx as usize;
    if bid < 480 {
        let layer = bid >> 4;
        let tile = bid & 15;
        let dst_base = (*gdn_ssm_dsts.add(layer) as *mut u32).add(tile * 16384);
        let src_base = (*gdn_ssm_srcs.add(layer) as *const u32).add(idx * 262144 + tile * 16384);
        let mut i = 0usize;
        while i < 16 {
            let off = (i * 256 + tid) * 4;
            stg_u4(dst_base.add(off), ldg_u4(src_base.add(off)));
            i += 1;
        }
    } else if bid < 510 {
        let layer = bid - 480;
        let dst_base = *gdn_conv_dsts.add(layer) as *mut u32;
        let src_base = (*gdn_conv_srcs.add(layer) as *const u32).add(idx * 6144);
        let mut i = 0usize;
        while i < 6 {
            let off = (i * 256 + tid) * 4;
            stg_u4(dst_base.add(off), ldg_u4(src_base.add(off)));
            i += 1;
        }
    } else if bid < 518 {
        let tile = bid - 510;
        let src_base = ple_src.add(idx * 36864);
        let mut vec_i = tile * 256 + tid;
        while vec_i < 9216 {
            let off = vec_i * 4;
            stg_u4(ple_dst.add(off), ldg_u4(src_base.add(off)));
            vec_i += 2048;
        }
    }
}

/// Commit spec-verify snapshots for B=2 sequences simultaneously (`seq 0 -> slot0`, `seq 1 -> slot1`).
/// `idx0` is in `0..t_per_seq`, `idx1` is in `0..t_per_seq` (src snapshot row = `t_per_seq + idx1`).
/// Grid: (518, 2, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn commit_spec_gdn_ple_batch2_kernel(
    gdn_ssm_dsts: *const u64,
    gdn_ssm_srcs: *const u64,
    gdn_conv_dsts: *const u64,
    gdn_conv_srcs: *const u64,
    ple_dst: *mut u32,
    ple_src: *const u32,
    slot0: i32,
    idx0: i32,
    slot1: i32,
    idx1: i32,
    t_per_seq: i32,
) {
    let bid = ctaid_x() as usize;
    let b = ctaid_y() as usize;
    let tid = tid_x() as usize;
    let dst_slot = if b == 0 { slot0 as usize } else { slot1 as usize };
    let src_idx = if b == 0 { idx0 as usize } else { (t_per_seq as usize) + (idx1 as usize) };
    if bid < 480 {
        let layer = bid >> 4;
        let tile = bid & 15;
        let dst_base = (*gdn_ssm_dsts.add(layer) as *mut u32).add(dst_slot * 262144 + tile * 16384);
        let src_base = (*gdn_ssm_srcs.add(layer) as *const u32).add(src_idx * 262144 + tile * 16384);
        let mut i = 0usize;
        while i < 16 {
            let off = (i * 256 + tid) * 4;
            stg_u4(dst_base.add(off), ldg_u4(src_base.add(off)));
            i += 1;
        }
    } else if bid < 510 {
        let layer = bid - 480;
        let dst_base = (*gdn_conv_dsts.add(layer) as *mut u32).add(dst_slot * 6144);
        let src_base = (*gdn_conv_srcs.add(layer) as *const u32).add(src_idx * 6144);
        let mut i = 0usize;
        while i < 6 {
            let off = (i * 256 + tid) * 4;
            stg_u4(dst_base.add(off), ldg_u4(src_base.add(off)));
            i += 1;
        }
    } else if bid < 518 {
        let tile = bid - 510;
        let dst_base = ple_dst.add(dst_slot * 36864);
        let src_base = ple_src.add(src_idx * 36864);
        let mut vec_i = tile * 256 + tid;
        while vec_i < 9216 {
            let off = vec_i * 4;
            stg_u4(dst_base.add(off), ldg_u4(src_base.add(off)));
            vec_i += 2048;
        }
    }
}
