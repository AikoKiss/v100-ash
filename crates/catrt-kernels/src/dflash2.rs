//! Pure-Rust SM70 DFlash2 Speculative Decoding Kernels (5-layer Block-Causal Sliding-Window + GroupedConv + CandidateSelector)!
//! Every kernel has 0 bytes local-memory stack frame, 0 register spills, and strict Volta P2P memory ordering!
use crate::sm70_intrinsics::*;

/// Standard RMSNorm (used for `DFlash2.fc_norm`, `hidden_norm`, etc.).
/// Grid: (M, 1, 1), Block: (256, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rms_norm_f16(
    x: *const u16,
    w: *const u16,
    out: *mut u16,
    m: i32,
    dim: i32,
    eps: f32,
) {
    let row = ctaid_x() as i32;
    if row >= m { return; }
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let d_u = dim as usize;
    let r_u = row as usize;
    let smem = dyn_smem_ptr() as *mut f32;

    let mut ss = 0.0f32;
    let mut c = tid;
    while c < d_u {
        let v = cvt_f16_to_f32(*x.add(r_u * d_u + c));
        ss += v * v;
        c += 256;
    }
    ss = warp_reduce_sum(ss);
    if lane == 0 { *smem.add(warp) = ss; }
    bar_sync();
    if warp == 0 {
        let tot = warp_reduce_sum(if lane < 8 { *smem.add(lane) } else { 0.0 });
        if lane == 0 { *smem = rsqrt_f32(tot / (dim as f32) + eps); }
    }
    bar_sync();
    let inv = *smem;

    let mut c2 = tid;
    while c2 < d_u {
        let v = cvt_f16_to_f32(*x.add(r_u * d_u + c2));
        let wv = cvt_f16_to_f32(*w.add(c2));
        *out.add(r_u * d_u + c2) = cvt_f32_to_f16(v * inv * wv);
        c2 += 256;
    }
}

/// DFlash2 CandidateSelector edge scoring with coalesced 128-bit SMEM staging (~16x fewer global loads!):
/// `scores[b, l, p, c] = unary[b, l, c] + dot(pred[p_id] * hidden[b, l], succ[c_id])`
/// where `p_id = anchor[b]` if l==0 else `cand_ids[b, l-1, p]`, `c_id = cand_ids[b, l, c]`.
/// Grid: (steps, batch, 1), Block: (256, 1, 1), smem: 24576 bytes (`s_ph[16][256]` f32 + `s_succ[16][256]` f16).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_score_edges_f16(
    hidden: *const u16,          // [B, steps, 256] f16
    unary_logits: *const f32,    // [B, steps, 16] f32
    pred_codebook: *const u16,   // [V, 256] f16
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
    let warp = tid >> 5;  // 0..7
    let lane = tid & 31;  // 0..31 -> lane*8 .. +8 covers all 256 cols via ldg_u4!
    let b_u = b as usize;
    let l_u = l as usize;
    let s_u = steps as usize;
    let v_max = vocab_size - 1;

    let smem = dyn_smem_ptr();
    let s_ph = smem as *mut f32;                // [16][256] f32 = 16384 B
    let s_succ = smem.add(16384) as *mut u16;   // [16][256] f16 =  8192 B

    // Preload `hidden[b, l, lane*8 .. +8]` in registers once per lane (coalesced ldg_u4!)
    let c8 = lane * 8;
    let hv = ldg_u4(hidden.add((b_u * s_u + l_u) * 256 + c8) as *const u32);
    let (h0, h1) = cvt_f16x2_to_f32x2(hv[0]);
    let (h2, h3) = cvt_f16x2_to_f32x2(hv[1]);
    let (h4, h5) = cvt_f16x2_to_f32x2(hv[2]);
    let (h6, h7) = cvt_f16x2_to_f32x2(hv[3]);

    // 8 warps x 2 passes = 16 rows of pred_codebook & succ_codebook loaded via 100% coalesced ldg_u4!
    let mut pass = 0usize;
    while pass < 2 {
        let row = pass * 8 + warp;
        let mut p_id = if l == 0 {
            *anchor_ids.add(b_u)
        } else {
            *cand_ids.add((b_u * s_u + (l_u - 1)) * 16 + row)
        };
        if p_id < 0 { p_id = 0; } else if p_id > v_max { p_id = v_max; }

        let mut c_id = *cand_ids.add((b_u * s_u + l_u) * 16 + row);
        if c_id < 0 { c_id = 0; } else if c_id > v_max { c_id = v_max; }

        let pv = ldg_u4(pred_codebook.add((p_id as usize) * 256 + c8) as *const u32);
        let (p0, p1) = cvt_f16x2_to_f32x2(pv[0]);
        let (p2, p3) = cvt_f16x2_to_f32x2(pv[1]);
        let (p4, p5) = cvt_f16x2_to_f32x2(pv[2]);
        let (p6, p7) = cvt_f16x2_to_f32x2(pv[3]);
        let ph_dst = s_ph.add(row * 256 + c8);
        *ph_dst.add(0) = p0 * h0; *ph_dst.add(1) = p1 * h1;
        *ph_dst.add(2) = p2 * h2; *ph_dst.add(3) = p3 * h3;
        *ph_dst.add(4) = p4 * h4; *ph_dst.add(5) = p5 * h5;
        *ph_dst.add(6) = p6 * h6; *ph_dst.add(7) = p7 * h7;

        let sv = ldg_u4(succ_codebook.add((c_id as usize) * 256 + c8) as *const u32);
        let su_dst = s_succ.add(row * 256 + c8) as *mut u32;
        *su_dst.add(0) = sv[0];
        *su_dst.add(1) = sv[1];
        *su_dst.add(2) = sv[2];
        *su_dst.add(3) = sv[3];
        pass += 1;
    }
    bar_sync();

    let p = tid >> 4; // 0..15
    let c = tid & 15; // 0..15
    let ph_row = s_ph.add(p * 256);
    let su_row = s_succ.add(c * 256) as *const u32;

    let mut dot = 0.0f32;
    let mut r = 0usize;
    while r < 256 {
        let su = *(su_row.add(r >> 1));
        let (s0, s1) = cvt_f16x2_to_f32x2(su);
        dot += (*ph_row.add(r)) * s0;
        dot += (*ph_row.add(r + 1)) * s1;
        r += 2;
    }
    let u = *unary_logits.add((b_u * s_u + l_u) * 16 + c);
    *scores_out.add(((b_u * s_u + l_u) * 16 + p) * 16 + c) = u + dot;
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
    let tid = tid_x() as usize;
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
/// Unrolled scalar registers (0 bytes stack frame!).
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
    let base = r_u * 2048 + tid;
    let mut ss = 0.0f32;

    macro_rules! ld_init {
        ($i:expr) => {{
            let off = base + $i * 256;
            let v = cvt_f16_to_f32(*local_x.add(off)) + cvt_f16_to_f32(ldcg_u16(peer_x.add(off)));
            *res_f32_out.add(off) = v;
            ss += v * v;
            v
        }};
    }
    let v0 = ld_init!(0); let v1 = ld_init!(1); let v2 = ld_init!(2); let v3 = ld_init!(3);
    let v4 = ld_init!(4); let v5 = ld_init!(5); let v6 = ld_init!(6); let v7 = ld_init!(7);

    ss = warp_reduce_sum(ss);
    if lane == 0 { *smem.add(warp) = ss; }
    bar_sync();
    if warp == 0 {
        let tot = warp_reduce_sum(if lane < 8 { *smem.add(lane) } else { 0.0 });
        if lane == 0 { *smem = rsqrt_f32(tot * (1.0f32 / 2048.0f32) + eps); }
    }
    bar_sync();
    let inv = *smem;

    macro_rules! st_norm {
        ($i:expr, $v:expr) => {{
            let d = tid + $i * 256;
            let w = cvt_f16_to_f32(*norm_w.add(d));
            *norm_out.add(r_u * 2048 + d) = cvt_f32_to_f16($v * inv * w);
        }};
    }
    st_norm!(0, v0); st_norm!(1, v1); st_norm!(2, v2); st_norm!(3, v3);
    st_norm!(4, v4); st_norm!(5, v5); st_norm!(6, v6); st_norm!(7, v7);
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
/// When `ctx_positions` is null, uses `start_pos + ci` directly (zero host upload in prefill!).
/// Grid: (num_ctx, 5, 1), Block: (128, 1, 1), smem: 544 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_ctx_kv_norm_rope_store_f16(
    all_kv_flat: *const u16,  // [num_ctx, 5 * 2 * 128] f16
    k_norm_w_5l: *const u16,  // [5, 128] f16
    ctx_positions: *const i32,// [num_ctx] or null (when null, pos = start_pos + ci)
    inv_freqs: *const f32,    // [64] f32
    kv_cache_5l: *mut u16,    // [5, 2, 2048, 128] f16
    num_ctx: i32,
    window_mask: i32,         // 2047
    eps: f32,
    start_pos: i32,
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
    let pos = if ctx_positions.is_null() { start_pos + ci } else { *ctx_positions.add(ci_u) };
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

/// DFlash2 Zero-Barrier Warp-Owned Sliding-Window GQA Attention (`Hq_local=8, Hkv_local=1, D=128, window=2048`)!
/// 1 warp (32 lanes x 4 FP16 via 64-bit `ldg_u2`) owns 1 full Q-head (`D=128`) -> ZERO `bar_sync()` inside the KV loop,
/// 4x wider coalesced KV loads, and 4 Q-heads per CTA sharing L1 KV lines!
/// Grid: (2, M, 1), Block: (128, 1, 1), smem: 0 bytes.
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
    let qi = ctaid_y() as i32;
    let tid = tid_x() as usize;
    let warp = tid >> 5;           // 0..3
    let lane = tid & 31;           // 0..31 -> owns dims lane*4 .. lane*4+4
    let h = (ctaid_x() as usize) * 4 + warp;
    if h >= 8 || qi >= m { return; }

    let scale = 0.08838834764831845f32; // 1 / sqrt(128)
    let q_u32 = q_in.add(((qi as usize) * 8 + h) * 128) as *const u32;
    let qv = ldg_u2(q_u32.add(lane * 2));
    let (rq0, rq1) = cvt_f16x2_to_f32x2(qv[0]);
    let (rq2, rq3) = cvt_f16x2_to_f32x2(qv[1]);
    let (q0, q1, q2, q3) = (rq0 * scale, rq1 * scale, rq2 * scale, rq3 * scale);

    let win_u = window_size as usize;
    let win_mask = win_u - 1;
    let k_ring_u32 = ctx_kv_layer as *const u32;
    let v_ring_u32 = ctx_kv_layer.add(win_u * 128) as *const u32;

    let q_pos0 = *q_pos0_ptr;
    let pos_q = q_pos0 + qi;
    let mut p_start = pos_q - (window_size - 1);
    if p_start < 0 { p_start = 0; }
    let p_end = q_pos0;

    let mut m_i = -1.0e30f32;
    let mut l_i = 0.0f32;
    let (mut o0, mut o1, mut o2, mut o3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    let mut p = p_start;
    while p + 4 <= p_end {
        let s0 = ((p as usize) & win_mask) * 64 + lane * 2;
        let s1 = (((p + 1) as usize) & win_mask) * 64 + lane * 2;
        let s2 = (((p + 2) as usize) & win_mask) * 64 + lane * 2;
        let s3 = (((p + 3) as usize) & win_mask) * 64 + lane * 2;

        let kv0 = ldg_u2(k_ring_u32.add(s0));
        let kv1 = ldg_u2(k_ring_u32.add(s1));
        let kv2 = ldg_u2(k_ring_u32.add(s2));
        let kv3 = ldg_u2(k_ring_u32.add(s3));

        let (k00, k01) = cvt_f16x2_to_f32x2(kv0[0]); let (k02, k03) = cvt_f16x2_to_f32x2(kv0[1]);
        let (k10, k11) = cvt_f16x2_to_f32x2(kv1[0]); let (k12, k13) = cvt_f16x2_to_f32x2(kv1[1]);
        let (k20, k21) = cvt_f16x2_to_f32x2(kv2[0]); let (k22, k23) = cvt_f16x2_to_f32x2(kv2[1]);
        let (k30, k31) = cvt_f16x2_to_f32x2(kv3[0]); let (k32, k33) = cvt_f16x2_to_f32x2(kv3[1]);

        let sc0 = warp_reduce_sum(q0 * k00 + q1 * k01 + q2 * k02 + q3 * k03);
        let sc1 = warp_reduce_sum(q0 * k10 + q1 * k11 + q2 * k12 + q3 * k13);
        let sc2 = warp_reduce_sum(q0 * k20 + q1 * k21 + q2 * k22 + q3 * k23);
        let sc3 = warp_reduce_sum(q0 * k30 + q1 * k31 + q2 * k32 + q3 * k33);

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

        let vv0 = ldg_u2(v_ring_u32.add(s0));
        let vv1 = ldg_u2(v_ring_u32.add(s1));
        let vv2 = ldg_u2(v_ring_u32.add(s2));
        let vv3 = ldg_u2(v_ring_u32.add(s3));
        let (v00, v01) = cvt_f16x2_to_f32x2(vv0[0]); let (v02, v03) = cvt_f16x2_to_f32x2(vv0[1]);
        let (v10, v11) = cvt_f16x2_to_f32x2(vv1[0]); let (v12, v13) = cvt_f16x2_to_f32x2(vv1[1]);
        let (v20, v21) = cvt_f16x2_to_f32x2(vv2[0]); let (v22, v23) = cvt_f16x2_to_f32x2(vv2[1]);
        let (v30, v31) = cvt_f16x2_to_f32x2(vv3[0]); let (v32, v33) = cvt_f16x2_to_f32x2(vv3[1]);

        o0 = o0 * alpha + w0 * v00 + w1 * v10 + w2 * v20 + w3 * v30;
        o1 = o1 * alpha + w0 * v01 + w1 * v11 + w2 * v21 + w3 * v31;
        o2 = o2 * alpha + w0 * v02 + w1 * v12 + w2 * v22 + w3 * v32;
        o3 = o3 * alpha + w0 * v03 + w1 * v13 + w2 * v23 + w3 * v33;
        l_i = l_i * alpha + w0 + w1 + w2 + w3;
        m_i = m_new;
        p += 4;
    }
    while p < p_end {
        let s = ((p as usize) & win_mask) * 64 + lane * 2;
        let kv = ldg_u2(k_ring_u32.add(s));
        let (k0, k1) = cvt_f16x2_to_f32x2(kv[0]);
        let (k2, k3) = cvt_f16x2_to_f32x2(kv[1]);
        let sc = warp_reduce_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
        let m_new = if sc > m_i { sc } else { m_i };
        let alpha = fast_exp(m_i - m_new);
        let pw = fast_exp(sc - m_new);
        let vv = ldg_u2(v_ring_u32.add(s));
        let (v0, v1) = cvt_f16x2_to_f32x2(vv[0]);
        let (v2, v3) = cvt_f16x2_to_f32x2(vv[1]);
        o0 = o0 * alpha + pw * v0;
        o1 = o1 * alpha + pw * v1;
        o2 = o2 * alpha + pw * v2;
        o3 = o3 * alpha + pw * v3;
        l_i = l_i * alpha + pw;
        m_i = m_new;
        p += 1;
    }

    let q_limit = if is_causal != 0 { qi + 1 } else { m };
    let qk_u32 = q_k as *const u32;
    let qv_u32 = q_v as *const u32;
    let mut kj = 0i32;
    while kj < q_limit {
        let s = (kj as usize) * 64 + lane * 2;
        let kv = ldg_u2(qk_u32.add(s));
        let (k0, k1) = cvt_f16x2_to_f32x2(kv[0]);
        let (k2, k3) = cvt_f16x2_to_f32x2(kv[1]);
        let sc = warp_reduce_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
        let m_new = if sc > m_i { sc } else { m_i };
        let alpha = fast_exp(m_i - m_new);
        let pw = fast_exp(sc - m_new);
        let vv = ldg_u2(qv_u32.add(s));
        let (v0, v1) = cvt_f16x2_to_f32x2(vv[0]);
        let (v2, v3) = cvt_f16x2_to_f32x2(vv[1]);
        o0 = o0 * alpha + pw * v0;
        o1 = o1 * alpha + pw * v1;
        o2 = o2 * alpha + pw * v2;
        o3 = o3 * alpha + pw * v3;
        l_i = l_i * alpha + pw;
        m_i = m_new;
        kj += 1;
    }

    let inv = if l_i > 0.0 { out_inv_scale / l_i } else { 0.0 };
    let out_u32 = out.add(((qi as usize) * 8 + h) * 128) as *mut u32;
    stg_u2(out_u32.add(lane * 2), [
        cvt_f32x2_to_f16x2(o0 * inv, o1 * inv),
        cvt_f32x2_to_f16x2(o2 * inv, o3 * inv),
    ]);
}

/// Wave 6 Split-KV HMMA.884 Sliding-Window GQA Attention for DFlash2 (`Hq_local=8, Hkv_local=1, D=128, window=2048`)!
/// Tiles `[M*8, 128]` queries in `BM=16` x `BN=32` Tensor Core blocks across `num_splits` CTAs (`64..72` CTAs -> fills all 80 SMs!),
/// giving 16x KV reuse + HMMA.884 Tensor Cores (~9-10x faster than scalar at `pos >= 2048`, saving >1 ms/round!).
/// 100% CUDA-graph safe (reads `q_pos0` on GPU; `active_splits == 1` writes directly to `out` with zero HBM scratch traffic).
/// Grid: (num_splits, ceil(M*8 / 16), 1), Block: (128, 1, 1), smem: 16576 bytes (`carve100`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_sliding_attn_splitkv_hmma_f16(
    q_in: *const u16,         // [M, 8, 128] f16 (flat [M*8, 128])
    q_k: *const u16,          // [M, 128] f16
    q_v: *const u16,          // [M, 128] f16
    ctx_kv_layer: *const u16, // [2, window_size, 128] f16
    partial_o: *mut f32,      // [M*8, num_splits, 128] f32
    partial_ml: *mut f32,     // [M*8, num_splits, 2] f32
    out: *mut u16,            // [M, 8, 128] f16 (direct write when active_splits == 1)
    q_pos0_ptr: *const i32,
    m: i32,
    window_size: i32,         // 2048
    is_causal: i32,
    num_splits: i32,
    out_inv_scale: f32,       // 1.0 / 256.0
) {
    let split_id = ctaid_x() as i32;
    let row0_tile = (ctaid_y() * 16) as i32;
    let num_rows = m * 8;
    if row0_tile >= num_rows || split_id >= num_splits || m <= 0 || window_size <= 0 || num_splits <= 0 {
        return;
    }

    let q_pos0 = *q_pos0_ptr;
    let mut p_min = q_pos0 - (window_size - 1);
    if p_min < 0 { p_min = 0; }
    let ctx_count = if q_pos0 > p_min { q_pos0 - p_min } else { 0 };
    let total_keys = ctx_count + m;

    let mut raw_per: u32;
    core::arch::asm!(
        "div.u32 {0}, {1}, {2};",
        out(reg32) raw_per,
        in(reg32) (total_keys + num_splits - 1) as u32,
        in(reg32) num_splits as u32,
        options(pure, nomem, nostack),
    );
    let k_per = (((raw_per as i32) + 31) & !31).max(32);
    let mut act_u: u32;
    core::arch::asm!(
        "div.u32 {0}, {1}, {2};",
        out(reg32) act_u,
        in(reg32) (total_keys + k_per - 1) as u32,
        in(reg32) k_per as u32,
        options(pure, nomem, nostack),
    );
    let active_splits = (act_u as i32).min(num_splits);
    if split_id >= active_splits {
        return;
    }
    let k_beg = split_id * k_per;
    let k_end = if k_beg + k_per < total_keys { k_beg + k_per } else { total_keys };

    let tid = tid_x();
    let hw = tid >> 5;   // 0..3
    let lane = tid & 31; // 0..31
    let q_scale = 0.08838834764831845f32; // 1 / sqrt(128)
    let win_u = window_size as usize;
    let win_mask = win_u - 1;
    let v_ring_base = ctx_kv_layer.add(win_u * 128);

    const D_STRIDE_B: u32 = 272; // 136 f16 (128 + 8 pad)
    const P_STRIDE_B: u32 = 80;  // 40 f16 (32 + 8 pad)

    // SMEM layout (16,576 B -> 5 CTAs/SM in 96 KiB carve100!):
    //   s_q[16][136]  f16 =  4352 B @ 0
    //   s_kv[32][136] f16 =  8704 B @ 4352
    //   s_s[16][32]   f32 =  2048 B @ 13056
    //   s_p[16][40]   f16 =  1280 B @ 15104
    //   s_m[16]       f32 =    64 B @ 16384
    //   s_l[16]       f32 =    64 B @ 16448
    //   s_alpha[16]   f32 =    64 B @ 16512
    let sb = smem_base_u32();
    let s_q = sb;
    let s_kv = sb + 4352;
    let s_s = sb + 13056;
    let s_p = sb + 15104;
    let s_m = sb + 16384;
    let s_l = sb + 16448;
    let s_alpha = sb + 16512;

    if tid < 16 {
        sts_f32(s_m + tid * 4, -1.0e30);
        sts_f32(s_l + tid * 4, 0.0);
        sts_f32(s_alpha + tid * 4, 1.0);
    }

    // Load Q [16, 128] f16 = 256 u4s (128 threads x 2)
    let mut iq = 0u32;
    while iq < 2 {
        let idx = tid + iq * 128;
        let r = idx >> 4;
        let c8 = idx & 15;
        let gr = row0_tile + (r as i32);
        let qv = if gr < num_rows {
            ldg_u4(q_in.add((gr as usize) * 128 + ((c8 * 8) as usize)) as *const u32)
        } else {
            [0u32; 4]
        };
        sts_u4(s_q + r * D_STRIDE_B + c8 * 16, qv);
        iq += 1;
    }
    bar_sync();

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_frag_row = qp_m + group * 4 + t;
    let b_frag_row = qp_n + group * 4 + t;
    let r_off = group * 4 + (t & 1);
    let c_off = t & 2;

    let mut o0 = [0.0f32; 8];
    let mut o1 = [0.0f32; 8];

    let mut kb = k_beg;
    while kb < k_end {
        // Load K [32, 128] f16 = 512 u4s (128 threads x 4)
        let mut ik = 0u32;
        while ik < 4 {
            let idx = tid + ik * 128;
            let kr = idx >> 4;
            let kc8 = idx & 15;
            let k_idx = kb + (kr as i32);
            let kv = if k_idx < k_end {
                if k_idx < ctx_count {
                    let slot = ((p_min + k_idx) as usize) & win_mask;
                    ldg_u4(ctx_kv_layer.add(slot * 128 + ((kc8 * 8) as usize)) as *const u32)
                } else {
                    let kj = (k_idx - ctx_count) as usize;
                    ldg_u4(q_k.add(kj * 128 + ((kc8 * 8) as usize)) as *const u32)
                }
            } else {
                [0u32; 4]
            };
            sts_u4(s_kv + kr * D_STRIDE_B + kc8 * 16, kv);
            ik += 1;
        }
        bar_sync();

        // Q@K^T: all 4 warps active (hw & 1 -> N half 0/16, hw >> 1 -> K half 0..128B / 128..256B)
        {
            let n0 = (hw & 1) * 16;
            let k_half_b = (hw >> 1) * 128;
            let a_rb = s_q + a_frag_row * D_STRIDE_B + k_half_b;
            let b_rb = s_kv + (n0 + b_frag_row) * D_STRIDE_B + k_half_b;
            let mut s_acc = [0.0f32; 8];
            let mut kk_b = 0u32;
            while kk_b < 128 {
                let av = lds_u4(a_rb + kk_b);
                let bv = lds_u4(b_rb + kk_b);
                s_acc = mma_m8n8k4_row_col_f32(av[0], av[1], bv[0], bv[1], s_acc);
                s_acc = mma_m8n8k4_row_col_f32(av[2], av[3], bv[2], bv[3], s_acc);
                kk_b += 16;
            }
            let r0 = qp_m + r_off; let r1 = r0 + 2;
            let c0 = n0 + qp_n + c_off;
            if hw < 2 {
                sts_f32(s_s + (r0 * 32 + c0) * 4, s_acc[0]);
                sts_f32(s_s + (r0 * 32 + c0 + 1) * 4, s_acc[1]);
                sts_f32(s_s + (r0 * 32 + c0 + 4) * 4, s_acc[4]);
                sts_f32(s_s + (r0 * 32 + c0 + 5) * 4, s_acc[5]);
                sts_f32(s_s + (r1 * 32 + c0) * 4, s_acc[2]);
                sts_f32(s_s + (r1 * 32 + c0 + 1) * 4, s_acc[3]);
                sts_f32(s_s + (r1 * 32 + c0 + 4) * 4, s_acc[6]);
                sts_f32(s_s + (r1 * 32 + c0 + 5) * 4, s_acc[7]);
            }
            bar_sync();
            if hw >= 2 {
                macro_rules! add_scale {
                    ($off:expr, $val:expr) => {{
                        let addr = s_s + ($off) * 4;
                        sts_f32(addr, (lds_f32(addr) + $val) * q_scale);
                    }};
                }
                add_scale!(r0 * 32 + c0, s_acc[0]);
                add_scale!(r0 * 32 + c0 + 1, s_acc[1]);
                add_scale!(r0 * 32 + c0 + 4, s_acc[4]);
                add_scale!(r0 * 32 + c0 + 5, s_acc[5]);
                add_scale!(r1 * 32 + c0, s_acc[2]);
                add_scale!(r1 * 32 + c0 + 1, s_acc[3]);
                add_scale!(r1 * 32 + c0 + 4, s_acc[6]);
                add_scale!(r1 * 32 + c0 + 5, s_acc[7]);
            }
        }
        bar_sync();

        // Online sliding-window + causal softmax (4 warps x 4 rows)
        {
            let k_idx = kb + (lane as i32);
            let kp = p_min + k_idx;
            let in_range = k_idx < k_end;
            let is_ctx = k_idx < ctx_count;
            let kj = k_idx - ctx_count;
            let mut rr = 0u32;
            while rr < 4 {
                let row = hw * 4 + rr;
                let gr = row0_tile + (row as i32);
                let qi = gr >> 3;
                let p_start_q = q_pos0 + qi - (window_size - 1);
                let valid = gr < num_rows
                    && in_range
                    && kp >= p_start_q
                    && (is_ctx || is_causal == 0 || kj <= qi);
                let sc = if valid { lds_f32(s_s + (row * 32 + lane) * 4) } else { -1.0e30 };
                let row_max = warp_reduce_max(sc);
                let old_m = lds_f32(s_m + row * 4);
                let new_m = fmax_f32(old_m, row_max);
                let alpha = fast_exp(old_m - new_m);
                let pr = if valid { fast_exp(sc - new_m) } else { 0.0 };
                let l_sum = warp_reduce_sum(pr);
                let pr_peer = shfl_bfly_f32(pr, 1);
                if (lane & 1) == 0 {
                    sts_u32(s_p + row * P_STRIDE_B + lane * 2, cvt_f32x2_to_f16x2(pr, pr_peer));
                }
                if lane == 0 {
                    sts_f32(s_m + row * 4, new_m);
                    sts_f32(s_l + row * 4, lds_f32(s_l + row * 4) * alpha + l_sum);
                    sts_f32(s_alpha + row * 4, alpha);
                }
                rr += 1;
            }
        }

        // Load V [32, 128] f16 into s_kv (no barrier needed before V load; single bar_sync syncs both s_p/s_alpha and s_kv!)
        let mut iv = 0u32;
        while iv < 4 {
            let idx = tid + iv * 128;
            let kr = idx >> 4;
            let kc8 = idx & 15;
            let k_idx = kb + (kr as i32);
            let vv = if k_idx < k_end {
                if k_idx < ctx_count {
                    let slot = ((p_min + k_idx) as usize) & win_mask;
                    ldg_u4(v_ring_base.add(slot * 128 + ((kc8 * 8) as usize)) as *const u32)
                } else {
                    let kj = (k_idx - ctx_count) as usize;
                    ldg_u4(q_v.add(kj * 128 + ((kc8 * 8) as usize)) as *const u32)
                }
            } else {
                [0u32; 4]
            };
            sts_u4(s_kv + kr * D_STRIDE_B + kc8 * 16, vv);
            iv += 1;
        }
        bar_sync();

        {
            let r0 = qp_m + r_off; let r1 = r0 + 2;
            let a0 = lds_f32(s_alpha + r0 * 4);
            let a1 = lds_f32(s_alpha + r1 * 4);
            o0[0] *= a0; o0[1] *= a0; o0[4] *= a0; o0[5] *= a0;
            o0[2] *= a1; o0[3] *= a1; o0[6] *= a1; o0[7] *= a1;
            o1[0] *= a0; o1[1] *= a0; o1[4] *= a0; o1[5] *= a0;
            o1[2] *= a1; o1[3] *= a1; o1[6] *= a1; o1[7] *= a1;
        }

        // P@V: 4 warps x 32 cols = 128 dims (2 accumulators o0, o1)
        {
            let d0_b = (hw * 32 + qp_n + group * 4) * 2;
            let a_rb = s_p + a_frag_row * P_STRIDE_B;
            let mut kk = 0u32;
            while kk < 32 {
                let ap = lds_u4(a_rb + kk * 2);
                let row0 = s_kv + (kk + t) * D_STRIDE_B + d0_b;
                let b00 = lds_u2(row0);
                let b01 = lds_u2(row0 + 32);
                o0 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b00[0], b00[1], o0);
                o1 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b01[0], b01[1], o1);
                let row1 = row0 + 4 * D_STRIDE_B;
                let b10 = lds_u2(row1);
                let b11 = lds_u2(row1 + 32);
                o0 = mma_m8n8k4_row_row_f32(ap[2], ap[3], b10[0], b10[1], o0);
                o1 = mma_m8n8k4_row_row_f32(ap[2], ap[3], b11[0], b11[1], o1);
                kk += 8;
            }
        }
        kb += 32;
        if kb < k_end {
            bar_sync();
        }
    }

    let r0 = qp_m + r_off;
    let r1 = r0 + 2;
    let gr0 = row0_tile + (r0 as i32);
    let gr1 = row0_tile + (r1 as i32);
    let d_base = (hw * 32 + qp_n + c_off) as usize;

    if active_splits == 1 {
        let l0 = lds_f32(s_l + r0 * 4);
        let l1 = lds_f32(s_l + r1 * 4);
        let inv0 = if l0 > 0.0 { out_inv_scale / l0 } else { 0.0 };
        let inv1 = if l1 > 0.0 { out_inv_scale / l1 } else { 0.0 };
        let st_direct = |o: [f32; 8], dc: usize| {
            if gr0 < num_rows {
                let op = out.add((gr0 as usize) * 128 + dc);
                *(op as *mut u32) = cvt_f32x2_to_f16x2(o[0] * inv0, o[1] * inv0);
                *(op.add(4) as *mut u32) = cvt_f32x2_to_f16x2(o[4] * inv0, o[5] * inv0);
            }
            if gr1 < num_rows {
                let op = out.add((gr1 as usize) * 128 + dc);
                *(op as *mut u32) = cvt_f32x2_to_f16x2(o[2] * inv1, o[3] * inv1);
                *(op.add(4) as *mut u32) = cvt_f32x2_to_f16x2(o[6] * inv1, o[7] * inv1);
            }
        };
        st_direct(o0, d_base);
        st_direct(o1, d_base + 16);
    } else {
        let ns_u = num_splits as usize;
        let sp_u = split_id as usize;
        if tid < 16 {
            let gr = row0_tile + (tid as i32);
            if gr < num_rows {
                let ml_off = ((gr as usize) * ns_u + sp_u) * 2;
                *partial_ml.add(ml_off) = lds_f32(s_m + tid * 4);
                *partial_ml.add(ml_off + 1) = lds_f32(s_l + tid * 4);
            }
        }
        let st_part = |o: [f32; 8], dc: usize| {
            if gr0 < num_rows {
                let base = ((gr0 as usize) * ns_u + sp_u) * 128 + dc;
                stg_u2(partial_o.add(base) as *mut u32, [o[0].to_bits(), o[1].to_bits()]);
                stg_u2(partial_o.add(base + 4) as *mut u32, [o[4].to_bits(), o[5].to_bits()]);
            }
            if gr1 < num_rows {
                let base = ((gr1 as usize) * ns_u + sp_u) * 128 + dc;
                stg_u2(partial_o.add(base) as *mut u32, [o[2].to_bits(), o[3].to_bits()]);
                stg_u2(partial_o.add(base + 4) as *mut u32, [o[6].to_bits(), o[7].to_bits()]);
            }
        };
        st_part(o0, d_base);
        st_part(o1, d_base + 16);
    }
}

/// Wave 6 DFlash2 Split-KV Stage 2: Exact FP32 LogSumExp merge (`0 SMEM, 0 barriers, instant exit when active_splits <= 1`)!
/// Grid: (M, 8, 1), Block: (128, 1, 1), smem: 0 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_sliding_attn_reduce_f16(
    partial_o: *const f32,  // [M*8, num_splits, 128] f32
    partial_ml: *const f32, // [M*8, num_splits, 2] f32
    out: *mut u16,          // [M, 8, 128] f16
    q_pos0_ptr: *const i32,
    m: i32,
    window_size: i32,
    num_splits: i32,
    out_inv_scale: f32,
) {
    let qi = ctaid_x() as i32;
    let h = ctaid_y() as i32;
    if qi >= m || h >= 8 || num_splits <= 0 || window_size <= 0 {
        return;
    }
    let q_pos0 = *q_pos0_ptr;
    let mut p_min = q_pos0 - (window_size - 1);
    if p_min < 0 { p_min = 0; }
    let ctx_count = if q_pos0 > p_min { q_pos0 - p_min } else { 0 };
    let total_keys = ctx_count + m;

    let mut raw_per: u32;
    core::arch::asm!(
        "div.u32 {0}, {1}, {2};",
        out(reg32) raw_per,
        in(reg32) (total_keys + num_splits - 1) as u32,
        in(reg32) num_splits as u32,
        options(pure, nomem, nostack),
    );
    let k_per = (((raw_per as i32) + 31) & !31).max(32);
    let mut act_u: u32;
    core::arch::asm!(
        "div.u32 {0}, {1}, {2};",
        out(reg32) act_u,
        in(reg32) (total_keys + k_per - 1) as u32,
        in(reg32) k_per as u32,
        options(pure, nomem, nostack),
    );
    let active_splits = (act_u as i32).min(num_splits);
    if active_splits <= 1 {
        return; // Stage 1 wrote directly to `out`!
    }

    let d = tid_x() as usize; // 0..127
    let row = (qi as usize) * 8 + (h as usize);
    let ns = num_splits as usize;
    let act = active_splits as usize;

    let mut m_tot = -1.0e30f32;
    let mut s = 0usize;
    while s < act {
        let ml_off = (row * ns + s) * 2;
        let ls = *partial_ml.add(ml_off + 1);
        if ls > 0.0f32 {
            let ms = *partial_ml.add(ml_off);
            if ms > m_tot { m_tot = ms; }
        }
        s += 1;
    }

    let mut l_tot = 0.0f32;
    let mut o_tot = 0.0f32;
    let mut s = 0usize;
    while s < act {
        let ml_off = (row * ns + s) * 2;
        let ls = *partial_ml.add(ml_off + 1);
        if ls > 0.0f32 {
            let ms = *partial_ml.add(ml_off);
            let w = fast_exp(ms - m_tot);
            l_tot += ls * w;
            let o_val = *partial_o.add((row * ns + s) * 128 + d);
            o_tot = fma_rn_f32(o_val, w, o_tot);
        }
        s += 1;
    }

    let inv = if l_tot > 0.0f32 { out_inv_scale / l_tot } else { 0.0f32 };
    *out.add(row * 128 + d) = cvt_f32_to_f16(o_tot * inv);
}

/// DFlash2 Range-Preserving Scaled SwiGLU for SM70 (`i_local = 3072`).
/// Unrolled 12 scalar registers (`v0..v11`) -> 0 bytes local-memory stack frame!
/// Grid: (M, 1, 1), Block: (256, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_silu_mul_scaled_f16(
    gate_up: *const u16,           // [M, 2 * i_local] f16
    inter_out: *mut u16,           // [M, i_local] f16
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

    macro_rules! eval_col {
        ($k:expr) => {{
            let col = tid + $k * 256;
            if col < il {
                let g = cvt_f16_to_f32(*gu_row.add(col)) * 32.0f32;
                let u = cvt_f16_to_f32(*gu_row.add(il + col)) * 32.0f32;
                let r = fast_silu(g) * u;
                let av = if r < 0.0 { -r } else { r };
                if av > max_abs { max_abs = av; }
                r
            } else {
                0.0f32
            }
        }};
    }
    let v0 = eval_col!(0);  let v1 = eval_col!(1);  let v2 = eval_col!(2);  let v3 = eval_col!(3);
    let v4 = eval_col!(4);  let v5 = eval_col!(5);  let v6 = eval_col!(6);  let v7 = eval_col!(7);
    let v8 = eval_col!(8);  let v9 = eval_col!(9);  let v10 = eval_col!(10); let v11 = eval_col!(11);

    let wm = warp_reduce_max(max_abs);
    if lane == 0 { *smem.add(warp) = wm; }
    bar_sync();
    if warp == 0 {
        let tot = warp_reduce_max(if lane < 8 { *smem.add(lane) } else { 0.0 });
        if lane == 0 {
            let mut rs = 1.0f32;
            let ratio = tot * (1.0f32 / 32752.0f32);
            if ratio > 1.0f32 {
                let bits = ratio.to_bits();
                let exp = (bits >> 23) & 0xFF;
                let mant = bits & 0x007FFFFF;
                let new_exp = if mant != 0 { exp + 1 } else { exp };
                rs = f32::from_bits(new_exp << 23);
            }
            *smem = rs;
            *row_scales_out.add(r_u) = rs;
            if !peer_row_scales_out.is_null() { stcg_f32(peer_row_scales_out.add(r_u), rs); }
        }
    }
    bar_sync();
    let inv_rs = 1.0f32 / (*smem);

    macro_rules! st_col {
        ($k:expr, $v:expr) => {{
            let col = tid + $k * 256;
            if col < il {
                *out_row.add(col) = cvt_f32_to_f16($v * inv_rs);
            }
        }};
    }
    st_col!(0, v0);  st_col!(1, v1);  st_col!(2, v2);  st_col!(3, v3);
    st_col!(4, v4);  st_col!(5, v5);  st_col!(6, v6);  st_col!(7, v7);
    st_col!(8, v8);  st_col!(9, v9);  st_col!(10, v10); st_col!(11, v11);
}

/// DFlash2 Fused TP=2 P2P wait+sum + GroupedConv.finish (side 1) + FP32 residual add + Standard RMSNorm!
/// Unrolled 8 scalar registers (`v0..v7`) -> 0 bytes local-memory stack frame!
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

    let mut ss = 0.0f32;
    macro_rules! eval_fin {
        ($i:expr) => {{
            let d = tid + $i * 256;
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
            ss += r_new * r_new;
            r_new
        }};
    }
    let v0 = eval_fin!(0); let v1 = eval_fin!(1); let v2 = eval_fin!(2); let v3 = eval_fin!(3);
    let v4 = eval_fin!(4); let v5 = eval_fin!(5); let v6 = eval_fin!(6); let v7 = eval_fin!(7);

    ss = warp_reduce_sum(ss);
    if lane == 0 { *smem.add(warp) = ss; }
    bar_sync();
    if warp == 0 {
        let tot = warp_reduce_sum(if lane < 8 { *smem.add(lane) } else { 0.0 });
        if lane == 0 { *smem = rsqrt_f32(tot * (1.0f32 / 2048.0f32) + eps); }
    }
    bar_sync();
    let inv = *smem;

    macro_rules! st_fin {
        ($i:expr, $v:expr) => {{
            let d = tid + $i * 256;
            let w = cvt_f16_to_f32(*norm_w.add(d));
            *norm_out.add(r_u * 2048 + d) = cvt_f32_to_f16($v * inv * w);
        }};
    }
    st_fin!(0, v0); st_fin!(1, v1); st_fin!(2, v2); st_fin!(3, v3);
    st_fin!(4, v4); st_fin!(5, v5); st_fin!(6, v6); st_fin!(7, v7);
}

/// DFlash2 LM-head Stage 1 (320-CTA Single-Pass Multi-Token + Parallel Warp-Only Epilogue!):
/// Grid: (320, 1, 1), Block: (128, 1, 1), smem: 4096 B.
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
        *s_ids.add(idx_init) = i32::MAX;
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
    num_blocks: i32,        // 320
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
        let mut best_i = i32::MAX;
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
                stcg_f32(peer_vals.add(out_idx), wv);
                stcg_u32(peer_ids.add(out_idx) as *mut u32, wi as u32);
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
    if lane == 0 && !peer_flag.is_null() {
        while (ld_volatile_u32(peer_flag) as i32).wrapping_sub(expected_seq as i32) < 0 {}
    }
    syncwarp(0xFFFFFFFF);

    let base = (mi as usize) * 16;
    let mut my_v = if lane < 16 {
        *loc_vals.add(base + lane)
    } else {
        ldcg_f32(peer_vals.add(base + lane - 16))
    };
    let my_id = if lane < 16 {
        *loc_ids.add(base + lane)
    } else {
        ld_volatile_u32(peer_ids.add(base + lane - 16) as *const u32) as i32
    };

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

/// Zero-Sync DFlash2 Draft -> Target Verify Token Glue Kernel!
/// Copies `[anchor_id, draft_ids[0..k_steps]]` into `verify_toks_out[dst_offset..]` directly on GPU
/// so Draft -> Verify runs on the same stream with ZERO CPU round-trip / sync / HtoD upload!
/// Grid: (1, 1, 1), Block: (32, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dflash_draft_to_verify_toks_i32(
    anchor_id: *const i32,
    draft_ids: *const i32,
    verify_toks_out: *mut i32,
    dst_offset: i32,
    k_steps: i32,
) {
    let tid = tid_x() as i32;
    let base = dst_offset as usize;
    if tid == 0 {
        *verify_toks_out.add(base) = *anchor_id;
    } else if tid <= k_steps {
        *verify_toks_out.add(base + (tid as usize)) = *draft_ids.add((tid - 1) as usize);
    }
}

/// Fused 1-Launch Speculative State Commit Kernel (GDN SSM + GDN Conv + PLE Conv + QSA Raw-K Ring!).
/// Supports arbitrary `dst_slot` (slot 0 or slot 1!).
/// Grid: (480 + 30 + 8 + 10 = 528, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn commit_spec_gdn_ple_kernel(
    gdn_ssm_dsts: *const u64,
    gdn_ssm_srcs: *const u64,
    gdn_conv_dsts: *const u64,
    gdn_conv_srcs: *const u64,
    qsa_rawk_dsts: *const u64,
    qsa_rawk_srcs: *const u64,
    ple_dst: *mut u32,
    ple_src: *const u32,
    dst_slot: i32,
    last_valid_idx: i32,
) {
    let bid = ctaid_x() as usize;
    let tid = tid_x() as usize;
    let slot = dst_slot as usize;
    let idx = last_valid_idx as usize;
    if bid < 480 {
        let layer = bid >> 4;
        let tile = bid & 15;
        let dst_base = (*gdn_ssm_dsts.add(layer) as *mut u32).add(slot * 262144 + tile * 16384);
        let src_base = (*gdn_ssm_srcs.add(layer) as *const u32).add(idx * 262144 + tile * 16384);
        let mut i = 0usize;
        while i < 16 {
            let off = (i * 256 + tid) * 4;
            stg_u4(dst_base.add(off), ldg_u4(src_base.add(off)));
            i += 1;
        }
    } else if bid < 510 {
        let layer = bid - 480;
        let dst_base = (*gdn_conv_dsts.add(layer) as *mut u32).add(slot * 6144);
        let src_base = (*gdn_conv_srcs.add(layer) as *const u32).add(idx * 6144);
        let mut i = 0usize;
        while i < 6 {
            let off = (i * 256 + tid) * 4;
            stg_u4(dst_base.add(off), ldg_u4(src_base.add(off)));
            i += 1;
        }
    } else if bid < 518 {
        let tile = bid - 510;
        let dst_base = ple_dst.add(slot * 36864);
        let src_base = ple_src.add(idx * 36864);
        let mut vec_i = tile * 256 + tid;
        while vec_i < 9216 {
            let off = vec_i * 4;
            stg_u4(dst_base.add(off), ldg_u4(src_base.add(off)));
            vec_i += 2048;
        }
    } else if bid < 528 {
        if tid < 64 && !qsa_rawk_dsts.is_null() && !qsa_rawk_srcs.is_null() {
            let layer = bid - 518;
            let dst_base = (*qsa_rawk_dsts.add(layer) as *mut u32).add(slot * 256);
            let src_base = (*qsa_rawk_srcs.add(layer) as *const u32).add(idx * 256);
            let off = tid * 4;
            stg_u4(dst_base.add(off), ldg_u4(src_base.add(off)));
        }
    }
}

/// Commit spec-verify snapshots for B=2 sequences simultaneously (`seq 0 -> slot0`, `seq 1 -> slot1`),
/// including GDN SSM, GDN Conv, PLE Conv, and all 10 QSA Raw-K rings!
/// Grid: (528, 2, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn commit_spec_gdn_ple_batch2_kernel(
    gdn_ssm_dsts: *const u64,
    gdn_ssm_srcs: *const u64,
    gdn_conv_dsts: *const u64,
    gdn_conv_srcs: *const u64,
    qsa_rawk_dsts: *const u64,
    qsa_rawk_srcs: *const u64,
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
    } else if bid < 528 {
        if tid < 64 && !qsa_rawk_dsts.is_null() && !qsa_rawk_srcs.is_null() {
            let layer = bid - 518;
            let dst_base = (*qsa_rawk_dsts.add(layer) as *mut u32).add(dst_slot * 256);
            let src_base = (*qsa_rawk_srcs.add(layer) as *const u32).add(src_idx * 256);
            let off = tid * 4;
            stg_u4(dst_base.add(off), ldg_u4(src_base.add(off)));
        }
    }
}
