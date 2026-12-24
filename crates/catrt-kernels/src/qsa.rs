//! Pure-Rust SM70 QSA (Qwen Sparse Attention) kernels!
//! Zero `core::panicking` branches, zero local-memory stack frames, 1-warp-per-head `ldg_u2` decode,
//! and speculative-safe `qsa_raw_k_rings` snapshotting!
use crate::sm70_intrinsics::*;

/// NeoX partial RoPE on a vector of length `d` stored in `smem[0..d]` for first `rotary_dim` (64).
#[inline(always)]
unsafe fn neox_rope_inplace_f32(smem: *mut f32, d_idx: usize, pos: f32, rotary_dim: usize, theta: f32) {
    let half = rotary_dim >> 1; // 32
    if d_idx < half {
        let exp_arg = (d_idx as f32) * (2.0f32 / (rotary_dim as f32));
        let inv_freq = if theta == 1.0e7f32 {
            fast_exp(-16.11809565095832f32 * exp_arg)
        } else {
            let lg: f32;
            core::arch::asm!("lg2.approx.f32 {}, {};", out(reg32) lg, in(reg32) theta, options(pure, nomem, nostack));
            ex2_approx(-lg * exp_arg)
        };
        let angle = pos * inv_freq;
        let (s, c) = sin_cos_f32(angle);
        let x0 = *smem.add(d_idx);
        let x1 = *smem.add(d_idx + half);
        *smem.add(d_idx) = x0 * c - x1 * s;
        *smem.add(d_idx + half) = x1 * c + x0 * s;
    }
}

/// Fused QSA QK GemmaRMSNorm + Partial NeoX RoPE(64) + Gate Extract + FP8 E4M3 KV Cache Write!
/// Grid: (num_tokens, Hq_local + 1, 1), Block: (256, 1, 1), smem: 1056 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_prep_qk_rope_fp8_write(
    q_gate_in: *const u16,  // [num_tokens, Hq_local * 512] f16
    k_in: *const u16,       // [num_tokens, Hkv_local * 256] f16 (Hkv_local=1)
    v_in: *const u16,       // [num_tokens, Hkv_local * 256] f16
    q_norm_w: *const u16,   // [256] f16 (GemmaRMSNorm: 1 + w)
    k_norm_w: *const u16,   // [256] f16 (GemmaRMSNorm: 1 + w)
    positions: *const i32,  // [num_tokens]
    q_out: *mut u16,        // [num_tokens, Hq_local, 256] f16
    gate_out: *mut u16,     // [num_tokens, Hq_local, 256] f16
    k_cache_fp8: *mut u8,   // [num_blocks, block_size, 256] e4m3fn
    v_cache_fp8: *mut u8,   // [num_blocks, block_size, 256] e4m3fn
    slot_mapping: *const i64,// [num_tokens] physical KV slot (`block * block_size + off`)
    num_tokens: i32,
    hq_local: i32,
    qkv_stride: i32,
    inv_k_scale: f32,
    inv_v_scale: f32,
    rope_theta: f32,
    eps: f32,
) {
    let tok = ctaid_x() as i32;
    if tok >= num_tokens {
        return;
    }
    let h_idx = ctaid_y() as i32;
    let d = tid_x() as usize; // 0..255
    let warp = d >> 5;
    let lane = d & 31;
    let tok_u = tok as usize;
    let pos = *positions.add(tok_u) as f32;

    let smem = dyn_smem_ptr() as *mut f32;
    let s_vec = smem;            // [256] f32
    let s_red = smem.add(256);   // [8] f32

    if h_idx < hq_local {
        let h = h_idx as usize;
        let q_row_st = if qkv_stride > 0 { qkv_stride as usize } else { (hq_local as usize) * 512 };
        let qg_base = q_gate_in.add(tok_u * q_row_st + h * 512);
        let qv = cvt_f16_to_f32(*qg_base.add(d));
        let gv = *qg_base.add(256 + d);
        let nw = cvt_f16_to_f32(*q_norm_w.add(d));

        let ss = warp_reduce_sum(qv * qv);
        if lane == 0 { *s_red.add(warp) = ss; }
        bar_sync();
        if warp == 0 {
            let tot = warp_reduce_sum(if lane < 8 { *s_red.add(lane) } else { 0.0 });
            if lane == 0 { *s_red = rsqrt_f32(tot * (1.0 / 256.0) + eps); }
        }
        bar_sync();
        *s_vec.add(d) = qv * (*s_red) * (1.0 + nw);
        bar_sync();
        neox_rope_inplace_f32(s_vec, d, pos, 64, rope_theta);
        bar_sync();
        let o_off = (tok_u * (hq_local as usize) + h) * 256 + d;
        *q_out.add(o_off) = cvt_f32_to_f16(*s_vec.add(d));
        *gate_out.add(o_off) = gv;
    } else {
        let kv_row_st = if qkv_stride > 0 { qkv_stride as usize } else { 256 };
        let kv = cvt_f16_to_f32(*k_in.add(tok_u * kv_row_st + d));
        let vv = cvt_f16_to_f32(*v_in.add(tok_u * kv_row_st + d));
        let nw = cvt_f16_to_f32(*k_norm_w.add(d));

        let ss = warp_reduce_sum(kv * kv);
        if lane == 0 { *s_red.add(warp) = ss; }
        bar_sync();
        if warp == 0 {
            let tot = warp_reduce_sum(if lane < 8 { *s_red.add(lane) } else { 0.0 });
            if lane == 0 { *s_red = rsqrt_f32(tot * (1.0 / 256.0) + eps); }
        }
        bar_sync();
        *s_vec.add(d) = kv * (*s_red) * (1.0 + nw);
        bar_sync();
        neox_rope_inplace_f32(s_vec, d, pos, 64, rope_theta);
        bar_sync();

        let slot = *slot_mapping.add(tok_u);
        if slot >= 0 {
            let off = (slot as usize) * 256 + d;
            *k_cache_fp8.add(off) = f32_to_e4m3fn(*s_vec.add(d) * inv_k_scale);
            *v_cache_fp8.add(off) = f32_to_e4m3fn(vv * inv_v_scale);
        }
    }
}

/// Zero-Barrier Warp-Owned FP8 E4M3 Causal Decode/Verify Attention with Fused Sigmoid Output Gate (`D=256, Hkv=1`)!
/// 1 warp (32 lanes x 8 FP8 bytes via 64-bit `ldg_u2` + branchless `deq_fp8x4_pow_neg8`) owns 1 full Q-head (`D=256`)!
/// 4 warps/CTA = 4 Q-heads sharing L1 KV lines, ZERO `bar_sync()` inside the KV loop, 8x wider loads, 0 B dynamic SMEM!
/// Grid: ((hq_local + 3) / 4, num_q, 1) (= (2, M, 1)), Block: (128, 1, 1), smem: 0 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_fp8_causal_attn_decode_f16(
    q_in: *const u16,          // [num_q, Hq_local, 256] f16
    gate_in: *const u16,       // [num_q, Hq_local, 256] f16
    k_cache_fp8: *const u8,    // [num_blocks, block_size, 256] e4m3fn
    v_cache_fp8: *const u8,    // [num_blocks, block_size, 256] e4m3fn
    block_table: *const i32,   // [num_seqs, max_blocks_per_seq]
    q_to_seq: *const i32,      // [num_q]
    q_pos: *const i32,         // [num_q] logical causal position (attends 0..=q_pos)
    out: *mut u16,             // [num_q, Hq_local, 256] f16
    num_q: i32,
    hq_local: i32,
    block_size: i32,           // 4096
    max_blocks_per_seq: i32,
    k_scale: f32,
    v_scale: f32,
    attn_scale: f32,           // 1.0 / sqrt(256) = 0.0625
) {
    let qi = ctaid_y() as i32;
    let tid = tid_x() as usize;
    let warp = tid >> 5;       // 0..3
    let lane = tid & 31;       // 0..31 -> owns 8 dims: lane*8 .. lane*8+8
    let h = (ctaid_x() as usize) * 4 + warp;
    let hq = hq_local as usize;
    if qi >= num_q || h >= hq || block_size <= 0 {
        return;
    }

    let qi_u = qi as usize;
    let d8 = lane * 8;
    let d_u32 = lane * 4;
    let raw_pos = *q_pos.add(qi_u);
    if raw_pos < 0 {
        let o_u32 = out.add((qi_u * hq + h) * 256) as *mut u32;
        stg_u4(o_u32.add(d_u32), [0u32; 4]);
        return;
    }
    let pos = raw_pos as usize;
    let bs = block_size as usize;
    let seq = if q_to_seq.is_null() { 0 } else { (*q_to_seq.add(qi_u)).max(0) as usize };

    // `deq_fp8x4_pow_neg8` scales FP8 values by 2^-8, so multiply q_scale & v_scale by 256.0!
    let q_sc = attn_scale * k_scale * 256.0f32;
    let v_sc = v_scale * 256.0f32;

    let q_u32 = q_in.add((qi_u * hq + h) * 256) as *const u32;
    let qv = ldg_u4(q_u32.add(d_u32));

    let mut m_i = -1.0e30f32;
    let mut l_i = 0.0f32;
    let (mut o0, mut o1, mut o2, mut o3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut o4, mut o5, mut o6, mut o7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    let bt_row = block_table.add(seq * (max_blocks_per_seq as usize));
    let total_toks = pos + 1;
    let last_blk = pos / bs;
    let mut blk_idx = 0usize;
    let mut blk_start = 0usize;

    while blk_idx <= last_blk {
        let phys_i = *bt_row.add(blk_idx);
        if phys_i < 0 {
            break;
        }
        let phys_blk = phys_i as usize;
        let blk_base = phys_blk * bs * 256 + d8;
        let rem = total_toks - blk_start;
        let blk_end = if rem > bs { bs } else { rem };

        let mut blk_off = 0usize;
        while blk_off + 2 <= blk_end {
            let off0 = blk_base + blk_off * 256;
            let off1 = off0 + 256;
            let kw0 = ldg_u2(k_cache_fp8.add(off0) as *const u32);
            let kw1 = ldg_u2(k_cache_fp8.add(off1) as *const u32);
            let ka0 = deq_fp8x4_pow_neg8(kw0[0]); let kb0 = deq_fp8x4_pow_neg8(kw0[1]);
            let ka1 = deq_fp8x4_pow_neg8(kw1[0]); let kb1 = deq_fp8x4_pow_neg8(kw1[1]);
            let sc0 = warp_reduce_sum(dot8_u4_f32_exact(qv, [ka0[0], ka0[1], kb0[0], kb0[1]], 0.0f32)) * q_sc;
            let sc1 = warp_reduce_sum(dot8_u4_f32_exact(qv, [ka1[0], ka1[1], kb1[0], kb1[1]], 0.0f32)) * q_sc;

            let mut new_m = m_i;
            if sc0 > new_m { new_m = sc0; }
            if sc1 > new_m { new_m = sc1; }
            let alpha = fast_exp(m_i - new_m);
            let w0 = fast_exp(sc0 - new_m);
            let w1 = fast_exp(sc1 - new_m);

            let vw0 = ldg_u2(v_cache_fp8.add(off0) as *const u32);
            let vw1 = ldg_u2(v_cache_fp8.add(off1) as *const u32);
            let va0 = deq_fp8x4_pow_neg8(vw0[0]); let vb0 = deq_fp8x4_pow_neg8(vw0[1]);
            let va1 = deq_fp8x4_pow_neg8(vw1[0]); let vb1 = deq_fp8x4_pow_neg8(vw1[1]);

            let (v00, v01) = cvt_f16x2_to_f32x2(va0[0]); let (v02, v03) = cvt_f16x2_to_f32x2(va0[1]);
            let (v04, v05) = cvt_f16x2_to_f32x2(vb0[0]); let (v06, v07) = cvt_f16x2_to_f32x2(vb0[1]);
            let (v10, v11) = cvt_f16x2_to_f32x2(va1[0]); let (v12, v13) = cvt_f16x2_to_f32x2(va1[1]);
            let (v14, v15) = cvt_f16x2_to_f32x2(vb1[0]); let (v16, v17) = cvt_f16x2_to_f32x2(vb1[1]);

            o0 = o0 * alpha + w0 * v00 + w1 * v10;
            o1 = o1 * alpha + w0 * v01 + w1 * v11;
            o2 = o2 * alpha + w0 * v02 + w1 * v12;
            o3 = o3 * alpha + w0 * v03 + w1 * v13;
            o4 = o4 * alpha + w0 * v04 + w1 * v14;
            o5 = o5 * alpha + w0 * v05 + w1 * v15;
            o6 = o6 * alpha + w0 * v06 + w1 * v16;
            o7 = o7 * alpha + w0 * v07 + w1 * v17;
            l_i = l_i * alpha + w0 + w1;
            m_i = new_m;
            blk_off += 2;
        }
        while blk_off < blk_end {
            let off = blk_base + blk_off * 256;
            let kw = ldg_u2(k_cache_fp8.add(off) as *const u32);
            let ka = deq_fp8x4_pow_neg8(kw[0]); let kb = deq_fp8x4_pow_neg8(kw[1]);
            let sc = warp_reduce_sum(dot8_u4_f32_exact(qv, [ka[0], ka[1], kb[0], kb[1]], 0.0f32)) * q_sc;
            let new_m = if sc > m_i { sc } else { m_i };
            let alpha = fast_exp(m_i - new_m);
            let prob = fast_exp(sc - new_m);
            let vw = ldg_u2(v_cache_fp8.add(off) as *const u32);
            let va = deq_fp8x4_pow_neg8(vw[0]); let vb = deq_fp8x4_pow_neg8(vw[1]);
            let (v0, v1) = cvt_f16x2_to_f32x2(va[0]); let (v2, v3) = cvt_f16x2_to_f32x2(va[1]);
            let (v4, v5) = cvt_f16x2_to_f32x2(vb[0]); let (v6, v7) = cvt_f16x2_to_f32x2(vb[1]);
            o0 = o0 * alpha + prob * v0; o1 = o1 * alpha + prob * v1;
            o2 = o2 * alpha + prob * v2; o3 = o3 * alpha + prob * v3;
            o4 = o4 * alpha + prob * v4; o5 = o5 * alpha + prob * v5;
            o6 = o6 * alpha + prob * v6; o7 = o7 * alpha + prob * v7;
            l_i = l_i * alpha + prob;
            m_i = new_m;
            blk_off += 1;
        }
        blk_idx += 1;
        blk_start += bs;
    }

    let inv_l = v_sc / (if l_i > 0.0f32 { l_i } else { 1.0f32 });
    let g_u32 = gate_in.add((qi_u * hq + h) * 256) as *const u32;
    let gv = ldg_u4(g_u32.add(d_u32));
    let (g0, g1) = cvt_f16x2_to_f32x2(gv[0]);
    let (g2, g3) = cvt_f16x2_to_f32x2(gv[1]);
    let (g4, g5) = cvt_f16x2_to_f32x2(gv[2]);
    let (g6, g7) = cvt_f16x2_to_f32x2(gv[3]);
    let o_u32 = out.add((qi_u * hq + h) * 256) as *mut u32;
    stg_u4(o_u32.add(d_u32), [
        cvt_f32x2_to_f16x2(o0 * inv_l * fast_sigmoid(g0), o1 * inv_l * fast_sigmoid(g1)),
        cvt_f32x2_to_f16x2(o2 * inv_l * fast_sigmoid(g2), o3 * inv_l * fast_sigmoid(g3)),
        cvt_f32x2_to_f16x2(o4 * inv_l * fast_sigmoid(g4), o5 * inv_l * fast_sigmoid(g5)),
        cvt_f32x2_to_f16x2(o6 * inv_l * fast_sigmoid(g6), o7 * inv_l * fast_sigmoid(g7)),
    ]);
}

/// QSA Indexer Pre-processing + Compress-4 Pool + GemmaRMSNorm + Partial NeoX RoPE(64)!
/// Stores raw keys in ring cache via `qsa_update_raw_k_ring_f16` and writes compressed keys on every completed 4-token group.
/// Grid: (num_tokens, 5, 1) — `ctaid_y` 0..3 = iq heads, 4 = ik head; Block: (128, 1, 1), smem: 528 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_indexer_prep_f16(
    iq_in: *const u16,          // [num_tokens, 4, 128] f16
    ik_in: *const u16,          // [num_tokens, 1, 128] f16
    q_norm_w: *const u16,       // [128] f16 (GemmaRMSNorm: 1 + w)
    k_norm_w: *const u16,       // [128] f16 (GemmaRMSNorm: 1 + w)
    positions: *const i32,      // [num_tokens]
    raw_k_cache: *mut u16,      // [num_seqs, 4, 128] f16 ring buffer (slot = pos % 4)
    comp_k_cache: *mut u16,     // [num_blocks, block_size/4, 128] f16
    q_to_seq: *const i32,       // [num_tokens] (or null -> slot 0)
    comp_slot_map: *const i64,  // [num_tokens] compressed slot if (pos % 4 == 3), else -1
    iq_out: *mut u16,           // [num_tokens, 4, 128] f16
    num_tokens: i32,
    rope_theta: f32,
    eps: f32,
    qk_stride: i32,             // row stride of fused qsa_idx_qk (640 f16!)
) {
    let tok = ctaid_x() as i32;
    if tok >= num_tokens {
        return;
    }
    let head = ctaid_y() as i32;
    let d = tid_x() as usize; // 0..127
    let warp = d >> 5;
    let lane = d & 31;
    let tok_u = tok as usize;
    let qks = qk_stride as usize;
    let pos = *positions.add(tok_u);
    let smem = dyn_smem_ptr() as *mut f32;
    let s_vec = smem;          // [128] f32
    let s_red = smem.add(128); // [4] f32

    if head < 4 {
        let h = head as usize;
        let qv = cvt_f16_to_f32(*iq_in.add(tok_u * qks + h * 128 + d));
        let nw = cvt_f16_to_f32(*q_norm_w.add(d));
        let ss = warp_reduce_sum(qv * qv);
        if lane == 0 { *s_red.add(warp) = ss; }
        bar_sync();
        let inv = rsqrt_f32((*s_red + *s_red.add(1) + *s_red.add(2) + *s_red.add(3)) * (1.0 / 128.0) + eps);
        *s_vec.add(d) = qv * inv * (1.0 + nw);
        bar_sync();
        neox_rope_inplace_f32(s_vec, d, pos as f32, 64, rope_theta);
        bar_sync();
        *iq_out.add((tok_u * 4 + h) * 128 + d) = cvt_f32_to_f16(*s_vec.add(d));
    } else if (pos & 3) == 3 {
        let cslot = *comp_slot_map.add(tok_u);
        if cslot >= 0 {
            let seq_id = if q_to_seq.is_null() { 0 } else { *q_to_seq.add(tok_u) };
            let seq = seq_id.max(0) as usize;
            let rbase = raw_k_cache.add(seq * 4 * 128 + d);
            let mut sum = 0.0f32;
            let mut j = 0usize;
            while j < 4 {
                let dist = 3usize - j;
                let same_prev = tok_u >= dist
                    && (q_to_seq.is_null() || *q_to_seq.add(tok_u - dist) == seq_id)
                    && *positions.add(tok_u - dist) == pos - (dist as i32);
                let k_val = if same_prev {
                    *ik_in.add((tok_u - dist) * qks + d)
                } else {
                    *rbase.add(j * 128)
                };
                sum += cvt_f16_to_f32(k_val);
                j += 1;
            }
            let mean = sum * 0.25f32;
            let nw = cvt_f16_to_f32(*k_norm_w.add(d));
            let ss = warp_reduce_sum(mean * mean);
            if lane == 0 { *s_red.add(warp) = ss; }
            bar_sync();
            let inv = rsqrt_f32((*s_red + *s_red.add(1) + *s_red.add(2) + *s_red.add(3)) * (1.0 / 128.0) + eps);
            *s_vec.add(d) = mean * inv * (1.0 + nw);
            bar_sync();
            neox_rope_inplace_f32(s_vec, d, (pos - 3) as f32, 64, rope_theta);
            bar_sync();
            *comp_k_cache.add((cslot as usize) * 128 + d) = cvt_f32_to_f16(*s_vec.add(d));
        }
    }
}

/// Race-free & speculative-rollback-safe commit of indexer raw K ring buffer `[MAX_SEQS, 4, 128] f16`!
/// - When `t_per_seq > 0` (decode / spec-verify `m8_batch`, `Grid: (num_seqs, 1, 1), Block: (128, 1, 1)`):
///   CTA `b = ctaid_x()` updates `[r0, r1, r2, r3]` in registers across `t = 0..t_per_seq`, writes per-token
///   snapshots to `raw_k_snap_out` (if non-null), and only commits `raw_k_cache` when `update_state != 0`!
/// - When `t_per_seq <= 0` (prefill, `Grid: (1, 1, 1), Block: (128, 1, 1)`):
///   Commits all sequence tail tokens cleanly without dropping earlier sequences in multi-seq ragged batches.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_update_raw_k_ring_f16(
    ik_in: *const u16,
    positions: *const i32,
    raw_k_cache: *mut u16,
    raw_k_snap_out: *mut u16, // optional [num_tokens, 4, 128] f16 (or null)
    q_to_seq: *const i32,
    seq_slots: *const i32,    // optional [num_seqs] (or null)
    num_tokens: i32,
    qk_stride: i32,
    t_per_seq: i32,
    update_state: i32,
) {
    let d = tid_x() as usize;
    if d >= 128 || num_tokens <= 0 {
        return;
    }
    let qks = qk_stride as usize;

    if t_per_seq > 0 {
        let b = ctaid_x() as usize;
        let t_u = t_per_seq as usize;
        let base_tok = b * t_u;
        if base_tok >= (num_tokens as usize) {
            return;
        }
        let seq = if !seq_slots.is_null() {
            (*seq_slots.add(b)).max(0) as usize
        } else if !q_to_seq.is_null() {
            (*q_to_seq.add(base_tok)).max(0) as usize
        } else {
            b
        };
        let rbase = raw_k_cache.add(seq * 4 * 128);
        let mut r0 = *rbase.add(0 * 128 + d);
        let mut r1 = *rbase.add(1 * 128 + d);
        let mut r2 = *rbase.add(2 * 128 + d);
        let mut r3 = *rbase.add(3 * 128 + d);

        let mut t = 0usize;
        while t < t_u && (base_tok + t) < (num_tokens as usize) {
            let tu = base_tok + t;
            let pos = *positions.add(tu);
            let kv = *ik_in.add(tu * qks + d);
            match pos & 3 {
                0 => r0 = kv,
                1 => r1 = kv,
                2 => r2 = kv,
                _ => r3 = kv,
            }
            if !raw_k_snap_out.is_null() {
                let sbase = raw_k_snap_out.add(tu * 4 * 128);
                *sbase.add(0 * 128 + d) = r0;
                *sbase.add(1 * 128 + d) = r1;
                *sbase.add(2 * 128 + d) = r2;
                *sbase.add(3 * 128 + d) = r3;
            }
            t += 1;
        }
        if update_state != 0 {
            *rbase.add(0 * 128 + d) = r0;
            *rbase.add(1 * 128 + d) = r1;
            *rbase.add(2 * 128 + d) = r2;
            *rbase.add(3 * 128 + d) = r3;
        }
        return;
    }

    // Prefill mode (`Grid: (1, 1, 1)`): fast last-4 path when single-sequence, full scan if multi-sequence!
    let nt_u = num_tokens as usize;
    let first_seq = if q_to_seq.is_null() { 0 } else { *q_to_seq };
    let last_seq = if q_to_seq.is_null() { 0 } else { *q_to_seq.add(nt_u - 1) };
    let start = if first_seq == last_seq && num_tokens > 4 {
        num_tokens - 4
    } else {
        0
    };
    let mut t = start;
    while t < num_tokens {
        let tu = t as usize;
        let seq = if q_to_seq.is_null() { 0 } else { (*q_to_seq.add(tu)).max(0) as usize };
        let pos = *positions.add(tu);
        let rslot = (pos & 3) as usize;
        *raw_k_cache.add((seq * 4 + rslot) * 128 + d) = *ik_in.add(tu * qks + d);
        t += 1;
    }
}

/// QSA Indexer Score kernel: computes `score[q, g] = sum_{h=0..3} relu(dot(iq[q, h], ck[g])) / sqrt(128)`
/// for all visible compressed groups `0..num_groups`.
/// Grid: (num_groups_tiles, num_q, 1), Block: (128, 1, 1) (4 warps = 4 groups/CTA!).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_indexer_score_f16(
    iq: *const u16,            // [num_q, 4, 128] f16
    comp_k_cache: *const u16,  // [num_blocks, comp_block_size, 128] f16
    block_table: *const i32,   // [num_seqs, max_blocks_per_seq]
    q_to_seq: *const i32,      // [num_q]
    q_num_groups: *const i32,  // [num_q] number of complete 4-token groups visible
    scores_out: *mut f32,      // [num_q, max_groups]
    num_q: i32,
    comp_block_size: i32,      // block_size / 4 = 1024
    max_blocks_per_seq: i32,
    max_groups: i32,
) {
    let warp = (tid_x() >> 5) as usize;
    let lane = (tid_x() & 31) as usize;
    let g = (ctaid_x() * 4 + (warp as u32)) as i32;
    let qi = ctaid_y() as i32;
    if qi >= num_q || g >= max_groups || comp_block_size <= 0 {
        return;
    }
    let vis_g = *q_num_groups.add(qi as usize);
    if g >= vis_g {
        if lane == 0 {
            *scores_out.add((qi as usize) * (max_groups as usize) + (g as usize)) = -1.0e30f32;
        }
        return;
    }
    let seq = if q_to_seq.is_null() { 0 } else { (*q_to_seq.add(qi as usize)).max(0) as usize };
    let cbs = comp_block_size as usize;
    let g_u = g as usize;
    let blk_idx = g_u / cbs;
    let blk_off = g_u - blk_idx * cbs;
    let phys_i = *block_table.add(seq * (max_blocks_per_seq as usize) + blk_idx);
    if phys_i < 0 {
        if lane == 0 {
            *scores_out.add((qi as usize) * (max_groups as usize) + g_u) = -1.0e30f32;
        }
        return;
    }
    let phys_blk = phys_i as usize;
    let ck_ptr = comp_k_cache.add((phys_blk * cbs + blk_off) * 128) as *const u32;
    let iq_ptr = iq.add((qi as usize) * 4 * 128) as *const u32;

    let c0 = ldg_u2(ck_ptr.add(lane * 2));
    let (k0, k1) = cvt_f16x2_to_f32x2(c0[0]);
    let (k2, k3) = cvt_f16x2_to_f32x2(c0[1]);

    let mut total = 0.0f32;
    let mut h = 0usize;
    while h < 4 {
        let qv = ldg_u2(iq_ptr.add(h * 64 + lane * 2));
        let (a0, a1) = cvt_f16x2_to_f32x2(qv[0]);
        let (a2, a3) = cvt_f16x2_to_f32x2(qv[1]);
        let dot = warp_reduce_sum(a0 * k0 + a1 * k1 + a2 * k2 + a3 * k3);
        if dot > 0.0f32 { total += dot; }
        h += 1;
    }
    if lane == 0 {
        *scores_out.add((qi as usize) * (max_groups as usize) + g_u) = total * 0.08838834764831845f32;
    }
}

/// Wave 5 Persistent Dynamic-Range Batched QSA Indexer Score for Decode (`num_q = 1..=8`, 100% CUDA-graph safe)!
/// Stages `iq[num_q, 4, 128]` into 8 KiB SMEM ONCE, loops ONLY up to `max(q_num_groups[0..num_q])` (eliminates
/// 87.5%+ dead CTAs & dead `-1e30` HBM writes!), and reuses each `comp_k[g]` load across all same-seq queries (6x less HBM!).
/// Grid: (160, 1, 1), Block: (128, 1, 1), smem: 8192 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_indexer_score_m8_f16(
    iq: *const u16,            // [num_q, 4, 128] f16
    comp_k_cache: *const u16,  // [num_blocks, comp_block_size, 128] f16
    block_table: *const i32,   // [num_seqs, max_blocks_per_seq]
    q_to_seq: *const i32,      // [num_q] (or null -> 0)
    q_num_groups: *const i32,  // [num_q]
    scores_out: *mut f32,      // [num_q, max_groups]
    num_q: i32,
    comp_block_size: i32,      // 1024
    max_blocks_per_seq: i32,
    max_groups: i32,
) {
    if num_q <= 0 || num_q > 8 || comp_block_size <= 0 || max_groups <= 0 {
        return;
    }
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let m_u = num_q as usize;
    let cbs = comp_block_size as usize;
    let mb = max_blocks_per_seq as usize;
    let mg_u = max_groups as usize;
    let sb = smem_base_u32(); // s_iq[num_q][4][128] f16 <= 8192 B

    // 1. Cooperatively stage iq[0..num_q, 0..4, 0..128] into SMEM once (0 bank conflicts!)
    let total_u4 = (num_q as u32) * 64;
    let mut idx = tid;
    while idx < total_u4 {
        let v = ldg_u4((iq as *const u32).add((idx as usize) * 4));
        sts_u4(sb + idx * 16, v);
        idx += 128;
    }
    bar_sync();

    let mut vis_g = [0i32; 8];
    let mut seqs = [0usize; 8];
    let mut max_vis_g = 0i32;
    let mut same_seq = true;
    let mut qi = 0usize;
    while qi < m_u {
        let mut vg = *q_num_groups.add(qi);
        if vg < 0 { vg = 0; } else if vg > max_groups { vg = max_groups; }
        vis_g[qi] = vg;
        if vg > max_vis_g { max_vis_g = vg; }
        let sq = if q_to_seq.is_null() { 0usize } else { (*q_to_seq.add(qi)).max(0) as usize };
        seqs[qi] = sq;
        if sq != seqs[0] { same_seq = false; }
        qi += 1;
    }
    if max_vis_g <= 0 {
        return;
    }

    const INV_SQRT128: f32 = 0.08838834764831845f32;
    let stride_g = (nctaid_x() * 4) as i32;
    let lane_b = lane * 8;
    let lane2 = (lane as usize) * 2;

    let mut g = (ctaid_x() * 4 + warp) as i32;
    if same_seq {
        let bt_row = block_table.add(seqs[0] * mb);
        while g < max_vis_g {
            let g_u = g as usize;
            let (bidx, boff) = if cbs == 1024 {
                (g_u >> 10, g_u & 1023)
            } else {
                let mut q: u64;
                core::arch::asm!("div.u64 {0}, {1}, {2};", out(reg64) q, in(reg64) g_u as u64, in(reg64) cbs as u64, options(pure, nomem, nostack));
                let qu = q as usize;
                (qu, g_u - qu * cbs)
            };
            let phys_i = *bt_row.add(bidx);
            if phys_i >= 0 {
                let ck_ptr = comp_k_cache.add(((phys_i as usize) * cbs + boff) * 128) as *const u32;
                let c0 = ldg_u2(ck_ptr.add(lane2));
                let (k0, k1) = cvt_f16x2_to_f32x2(c0[0]);
                let (k2, k3) = cvt_f16x2_to_f32x2(c0[1]);

                let mut q = 0usize;
                while q < m_u {
                    if g < vis_g[q] {
                        let q_base = sb + ((q as u32) * 1024) + lane_b;
                        let mut total = 0.0f32;
                        let mut h = 0u32;
                        while h < 4 {
                            let qv = lds_u2(q_base + h * 256);
                            let (a0, a1) = cvt_f16x2_to_f32x2(qv[0]);
                            let (a2, a3) = cvt_f16x2_to_f32x2(qv[1]);
                            let dot = warp_reduce_sum(a0 * k0 + a1 * k1 + a2 * k2 + a3 * k3);
                            if dot > 0.0f32 { total += dot; }
                            h += 1;
                        }
                        if lane == 0 {
                            *scores_out.add(q * mg_u + g_u) = total * INV_SQRT128;
                        }
                    }
                    q += 1;
                }
            } else if lane == 0 {
                let mut q = 0usize;
                while q < m_u {
                    if g < vis_g[q] {
                        *scores_out.add(q * mg_u + g_u) = -1.0e30f32;
                    }
                    q += 1;
                }
            }
            g += stride_g;
        }
    } else {
        while g < max_vis_g {
            let g_u = g as usize;
            let (bidx, boff) = if cbs == 1024 {
                (g_u >> 10, g_u & 1023)
            } else {
                let mut q: u64;
                core::arch::asm!("div.u64 {0}, {1}, {2};", out(reg64) q, in(reg64) g_u as u64, in(reg64) cbs as u64, options(pure, nomem, nostack));
                let qu = q as usize;
                (qu, g_u - qu * cbs)
            };
            let mut q = 0usize;
            while q < m_u {
                if g < vis_g[q] {
                    let phys_i = *block_table.add(seqs[q] * mb + bidx);
                    if phys_i >= 0 {
                        let ck_ptr = comp_k_cache.add(((phys_i as usize) * cbs + boff) * 128) as *const u32;
                        let c0 = ldg_u2(ck_ptr.add(lane2));
                        let (k0, k1) = cvt_f16x2_to_f32x2(c0[0]);
                        let (k2, k3) = cvt_f16x2_to_f32x2(c0[1]);
                        let q_base = sb + ((q as u32) * 1024) + lane_b;
                        let mut total = 0.0f32;
                        let mut h = 0u32;
                        while h < 4 {
                            let qv = lds_u2(q_base + h * 256);
                            let (a0, a1) = cvt_f16x2_to_f32x2(qv[0]);
                            let (a2, a3) = cvt_f16x2_to_f32x2(qv[1]);
                            let dot = warp_reduce_sum(a0 * k0 + a1 * k1 + a2 * k2 + a3 * k3);
                            if dot > 0.0f32 { total += dot; }
                            h += 1;
                        }
                        if lane == 0 {
                            *scores_out.add(q * mg_u + g_u) = total * INV_SQRT128;
                        }
                    } else if lane == 0 {
                        *scores_out.add(q * mg_u + g_u) = -1.0e30f32;
                    }
                }
                q += 1;
            }
            g += stride_g;
        }
    }
}
