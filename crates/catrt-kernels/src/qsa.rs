//! Pure-Rust SM70 QSA (Qwen Sparse Attention) kernels!
//! Qwen4-35B-A3B TP=2 local shapes (10 full_attention layers [3,7,11,15,19,23,27,31,35,39]):
//!   Hq_local = 8, Hkv_local = 1, D = 256, partial_rotary_dim = 64, rope_theta = 1e7
//!   q_proj [8192->4096] outputs [Hq, 2*D] = [8, 512] -> first 256 is Q, last 256 is sigmoid gate!
//!   k_proj [512->256] = [1, 256], v_proj [512->256] = [1, 256]
//!   GemmaRMSNorm on Q and K (D=256), partial NeoX RoPE on first 64 dims!
//!   Calibrated FP8 E4M3 paged KV cache with per-layer `k_scale`, `v_scale` scalars!
//!   Indexer: index_qk_proj [640, 2048] -> iq [4, 128], ik [1, 128], GemmaRMSNorm + partial RoPE(64),
//!            compress_ratio = 4, budget = 4096, score_divisor = sqrt(128).
use crate::sm70_intrinsics::*;

/// NeoX partial RoPE on a vector of length `d` stored in `smem[0..d]` for first `rotary_dim` (64).
/// Assumes `blockDim.x >= 32`.
#[inline(always)]
unsafe fn neox_rope_inplace_f32(smem: *mut f32, d_idx: usize, pos: f32, rotary_dim: usize, theta: f32) {
    let half = rotary_dim >> 1; // 32
    if d_idx < half {
        // Compute freq = 1 / theta^(2*d_idx / rotary_dim) = exp(-ln(theta) * 2*d_idx / rotary_dim)
        let exp_arg = (d_idx as f32) * (2.0f32 / (rotary_dim as f32));
        // theta = 1e7 -> ln(1e7) = 16.11809565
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
/// Grid: (num_tokens, Hq_local + 1, 1) -> `ctaid_y < Hq_local` handles Q head, `ctaid_y == Hq_local` handles KV write!
/// Block: (256, 1, 1) — 1 thread per head_dim element (D=256), smem: 256*4 + 32 = 1056 bytes.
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
    qkv_stride: i32,        // row stride of q_gate_in/k_in/v_in (0 -> contiguous separate bufs, 4608 -> fused!)
    inv_k_scale: f32,       // 1.0 / k_scale
    inv_v_scale: f32,       // 1.0 / v_scale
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
        // KV head 0 (Hkv_local = 1 for TP=2)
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

/// Dense/Paged FP8 E4M3 Causal FlashAttention-V100 with fused Sigmoid Output Gate (D=256, Hkv=1)!
/// Handles both decode (`M=1..8`) and prefill (`seq_len <= 4096`) cleanly with online softmax!
/// Grid: (Hq_local, num_queries, 1), Block: (128, 1, 1) (256-dim split as 2 elems/thread, 100% coalesced!).
/// Wait: for decode at long context (e.g. 4096 tokens), 1-CTA-per-(head, q) only uses 8..40 CTAs on 80 SMs.
/// Use Flash-Decoding **split-KV** (`num_splits`) when `max_seq_len >= 512`, OR direct 1-pass for small contexts!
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
    let h = ctaid_x() as usize;
    let qi = ctaid_y() as i32;
    if qi >= num_q {
        return;
    }
    let tid = tid_x() as usize; // 0..127 -> each thread owns dims (tid, tid + 128)
    let warp = tid >> 5;
    let lane = tid & 31;
    let qi_u = qi as usize;
    let seq = *q_to_seq.add(qi_u) as usize;
    let pos = *q_pos.add(qi_u) as usize;
    let bs = block_size as usize;

    let q_base = q_in.add((qi_u * (hq_local as usize) + h) * 256);
    let q0 = cvt_f16_to_f32(*q_base.add(tid)) * (attn_scale * k_scale);
    let q1 = cvt_f16_to_f32(*q_base.add(tid + 128)) * (attn_scale * k_scale);

    let smem = dyn_smem_ptr() as *mut f32; // [4] f32 warp reduce
    let mut m_i = -1.0e30f32;
    let mut l_i = 0.0f32;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    let bt_row = block_table.add(seq * (max_blocks_per_seq as usize));

    let total_toks = pos + 1;
    let last_blk = pos / bs;
    let mut blk_idx = 0usize;
    let mut blk_start = 0usize;
    while blk_idx <= last_blk {
        let phys_blk = *bt_row.add(blk_idx) as usize;
        let blk_base = phys_blk * bs * 256;
        let rem = total_toks - blk_start;
        let blk_end = if rem > bs { bs } else { rem };

        let mut blk_off = 0usize;
        while blk_off + 4 <= blk_end {
            let o0 = blk_base + blk_off * 256;
            let o1 = o0 + 256;
            let o2 = o0 + 512;
            let o3 = o0 + 768;
            let p0 = warp_reduce_sum(q0 * e4m3fn_to_f32(*k_cache_fp8.add(o0 + tid)) + q1 * e4m3fn_to_f32(*k_cache_fp8.add(o0 + tid + 128)));
            let p1 = warp_reduce_sum(q0 * e4m3fn_to_f32(*k_cache_fp8.add(o1 + tid)) + q1 * e4m3fn_to_f32(*k_cache_fp8.add(o1 + tid + 128)));
            let p2 = warp_reduce_sum(q0 * e4m3fn_to_f32(*k_cache_fp8.add(o2 + tid)) + q1 * e4m3fn_to_f32(*k_cache_fp8.add(o2 + tid + 128)));
            let p3 = warp_reduce_sum(q0 * e4m3fn_to_f32(*k_cache_fp8.add(o3 + tid)) + q1 * e4m3fn_to_f32(*k_cache_fp8.add(o3 + tid + 128)));
            if lane == 0 {
                let wb = warp * 4;
                *smem.add(wb + 0) = p0; *smem.add(wb + 1) = p1;
                *smem.add(wb + 2) = p2; *smem.add(wb + 3) = p3;
            }
            bar_sync();
            let sc0 = *smem.add(0) + *smem.add(4) + *smem.add(8) + *smem.add(12);
            let sc1 = *smem.add(1) + *smem.add(5) + *smem.add(9) + *smem.add(13);
            let sc2 = *smem.add(2) + *smem.add(6) + *smem.add(10) + *smem.add(14);
            let sc3 = *smem.add(3) + *smem.add(7) + *smem.add(11) + *smem.add(15);
            let mut new_m = m_i;
            if sc0 > new_m { new_m = sc0; }
            if sc1 > new_m { new_m = sc1; }
            if sc2 > new_m { new_m = sc2; }
            if sc3 > new_m { new_m = sc3; }
            let alpha = fast_exp(m_i - new_m);
            let w0 = fast_exp(sc0 - new_m);
            let w1 = fast_exp(sc1 - new_m);
            let w2 = fast_exp(sc2 - new_m);
            let w3 = fast_exp(sc3 - new_m);
            acc0 = acc0 * alpha
                + w0 * e4m3fn_to_f32(*v_cache_fp8.add(o0 + tid))
                + w1 * e4m3fn_to_f32(*v_cache_fp8.add(o1 + tid))
                + w2 * e4m3fn_to_f32(*v_cache_fp8.add(o2 + tid))
                + w3 * e4m3fn_to_f32(*v_cache_fp8.add(o3 + tid));
            acc1 = acc1 * alpha
                + w0 * e4m3fn_to_f32(*v_cache_fp8.add(o0 + tid + 128))
                + w1 * e4m3fn_to_f32(*v_cache_fp8.add(o1 + tid + 128))
                + w2 * e4m3fn_to_f32(*v_cache_fp8.add(o2 + tid + 128))
                + w3 * e4m3fn_to_f32(*v_cache_fp8.add(o3 + tid + 128));
            l_i = l_i * alpha + w0 + w1 + w2 + w3;
            m_i = new_m;
            bar_sync();
            blk_off += 4;
        }
        while blk_off < blk_end {
            let kv_off = blk_base + blk_off * 256;
            let k0 = e4m3fn_to_f32(*k_cache_fp8.add(kv_off + tid));
            let k1 = e4m3fn_to_f32(*k_cache_fp8.add(kv_off + tid + 128));
            let p = warp_reduce_sum(q0 * k0 + q1 * k1);
            if lane == 0 { *smem.add(warp) = p; }
            bar_sync();
            let score = *smem + *smem.add(1) + *smem.add(2) + *smem.add(3);
            let new_m = if score > m_i { score } else { m_i };
            let alpha = fast_exp(m_i - new_m);
            let prob = fast_exp(score - new_m);
            let v0 = e4m3fn_to_f32(*v_cache_fp8.add(kv_off + tid));
            let v1 = e4m3fn_to_f32(*v_cache_fp8.add(kv_off + tid + 128));
            acc0 = acc0 * alpha + prob * v0;
            acc1 = acc1 * alpha + prob * v1;
            l_i = l_i * alpha + prob;
            m_i = new_m;
            bar_sync();
            blk_off += 1;
        }
        blk_idx += 1;
        blk_start += bs;
    }

    let inv_l = v_scale / l_i;
    let g_base = gate_in.add((qi_u * (hq_local as usize) + h) * 256);
    let g0 = fast_sigmoid(cvt_f16_to_f32(*g_base.add(tid)));
    let g1 = fast_sigmoid(cvt_f16_to_f32(*g_base.add(tid + 128)));
    let o_base = out.add((qi_u * (hq_local as usize) + h) * 256);
    *o_base.add(tid) = cvt_f32_to_f16(acc0 * inv_l * g0);
    *o_base.add(tid + 128) = cvt_f32_to_f16(acc1 * inv_l * g1);
}

/// Sparse Page-4 FP8 E4M3 FlashAttention for `seq_len > 4096` (up to 393K context)!
/// Reads only the Top-4096 selected token indices from `topk_indices[qi, 0..topk_len]`, padded with -1.
/// Grid: (Hq_local, num_q, 1), Block: (128, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_fp8_sparse_attn_f16(
    q_in: *const u16,          // [num_q, Hq_local, 256] f16
    gate_in: *const u16,       // [num_q, Hq_local, 256] f16
    k_cache_fp8: *const u8,    // [num_blocks, block_size, 256] e4m3fn
    v_cache_fp8: *const u8,    // [num_blocks, block_size, 256] e4m3fn
    block_table: *const i32,   // [num_seqs, max_blocks_per_seq]
    topk_indices: *const i32,  // [num_q, topk_width] request-relative token indices (-1 padded)
    q_to_seq: *const i32,      // [num_q]
    q_pos: *const i32,         // [num_q]
    out: *mut u16,             // [num_q, Hq_local, 256] f16
    num_q: i32,
    hq_local: i32,
    block_size: i32,
    max_blocks_per_seq: i32,
    topk_width: i32,
    k_scale: f32,
    v_scale: f32,
    attn_scale: f32,
) {
    let h = ctaid_x() as usize;
    let qi = ctaid_y() as i32;
    if qi >= num_q {
        return;
    }
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let qi_u = qi as usize;
    let seq = *q_to_seq.add(qi_u) as usize;
    let pos = *q_pos.add(qi_u);
    let bs = block_size as usize;

    let q_base = q_in.add((qi_u * (hq_local as usize) + h) * 256);
    let q0 = cvt_f16_to_f32(*q_base.add(tid)) * (attn_scale * k_scale);
    let q1 = cvt_f16_to_f32(*q_base.add(tid + 128)) * (attn_scale * k_scale);

    let smem = dyn_smem_ptr() as *mut f32;
    let mut m_i = -1.0e30f32;
    let mut l_i = 0.0f32;
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;

    let bt_row = block_table.add(seq * (max_blocks_per_seq as usize));
    let idx_row = topk_indices.add(qi_u * (topk_width as usize));

    let mut j = 0i32;
    while j < topk_width {
        let kv_pos = *idx_row.add(j as usize);
        if kv_pos >= 0 && kv_pos <= pos {
            let kp = kv_pos as usize;
            let blk_idx = kp / bs;
            let blk_off = kp - blk_idx * bs;
            let phys_blk = *bt_row.add(blk_idx) as usize;
            let kv_off = (phys_blk * bs + blk_off) * 256;

            let k0 = e4m3fn_to_f32(*k_cache_fp8.add(kv_off + tid));
            let k1 = e4m3fn_to_f32(*k_cache_fp8.add(kv_off + tid + 128));
            let p = warp_reduce_sum(q0 * k0 + q1 * k1);
            if lane == 0 { *smem.add(warp) = p; }
            bar_sync();
            let score = *smem + *smem.add(1) + *smem.add(2) + *smem.add(3);
            let new_m = if score > m_i { score } else { m_i };
            let alpha = fast_exp(m_i - new_m);
            let prob = fast_exp(score - new_m);
            let v0 = e4m3fn_to_f32(*v_cache_fp8.add(kv_off + tid));
            let v1 = e4m3fn_to_f32(*v_cache_fp8.add(kv_off + tid + 128));
            acc0 = acc0 * alpha + prob * v0;
            acc1 = acc1 * alpha + prob * v1;
            l_i = l_i * alpha + prob;
            m_i = new_m;
            bar_sync();
        }
        j += 1;
    }

    let inv_l = v_scale / (if l_i > 0.0 { l_i } else { 1.0 });
    let g_base = gate_in.add((qi_u * (hq_local as usize) + h) * 256);
    let g0 = fast_sigmoid(cvt_f16_to_f32(*g_base.add(tid)));
    let g1 = fast_sigmoid(cvt_f16_to_f32(*g_base.add(tid + 128)));
    let o_base = out.add((qi_u * (hq_local as usize) + h) * 256);
    *o_base.add(tid) = cvt_f32_to_f16(acc0 * inv_l * g0);
    *o_base.add(tid + 128) = cvt_f32_to_f16(acc1 * inv_l * g1);
}

/// QSA Indexer Pre-processing + Compress-4 Pool + GemmaRMSNorm + Partial NeoX RoPE(64)!
/// Stores raw keys in ring cache and writes compressed keys on every completed 4-token group.
/// Grid: (num_tokens, 5, 1) — `ctaid_y` 0..3 = iq heads, 4 = ik head; Block: (128, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_indexer_prep_f16(
    iq_in: *const u16,          // [num_tokens, 4, 128] f16
    ik_in: *const u16,          // [num_tokens, 1, 128] f16
    q_norm_w: *const u16,       // [128] f16 (GemmaRMSNorm: 1 + w)
    k_norm_w: *const u16,       // [128] f16 (GemmaRMSNorm: 1 + w)
    positions: *const i32,      // [num_tokens]
    raw_k_cache: *mut u16,      // [num_seqs, 4, 128] f16 ring buffer (slot = pos % 4)
    comp_k_cache: *mut u16,     // [num_blocks, block_size/4, 128] f16
    q_to_seq: *const i32,       // [num_tokens]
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
    } else {
        // Race-free compressed-key pooling: DO NOT write raw_k_cache here!
        // Read previous keys from current batch when available, else from raw_k_cache (read-only).
        // `qsa_update_raw_k_ring_f16` commits the ring sequentially right after this kernel.
        if (pos & 3) == 3 {
            let cslot = *comp_slot_map.add(tok_u);
            if cslot >= 0 {
                let seq_id = *q_to_seq.add(tok_u);
                let seq = seq_id as usize;
                let rbase = raw_k_cache.add(seq * 4 * 128 + d);
                let mut sum = 0.0f32;
                let mut j = 0usize;
                while j < 4 {
                    let dist = 3usize - j;
                    let k_val = if tok_u >= dist
                        && *q_to_seq.add(tok_u - dist) == seq_id
                        && *positions.add(tok_u - dist) == pos - (dist as i32)
                    {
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
                // Rotate with first_position of the 4-token group (pos - 3)!
                neox_rope_inplace_f32(s_vec, d, (pos - 3) as f32, 64, rope_theta);
                bar_sync();
                *comp_k_cache.add((cslot as usize) * 128 + d) = cvt_f32_to_f16(*s_vec.add(d));
            }
        }
    }
}

/// Race-free sequential commit of indexer raw K ring buffer `[num_seqs, 4, 128] f16`.
/// Grid: (1, 1, 1), Block: (128, 1, 1), smem: 0 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_update_raw_k_ring_f16(
    ik_in: *const u16,
    positions: *const i32,
    raw_k_cache: *mut u16,
    q_to_seq: *const i32,
    num_tokens: i32,
    qk_stride: i32,
) {
    let d = tid_x() as usize;
    if d >= 128 || num_tokens <= 0 {
        return;
    }
    let qks = qk_stride as usize;
    let start = if num_tokens <= 8 { 0 } else { num_tokens - 4 };
    let mut t = start;
    while t < num_tokens {
        let tu = t as usize;
        let seq = *q_to_seq.add(tu) as usize;
        let pos = *positions.add(tu);
        let rslot = (pos & 3) as usize;
        *raw_k_cache.add((seq * 4 + rslot) * 128 + d) = *ik_in.add(tu * qks + d);
        t += 1;
    }
}

/// QSA Indexer Score kernel: computes `score[q, g] = sum_{h=0..3} relu(dot(iq[q, h], ck[g])) / sqrt(128)`
/// for all visible compressed groups `0..num_groups`.
/// Grid: (num_groups_tiles, num_q, 1), Block: (128, 1, 1) (each warp scores 1 group? 4 warps = 4 groups/CTA!).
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
    if qi >= num_q || g >= max_groups {
        return;
    }
    let vis_g = *q_num_groups.add(qi as usize);
    if g >= vis_g {
        if lane == 0 {
            *scores_out.add((qi as usize) * (max_groups as usize) + (g as usize)) = -1.0e30f32;
        }
        return;
    }
    let seq = *q_to_seq.add(qi as usize) as usize;
    let cbs = comp_block_size as usize;
    let g_u = g as usize;
    let blk_idx = g_u / cbs;
    let blk_off = g_u - blk_idx * cbs;
    let phys_blk = *block_table.add(seq * (max_blocks_per_seq as usize) + blk_idx) as usize;
    let ck_ptr = comp_k_cache.add((phys_blk * cbs + blk_off) * 128) as *const u32;
    let iq_ptr = iq.add((qi as usize) * 4 * 128) as *const u32;

    // 128 f16 = 64 u32 = 32 lanes * 2 u32 (ldg_u2 = 4 f16/lane!)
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


/// Pure-Rust SM70 Flash-style FP8 E4M3 Causal Prefill Attention (GQA 8:1, D=256).
/// All 8 Q heads share ONE CTA (8 warps) + BQ=2 consecutive queries reuse the same
/// dequantized FP16 K/V smem tile (`s_k[16][256]`, `s_v[16][256]` = 16,384 B -> 16x KV reuse!).
/// Grid: ((num_q + 1) / 2, 1, 1), Block: (256, 1, 1), smem: 16384 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_fp8_causal_flash_prefill_f16(
    q_in: *const u16,          // [num_q, Hq_local, 256] f16
    gate_in: *const u16,       // [num_q, Hq_local, 256] f16
    k_cache_fp8: *const u8,    // [num_blocks, block_size, 256] e4m3fn
    v_cache_fp8: *const u8,    // [num_blocks, block_size, 256] e4m3fn
    block_table: *const i32,   // [num_seqs, max_blocks_per_seq]
    positions: *const i32,     // [num_q]
    q_to_seq: *const i32,      // [num_q]
    out: *mut u16,             // [num_q, Hq_local, 256] f16
    num_q: i32,
    hq_local: i32,
    block_size: i32,
    max_blocks_per_seq: i32,
    k_scale: f32,
    v_scale: f32,
    attn_scale: f32,
) {
    let qi0 = (ctaid_x() as i32) * 2;
    if qi0 >= num_q {
        return;
    }
    let has_q1 = (qi0 + 1) < num_q;
    let tid = tid_x() as usize;
    let warp = tid >> 5;   // 0..7 == Q head
    let lane = tid & 31;   // owns 8 dims: lane*8 .. +8
    let hq = hq_local as usize;
    let bs = block_size as usize;
    let mb = max_blocks_per_seq as usize;
    let q_scale = attn_scale * k_scale;

    let smem = dyn_smem_ptr() as *mut u32;
    let s_k = smem;            // [16, 128] u32 (= [16, 256] f16 = 8192 B)
    let s_v = smem.add(2048);  // [16, 128] u32 (= [16, 256] f16 = 8192 B)

    let seq0 = *q_to_seq.add(qi0 as usize) as usize;
    let pos0 = *positions.add(qi0 as usize);
    let seq1 = if has_q1 { *q_to_seq.add((qi0 + 1) as usize) as usize } else { seq0 };
    let pos1 = if has_q1 { *positions.add((qi0 + 1) as usize) } else { -1 };
    let same_seq = has_q1 && (seq0 == seq1);

    let load_kv_tile = |bt_row: *const i32, kv_b: i32, max_p: i32| {
        let kv_t = tid >> 4;          // 0..15
        let d_off = (tid & 15) * 16;  // 0..240 (16 u8 bytes = 16 f16 = 8 u32)
        let kp = kv_b + (kv_t as i32);
        let dst_off = kv_t * 128 + (tid & 15) * 8;
        if kp <= max_p {
            let kpu = kp as usize;
            let bidx = kpu / bs;
            let boff = kpu - bidx * bs;
            let pblk = *bt_row.add(bidx) as usize;
            let off = (pblk * bs + boff) * 256 + d_off;
            let ku = ldg_u4(k_cache_fp8.add(off) as *const u32);
            let vu = ldg_u4(v_cache_fp8.add(off) as *const u32);
            let skp = s_k.add(dst_off);
            let svp = s_v.add(dst_off);
            macro_rules! cvt4 {
                ($dst:expr, $word:expr, $j:expr) => {{
                    let w = $word;
                    let f0 = e4m3fn_to_f32((w & 0xFF) as u8);
                    let f1 = e4m3fn_to_f32(((w >> 8) & 0xFF) as u8);
                    let f2 = e4m3fn_to_f32(((w >> 16) & 0xFF) as u8);
                    let f3 = e4m3fn_to_f32(((w >> 24) & 0xFF) as u8);
                    *$dst.add($j * 2) = cvt_f32x2_to_f16x2(f0, f1);
                    *$dst.add($j * 2 + 1) = cvt_f32x2_to_f16x2(f2, f3);
                }};
            }
            cvt4!(skp, ku[0], 0); cvt4!(skp, ku[1], 1); cvt4!(skp, ku[2], 2); cvt4!(skp, ku[3], 3);
            cvt4!(svp, vu[0], 0); cvt4!(svp, vu[1], 1); cvt4!(svp, vu[2], 2); cvt4!(svp, vu[3], 3);
        } else {
            let skp = s_k.add(dst_off);
            let svp = s_v.add(dst_off);
            let mut j = 0usize;
            while j < 8 {
                *skp.add(j) = 0;
                *svp.add(j) = 0;
                j += 1;
            }
        }
    };

    let d_u32 = lane * 4;
    let h_valid = warp < hq;

    if same_seq {
        // Fast path: 2 consecutive queries in same sequence share s_k/s_v (2x KV reuse!)
        let max_p = if pos1 > pos0 { pos1 } else { pos0 };
        let bt_row = block_table.add(seq0 * mb);
        let q0_ptr = q_in.add(((qi0 as usize) * hq + warp) * 256) as *const u32;
        let q1_ptr = q_in.add((((qi0 + 1) as usize) * hq + warp) * 256) as *const u32;
        let qv0 = if h_valid { ldg_u4(q0_ptr.add(d_u32)) } else { [0; 4] };
        let qv1 = if h_valid { ldg_u4(q1_ptr.add(d_u32)) } else { [0; 4] };

        let (mut m0, mut l0) = (-1.0e30f32, 0.0f32);
        let (mut m1, mut l1) = (-1.0e30f32, 0.0f32);
        let (mut o00, mut o01, mut o02, mut o03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut o04, mut o05, mut o06, mut o07) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut o10, mut o11, mut o12, mut o13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut o14, mut o15, mut o16, mut o17) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let mut kv_b = 0i32;
        while kv_b <= max_p {
            load_kv_tile(bt_row, kv_b, max_p);
            bar_sync();
            if h_valid {
                let mut t = 0i32;
                while t < 16 {
                    let kp = kv_b + t;
                    if kp > max_p { break; }
                    let row_off = (t as usize) * 128 + d_u32;
                    let kp_ptr = s_k.add(row_off);
                    let kv = [*kp_ptr, *kp_ptr.add(1), *kp_ptr.add(2), *kp_ptr.add(3)];
                    let vp_ptr = s_v.add(row_off);
                    let vv = [*vp_ptr, *vp_ptr.add(1), *vp_ptr.add(2), *vp_ptr.add(3)];
                    let (v0, v1) = cvt_f16x2_to_f32x2(vv[0]);
                    let (v2, v3) = cvt_f16x2_to_f32x2(vv[1]);
                    let (v4, v5) = cvt_f16x2_to_f32x2(vv[2]);
                    let (v6, v7) = cvt_f16x2_to_f32x2(vv[3]);
                    if kp <= pos0 {
                        let sc = warp_reduce_sum(dot8_u4_f32_exact(qv0, kv, 0.0f32)) * q_scale;
                        let nm = if sc > m0 { sc } else { m0 };
                        let al = fast_exp(m0 - nm);
                        let pr = fast_exp(sc - nm);
                        o00 = o00 * al + pr * v0; o01 = o01 * al + pr * v1;
                        o02 = o02 * al + pr * v2; o03 = o03 * al + pr * v3;
                        o04 = o04 * al + pr * v4; o05 = o05 * al + pr * v5;
                        o06 = o06 * al + pr * v6; o07 = o07 * al + pr * v7;
                        l0 = l0 * al + pr;
                        m0 = nm;
                    }
                    if kp <= pos1 {
                        let sc = warp_reduce_sum(dot8_u4_f32_exact(qv1, kv, 0.0f32)) * q_scale;
                        let nm = if sc > m1 { sc } else { m1 };
                        let al = fast_exp(m1 - nm);
                        let pr = fast_exp(sc - nm);
                        o10 = o10 * al + pr * v0; o11 = o11 * al + pr * v1;
                        o12 = o12 * al + pr * v2; o13 = o13 * al + pr * v3;
                        o14 = o14 * al + pr * v4; o15 = o15 * al + pr * v5;
                        o16 = o16 * al + pr * v6; o17 = o17 * al + pr * v7;
                        l1 = l1 * al + pr;
                        m1 = nm;
                    }
                    t += 1;
                }
            }
            bar_sync();
            kv_b += 16;
        }
        if h_valid {
            macro_rules! write_q {
                ($qi:expr, $li:expr, $o0:expr, $o1:expr, $o2:expr, $o3:expr, $o4:expr, $o5:expr, $o6:expr, $o7:expr) => {{
                    let inv = v_scale / if $li > 0.0 { $li } else { 1.0 };
                    let gb = gate_in.add((($qi as usize) * hq + warp) * 256) as *const u32;
                    let gv = ldg_u4(gb.add(d_u32));
                    let (g0, g1) = cvt_f16x2_to_f32x2(gv[0]);
                    let (g2, g3) = cvt_f16x2_to_f32x2(gv[1]);
                    let (g4, g5) = cvt_f16x2_to_f32x2(gv[2]);
                    let (g6, g7) = cvt_f16x2_to_f32x2(gv[3]);
                    let ob = out.add((($qi as usize) * hq + warp) * 256) as *mut u32;
                    stg_u4(ob.add(d_u32), [
                        cvt_f32x2_to_f16x2($o0 * inv * fast_sigmoid(g0), $o1 * inv * fast_sigmoid(g1)),
                        cvt_f32x2_to_f16x2($o2 * inv * fast_sigmoid(g2), $o3 * inv * fast_sigmoid(g3)),
                        cvt_f32x2_to_f16x2($o4 * inv * fast_sigmoid(g4), $o5 * inv * fast_sigmoid(g5)),
                        cvt_f32x2_to_f16x2($o6 * inv * fast_sigmoid(g6), $o7 * inv * fast_sigmoid(g7)),
                    ]);
                }};
            }
            write_q!(qi0, l0, o00, o01, o02, o03, o04, o05, o06, o07);
            write_q!(qi0 + 1, l1, o10, o11, o12, o13, o14, o15, o16, o17);
        }
    } else {
        // Fallback: 1 or 2 queries from different sequences
        let mut qi_idx = 0usize;
        let n_qs = if has_q1 { 2usize } else { 1usize };
        while qi_idx < n_qs {
            let qi = qi0 + (qi_idx as i32);
            let sq = if qi_idx == 0 { seq0 } else { seq1 };
            let ps = if qi_idx == 0 { pos0 } else { pos1 };
            let bt_row = block_table.add(sq * mb);
            let qv = if h_valid { ldg_u4((q_in.add(((qi as usize) * hq + warp) * 256) as *const u32).add(d_u32)) } else { [0; 4] };
            let (mut mi, mut li) = (-1.0e30f32, 0.0f32);
            let (mut o0, mut o1, mut o2, mut o3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut o4, mut o5, mut o6, mut o7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut kv_b = 0i32;
            while kv_b <= ps {
                load_kv_tile(bt_row, kv_b, ps);
                bar_sync();
                if h_valid {
                    let mut t = 0i32;
                    while t < 16 {
                        let kp = kv_b + t;
                        if kp > ps { break; }
                        let row_off = (t as usize) * 128 + d_u32;
                        let kp_ptr = s_k.add(row_off);
                        let kv = [*kp_ptr, *kp_ptr.add(1), *kp_ptr.add(2), *kp_ptr.add(3)];
                        let vp_ptr = s_v.add(row_off);
                        let vv = [*vp_ptr, *vp_ptr.add(1), *vp_ptr.add(2), *vp_ptr.add(3)];
                        let (v0, v1) = cvt_f16x2_to_f32x2(vv[0]);
                        let (v2, v3) = cvt_f16x2_to_f32x2(vv[1]);
                        let (v4, v5) = cvt_f16x2_to_f32x2(vv[2]);
                        let (v6, v7) = cvt_f16x2_to_f32x2(vv[3]);
                        let sc = warp_reduce_sum(dot8_u4_f32_exact(qv, kv, 0.0f32)) * q_scale;
                        let nm = if sc > mi { sc } else { mi };
                        let al = fast_exp(mi - nm);
                        let pr = fast_exp(sc - nm);
                        o0 = o0 * al + pr * v0; o1 = o1 * al + pr * v1;
                        o2 = o2 * al + pr * v2; o3 = o3 * al + pr * v3;
                        o4 = o4 * al + pr * v4; o5 = o5 * al + pr * v5;
                        o6 = o6 * al + pr * v6; o7 = o7 * al + pr * v7;
                        li = li * al + pr;
                        mi = nm;
                        t += 1;
                    }
                }
                bar_sync();
                kv_b += 16;
            }
            if h_valid {
                let inv = v_scale / if li > 0.0 { li } else { 1.0 };
                let gb = gate_in.add(((qi as usize) * hq + warp) * 256) as *const u32;
                let gv = ldg_u4(gb.add(d_u32));
                let (g0, g1) = cvt_f16x2_to_f32x2(gv[0]);
                let (g2, g3) = cvt_f16x2_to_f32x2(gv[1]);
                let (g4, g5) = cvt_f16x2_to_f32x2(gv[2]);
                let (g6, g7) = cvt_f16x2_to_f32x2(gv[3]);
                let ob = out.add(((qi as usize) * hq + warp) * 256) as *mut u32;
                stg_u4(ob.add(d_u32), [
                    cvt_f32x2_to_f16x2(o0 * inv * fast_sigmoid(g0), o1 * inv * fast_sigmoid(g1)),
                    cvt_f32x2_to_f16x2(o2 * inv * fast_sigmoid(g2), o3 * inv * fast_sigmoid(g3)),
                    cvt_f32x2_to_f16x2(o4 * inv * fast_sigmoid(g4), o5 * inv * fast_sigmoid(g5)),
                    cvt_f32x2_to_f16x2(o6 * inv * fast_sigmoid(g6), o7 * inv * fast_sigmoid(g7)),
                ]);
            }
            qi_idx += 1;
        }
    }
}
