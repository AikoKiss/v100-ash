//! Pure-Rust SM70 HyperConnection (HC=4, H=2048, R=256) kernels with fused TP=2 P2P AllReduce!
use crate::sm70_intrinsics::*;

/// Broadcast token embeddings [M, 2048] -> 4-stream HC state [M, 8192].
/// Grid: (M, 4, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_embed_init_f16(
    embed_table: *const u32, // [V_local, 1024] u32 (= 2048 f16)
    token_ids: *const i32,   // [M]
    hc_out: *mut u32,        // [M, 4096] u32 (= 8192 f16)
    peer_out: *mut u32,      // optional peer P2P mirror (or null)
    m: i32,
    vocab_start: i32,
    vocab_local: i32,
) {
    let row = ctaid_x() as i32;
    let stream = ctaid_y() as usize;
    let tid = tid_x() as usize;
    if row >= m {
        return;
    }
    let tok = *token_ids.add(row as usize) - vocab_start;
    let vals = if tok >= 0 && tok < vocab_local {
        ldg_u4(embed_table.add((tok as usize) * 1024 + tid * 4))
    } else {
        [0u32; 4]
    };
    let off = (row as usize) * 4096 + stream * 1024 + tid * 4;
    stg_u4(hc_out.add(off), vals);
    if !peer_out.is_null() {
        stwt_u4(peer_out.add(off), vals);
    }
}

/// GroupedGemmaRMSNorm on [M, 4, 2048].
/// Grid: (M, 4, 1), Block: (256, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_rms_norm_f16(
    x: *const u32,     // [M, 4096] u32 (= 8192 f16)
    w: *const u32,     // [4096] u32 (= 8192 f16)
    out: *mut u32,     // [M, 4096] u32
    m: i32,
    eps: f32,
) {
    let row = ctaid_x() as i32;
    let stream = ctaid_y() as usize;
    let tid = tid_x() as usize;
    if row >= m {
        return;
    }
    let smem = dyn_smem_ptr() as *mut f32;
    let off = (row as usize) * 4096 + stream * 1024 + tid * 4;
    let xv = ldg_u4(x.add(off));
    let wv = ldg_u4(w.add(stream * 1024 + tid * 4));

    let (x0, x1) = cvt_f16x2_to_f32x2(xv[0]);
    let (x2, x3) = cvt_f16x2_to_f32x2(xv[1]);
    let (x4, x5) = cvt_f16x2_to_f32x2(xv[2]);
    let (x6, x7) = cvt_f16x2_to_f32x2(xv[3]);

    let mut ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
    ss = warp_reduce_sum(ss);
    let warp = tid >> 5;
    let lane = tid & 31;
    if lane == 0 {
        *smem.add(warp) = ss;
    }
    bar_sync();
    if warp == 0 {
        let mut total = if lane < 8 { *smem.add(lane) } else { 0.0f32 };
        total = warp_reduce_sum(total);
        if lane == 0 {
            *smem = rsqrt_f32(total * (1.0f32 / 2048.0f32) + eps);
        }
    }
    bar_sync();
    let inv_rms = *smem;

    let (w0, w1) = cvt_f16x2_to_f32x2(wv[0]);
    let (w2, w3) = cvt_f16x2_to_f32x2(wv[1]);
    let (w4, w5) = cvt_f16x2_to_f32x2(wv[2]);
    let (w6, w7) = cvt_f16x2_to_f32x2(wv[3]);

    let y0 = cvt_f32x2_to_f16x2(x0 * inv_rms * (1.0f32 + w0), x1 * inv_rms * (1.0f32 + w1));
    let y1 = cvt_f32x2_to_f16x2(x2 * inv_rms * (1.0f32 + w2), x3 * inv_rms * (1.0f32 + w3));
    let y2 = cvt_f32x2_to_f16x2(x4 * inv_rms * (1.0f32 + w4), x5 * inv_rms * (1.0f32 + w5));
    let y3 = cvt_f32x2_to_f16x2(x6 * inv_rms * (1.0f32 + w6), x7 * inv_rms * (1.0f32 + w7));

    stg_u4(out.add(off), [y0, y1, y2, y3]);
}

/// FUSED TP=2 P2P Combine + GroupedGemmaRMSNorm!
/// Eliminates separate AllReduce kernel AND separate combine kernel across all 80 Qwen4 layers!
/// Grid: (M, 4, 1), Block: (256, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_combine_rms_norm_p2p_f16(
    h_io: *mut u32,          // [M, 4096] u32 (in/out 4-stream HC state)
    xn_out: *mut u32,        // [M, 4096] u32 (normalized output; null to only combine, e.g. before PLE!)
    local_blk: *const u32,   // [M, 1024] u32 (= [M, 2048] f16 local partial)
    peer_blk: *const u32,    // [M, 1024] u32 (peer partial in local P2P recv buf, or null)
    inj: *const u16,         // [M, 4] f16 injection weights
    norm_w: *const u32,      // [4096] u32 (= 8192 f16; ignored if xn_out == null)
    peer_flag: *const u32,   // device flag incremented by peer push (or null)
    expected_seq: u32,       // sequence number to wait for
    m: i32,
    eps: f32,
) {
    let row = ctaid_x() as i32;
    let stream = ctaid_y() as usize;
    let tid = tid_x() as usize;
    if row >= m {
        return;
    }

    if !peer_flag.is_null() {
        if tid == 0 {
            while ld_volatile_u32(peer_flag) < expected_seq {}
        }
        bar_sync();
    }

    let h_off = (row as usize) * 4096 + stream * 1024 + tid * 4;
    let b_off = (row as usize) * 1024 + tid * 4;

    let hv = ldg_u4(h_io.add(h_off));
    let lv = ldg_u4(local_blk.add(b_off));
    let pv = if !peer_blk.is_null() {
        ldcg_u4(peer_blk.add(b_off))
    } else {
        [0u32; 4]
    };
    let inj_s = cvt_f16_to_f32(*inj.add((row as usize) * 4 + stream));

    let (h0, h1) = cvt_f16x2_to_f32x2(hv[0]);
    let (h2, h3) = cvt_f16x2_to_f32x2(hv[1]);
    let (h4, h5) = cvt_f16x2_to_f32x2(hv[2]);
    let (h6, h7) = cvt_f16x2_to_f32x2(hv[3]);

    let (l0, l1) = cvt_f16x2_to_f32x2(lv[0]);
    let (l2, l3) = cvt_f16x2_to_f32x2(lv[1]);
    let (l4, l5) = cvt_f16x2_to_f32x2(lv[2]);
    let (l6, l7) = cvt_f16x2_to_f32x2(lv[3]);

    let (p0, p1) = cvt_f16x2_to_f32x2(pv[0]);
    let (p2, p3) = cvt_f16x2_to_f32x2(pv[1]);
    let (p4, p5) = cvt_f16x2_to_f32x2(pv[2]);
    let (p6, p7) = cvt_f16x2_to_f32x2(pv[3]);

    let x0 = h0 + inj_s * (l0 + p0);
    let x1 = h1 + inj_s * (l1 + p1);
    let x2 = h2 + inj_s * (l2 + p2);
    let x3 = h3 + inj_s * (l3 + p3);
    let x4 = h4 + inj_s * (l4 + p4);
    let x5 = h5 + inj_s * (l5 + p5);
    let x6 = h6 + inj_s * (l6 + p6);
    let x7 = h7 + inj_s * (l7 + p7);

    let nh0 = cvt_f32x2_to_f16x2(x0, x1);
    let nh1 = cvt_f32x2_to_f16x2(x2, x3);
    let nh2 = cvt_f32x2_to_f16x2(x4, x5);
    let nh3 = cvt_f32x2_to_f16x2(x6, x7);
    stg_u4(h_io.add(h_off), [nh0, nh1, nh2, nh3]);

    if xn_out.is_null() {
        return;
    }

    let smem = dyn_smem_ptr() as *mut f32;
    let wv = ldg_u4(norm_w.add(stream * 1024 + tid * 4));

    let (r0, r1) = cvt_f16x2_to_f32x2(nh0);
    let (r2, r3) = cvt_f16x2_to_f32x2(nh1);
    let (r4, r5) = cvt_f16x2_to_f32x2(nh2);
    let (r6, r7) = cvt_f16x2_to_f32x2(nh3);

    let mut ss = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4 + r5 * r5 + r6 * r6 + r7 * r7;
    ss = warp_reduce_sum(ss);
    let warp = tid >> 5;
    let lane = tid & 31;
    if lane == 0 {
        *smem.add(warp) = ss;
    }
    bar_sync();
    if warp == 0 {
        let mut total = if lane < 8 { *smem.add(lane) } else { 0.0f32 };
        total = warp_reduce_sum(total);
        if lane == 0 {
            *smem = rsqrt_f32(total * (1.0f32 / 2048.0f32) + eps);
        }
    }
    bar_sync();
    let inv_rms = *smem;

    let (w0, w1) = cvt_f16x2_to_f32x2(wv[0]);
    let (w2, w3) = cvt_f16x2_to_f32x2(wv[1]);
    let (w4, w5) = cvt_f16x2_to_f32x2(wv[2]);
    let (w6, w7) = cvt_f16x2_to_f32x2(wv[3]);

    let y0 = cvt_f32x2_to_f16x2(r0 * inv_rms * (1.0f32 + w0), r1 * inv_rms * (1.0f32 + w1));
    let y1 = cvt_f32x2_to_f16x2(r2 * inv_rms * (1.0f32 + w2), r3 * inv_rms * (1.0f32 + w3));
    let y2 = cvt_f32x2_to_f16x2(r4 * inv_rms * (1.0f32 + w4), r5 * inv_rms * (1.0f32 + w5));
    let y3 = cvt_f32x2_to_f16x2(r6 * inv_rms * (1.0f32 + w6), r7 * inv_rms * (1.0f32 + w7));

    stg_u4(xn_out.add(h_off), [y0, y1, y2, y3]);
}

/// Fused HC Down-Projection + SiLU + Block Injection for M <= 8 (zero smem, zero atomics, 512B coalesced loads).
/// Grid: (65, 1, 1) (or 64 if w_inj == null), Block: (128, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_down_silu_inj_m8_f16(
    xn: *const u32,       // [M, 4096] u32 (= 8192 f16)
    w_down: *const u32,   // [256, 4096] u32
    w_inj: *const u32,    // [4, 4096] u32 (or null for final mixer)
    down_out: *mut u16,   // [M, 256] f16
    inj_out: *mut u16,    // [M, 4] f16 (or null)
    m: i32,
) {
    let warp_in_cta = tid_x() >> 5;
    let lane = (tid_x() & 31) as usize;
    let out_row = (ctaid_x() * 4 + warp_in_cta) as usize;
    let has_inj = !w_inj.is_null() && !inj_out.is_null();
    let total_rows = if has_inj { 260 } else { 256 };
    if out_row >= total_rows {
        return;
    }

    let w_row_ptr = if out_row < 256 {
        w_down.add(out_row * 4096)
    } else {
        w_inj.add((out_row - 256) * 4096)
    };

    let m_u = m as usize;
    let mut acc = [0.0f32; 8];

    let mut iter = 0usize;
    while iter < 32 {
        let col_u32 = iter * 128 + lane * 4;
        let wv = ldcs_u4(w_row_ptr.add(col_u32));
        if m_u > 0 { acc[0] = dot8_u4_f32(ldg_u4(xn.add(0 * 4096 + col_u32)), wv, acc[0]); }
        if m_u > 1 { acc[1] = dot8_u4_f32(ldg_u4(xn.add(1 * 4096 + col_u32)), wv, acc[1]); }
        if m_u > 2 { acc[2] = dot8_u4_f32(ldg_u4(xn.add(2 * 4096 + col_u32)), wv, acc[2]); }
        if m_u > 3 { acc[3] = dot8_u4_f32(ldg_u4(xn.add(3 * 4096 + col_u32)), wv, acc[3]); }
        if m_u > 4 { acc[4] = dot8_u4_f32(ldg_u4(xn.add(4 * 4096 + col_u32)), wv, acc[4]); }
        if m_u > 5 { acc[5] = dot8_u4_f32(ldg_u4(xn.add(5 * 4096 + col_u32)), wv, acc[5]); }
        if m_u > 6 { acc[6] = dot8_u4_f32(ldg_u4(xn.add(6 * 4096 + col_u32)), wv, acc[6]); }
        if m_u > 7 { acc[7] = dot8_u4_f32(ldg_u4(xn.add(7 * 4096 + col_u32)), wv, acc[7]); }
        iter += 1;
    }

    let mut mi = 0usize;
    while mi < m_u {
        let s = warp_reduce_sum(acc[mi]) * 0.25f32;
        if lane == 0 {
            if out_row < 256 {
                *down_out.add(mi * 256 + out_row) = cvt_f32_to_f16(fast_silu(s));
            } else {
                *inj_out.add(mi * 4 + (out_row - 256)) = cvt_f32_to_f16(2.0f32 * fast_sigmoid(s));
            }
        }
        mi += 1;
    }
}

/// Fused HC Up-Projection + Sigmoid + 4-Stream Gated Mean for M <= 8!
/// Grid: (512, 1, 1), Block: (128, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_up_mix_m8_f16(
    down: *const u32,     // [M, 128] u32 (= 256 f16)
    w_up: *const u32,     // [8192, 128] u32 (= [8192, 256] f16)
    xn: *const u16,       // [M, 8192] f16
    block_out: *mut u16,  // [M, 2048] f16
    m: i32,
) {
    let warp_in_cta = tid_x() >> 5;
    let lane = (tid_x() & 31) as usize;
    let j = (ctaid_x() * 4 + warp_in_cta) as usize;
    if j >= 2048 {
        return;
    }
    let m_u = m as usize;

    let d0 = if m_u > 0 { ldg_u4(down.add(0 * 128 + lane * 4)) } else { [0; 4] };
    let d1 = if m_u > 1 { ldg_u4(down.add(1 * 128 + lane * 4)) } else { [0; 4] };
    let d2 = if m_u > 2 { ldg_u4(down.add(2 * 128 + lane * 4)) } else { [0; 4] };
    let d3 = if m_u > 3 { ldg_u4(down.add(3 * 128 + lane * 4)) } else { [0; 4] };
    let d4 = if m_u > 4 { ldg_u4(down.add(4 * 128 + lane * 4)) } else { [0; 4] };
    let d5 = if m_u > 5 { ldg_u4(down.add(5 * 128 + lane * 4)) } else { [0; 4] };
    let d6 = if m_u > 6 { ldg_u4(down.add(6 * 128 + lane * 4)) } else { [0; 4] };
    let d7 = if m_u > 7 { ldg_u4(down.add(7 * 128 + lane * 4)) } else { [0; 4] };

    let mut out_acc = [0.0f32; 8];

    let mut s = 0usize;
    while s < 4 {
        let w_row = s * 2048 + j;
        let wv = ldcs_u4(w_up.add(w_row * 128 + lane * 4));

        if m_u > 0 {
            let g = warp_reduce_sum(dot8_u4_f32(d0, wv, 0.0f32));
            if lane == 0 { out_acc[0] += fast_sigmoid(g) * cvt_f16_to_f32(*xn.add(0 * 8192 + w_row)); }
        }
        if m_u > 1 {
            let g = warp_reduce_sum(dot8_u4_f32(d1, wv, 0.0f32));
            if lane == 0 { out_acc[1] += fast_sigmoid(g) * cvt_f16_to_f32(*xn.add(1 * 8192 + w_row)); }
        }
        if m_u > 2 {
            let g = warp_reduce_sum(dot8_u4_f32(d2, wv, 0.0f32));
            if lane == 0 { out_acc[2] += fast_sigmoid(g) * cvt_f16_to_f32(*xn.add(2 * 8192 + w_row)); }
        }
        if m_u > 3 {
            let g = warp_reduce_sum(dot8_u4_f32(d3, wv, 0.0f32));
            if lane == 0 { out_acc[3] += fast_sigmoid(g) * cvt_f16_to_f32(*xn.add(3 * 8192 + w_row)); }
        }
        if m_u > 4 {
            let g = warp_reduce_sum(dot8_u4_f32(d4, wv, 0.0f32));
            if lane == 0 { out_acc[4] += fast_sigmoid(g) * cvt_f16_to_f32(*xn.add(4 * 8192 + w_row)); }
        }
        if m_u > 5 {
            let g = warp_reduce_sum(dot8_u4_f32(d5, wv, 0.0f32));
            if lane == 0 { out_acc[5] += fast_sigmoid(g) * cvt_f16_to_f32(*xn.add(5 * 8192 + w_row)); }
        }
        if m_u > 6 {
            let g = warp_reduce_sum(dot8_u4_f32(d6, wv, 0.0f32));
            if lane == 0 { out_acc[6] += fast_sigmoid(g) * cvt_f16_to_f32(*xn.add(6 * 8192 + w_row)); }
        }
        if m_u > 7 {
            let g = warp_reduce_sum(dot8_u4_f32(d7, wv, 0.0f32));
            if lane == 0 { out_acc[7] += fast_sigmoid(g) * cvt_f16_to_f32(*xn.add(7 * 8192 + w_row)); }
        }
        s += 1;
    }

    if lane == 0 {
        let mut mi = 0usize;
        while mi < m_u {
            *block_out.add(mi * 2048 + j) = cvt_f32_to_f16(out_acc[mi] * 0.25f32);
            mi += 1;
        }
    }
}

/// Elementwise post-op for prefill HC down GEMM (M > 8).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_split_silu_inj_f16(
    combined: *const u16, // [M, n_comb] (260 or 256)
    down_out: *mut u16,   // [M, 256]
    inj_out: *mut u16,    // [M, 4] or null
    m: i32,
    n_comb: i32,
) {
    let row = ctaid_x() as i32;
    let col = tid_x() as i32;
    if row >= m || col >= n_comb {
        return;
    }
    let v = cvt_f16_to_f32(*combined.add((row * n_comb + col) as usize)) * 0.25f32;
    if col < 256 {
        *down_out.add((row * 256 + col) as usize) = cvt_f32_to_f16(fast_silu(v));
    } else if !inj_out.is_null() {
        *inj_out.add((row * 4 + (col - 256)) as usize) = cvt_f32_to_f16(2.0f32 * fast_sigmoid(v));
    }
}

/// Elementwise post-op for prefill HC up GEMM:
/// block_out[m, j] = 0.25 * sum_{s=0..3} sigmoid(up_raw[m, s*2048+j]) * xn[m, s*2048+j].
/// Grid: (M, 8, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_up_sigmoid_mix_f16(
    up_raw: *const u16,
    xn: *const u16,
    block_out: *mut u16,
    m: i32,
) {
    let row = ctaid_x() as i32;
    let j = (ctaid_y() * 256 + tid_x()) as usize;
    if row >= m || j >= 2048 {
        return;
    }
    let base = (row as usize) * 8192 + j;
    let mut sum = 0.0f32;
    let mut s = 0usize;
    while s < 4 {
        let u = cvt_f16_to_f32(*up_raw.add(base + s * 2048));
        let x = cvt_f16_to_f32(*xn.add(base + s * 2048));
        sum += fast_sigmoid(u) * x;
        s += 1;
    }
    *block_out.add((row as usize) * 2048 + j) = cvt_f32_to_f16(sum * 0.25f32);
}


/// Fused Split-K Reduction + Scale(0.25) + SiLU + Injection Sigmoid for HC down-proj.
/// Input `split_in`: [k_splits, M, n_total] f32 (`n_total` = 260 for layer HC, 256 for final HC).
/// Grid: (M, 1, 1), Block: (288, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_down_reduce_silu_inj_f16(
    split_in: *const f32,
    down_out: *mut u16,
    inj_out: *mut u16,
    m: i32,
    n_total: i32,
    k_splits: i32,
) {
    let row = ctaid_x() as usize;
    let col = tid_x() as usize;
    let m_u = m as usize;
    let nt = n_total as usize;
    if row >= m_u || col >= nt {
        return;
    }
    let stride = m_u * nt;
    let ks = k_splits as usize;
    let off = row * nt + col;
    let mut sum = 0.0f32;
    let mut s = 0usize;
    while s < ks {
        sum += *split_in.add(s * stride + off);
        s += 1;
    }
    let v = sum * 0.25f32;
    if col < 256 {
        *down_out.add(row * 256 + col) = cvt_f32_to_f16(fast_silu(v));
    } else if !inj_out.is_null() {
        *inj_out.add(row * 4 + (col - 256)) = cvt_f32_to_f16(2.0f32 * fast_sigmoid(v));
    }
}

/// Fused Volta SM70 HMMA.884 HC Up-Projection + Sigmoid + 4-Stream Gated Mean for M <= 16!
/// `down`: [M, 256] f16, `w_up`: [8192, 256] f16, `xn`: [M, 8192] f16, `block_out`: [M, 2048] f16.
/// Grid: (128, 1, 1) (16 output dims per CTA), Block: (128, 1, 1) (4 warps: warp s owns stream s).
/// smem: 17664 bytes (`s_a`: 16*264 f16 = 8448B, `s_b`: 4*16*72 f16 = 9216B).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_up_mix_hmma_m16(
    down: *const u16,
    w_up: *const u16,
    xn: *const u16,
    block_out: *mut u16,
    m: i32,
) {
    const SA_STRIDE: usize = 264; // 256 + 8 padding
    const SB_STRIDE: usize = 72;  // 64 + 8 padding
    const SA_ELEMS: usize = 16 * SA_STRIDE; // 4224 f16 = 8448 B

    let smem = dyn_smem_ptr() as *mut u16;
    let s_a = smem;
    let s_b_all = smem.add(SA_ELEMS);

    let tid = tid_x() as usize;
    let warp = tid >> 5;  // 0..3 == stream s!
    let lane = tid & 31;
    let j0 = (ctaid_x() as usize) * 16;
    let m_u = m as usize;

    // 1. Cooperatively load ALL down[0..m, 0..256] into s_a (128 threads x 4 u4 chunks = 4096 f16)
    let ar = tid >> 3;        // 0..15
    let ac_base = (tid & 7) * 8;
    let mut it = 0usize;
    while it < 4 {
        let ac = ac_base + it * 64;
        let v = if ar < m_u {
            ldg_u4(down.add(ar * 256 + ac) as *const u32)
        } else {
            [0u32; 4]
        };
        let da = s_a.add(ar * SA_STRIDE + ac) as *mut u32;
        *da = v[0]; *da.add(1) = v[1]; *da.add(2) = v[2]; *da.add(3) = v[3];
        it += 1;
    }
    bar_sync();

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_frag_row = qp_m + group * 4 + t;
    let b_frag_row = qp_n + group * 4 + t;

    // Warp `warp` exclusively owns stream `s` and its own `s_b` buffer -> ZERO inter-warp sync in K loop!
    let s_b = s_b_all.add(warp * 16 * SB_STRIDE);
    let w_stream_base = w_up.add((warp * 2048 + j0) * 256);
    let br_base = lane >> 3;      // 0..3
    let bc = (lane & 7) * 8;      // 0, 8, .., 56

    let mut acc = [0.0f32; 8];
    let mut k0 = 0usize;
    while k0 < 256 {
        let mut h = 0usize;
        while h < 4 {
            let br = br_base + h * 4;
            let v = ldcs_u4(w_stream_base.add(br * 256 + k0 + bc) as *const u32);
            let db = s_b.add(br * SB_STRIDE + bc) as *mut u32;
            *db = v[0]; *db.add(1) = v[1]; *db.add(2) = v[2]; *db.add(3) = v[3];
            h += 1;
        }
        syncwarp(0xFFFF_FFFF);
        let mut kk = 0usize;
        while kk < 64 {
            let ap = s_a.add(a_frag_row * SA_STRIDE + k0 + kk) as *const u32;
            let bp = s_b.add(b_frag_row * SB_STRIDE + kk) as *const u32;
            acc = mma_m8n8k4_row_col_f32(*ap, *ap.add(1), *bp, *bp.add(1), acc);
            kk += 4;
        }
        k0 += 64;
    }

    // Reuse s_a as s_red: [4][16][16] f32 = 4096 B (fits inside 8448 B!)
    bar_sync();
    let s_red = s_a as *mut f32;
    let w_base = warp * 256;
    let r0 = qp_m + group * 4 + (t & 1);
    let r1 = r0 + 2;
    let c0 = qp_n + (t & 2);
    let c4 = c0 + 4;
    let xn_s = xn.add(warp * 2048 + j0);

    let mut write_el = |rr: usize, cc: usize, val: f32| {
        if rr < m_u {
            let x_val = cvt_f16_to_f32(*xn_s.add(rr * 8192 + cc));
            *s_red.add(w_base + rr * 16 + cc) = fast_sigmoid(val) * x_val;
        }
    };
    write_el(r0, c0, acc[0]);
    write_el(r0, c0 + 1, acc[1]);
    write_el(r1, c0, acc[2]);
    write_el(r1, c0 + 1, acc[3]);
    write_el(r0, c4, acc[4]);
    write_el(r0, c4 + 1, acc[5]);
    write_el(r1, c4, acc[6]);
    write_el(r1, c4 + 1, acc[7]);
    bar_sync();

    let total_out = m_u * 16;
    let mut idx = tid;
    while idx < total_out {
        let rr = idx >> 4;
        let cc = idx & 15;
        let sum = *s_red.add(idx)
            + *s_red.add(256 + idx)
            + *s_red.add(512 + idx)
            + *s_red.add(768 + idx);
        *block_out.add(rr * 2048 + j0 + cc) = cvt_f32_to_f16(sum * 0.25f32);
        idx += 128;
    }
}


/// Zero-smem-loop 1-launch HC Down-Projection + SiLU + Injection Sigmoid for M <= 8!
/// K = 8192 (4096 u32) split across 256 threads = 4 unrolled ldcs_u4 loads per thread!
/// Grid: (n_total, 1, 1) (260 or 256 CTAs), Block: (256, 1, 1), smem: 256 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_down_silu_inj_fast_m8(
    xn: *const u32,          // [M, 4096] u32 (= 8192 f16)
    w_down_inj: *const u32,  // [n_total, 4096] u32
    down_out: *mut u16,      // [M, 256] f16
    inj_out: *mut u16,       // [M, 4] f16 (or null)
    m: i32,
    n_total: i32,
) {
    let out_row = ctaid_x() as usize;
    if out_row >= (n_total as usize) {
        return;
    }
    let tid = tid_x() as usize;
    let warp = tid >> 5;   // 0..7
    let lane = tid & 31;
    let m_u = m as usize;

    let w_row = w_down_inj.add(out_row * 4096);
    let c0 = tid * 4;
    let c1 = c0 + 1024;
    let c2 = c0 + 2048;
    let c3 = c0 + 3072;

    // Issue 2-wide prefetched streaming loads
    let w0 = ldcs_u4(w_row.add(c0));
    let w1 = ldcs_u4(w_row.add(c1));
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    if m_u > 0 { a0 = dot16_u4_f16x2_f32(ldg_u4(xn.add(0 * 4096 + c0)), w0, ldg_u4(xn.add(0 * 4096 + c1)), w1, a0); }
    if m_u > 1 { a1 = dot16_u4_f16x2_f32(ldg_u4(xn.add(1 * 4096 + c0)), w0, ldg_u4(xn.add(1 * 4096 + c1)), w1, a1); }
    if m_u > 2 { a2 = dot16_u4_f16x2_f32(ldg_u4(xn.add(2 * 4096 + c0)), w0, ldg_u4(xn.add(2 * 4096 + c1)), w1, a2); }
    if m_u > 3 { a3 = dot16_u4_f16x2_f32(ldg_u4(xn.add(3 * 4096 + c0)), w0, ldg_u4(xn.add(3 * 4096 + c1)), w1, a3); }
    if m_u > 4 { a4 = dot16_u4_f16x2_f32(ldg_u4(xn.add(4 * 4096 + c0)), w0, ldg_u4(xn.add(4 * 4096 + c1)), w1, a4); }
    if m_u > 5 { a5 = dot16_u4_f16x2_f32(ldg_u4(xn.add(5 * 4096 + c0)), w0, ldg_u4(xn.add(5 * 4096 + c1)), w1, a5); }
    if m_u > 6 { a6 = dot16_u4_f16x2_f32(ldg_u4(xn.add(6 * 4096 + c0)), w0, ldg_u4(xn.add(6 * 4096 + c1)), w1, a6); }
    if m_u > 7 { a7 = dot16_u4_f16x2_f32(ldg_u4(xn.add(7 * 4096 + c0)), w0, ldg_u4(xn.add(7 * 4096 + c1)), w1, a7); }

    let w2 = ldcs_u4(w_row.add(c2));
    let w3 = ldcs_u4(w_row.add(c3));
    if m_u > 0 { a0 = dot16_u4_f16x2_f32(ldg_u4(xn.add(0 * 4096 + c2)), w2, ldg_u4(xn.add(0 * 4096 + c3)), w3, a0); }
    if m_u > 1 { a1 = dot16_u4_f16x2_f32(ldg_u4(xn.add(1 * 4096 + c2)), w2, ldg_u4(xn.add(1 * 4096 + c3)), w3, a1); }
    if m_u > 2 { a2 = dot16_u4_f16x2_f32(ldg_u4(xn.add(2 * 4096 + c2)), w2, ldg_u4(xn.add(2 * 4096 + c3)), w3, a2); }
    if m_u > 3 { a3 = dot16_u4_f16x2_f32(ldg_u4(xn.add(3 * 4096 + c2)), w2, ldg_u4(xn.add(3 * 4096 + c3)), w3, a3); }
    if m_u > 4 { a4 = dot16_u4_f16x2_f32(ldg_u4(xn.add(4 * 4096 + c2)), w2, ldg_u4(xn.add(4 * 4096 + c3)), w3, a4); }
    if m_u > 5 { a5 = dot16_u4_f16x2_f32(ldg_u4(xn.add(5 * 4096 + c2)), w2, ldg_u4(xn.add(5 * 4096 + c3)), w3, a5); }
    if m_u > 6 { a6 = dot16_u4_f16x2_f32(ldg_u4(xn.add(6 * 4096 + c2)), w2, ldg_u4(xn.add(6 * 4096 + c3)), w3, a6); }
    if m_u > 7 { a7 = dot16_u4_f16x2_f32(ldg_u4(xn.add(7 * 4096 + c2)), w2, ldg_u4(xn.add(7 * 4096 + c3)), w3, a7); }

    let smem = dyn_smem_ptr() as *mut f32; // [8, 8] f32 = 256 B
    macro_rules! red_w {
        ($idx:expr, $acc:expr) => {
            if m_u > $idx {
                let s = warp_reduce_sum($acc);
                if lane == 0 { *smem.add($idx * 8 + warp) = s; }
            }
        };
    }
    red_w!(0, a0); red_w!(1, a1); red_w!(2, a2); red_w!(3, a3);
    red_w!(4, a4); red_w!(5, a5); red_w!(6, a6); red_w!(7, a7);
    bar_sync();

    if warp == 0 {
        let mut mi = 0usize;
        while mi < m_u {
            let v = if lane < 8 { *smem.add(mi * 8 + lane) } else { 0.0f32 };
            let tot = warp_reduce_sum(v) * 0.25f32;
            if lane == 0 {
                if out_row < 256 {
                    *down_out.add(mi * 256 + out_row) = cvt_f32_to_f16(fast_silu(tot));
                } else if !inj_out.is_null() {
                    *inj_out.add(mi * 4 + (out_row - 256)) = cvt_f32_to_f16(2.0f32 * fast_sigmoid(tot));
                }
            }
            mi += 1;
        }
    }
}

/// Zero-smem overlapped HC Up-Projection + Sigmoid + 4-Stream Gated Mean for M <= 8!
/// Grid: (256, 1, 1), Block: (256, 1, 1) (8 warps/CTA = 25.6 warps/SM, 1 warp/dim), smem: 0 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_up_mix_fast_m8(
    down: *const u32,     // [M, 128] u32 (= 256 f16)
    w_up: *const u32,     // [8192, 128] u32
    xn: *const u16,       // [M, 8192] f16
    block_out: *mut u16,  // [M, 2048] f16
    m: i32,
) {
    let warp = tid_x() >> 5;
    let lane = (tid_x() & 31) as usize;
    let j = (ctaid_x() * 8 + warp) as usize;
    if j >= 2048 {
        return;
    }
    let m_u = m as usize;

    // Issue all 4 stream weight fetches back-to-back to saturate HBM2 MSHRs!
    let ws0 = ldcs_u4(w_up.add((0 * 2048 + j) * 128 + lane * 4));
    let ws1 = ldcs_u4(w_up.add((1 * 2048 + j) * 128 + lane * 4));
    let ws2 = ldcs_u4(w_up.add((2 * 2048 + j) * 128 + lane * 4));
    let ws3 = ldcs_u4(w_up.add((3 * 2048 + j) * 128 + lane * 4));

    let (mut o0, mut o1, mut o2, mut o3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut o4, mut o5, mut o6, mut o7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    macro_rules! do_tok {
        ($i:expr, $out:expr) => {
            if m_u > $i {
                let dv = ldg_u4(down.add($i * 128 + lane * 4));
                let g0 = warp_reduce_sum(dot8_u4_f32(dv, ws0, 0.0f32));
                let g1 = warp_reduce_sum(dot8_u4_f32(dv, ws1, 0.0f32));
                let g2 = warp_reduce_sum(dot8_u4_f32(dv, ws2, 0.0f32));
                let g3 = warp_reduce_sum(dot8_u4_f32(dv, ws3, 0.0f32));
                if lane == 0 {
                    let xb = $i * 8192 + j;
                    $out = (fast_sigmoid(g0) * cvt_f16_to_f32(*xn.add(xb))
                          + fast_sigmoid(g1) * cvt_f16_to_f32(*xn.add(xb + 2048))
                          + fast_sigmoid(g2) * cvt_f16_to_f32(*xn.add(xb + 4096))
                          + fast_sigmoid(g3) * cvt_f16_to_f32(*xn.add(xb + 6144))) * 0.25f32;
                    *block_out.add($i * 2048 + j) = cvt_f32_to_f16($out);
                }
            }
        };
    }
    do_tok!(0, o0); do_tok!(1, o1); do_tok!(2, o2); do_tok!(3, o3);
    do_tok!(4, o4); do_tok!(5, o5); do_tok!(6, o6); do_tok!(7, o7);
    let _ = (o0, o1, o2, o3, o4, o5, o6, o7);
}

/// 1-Launch Volta HMMA.884 4-Stream HC Up-Projection + Sigmoid + Gated Mean for 2 <= M <= 16!
/// Grid: (128, 1, 1) (16 output dims/CTA -> 2048), Block: (128, 1, 1) (1 warp per HC stream s=0..3).
/// Dynamic smem: 17664 bytes (`s_down[16][264]` f16 = 8448 B + `s_w[4][16][72]` f16 = 9216 B).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_up_mix_hmma_4s_m16(
    down: *const u32,     // [M, 128] u32 (= 256 f16)
    w_up: *const u32,     // [8192, 128] u32 (= [4, 2048, 256] f16)
    xn: *const u16,       // [M, 8192] f16
    block_out: *mut u16,  // [M, 2048] f16
    m: i32,
) {
    let smem = dyn_smem_ptr() as *mut u16;
    let s_down = smem;                   // [16][264] f16 = 4224 u16 (8448 B)
    let s_w = smem.add(4224);            // [4][16][72] f16 = 4608 u16 (9216 B)

    let tid = tid_x() as usize;
    let s_idx = tid >> 5;                // 0..3 = HC stream!
    let lane = tid & 31;
    let j0 = (ctaid_x() as usize) * 16;
    let m_u = m as usize;

    // 1. Load `down[0..m, 0..256]` ONCE into shared memory (128 threads x 4 rows x u4)
    let lc = (tid & 31) * 4;             // 0, 4, .., 124 (in u32)
    let lr0 = tid >> 5;                  // 0..3
    let mut r_off = 0usize;
    while r_off < 16 {
        let rr = lr0 + r_off;
        let v = if rr < m_u { ldg_u4(down.add(rr * 128 + lc)) } else { [0u32; 4] };
        let dst = s_down.add(rr * 264 + lc * 2) as *mut u32;
        *dst = v[0]; *dst.add(1) = v[1]; *dst.add(2) = v[2]; *dst.add(3) = v[3];
        r_off += 4;
    }
    bar_sync();

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_frag_row = qp_m + group * 4 + t;
    let b_frag_row = qp_n + group * 4 + t;

    let wr = lane >> 3;                  // 0..3
    let wc = (lane & 7) * 4;             // 0, 4, .., 28 (in u32)
    let sw_base = s_w.add(s_idx * 1152);
    let w_stream_base = (s_idx * 2048 + j0) * 128;

    let mut acc = [0.0f32; 8];
    let mut k0 = 0usize;
    while k0 < 256 {
        let k_u32 = k0 >> 1;
        let mut rr = 0usize;
        while rr < 16 {
            let r = wr + rr;
            let v = ldcs_u4(w_up.add(w_stream_base + r * 128 + k_u32 + wc));
            let dst = sw_base.add(r * 72 + wc * 2) as *mut u32;
            *dst = v[0]; *dst.add(1) = v[1]; *dst.add(2) = v[2]; *dst.add(3) = v[3];
            rr += 4;
        }
        syncwarp(0xFFFFFFFF);
        let mut step = 0usize;
        while step < 64 {
            let ap = s_down.add(a_frag_row * 264 + k0 + step) as *const u32;
            let bp = sw_base.add(b_frag_row * 72 + step) as *const u32;
            acc = mma_m8n8k4_row_col_f32(*ap, *ap.add(1), *bp, *bp.add(1), acc);
            step += 4;
        }
        syncwarp(0xFFFFFFFF);
        k0 += 64;
    }

    // 2. Reuse smem as [4][16][16] f32 (4096 B <= 17664 B)
    bar_sync();
    let s_red = smem as *mut f32;
    let w_base = s_idx * 256;
    let r0 = qp_m + group * 4 + (t & 1);
    let r1 = r0 + 2;
    let c0 = qp_n + (t & 2);
    let c4 = c0 + 4;
    *s_red.add(w_base + r0 * 16 + c0) = acc[0];
    *s_red.add(w_base + r0 * 16 + c0 + 1) = acc[1];
    *s_red.add(w_base + r1 * 16 + c0) = acc[2];
    *s_red.add(w_base + r1 * 16 + c0 + 1) = acc[3];
    *s_red.add(w_base + r0 * 16 + c4) = acc[4];
    *s_red.add(w_base + r0 * 16 + c4 + 1) = acc[5];
    *s_red.add(w_base + r1 * 16 + c4) = acc[6];
    *s_red.add(w_base + r1 * 16 + c4 + 1) = acc[7];
    bar_sync();

    if tid < 32 {
        let row = tid >> 1;
        let col_off = (tid & 1) * 8;
        if row < m_u {
            let xb = row * 8192 + j0 + col_off;
            let rb = row * 16 + col_off;
            let mut vals = [0.0f32; 8];
            let mut j = 0usize;
            while j < 8 {
                let g0 = *s_red.add(0 * 256 + rb + j);
                let g1 = *s_red.add(1 * 256 + rb + j);
                let g2 = *s_red.add(2 * 256 + rb + j);
                let g3 = *s_red.add(3 * 256 + rb + j);
                vals[j] = (fast_sigmoid(g0) * cvt_f16_to_f32(*xn.add(xb + j))
                         + fast_sigmoid(g1) * cvt_f16_to_f32(*xn.add(xb + 2048 + j))
                         + fast_sigmoid(g2) * cvt_f16_to_f32(*xn.add(xb + 4096 + j))
                         + fast_sigmoid(g3) * cvt_f16_to_f32(*xn.add(xb + 6144 + j))) * 0.25f32;
                j += 1;
            }
            let packed = [
                cvt_f32x2_to_f16x2(vals[0], vals[1]),
                cvt_f32x2_to_f16x2(vals[2], vals[3]),
                cvt_f32x2_to_f16x2(vals[4], vals[5]),
                cvt_f32x2_to_f16x2(vals[6], vals[7]),
            ];
            stg_u4(block_out.add(row * 2048 + j0 + col_off) as *mut u32, packed);
        }
    }
}


/// Single-launch 80-CTA co-resident grid-barrier fused HyperConnection for M <= 8!
/// Fuses: (1) P2P wait + combine + GroupedGemmaRMSNorm, (2) down_silu_inj, (3) up_mix!
/// Eliminates 2 kernel launches per HC call (162 launches per forward pass!).
/// Grid: (80, 1, 1), Block: (256, 1, 1), smem: 4096 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_full_fused_m8(
    h_io: *mut u32,          // [M, 4096] u32 (= 8192 f16)
    local_blk: *const u32,   // [M, 1024] u32 (= 2048 f16)
    peer_blk: *const u32,    // [M, 1024] u32 (or null)
    prev_inj: *const u16,    // [M, 4] f16 (or null)
    peer_flag: *const u32,   // [1] u32 (or null)
    expected_seq: u32,
    norm_w: *const u32,      // [4096] u32 (= 8192 f16)
    w_down_inj: *const u32,  // [n_total, 4096] u32
    w_up: *const u32,        // [8192, 128] u32
    xn_buf: *mut u32,        // [M, 4096] u32 (= 8192 f16)
    down_buf: *mut u32,      // [M, 128] u32 (= 256 f16)
    inj_out: *mut u16,       // [M, 4] f16 (or null)
    block_out: *mut u16,     // [M, 2048] f16
    bar_cnt: *mut u32,       // [1] u32
    bar_t1: u32,
    bar_t2: u32,
    m: i32,
    n_total: i32,
    has_pending: i32,
    eps: f32,
) {
    let bid = ctaid_x() as usize;
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let m_u = m as usize;
    let n_total_u = n_total as usize;
    let smem = dyn_smem_ptr();

    // =========================================================================
    // Phase 1: Combine (optional P2P wait) + GroupedGemmaRMSNorm
    // =========================================================================
    if bid < m_u * 4 {
        let row = bid >> 2;
        let stream = bid & 3;
        let h_off = row * 4096 + stream * 1024 + tid * 4;
        let s_f32 = smem as *mut f32;

        let (r0, r1, r2, r3, r4, r5, r6, r7) = if has_pending != 0 {
            if !peer_flag.is_null() {
                if tid == 0 {
                    while ld_volatile_u32(peer_flag) < expected_seq {}
                }
                bar_sync();
            }
            let b_off = row * 1024 + tid * 4;
            let hv = ldg_u4(h_io.add(h_off));
            let lv = ldg_u4(local_blk.add(b_off));
            let pv = if !peer_blk.is_null() {
                ldcg_u4(peer_blk.add(b_off))
            } else {
                [0u32; 4]
            };
            let inj_s = cvt_f16_to_f32(*prev_inj.add(row * 4 + stream));

            let (h0, h1) = cvt_f16x2_to_f32x2(hv[0]);
            let (h2, h3) = cvt_f16x2_to_f32x2(hv[1]);
            let (h4, h5) = cvt_f16x2_to_f32x2(hv[2]);
            let (h6, h7) = cvt_f16x2_to_f32x2(hv[3]);

            let (l0, l1) = cvt_f16x2_to_f32x2(lv[0]);
            let (l2, l3) = cvt_f16x2_to_f32x2(lv[1]);
            let (l4, l5) = cvt_f16x2_to_f32x2(lv[2]);
            let (l6, l7) = cvt_f16x2_to_f32x2(lv[3]);

            let (p0, p1) = cvt_f16x2_to_f32x2(pv[0]);
            let (p2, p3) = cvt_f16x2_to_f32x2(pv[1]);
            let (p4, p5) = cvt_f16x2_to_f32x2(pv[2]);
            let (p6, p7) = cvt_f16x2_to_f32x2(pv[3]);

            let nh0 = cvt_f32x2_to_f16x2(h0 + inj_s * (l0 + p0), h1 + inj_s * (l1 + p1));
            let nh1 = cvt_f32x2_to_f16x2(h2 + inj_s * (l2 + p2), h3 + inj_s * (l3 + p3));
            let nh2 = cvt_f32x2_to_f16x2(h4 + inj_s * (l4 + p4), h5 + inj_s * (l5 + p5));
            let nh3 = cvt_f32x2_to_f16x2(h6 + inj_s * (l6 + p6), h7 + inj_s * (l7 + p7));
            stg_u4(h_io.add(h_off), [nh0, nh1, nh2, nh3]);

            let (q0, q1) = cvt_f16x2_to_f32x2(nh0);
            let (q2, q3) = cvt_f16x2_to_f32x2(nh1);
            let (q4, q5) = cvt_f16x2_to_f32x2(nh2);
            let (q6, q7) = cvt_f16x2_to_f32x2(nh3);
            (q0, q1, q2, q3, q4, q5, q6, q7)
        } else {
            let xv = ldg_u4(h_io.add(h_off));
            let (q0, q1) = cvt_f16x2_to_f32x2(xv[0]);
            let (q2, q3) = cvt_f16x2_to_f32x2(xv[1]);
            let (q4, q5) = cvt_f16x2_to_f32x2(xv[2]);
            let (q6, q7) = cvt_f16x2_to_f32x2(xv[3]);
            (q0, q1, q2, q3, q4, q5, q6, q7)
        };

        let wv = ldg_u4(norm_w.add(stream * 1024 + tid * 4));
        let mut ss = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4 + r5 * r5 + r6 * r6 + r7 * r7;
        ss = warp_reduce_sum(ss);
        if lane == 0 {
            *s_f32.add(warp) = ss;
        }
        bar_sync();
        if warp == 0 {
            let mut total = if lane < 8 { *s_f32.add(lane) } else { 0.0f32 };
            total = warp_reduce_sum(total);
            if lane == 0 {
                *s_f32 = rsqrt_f32(total * (1.0f32 / 2048.0f32) + eps);
            }
        }
        bar_sync();
        let inv_rms = *s_f32;

        let (w0, w1) = cvt_f16x2_to_f32x2(wv[0]);
        let (w2, w3) = cvt_f16x2_to_f32x2(wv[1]);
        let (w4, w5) = cvt_f16x2_to_f32x2(wv[2]);
        let (w6, w7) = cvt_f16x2_to_f32x2(wv[3]);

        let y0 = cvt_f32x2_to_f16x2(r0 * inv_rms * (1.0f32 + w0), r1 * inv_rms * (1.0f32 + w1));
        let y1 = cvt_f32x2_to_f16x2(r2 * inv_rms * (1.0f32 + w2), r3 * inv_rms * (1.0f32 + w3));
        let y2 = cvt_f32x2_to_f16x2(r4 * inv_rms * (1.0f32 + w4), r5 * inv_rms * (1.0f32 + w5));
        let y3 = cvt_f32x2_to_f16x2(r6 * inv_rms * (1.0f32 + w6), r7 * inv_rms * (1.0f32 + w7));

        stg_u4(xn_buf.add(h_off), [y0, y1, y2, y3]);
    }

    // Grid Barrier 1: all 80 CTAs ensure h_io & xn_buf are globally visible in L2
    threadfence();
    bar_sync();
    if tid == 0 {
        atomic_add_u32(bar_cnt, 1);
        while ld_volatile_u32(bar_cnt) < bar_t1 {}
    }
    bar_sync();

    // =========================================================================
    // Phase 2: down_silu_inj (read xn_buf via ldcg_u4 to bypass stale L1!)
    // =========================================================================
    let down_u16 = down_buf as *mut u16;
    let s_red_base = smem as *mut f32; // up to 4 iters * 64 f32 = 1024 B (<= 4096 B)
    let c0 = tid * 4;
    let c1 = c0 + 1024;
    let c2 = c0 + 2048;
    let c3 = c0 + 3072;

    let mut out_row = bid;
    let mut row_it = 0usize;
    while out_row < n_total_u {
        let w_row = w_down_inj.add(out_row * 4096);
        let w0 = ldcs_u4(w_row.add(c0));
        let w1 = ldcs_u4(w_row.add(c1));
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        if m_u > 0 { a0 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(0 * 4096 + c0)), w0, ldcg_u4(xn_buf.add(0 * 4096 + c1)), w1, a0); }
        if m_u > 1 { a1 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(1 * 4096 + c0)), w0, ldcg_u4(xn_buf.add(1 * 4096 + c1)), w1, a1); }
        if m_u > 2 { a2 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(2 * 4096 + c0)), w0, ldcg_u4(xn_buf.add(2 * 4096 + c1)), w1, a2); }
        if m_u > 3 { a3 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(3 * 4096 + c0)), w0, ldcg_u4(xn_buf.add(3 * 4096 + c1)), w1, a3); }
        if m_u > 4 { a4 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(4 * 4096 + c0)), w0, ldcg_u4(xn_buf.add(4 * 4096 + c1)), w1, a4); }
        if m_u > 5 { a5 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(5 * 4096 + c0)), w0, ldcg_u4(xn_buf.add(5 * 4096 + c1)), w1, a5); }
        if m_u > 6 { a6 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(6 * 4096 + c0)), w0, ldcg_u4(xn_buf.add(6 * 4096 + c1)), w1, a6); }
        if m_u > 7 { a7 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(7 * 4096 + c0)), w0, ldcg_u4(xn_buf.add(7 * 4096 + c1)), w1, a7); }

        let w2 = ldcs_u4(w_row.add(c2));
        let w3 = ldcs_u4(w_row.add(c3));
        if m_u > 0 { a0 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(0 * 4096 + c2)), w2, ldcg_u4(xn_buf.add(0 * 4096 + c3)), w3, a0); }
        if m_u > 1 { a1 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(1 * 4096 + c2)), w2, ldcg_u4(xn_buf.add(1 * 4096 + c3)), w3, a1); }
        if m_u > 2 { a2 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(2 * 4096 + c2)), w2, ldcg_u4(xn_buf.add(2 * 4096 + c3)), w3, a2); }
        if m_u > 3 { a3 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(3 * 4096 + c2)), w2, ldcg_u4(xn_buf.add(3 * 4096 + c3)), w3, a3); }
        if m_u > 4 { a4 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(4 * 4096 + c2)), w2, ldcg_u4(xn_buf.add(4 * 4096 + c3)), w3, a4); }
        if m_u > 5 { a5 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(5 * 4096 + c2)), w2, ldcg_u4(xn_buf.add(5 * 4096 + c3)), w3, a5); }
        if m_u > 6 { a6 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(6 * 4096 + c2)), w2, ldcg_u4(xn_buf.add(6 * 4096 + c3)), w3, a6); }
        if m_u > 7 { a7 = dot16_u4_f16x2_f32(ldcg_u4(xn_buf.add(7 * 4096 + c2)), w2, ldcg_u4(xn_buf.add(7 * 4096 + c3)), w3, a7); }

        let s_red = s_red_base.add((row_it & 3) * 64);
        macro_rules! red_w {
            ($idx:expr, $acc:expr) => {
                if m_u > $idx {
                    let s = warp_reduce_sum($acc);
                    if lane == 0 { *s_red.add($idx * 8 + warp) = s; }
                }
            };
        }
        red_w!(0, a0); red_w!(1, a1); red_w!(2, a2); red_w!(3, a3);
        red_w!(4, a4); red_w!(5, a5); red_w!(6, a6); red_w!(7, a7);
        bar_sync();

        if warp == 0 {
            let mut mi = 0usize;
            while mi < m_u {
                let v = if lane < 8 { *s_red.add(mi * 8 + lane) } else { 0.0f32 };
                let tot = warp_reduce_sum(v) * 0.25f32;
                if lane == 0 {
                    if out_row < 256 {
                        *down_u16.add(mi * 256 + out_row) = cvt_f32_to_f16(fast_silu(tot));
                    } else if !inj_out.is_null() {
                        *inj_out.add(mi * 4 + (out_row - 256)) = cvt_f32_to_f16(2.0f32 * fast_sigmoid(tot));
                    }
                }
                mi += 1;
            }
        }
        out_row += 80;
        row_it += 1;
    }

    // Grid Barrier 2: all 80 CTAs ensure down_buf & inj_out are globally visible in L2
    threadfence();
    bar_sync();
    if tid == 0 {
        atomic_add_u32(bar_cnt, 1);
        while ld_volatile_u32(bar_cnt) < bar_t2 {}
    }
    bar_sync();

    // =========================================================================
    // Phase 3: up_mix — load down_buf into s_down (4096 B), 640 warps across J=2048
    // =========================================================================
    let s_down = smem as *mut u32; // [8, 128] u32 = 4096 B
    let total_u4 = m_u * 32;
    let mut idx = tid;
    while idx < total_u4 {
        let v = ldcg_u4(down_buf.add(idx * 4));
        let sp = s_down.add(idx * 4);
        *sp = v[0]; *sp.add(1) = v[1]; *sp.add(2) = v[2]; *sp.add(3) = v[3];
        idx += 256;
    }
    bar_sync();

    let xn_u16 = xn_buf as *const u16;
    let mut j = bid * 8 + warp;
    while j < 2048 {
        let mut out_acc = [0.0f32; 8];
        let mut s = 0usize;
        while s < 4 {
            let w_row = s * 2048 + j;
            let wv = ldcs_u4(w_up.add(w_row * 128 + lane * 4));
            let mut mi = 0usize;
            while mi < m_u {
                let sp = s_down.add(mi * 128 + lane * 4);
                let dv = [*sp, *sp.add(1), *sp.add(2), *sp.add(3)];
                let g = warp_reduce_sum(dot8_u4_f32(dv, wv, 0.0f32));
                if lane == 0 {
                    out_acc[mi] += fast_sigmoid(g) * cvt_f16_to_f32(ldcg_u16(xn_u16.add(mi * 8192 + w_row)));
                }
                mi += 1;
            }
            s += 1;
        }
        if lane == 0 {
            let mut mi = 0usize;
            while mi < m_u {
                *block_out.add(mi * 2048 + j) = cvt_f32_to_f16(out_acc[mi] * 0.25f32);
                mi += 1;
            }
        }
        j += 640;
    }
}


/// High-occupancy 4-warp HC Down-Projection + SiLU + Injection for M <= 8 (zero grid barrier!).
/// 4 pairs of `dot16_u4_f16x2_f32` per row (128 threads = 4 warps/CTA -> half bar_sync overhead, 2x CTAs/SM!).
/// Grid: (n_total, 1, 1), Block: (128, 1, 1), smem: 128 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_down_silu_inj_4w_m8(
    xn: *const u32,          // [M, 4096] u32 (= 8192 f16)
    w_down_inj: *const u32,  // [n_total, 4096] u32
    down_out: *mut u16,      // [M, 256] f16
    inj_out: *mut u16,       // [M, 4] f16 (or null)
    m: i32,
    n_total: i32,
) {
    let out_row = ctaid_x() as usize;
    if out_row >= (n_total as usize) {
        return;
    }
    let tid = tid_x() as usize;
    let warp = tid >> 5;   // 0..3
    let lane = tid & 31;
    let m_u = m as usize;

    let w_row = w_down_inj.add(out_row * 4096);
    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    macro_rules! pair {
        ($it0:expr, $it1:expr) => {{
            let c0 = $it0 * 512 + tid * 4;
            let c1 = $it1 * 512 + tid * 4;
            let w0 = ldcs_u4(w_row.add(c0));
            let w1 = ldcs_u4(w_row.add(c1));
            if m_u > 0 { a0 = dot16_u4_f16x2_f32(ldg_u4(xn.add(0 * 4096 + c0)), w0, ldg_u4(xn.add(0 * 4096 + c1)), w1, a0); }
            if m_u > 1 { a1 = dot16_u4_f16x2_f32(ldg_u4(xn.add(1 * 4096 + c0)), w0, ldg_u4(xn.add(1 * 4096 + c1)), w1, a1); }
            if m_u > 2 { a2 = dot16_u4_f16x2_f32(ldg_u4(xn.add(2 * 4096 + c0)), w0, ldg_u4(xn.add(2 * 4096 + c1)), w1, a2); }
            if m_u > 3 { a3 = dot16_u4_f16x2_f32(ldg_u4(xn.add(3 * 4096 + c0)), w0, ldg_u4(xn.add(3 * 4096 + c1)), w1, a3); }
            if m_u > 4 { a4 = dot16_u4_f16x2_f32(ldg_u4(xn.add(4 * 4096 + c0)), w0, ldg_u4(xn.add(4 * 4096 + c1)), w1, a4); }
            if m_u > 5 { a5 = dot16_u4_f16x2_f32(ldg_u4(xn.add(5 * 4096 + c0)), w0, ldg_u4(xn.add(5 * 4096 + c1)), w1, a5); }
            if m_u > 6 { a6 = dot16_u4_f16x2_f32(ldg_u4(xn.add(6 * 4096 + c0)), w0, ldg_u4(xn.add(6 * 4096 + c1)), w1, a6); }
            if m_u > 7 { a7 = dot16_u4_f16x2_f32(ldg_u4(xn.add(7 * 4096 + c0)), w0, ldg_u4(xn.add(7 * 4096 + c1)), w1, a7); }
        }};
    }
    pair!(0, 1); pair!(2, 3); pair!(4, 5); pair!(6, 7);

    let smem = dyn_smem_ptr() as *mut f32; // [8, 4] f32 = 128 B
    macro_rules! red_w {
        ($idx:expr, $acc:expr) => {
            if m_u > $idx {
                let s = warp_reduce_sum($acc);
                if lane == 0 { *smem.add($idx * 4 + warp) = s; }
            }
        };
    }
    red_w!(0, a0); red_w!(1, a1); red_w!(2, a2); red_w!(3, a3);
    red_w!(4, a4); red_w!(5, a5); red_w!(6, a6); red_w!(7, a7);
    bar_sync();

    if warp == 0 {
        let mut mi = 0usize;
        while mi < m_u {
            let v = if lane < 4 { *smem.add(mi * 4 + lane) } else { 0.0f32 };
            let tot = warp_reduce_sum(v) * 0.25f32;
            if lane == 0 {
                if out_row < 256 {
                    *down_out.add(mi * 256 + out_row) = cvt_f32_to_f16(fast_silu(tot));
                } else if !inj_out.is_null() {
                    *inj_out.add(mi * 4 + (out_row - 256)) = cvt_f32_to_f16(2.0f32 * fast_sigmoid(tot));
                }
            }
            mi += 1;
        }
    }
}

/// Persistent 4-warp HC Up-Projection + Sigmoid + 4-Stream Gated Mean for M <= 8!
/// Reuses `d0..d7` registers across multiple `j` tiles, 2-wide prefetched `ldcs_u4` on `w_up`,
/// ZERO stack frame, and coalesced 64-bit `stg_u2` writeback across 4 consecutive `j`s!
/// Grid: (320, 1, 1), Block: (128, 1, 1), smem: 64 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_up_mix_persist_m8(
    down: *const u32,     // [M, 128] u32 (= 256 f16)
    w_up: *const u32,     // [8192, 128] u32 (= [8192, 256] f16)
    xn: *const u16,       // [M, 8192] f16
    block_out: *mut u16,  // [M, 2048] f16
    m: i32,
) {
    let smem_u16 = dyn_smem_ptr() as *mut u16; // [8, 4] f16 = 64 B
    let warp = (tid_x() >> 5) as usize;
    let lane = (tid_x() & 31) as usize;
    let m_u = m as usize;
    let stride = (nctaid_x() as usize) * 4;

    // Load `down` ONCE per thread and reuse across ALL j-tiles and ALL 4 streams!
    let d0 = if m_u > 0 { ldg_u4(down.add(0 * 128 + lane * 4)) } else { [0; 4] };
    let d1 = if m_u > 1 { ldg_u4(down.add(1 * 128 + lane * 4)) } else { [0; 4] };
    let d2 = if m_u > 2 { ldg_u4(down.add(2 * 128 + lane * 4)) } else { [0; 4] };
    let d3 = if m_u > 3 { ldg_u4(down.add(3 * 128 + lane * 4)) } else { [0; 4] };
    let d4 = if m_u > 4 { ldg_u4(down.add(4 * 128 + lane * 4)) } else { [0; 4] };
    let d5 = if m_u > 5 { ldg_u4(down.add(5 * 128 + lane * 4)) } else { [0; 4] };
    let d6 = if m_u > 6 { ldg_u4(down.add(6 * 128 + lane * 4)) } else { [0; 4] };
    let d7 = if m_u > 7 { ldg_u4(down.add(7 * 128 + lane * 4)) } else { [0; 4] };

    let mut j_base = (ctaid_x() as usize) * 4;
    while j_base < 2048 {
        let j = j_base + warp;
        let (mut o0, mut o1, mut o2, mut o3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut o4, mut o5, mut o6, mut o7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        macro_rules! do_stream_pair {
            ($s0:expr, $s1:expr) => {{
                let r0 = $s0 * 2048 + j;
                let r1 = $s1 * 2048 + j;
                let wv0 = ldcs_u4(w_up.add(r0 * 128 + lane * 4));
                let wv1 = ldcs_u4(w_up.add(r1 * 128 + lane * 4));
                macro_rules! acc_m {
                    ($idx:expr, $d:expr, $o:expr) => {
                        if m_u > $idx {
                            let g0 = warp_reduce_sum(dot8_u4_f32($d, wv0, 0.0f32));
                            let g1 = warp_reduce_sum(dot8_u4_f32($d, wv1, 0.0f32));
                            if lane == 0 {
                                let x0 = cvt_f16_to_f32(*xn.add($idx * 8192 + r0));
                                let x1 = cvt_f16_to_f32(*xn.add($idx * 8192 + r1));
                                $o += fast_sigmoid(g0) * x0 + fast_sigmoid(g1) * x1;
                            }
                        }
                    };
                }
                acc_m!(0, d0, o0); acc_m!(1, d1, o1); acc_m!(2, d2, o2); acc_m!(3, d3, o3);
                acc_m!(4, d4, o4); acc_m!(5, d5, o5); acc_m!(6, d6, o6); acc_m!(7, d7, o7);
            }};
        }
        do_stream_pair!(0, 1);
        do_stream_pair!(2, 3);

        if lane == 0 {
            if m_u > 0 { *smem_u16.add(0 * 4 + warp) = cvt_f32_to_f16(o0 * 0.25f32); }
            if m_u > 1 { *smem_u16.add(1 * 4 + warp) = cvt_f32_to_f16(o1 * 0.25f32); }
            if m_u > 2 { *smem_u16.add(2 * 4 + warp) = cvt_f32_to_f16(o2 * 0.25f32); }
            if m_u > 3 { *smem_u16.add(3 * 4 + warp) = cvt_f32_to_f16(o3 * 0.25f32); }
            if m_u > 4 { *smem_u16.add(4 * 4 + warp) = cvt_f32_to_f16(o4 * 0.25f32); }
            if m_u > 5 { *smem_u16.add(5 * 4 + warp) = cvt_f32_to_f16(o5 * 0.25f32); }
            if m_u > 6 { *smem_u16.add(6 * 4 + warp) = cvt_f32_to_f16(o6 * 0.25f32); }
            if m_u > 7 { *smem_u16.add(7 * 4 + warp) = cvt_f32_to_f16(o7 * 0.25f32); }
        }
        bar_sync();

        if warp == 0 && lane < m_u {
            let sp = (smem_u16 as *const u32).add(lane * 2);
            stg_u2((block_out as *mut u32).add((lane * 2048 + j_base) >> 1), [*sp, *sp.add(1)]);
        }
        j_base += stride;
        if j_base < 2048 {
            bar_sync();
        }
    }
}


// ============================================================================
// Pure-Rust SM70 HMMA.884 Tile-Swizzled Packed HyperConnection Kernels (~800 GB/s!)
// Pre-packs `w_down_inj` -> [33, 512, 8, 16] FP16 and `w_up` -> [128, 4, 16, 16, 16] FP16
// once at load time so `ldcs_u4` feeds `mma.sync.aligned.m8n8k4.row.col` directly!
// ============================================================================

#[inline(always)]
fn hc_m8_slot_to_col16(slot: usize) -> usize {
    (slot & 3) | ((slot & 4) << 1) | ((slot & 8) >> 1)
}

/// Pack `[260, 8192]` (or `[256, 8192]`) FP16 `w_down_inj` into `[33, 512, 8, 16]` FP16.
/// Grid: ((33 * 8 * 512 + 255) / 256 = 528, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_pack_m8_down_inj_f16(
    w_down_inj: *const u32, // [n_total, 4096] u32 (= [260 or 256, 8192] f16)
    dst_packed: *mut u32,   // [33 * 512 * 8 * 8] u32 (= [33, 512, 8, 16] f16)
    has_inj: i32,
) {
    let idx = (ctaid_x() as usize) * 256 + (tid_x() as usize);
    let total_slots = 33 * 8 * 512; // 135,168
    if idx >= total_slots {
        return;
    }
    let slot = idx & 7;
    let tg = idx >> 3;
    let group = tg & 511;
    let tile_idx = tg >> 9;
    let dst_off = idx * 8; // 16 f16 = 8 u32

    if tile_idx < 32 {
        let src = w_down_inj.add((tile_idx * 8 + slot) * 4096 + group * 8);
        stg_u4(dst_packed.add(dst_off), ldg_u4(src));
        stg_u4(dst_packed.add(dst_off + 4), ldg_u4(src.add(4)));
    } else if has_inj != 0 && slot < 4 {
        let src = w_down_inj.add((256 + slot) * 4096 + group * 8);
        stg_u4(dst_packed.add(dst_off), ldg_u4(src));
        stg_u4(dst_packed.add(dst_off + 4), ldg_u4(src.add(4)));
    } else {
        stg_u4(dst_packed.add(dst_off), [0u32; 4]);
        stg_u4(dst_packed.add(dst_off + 4), [0u32; 4]);
    }
}

/// Pack `[8192, 256]` FP16 `w_up` into `[128, 4, 16, 16, 16]` FP16.
/// Grid: (128 * 4 * 16 * 16 / 256 = 512, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_pack_m8_up_f16(
    w_up: *const u32,       // [8192, 128] u32 (= [8192, 256] f16)
    dst_packed: *mut u32,   // [128 * 4 * 16 * 16 * 8] u32
) {
    let idx = (ctaid_x() as usize) * 256 + (tid_x() as usize);
    if idx >= 131_072 {
        return;
    }
    let slot = idx & 15;
    let group = (idx >> 4) & 15;
    let b = (idx >> 8) & 3;
    let tile_idx = idx >> 10;
    let col = hc_m8_slot_to_col16(slot);
    let src = w_up.add((b * 2048 + tile_idx * 16 + col) * 128 + group * 8);
    let dst_off = idx * 8;
    stg_u4(dst_packed.add(dst_off), ldg_u4(src));
    stg_u4(dst_packed.add(dst_off + 4), ldg_u4(src.add(4)));
}

/// Packed HMMA.884 HC Down-Projection + SiLU + Block Injection for M <= 8!
/// Grid: (33, 4, 1) (or (32, 4, 1) when inj_out == null), Block: (256, 1, 1), smem: 8196 bytes.
/// `g_part`: [4, 33, 8, 8] f32 = 33,792 bytes. `g_cnt`: [33] u32 (self-resetting to 0!).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_down_silu_inj_m8_packed(
    x_normed: *const u32,       // [M, 4096] u32 (= 8192 f16)
    w_down_packed: *const u32,  // [33 * 512 * 8 * 8] u32
    out_lora: *mut u16,         // [M, 256] f16
    out_inj: *mut u16,          // [M, 4] f16 (or null)
    g_part: *mut f32,           // [4, 33, 8, 8] f32
    g_cnt: *mut u32,            // [33] u32
    m: i32,
) {
    let smem = dyn_smem_ptr();
    let partials = smem as *mut f32;            // [32, 64] f32 = 8192 B
    let s_is_last = smem.add(8192) as *mut i32; // 4 B

    let tid = tid_x() as usize;
    let lane = tid & 31;
    let warp = tid >> 5;
    let quad = (lane >> 2) & 3;
    let split = warp * 4 + quad;                // 0..31
    let slot = (lane & 3) | ((lane & 16) >> 2); // 0..7
    let row = (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 };
    let tile = ctaid_x() as usize;              // 0..32
    let sz = ctaid_y() as usize;                // 0..3
    let is_inj = tile == 32;
    let m_u = m as usize;

    // 1-wave grid (33, 2, 1) = 66 CTAs on 80 SMs (was 132 = 1.65 waves!) -> 8 k-steps/CTA, pipelined prefetch!
    let begin = sz * 256 + split * 8;
    let has_row = row < m_u;
    let x_row = if has_row { x_normed.add(row * 4096) } else { x_normed };

    let mut acc0 = [0.0f32; 8];
    let mut acc1 = [0.0f32; 8];

    let mut wp = w_down_packed.add(((tile * 512 + begin) * 8 + slot) * 8);
    let mut xp = x_row.add(begin * 8);
    let mut w0 = ldcs_u4(wp);
    let mut w1 = ldcs_u4(wp.add(4));
    let (mut a0, mut a1) = if has_row { (ldg_u4(xp), ldg_u4(xp.add(4))) } else { ([0u32; 4], [0u32; 4]) };
    let mut ki = 0usize;
    while ki < 7 {
        wp = wp.add(64);
        xp = xp.add(8);
        let nw0 = ldcs_u4(wp);
        let nw1 = ldcs_u4(wp.add(4));
        let (na0, na1) = if has_row { (ldg_u4(xp), ldg_u4(xp.add(4))) } else { ([0u32; 4], [0u32; 4]) };
        acc0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], w0[0], w0[1], acc0);
        acc1 = mma_m8n8k4_row_col_f32(a0[2], a0[3], w0[2], w0[3], acc1);
        acc0 = mma_m8n8k4_row_col_f32(a1[0], a1[1], w1[0], w1[1], acc0);
        acc1 = mma_m8n8k4_row_col_f32(a1[2], a1[3], w1[2], w1[3], acc1);
        w0 = nw0; w1 = nw1; a0 = na0; a1 = na1;
        ki += 1;
    }
    acc0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], w0[0], w0[1], acc0);
    acc1 = mma_m8n8k4_row_col_f32(a0[2], a0[3], w0[2], w0[3], acc1);
    acc0 = mma_m8n8k4_row_col_f32(a1[0], a1[1], w1[0], w1[1], acc0);
    acc1 = mma_m8n8k4_row_col_f32(a1[2], a1[3], w1[2], w1[3], acc1);

    macro_rules! store_p {
        ($i:expr) => {{
            let out_row = ($i & 2) + if (lane & 16) != 0 { 4 } else { 0 } + (lane & 1);
            let out_col = ($i & 1) | (((lane >> 1) & 1) << 1) | (($i >> 2) << 2);
            *partials.add(split * 64 + out_row * 8 + out_col) = acc0[$i] + acc1[$i];
        }};
    }
    store_p!(0); store_p!(1); store_p!(2); store_p!(3);
    store_p!(4); store_p!(5); store_p!(6); store_p!(7);
    bar_sync();

    if tid < m_u * 8 {
        let mut sum = 0.0f32;
        let mut s = 0usize;
        while s < 32 {
            sum += *partials.add(s * 64 + tid);
            s += 1;
        }
        stcg_f32(g_part.add(sz * (33 * 64) + tile * 64 + tid), sum);
    }
    threadfence();
    bar_sync();

    if tid == 0 {
        let prev = atomic_add_u32(g_cnt.add(tile), 1);
        let last = prev == 1;
        if last {
            stcg_u32(g_cnt.add(tile), 0);
        }
        *s_is_last = if last { 1 } else { 0 };
    }
    bar_sync();
    if *s_is_last == 0 {
        return;
    }
    threadfence();

    if tid < m_u * 8 {
        let rr = tid >> 3;
        let cc = tid & 7;
        let tot = ldcg_f32(g_part.add(0 * (33 * 64) + tile * 64 + tid))
                + ldcg_f32(g_part.add(1 * (33 * 64) + tile * 64 + tid));
        let scaled = cvt_f16_to_f32(cvt_f32_to_f16(tot)) * 0.25f32;
        if is_inj {
            if cc < 4 && !out_inj.is_null() {
                *out_inj.add(rr * 4 + cc) = cvt_f32_to_f16(2.0f32 * fast_sigmoid(scaled));
            }
        } else {
            *out_lora.add(rr * 256 + tile * 8 + cc) = cvt_f32_to_f16(fast_silu(scaled));
        }
    }
}

/// Packed HMMA.884 HC Up-Projection + Sigmoid + 4-Stream Gated Mean for M <= 8!
/// Grid: (128, 1, 1), Block: (256, 1, 1), smem: 8192 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_up_mix_m8_packed(
    lora: *const u32,         // [M, 128] u32 (= 256 f16)
    w_up_packed: *const u32,  // [128 * 4 * 16 * 16 * 8] u32
    x_normed: *const u16,     // [M, 8192] f16
    out_hidden: *mut u16,     // [M, 2048] f16
    m: i32,
) {
    let s_part = dyn_smem_ptr() as *mut f32; // [4][4][128] f32 = 8192 B
    let tid = tid_x() as usize;
    let lane = tid & 31;
    let warp = tid >> 5;
    let b = warp >> 1;                          // branch 0..3
    let w_b = warp & 1;                         // 0..1 within branch
    let quad = (lane >> 2) & 3;
    let split = w_b * 2 + (quad >> 1);          // 0..3
    let slot = (lane & 7) | ((lane & 16) >> 1); // 0..15
    let row = (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 };
    let tile_idx = ctaid_x() as usize;          // 0..127
    let m_u = m as usize;
    let begin = split * 4;

    let has_row = row < m_u;
    let x_row = if has_row { lora.add(row * 128) } else { lora };
    let wb_base = (tile_idx * 4 + b) * 16;

    let mut acc0 = [0.0f32; 8];
    let mut acc1 = [0.0f32; 8];

    let mut wp = w_up_packed.add(((wb_base + begin) * 16 + slot) * 8);
    let mut xp = x_row.add(begin * 8);
    let mut w0 = ldcs_u4(wp);
    let mut w1 = ldcs_u4(wp.add(4));
    let (mut a0, mut a1) = if has_row { (ldg_u4(xp), ldg_u4(xp.add(4))) } else { ([0u32; 4], [0u32; 4]) };
    let mut ki = 0usize;
    while ki < 3 {
        wp = wp.add(128);
        xp = xp.add(8);
        let nw0 = ldcs_u4(wp);
        let nw1 = ldcs_u4(wp.add(4));
        let (na0, na1) = if has_row { (ldg_u4(xp), ldg_u4(xp.add(4))) } else { ([0u32; 4], [0u32; 4]) };
        acc0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], w0[0], w0[1], acc0);
        acc1 = mma_m8n8k4_row_col_f32(a0[2], a0[3], w0[2], w0[3], acc1);
        acc0 = mma_m8n8k4_row_col_f32(a1[0], a1[1], w1[0], w1[1], acc0);
        acc1 = mma_m8n8k4_row_col_f32(a1[2], a1[3], w1[2], w1[3], acc1);
        w0 = nw0; w1 = nw1; a0 = na0; a1 = na1;
        ki += 1;
    }
    acc0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], w0[0], w0[1], acc0);
    acc1 = mma_m8n8k4_row_col_f32(a0[2], a0[3], w0[2], w0[3], acc1);
    acc0 = mma_m8n8k4_row_col_f32(a1[0], a1[1], w1[0], w1[1], acc0);
    acc1 = mma_m8n8k4_row_col_f32(a1[2], a1[3], w1[2], w1[3], acc1);

    let tile_quad = quad & 1;
    let pbase = (b * 4 + split) * 128 + tile_quad * 8;
    macro_rules! store_p {
        ($i:expr) => {{
            let out_row = ($i & 2) + if (lane & 16) != 0 { 4 } else { 0 } + (lane & 1);
            let out_col = ($i & 1) | (((lane >> 1) & 1) << 1) | (($i >> 2) << 2);
            *s_part.add(pbase + out_row * 16 + out_col) = acc0[$i] + acc1[$i];
        }};
    }
    store_p!(0); store_p!(1); store_p!(2); store_p!(3);
    store_p!(4); store_p!(5); store_p!(6); store_p!(7);
    bar_sync();

    if tid < m_u * 16 {
        let rr = tid >> 4;
        let cc = tid & 15;
        let gcol = tile_idx * 16 + cc;
        let mut sum = 0.0f32;
        let mut br = 0usize;
        while br < 4 {
            let off = br * 512 + tid;
            let gb = *s_part.add(off)
                   + *s_part.add(off + 128)
                   + *s_part.add(off + 256)
                   + *s_part.add(off + 384);
            let xb = cvt_f16_to_f32(*x_normed.add((rr * 4 + br) * 2048 + gcol));
            sum += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16(gb))) * xb;
            br += 1;
        }
        *out_hidden.add(rr * 2048 + gcol) = cvt_f32_to_f16(sum * 0.25f32);
    }
}
