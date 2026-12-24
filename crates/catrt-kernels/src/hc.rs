//! Pure-Rust SM70 HyperConnection (HC=4, H=2048, R=256) kernels with fused TP=2 P2P AllReduce
//! and bank-conflict-free HMMA.884 tile-swizzled packed decode/speculative kernels!
use crate::sm70_intrinsics::*;

/// Broadcast token embeddings `[M, 2048]` -> 4-stream HC state `[M, 8192]`.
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

/// Gather local sharded token embeddings `[M, 2048]` ONLY (4x smaller PCIe transfer than `[M, 8192]`!).
/// Grid: (M, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_embed_local_f16(
    embed_table: *const u32, // [V_local, 1024] u32 (= 2048 f16)
    token_ids: *const i32,   // [M]
    local_out: *mut u32,     // [M, 1024] u32 (= [M, 2048] f16)
    peer_out: *mut u32,      // optional peer P2P mirror [M, 1024] u32 (or null)
    m: i32,
    vocab_start: i32,
    vocab_local: i32,
) {
    let row = ctaid_x() as i32;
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
    let off = (row as usize) * 1024 + tid * 4;
    stg_u4(local_out.add(off), vals);
    if !peer_out.is_null() {
        stwt_u4(peer_out.add(off), vals);
    }
}

/// Wait on TP=2 peer embedding `[M, 2048]`, sum local + peer, and broadcast to all 4 HC streams `[M, 8192]`!
/// Grid: (M, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_embed_add_broadcast_p2p_f16(
    local_in: *const u32,   // [M, 1024] u32
    peer_in: *const u32,    // [M, 1024] u32
    hc_out: *mut u32,       // [M, 4096] u32 (= [M, 4, 2048] f16)
    peer_flag: *const u32,
    expected_seq: u32,
    m: i32,
) {
    if tid_x() == 0 && !peer_flag.is_null() {
        while (ld_volatile_u32(peer_flag).wrapping_sub(expected_seq) as i16) < 0 {}
    }
    bar_sync();
    let row = ctaid_x() as i32;
    if row >= m {
        return;
    }
    let tid = tid_x() as usize;
    let in_off = (row as usize) * 1024 + tid * 4;
    let a = ldg_u4(local_in.add(in_off));
    let b = ldcg_u4(peer_in.add(in_off));
    let (a0, a1) = cvt_f16x2_to_f32x2(a[0]); let (b0, b1) = cvt_f16x2_to_f32x2(b[0]);
    let (a2, a3) = cvt_f16x2_to_f32x2(a[1]); let (b2, b3) = cvt_f16x2_to_f32x2(b[1]);
    let (a4, a5) = cvt_f16x2_to_f32x2(a[2]); let (b4, b5) = cvt_f16x2_to_f32x2(b[2]);
    let (a6, a7) = cvt_f16x2_to_f32x2(a[3]); let (b6, b7) = cvt_f16x2_to_f32x2(b[3]);
    let sum = [
        cvt_f32x2_to_f16x2(a0 + b0, a1 + b1),
        cvt_f32x2_to_f16x2(a2 + b2, a3 + b3),
        cvt_f32x2_to_f16x2(a4 + b4, a5 + b5),
        cvt_f32x2_to_f16x2(a6 + b6, a7 + b7),
    ];
    let out_base = (row as usize) * 4096 + tid * 4;
    stg_u4(hc_out.add(out_base), sum);
    stg_u4(hc_out.add(out_base + 1024), sum);
    stg_u4(hc_out.add(out_base + 2048), sum);
    stg_u4(hc_out.add(out_base + 3072), sum);
}

/// GroupedGemmaRMSNorm on `[M, 4, 2048]`.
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

/// FUSED TP=2 P2P Combine + GroupedGemmaRMSNorm with overflow-safe signed seq wait + system acquire fence.
/// Grid: (M, 4, 1), Block: (256, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_combine_rms_norm_p2p_f16(
    h_io: *mut u32,          // [M, 4096] u32 (in/out 4-stream HC state)
    xn_out: *mut u32,        // [M, 4096] u32 (normalized output; null to only combine, e.g. before PLE)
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
            while (ld_volatile_u32(peer_flag).wrapping_sub(expected_seq) as i16) < 0 {}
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

/// Elementwise post-op for non-Split-K prefill HC down GEMM (`M > 256`).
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

/// Fused Volta SM70 HMMA.884 HC Up-Projection + Sigmoid + 4-Stream Gated Mean for Prefill (`M >= 1`).
/// Bit-exact match with `linear_f16(down, w_up)` + `hc_up_sigmoid_mix_f16`:
/// caches `down[32, 256]` once in padded shared memory (`s_a[32][264]`, 528 B stride = 16,896 B),
/// double-buffers `w_up` across the 4 HC branches (`s_b[2][64][40]`, 80 B stride = 10,240 B),
/// and eliminates the `[M, 8192]` `hc_up_raw` HBM2 round-trip.
/// Grid: (ceil(M / 32), 32, 1), Block: (128, 1, 1), smem: 27136 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_up_mix_hmma_prefill(
    down: *const u16,      // [M, 256] f16
    w_up: *const u16,      // [8192, 256] f16
    xn: *const u16,        // [M, 8192] f16
    block_out: *mut u16,   // [M, 2048] f16
    m: i32,
) {
    if m <= 0 {
        return;
    }
    let m_u = m as usize;
    let block_m = (ctaid_x() as usize) * 32;
    let block_n = (ctaid_y() as usize) * 64;
    if block_n >= 2048 || block_m >= m_u {
        return;
    }

    const SA_STRIDE_B: u32 = 528; // 264 f16 * 2 B -> 0 bank conflicts
    const SB_STRIDE_B: u32 = 80;  // 40 f16 * 2 B  -> 0 bank conflicts
    const SX_STRIDE_B: u32 = 144; // 72 f16 * 2 B  -> 0 bank conflicts

    let sb = smem_base_u32();
    let s_a = sb;          // 16896 B
    let s_b0 = sb + 16896; //  5120 B
    let s_b1 = sb + 22016; //  5120 B (total 27136 B)

    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let warp_m = (warp >> 1) * 16;
    let warp_n = (warp & 1) * 32;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_frag_row = qp_m + group * 4 + t;
    let b_frag_row = qp_n + group * 4 + t;
    let a_row0 = s_a + (warp_m + a_frag_row) * SA_STRIDE_B;
    let b_row0 = (warp_n + b_frag_row) * SB_STRIDE_B;
    let b_row1 = b_row0 + 16 * SB_STRIDE_B;
    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;
    let r0 = warp_m + qp_m + r_base;
    let r1 = r0 + 2;

    // 1. Load down[block_m..+32, 0..256] once for all 4 HC branches.
    let mut it = 0u32;
    while it < 8 {
        let idx = tid + it * 128;
        let r = idx >> 5;
        let c_blk = idx & 31;
        let gm = block_m + (r as usize);
        let av = if gm < m_u {
            ldg_u4(down.add(gm * 256 + (c_blk as usize) * 8) as *const u32)
        } else {
            [0u32; 4]
        };
        sts_u4(s_a + r * SA_STRIDE_B + c_blk * 16, av);
        it += 1;
    }
    bar_sync();

    let lr0 = tid >> 2;
    let lc = (tid & 3) * 8;
    let lc_b = lc * 2;
    let st_b0 = lr0 * SB_STRIDE_B + lc_b;
    let st_b1 = (lr0 + 32) * SB_STRIDE_B + lc_b;

    let xr0 = tid >> 3;
    let xc = (tid & 7) * 8;
    let xc_b = xc * 2;

    let mut sum0 = [0.0f32; 8];
    let mut sum1 = [0.0f32; 8];

    // 2. Stream 4 HC branches s_br = 0..3 and accumulate sigmoid(round_f16(up)) * xn.
    let mut s_br = 0usize;
    while s_br < 4 {
        let w_base = w_up.add((s_br * 2048 + block_n) * 256);
        sts_u4(s_b0 + st_b0, ldg_u4(w_base.add((lr0 as usize) * 256 + (lc as usize)) as *const u32));
        sts_u4(s_b0 + st_b1, ldg_u4(w_base.add(((lr0 as usize) + 32) * 256 + (lc as usize)) as *const u32));
        bar_sync();

        let mut acc0 = [0.0f32; 8];
        let mut acc1 = [0.0f32; 8];
        let mut stage = 0u32;
        let mut k0 = 0usize;
        while k0 < 256 {
            let (cur_b, nxt_b) = if stage == 0 { (s_b0, s_b1) } else { (s_b1, s_b0) };
            let k_next = k0 + 32;
            let has_next = k_next < 256;
            let mut pb0 = [0u32; 4];
            let mut pb1 = [0u32; 4];
            if has_next {
                let gk = k_next + (lc as usize);
                pb0 = ldg_u4(w_base.add((lr0 as usize) * 256 + gk) as *const u32);
                pb1 = ldg_u4(w_base.add(((lr0 as usize) + 32) * 256 + gk) as *const u32);
            }
            let a_base = a_row0 + (k0 as u32) * 2;
            let mut kb_b = 0u32;
            while kb_b < 64 {
                let a0 = lds_u4(a_base + kb_b);
                let b0 = lds_u4(cur_b + b_row0 + kb_b);
                let b1 = lds_u4(cur_b + b_row1 + kb_b);
                acc0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc0);
                acc1 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc1);
                acc0 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b0[2], b0[3], acc0);
                acc1 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b1[2], b1[3], acc1);
                kb_b += 16;
            }
            if has_next {
                sts_u4(nxt_b + st_b0, pb0);
                sts_u4(nxt_b + st_b1, pb1);
            }
            bar_sync();
            stage ^= 1;
            k0 = k_next;
        }

        let x_col_base = s_br * 2048 + block_n + (xc as usize);
        let gm0 = block_m + (xr0 as usize);
        let gm1 = gm0 + 16;
        let xv0 = if gm0 < m_u { ldg_u4(xn.add(gm0 * 8192 + x_col_base) as *const u32) } else { [0u32; 4] };
        let xv1 = if gm1 < m_u { ldg_u4(xn.add(gm1 * 8192 + x_col_base) as *const u32) } else { [0u32; 4] };
        sts_u4(s_b0 + xr0 * SX_STRIDE_B + xc_b, xv0);
        sts_u4(s_b0 + (xr0 + 16) * SX_STRIDE_B + xc_b, xv1);
        bar_sync();

        macro_rules! mix_tile {
            ($sum:ident, $acc:ident, $cn:expr) => {{
                let c0_b = ($cn + c_base) * 2;
                let (x0, x1) = cvt_f16x2_to_f32x2(lds_u32(s_b0 + r0 * SX_STRIDE_B + c0_b));
                let (x4, x5) = cvt_f16x2_to_f32x2(lds_u32(s_b0 + r0 * SX_STRIDE_B + c0_b + 8));
                let (x2, x3) = cvt_f16x2_to_f32x2(lds_u32(s_b0 + r1 * SX_STRIDE_B + c0_b));
                let (x6, x7) = cvt_f16x2_to_f32x2(lds_u32(s_b0 + r1 * SX_STRIDE_B + c0_b + 8));
                $sum[0] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[0]))) * x0;
                $sum[1] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[1]))) * x1;
                $sum[2] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[2]))) * x2;
                $sum[3] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[3]))) * x3;
                $sum[4] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[4]))) * x4;
                $sum[5] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[5]))) * x5;
                $sum[6] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[6]))) * x6;
                $sum[7] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[7]))) * x7;
            }};
        }
        mix_tile!(sum0, acc0, warp_n + qp_n);
        mix_tile!(sum1, acc1, warp_n + 16 + qp_n);
        bar_sync();

        s_br += 1;
    }

    // 3. Coalesced 128-bit stg_u4 writeback of 0.25 * sum into block_out[M, 2048].
    let st_out = |sum: [f32; 8], cn: u32| {
        let c0_b = (cn + c_base) * 2;
        sts_u32(s_b0 + r0 * SX_STRIDE_B + c0_b, cvt_f32x2_to_f16x2(sum[0] * 0.25f32, sum[1] * 0.25f32));
        sts_u32(s_b0 + r0 * SX_STRIDE_B + c0_b + 8, cvt_f32x2_to_f16x2(sum[4] * 0.25f32, sum[5] * 0.25f32));
        sts_u32(s_b0 + r1 * SX_STRIDE_B + c0_b, cvt_f32x2_to_f16x2(sum[2] * 0.25f32, sum[3] * 0.25f32));
        sts_u32(s_b0 + r1 * SX_STRIDE_B + c0_b + 8, cvt_f32x2_to_f16x2(sum[6] * 0.25f32, sum[7] * 0.25f32));
    };
    st_out(sum0, warp_n + qp_n);
    st_out(sum1, warp_n + 16 + qp_n);
    bar_sync();

    let gm0 = block_m + (xr0 as usize);
    if gm0 < m_u {
        let v0 = lds_u4(s_b0 + xr0 * SX_STRIDE_B + xc_b);
        stg_u4(block_out.add(gm0 * 2048 + block_n + (xc as usize)) as *mut u32, v0);
    }
    let gm1 = gm0 + 16;
    if gm1 < m_u {
        let v1 = lds_u4(s_b0 + (xr0 + 16) * SX_STRIDE_B + xc_b);
        stg_u4(block_out.add(gm1 * 2048 + block_n + (xc as usize)) as *mut u32, v1);
    }
}

/// Fused Split-K Reduction + FP16 Round + Scale(0.25) + SiLU + Injection Sigmoid for HC down-proj.
/// Bit-exact match with `splitk_reduce_f32_to_f16` + `hc_split_silu_inj_f16` and `hc_down_silu_inj_m8_packed`!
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
    if m <= 0 || n_total <= 0 || k_splits <= 0 {
        return;
    }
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
    let v = cvt_f16_to_f32(cvt_f32_to_f16(sum)) * 0.25f32;
    if col < 256 {
        *down_out.add(row * 256 + col) = cvt_f32_to_f16(fast_silu(v));
    } else if !inj_out.is_null() {
        *inj_out.add(row * 4 + (col - 256)) = cvt_f32_to_f16(2.0f32 * fast_sigmoid(v));
    }
}

/// Fused Prefill `hc_rms_norm` + 4-col `w_inj` partial dot-product while `xn` is hot in registers!
/// Avoids reading `xn_buf` (`33.5 MB` at `M=2048`) for `w_inj` and eliminates the 20% wasted `ctaid_x=4` tile!
/// `w_inj` is `[4, 8192]` f16 (`64 KiB`, 100% L2-resident!); writes `[M, 4, 4]` f32 `inj_part` if non-null.
/// Grid: (M, 4, 1), Block: (256, 1, 1), smem: 128 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_rms_norm_inj_f16(
    x: *const u32,        // [M, 4096] u32 (= 8192 f16)
    w: *const u32,        // [4096] u32
    out: *mut u32,        // [M, 4096] u32
    w_inj: *const u32,    // [4, 4096] u32 (or null)
    inj_part: *mut f32,   // [M, 4, 4] f32 (or null)
    m: i32,
    eps: f32,
) {
    let row = ctaid_x() as i32;
    let stream = ctaid_y() as usize;
    let tid = tid_x() as usize;
    if row >= m {
        return;
    }
    let smem = dyn_smem_ptr() as *mut f32; // [32] f32 = 128 B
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
    if lane == 0 { *smem.add(warp) = ss; }
    bar_sync();
    if warp == 0 {
        let mut total = if lane < 8 { *smem.add(lane) } else { 0.0f32 };
        total = warp_reduce_sum(total);
        if lane == 0 { *smem = rsqrt_f32(total * (1.0f32 / 2048.0f32) + eps); }
    }
    bar_sync();
    let inv_rms = *smem;

    let (w0, w1) = cvt_f16x2_to_f32x2(wv[0]);
    let (w2, w3) = cvt_f16x2_to_f32x2(wv[1]);
    let (w4, w5) = cvt_f16x2_to_f32x2(wv[2]);
    let (w6, w7) = cvt_f16x2_to_f32x2(wv[3]);

    let yv = [
        cvt_f32x2_to_f16x2(x0 * inv_rms * (1.0f32 + w0), x1 * inv_rms * (1.0f32 + w1)),
        cvt_f32x2_to_f16x2(x2 * inv_rms * (1.0f32 + w2), x3 * inv_rms * (1.0f32 + w3)),
        cvt_f32x2_to_f16x2(x4 * inv_rms * (1.0f32 + w4), x5 * inv_rms * (1.0f32 + w5)),
        cvt_f32x2_to_f16x2(x6 * inv_rms * (1.0f32 + w6), x7 * inv_rms * (1.0f32 + w7)),
    ];
    stg_u4(out.add(off), yv);

    if !w_inj.is_null() && !inj_part.is_null() {
        let col_off = stream * 1024 + tid * 4;
        let d0 = warp_reduce_sum(dot8_u4_f32_exact(yv, ldg_u4(w_inj.add(0 * 4096 + col_off)), 0.0f32));
        let d1 = warp_reduce_sum(dot8_u4_f32_exact(yv, ldg_u4(w_inj.add(1 * 4096 + col_off)), 0.0f32));
        let d2 = warp_reduce_sum(dot8_u4_f32_exact(yv, ldg_u4(w_inj.add(2 * 4096 + col_off)), 0.0f32));
        let d3 = warp_reduce_sum(dot8_u4_f32_exact(yv, ldg_u4(w_inj.add(3 * 4096 + col_off)), 0.0f32));
        bar_sync();
        if lane == 0 {
            *smem.add(0 * 8 + warp) = d0;
            *smem.add(1 * 8 + warp) = d1;
            *smem.add(2 * 8 + warp) = d2;
            *smem.add(3 * 8 + warp) = d3;
        }
        bar_sync();
        if warp < 4 {
            let mut v = if lane < 8 { *smem.add(warp * 8 + lane) } else { 0.0f32 };
            v = warp_reduce_sum(v);
            if lane == 0 {
                *inj_part.add((row as usize) * 16 + stream * 4 + warp) = v;
            }
        }
    }
}

/// Fused Prefill `hc_combine_rms_norm_p2p` + 4-col `w_inj` partial dot-product while `xn` is hot in registers!
/// Grid: (M, 4, 1), Block: (256, 1, 1), smem: 128 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_combine_rms_norm_inj_p2p_f16(
    h_io: *mut u32,
    xn_out: *mut u32,
    local_blk: *const u32,
    peer_blk: *const u32,
    inj: *const u16,
    norm_w: *const u32,
    w_inj: *const u32,    // [4, 4096] u32 (or null)
    inj_part: *mut f32,   // [M, 4, 4] f32 (or null)
    peer_flag: *const u32,
    expected_seq: u32,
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
            while (ld_volatile_u32(peer_flag).wrapping_sub(expected_seq) as i16) < 0 {}
        }
        bar_sync();
    }

    let h_off = (row as usize) * 4096 + stream * 1024 + tid * 4;
    let b_off = (row as usize) * 1024 + tid * 4;
    let hv = ldg_u4(h_io.add(h_off));
    let lv = ldg_u4(local_blk.add(b_off));
    let pv = if !peer_blk.is_null() { ldcg_u4(peer_blk.add(b_off)) } else { [0u32; 4] };
    let inj_s = cvt_f16_to_f32(*inj.add((row as usize) * 4 + stream));

    let (h0, h1) = cvt_f16x2_to_f32x2(hv[0]); let (l0, l1) = cvt_f16x2_to_f32x2(lv[0]); let (p0, p1) = cvt_f16x2_to_f32x2(pv[0]);
    let (h2, h3) = cvt_f16x2_to_f32x2(hv[1]); let (l2, l3) = cvt_f16x2_to_f32x2(lv[1]); let (p2, p3) = cvt_f16x2_to_f32x2(pv[1]);
    let (h4, h5) = cvt_f16x2_to_f32x2(hv[2]); let (l4, l5) = cvt_f16x2_to_f32x2(lv[2]); let (p4, p5) = cvt_f16x2_to_f32x2(pv[2]);
    let (h6, h7) = cvt_f16x2_to_f32x2(hv[3]); let (l6, l7) = cvt_f16x2_to_f32x2(lv[3]); let (p6, p7) = cvt_f16x2_to_f32x2(pv[3]);

    let nh0 = cvt_f32x2_to_f16x2(h0 + inj_s * (l0 + p0), h1 + inj_s * (l1 + p1));
    let nh1 = cvt_f32x2_to_f16x2(h2 + inj_s * (l2 + p2), h3 + inj_s * (l3 + p3));
    let nh2 = cvt_f32x2_to_f16x2(h4 + inj_s * (l4 + p4), h5 + inj_s * (l5 + p5));
    let nh3 = cvt_f32x2_to_f16x2(h6 + inj_s * (l6 + p6), h7 + inj_s * (l7 + p7));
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
    if lane == 0 { *smem.add(warp) = ss; }
    bar_sync();
    if warp == 0 {
        let mut total = if lane < 8 { *smem.add(lane) } else { 0.0f32 };
        total = warp_reduce_sum(total);
        if lane == 0 { *smem = rsqrt_f32(total * (1.0f32 / 2048.0f32) + eps); }
    }
    bar_sync();
    let inv_rms = *smem;

    let (w0, w1) = cvt_f16x2_to_f32x2(wv[0]);
    let (w2, w3) = cvt_f16x2_to_f32x2(wv[1]);
    let (w4, w5) = cvt_f16x2_to_f32x2(wv[2]);
    let (w6, w7) = cvt_f16x2_to_f32x2(wv[3]);

    let yv = [
        cvt_f32x2_to_f16x2(r0 * inv_rms * (1.0f32 + w0), r1 * inv_rms * (1.0f32 + w1)),
        cvt_f32x2_to_f16x2(r2 * inv_rms * (1.0f32 + w2), r3 * inv_rms * (1.0f32 + w3)),
        cvt_f32x2_to_f16x2(r4 * inv_rms * (1.0f32 + w4), r5 * inv_rms * (1.0f32 + w5)),
        cvt_f32x2_to_f16x2(r6 * inv_rms * (1.0f32 + w6), r7 * inv_rms * (1.0f32 + w7)),
    ];
    stg_u4(xn_out.add(h_off), yv);

    if !w_inj.is_null() && !inj_part.is_null() {
        let col_off = stream * 1024 + tid * 4;
        let d0 = warp_reduce_sum(dot8_u4_f32_exact(yv, ldg_u4(w_inj.add(0 * 4096 + col_off)), 0.0f32));
        let d1 = warp_reduce_sum(dot8_u4_f32_exact(yv, ldg_u4(w_inj.add(1 * 4096 + col_off)), 0.0f32));
        let d2 = warp_reduce_sum(dot8_u4_f32_exact(yv, ldg_u4(w_inj.add(2 * 4096 + col_off)), 0.0f32));
        let d3 = warp_reduce_sum(dot8_u4_f32_exact(yv, ldg_u4(w_inj.add(3 * 4096 + col_off)), 0.0f32));
        bar_sync();
        if lane == 0 {
            *smem.add(0 * 8 + warp) = d0;
            *smem.add(1 * 8 + warp) = d1;
            *smem.add(2 * 8 + warp) = d2;
            *smem.add(3 * 8 + warp) = d3;
        }
        bar_sync();
        if warp < 4 {
            let mut v = if lane < 8 { *smem.add(warp * 8 + lane) } else { 0.0f32 };
            v = warp_reduce_sum(v);
            if lane == 0 {
                *inj_part.add((row as usize) * 16 + stream * 4 + warp) = v;
            }
        }
    }
}

/// 1-Launch Fused HC Down-Projection + FP16-Round * 0.25 + SiLU + Injection Partial Reduction (`N=256, K=8192`)!
/// `BM=64, BN=128, BK=32`, M-major `Grid: (ceil(M/64), 2, 1)` + streaming `ldcs_u4` on `xn` so each
/// `2.0 MiB` half of `w_down` stays 100% L2-pinned! Reads `xn` ONLY 2x (vs 3-5x before!), 2 CTAs/SM!
/// Grid: (ceil(M / 64), 2, 1), Block: (256, 1, 1), smem: 30720 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_down_silu_hmma_64x128(
    xn: *const u16,       // [M, 8192] f16
    w_down: *const u16,   // [256, 8192] f16
    down_out: *mut u16,   // [M, 256] f16
    inj_part: *const f32, // [M, 4, 4] f32 (or null)
    inj_out: *mut u16,    // [M, 4] f16 (or null)
    m: i32,
) {
    const STRIDE_B: u32 = 80;
    const SA_STAGE_B: u32 = 64 * STRIDE_B;  //  5120 B
    const SB_STAGE_B: u32 = 128 * STRIDE_B; // 10240 B

    let sb = smem_base_u32();
    let as0 = sb;
    let bs0 = sb + SA_STAGE_B;
    let as1 = sb + SA_STAGE_B + SB_STAGE_B;
    let bs1 = sb + 2 * SA_STAGE_B + SB_STAGE_B;

    let m_u = m as usize;
    let block_m = (ctaid_x() as usize) * 64;
    let block_n = (ctaid_y() as usize) * 128;
    if block_m >= m_u || block_n >= 256 {
        return;
    }

    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let warp_m = (warp >> 2) * 32; // 0, 32
    let warp_n = (warp & 3) * 32;  // 0, 32, 64, 96

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row0 = (warp_m + qp_m + group * 4 + t) * STRIDE_B;
    let a_row1 = a_row0 + 16 * STRIDE_B;
    let b_row0 = (warp_n + qp_n + group * 4 + t) * STRIDE_B;
    let b_row1 = b_row0 + 16 * STRIDE_B;

    let mut acc00 = [0.0f32; 8]; let mut acc01 = [0.0f32; 8];
    let mut acc10 = [0.0f32; 8]; let mut acc11 = [0.0f32; 8];

    let ar = tid >> 2;        // 0..63
    let ac = (tid & 3) * 8;
    let st_a = ar * STRIDE_B + ac * 2;
    let gm_a = block_m + (ar as usize);
    let mut ap = if gm_a < m_u { xn.add(gm_a * 8192 + (ac as usize)) } else { core::ptr::null() };

    let st_b0 = ar * STRIDE_B + ac * 2;
    let st_b1 = (ar + 64) * STRIDE_B + ac * 2;
    let mut bp0 = w_down.add((block_n + (ar as usize)) * 8192 + (ac as usize));
    let mut bp1 = bp0.add(64 * 8192);

    sts_u4(as0 + st_a, if !ap.is_null() { ldcs_u4(ap as *const u32) } else { [0u32; 4] });
    sts_u4(bs0 + st_b0, ldg_u4(bp0 as *const u32));
    sts_u4(bs0 + st_b1, ldg_u4(bp1 as *const u32));
    bar_sync();

    let mut stage = 0u32;
    let mut k0 = 0usize;
    while k0 < 8192 {
        let (cur_a, cur_b, nxt_a, nxt_b) = if stage == 0 { (as0, bs0, as1, bs1) } else { (as1, bs1, as0, bs0) };
        let k_next = k0 + 32;
        let has_next = k_next < 8192;
        let mut pa = [0u32; 4]; let mut pb0 = [0u32; 4]; let mut pb1 = [0u32; 4];
        if has_next {
            if !ap.is_null() { ap = ap.add(32); pa = ldcs_u4(ap as *const u32); }
            bp0 = bp0.add(32); bp1 = bp1.add(32);
            pb0 = ldg_u4(bp0 as *const u32);
            pb1 = ldg_u4(bp1 as *const u32);
        }
        let mut kb_b = 0u32;
        while kb_b < 64 {
            let b0 = lds_u4(cur_b + b_row0 + kb_b);
            let b1 = lds_u4(cur_b + b_row1 + kb_b);
            let a0 = lds_u4(cur_a + a_row0 + kb_b);
            let a1 = lds_u4(cur_a + a_row1 + kb_b);
            acc00 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc01);
            acc10 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b0[0], b0[1], acc10);
            acc11 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b1[0], b1[1], acc11);
            acc00 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b0[2], b0[3], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b1[2], b1[3], acc01);
            acc10 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b0[2], b0[3], acc10);
            acc11 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b1[2], b1[3], acc11);
            kb_b += 16;
        }
        if has_next {
            sts_u4(nxt_a + st_a, pa);
            sts_u4(nxt_b + st_b0, pb0);
            sts_u4(nxt_b + st_b1, pb1);
            bar_sync();
        }
        stage ^= 1;
        k0 = k_next;
    }

    // Fused exact FP16-rounded * 0.25 + SiLU epilogue via s_out[64][136] f16 (17408 B <= 30720 B)!
    bar_sync();
    const SO_B: u32 = 272;
    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;
    #[inline(always)]
    unsafe fn silu_h(v: f32) -> f32 {
        fast_silu(cvt_f16_to_f32(cvt_f32_to_f16(v)) * 0.25f32)
    }
    let st_tile = |acc: [f32; 8], rm: u32, cn: u32| {
        let r0 = rm + r_base; let r1 = r0 + 2;
        let c0 = (cn + c_base) * 2;
        sts_u32(sb + r0 * SO_B + c0, cvt_f32x2_to_f16x2(silu_h(acc[0]), silu_h(acc[1])));
        sts_u32(sb + r0 * SO_B + c0 + 8, cvt_f32x2_to_f16x2(silu_h(acc[4]), silu_h(acc[5])));
        sts_u32(sb + r1 * SO_B + c0, cvt_f32x2_to_f16x2(silu_h(acc[2]), silu_h(acc[3])));
        sts_u32(sb + r1 * SO_B + c0 + 8, cvt_f32x2_to_f16x2(silu_h(acc[6]), silu_h(acc[7])));
    };
    st_tile(acc00, warp_m + qp_m, warp_n + qp_n);
    st_tile(acc01, warp_m + qp_m, warp_n + 16 + qp_n);
    st_tile(acc10, warp_m + 16 + qp_m, warp_n + qp_n);
    st_tile(acc11, warp_m + 16 + qp_m, warp_n + 16 + qp_n);
    bar_sync();

    let oc = (tid & 15) * 8;
    let gn = block_n + (oc as usize);
    let mut step = 0u32;
    while step < 4 {
        let r = (tid >> 4) + step * 16;
        let gm = block_m + (r as usize);
        if gm < m_u {
            let v = lds_u4(sb + r * SO_B + oc * 2);
            stg_u4((down_out as *mut u32).add((gm * 256 + gn) >> 1), v);
        }
        step += 1;
    }

    if ctaid_y() == 0 && !inj_part.is_null() && !inj_out.is_null() {
        let r = (tid >> 2) as usize; // 0..63
        let c = (tid & 3) as usize;  // 0..3
        let gm = block_m + r;
        if gm < m_u {
            let base = gm * 16 + c;
            let sum = *inj_part.add(base)
                + *inj_part.add(base + 4)
                + *inj_part.add(base + 8)
                + *inj_part.add(base + 12);
            let v = cvt_f16_to_f32(cvt_f32_to_f16(sum)) * 0.25f32;
            *inj_out.add(gm * 4 + c) = cvt_f32_to_f16(2.0f32 * fast_sigmoid(v));
        }
    }
}

/// Fused Split-K Reduction for exact `N = 256` HC down-proj + `inj_part[M, 4, 4]` -> `inj_out[M, 4]`.
/// Grid: (M, 1, 1), Block: (288, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_down_reduce_silu_inj_part_f16(
    split_in: *const f32, // [k_splits, M, 256]
    down_out: *mut u16,   // [M, 256]
    inj_part: *const f32, // [M, 4, 4] (or null)
    inj_out: *mut u16,    // [M, 4] (or null)
    m: i32,
    k_splits: i32,
) {
    if m <= 0 || k_splits <= 0 {
        return;
    }
    let row = ctaid_x() as usize;
    let col = tid_x() as usize;
    let m_u = m as usize;
    if row >= m_u {
        return;
    }
    if col < 256 {
        let stride = m_u * 256;
        let ks = k_splits as usize;
        let off = row * 256 + col;
        let mut sum = 0.0f32;
        let mut s = 0usize;
        while s < ks {
            sum += *split_in.add(s * stride + off);
            s += 1;
        }
        let v = cvt_f16_to_f32(cvt_f32_to_f16(sum)) * 0.25f32;
        *down_out.add(off) = cvt_f32_to_f16(fast_silu(v));
    } else if col < 260 && !inj_part.is_null() && !inj_out.is_null() {
        let c = col - 256;
        let base = row * 16 + c;
        let sum = *inj_part.add(base)
            + *inj_part.add(base + 4)
            + *inj_part.add(base + 8)
            + *inj_part.add(base + 12);
        let v = cvt_f16_to_f32(cvt_f32_to_f16(sum)) * 0.25f32;
        *inj_out.add(row * 4 + c) = cvt_f32_to_f16(2.0f32 * fast_sigmoid(v));
    }
}

// ============================================================================
// Pure-Rust SM70 HMMA.884 Tile-Swizzled Packed HyperConnection Kernels (~800 GB/s!)
// ============================================================================

#[inline(always)]
fn hc_m8_slot_to_col16(slot: usize) -> usize {
    (slot & 3) | ((slot & 4) << 1) | ((slot & 8) >> 1)
}

/// Pack `[260, 8192]` (or `[256, 8192]`) FP16 `w_down_inj` into `[33, 512, 8, 16]` FP16.
/// Grid: (528, 1, 1), Block: (256, 1, 1).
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
    let dst_off = idx * 8;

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
/// Grid: (512, 1, 1), Block: (256, 1, 1).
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

/// Packed HMMA.884 HC Down-Projection + SiLU + Block Injection for `M <= 8`.
/// Padded `partials[32, 72]` (`row_stride = 9, split_stride = 72`) forms a 32-lane bank bijection (0 bank conflicts).
/// Grid: (33, 2, 1) (or (32, 2, 1) when `out_inj == null`), Block: (256, 1, 1), smem: 9232 bytes.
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
    const ROW_STRIDE: usize = 9;
    const SPLIT_STRIDE: usize = 72; // 8 * 9 -> 32-lane bank bijection
    let smem = dyn_smem_ptr();
    let partials = smem as *mut f32;            // [32, 72] f32 = 9216 B
    let s_is_last = smem.add(9216) as *mut i32; // 4 B (<= 9232 B)

    let tid = tid_x() as usize;
    let lane = tid & 31;
    let warp = tid >> 5;
    let quad = (lane >> 2) & 3;
    let split = warp * 4 + quad;                // 0..31
    let slot = (lane & 3) | ((lane & 16) >> 2); // 0..7
    let row = (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 };
    let tile = ctaid_x() as usize;              // 0..32
    let sz = ctaid_y() as usize;                // 0..1
    let is_inj = tile == 32;
    let m_u = m as usize;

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
            *partials.add(split * SPLIT_STRIDE + out_row * ROW_STRIDE + out_col) = acc0[$i] + acc1[$i];
        }};
    }
    store_p!(0); store_p!(1); store_p!(2); store_p!(3);
    store_p!(4); store_p!(5); store_p!(6); store_p!(7);
    bar_sync();

    if tid < m_u * 8 {
        let rr = tid >> 3;
        let cc = tid & 7;
        let p_off = rr * ROW_STRIDE + cc;
        let mut sum = 0.0f32;
        let mut s = 0usize;
        while s < 32 {
            sum += *partials.add(s * SPLIT_STRIDE + p_off);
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

/// Packed HMMA.884 HC Up-Projection + Sigmoid + 4-Stream Gated Mean for `M <= 8`.
/// Padded `s_part[16, 144]` (`row_stride = 17, split_stride = 144`) forms a 32-lane bank bijection + 128-bit `stg_u4` writeback.
/// Grid: (128, 1, 1), Block: (256, 1, 1), smem: 9472 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_up_mix_m8_packed(
    lora: *const u32,         // [M, 128] u32 (= 256 f16)
    w_up_packed: *const u32,  // [128 * 4 * 16 * 16 * 8] u32
    x_normed: *const u16,     // [M, 8192] f16
    out_hidden: *mut u16,     // [M, 2048] f16
    m: i32,
) {
    const ROW_STRIDE: usize = 17;
    const SPLIT_STRIDE: usize = 144; // 144 % 32 == 16 -> 0 bank conflicts
    const BR_STRIDE: usize = 4 * SPLIT_STRIDE; // 576
    let smem = dyn_smem_ptr();
    let s_part = smem as *mut f32;          // [16, 144] f32 = 9216 B
    let s_out = smem.add(9216) as *mut u16; // [8, 16] f16 = 256 B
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
    let m_u = if m > 0 { m as usize } else { 0 };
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
    let pbase = (b * 4 + split) * SPLIT_STRIDE + tile_quad * 8;
    macro_rules! store_p {
        ($i:expr) => {{
            let out_row = ($i & 2) + if (lane & 16) != 0 { 4 } else { 0 } + (lane & 1);
            let out_col = ($i & 1) | (((lane >> 1) & 1) << 1) | (($i >> 2) << 2);
            *s_part.add(pbase + out_row * ROW_STRIDE + out_col) = acc0[$i] + acc1[$i];
        }};
    }
    store_p!(0); store_p!(1); store_p!(2); store_p!(3);
    store_p!(4); store_p!(5); store_p!(6); store_p!(7);
    bar_sync();

    if tid < m_u * 16 {
        let rr = tid >> 4;
        let cc = tid & 15;
        let rc_off = rr * ROW_STRIDE + cc;
        let gcol = tile_idx * 16 + cc;
        let mut sum = 0.0f32;
        let mut br = 0usize;
        while br < 4 {
            let off = br * BR_STRIDE + rc_off;
            let gb = *s_part.add(off)
                   + *s_part.add(off + SPLIT_STRIDE)
                   + *s_part.add(off + 2 * SPLIT_STRIDE)
                   + *s_part.add(off + 3 * SPLIT_STRIDE);
            let xb = cvt_f16_to_f32(*x_normed.add((rr * 4 + br) * 2048 + gcol));
            sum += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16(gb))) * xb;
            br += 1;
        }
        *s_out.add(tid) = cvt_f32_to_f16(sum * 0.25f32);
    }
    bar_sync();

    if tid < m_u * 2 {
        let rr = tid >> 1;
        let half = tid & 1;
        let src = (s_out as *const u32).add(rr * 8 + half * 4);
        let packed = [*src, *src.add(1), *src.add(2), *src.add(3)];
        let dst_off = (rr * 2048 + tile_idx * 16 + half * 8) >> 1;
        stg_u4((out_hidden as *mut u32).add(dst_off), packed);
    }
}

/// Zero-Atomic 260-CTA Direct-Weight HC Down-Projection + FP16-Round * 0.25 + SiLU + Injection for `M <= 8`.
/// Eliminates the 66-CTA SM underutilization (14 idle SMs), global `atomic_add`, and `2x threadfence()`
/// of `hc_down_silu_inj_m8_packed`, running at ~800+ GB/s HBM2 with exact FP32 accumulation!
/// Grid: (260, 1, 1) (or (256, 1, 1) if `out_inj == null`), Block: (256, 1, 1), smem: 256 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_down_silu_inj_fast_m8(
    x_normed: *const u32,    // [M, 4096] u32 (= [M, 8192] f16)
    w_down_inj: *const u32,  // [260 or 256, 4096] u32 (= [260, 8192] f16)
    out_lora: *mut u16,      // [M, 256] f16
    out_inj: *mut u16,       // [M, 4] f16 (or null)
    m: i32,
) {
    let col = ctaid_x() as usize; // 0..259
    let tid = tid_x() as usize;   // 0..255
    let warp = tid >> 5;          // 0..7
    let lane = tid & 31;          // 0..31
    let m_u = if m > 0 { m as usize } else { 0 };
    if m_u == 0 {
        return;
    }
    let smem = dyn_smem_ptr() as *mut f32; // [8, 8] f32 = 256 B
    let w_row = w_down_inj.add(col * 4096);
    let o0 = tid * 4;
    let o1 = o0 + 1024;
    let o2 = o0 + 2048;
    let o3 = o0 + 3072;

    if m_u == 1 {
        let w0 = ldcs_u4(w_row.add(o0));
        let w1 = ldcs_u4(w_row.add(o1));
        let x0 = ldg_u4(x_normed.add(o0));
        let x1 = ldg_u4(x_normed.add(o1));
        let mut a0 = dot8_u4_f32_exact(x0, w0, 0.0f32);
        a0 = dot8_u4_f32_exact(x1, w1, a0);
        let w2 = ldcs_u4(w_row.add(o2));
        let w3 = ldcs_u4(w_row.add(o3));
        let x2 = ldg_u4(x_normed.add(o2));
        let x3 = ldg_u4(x_normed.add(o3));
        a0 = dot8_u4_f32_exact(x2, w2, a0);
        a0 = dot8_u4_f32_exact(x3, w3, a0);
        let ws = warp_reduce_sum(a0);
        if lane == 0 {
            *smem.add(warp) = ws;
        }
        bar_sync();
        if tid == 0 {
            let tot = *smem + *smem.add(1) + *smem.add(2) + *smem.add(3)
                    + *smem.add(4) + *smem.add(5) + *smem.add(6) + *smem.add(7);
            let scaled = cvt_f16_to_f32(cvt_f32_to_f16(tot)) * 0.25f32;
            if col < 256 {
                *out_lora.add(col) = cvt_f32_to_f16(fast_silu(scaled));
            } else if !out_inj.is_null() {
                *out_inj.add(col - 256) = cvt_f32_to_f16(2.0f32 * fast_sigmoid(scaled));
            }
        }
        return;
    }

    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    macro_rules! do_half {
        ($oa:expr, $ob:expr) => {{
            let wa = ldcs_u4(w_row.add($oa));
            let wb = ldcs_u4(w_row.add($ob));
            if m_u > 0 { a0 = dot8_u4_f32_exact(ldg_u4(x_normed.add(0 * 4096 + $oa)), wa, a0); a0 = dot8_u4_f32_exact(ldg_u4(x_normed.add(0 * 4096 + $ob)), wb, a0); }
            if m_u > 1 { a1 = dot8_u4_f32_exact(ldg_u4(x_normed.add(1 * 4096 + $oa)), wa, a1); a1 = dot8_u4_f32_exact(ldg_u4(x_normed.add(1 * 4096 + $ob)), wb, a1); }
            if m_u > 2 { a2 = dot8_u4_f32_exact(ldg_u4(x_normed.add(2 * 4096 + $oa)), wa, a2); a2 = dot8_u4_f32_exact(ldg_u4(x_normed.add(2 * 4096 + $ob)), wb, a2); }
            if m_u > 3 { a3 = dot8_u4_f32_exact(ldg_u4(x_normed.add(3 * 4096 + $oa)), wa, a3); a3 = dot8_u4_f32_exact(ldg_u4(x_normed.add(3 * 4096 + $ob)), wb, a3); }
            if m_u > 4 { a4 = dot8_u4_f32_exact(ldg_u4(x_normed.add(4 * 4096 + $oa)), wa, a4); a4 = dot8_u4_f32_exact(ldg_u4(x_normed.add(4 * 4096 + $ob)), wb, a4); }
            if m_u > 5 { a5 = dot8_u4_f32_exact(ldg_u4(x_normed.add(5 * 4096 + $oa)), wa, a5); a5 = dot8_u4_f32_exact(ldg_u4(x_normed.add(5 * 4096 + $ob)), wb, a5); }
            if m_u > 6 { a6 = dot8_u4_f32_exact(ldg_u4(x_normed.add(6 * 4096 + $oa)), wa, a6); a6 = dot8_u4_f32_exact(ldg_u4(x_normed.add(6 * 4096 + $ob)), wb, a6); }
            if m_u > 7 { a7 = dot8_u4_f32_exact(ldg_u4(x_normed.add(7 * 4096 + $oa)), wa, a7); a7 = dot8_u4_f32_exact(ldg_u4(x_normed.add(7 * 4096 + $ob)), wb, a7); }
        }};
    }
    do_half!(o0, o1);
    do_half!(o2, o3);

    macro_rules! wr {
        ($i:expr, $a:expr) => {
            if m_u > $i {
                let s = warp_reduce_sum($a);
                if lane == 0 {
                    *smem.add($i * 8 + warp) = s;
                }
            }
        };
    }
    wr!(0, a0); wr!(1, a1); wr!(2, a2); wr!(3, a3);
    wr!(4, a4); wr!(5, a5); wr!(6, a6); wr!(7, a7);
    bar_sync();

    if tid < m_u {
        let base = tid * 8;
        let tot = *smem.add(base) + *smem.add(base + 1) + *smem.add(base + 2) + *smem.add(base + 3)
                + *smem.add(base + 4) + *smem.add(base + 5) + *smem.add(base + 6) + *smem.add(base + 7);
        let scaled = cvt_f16_to_f32(cvt_f32_to_f16(tot)) * 0.25f32;
        if col < 256 {
            *out_lora.add(tid * 256 + col) = cvt_f32_to_f16(fast_silu(scaled));
        } else if !out_inj.is_null() {
            *out_inj.add(tid * 4 + (col - 256)) = cvt_f32_to_f16(2.0f32 * fast_sigmoid(scaled));
        }
    }
}

/// Pack `[8192, 256]` FP16 `w_up` into `[256, 4, 16, 8, 16]` FP16 for 256-CTA wave-balanced HMMA.884!
/// Grid: (512, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_pack_m8_up_bn8_f16(
    w_up: *const u32,       // [8192, 128] u32 (= [4, 2048, 256] f16)
    dst_packed: *mut u32,   // [256 * 4 * 16 * 8 * 8] u32
) {
    let idx = (ctaid_x() as usize) * 256 + (tid_x() as usize);
    if idx >= 131_072 {
        return;
    }
    let slot = idx & 7;             // 0..7
    let group = (idx >> 3) & 15;    // 0..15
    let b = (idx >> 7) & 3;         // 0..3
    let tile_idx = idx >> 9;        // 0..255
    let src = w_up.add((b * 2048 + tile_idx * 8 + slot) * 128 + group * 8);
    let dst_off = idx * 8;
    stg_u4(dst_packed.add(dst_off), ldg_u4(src));
    stg_u4(dst_packed.add(dst_off + 4), ldg_u4(src.add(4)));
}

/// Wave-Balanced 256-CTA (`3.2 CTAs/SM`!) Packed HMMA.884 HC Up-Projection + Sigmoid + 4-Stream Mix for `M <= 8`.
/// Eliminates the 128-CTA 2x tail-wave imbalance of `hc_up_mix_m8_packed` while keeping full HMMA.884 throughput!
/// Grid: (256, 1, 1), Block: (128, 1, 1), smem: 4736 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_up_mix_m8_packed_bn8(
    lora: *const u32,         // [M, 128] u32 (= 256 f16)
    w_up_packed: *const u32,  // [256 * 4 * 16 * 8 * 8] u32
    x_normed: *const u16,     // [M, 8192] f16
    out_hidden: *mut u16,     // [M, 2048] f16
    m: i32,
) {
    const ROW_STRIDE: usize = 9;
    const SPLIT_STRIDE: usize = 72;   // 8 * 9 -> 32-lane bank bijection (0 bank conflicts!)
    const BR_STRIDE: usize = 4 * SPLIT_STRIDE; // 288
    let smem = dyn_smem_ptr();
    let s_part = smem as *mut f32;          // [16, 72] f32 = 4608 B
    let s_out = smem.add(4608) as *mut u16; // [8, 8] f16 = 128 B
    let tid = tid_x() as usize;
    let lane = tid & 31;
    let b = tid >> 5;                           // 0..3 == branch!
    let split = (lane >> 2) & 3;                // 0..3 == K-split!
    let slot = (lane & 3) | ((lane & 16) >> 2); // 0..7
    let row = (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 };
    let tile_idx = ctaid_x() as usize;          // 0..255
    let m_u = if m > 0 { m as usize } else { 0 };
    let begin = split * 4;

    let has_row = row < m_u;
    let x_row = if has_row { lora.add(row * 128) } else { lora };
    let wb_base = (tile_idx * 4 + b) * 16;

    let mut acc0 = [0.0f32; 8];
    let mut acc1 = [0.0f32; 8];

    let mut wp = w_up_packed.add(((wb_base + begin) * 8 + slot) * 8);
    let mut xp = x_row.add(begin * 8);
    let mut w0 = ldcs_u4(wp);
    let mut w1 = ldcs_u4(wp.add(4));
    let (mut a0, mut a1) = if has_row { (ldg_u4(xp), ldg_u4(xp.add(4))) } else { ([0u32; 4], [0u32; 4]) };
    let mut ki = 0usize;
    while ki < 3 {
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

    let pbase = (b * 4 + split) * SPLIT_STRIDE;
    macro_rules! store_p {
        ($i:expr) => {{
            let out_row = ($i & 2) + if (lane & 16) != 0 { 4 } else { 0 } + (lane & 1);
            let out_col = ($i & 1) | (((lane >> 1) & 1) << 1) | (($i >> 2) << 2);
            *s_part.add(pbase + out_row * ROW_STRIDE + out_col) = acc0[$i] + acc1[$i];
        }};
    }
    store_p!(0); store_p!(1); store_p!(2); store_p!(3);
    store_p!(4); store_p!(5); store_p!(6); store_p!(7);
    bar_sync();

    if tid < m_u * 8 {
        let rr = tid >> 3;
        let cc = tid & 7;
        let rc_off = rr * ROW_STRIDE + cc;
        let gcol = tile_idx * 8 + cc;
        let mut sum = 0.0f32;
        let mut br = 0usize;
        while br < 4 {
            let off = br * BR_STRIDE + rc_off;
            let gb = *s_part.add(off)
                   + *s_part.add(off + SPLIT_STRIDE)
                   + *s_part.add(off + 2 * SPLIT_STRIDE)
                   + *s_part.add(off + 3 * SPLIT_STRIDE);
            let xb = cvt_f16_to_f32(*x_normed.add((rr * 4 + br) * 2048 + gcol));
            sum += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16(gb))) * xb;
            br += 1;
        }
        *s_out.add(tid) = cvt_f32_to_f16(sum * 0.25f32);
    }
    bar_sync();

    if tid < m_u {
        let src = (s_out as *const u32).add(tid * 4);
        let packed = [*src, *src.add(1), *src.add(2), *src.add(3)];
        let dst_off = (tid * 2048 + tile_idx * 8) >> 1;
        stg_u4((out_hidden as *mut u32).add(dst_off), packed);
    }
}

// ============================================================================
// Wave 2 High-Throughput XOR-Swizzled SM70 Prefill HC Kernels (0 Bank Conflicts!)
// ============================================================================

#[inline(always)]
fn hc_swz64_b(row: u32) -> u32 {
    (((row >> 1) & 1) | ((row >> 2) & 2)) << 4
}

#[inline(always)]
fn hc_swz128_c16(row: u32) -> u32 {
    (row & 3) | ((row >> 1) & 4)
}

/// High-Throughput `64x64` XOR-Swizzled Fused HC Up-Projection + Sigmoid + 4-Stream Mix (`carve100` -> 2 CTAs/SM!).
/// 2x arithmetic intensity (half the `w_up` reads vs `32x64`), ZERO bank conflicts on `LDS.128`/`STS.128`,
/// streaming `ldcs_u4` on `xn` (keeps `w_up` L2-pinned!), overlapped `xn` + next-branch `w_up` prefetch!
/// Grid: (ceil(M / 64), 32, 1), Block: (128, 1, 1), smem: 40960 bytes (set_preferred_smem_carveout(100)).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_up_mix_hmma_64x64_v2(
    down: *const u16,      // [M, 256] f16
    w_up: *const u16,      // [8192, 256] f16
    xn: *const u16,        // [M, 8192] f16
    block_out: *mut u16,   // [M, 2048] f16
    m: i32,
) {
    if m <= 0 {
        return;
    }
    let m_u = m as usize;
    let block_m = (ctaid_x() as usize) * 64;
    let block_n = (ctaid_y() as usize) * 64;
    if block_m >= m_u || block_n >= 2048 {
        return;
    }

    // SMEM layout (40,960 B -> 2 CTAs/SM with carve100!):
    //   s_a:  8 tiles of [64][32] f16 XOR-swizzled = 8 * 4096 = 32768 B @ 0
    //   s_b0: [64][32] f16 XOR-swizzled = 4096 B @ 32768
    //   s_b1: [64][32] f16 XOR-swizzled = 4096 B @ 36864
    //   s_x / s_out overlays s_b0 + s_b1 = 8192 B ([64][64] f16 XOR-swizzled, 128 B/row)!
    let sb = smem_base_u32();
    let s_a = sb;
    let s_b0 = sb + 32768;
    let s_b1 = sb + 36864;

    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let warp_m = (warp >> 1) * 32; // 0, 32
    let warp_n = (warp & 1) * 32;  // 0, 32
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row = warp_m + qp_m + group * 4 + t;
    let b_row = warp_n + qp_n + group * 4 + t;
    let a_row_b = a_row * 64;
    let b_row_b = b_row * 64;
    let a_swz = hc_swz64_b(a_row);
    let b_swz = hc_swz64_b(b_row);

    // 1. Load down[block_m..+64, 0..256] once into 8 XOR-swizzled [64][32] tiles (16 loads/thread).
    {
        let mut it = 0u32;
        while it < 16 {
            let idx = tid + it * 128; // 0..2047 (64 rows * 32 u4 chunks)
            let r = idx >> 5;         // 0..63
            let c8 = idx & 31;        // 0..31 (8 f16 each)
            let kt = c8 >> 2;         // 0..7 (32-f16 K-tile)
            let kc_b = (c8 & 3) << 4; // 0, 16, 32, 48
            let gm = block_m + (r as usize);
            let av = if gm < m_u {
                ldg_u4(down.add(gm * 256 + (c8 as usize) * 8) as *const u32)
            } else {
                [0u32; 4]
            };
            sts_u4(s_a + kt * 4096 + r * 64 + (kc_b ^ hc_swz64_b(r)), av);
            it += 1;
        }
    }

    let lr0 = tid >> 2;          // 0..31
    let kc_b = (tid & 3) << 4;
    let lc = (tid & 3) * 8;
    let st_b0 = lr0 * 64 + (kc_b ^ hc_swz64_b(lr0));
    let st_b1 = st_b0 + 2048;

    let xr0 = tid >> 3;          // 0..15 (8 threads per row of 64 f16!)
    let xc16 = tid & 7;          // 0..7
    let xc = xc16 * 8;           // 0, 8, .., 56
    let x_st0 = (xr0 +  0) * 128 + ((xc16 ^ hc_swz128_c16(xr0 +  0)) << 4);
    let x_st1 = (xr0 + 16) * 128 + ((xc16 ^ hc_swz128_c16(xr0 + 16)) << 4);
    let x_st2 = (xr0 + 32) * 128 + ((xc16 ^ hc_swz128_c16(xr0 + 32)) << 4);
    let x_st3 = (xr0 + 48) * 128 + ((xc16 ^ hc_swz128_c16(xr0 + 48)) << 4);

    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;

    // Prefetch branch 0 k=0 while down finishes staging -> single initial barrier!
    let w0_base = w_up.add(block_n * 256);
    sts_u4(s_b0 + st_b0, ldg_u4(w0_base.add((lr0 as usize) * 256 + (lc as usize)) as *const u32));
    sts_u4(s_b0 + st_b1, ldg_u4(w0_base.add(((lr0 as usize) + 32) * 256 + (lc as usize)) as *const u32));
    bar_sync();

    let mut sum00 = [0.0f32; 8]; let mut sum01 = [0.0f32; 8];
    let mut sum10 = [0.0f32; 8]; let mut sum11 = [0.0f32; 8];

    let gm_x0 = block_m + (xr0 as usize);
    let gm_x1 = gm_x0 + 16;
    let gm_x2 = gm_x0 + 32;
    let gm_x3 = gm_x0 + 48;

    let mut s_br = 0usize;
    while s_br < 4 {
        let w_base = w_up.add((s_br * 2048 + block_n) * 256);
        let mut acc00 = [0.0f32; 8]; let mut acc01 = [0.0f32; 8];
        let mut acc10 = [0.0f32; 8]; let mut acc11 = [0.0f32; 8];
        let mut xv0 = [0u32; 4]; let mut xv1 = [0u32; 4];
        let mut xv2 = [0u32; 4]; let mut xv3 = [0u32; 4];
        let mut nw0 = [0u32; 4]; let mut nw1 = [0u32; 4];

        let mut stage = 0u32;
        let mut kt = 0u32;
        while kt < 8 {
            let (cur_b, nxt_b) = if stage == 0 { (s_b0, s_b1) } else { (s_b1, s_b0) };
            let kt_next = kt + 1;
            let has_next = kt_next < 8;
            let mut pb0 = [0u32; 4]; let mut pb1 = [0u32; 4];
            if has_next {
                let gk = (kt_next as usize) * 32 + (lc as usize);
                pb0 = ldg_u4(w_base.add((lr0 as usize) * 256 + gk) as *const u32);
                pb1 = ldg_u4(w_base.add(((lr0 as usize) + 32) * 256 + gk) as *const u32);
            } else {
                // Last K-tile of branch s_br: overlap streaming xn + next branch w_up[0] with final 16 HMMAs!
                let x_col = s_br * 2048 + block_n + (xc as usize);
                if gm_x0 < m_u { xv0 = ldcs_u4(xn.add(gm_x0 * 8192 + x_col) as *const u32); }
                if gm_x1 < m_u { xv1 = ldcs_u4(xn.add(gm_x1 * 8192 + x_col) as *const u32); }
                if gm_x2 < m_u { xv2 = ldcs_u4(xn.add(gm_x2 * 8192 + x_col) as *const u32); }
                if gm_x3 < m_u { xv3 = ldcs_u4(xn.add(gm_x3 * 8192 + x_col) as *const u32); }
                if s_br + 1 < 4 {
                    let wn_base = w_up.add(((s_br + 1) * 2048 + block_n) * 256);
                    nw0 = ldg_u4(wn_base.add((lr0 as usize) * 256 + (lc as usize)) as *const u32);
                    nw1 = ldg_u4(wn_base.add(((lr0 as usize) + 32) * 256 + (lc as usize)) as *const u32);
                }
            }

            let cur_a = s_a + kt * 4096;
            let mut kb_b = 0u32;
            while kb_b < 64 {
                let b_addr = cur_b + b_row_b + (kb_b ^ b_swz);
                let a_addr = cur_a + a_row_b + (kb_b ^ a_swz);
                let b0 = lds_u4(b_addr);
                let b1 = lds_u4(b_addr + 1024);
                let a0 = lds_u4(a_addr);
                let a1 = lds_u4(a_addr + 1024);

                acc00 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc00);
                acc01 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc01);
                acc10 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b0[0], b0[1], acc10);
                acc11 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b1[0], b1[1], acc11);

                acc00 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b0[2], b0[3], acc00);
                acc01 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b1[2], b1[3], acc01);
                acc10 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b0[2], b0[3], acc10);
                acc11 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b1[2], b1[3], acc11);
                kb_b += 16;
            }

            if has_next {
                sts_u4(nxt_b + st_b0, pb0);
                sts_u4(nxt_b + st_b1, pb1);
                bar_sync();
            }
            stage ^= 1;
            kt = kt_next;
        }

        // Stage prefetched xn[64][64] into s_b0..s_b1 (8192 B XOR-swizzled)
        bar_sync();
        sts_u4(s_b0 + x_st0, xv0);
        sts_u4(s_b0 + x_st1, xv1);
        sts_u4(s_b0 + x_st2, xv2);
        sts_u4(s_b0 + x_st3, xv3);
        bar_sync();

        macro_rules! mix_tile {
            ($sum:ident, $acc:ident, $rm:expr, $cn:expr) => {{
                let rr0 = $rm + r_base;
                let rr1 = rr0 + 2;
                let c_el = $cn + c_base;
                let c16_a = c_el >> 3;
                let rem_b = (c_el & 7) * 2;
                let off0_a = s_b0 + rr0 * 128 + ((c16_a ^ hc_swz128_c16(rr0)) << 4) + rem_b;
                let off1_a = s_b0 + rr1 * 128 + ((c16_a ^ hc_swz128_c16(rr1)) << 4) + rem_b;
                let (x0, x1) = cvt_f16x2_to_f32x2(lds_u32(off0_a));
                let (x4, x5) = cvt_f16x2_to_f32x2(lds_u32(off0_a + 8));
                let (x2, x3) = cvt_f16x2_to_f32x2(lds_u32(off1_a));
                let (x6, x7) = cvt_f16x2_to_f32x2(lds_u32(off1_a + 8));
                $sum[0] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[0]))) * x0;
                $sum[1] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[1]))) * x1;
                $sum[2] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[2]))) * x2;
                $sum[3] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[3]))) * x3;
                $sum[4] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[4]))) * x4;
                $sum[5] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[5]))) * x5;
                $sum[6] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[6]))) * x6;
                $sum[7] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16($acc[7]))) * x7;
            }};
        }
        mix_tile!(sum00, acc00, warp_m + qp_m, warp_n + qp_n);
        mix_tile!(sum01, acc01, warp_m + qp_m, warp_n + 16 + qp_n);
        mix_tile!(sum10, acc10, warp_m + 16 + qp_m, warp_n + qp_n);
        mix_tile!(sum11, acc11, warp_m + 16 + qp_m, warp_n + 16 + qp_n);
        bar_sync();

        if s_br + 1 < 4 {
            sts_u4(s_b0 + st_b0, nw0);
            sts_u4(s_b0 + st_b1, nw1);
            bar_sync();
        }
        s_br += 1;
    }

    // Coalesced 128-bit stg_u4 writeback via s_b0..s_b1 (8192 B XOR-swizzled)
    let st_out = |sum: [f32; 8], rm: u32, cn: u32| {
        let rr0 = rm + r_base;
        let rr1 = rr0 + 2;
        let c_el = cn + c_base;
        let c16_a = c_el >> 3;
        let rem_b = (c_el & 7) * 2;
        let off0 = s_b0 + rr0 * 128 + ((c16_a ^ hc_swz128_c16(rr0)) << 4) + rem_b;
        let off1 = s_b0 + rr1 * 128 + ((c16_a ^ hc_swz128_c16(rr1)) << 4) + rem_b;
        sts_u32(off0, cvt_f32x2_to_f16x2(sum[0] * 0.25f32, sum[1] * 0.25f32));
        sts_u32(off0 + 8, cvt_f32x2_to_f16x2(sum[4] * 0.25f32, sum[5] * 0.25f32));
        sts_u32(off1, cvt_f32x2_to_f16x2(sum[2] * 0.25f32, sum[3] * 0.25f32));
        sts_u32(off1 + 8, cvt_f32x2_to_f16x2(sum[6] * 0.25f32, sum[7] * 0.25f32));
    };
    st_out(sum00, warp_m + qp_m, warp_n + qp_n);
    st_out(sum01, warp_m + qp_m, warp_n + 16 + qp_n);
    st_out(sum10, warp_m + 16 + qp_m, warp_n + qp_n);
    st_out(sum11, warp_m + 16 + qp_m, warp_n + 16 + qp_n);
    bar_sync();

    let col_g = block_n + (xc as usize);
    if gm_x0 < m_u { stg_u4(block_out.add(gm_x0 * 2048 + col_g) as *mut u32, lds_u4(s_b0 + x_st0)); }
    if gm_x1 < m_u { stg_u4(block_out.add(gm_x1 * 2048 + col_g) as *mut u32, lds_u4(s_b0 + x_st1)); }
    if gm_x2 < m_u { stg_u4(block_out.add(gm_x2 * 2048 + col_g) as *mut u32, lds_u4(s_b0 + x_st2)); }
    if gm_x3 < m_u { stg_u4(block_out.add(gm_x3 * 2048 + col_g) as *mut u32, lds_u4(s_b0 + x_st3)); }
}

/// High-Parallelism `32x32` XOR-Swizzled Fused HC Up-Mix for Small-M Prefill (`M <= 128`, e.g. `N=16, 32, 64` + warm `+64`!).
/// Launches `ceil(M/32) * 64` CTAs (`64` CTAs at `M=32`, `128` CTAs at `M=64` vs only `32` CTAs before -> saturates all 80 SMs!),
/// `20,480 B` SMEM (4 CTAs/SM!), ZERO bank conflicts, `ldcs_u4` on `xn`, overlapped `xn` + next-branch `w_up` prefetch!
/// Grid: (ceil(M / 32), 64, 1), Block: (128, 1, 1), smem: 20480 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn hc_up_mix_hmma_32x32_v2(
    down: *const u16,      // [M, 256] f16
    w_up: *const u16,      // [8192, 256] f16
    xn: *const u16,        // [M, 8192] f16
    block_out: *mut u16,   // [M, 2048] f16
    m: i32,
) {
    if m <= 0 {
        return;
    }
    let m_u = m as usize;
    let block_m = (ctaid_x() as usize) * 32;
    let block_n = (ctaid_y() as usize) * 32;
    if block_m >= m_u || block_n >= 2048 {
        return;
    }

    // SMEM layout (20,480 B -> 4 CTAs/SM with carve100!):
    //   s_a:  8 tiles of [32][32] f16 XOR-swizzled = 8 * 2048 = 16384 B @ 0
    //   s_b0: [32][32] f16 XOR-swizzled = 2048 B @ 16384
    //   s_b1: [32][32] f16 XOR-swizzled = 2048 B @ 18432
    //   s_x / s_out overlays s_b0 + s_b1 = 4096 B ([32][40] f16 = 2560 B <= 4096 B)!
    let sb = smem_base_u32();
    let s_a = sb;
    let s_b0 = sb + 16384;
    let s_b1 = sb + 18432;

    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let warp_m = (warp >> 1) * 16; // 0, 16
    let warp_n = (warp & 1) * 16;  // 0, 16
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row = warp_m + qp_m + group * 4 + t;
    let b_row = warp_n + qp_n + group * 4 + t;
    let a_row_b = a_row * 64;
    let b_row_b = b_row * 64;
    let a_swz = hc_swz64_b(a_row);
    let b_swz = hc_swz64_b(b_row);

    // 1. Load down[block_m..+32, 0..256] once (8 loads/thread).
    {
        let mut it = 0u32;
        while it < 8 {
            let idx = tid + it * 128; // 0..1023
            let r = idx >> 5;         // 0..31
            let c8 = idx & 31;        // 0..31
            let kt = c8 >> 2;         // 0..7
            let kc_b = (c8 & 3) << 4;
            let gm = block_m + (r as usize);
            let av = if gm < m_u {
                ldg_u4(down.add(gm * 256 + (c8 as usize) * 8) as *const u32)
            } else {
                [0u32; 4]
            };
            sts_u4(s_a + kt * 2048 + r * 64 + (kc_b ^ hc_swz64_b(r)), av);
            it += 1;
        }
    }

    let lr0 = tid >> 2;          // 0..31
    let kc_b = (tid & 3) << 4;
    let lc = (tid & 3) * 8;
    let st_b = lr0 * 64 + (kc_b ^ hc_swz64_b(lr0));

    const SX32_B: u32 = 80; // 32 * 80 = 2560 B <= 4096 B!
    let r0 = warp_m + qp_m + group * 4 + (t & 1);
    let r1 = r0 + 2;
    let c0_b = (warp_n + qp_n + (t & 2)) * 2;
    let gm_x = block_m + (lr0 as usize);

    // Prefetch branch 0 k=0 while down finishes staging
    let w0_base = w_up.add(block_n * 256);
    sts_u4(s_b0 + st_b, ldg_u4(w0_base.add((lr0 as usize) * 256 + (lc as usize)) as *const u32));
    bar_sync();

    let mut sum = [0.0f32; 8];
    let mut s_br = 0usize;
    while s_br < 4 {
        let w_base = w_up.add((s_br * 2048 + block_n) * 256);
        let mut acc = [0.0f32; 8];
        let mut xv = [0u32; 4];
        let mut nw = [0u32; 4];

        let mut stage = 0u32;
        let mut kt = 0u32;
        while kt < 8 {
            let (cur_b, nxt_b) = if stage == 0 { (s_b0, s_b1) } else { (s_b1, s_b0) };
            let kt_next = kt + 1;
            let has_next = kt_next < 8;
            let mut pb = [0u32; 4];
            if has_next {
                let gk = (kt_next as usize) * 32 + (lc as usize);
                pb = ldg_u4(w_base.add((lr0 as usize) * 256 + gk) as *const u32);
            } else {
                if gm_x < m_u {
                    xv = ldcs_u4(xn.add(gm_x * 8192 + s_br * 2048 + block_n + (lc as usize)) as *const u32);
                }
                if s_br + 1 < 4 {
                    let wn_base = w_up.add(((s_br + 1) * 2048 + block_n) * 256);
                    nw = ldg_u4(wn_base.add((lr0 as usize) * 256 + (lc as usize)) as *const u32);
                }
            }

            let cur_a = s_a + kt * 2048;
            let mut kb_b = 0u32;
            while kb_b < 64 {
                let b0 = lds_u4(cur_b + b_row_b + (kb_b ^ b_swz));
                let a0 = lds_u4(cur_a + a_row_b + (kb_b ^ a_swz));
                acc = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc);
                acc = mma_m8n8k4_row_col_f32(a0[2], a0[3], b0[2], b0[3], acc);
                kb_b += 16;
            }

            if has_next {
                sts_u4(nxt_b + st_b, pb);
                bar_sync();
            }
            stage ^= 1;
            kt = kt_next;
        }

        bar_sync();
        sts_u4(s_b0 + lr0 * SX32_B + kc_b, xv);
        bar_sync();

        let (x0, x1) = cvt_f16x2_to_f32x2(lds_u32(s_b0 + r0 * SX32_B + c0_b));
        let (x4, x5) = cvt_f16x2_to_f32x2(lds_u32(s_b0 + r0 * SX32_B + c0_b + 8));
        let (x2, x3) = cvt_f16x2_to_f32x2(lds_u32(s_b0 + r1 * SX32_B + c0_b));
        let (x6, x7) = cvt_f16x2_to_f32x2(lds_u32(s_b0 + r1 * SX32_B + c0_b + 8));
        sum[0] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16(acc[0]))) * x0;
        sum[1] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16(acc[1]))) * x1;
        sum[2] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16(acc[2]))) * x2;
        sum[3] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16(acc[3]))) * x3;
        sum[4] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16(acc[4]))) * x4;
        sum[5] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16(acc[5]))) * x5;
        sum[6] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16(acc[6]))) * x6;
        sum[7] += fast_sigmoid(cvt_f16_to_f32(cvt_f32_to_f16(acc[7]))) * x7;
        bar_sync();

        if s_br + 1 < 4 {
            sts_u4(s_b0 + st_b, nw);
            bar_sync();
        }
        s_br += 1;
    }

    sts_u32(s_b0 + r0 * SX32_B + c0_b, cvt_f32x2_to_f16x2(sum[0] * 0.25f32, sum[1] * 0.25f32));
    sts_u32(s_b0 + r0 * SX32_B + c0_b + 8, cvt_f32x2_to_f16x2(sum[4] * 0.25f32, sum[5] * 0.25f32));
    sts_u32(s_b0 + r1 * SX32_B + c0_b, cvt_f32x2_to_f16x2(sum[2] * 0.25f32, sum[3] * 0.25f32));
    sts_u32(s_b0 + r1 * SX32_B + c0_b + 8, cvt_f32x2_to_f16x2(sum[6] * 0.25f32, sum[7] * 0.25f32));
    bar_sync();

    if gm_x < m_u {
        let v = lds_u4(s_b0 + lr0 * SX32_B + kc_b);
        stg_u4(block_out.add(gm_x * 2048 + block_n + (lc as usize)) as *mut u32, v);
    }
}
