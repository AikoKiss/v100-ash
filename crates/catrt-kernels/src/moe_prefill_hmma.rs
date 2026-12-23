//! Pure-Rust Volta SM70 HMMA.884 NVFP4 QPN2 MoE Prefill Kernels!
//! Phase 4B-Polish: BM=64 universal tiling, multi-accumulator RAW-free HMMA loops,
//! true `.shared` 32-bit `LDS`/`STS`, ZERO LUT branchless register E2M1 dequant,
//! and coalesced 128-bit `stg_u4` writeback to `w2_tmp` via smem `s_out`.

use crate::sm70_intrinsics::*;

#[inline(always)]
unsafe fn deq_e2m1_16_sts(c0: u32, c1: u32, scale_h2: u32, dst_off: u32) {
    sts_u4(dst_off, deq_e2m1x8_prescaled_f16x2(c0, scale_h2));
    sts_u4(dst_off + 16, deq_e2m1x8_prescaled_f16x2(c1, scale_h2));
}

/// Partition each active expert's `[beg..end)` into BM=64 tiles for HMMA MoE prefill,
/// and materialize contiguous `sorted_tok`, `sorted_w`, and inverse `tok_to_sorted`.
/// Grid: (1, 1, 1), Block: (256, 1, 1), smem: 0 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_plan_tiles_prefill(
    offsets: *const i32,
    perm: *const i32,
    topk_w: *const f32,
    tile_exp: *mut i32,
    tile_start: *mut i32,
    tile_count: *mut i32,
    num_tiles: *mut i32,
    sorted_tok: *mut i32,
    sorted_w: *mut f32,
    tok_to_sorted: *mut i32,
    total_slots: i32,
) {
    let tid = tid_x() as usize;
    let ts = total_slots as usize;
    let mut i = tid;
    while i < ts {
        let enc = *perm.add(i) as usize;
        *sorted_tok.add(i) = (enc >> 3) as i32;
        *sorted_w.add(i) = *topk_w.add(enc);
        *tok_to_sorted.add(enc) = i as i32;
        i += 256;
    }
    if tid == 0 {
        let mut nt = 0i32;
        let mut e = 0usize;
        while e < 256 {
            let beg = *offsets.add(e);
            let end = *offsets.add(e + 1);
            let mut cur = beg;
            while cur < end {
                let rem = end - cur;
                let cnt = if rem > 64 { 64 } else { rem };
                *tile_exp.add(nt as usize) = e as i32;
                *tile_start.add(nt as usize) = cur;
                *tile_count.add(nt as usize) = cnt;
                nt += 1;
                cur += cnt;
            }
            e += 1;
        }
        *num_tiles = nt;
    }
}

/// Double-buffered Pure-Rust SM70 HMMA.884 NVFP4 QPN2 W13 + SwiGLU prefill (`BM=64, BN_half=32, BK=32`).
/// Each warp owns 32x16 gate + 32x16 up (`ag0, ag1, au0, au1`, RAW-free interleaved!).
/// TRUE `.shared` `LDS.128`/`STS.128` + ZERO LUT register E2M1 dequant!
/// Grid: (max_tiles, I_local / 32, 1), Block: (128, 1, 1), smem: 20480 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w13_swiglu_hmma_prefill(
    x: *const u16,
    gate_codes: *const u32,
    gate_scales: *const u32,
    up_codes: *const u32,
    up_scales: *const u32,
    tile_exp: *const i32,
    tile_start: *const i32,
    tile_count: *const i32,
    num_tiles: *const i32,
    sorted_tok: *const i32,
    act_sorted: *mut u16,
    i_local: i32,
) {
    let t_idx = ctaid_x() as i32;
    if t_idx >= *num_tiles {
        return;
    }
    const STRIDE_B: u32 = 80; // 40 f16 * 2 B (16-byte aligned, bank-conflict-free)
    const SA_STAGE_B: u32 = 64 * STRIDE_B; // 5120 B
    const SB_STAGE_B: u32 = 32 * STRIDE_B; // 2560 B

    // Double-buffered SMEM (2 * (5120 + 2560 + 2560) = 20480 B):
    //   s_a[2][64][40]  @ 0, 5120
    //   s_bg[2][32][40] @ 10240, 12800
    //   s_bu[2][32][40] @ 15360, 17920
    let sb = smem_base_u32();
    let sa0 = sb;
    let sa1 = sb + SA_STAGE_B;
    let sbg0 = sb + 2 * SA_STAGE_B;
    let sbg1 = sb + 2 * SA_STAGE_B + SB_STAGE_B;
    let sbu0 = sb + 2 * SA_STAGE_B + 2 * SB_STAGE_B;
    let sbu1 = sb + 2 * SA_STAGE_B + 3 * SB_STAGE_B;

    let e = *tile_exp.add(t_idx as usize) as usize;
    let m_start = *tile_start.add(t_idx as usize) as usize;
    let rows = *tile_count.add(t_idx as usize) as usize;
    let n_half = ctaid_y() as usize;
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;

    let nb_total = (i_local as usize) >> 4;
    let nb0 = n_half * 2;
    let il_u = i_local as usize;

    // A loader (128 threads load 64 rows x 4 u4 chunks -> 2 rows/thread!)
    let ar0 = tid >> 2;
    let ar1 = ar0 + 32;
    let ac8 = (tid & 3) * 8;
    let a_st_off0 = ar0 * STRIDE_B + ac8 * 2;
    let a_st_off1 = ar1 * STRIDE_B + ac8 * 2;
    let a_row_ptr0 = if (ar0 as usize) < rows {
        x.add((*sorted_tok.add(m_start + (ar0 as usize)) as usize) * 2048 + (ac8 as usize))
    } else {
        core::ptr::null()
    };
    let a_row_ptr1 = if (ar1 as usize) < rows {
        x.add((*sorted_tok.add(m_start + (ar1 as usize)) as usize) * 2048 + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    // B loader (128 threads = 64 rows [32 gate + 32 up] x 2 halves!)
    let b_row_id = tid >> 1;
    let b_hi = tid & 1;
    let is_up = b_row_id >= 32;
    let local_n = b_row_id & 31;
    let n_blk = nb0 + ((local_n as usize) >> 4);
    let r16 = (local_n as usize) & 15;
    let tile_idx = e * nb_total + n_blk;
    let c_base = (if is_up { up_codes } else { gate_codes }).add(tile_idx * 64 * 64 + r16 * 4 + (b_hi as usize) * 2);
    let s_base = (if is_up { up_scales } else { gate_scales }).add(tile_idx * 64 * 16 + r16);
    let b_st_off = local_n * STRIDE_B + b_hi * 32;

    // 4 warps = 2M x 2N -> each warp covers 32M x 16N (ag0, ag1, au0, au1)
    let warp_m = (warp >> 1) * 32;
    let warp_n = (warp & 1) * 16;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row_b0 = (warp_m + qp_m + group * 4 + t) * STRIDE_B;
    let a_row_b1 = a_row_b0 + 16 * STRIDE_B;
    let b_row_b = (warp_n + qp_n + group * 4 + t) * STRIDE_B;

    let mut ag0 = [0.0f32; 8];
    let mut ag1 = [0.0f32; 8];
    let mut au0 = [0.0f32; 8];
    let mut au1 = [0.0f32; 8];

    // Prologue: stage 0
    {
        let av0 = if !a_row_ptr0.is_null() { ldg_u4(a_row_ptr0 as *const u32) } else { [0u32; 4] };
        let av1 = if !a_row_ptr1.is_null() { ldg_u4(a_row_ptr1 as *const u32) } else { [0u32; 4] };
        sts_u4(sa0 + a_st_off0, av0);
        sts_u4(sa0 + a_st_off1, av1);
        let cv = ldg_u2(c_base);
        let sw = *s_base;
        let sh = if b_hi == 0 { sw & 0xFFFF } else { sw >> 16 };
        let dst_b = (if is_up { sbu0 } else { sbg0 }) + b_st_off;
        deq_e2m1_16_sts(cv[0], cv[1], sh | (sh << 16), dst_b);
    }
    bar_sync();

    let mut stage = 0u32;
    let mut kb = 0usize;
    while kb < 64 {
        let (ca, cbg, cbu, na, nbg, nbu) = if stage == 0 {
            (sa0, sbg0, sbu0, sa1, sbg1, sbu1)
        } else {
            (sa1, sbg1, sbu1, sa0, sbg0, sbu0)
        };
        let kb_n = kb + 1;
        let has_next = kb_n < 64;

        let mut av0_n = [0u32; 4];
        let mut av1_n = [0u32; 4];
        let mut cv_n = [0u32; 2];
        let mut sw_n = 0u32;
        if has_next {
            if !a_row_ptr0.is_null() { av0_n = ldg_u4(a_row_ptr0.add(kb_n * 32) as *const u32); }
            if !a_row_ptr1.is_null() { av1_n = ldg_u4(a_row_ptr1.add(kb_n * 32) as *const u32); }
            cv_n = ldg_u2(c_base.add(kb_n * 64));
            sw_n = *s_base.add(kb_n * 16);
        }

        // RAW-free interleaved k=0..3 then k=4..7 using LDS.64 (low reg pressure!)
        let mut kk_b = 0u32;
        while kk_b < 64 {
            let a0 = lds_u2(ca + a_row_b0 + kk_b);
            let a1 = lds_u2(ca + a_row_b1 + kk_b);
            let gv = lds_u2(cbg + b_row_b + kk_b);
            let uv = lds_u2(cbu + b_row_b + kk_b);
            ag0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], gv[0], gv[1], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], uv[0], uv[1], au0);
            ag1 = mma_m8n8k4_row_col_f32(a1[0], a1[1], gv[0], gv[1], ag1);
            au1 = mma_m8n8k4_row_col_f32(a1[0], a1[1], uv[0], uv[1], au1);
            kk_b += 8;
        }

        if has_next {
            sts_u4(na + a_st_off0, av0_n);
            sts_u4(na + a_st_off1, av1_n);
            let sh = if b_hi == 0 { sw_n & 0xFFFF } else { sw_n >> 16 };
            let dst_b = (if is_up { nbu } else { nbg }) + b_st_off;
            deq_e2m1_16_sts(cv_n[0], cv_n[1], sh | (sh << 16), dst_b);
            bar_sync();
        }
        stage ^= 1;
        kb = kb_n;
    }

    let c0 = n_half * 32 + ((warp_n + qp_n + (t & 2)) as usize);
    let c4 = c0 + 4;
    let store_pair = |ag: [f32; 8], au: [f32; 8], rm: usize| {
        let r0 = rm + ((qp_m + group * 4 + (t & 1)) as usize);
        let r1 = r0 + 2;
        if r0 < rows {
            let base = act_sorted.add((m_start + r0) * il_u);
            *(base.add(c0) as *mut u32) = cvt_f32x2_to_f16x2(fast_silu(ag[0]) * au[0], fast_silu(ag[1]) * au[1]);
            *(base.add(c4) as *mut u32) = cvt_f32x2_to_f16x2(fast_silu(ag[4]) * au[4], fast_silu(ag[5]) * au[5]);
        }
        if r1 < rows {
            let base = act_sorted.add((m_start + r1) * il_u);
            *(base.add(c0) as *mut u32) = cvt_f32x2_to_f16x2(fast_silu(ag[2]) * au[2], fast_silu(ag[3]) * au[3]);
            *(base.add(c4) as *mut u32) = cvt_f32x2_to_f16x2(fast_silu(ag[6]) * au[6], fast_silu(ag[7]) * au[7]);
        }
    };
    store_pair(ag0, au0, warp_m as usize);
    store_pair(ag1, au1, (warp_m + 16) as usize);
}

/// Double-buffered ZERO-ATOMIC Pure-Rust SM70 HMMA.884 NVFP4 QPN2 W2 prefill (`BM=64, BN=128, BK=32`)!
/// Exact 1:1 thread utilization: all 256 threads load 1 u4 of A AND load+dequant 16 nibbles of B!
/// Multi-accumulator RAW-free HMMA (4 acc/warp: 32x32), plus COALESCED 128-bit `stg_u4` writeback
/// into `w2_tmp[total_slots, H_dim]` via smem `s_out[64][128]` f16!
/// Grid: (max_tiles, H_dim / 128 = 16, 1), Block: (256, 1, 1), smem: 30720 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w2_hmma_prefill_f16(
    act_sorted: *const u16,
    down_codes: *const u32,
    down_scales: *const u32,
    tile_exp: *const i32,
    tile_start: *const i32,
    tile_count: *const i32,
    num_tiles: *const i32,
    sorted_enc: *const i32,
    w2_tmp: *mut u16,
    h_dim: i32,
    i_local: i32,
) {
    let t_idx = ctaid_x() as i32;
    if t_idx >= *num_tiles {
        return;
    }
    const STRIDE_B: u32 = 80;
    const SA_STAGE_B: u32 = 64 * STRIDE_B; // 5120 B
    const SB_STAGE_B: u32 = 128 * STRIDE_B; // 10240 B

    // Double-buffered SMEM (2 * (5120 + 10240) = 30720 B):
    //   s_a[2][64][40]  @ 0, 5120
    //   s_b[2][128][40] @ 10240, 20480
    // Epilogue reuses sb as s_out[64][128] f16 (16384 B <= 30720 B)!
    let sb = smem_base_u32();
    let sa0 = sb;
    let sa1 = sb + SA_STAGE_B;
    let sb0 = sb + 2 * SA_STAGE_B;
    let sb1 = sb + 2 * SA_STAGE_B + SB_STAGE_B;

    let e = *tile_exp.add(t_idx as usize) as usize;
    let m_start = *tile_start.add(t_idx as usize) as usize;
    let rows = *tile_count.add(t_idx as usize) as usize;
    let h_tile = ctaid_y() as usize;
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;

    let h_u = h_dim as usize;
    let il_u = i_local as usize;
    let n_ksteps = il_u >> 5;
    let nb_h = h_u >> 4;
    let hb0 = h_tile * 8;

    // 100% uniform 1:1 thread utilization:
    // A: 64 rows x 4 u4 chunks = 256 u4 chunks
    let ar = tid >> 2;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar * STRIDE_B + ac8 * 2;
    let a_ptr = if (ar as usize) < rows {
        act_sorted.add((m_start + (ar as usize)) * il_u + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    // B: 128 rows x 2 halves (16 nibbles each) = 256 halves
    let b_row = tid >> 1;
    let b_hi = tid & 1;
    let h_blk = hb0 + ((b_row as usize) >> 4);
    let r16 = (b_row as usize) & 15;
    let b_tile = e * nb_h + h_blk;
    let dc_base = down_codes.add(b_tile * n_ksteps * 64 + r16 * 4 + (b_hi as usize) * 2);
    let ds_base = down_scales.add(b_tile * n_ksteps * 16 + r16);
    let b_st_off = b_row * STRIDE_B + b_hi * 32;

    // 8 warps = 2M x 4N -> each warp owns 32M x 32N (acc00, acc01, acc10, acc11)
    let warp_m = (warp >> 2) * 32;
    let warp_n = (warp & 3) * 32;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row_b0 = (warp_m + qp_m + group * 4 + t) * STRIDE_B;
    let a_row_b1 = a_row_b0 + 16 * STRIDE_B;
    let b_row_b0 = (warp_n + qp_n + group * 4 + t) * STRIDE_B;
    let b_row_b1 = b_row_b0 + 16 * STRIDE_B;

    // Prologue: stage 0
    {
        let av = if !a_ptr.is_null() { ldg_u4(a_ptr as *const u32) } else { [0u32; 4] };
        sts_u4(sa0 + a_st_off, av);
        let cv = ldg_u2(dc_base);
        let sw = *ds_base;
        let sh = if b_hi == 0 { sw & 0xFFFF } else { sw >> 16 };
        deq_e2m1_16_sts(cv[0], cv[1], sh | (sh << 16), sb0 + b_st_off);
    }
    bar_sync();

    let mut acc00 = [0.0f32; 8];
    let mut acc01 = [0.0f32; 8];
    let mut acc10 = [0.0f32; 8];
    let mut acc11 = [0.0f32; 8];
    let mut stage = 0u32;
    let mut kb = 0usize;
    while kb < n_ksteps {
        let (ca, cb, na, nb) = if stage == 0 { (sa0, sb0, sa1, sb1) } else { (sa1, sb1, sa0, sb0) };
        let kb_n = kb + 1;
        let has_next = kb_n < n_ksteps;

        let mut av_n = [0u32; 4];
        let mut cv_n = [0u32; 2];
        let mut sw_n = 0u32;
        if has_next {
            if !a_ptr.is_null() { av_n = ldg_u4(a_ptr.add(kb_n * 32) as *const u32); }
            cv_n = ldg_u2(dc_base.add(kb_n * 64));
            sw_n = *ds_base.add(kb_n * 16);
        }

        // RAW-free interleaved HMMA loop using LDS.64 (low reg pressure!)
        let mut kk_b = 0u32;
        while kk_b < 64 {
            let a0 = lds_u2(ca + a_row_b0 + kk_b);
            let a1 = lds_u2(ca + a_row_b1 + kk_b);
            let b0 = lds_u2(cb + b_row_b0 + kk_b);
            let b1 = lds_u2(cb + b_row_b1 + kk_b);
            acc00 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc01);
            acc10 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b0[0], b0[1], acc10);
            acc11 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b1[0], b1[1], acc11);
            kk_b += 8;
        }

        if has_next {
            sts_u4(na + a_st_off, av_n);
            let sh = if b_hi == 0 { sw_n & 0xFFFF } else { sw_n >> 16 };
            deq_e2m1_16_sts(cv_n[0], cv_n[1], sh | (sh << 16), nb + b_st_off);
            bar_sync();
        }
        stage ^= 1;
        kb = kb_n;
    }

    // Coalesced epilogue via smem s_out[64][128] f16 (stride = 256 B) -> 4 x stg_u4 per thread!
    bar_sync();
    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;
    let st_tile = |acc: [f32; 8], rm: u32, cn: u32| {
        let r0 = rm + r_base;
        let r1 = r0 + 2;
        let c0 = (cn + c_base) * 2;
        sts_u32(sb + r0 * 256 + c0, cvt_f32x2_to_f16x2(acc[0], acc[1]));
        sts_u32(sb + r0 * 256 + c0 + 8, cvt_f32x2_to_f16x2(acc[4], acc[5]));
        sts_u32(sb + r1 * 256 + c0, cvt_f32x2_to_f16x2(acc[2], acc[3]));
        sts_u32(sb + r1 * 256 + c0 + 8, cvt_f32x2_to_f16x2(acc[6], acc[7]));
    };
    st_tile(acc00, warp_m +  0 + qp_m, warp_n +  0 + qp_n);
    st_tile(acc01, warp_m +  0 + qp_m, warp_n + 16 + qp_n);
    st_tile(acc10, warp_m + 16 + qp_m, warp_n +  0 + qp_n);
    st_tile(acc11, warp_m + 16 + qp_m, warp_n + 16 + qp_n);
    bar_sync();

    let oc = (tid & 15) * 8;
    let gn = h_tile * 128 + (oc as usize);
    let mut step = 0u32;
    while step < 4 {
        let r = (tid >> 4) + step * 16;
        if (r as usize) < rows {
            let v = lds_u4(sb + r * 256 + oc * 2);
            let dst_slot = *sorted_enc.add(m_start + (r as usize)) as usize;
            stg_u4(w2_tmp.add(dst_slot * h_u + gn) as *mut u32, v);
        }
        step += 1;
    }
}

/// Reduce 8 sorted MoE W2 outputs + shared expert * sigmoid -> FP16 + 128-bit P2P writeback!
/// Grid: (M, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_reduce_8_shared_p2p_f16(
    w2_tmp: *const u16,
    tok_to_sorted: *const i32,
    topk_w: *const f32,
    sh_out: *const u16,
    sh_sig: *const f32,
    local_out: *mut u16,
    peer_out: *mut u16,
    m: i32,
    h_dim: i32,
) {
    let row = ctaid_x() as i32;
    let tid = tid_x() as usize;
    if row >= m || tid * 8 >= (h_dim as usize) {
        return;
    }
    let ru = row as usize;
    let hu = h_dim as usize;
    let col = tid * 8;
    let sig = *sh_sig.add(ru);
    let shv = ldg_u4(sh_out.add(ru * hu + col) as *const u32);
    let (mut s0, mut s1) = cvt_f16x2_to_f32x2(shv[0]);
    let (mut s2, mut s3) = cvt_f16x2_to_f32x2(shv[1]);
    let (mut s4, mut s5) = cvt_f16x2_to_f32x2(shv[2]);
    let (mut s6, mut s7) = cvt_f16x2_to_f32x2(shv[3]);
    s0 *= sig; s1 *= sig; s2 *= sig; s3 *= sig;
    s4 *= sig; s5 *= sig; s6 *= sig; s7 *= sig;

    let mut k = 0usize;
    while k < 8 {
        let enc = ru * 8 + k;
        let _ = tok_to_sorted;
        let wk = *topk_w.add(enc);
        let vv = ldg_u4(w2_tmp.add(enc * hu + col) as *const u32);
        let (a0, a1) = cvt_f16x2_to_f32x2(vv[0]);
        let (a2, a3) = cvt_f16x2_to_f32x2(vv[1]);
        let (a4, a5) = cvt_f16x2_to_f32x2(vv[2]);
        let (a6, a7) = cvt_f16x2_to_f32x2(vv[3]);
        s0 += wk * a0; s1 += wk * a1; s2 += wk * a2; s3 += wk * a3;
        s4 += wk * a4; s5 += wk * a5; s6 += wk * a6; s7 += wk * a7;
        k += 1;
    }

    let packed = [
        cvt_f32x2_to_f16x2(s0, s1),
        cvt_f32x2_to_f16x2(s2, s3),
        cvt_f32x2_to_f16x2(s4, s5),
        cvt_f32x2_to_f16x2(s6, s7),
    ];
    let dst_u32 = (ru * hu + col) >> 1;
    stg_u4((local_out as *mut u32).add(dst_u32), packed);
    if !peer_out.is_null() {
        stwt_u4((peer_out as *mut u32).add(dst_u32), packed);
    }
}

/// BM=32 tile planner for HMMA MoE prefill (2x less zero-padding waste at M=512..2048!).
/// Grid: (1, 1, 1), Block: (256, 1, 1), smem: 0 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_plan_tiles_prefill_bm32(
    offsets: *const i32,
    perm: *const i32,
    topk_w: *const f32,
    tile_exp: *mut i32,
    tile_start: *mut i32,
    tile_count: *mut i32,
    num_tiles: *mut i32,
    sorted_tok: *mut i32,
    sorted_w: *mut f32,
    tok_to_sorted: *mut i32,
    total_slots: i32,
) {
    let tid = tid_x() as usize;
    let ts = total_slots as usize;
    let mut i = tid;
    while i < ts {
        let enc = *perm.add(i) as usize;
        *sorted_tok.add(i) = (enc >> 3) as i32;
        *sorted_w.add(i) = *topk_w.add(enc);
        *tok_to_sorted.add(enc) = i as i32;
        i += 256;
    }
    if tid == 0 {
        let mut nt = 0i32;
        let mut e = 0usize;
        while e < 256 {
            let beg = *offsets.add(e);
            let end = *offsets.add(e + 1);
            let mut cur = beg;
            while cur < end {
                let rem = end - cur;
                let cnt = if rem > 32 { 32 } else { rem };
                *tile_exp.add(nt as usize) = e as i32;
                *tile_start.add(nt as usize) = cur;
                *tile_count.add(nt as usize) = cnt;
                nt += 1;
                cur += cnt;
            }
            e += 1;
        }
        *num_tiles = nt;
    }
}

/// Double-buffered Pure-Rust SM70 HMMA.884 NVFP4 QPN2 W13 + SwiGLU prefill (`BM=32, BN_half=32, BK=32`).
/// Each warp owns 16x16 gate + 16x16 up (`ag0, au0` -> HALF the regs & smem vs BM=64!).
/// Grid: (max_tiles, I_local / 32, 1), Block: (128, 1, 1), smem: 15360 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w13_swiglu_hmma_prefill_bm32(
    x: *const u16,
    gate_codes: *const u32,
    gate_scales: *const u32,
    up_codes: *const u32,
    up_scales: *const u32,
    tile_exp: *const i32,
    tile_start: *const i32,
    tile_count: *const i32,
    num_tiles: *const i32,
    sorted_tok: *const i32,
    act_sorted: *mut u16,
    i_local: i32,
) {
    let t_idx = ctaid_x() as i32;
    if t_idx >= *num_tiles {
        return;
    }
    const STRIDE_B: u32 = 80;
    const SA_STAGE_B: u32 = 32 * STRIDE_B; // 2560 B
    const SB_STAGE_B: u32 = 32 * STRIDE_B; // 2560 B

    let sb = smem_base_u32();
    let sa0 = sb;
    let sa1 = sb + SA_STAGE_B;
    let sbg0 = sb + 2 * SA_STAGE_B;
    let sbg1 = sb + 2 * SA_STAGE_B + SB_STAGE_B;
    let sbu0 = sb + 2 * SA_STAGE_B + 2 * SB_STAGE_B;
    let sbu1 = sb + 2 * SA_STAGE_B + 3 * SB_STAGE_B;

    let e = *tile_exp.add(t_idx as usize) as usize;
    let m_start = *tile_start.add(t_idx as usize) as usize;
    let rows = *tile_count.add(t_idx as usize) as usize;
    let n_half = ctaid_y() as usize;
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;

    let nb_total = (i_local as usize) >> 4;
    let nb0 = n_half * 2;
    let il_u = i_local as usize;

    // A loader: 128 threads = 32 rows x 4 u4 chunks (1 u4/thread!)
    let ar0 = tid >> 2;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar0 * STRIDE_B + ac8 * 2;
    let a_row_ptr = if (ar0 as usize) < rows {
        x.add((*sorted_tok.add(m_start + (ar0 as usize)) as usize) * 2048 + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    // B loader: 128 threads = 64 rows [32 gate + 32 up] x 2 halves
    let b_row_id = tid >> 1;
    let b_hi = tid & 1;
    let is_up = b_row_id >= 32;
    let local_n = b_row_id & 31;
    let n_blk = nb0 + ((local_n as usize) >> 4);
    let r16 = (local_n as usize) & 15;
    let tile_idx = e * nb_total + n_blk;
    let c_base = (if is_up { up_codes } else { gate_codes }).add(tile_idx * 64 * 64 + r16 * 4 + (b_hi as usize) * 2);
    let s_base = (if is_up { up_scales } else { gate_scales }).add(tile_idx * 64 * 16 + r16);
    let b_st_off = local_n * STRIDE_B + b_hi * 32;

    // 4 warps = 2M x 2N -> each warp covers 16M x 16N (ag0, au0)
    let warp_m = (warp >> 1) * 16;
    let warp_n = (warp & 1) * 16;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row_b = (warp_m + qp_m + group * 4 + t) * STRIDE_B;
    let b_row_b = (warp_n + qp_n + group * 4 + t) * STRIDE_B;

    let mut ag0 = [0.0f32; 8];
    let mut au0 = [0.0f32; 8];

    {
        let av = if !a_row_ptr.is_null() { ldg_u4(a_row_ptr as *const u32) } else { [0u32; 4] };
        sts_u4(sa0 + a_st_off, av);
        let cv = ldg_u2(c_base);
        let sw = *s_base;
        let sh = if b_hi == 0 { sw & 0xFFFF } else { sw >> 16 };
        let dst_b = (if is_up { sbu0 } else { sbg0 }) + b_st_off;
        deq_e2m1_16_sts(cv[0], cv[1], sh | (sh << 16), dst_b);
    }
    bar_sync();

    let mut stage = 0u32;
    let mut kb = 0usize;
    while kb < 64 {
        let (ca, cbg, cbu, na, nbg, nbu) = if stage == 0 {
            (sa0, sbg0, sbu0, sa1, sbg1, sbu1)
        } else {
            (sa1, sbg1, sbu1, sa0, sbg0, sbu0)
        };
        let kb_n = kb + 1;
        let has_next = kb_n < 64;

        let mut av_n = [0u32; 4];
        let mut cv_n = [0u32; 2];
        let mut sw_n = 0u32;
        if has_next {
            if !a_row_ptr.is_null() { av_n = ldg_u4(a_row_ptr.add(kb_n * 32) as *const u32); }
            cv_n = ldg_u2(c_base.add(kb_n * 64));
            sw_n = *s_base.add(kb_n * 16);
        }

        let mut kk_b = 0u32;
        while kk_b < 64 {
            let a0 = lds_u2(ca + a_row_b + kk_b);
            let gv = lds_u2(cbg + b_row_b + kk_b);
            let uv = lds_u2(cbu + b_row_b + kk_b);
            ag0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], gv[0], gv[1], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], uv[0], uv[1], au0);
            kk_b += 8;
        }

        if has_next {
            sts_u4(na + a_st_off, av_n);
            let sh = if b_hi == 0 { sw_n & 0xFFFF } else { sw_n >> 16 };
            let dst_b = (if is_up { nbu } else { nbg }) + b_st_off;
            deq_e2m1_16_sts(cv_n[0], cv_n[1], sh | (sh << 16), dst_b);
            bar_sync();
        }
        stage ^= 1;
        kb = kb_n;
    }

    let c0 = n_half * 32 + ((warp_n + qp_n + (t & 2)) as usize);
    let c4 = c0 + 4;
    let r0 = (warp_m as usize) + ((qp_m + group * 4 + (t & 1)) as usize);
    let r1 = r0 + 2;
    if r0 < rows {
        let base = act_sorted.add((m_start + r0) * il_u);
        *(base.add(c0) as *mut u32) = cvt_f32x2_to_f16x2(fast_silu(ag0[0]) * au0[0], fast_silu(ag0[1]) * au0[1]);
        *(base.add(c4) as *mut u32) = cvt_f32x2_to_f16x2(fast_silu(ag0[4]) * au0[4], fast_silu(ag0[5]) * au0[5]);
    }
    if r1 < rows {
        let base = act_sorted.add((m_start + r1) * il_u);
        *(base.add(c0) as *mut u32) = cvt_f32x2_to_f16x2(fast_silu(ag0[2]) * au0[2], fast_silu(ag0[3]) * au0[3]);
        *(base.add(c4) as *mut u32) = cvt_f32x2_to_f16x2(fast_silu(ag0[6]) * au0[6], fast_silu(ag0[7]) * au0[7]);
    }
}

/// Double-buffered Pure-Rust SM70 HMMA.884 NVFP4 QPN2 W2 prefill (`BM=32, BN=128, BK=32`)!
/// Grid: (max_tiles, H_dim / 128 = 16, 1), Block: (256, 1, 1), smem: 25600 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w2_hmma_prefill_bm32_f16(
    act_sorted: *const u16,
    down_codes: *const u32,
    down_scales: *const u32,
    tile_exp: *const i32,
    tile_start: *const i32,
    tile_count: *const i32,
    num_tiles: *const i32,
    sorted_enc: *const i32,
    w2_tmp: *mut u16,
    h_dim: i32,
    i_local: i32,
) {
    let t_idx = ctaid_x() as i32;
    if t_idx >= *num_tiles {
        return;
    }
    const STRIDE_B: u32 = 80;
    const SA_STAGE_B: u32 = 32 * STRIDE_B;  // 2560 B
    const SB_STAGE_B: u32 = 128 * STRIDE_B; // 10240 B

    let sb = smem_base_u32();
    let sa0 = sb;
    let sa1 = sb + SA_STAGE_B;
    let sb0 = sb + 2 * SA_STAGE_B;
    let sb1 = sb + 2 * SA_STAGE_B + SB_STAGE_B;

    let e = *tile_exp.add(t_idx as usize) as usize;
    let m_start = *tile_start.add(t_idx as usize) as usize;
    let rows = *tile_count.add(t_idx as usize) as usize;
    let h_tile = ctaid_y() as usize;
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;

    let h_u = h_dim as usize;
    let il_u = i_local as usize;
    let n_ksteps = il_u >> 5;
    let nb_h = h_u >> 4;
    let hb0 = h_tile * 8;

    // A: 32 rows x 4 u4 chunks = 128 u4 chunks
    let load_a = tid < 128;
    let ar = tid >> 2;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar * STRIDE_B + ac8 * 2;
    let a_ptr = if load_a && (ar as usize) < rows {
        act_sorted.add((m_start + (ar as usize)) * il_u + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    // B: 128 rows x 2 halves = 256 halves
    let b_row = tid >> 1;
    let b_hi = tid & 1;
    let h_blk = hb0 + ((b_row as usize) >> 4);
    let r16 = (b_row as usize) & 15;
    let b_tile = e * nb_h + h_blk;
    let dc_base = down_codes.add(b_tile * n_ksteps * 64 + r16 * 4 + (b_hi as usize) * 2);
    let ds_base = down_scales.add(b_tile * n_ksteps * 16 + r16);
    let b_st_off = b_row * STRIDE_B + b_hi * 32;

    // 8 warps = 2M x 4N -> each warp owns 16M x 32N (acc00, acc01)
    let warp_m = (warp >> 2) * 16;
    let warp_n = (warp & 3) * 32;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row_b = (warp_m + qp_m + group * 4 + t) * STRIDE_B;
    let b_row_b0 = (warp_n + qp_n + group * 4 + t) * STRIDE_B;
    let b_row_b1 = b_row_b0 + 16 * STRIDE_B;

    {
        if load_a {
            let av = if !a_ptr.is_null() { ldg_u4(a_ptr as *const u32) } else { [0u32; 4] };
            sts_u4(sa0 + a_st_off, av);
        }
        let cv = ldg_u2(dc_base);
        let sw = *ds_base;
        let sh = if b_hi == 0 { sw & 0xFFFF } else { sw >> 16 };
        deq_e2m1_16_sts(cv[0], cv[1], sh | (sh << 16), sb0 + b_st_off);
    }
    bar_sync();

    let mut acc00 = [0.0f32; 8];
    let mut acc01 = [0.0f32; 8];
    let mut stage = 0u32;
    let mut kb = 0usize;
    while kb < n_ksteps {
        let (ca, cb, na, nb) = if stage == 0 { (sa0, sb0, sa1, sb1) } else { (sa1, sb1, sa0, sb0) };
        let kb_n = kb + 1;
        let has_next = kb_n < n_ksteps;

        let mut av_n = [0u32; 4];
        let mut cv_n = [0u32; 2];
        let mut sw_n = 0u32;
        if has_next {
            if !a_ptr.is_null() { av_n = ldg_u4(a_ptr.add(kb_n * 32) as *const u32); }
            cv_n = ldg_u2(dc_base.add(kb_n * 64));
            sw_n = *ds_base.add(kb_n * 16);
        }

        let mut kk_b = 0u32;
        while kk_b < 64 {
            let a0 = lds_u2(ca + a_row_b + kk_b);
            let b0 = lds_u2(cb + b_row_b0 + kk_b);
            let b1 = lds_u2(cb + b_row_b1 + kk_b);
            acc00 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc01);
            kk_b += 8;
        }

        if has_next {
            if load_a { sts_u4(na + a_st_off, av_n); }
            let sh = if b_hi == 0 { sw_n & 0xFFFF } else { sw_n >> 16 };
            deq_e2m1_16_sts(cv_n[0], cv_n[1], sh | (sh << 16), nb + b_st_off);
            bar_sync();
        }
        stage ^= 1;
        kb = kb_n;
    }

    bar_sync();
    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;
    let st_tile = |acc: [f32; 8], rm: u32, cn: u32| {
        let r0 = rm + r_base;
        let r1 = r0 + 2;
        let c0 = (cn + c_base) * 2;
        sts_u32(sb + r0 * 256 + c0, cvt_f32x2_to_f16x2(acc[0], acc[1]));
        sts_u32(sb + r0 * 256 + c0 + 8, cvt_f32x2_to_f16x2(acc[4], acc[5]));
        sts_u32(sb + r1 * 256 + c0, cvt_f32x2_to_f16x2(acc[2], acc[3]));
        sts_u32(sb + r1 * 256 + c0 + 8, cvt_f32x2_to_f16x2(acc[6], acc[7]));
    };
    st_tile(acc00, warp_m + qp_m, warp_n + qp_n);
    st_tile(acc01, warp_m + qp_m, warp_n + 16 + qp_n);
    bar_sync();

    let oc = (tid & 15) * 8;
    let gn = h_tile * 128 + (oc as usize);
    let mut step = 0u32;
    while step < 2 {
        let r = (tid >> 4) + step * 16;
        if (r as usize) < rows {
            let v = lds_u4(sb + r * 256 + oc * 2);
            let dst_slot = *sorted_enc.add(m_start + (r as usize)) as usize;
            stg_u4(w2_tmp.add(dst_slot * h_u + gn) as *mut u32, v);
        }
        step += 1;
    }
}
