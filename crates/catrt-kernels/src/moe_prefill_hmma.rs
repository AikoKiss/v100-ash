//! Pure-Rust Volta SM70 HMMA.884 NVFP4 QPN2 MoE Prefill Kernels!
//! Adaptive `BM = 16 / 32 / 64` tiling, 256-thread parallel prefix-sum tile planners,
//! multi-accumulator RAW-free HMMA loops, true `.shared` `LDS`/`STS`,
//! ZERO-LUT branchless register E2M1 dequant, and bank-conflict-free `272`-byte padded `s_out` epilogues.

use crate::sm70_intrinsics::*;

#[inline(always)]
unsafe fn deq_e2m1_16_sts(c0: u32, c1: u32, scale_h2: u32, dst_off: u32) {
    sts_u4(dst_off, deq_e2m1x8_prescaled_f16x2(c0, scale_h2));
    sts_u4(dst_off + 16, deq_e2m1x8_prescaled_f16x2(c1, scale_h2));
}

#[inline(always)]
unsafe fn plan_tiles_parallel<const BM: i32>(
    offsets: *const i32,
    perm: *const i32,
    tile_exp: *mut i32,
    tile_start: *mut i32,
    tile_count: *mut i32,
    num_tiles: *mut i32,
    sorted_tok: *mut i32,
    total_slots: i32,
) {
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let ts = if total_slots > 0 { total_slots as usize } else { 0 };

    let mut i = tid;
    while i < ts {
        let enc = *perm.add(i) as usize;
        *sorted_tok.add(i) = (enc >> 3) as i32;
        i += 256;
    }

    let beg = *offsets.add(tid);
    let end = *offsets.add(tid + 1);
    let span = if end > beg { (end - beg) as u32 } else { 0u32 };
    let bm_u = BM as u32;
    let my_tiles = ((span + bm_u - 1) / bm_u) as i32;

    let mut incl = my_tiles;
    macro_rules! shup {
        ($v:ident, $d:expr) => {{
            let t = shfl_up_i32($v, $d);
            if lane >= $d { $v += t; }
        }};
    }
    shup!(incl, 1); shup!(incl, 2); shup!(incl, 4); shup!(incl, 8); shup!(incl, 16);

    let s_w = dyn_smem_ptr() as *mut i32; // [16] i32 = 64 B
    if lane == 31 {
        *s_w.add(warp) = incl;
    }
    bar_sync();
    if warp == 0 {
        let ow = if lane < 8 { *s_w.add(lane) } else { 0 };
        let mut wi = ow;
        shup!(wi, 1); shup!(wi, 2); shup!(wi, 4);
        if lane < 8 {
            *s_w.add(8 + lane) = wi - ow;
        }
    }
    bar_sync();

    let base_t = *s_w.add(8 + warp) + (incl - my_tiles);
    if tid == 255 {
        *num_tiles = base_t + my_tiles;
    }
    let mut cur = beg;
    let mut t = 0i32;
    while t < my_tiles {
        let rem = end - cur;
        let cnt = if rem > BM { BM } else { rem };
        let dst = (base_t + t) as usize;
        *tile_exp.add(dst) = tid as i32;
        *tile_start.add(dst) = cur;
        *tile_count.add(dst) = cnt;
        cur += cnt;
        t += 1;
    }
}

/// 256-thread parallel BM=64 tile planner for HMMA MoE prefill (`M > 768`).
/// Grid: (1, 1, 1), Block: (256, 1, 1), smem: 64 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_plan_tiles_prefill(
    offsets: *const i32,
    perm: *const i32,
    tile_exp: *mut i32,
    tile_start: *mut i32,
    tile_count: *mut i32,
    num_tiles: *mut i32,
    sorted_tok: *mut i32,
    total_slots: i32,
) {
    plan_tiles_parallel::<64>(offsets, perm, tile_exp, tile_start, tile_count, num_tiles, sorted_tok, total_slots);
}

/// 256-thread parallel BM=32 tile planner for HMMA MoE prefill (`M = 193..768`).
/// Grid: (1, 1, 1), Block: (256, 1, 1), smem: 64 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_plan_tiles_prefill_bm32(
    offsets: *const i32,
    perm: *const i32,
    tile_exp: *mut i32,
    tile_start: *mut i32,
    tile_count: *mut i32,
    num_tiles: *mut i32,
    sorted_tok: *mut i32,
    total_slots: i32,
) {
    plan_tiles_parallel::<32>(offsets, perm, tile_exp, tile_start, tile_count, num_tiles, sorted_tok, total_slots);
}

/// 256-thread parallel BM=16 tile planner for HMMA MoE prefill (`M = 17..192`).
/// Grid: (1, 1, 1), Block: (256, 1, 1), smem: 64 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_plan_tiles_prefill_bm16(
    offsets: *const i32,
    perm: *const i32,
    tile_exp: *mut i32,
    tile_start: *mut i32,
    tile_count: *mut i32,
    num_tiles: *mut i32,
    sorted_tok: *mut i32,
    total_slots: i32,
) {
    plan_tiles_parallel::<16>(offsets, perm, tile_exp, tile_start, tile_count, num_tiles, sorted_tok, total_slots);
}

/// Double-buffered Pure-Rust SM70 HMMA.884 NVFP4 QPN2 W13 + SwiGLU prefill (`BM=64, BN_half=64, BK=32`).
/// 8 warps = `2M x 4N` (each warp `32M x 16N` gate + `32M x 16N` up, `Grid.y = I_local / 64` -> HALF the CTAs & 2x fewer A reads!).
/// 256 threads cooperatively dequant 64 gate + 64 up rows (each thread loads 16 nibbles = `ldg_u2`) + `lds_u4` inner loop.
/// Grid: (max_tiles, I_local / 64, 1), Block: (256, 1, 1), smem: 30720 bytes.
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
    const STRIDE_B: u32 = 80;
    const SA_STAGE_B: u32 = 64 * STRIDE_B; // 5120 B
    const SB_STAGE_B: u32 = 64 * STRIDE_B; // 5120 B

    // Double-buffered SMEM (2 * (5120 + 5120 + 5120) = 30720 B -> 2 CTAs/SM fits in 64 KiB, keeping 64 KiB L1!):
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
    let n_blk64 = ctaid_y() as usize;
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;

    let nb_total = (i_local as usize) >> 4;
    let nb0 = n_blk64 * 4;
    let il_u = i_local as usize;

    // A loader: 256 threads load 64 rows x 4 u4 chunks (1 u4 per thread!)
    let ar = tid >> 2;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar * STRIDE_B + ac8 * 2;
    let a_row_ptr = if (ar as usize) < rows {
        x.add((*sorted_tok.add(m_start + (ar as usize)) as usize) * 2048 + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    // B loader: 256 threads = 64 gate rows x 2 halves + 64 up rows x 2 halves
    let b_row_id = tid >> 1;
    let b_hi = tid & 1;
    let is_up = b_row_id >= 64;
    let local_n = b_row_id & 63;
    let n_blk = nb0 + ((local_n as usize) >> 4);
    let r16 = (local_n as usize) & 15;
    let tile_idx = e * nb_total + n_blk;
    let c_base = (if is_up { up_codes } else { gate_codes }).add(tile_idx * 64 * 64 + r16 * 4 + (b_hi as usize) * 2);
    let s_base = (if is_up { up_scales } else { gate_scales }).add(tile_idx * 64 * 16 + r16);
    let b_st_off = local_n * STRIDE_B + b_hi * 32;

    // 8 warps = 2M x 4N -> each warp covers 32M x 16N (ag0/ag1, au0/au1)
    let warp_m = (warp >> 2) * 32;
    let warp_n = (warp & 3) * 16;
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
            let a0 = lds_u4(ca + a_row_b0 + kk_b);
            let a1 = lds_u4(ca + a_row_b1 + kk_b);
            let gv = lds_u4(cbg + b_row_b + kk_b);
            let uv = lds_u4(cbu + b_row_b + kk_b);
            ag0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], gv[0], gv[1], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], uv[0], uv[1], au0);
            ag1 = mma_m8n8k4_row_col_f32(a1[0], a1[1], gv[0], gv[1], ag1);
            au1 = mma_m8n8k4_row_col_f32(a1[0], a1[1], uv[0], uv[1], au1);
            ag0 = mma_m8n8k4_row_col_f32(a0[2], a0[3], gv[2], gv[3], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[2], a0[3], uv[2], uv[3], au0);
            ag1 = mma_m8n8k4_row_col_f32(a1[2], a1[3], gv[2], gv[3], ag1);
            au1 = mma_m8n8k4_row_col_f32(a1[2], a1[3], uv[2], uv[3], au1);
            kk_b += 16;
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

    let c0 = n_blk64 * 64 + ((warp_n + qp_n + (t & 2)) as usize);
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

/// Double-buffered ZERO-ATOMIC Pure-Rust SM70 HMMA.884 NVFP4 QPN2 W2 prefill (`BM=64, BN=128, BK=32`).
/// Padded `272`-byte epilogue `s_out[64][136]` (`17,408 B <= 30,720 B`) eliminates 8-way bank conflicts.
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
    const OUT_STRIDE_B: u32 = 272; // 128 * 2 + 16 B padding
    const SA_STAGE_B: u32 = 64 * STRIDE_B; // 5120 B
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

    let ar = tid >> 2;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar * STRIDE_B + ac8 * 2;
    let a_ptr = if (ar as usize) < rows {
        act_sorted.add((m_start + (ar as usize)) * il_u + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    let b_row = tid >> 1;
    let b_hi = tid & 1;
    let h_blk = hb0 + ((b_row as usize) >> 4);
    let r16 = (b_row as usize) & 15;
    let b_tile = e * nb_h + h_blk;
    let dc_base = down_codes.add(b_tile * n_ksteps * 64 + r16 * 4 + (b_hi as usize) * 2);
    let ds_base = down_scales.add(b_tile * n_ksteps * 16 + r16);
    let b_st_off = b_row * STRIDE_B + b_hi * 32;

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

        let mut kk_b = 0u32;
        while kk_b < 64 {
            let a0 = lds_u4(ca + a_row_b0 + kk_b);
            let a1 = lds_u4(ca + a_row_b1 + kk_b);
            let b0 = lds_u4(cb + b_row_b0 + kk_b);
            let b1 = lds_u4(cb + b_row_b1 + kk_b);
            acc00 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc01);
            acc10 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b0[0], b0[1], acc10);
            acc11 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b1[0], b1[1], acc11);
            acc00 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b0[2], b0[3], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b1[2], b1[3], acc01);
            acc10 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b0[2], b0[3], acc10);
            acc11 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b1[2], b1[3], acc11);
            kk_b += 16;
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

    bar_sync();
    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;
    let st_tile = |acc: [f32; 8], rm: u32, cn: u32| {
        let r0 = rm + r_base;
        let r1 = r0 + 2;
        let c0 = (cn + c_base) * 2;
        sts_u32(sb + r0 * OUT_STRIDE_B + c0, cvt_f32x2_to_f16x2(acc[0], acc[1]));
        sts_u32(sb + r0 * OUT_STRIDE_B + c0 + 8, cvt_f32x2_to_f16x2(acc[4], acc[5]));
        sts_u32(sb + r1 * OUT_STRIDE_B + c0, cvt_f32x2_to_f16x2(acc[2], acc[3]));
        sts_u32(sb + r1 * OUT_STRIDE_B + c0 + 8, cvt_f32x2_to_f16x2(acc[6], acc[7]));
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
            let v = lds_u4(sb + r * OUT_STRIDE_B + oc * 2);
            let dst_slot = *sorted_enc.add(m_start + (r as usize)) as usize;
            stg_u4(w2_tmp.add(dst_slot * h_u + gn) as *mut u32, v);
        }
        step += 1;
    }
}

/// Reduce 8 MoE W2 outputs + shared expert * sigmoid -> FP16 + 128-bit P2P writeback.
/// Grid: (M, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_reduce_8_shared_p2p_f16(
    w2_tmp: *const u16,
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

/// Double-buffered Pure-Rust SM70 HMMA.884 NVFP4 QPN2 W13 + SwiGLU prefill (`BM=32, BN_half=64, BK=32`).
/// 8 warps = `2M x 4N` (each warp `16M x 16N` gate + `16M x 16N` up, `Grid.y = I_local / 64` -> HALF the CTAs & 2x fewer A reads!).
/// Grid: (max_tiles, I_local / 64, 1), Block: (256, 1, 1), smem: 25600 bytes.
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
    const SB_STAGE_B: u32 = 64 * STRIDE_B; // 5120 B

    // Double-buffered SMEM (2 * (2560 + 5120 + 5120) = 25600 B -> 2 CTAs/SM fits in 64 KiB, keeping 64 KiB L1!):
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
    let n_blk64 = ctaid_y() as usize;
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;

    let nb_total = (i_local as usize) >> 4;
    let nb0 = n_blk64 * 4;
    let il_u = i_local as usize;

    let load_a = tid < 128;
    let ar0 = tid >> 2;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar0 * STRIDE_B + ac8 * 2;
    let a_row_ptr = if load_a && (ar0 as usize) < rows {
        x.add((*sorted_tok.add(m_start + (ar0 as usize)) as usize) * 2048 + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    let b_row_id = tid >> 1;
    let b_hi = tid & 1;
    let is_up = b_row_id >= 64;
    let local_n = b_row_id & 63;
    let n_blk = nb0 + ((local_n as usize) >> 4);
    let r16 = (local_n as usize) & 15;
    let tile_idx = e * nb_total + n_blk;
    let c_base = (if is_up { up_codes } else { gate_codes }).add(tile_idx * 64 * 64 + r16 * 4 + (b_hi as usize) * 2);
    let s_base = (if is_up { up_scales } else { gate_scales }).add(tile_idx * 64 * 16 + r16);
    let b_st_off = local_n * STRIDE_B + b_hi * 32;

    let warp_m = (warp >> 2) * 16;
    let warp_n = (warp & 3) * 16;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row_b = (warp_m + qp_m + group * 4 + t) * STRIDE_B;
    let b_row_b = (warp_n + qp_n + group * 4 + t) * STRIDE_B;

    let mut ag0 = [0.0f32; 8];
    let mut au0 = [0.0f32; 8];

    {
        if load_a {
            let av = if !a_row_ptr.is_null() { ldg_u4(a_row_ptr as *const u32) } else { [0u32; 4] };
            sts_u4(sa0 + a_st_off, av);
        }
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
            let a0 = lds_u4(ca + a_row_b + kk_b);
            let gv = lds_u4(cbg + b_row_b + kk_b);
            let uv = lds_u4(cbu + b_row_b + kk_b);
            ag0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], gv[0], gv[1], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], uv[0], uv[1], au0);
            ag0 = mma_m8n8k4_row_col_f32(a0[2], a0[3], gv[2], gv[3], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[2], a0[3], uv[2], uv[3], au0);
            kk_b += 16;
        }

        if has_next {
            if load_a { sts_u4(na + a_st_off, av_n); }
            let sh = if b_hi == 0 { sw_n & 0xFFFF } else { sw_n >> 16 };
            let dst_b = (if is_up { nbu } else { nbg }) + b_st_off;
            deq_e2m1_16_sts(cv_n[0], cv_n[1], sh | (sh << 16), dst_b);
            bar_sync();
        }
        stage ^= 1;
        kb = kb_n;
    }

    let c0 = n_blk64 * 64 + ((warp_n + qp_n + (t & 2)) as usize);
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

/// Double-buffered Pure-Rust SM70 HMMA.884 NVFP4 QPN2 W2 prefill (`BM=32, BN=128, BK=32`).
/// Padded `272`-byte epilogue `s_out[32][136]` (`8,704 B <= 25,600 B`) eliminates 8-way bank conflicts.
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
    const OUT_STRIDE_B: u32 = 272;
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

    let load_a = tid < 128;
    let ar = tid >> 2;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar * STRIDE_B + ac8 * 2;
    let a_ptr = if load_a && (ar as usize) < rows {
        act_sorted.add((m_start + (ar as usize)) * il_u + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    let b_row = tid >> 1;
    let b_hi = tid & 1;
    let h_blk = hb0 + ((b_row as usize) >> 4);
    let r16 = (b_row as usize) & 15;
    let b_tile = e * nb_h + h_blk;
    let dc_base = down_codes.add(b_tile * n_ksteps * 64 + r16 * 4 + (b_hi as usize) * 2);
    let ds_base = down_scales.add(b_tile * n_ksteps * 16 + r16);
    let b_st_off = b_row * STRIDE_B + b_hi * 32;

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
            let a0 = lds_u4(ca + a_row_b + kk_b);
            let b0 = lds_u4(cb + b_row_b0 + kk_b);
            let b1 = lds_u4(cb + b_row_b1 + kk_b);
            acc00 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc01);
            acc00 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b0[2], b0[3], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b1[2], b1[3], acc01);
            kk_b += 16;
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
        sts_u32(sb + r0 * OUT_STRIDE_B + c0, cvt_f32x2_to_f16x2(acc[0], acc[1]));
        sts_u32(sb + r0 * OUT_STRIDE_B + c0 + 8, cvt_f32x2_to_f16x2(acc[4], acc[5]));
        sts_u32(sb + r1 * OUT_STRIDE_B + c0, cvt_f32x2_to_f16x2(acc[2], acc[3]));
        sts_u32(sb + r1 * OUT_STRIDE_B + c0 + 8, cvt_f32x2_to_f16x2(acc[6], acc[7]));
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
            let v = lds_u4(sb + r * OUT_STRIDE_B + oc * 2);
            let dst_slot = *sorted_enc.add(m_start + (r as usize)) as usize;
            stg_u4(w2_tmp.add(dst_slot * h_u + gn) as *mut u32, v);
        }
        step += 1;
    }
}

/// Double-buffered Pure-Rust SM70 HMMA.884 NVFP4 QPN2 W13 + SwiGLU prefill (`BM=16, BN_half=64, BK=32`).
/// 4 warps = `1M x 4N` (each warp `16M x 16N` gate + `16M x 16N` up, `Grid.y = I_local / 64 = 4` -> HALF the CTAs!).
/// Full 128-bit `ldg_u4` B-code loads (1 full 32-nibble row per thread) + 4 CTAs/SM occupancy (`23,040 B` SMEM).
/// Grid: (max_tiles, I_local / 64, 1), Block: (128, 1, 1), smem: 23040 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w13_swiglu_hmma_prefill_bm16(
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
    const SA_STAGE_B: u32 = 16 * STRIDE_B; // 1280 B
    const SB_STAGE_B: u32 = 64 * STRIDE_B; // 5120 B

    // Double-buffered SMEM (2 * (1280 + 5120 + 5120) = 23040 B):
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
    let n_blk64 = ctaid_y() as usize;
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;

    let nb_total = (i_local as usize) >> 4;
    let nb0 = n_blk64 * 4;
    let il_u = i_local as usize;

    // A loader: first 64 threads load 16 rows x 4 u4 chunks
    let load_a = tid < 64;
    let ar0 = tid >> 2;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar0 * STRIDE_B + ac8 * 2;
    let a_row_ptr = if load_a && (ar0 as usize) < rows {
        x.add((*sorted_tok.add(m_start + (ar0 as usize)) as usize) * 2048 + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    // B loader: 128 threads = 64 gate rows + 64 up rows (each thread loads 1 full 32-nibble row via ldg_u4!)
    let is_up = tid >= 64;
    let local_n = tid & 63;
    let n_blk = nb0 + ((local_n as usize) >> 4);
    let r16 = (local_n as usize) & 15;
    let tile_idx = e * nb_total + n_blk;
    let c_base = (if is_up { up_codes } else { gate_codes }).add(tile_idx * 64 * 64 + r16 * 4);
    let s_base = (if is_up { up_scales } else { gate_scales }).add(tile_idx * 64 * 16 + r16);
    let b_st_off = local_n * STRIDE_B;

    // 4 warps = 1M x 4N -> each warp covers 16M x 16N (ag0, au0)
    let warp_n = warp * 16;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row_b = (qp_m + group * 4 + t) * STRIDE_B;
    let b_row_b = (warp_n + qp_n + group * 4 + t) * STRIDE_B;

    let mut ag0 = [0.0f32; 8];
    let mut au0 = [0.0f32; 8];

    {
        if load_a {
            let av = if !a_row_ptr.is_null() { ldg_u4(a_row_ptr as *const u32) } else { [0u32; 4] };
            sts_u4(sa0 + a_st_off, av);
        }
        let cv = ldg_u4(c_base);
        let sw = *s_base;
        let s0 = sw & 0xFFFF;
        let s1 = sw >> 16;
        let dst_b = (if is_up { sbu0 } else { sbg0 }) + b_st_off;
        deq_e2m1_16_sts(cv[0], cv[1], s0 | (s0 << 16), dst_b);
        deq_e2m1_16_sts(cv[2], cv[3], s1 | (s1 << 16), dst_b + 32);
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
        let mut cv_n = [0u32; 4];
        let mut sw_n = 0u32;
        if has_next {
            if !a_row_ptr.is_null() { av_n = ldg_u4(a_row_ptr.add(kb_n * 32) as *const u32); }
            cv_n = ldg_u4(c_base.add(kb_n * 64));
            sw_n = *s_base.add(kb_n * 16);
        }

        let mut kk_b = 0u32;
        while kk_b < 64 {
            let a0 = lds_u4(ca + a_row_b + kk_b);
            let gv = lds_u4(cbg + b_row_b + kk_b);
            let uv = lds_u4(cbu + b_row_b + kk_b);
            ag0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], gv[0], gv[1], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], uv[0], uv[1], au0);
            ag0 = mma_m8n8k4_row_col_f32(a0[2], a0[3], gv[2], gv[3], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[2], a0[3], uv[2], uv[3], au0);
            kk_b += 16;
        }

        if has_next {
            if load_a { sts_u4(na + a_st_off, av_n); }
            let s0 = sw_n & 0xFFFF;
            let s1 = sw_n >> 16;
            let dst_b = (if is_up { nbu } else { nbg }) + b_st_off;
            deq_e2m1_16_sts(cv_n[0], cv_n[1], s0 | (s0 << 16), dst_b);
            deq_e2m1_16_sts(cv_n[2], cv_n[3], s1 | (s1 << 16), dst_b + 32);
            bar_sync();
        }
        stage ^= 1;
        kb = kb_n;
    }

    let c0 = n_blk64 * 64 + ((warp_n + qp_n + (t & 2)) as usize);
    let c4 = c0 + 4;
    let r0 = (qp_m + group * 4 + (t & 1)) as usize;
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

/// Double-buffered Pure-Rust SM70 HMMA.884 NVFP4 QPN2 W2 prefill (`BM=16, BN=128, BK=32`).
/// 4 warps = `1M x 4N` (`Block: (128, 1, 1)`, half the threadblock of BM=32, 128-bit `ldg_u4` B loads,
/// padded `272`-byte epilogue `s_out[16][136]`, `23,040 B` SMEM -> 4 CTAs/SM).
/// Grid: (max_tiles, H_dim / 128 = 16, 1), Block: (128, 1, 1), smem: 23040 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w2_hmma_prefill_bm16_f16(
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
    const OUT_STRIDE_B: u32 = 272;
    const SA_STAGE_B: u32 = 16 * STRIDE_B;  // 1280 B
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

    let load_a = tid < 64;
    let ar = tid >> 2;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar * STRIDE_B + ac8 * 2;
    let a_ptr = if load_a && (ar as usize) < rows {
        act_sorted.add((m_start + (ar as usize)) * il_u + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    // B: 128 rows x 32 nibbles across 128 threads -> 1 full 32-nibble row per thread via ldg_u4!
    let b_row = tid;
    let h_blk = hb0 + ((b_row as usize) >> 4);
    let r16 = (b_row as usize) & 15;
    let b_tile = e * nb_h + h_blk;
    let dc_base = down_codes.add(b_tile * n_ksteps * 64 + r16 * 4);
    let ds_base = down_scales.add(b_tile * n_ksteps * 16 + r16);
    let b_st_off = b_row * STRIDE_B;

    // 4 warps = 1M x 4N -> each warp owns 16M x 32N (acc00, acc01)
    let warp_n = warp * 32;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row_b = (qp_m + group * 4 + t) * STRIDE_B;
    let b_row_b0 = (warp_n + qp_n + group * 4 + t) * STRIDE_B;
    let b_row_b1 = b_row_b0 + 16 * STRIDE_B;

    {
        if load_a {
            let av = if !a_ptr.is_null() { ldg_u4(a_ptr as *const u32) } else { [0u32; 4] };
            sts_u4(sa0 + a_st_off, av);
        }
        let cv = ldg_u4(dc_base);
        let sw = *ds_base;
        let s0 = sw & 0xFFFF;
        let s1 = sw >> 16;
        deq_e2m1_16_sts(cv[0], cv[1], s0 | (s0 << 16), sb0 + b_st_off);
        deq_e2m1_16_sts(cv[2], cv[3], s1 | (s1 << 16), sb0 + b_st_off + 32);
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
        let mut cv_n = [0u32; 4];
        let mut sw_n = 0u32;
        if has_next {
            if !a_ptr.is_null() { av_n = ldg_u4(a_ptr.add(kb_n * 32) as *const u32); }
            cv_n = ldg_u4(dc_base.add(kb_n * 64));
            sw_n = *ds_base.add(kb_n * 16);
        }

        let mut kk_b = 0u32;
        while kk_b < 64 {
            let a0 = lds_u4(ca + a_row_b + kk_b);
            let b0 = lds_u4(cb + b_row_b0 + kk_b);
            let b1 = lds_u4(cb + b_row_b1 + kk_b);
            acc00 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc01);
            acc00 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b0[2], b0[3], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b1[2], b1[3], acc01);
            kk_b += 16;
        }

        if has_next {
            if load_a { sts_u4(na + a_st_off, av_n); }
            let s0 = sw_n & 0xFFFF;
            let s1 = sw_n >> 16;
            deq_e2m1_16_sts(cv_n[0], cv_n[1], s0 | (s0 << 16), nb + b_st_off);
            deq_e2m1_16_sts(cv_n[2], cv_n[3], s1 | (s1 << 16), nb + b_st_off + 32);
            bar_sync();
        }
        stage ^= 1;
        kb = kb_n;
    }

    bar_sync();
    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;
    let st_tile = |acc: [f32; 8], cn: u32| {
        let r0 = qp_m + r_base;
        let r1 = r0 + 2;
        let c0 = (cn + c_base) * 2;
        sts_u32(sb + r0 * OUT_STRIDE_B + c0, cvt_f32x2_to_f16x2(acc[0], acc[1]));
        sts_u32(sb + r0 * OUT_STRIDE_B + c0 + 8, cvt_f32x2_to_f16x2(acc[4], acc[5]));
        sts_u32(sb + r1 * OUT_STRIDE_B + c0, cvt_f32x2_to_f16x2(acc[2], acc[3]));
        sts_u32(sb + r1 * OUT_STRIDE_B + c0 + 8, cvt_f32x2_to_f16x2(acc[6], acc[7]));
    };
    st_tile(acc00, warp_n + qp_n);
    st_tile(acc01, warp_n + 16 + qp_n);
    bar_sync();

    let oc = (tid & 15) * 8;
    let gn = h_tile * 128 + (oc as usize);
    let mut step = 0u32;
    while step < 2 {
        let r = (tid >> 4) + step * 8;
        if (r as usize) < rows {
            let v = lds_u4(sb + r * OUT_STRIDE_B + oc * 2);
            let dst_slot = *sorted_enc.add(m_start + (r as usize)) as usize;
            stg_u4(w2_tmp.add(dst_slot * h_u + gn) as *mut u32, v);
        }
        step += 1;
    }
}

// ============================================================================
// Wave 2 XOR-Swizzled SM70 HMMA.884 MoE Prefill Kernels (0 Bank Conflicts!)
// ============================================================================

#[inline(always)]
fn moe_swz64_b(row: u32) -> u32 {
    (((row >> 1) & 1) | ((row >> 2) & 2)) << 4
}

#[inline(always)]
unsafe fn deq_e2m1_16_sts_swz(c0: u32, c1: u32, scale_h2: u32, row_base: u32, b_hi: u32, swz: u32) {
    let k0_b = (b_hi << 5) ^ swz;
    let k1_b = k0_b ^ 16;
    sts_u4(row_base + k0_b, deq_e2m1x8_prescaled_f16x2(c0, scale_h2));
    sts_u4(row_base + k1_b, deq_e2m1x8_prescaled_f16x2(c1, scale_h2));
}

/// Wave 2 XOR-Swizzled `BM=64` NVFP4 W13+SwiGLU HMMA Prefill:
/// - `STRIDE_B=64` XOR-swizzled -> ZERO 2-way bank conflicts on `LDS.128`, `24,576 B` SMEM (down from `30,720 B`!)
/// - Streaming `ldcs_u2` on 1-use expert codes -> keeps `x` (reused 8x!) hot in L2!
/// - Coalesced `s_out[64][72]` (`9,216 B <= 24,576 B`) 128-bit `stg_u4` writeback (vs scattered 32-bit stores before!)
/// Grid: (max_tiles, I_local / 64, 1), Block: (256, 1, 1), smem: 24576 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w13_swiglu_hmma_prefill_v2(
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
    const STAGE_B: u32 = 64 * 64; // 4096 B -> 6 stages = 24576 B!
    let sb = smem_base_u32();
    let sa0 = sb;
    let sa1 = sb + STAGE_B;
    let sbg0 = sb + 2 * STAGE_B;
    let sbg1 = sb + 3 * STAGE_B;
    let sbu0 = sb + 4 * STAGE_B;
    let sbu1 = sb + 5 * STAGE_B;

    let e = *tile_exp.add(t_idx as usize) as usize;
    let m_start = *tile_start.add(t_idx as usize) as usize;
    let rows = *tile_count.add(t_idx as usize) as usize;
    let n_blk64 = ctaid_y() as usize;
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;

    let nb_total = (i_local as usize) >> 4;
    let nb0 = n_blk64 * 4;
    let il_u = i_local as usize;

    let ar = tid >> 2;
    let kc_b = (tid & 3) << 4;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar * 64 + (kc_b ^ moe_swz64_b(ar));
    let a_row_ptr = if (ar as usize) < rows {
        x.add((*sorted_tok.add(m_start + (ar as usize)) as usize) * 2048 + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    let b_row_id = tid >> 1;
    let b_hi = tid & 1;
    let is_up = b_row_id >= 64;
    let local_n = b_row_id & 63;
    let b_swz_st = moe_swz64_b(local_n);
    let b_row_off = local_n * 64;
    let n_blk = nb0 + ((local_n as usize) >> 4);
    let r16 = (local_n as usize) & 15;
    let tile_idx = e * nb_total + n_blk;
    let c_base = (if is_up { up_codes } else { gate_codes }).add(tile_idx * 64 * 64 + r16 * 4 + (b_hi as usize) * 2);
    let s_base = (if is_up { up_scales } else { gate_scales }).add(tile_idx * 64 * 16 + r16);

    let warp_m = (warp >> 2) * 32;
    let warp_n = (warp & 3) * 16;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row = warp_m + qp_m + group * 4 + t;
    let b_row = warp_n + qp_n + group * 4 + t;
    let a_row_b = a_row * 64;
    let b_row_b = b_row * 64;
    let a_swz = moe_swz64_b(a_row);
    let b_swz = moe_swz64_b(b_row);

    let mut ag0 = [0.0f32; 8]; let mut ag1 = [0.0f32; 8];
    let mut au0 = [0.0f32; 8]; let mut au1 = [0.0f32; 8];

    {
        let av = if !a_row_ptr.is_null() { ldg_u4(a_row_ptr as *const u32) } else { [0u32; 4] };
        sts_u4(sa0 + a_st_off, av);
        let cv = ldcs_u2(c_base);
        let sw = *s_base;
        let sh = if b_hi == 0 { sw & 0xFFFF } else { sw >> 16 };
        let dst_b = (if is_up { sbu0 } else { sbg0 }) + b_row_off;
        deq_e2m1_16_sts_swz(cv[0], cv[1], sh | (sh << 16), dst_b, b_hi, b_swz_st);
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
            cv_n = ldcs_u2(c_base.add(kb_n * 64));
            sw_n = *s_base.add(kb_n * 16);
        }

        let mut kk_b = 0u32;
        while kk_b < 64 {
            let a_addr = ca + a_row_b + (kk_b ^ a_swz);
            let b_k = b_row_b + (kk_b ^ b_swz);
            let a0 = lds_u4(a_addr);
            let a1 = lds_u4(a_addr + 1024);
            let gv = lds_u4(cbg + b_k);
            let uv = lds_u4(cbu + b_k);
            ag0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], gv[0], gv[1], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], uv[0], uv[1], au0);
            ag1 = mma_m8n8k4_row_col_f32(a1[0], a1[1], gv[0], gv[1], ag1);
            au1 = mma_m8n8k4_row_col_f32(a1[0], a1[1], uv[0], uv[1], au1);
            ag0 = mma_m8n8k4_row_col_f32(a0[2], a0[3], gv[2], gv[3], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[2], a0[3], uv[2], uv[3], au0);
            ag1 = mma_m8n8k4_row_col_f32(a1[2], a1[3], gv[2], gv[3], ag1);
            au1 = mma_m8n8k4_row_col_f32(a1[2], a1[3], uv[2], uv[3], au1);
            kk_b += 16;
        }

        if has_next {
            sts_u4(na + a_st_off, av_n);
            let sh = if b_hi == 0 { sw_n & 0xFFFF } else { sw_n >> 16 };
            let dst_b = (if is_up { nbu } else { nbg }) + b_row_off;
            deq_e2m1_16_sts_swz(cv_n[0], cv_n[1], sh | (sh << 16), dst_b, b_hi, b_swz_st);
            bar_sync();
        }
        stage ^= 1;
        kb = kb_n;
    }

    // Coalesced 128-bit stg_u4 epilogue via s_out[64][72] f16 (9,216 B <= 24,576 B)!
    bar_sync();
    const SO_B: u32 = 144;
    let r_base = group * 4 + (t & 1);
    let c0_b = (warp_n + qp_n + (t & 2)) * 2;
    let st_pair = |ag: [f32; 8], au: [f32; 8], rm: u32| {
        let r0 = rm + r_base; let r1 = r0 + 2;
        sts_u32(sb + r0 * SO_B + c0_b,     cvt_f32x2_to_f16x2(fast_silu(ag[0]) * au[0], fast_silu(ag[1]) * au[1]));
        sts_u32(sb + r0 * SO_B + c0_b + 8, cvt_f32x2_to_f16x2(fast_silu(ag[4]) * au[4], fast_silu(ag[5]) * au[5]));
        sts_u32(sb + r1 * SO_B + c0_b,     cvt_f32x2_to_f16x2(fast_silu(ag[2]) * au[2], fast_silu(ag[3]) * au[3]));
        sts_u32(sb + r1 * SO_B + c0_b + 8, cvt_f32x2_to_f16x2(fast_silu(ag[6]) * au[6], fast_silu(ag[7]) * au[7]));
    };
    st_pair(ag0, au0, warp_m + qp_m);
    st_pair(ag1, au1, warp_m + 16 + qp_m);
    bar_sync();

    let oc = (tid & 7) * 8; // 8 threads cover 64 cols
    let gn = n_blk64 * 64 + (oc as usize);
    let r0 = tid >> 3;      // 0..31
    if (r0 as usize) < rows {
        let v = lds_u4(sb + r0 * SO_B + oc * 2);
        stg_u4(act_sorted.add((m_start + (r0 as usize)) * il_u + gn) as *mut u32, v);
    }
    let r1 = r0 + 32;
    if (r1 as usize) < rows {
        let v = lds_u4(sb + r1 * SO_B + oc * 2);
        stg_u4(act_sorted.add((m_start + (r1 as usize)) * il_u + gn) as *mut u32, v);
    }
}

/// Wave 2 XOR-Swizzled `BM=64` NVFP4 W2 HMMA Prefill (`24,576 B` SMEM, ZERO bank conflicts, `ldcs_u2` on down_codes!).
/// Grid: (max_tiles, H_dim / 128 = 16, 1), Block: (256, 1, 1), smem: 24576 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w2_hmma_prefill_v2_f16(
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
    const SA_STAGE_B: u32 = 64 * 64;   // 4096 B
    const SB_STAGE_B: u32 = 128 * 64;  // 8192 B -> 2 stages = 24576 B!
    const OUT_STRIDE_B: u32 = 272;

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

    let ar = tid >> 2;
    let kc_b = (tid & 3) << 4;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar * 64 + (kc_b ^ moe_swz64_b(ar));
    let a_ptr = if (ar as usize) < rows {
        act_sorted.add((m_start + (ar as usize)) * il_u + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    let b_row = tid >> 1;
    let b_hi = tid & 1;
    let b_swz_st = moe_swz64_b(b_row);
    let b_row_off = b_row * 64;
    let h_blk = hb0 + ((b_row as usize) >> 4);
    let r16 = (b_row as usize) & 15;
    let b_tile = e * nb_h + h_blk;
    let dc_base = down_codes.add(b_tile * n_ksteps * 64 + r16 * 4 + (b_hi as usize) * 2);
    let ds_base = down_scales.add(b_tile * n_ksteps * 16 + r16);

    let warp_m = (warp >> 2) * 32;
    let warp_n = (warp & 3) * 32;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row = warp_m + qp_m + group * 4 + t;
    let b_row_ld = warp_n + qp_n + group * 4 + t;
    let a_row_b = a_row * 64;
    let b_row_b = b_row_ld * 64;
    let a_swz = moe_swz64_b(a_row);
    let b_swz = moe_swz64_b(b_row_ld);

    {
        let av = if !a_ptr.is_null() { ldg_u4(a_ptr as *const u32) } else { [0u32; 4] };
        sts_u4(sa0 + a_st_off, av);
        let cv = ldcs_u2(dc_base);
        let sw = *ds_base;
        let sh = if b_hi == 0 { sw & 0xFFFF } else { sw >> 16 };
        deq_e2m1_16_sts_swz(cv[0], cv[1], sh | (sh << 16), sb0 + b_row_off, b_hi, b_swz_st);
    }
    bar_sync();

    let mut acc00 = [0.0f32; 8]; let mut acc01 = [0.0f32; 8];
    let mut acc10 = [0.0f32; 8]; let mut acc11 = [0.0f32; 8];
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
            cv_n = ldcs_u2(dc_base.add(kb_n * 64));
            sw_n = *ds_base.add(kb_n * 16);
        }

        let mut kk_b = 0u32;
        while kk_b < 64 {
            let a_addr = ca + a_row_b + (kk_b ^ a_swz);
            let b_addr = cb + b_row_b + (kk_b ^ b_swz);
            let a0 = lds_u4(a_addr);
            let a1 = lds_u4(a_addr + 1024);
            let b0 = lds_u4(b_addr);
            let b1 = lds_u4(b_addr + 1024);
            acc00 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc01);
            acc10 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b0[0], b0[1], acc10);
            acc11 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b1[0], b1[1], acc11);
            acc00 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b0[2], b0[3], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b1[2], b1[3], acc01);
            acc10 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b0[2], b0[3], acc10);
            acc11 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b1[2], b1[3], acc11);
            kk_b += 16;
        }

        if has_next {
            sts_u4(na + a_st_off, av_n);
            let sh = if b_hi == 0 { sw_n & 0xFFFF } else { sw_n >> 16 };
            deq_e2m1_16_sts_swz(cv_n[0], cv_n[1], sh | (sh << 16), nb + b_row_off, b_hi, b_swz_st);
            bar_sync();
        }
        stage ^= 1;
        kb = kb_n;
    }

    bar_sync();
    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;
    let st_tile = |acc: [f32; 8], rm: u32, cn: u32| {
        let r0 = rm + r_base; let r1 = r0 + 2;
        let c0 = (cn + c_base) * 2;
        sts_u32(sb + r0 * OUT_STRIDE_B + c0, cvt_f32x2_to_f16x2(acc[0], acc[1]));
        sts_u32(sb + r0 * OUT_STRIDE_B + c0 + 8, cvt_f32x2_to_f16x2(acc[4], acc[5]));
        sts_u32(sb + r1 * OUT_STRIDE_B + c0, cvt_f32x2_to_f16x2(acc[2], acc[3]));
        sts_u32(sb + r1 * OUT_STRIDE_B + c0 + 8, cvt_f32x2_to_f16x2(acc[6], acc[7]));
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
            let v = lds_u4(sb + r * OUT_STRIDE_B + oc * 2);
            let dst_slot = *sorted_enc.add(m_start + (r as usize)) as usize;
            stg_u4(w2_tmp.add(dst_slot * h_u + gn) as *mut u32, v);
        }
        step += 1;
    }
}

/// Wave 2 XOR-Swizzled `BM=32` NVFP4 W13+SwiGLU HMMA Prefill (`20,480 B` SMEM, 0 bank conflicts, `ldcs_u2`, coalesced `s_out`!).
/// Grid: (max_tiles, I_local / 64, 1), Block: (256, 1, 1), smem: 20480 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w13_swiglu_hmma_prefill_bm32_v2(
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
    if t_idx >= *num_tiles { return; }
    const SA_STAGE_B: u32 = 32 * 64; // 2048 B
    const SB_STAGE_B: u32 = 64 * 64; // 4096 B -> total = 20480 B!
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
    let n_blk64 = ctaid_y() as usize;
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let nb_total = (i_local as usize) >> 4;
    let nb0 = n_blk64 * 4;
    let il_u = i_local as usize;

    let load_a = tid < 128;
    let ar0 = tid >> 2;
    let kc_b = (tid & 3) << 4;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar0 * 64 + (kc_b ^ moe_swz64_b(ar0));
    let a_row_ptr = if load_a && (ar0 as usize) < rows {
        x.add((*sorted_tok.add(m_start + (ar0 as usize)) as usize) * 2048 + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    let b_row_id = tid >> 1;
    let b_hi = tid & 1;
    let is_up = b_row_id >= 64;
    let local_n = b_row_id & 63;
    let b_swz_st = moe_swz64_b(local_n);
    let b_row_off = local_n * 64;
    let n_blk = nb0 + ((local_n as usize) >> 4);
    let r16 = (local_n as usize) & 15;
    let tile_idx = e * nb_total + n_blk;
    let c_base = (if is_up { up_codes } else { gate_codes }).add(tile_idx * 64 * 64 + r16 * 4 + (b_hi as usize) * 2);
    let s_base = (if is_up { up_scales } else { gate_scales }).add(tile_idx * 64 * 16 + r16);

    let warp_m = (warp >> 2) * 16;
    let warp_n = (warp & 3) * 16;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row = warp_m + qp_m + group * 4 + t;
    let b_row = warp_n + qp_n + group * 4 + t;
    let a_row_b = a_row * 64;
    let b_row_b = b_row * 64;
    let a_swz = moe_swz64_b(a_row);
    let b_swz = moe_swz64_b(b_row);

    let mut ag0 = [0.0f32; 8];
    let mut au0 = [0.0f32; 8];
    {
        if load_a {
            let av = if !a_row_ptr.is_null() { ldg_u4(a_row_ptr as *const u32) } else { [0u32; 4] };
            sts_u4(sa0 + a_st_off, av);
        }
        let cv = ldcs_u2(c_base);
        let sw = *s_base;
        let sh = if b_hi == 0 { sw & 0xFFFF } else { sw >> 16 };
        let dst_b = (if is_up { sbu0 } else { sbg0 }) + b_row_off;
        deq_e2m1_16_sts_swz(cv[0], cv[1], sh | (sh << 16), dst_b, b_hi, b_swz_st);
    }
    bar_sync();

    let mut stage = 0u32;
    let mut kb = 0usize;
    while kb < 64 {
        let (ca, cbg, cbu, na, nbg, nbu) = if stage == 0 { (sa0, sbg0, sbu0, sa1, sbg1, sbu1) } else { (sa1, sbg1, sbu1, sa0, sbg0, sbu0) };
        let kb_n = kb + 1;
        let has_next = kb_n < 64;
        let mut av_n = [0u32; 4]; let mut cv_n = [0u32; 2]; let mut sw_n = 0u32;
        if has_next {
            if !a_row_ptr.is_null() { av_n = ldg_u4(a_row_ptr.add(kb_n * 32) as *const u32); }
            cv_n = ldcs_u2(c_base.add(kb_n * 64));
            sw_n = *s_base.add(kb_n * 16);
        }
        let mut kk_b = 0u32;
        while kk_b < 64 {
            let a0 = lds_u4(ca + a_row_b + (kk_b ^ a_swz));
            let b_k = b_row_b + (kk_b ^ b_swz);
            let gv = lds_u4(cbg + b_k);
            let uv = lds_u4(cbu + b_k);
            ag0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], gv[0], gv[1], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], uv[0], uv[1], au0);
            ag0 = mma_m8n8k4_row_col_f32(a0[2], a0[3], gv[2], gv[3], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[2], a0[3], uv[2], uv[3], au0);
            kk_b += 16;
        }
        if has_next {
            if load_a { sts_u4(na + a_st_off, av_n); }
            let sh = if b_hi == 0 { sw_n & 0xFFFF } else { sw_n >> 16 };
            let dst_b = (if is_up { nbu } else { nbg }) + b_row_off;
            deq_e2m1_16_sts_swz(cv_n[0], cv_n[1], sh | (sh << 16), dst_b, b_hi, b_swz_st);
            bar_sync();
        }
        stage ^= 1;
        kb = kb_n;
    }

    bar_sync();
    const SO_B: u32 = 144; // 32 * 144 = 4608 B <= 20480 B
    let r0 = warp_m + qp_m + group * 4 + (t & 1);
    let r1 = r0 + 2;
    let c0_b = (warp_n + qp_n + (t & 2)) * 2;
    sts_u32(sb + r0 * SO_B + c0_b,     cvt_f32x2_to_f16x2(fast_silu(ag0[0]) * au0[0], fast_silu(ag0[1]) * au0[1]));
    sts_u32(sb + r0 * SO_B + c0_b + 8, cvt_f32x2_to_f16x2(fast_silu(ag0[4]) * au0[4], fast_silu(ag0[5]) * au0[5]));
    sts_u32(sb + r1 * SO_B + c0_b,     cvt_f32x2_to_f16x2(fast_silu(ag0[2]) * au0[2], fast_silu(ag0[3]) * au0[3]));
    sts_u32(sb + r1 * SO_B + c0_b + 8, cvt_f32x2_to_f16x2(fast_silu(ag0[6]) * au0[6], fast_silu(ag0[7]) * au0[7]));
    bar_sync();

    let oc = (tid & 7) * 8;
    let gn = n_blk64 * 64 + (oc as usize);
    let rr = tid >> 3; // 0..31
    if (rr as usize) < rows {
        let v = lds_u4(sb + rr * SO_B + oc * 2);
        stg_u4(act_sorted.add((m_start + (rr as usize)) * il_u + gn) as *mut u32, v);
    }
}

/// Wave 2 XOR-Swizzled `BM=32` NVFP4 W2 HMMA Prefill (`20,480 B` SMEM, 0 bank conflicts, `ldcs_u2`).
/// Grid: (max_tiles, H_dim / 128 = 16, 1), Block: (256, 1, 1), smem: 20480 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w2_hmma_prefill_bm32_v2_f16(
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
    if t_idx >= *num_tiles { return; }
    const SA_STAGE_B: u32 = 32 * 64;
    const SB_STAGE_B: u32 = 128 * 64;
    const OUT_STRIDE_B: u32 = 272;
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

    let load_a = tid < 128;
    let ar = tid >> 2;
    let kc_b = (tid & 3) << 4;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar * 64 + (kc_b ^ moe_swz64_b(ar));
    let a_ptr = if load_a && (ar as usize) < rows {
        act_sorted.add((m_start + (ar as usize)) * il_u + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    let b_row = tid >> 1;
    let b_hi = tid & 1;
    let b_swz_st = moe_swz64_b(b_row);
    let b_row_off = b_row * 64;
    let h_blk = hb0 + ((b_row as usize) >> 4);
    let r16 = (b_row as usize) & 15;
    let b_tile = e * nb_h + h_blk;
    let dc_base = down_codes.add(b_tile * n_ksteps * 64 + r16 * 4 + (b_hi as usize) * 2);
    let ds_base = down_scales.add(b_tile * n_ksteps * 16 + r16);

    let warp_m = (warp >> 2) * 16;
    let warp_n = (warp & 3) * 32;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row = warp_m + qp_m + group * 4 + t;
    let b_row_ld = warp_n + qp_n + group * 4 + t;
    let a_row_b = a_row * 64;
    let b_row_b = b_row_ld * 64;
    let a_swz = moe_swz64_b(a_row);
    let b_swz = moe_swz64_b(b_row_ld);

    {
        if load_a {
            let av = if !a_ptr.is_null() { ldg_u4(a_ptr as *const u32) } else { [0u32; 4] };
            sts_u4(sa0 + a_st_off, av);
        }
        let cv = ldcs_u2(dc_base);
        let sw = *ds_base;
        let sh = if b_hi == 0 { sw & 0xFFFF } else { sw >> 16 };
        deq_e2m1_16_sts_swz(cv[0], cv[1], sh | (sh << 16), sb0 + b_row_off, b_hi, b_swz_st);
    }
    bar_sync();

    let mut acc00 = [0.0f32; 8]; let mut acc01 = [0.0f32; 8];
    let mut stage = 0u32;
    let mut kb = 0usize;
    while kb < n_ksteps {
        let (ca, cb, na, nb) = if stage == 0 { (sa0, sb0, sa1, sb1) } else { (sa1, sb1, sa0, sb0) };
        let kb_n = kb + 1;
        let has_next = kb_n < n_ksteps;
        let mut av_n = [0u32; 4]; let mut cv_n = [0u32; 2]; let mut sw_n = 0u32;
        if has_next {
            if !a_ptr.is_null() { av_n = ldg_u4(a_ptr.add(kb_n * 32) as *const u32); }
            cv_n = ldcs_u2(dc_base.add(kb_n * 64));
            sw_n = *ds_base.add(kb_n * 16);
        }
        let mut kk_b = 0u32;
        while kk_b < 64 {
            let a0 = lds_u4(ca + a_row_b + (kk_b ^ a_swz));
            let b_addr = cb + b_row_b + (kk_b ^ b_swz);
            let b0 = lds_u4(b_addr);
            let b1 = lds_u4(b_addr + 1024);
            acc00 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc01);
            acc00 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b0[2], b0[3], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b1[2], b1[3], acc01);
            kk_b += 16;
        }
        if has_next {
            if load_a { sts_u4(na + a_st_off, av_n); }
            let sh = if b_hi == 0 { sw_n & 0xFFFF } else { sw_n >> 16 };
            deq_e2m1_16_sts_swz(cv_n[0], cv_n[1], sh | (sh << 16), nb + b_row_off, b_hi, b_swz_st);
            bar_sync();
        }
        stage ^= 1;
        kb = kb_n;
    }

    bar_sync();
    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;
    let st_tile = |acc: [f32; 8], rm: u32, cn: u32| {
        let r0 = rm + r_base; let r1 = r0 + 2;
        let c0 = (cn + c_base) * 2;
        sts_u32(sb + r0 * OUT_STRIDE_B + c0, cvt_f32x2_to_f16x2(acc[0], acc[1]));
        sts_u32(sb + r0 * OUT_STRIDE_B + c0 + 8, cvt_f32x2_to_f16x2(acc[4], acc[5]));
        sts_u32(sb + r1 * OUT_STRIDE_B + c0, cvt_f32x2_to_f16x2(acc[2], acc[3]));
        sts_u32(sb + r1 * OUT_STRIDE_B + c0 + 8, cvt_f32x2_to_f16x2(acc[6], acc[7]));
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
            let v = lds_u4(sb + r * OUT_STRIDE_B + oc * 2);
            let dst_slot = *sorted_enc.add(m_start + (r as usize)) as usize;
            stg_u4(w2_tmp.add(dst_slot * h_u + gn) as *mut u32, v);
        }
        step += 1;
    }
}

/// Wave 2 XOR-Swizzled `BM=16` NVFP4 W13+SwiGLU HMMA Prefill (`18,432 B` SMEM -> 5 CTAs/SM!, `ldcs_u4`, coalesced `s_out`!).
/// Grid: (max_tiles, I_local / 64, 1), Block: (128, 1, 1), smem: 18432 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w13_swiglu_hmma_prefill_bm16_v2(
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
    if t_idx >= *num_tiles { return; }
    const SA_STAGE_B: u32 = 16 * 64; // 1024 B
    const SB_STAGE_B: u32 = 64 * 64; // 4096 B -> total = 18432 B!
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
    let n_blk64 = ctaid_y() as usize;
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let nb_total = (i_local as usize) >> 4;
    let nb0 = n_blk64 * 4;
    let il_u = i_local as usize;

    let load_a = tid < 64;
    let ar0 = tid >> 2;
    let kc_b = (tid & 3) << 4;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar0 * 64 + (kc_b ^ moe_swz64_b(ar0));
    let a_row_ptr = if load_a && (ar0 as usize) < rows {
        x.add((*sorted_tok.add(m_start + (ar0 as usize)) as usize) * 2048 + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    let is_up = tid >= 64;
    let local_n = tid & 63;
    let b_swz_st = moe_swz64_b(local_n);
    let b_row_off = local_n * 64;
    let n_blk = nb0 + ((local_n as usize) >> 4);
    let r16 = (local_n as usize) & 15;
    let tile_idx = e * nb_total + n_blk;
    let c_base = (if is_up { up_codes } else { gate_codes }).add(tile_idx * 64 * 64 + r16 * 4);
    let s_base = (if is_up { up_scales } else { gate_scales }).add(tile_idx * 64 * 16 + r16);

    let warp_n = warp * 16;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row = qp_m + group * 4 + t;
    let b_row = warp_n + qp_n + group * 4 + t;
    let a_row_b = a_row * 64;
    let b_row_b = b_row * 64;
    let a_swz = moe_swz64_b(a_row);
    let b_swz = moe_swz64_b(b_row);

    let mut ag0 = [0.0f32; 8]; let mut au0 = [0.0f32; 8];
    {
        if load_a {
            let av = if !a_row_ptr.is_null() { ldg_u4(a_row_ptr as *const u32) } else { [0u32; 4] };
            sts_u4(sa0 + a_st_off, av);
        }
        let cv = ldcs_u4(c_base);
        let sw = *s_base;
        let s0 = sw & 0xFFFF; let s1 = sw >> 16;
        let dst_b = (if is_up { sbu0 } else { sbg0 }) + b_row_off;
        deq_e2m1_16_sts_swz(cv[0], cv[1], s0 | (s0 << 16), dst_b, 0, b_swz_st);
        deq_e2m1_16_sts_swz(cv[2], cv[3], s1 | (s1 << 16), dst_b, 1, b_swz_st);
    }
    bar_sync();

    let mut stage = 0u32;
    let mut kb = 0usize;
    while kb < 64 {
        let (ca, cbg, cbu, na, nbg, nbu) = if stage == 0 { (sa0, sbg0, sbu0, sa1, sbg1, sbu1) } else { (sa1, sbg1, sbu1, sa0, sbg0, sbu0) };
        let kb_n = kb + 1;
        let has_next = kb_n < 64;
        let mut av_n = [0u32; 4]; let mut cv_n = [0u32; 4]; let mut sw_n = 0u32;
        if has_next {
            if !a_row_ptr.is_null() { av_n = ldg_u4(a_row_ptr.add(kb_n * 32) as *const u32); }
            cv_n = ldcs_u4(c_base.add(kb_n * 64));
            sw_n = *s_base.add(kb_n * 16);
        }
        let mut kk_b = 0u32;
        while kk_b < 64 {
            let a0 = lds_u4(ca + a_row_b + (kk_b ^ a_swz));
            let b_k = b_row_b + (kk_b ^ b_swz);
            let gv = lds_u4(cbg + b_k);
            let uv = lds_u4(cbu + b_k);
            ag0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], gv[0], gv[1], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], uv[0], uv[1], au0);
            ag0 = mma_m8n8k4_row_col_f32(a0[2], a0[3], gv[2], gv[3], ag0);
            au0 = mma_m8n8k4_row_col_f32(a0[2], a0[3], uv[2], uv[3], au0);
            kk_b += 16;
        }
        if has_next {
            if load_a { sts_u4(na + a_st_off, av_n); }
            let s0 = sw_n & 0xFFFF; let s1 = sw_n >> 16;
            let dst_b = (if is_up { nbu } else { nbg }) + b_row_off;
            deq_e2m1_16_sts_swz(cv_n[0], cv_n[1], s0 | (s0 << 16), dst_b, 0, b_swz_st);
            deq_e2m1_16_sts_swz(cv_n[2], cv_n[3], s1 | (s1 << 16), dst_b, 1, b_swz_st);
            bar_sync();
        }
        stage ^= 1;
        kb = kb_n;
    }

    bar_sync();
    const SO_B: u32 = 144; // 16 * 144 = 2304 B <= 18432 B
    let r0 = qp_m + group * 4 + (t & 1);
    let r1 = r0 + 2;
    let c0_b = (warp_n + qp_n + (t & 2)) * 2;
    sts_u32(sb + r0 * SO_B + c0_b,     cvt_f32x2_to_f16x2(fast_silu(ag0[0]) * au0[0], fast_silu(ag0[1]) * au0[1]));
    sts_u32(sb + r0 * SO_B + c0_b + 8, cvt_f32x2_to_f16x2(fast_silu(ag0[4]) * au0[4], fast_silu(ag0[5]) * au0[5]));
    sts_u32(sb + r1 * SO_B + c0_b,     cvt_f32x2_to_f16x2(fast_silu(ag0[2]) * au0[2], fast_silu(ag0[3]) * au0[3]));
    sts_u32(sb + r1 * SO_B + c0_b + 8, cvt_f32x2_to_f16x2(fast_silu(ag0[6]) * au0[6], fast_silu(ag0[7]) * au0[7]));
    bar_sync();

    let oc = (tid & 7) * 8;
    let gn = n_blk64 * 64 + (oc as usize);
    let rr = tid >> 3; // 0..15
    if (rr as usize) < rows {
        let v = lds_u4(sb + rr * SO_B + oc * 2);
        stg_u4(act_sorted.add((m_start + (rr as usize)) * il_u + gn) as *mut u32, v);
    }
}

/// Wave 2 XOR-Swizzled `BM=16` NVFP4 W2 HMMA Prefill (`18,432 B` SMEM -> 5 CTAs/SM!, `ldcs_u4`).
/// Grid: (max_tiles, H_dim / 128 = 16, 1), Block: (128, 1, 1), smem: 18432 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w2_hmma_prefill_bm16_v2_f16(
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
    if t_idx >= *num_tiles { return; }
    const SA_STAGE_B: u32 = 16 * 64;
    const SB_STAGE_B: u32 = 128 * 64;
    const OUT_STRIDE_B: u32 = 272;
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

    let load_a = tid < 64;
    let ar = tid >> 2;
    let kc_b = (tid & 3) << 4;
    let ac8 = (tid & 3) * 8;
    let a_st_off = ar * 64 + (kc_b ^ moe_swz64_b(ar));
    let a_ptr = if load_a && (ar as usize) < rows {
        act_sorted.add((m_start + (ar as usize)) * il_u + (ac8 as usize))
    } else {
        core::ptr::null()
    };

    let b_row = tid;
    let b_swz_st = moe_swz64_b(b_row);
    let b_row_off = b_row * 64;
    let h_blk = hb0 + ((b_row as usize) >> 4);
    let r16 = (b_row as usize) & 15;
    let b_tile = e * nb_h + h_blk;
    let dc_base = down_codes.add(b_tile * n_ksteps * 64 + r16 * 4);
    let ds_base = down_scales.add(b_tile * n_ksteps * 16 + r16);

    let warp_n = warp * 32;
    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row = qp_m + group * 4 + t;
    let b_row_ld = warp_n + qp_n + group * 4 + t;
    let a_row_b = a_row * 64;
    let b_row_b = b_row_ld * 64;
    let a_swz = moe_swz64_b(a_row);
    let b_swz = moe_swz64_b(b_row_ld);

    {
        if load_a {
            let av = if !a_ptr.is_null() { ldg_u4(a_ptr as *const u32) } else { [0u32; 4] };
            sts_u4(sa0 + a_st_off, av);
        }
        let cv = ldcs_u4(dc_base);
        let sw = *ds_base;
        let s0 = sw & 0xFFFF; let s1 = sw >> 16;
        deq_e2m1_16_sts_swz(cv[0], cv[1], s0 | (s0 << 16), sb0 + b_row_off, 0, b_swz_st);
        deq_e2m1_16_sts_swz(cv[2], cv[3], s1 | (s1 << 16), sb0 + b_row_off, 1, b_swz_st);
    }
    bar_sync();

    let mut acc00 = [0.0f32; 8]; let mut acc01 = [0.0f32; 8];
    let mut stage = 0u32;
    let mut kb = 0usize;
    while kb < n_ksteps {
        let (ca, cb, na, nb) = if stage == 0 { (sa0, sb0, sa1, sb1) } else { (sa1, sb1, sa0, sb0) };
        let kb_n = kb + 1;
        let has_next = kb_n < n_ksteps;
        let mut av_n = [0u32; 4]; let mut cv_n = [0u32; 4]; let mut sw_n = 0u32;
        if has_next {
            if !a_ptr.is_null() { av_n = ldg_u4(a_ptr.add(kb_n * 32) as *const u32); }
            cv_n = ldcs_u4(dc_base.add(kb_n * 64));
            sw_n = *ds_base.add(kb_n * 16);
        }
        let mut kk_b = 0u32;
        while kk_b < 64 {
            let a0 = lds_u4(ca + a_row_b + (kk_b ^ a_swz));
            let b_addr = cb + b_row_b + (kk_b ^ b_swz);
            let b0 = lds_u4(b_addr);
            let b1 = lds_u4(b_addr + 1024);
            acc00 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc01);
            acc00 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b0[2], b0[3], acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b1[2], b1[3], acc01);
            kk_b += 16;
        }
        if has_next {
            if load_a { sts_u4(na + a_st_off, av_n); }
            let s0 = sw_n & 0xFFFF; let s1 = sw_n >> 16;
            deq_e2m1_16_sts_swz(cv_n[0], cv_n[1], s0 | (s0 << 16), nb + b_row_off, 0, b_swz_st);
            deq_e2m1_16_sts_swz(cv_n[2], cv_n[3], s1 | (s1 << 16), nb + b_row_off, 1, b_swz_st);
            bar_sync();
        }
        stage ^= 1;
        kb = kb_n;
    }

    bar_sync();
    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;
    let st_tile = |acc: [f32; 8], cn: u32| {
        let r0 = qp_m + r_base; let r1 = r0 + 2;
        let c0 = (cn + c_base) * 2;
        sts_u32(sb + r0 * OUT_STRIDE_B + c0, cvt_f32x2_to_f16x2(acc[0], acc[1]));
        sts_u32(sb + r0 * OUT_STRIDE_B + c0 + 8, cvt_f32x2_to_f16x2(acc[4], acc[5]));
        sts_u32(sb + r1 * OUT_STRIDE_B + c0, cvt_f32x2_to_f16x2(acc[2], acc[3]));
        sts_u32(sb + r1 * OUT_STRIDE_B + c0 + 8, cvt_f32x2_to_f16x2(acc[6], acc[7]));
    };
    st_tile(acc00, warp_n + qp_n);
    st_tile(acc01, warp_n + 16 + qp_n);
    bar_sync();

    let oc = (tid & 15) * 8;
    let gn = h_tile * 128 + (oc as usize);
    let mut step = 0u32;
    while step < 2 {
        let r = (tid >> 4) + step * 8;
        if (r as usize) < rows {
            let v = lds_u4(sb + r * OUT_STRIDE_B + oc * 2);
            let dst_slot = *sorted_enc.add(m_start + (r as usize)) as usize;
            stg_u4(w2_tmp.add(dst_slot * h_u + gn) as *mut u32, v);
        }
        step += 1;
    }
}
