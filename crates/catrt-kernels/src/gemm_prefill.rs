//! Fast Pure-Rust Volta SM70 FP16 HMMA.884 GEMM Kernels for Prefill!
//! Uses TRUE `.shared` 32-bit `LDS.128` / `STS.128` (zero `LD.E.*.SYS`!)
//! and coalesced 128-bit `stg_u4` + `stwt_u4` P2P writeback via smem `s_out`.

use crate::sm70_intrinsics::*;

/// Fast `128x128x32` double-buffered HMMA.884 GEMM with XOR-swizzled `STRIDE_B=64`
/// (ZERO bank conflicts on BOTH `STS.128` AND `LDS.64`!), hoisted interior fast-path,
/// RAW-free interleaved `HMMA.884`, and coalesced 128-bit `stg_u4` + `stwt_u4` P2P writeback.
/// Grid: (ceil(N/128), ceil(M/128), 1), Block: (256, 1, 1), smem: 32768 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemm_fp16_hmma_128x128_v2(
    a: *const u16,
    b: *const u16,
    c: *mut u16,
    peer_c: *mut u16,
    m: i32,
    n: i32,
    k: i32,
) {
    const STRIDE_B: u32 = 64; // 32 f16 * 2 B = 64 B (XOR-swizzled, zero bank conflicts!)
    const STAGE_B: u32 = 128 * STRIDE_B; // 8192 B

    let sb = smem_base_u32();
    let as0 = sb;
    let bs0 = sb + STAGE_B;
    let as1 = sb + 2 * STAGE_B;
    let bs1 = sb + 3 * STAGE_B;

    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let warp_m = (warp >> 2) * 64;
    let warp_n = (warp & 3) * 32;
    let block_m = (ctaid_y() as usize) * 128;
    let block_n = (ctaid_x() as usize) * 128;
    let m_u = m as usize;
    let n_u = n as usize;
    let k_u = k as usize;

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_frag_row = qp_m + group * 4 + t;
    let b_frag_row = qp_n + group * 4 + t;

    let mut acc00 = [0.0f32; 8]; let mut acc01 = [0.0f32; 8];
    let mut acc10 = [0.0f32; 8]; let mut acc11 = [0.0f32; 8];
    let mut acc20 = [0.0f32; 8]; let mut acc21 = [0.0f32; 8];
    let mut acc30 = [0.0f32; 8]; let mut acc31 = [0.0f32; 8];

    let lr0 = tid >> 2;
    let c16 = tid & 3;
    let lc = c16 * 8;

    #[inline(always)]
    unsafe fn swz_sts(dst: u32, row: u32, c16: u32, raw: [u32; 4]) {
        let v = if ((row >> 1) & 1) != 0 {
            [raw[2], raw[3], raw[0], raw[1]]
        } else {
            raw
        };
        let sc16 = c16 ^ ((row >> 2) & 3);
        sts_u4(dst + row * 64 + sc16 * 16, v);
    }

    #[inline(always)]
    unsafe fn swz_lds(cur: u32, row: u32, c8: u32) -> [u32; 2] {
        let sc8 = c8 ^ ((row >> 1) & 7);
        lds_u2(cur + row * 64 + sc8 * 8)
    }

    let ar0 = warp_m + a_frag_row;
    let br0 = warp_n + b_frag_row;
    let st_row0 = lr0;
    let st_row1 = lr0 + 64;
    let fast_tile = (block_m + 128 <= m_u) && (block_n + 128 <= n_u) && ((k_u & 31) == 0) && k_u > 0;

    if fast_tile {
        // Interior fast-path: ZERO bounds checks, pointer stepping, XOR-swizzled bank-conflict-free!
        let mut ap0 = a.add((block_m + (lr0 as usize)) * k_u + (lc as usize));
        let mut ap1 = ap0.add(64 * k_u);
        let mut bp0 = b.add((block_n + (lr0 as usize)) * k_u + (lc as usize));
        let mut bp1 = bp0.add(64 * k_u);

        let ia0 = ldg_u4(ap0 as *const u32);
        let ia1 = ldg_u4(ap1 as *const u32);
        let ib0 = ldg_u4(bp0 as *const u32);
        let ib1 = ldg_u4(bp1 as *const u32);
        swz_sts(as0, st_row0, c16, ia0);
        swz_sts(as0, st_row1, c16, ia1);
        swz_sts(bs0, st_row0, c16, ib0);
        swz_sts(bs0, st_row1, c16, ib1);
        bar_sync();

        let mut stage = 0u32;
        let mut k0 = 0usize;
        while k0 < k_u {
            let (cur_a, cur_b, nxt_a, nxt_b) = if stage == 0 { (as0, bs0, as1, bs1) } else { (as1, bs1, as0, bs0) };
            let k_next = k0 + 32;
            let has_next = k_next < k_u;

            let mut pa0 = [0u32; 4]; let mut pa1 = [0u32; 4];
            let mut pb0 = [0u32; 4]; let mut pb1 = [0u32; 4];
            if has_next {
                ap0 = ap0.add(32);
                ap1 = ap1.add(32);
                bp0 = bp0.add(32);
                bp1 = bp1.add(32);
                pa0 = ldg_u4(ap0 as *const u32);
                pa1 = ldg_u4(ap1 as *const u32);
                pb0 = ldg_u4(bp0 as *const u32);
                pb1 = ldg_u4(bp1 as *const u32);
            }

            let mut c8 = 0u32;
            while c8 < 8 {
                let b0l = swz_lds(cur_b, br0, c8);
                let b1l = swz_lds(cur_b, br0 + 16, c8);
                let a0l = swz_lds(cur_a, ar0, c8);
                let a1l = swz_lds(cur_a, ar0 + 16, c8);
                let a2l = swz_lds(cur_a, ar0 + 32, c8);
                let a3l = swz_lds(cur_a, ar0 + 48, c8);

                acc00 = mma_m8n8k4_row_col_f32(a0l[0], a0l[1], b0l[0], b0l[1], acc00);
                acc01 = mma_m8n8k4_row_col_f32(a0l[0], a0l[1], b1l[0], b1l[1], acc01);
                acc10 = mma_m8n8k4_row_col_f32(a1l[0], a1l[1], b0l[0], b0l[1], acc10);
                acc11 = mma_m8n8k4_row_col_f32(a1l[0], a1l[1], b1l[0], b1l[1], acc11);
                acc20 = mma_m8n8k4_row_col_f32(a2l[0], a2l[1], b0l[0], b0l[1], acc20);
                acc21 = mma_m8n8k4_row_col_f32(a2l[0], a2l[1], b1l[0], b1l[1], acc21);
                acc30 = mma_m8n8k4_row_col_f32(a3l[0], a3l[1], b0l[0], b0l[1], acc30);
                acc31 = mma_m8n8k4_row_col_f32(a3l[0], a3l[1], b1l[0], b1l[1], acc31);
                c8 += 1;
            }

            if has_next {
                swz_sts(nxt_a, st_row0, c16, pa0);
                swz_sts(nxt_a, st_row1, c16, pa1);
                swz_sts(nxt_b, st_row0, c16, pb0);
                swz_sts(nxt_b, st_row1, c16, pb1);
                bar_sync();
            }
            stage ^= 1;
            k0 = k_next;
        }
    } else {
        // General boundary / tail path using identical XOR-swizzled layout.
        let load_tile = |dst_a: u32, dst_b: u32, k0: usize| {
            let gk = k0 + (lc as usize);
            let full_k = (gk + 8 <= k_u) && ((k_u & 7) == 0);
            let mut h = 0usize;
            while h < 2 {
                let r = (lr0 as usize) + h * 64;
                let ru = r as u32;
                let gm = block_m + r;
                if gm < m_u && full_k {
                    swz_sts(dst_a, ru, c16, ldg_u4(a.add(gm * k_u + gk) as *const u32));
                } else {
                    let mut w = [0u32; 4];
                    let mut i = 0usize;
                    while i < 4 {
                        let e0 = if gm < m_u && gk + i * 2 < k_u { *a.add(gm * k_u + gk + i * 2) as u32 } else { 0 };
                        let e1 = if gm < m_u && gk + i * 2 + 1 < k_u { *a.add(gm * k_u + gk + i * 2 + 1) as u32 } else { 0 };
                        w[i] = e0 | (e1 << 16);
                        i += 1;
                    }
                    swz_sts(dst_a, ru, c16, w);
                }
                let gn = block_n + r;
                if gn < n_u && full_k {
                    swz_sts(dst_b, ru, c16, ldg_u4(b.add(gn * k_u + gk) as *const u32));
                } else {
                    let mut w = [0u32; 4];
                    let mut i = 0usize;
                    while i < 4 {
                        let e0 = if gn < n_u && gk + i * 2 < k_u { *b.add(gn * k_u + gk + i * 2) as u32 } else { 0 };
                        let e1 = if gn < n_u && gk + i * 2 + 1 < k_u { *b.add(gn * k_u + gk + i * 2 + 1) as u32 } else { 0 };
                        w[i] = e0 | (e1 << 16);
                        i += 1;
                    }
                    swz_sts(dst_b, ru, c16, w);
                }
                h += 1;
            }
        };

        if k_u > 0 {
            load_tile(as0, bs0, 0);
        }
        bar_sync();

        let mut stage = 0u32;
        let mut k0 = 0usize;
        while k0 < k_u {
            let (cur_a, cur_b, nxt_a, nxt_b) = if stage == 0 { (as0, bs0, as1, bs1) } else { (as1, bs1, as0, bs0) };
            let k_next = k0 + 32;
            let has_next = k_next < k_u;

            let mut c8 = 0u32;
            while c8 < 8 {
                let b0l = swz_lds(cur_b, br0, c8);
                let b1l = swz_lds(cur_b, br0 + 16, c8);
                let a0l = swz_lds(cur_a, ar0, c8);
                let a1l = swz_lds(cur_a, ar0 + 16, c8);
                let a2l = swz_lds(cur_a, ar0 + 32, c8);
                let a3l = swz_lds(cur_a, ar0 + 48, c8);

                acc00 = mma_m8n8k4_row_col_f32(a0l[0], a0l[1], b0l[0], b0l[1], acc00);
                acc01 = mma_m8n8k4_row_col_f32(a0l[0], a0l[1], b1l[0], b1l[1], acc01);
                acc10 = mma_m8n8k4_row_col_f32(a1l[0], a1l[1], b0l[0], b0l[1], acc10);
                acc11 = mma_m8n8k4_row_col_f32(a1l[0], a1l[1], b1l[0], b1l[1], acc11);
                acc20 = mma_m8n8k4_row_col_f32(a2l[0], a2l[1], b0l[0], b0l[1], acc20);
                acc21 = mma_m8n8k4_row_col_f32(a2l[0], a2l[1], b1l[0], b1l[1], acc21);
                acc30 = mma_m8n8k4_row_col_f32(a3l[0], a3l[1], b0l[0], b0l[1], acc30);
                acc31 = mma_m8n8k4_row_col_f32(a3l[0], a3l[1], b1l[0], b1l[1], acc31);
                c8 += 1;
            }

            if has_next {
                load_tile(nxt_a, nxt_b, k_next);
                bar_sync();
            }
            stage ^= 1;
            k0 = k_next;
        }
    }

    // Coalesced bank-conflict-free epilogue via smem s_out[128][136] f16 (stride 272 B -> 34816 B <= 48 KiB, 2 CTAs/SM!)
    bar_sync();
    const SO128_B: u32 = 272;
    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;
    let st_tile = |acc: [f32; 8], rm: u32, cn: u32| {
        let r0 = rm + r_base;
        let r1 = r0 + 2;
        let c0 = (cn + c_base) * 2;
        sts_u32(sb + r0 * SO128_B + c0, cvt_f32x2_to_f16x2(acc[0], acc[1]));
        sts_u32(sb + r0 * SO128_B + c0 + 8, cvt_f32x2_to_f16x2(acc[4], acc[5]));
        sts_u32(sb + r1 * SO128_B + c0, cvt_f32x2_to_f16x2(acc[2], acc[3]));
        sts_u32(sb + r1 * SO128_B + c0 + 8, cvt_f32x2_to_f16x2(acc[6], acc[7]));
    };
    st_tile(acc00, warp_m +  0 + qp_m, warp_n +  0 + qp_n);
    st_tile(acc01, warp_m +  0 + qp_m, warp_n + 16 + qp_n);
    st_tile(acc10, warp_m + 16 + qp_m, warp_n +  0 + qp_n);
    st_tile(acc11, warp_m + 16 + qp_m, warp_n + 16 + qp_n);
    st_tile(acc20, warp_m + 32 + qp_m, warp_n +  0 + qp_n);
    st_tile(acc21, warp_m + 32 + qp_m, warp_n + 16 + qp_n);
    st_tile(acc30, warp_m + 48 + qp_m, warp_n +  0 + qp_n);
    st_tile(acc31, warp_m + 48 + qp_m, warp_n + 16 + qp_n);
    bar_sync();

    let full_n = (block_n + 128 <= n_u) && ((n_u & 7) == 0);
    let has_peer = !peer_c.is_null();
    let oc = (tid & 15) * 8;
    let gn = block_n + (oc as usize);
    let mut step = 0u32;
    while step < 8 {
        let r = (tid >> 4) + step * 16;
        let gm = block_m + (r as usize);
        if gm < m_u {
            let so_off = sb + r * SO128_B + oc * 2;
            if full_n {
                let v = lds_u4(so_off);
                let dst_off = (gm * n_u + gn) >> 1;
                stg_u4((c as *mut u32).add(dst_off), v);
                if has_peer {
                    stwt_u4((peer_c as *mut u32).add(dst_off), v);
                }
            } else {
                let mut i = 0usize;
                while i < 8 {
                    if gn + i < n_u {
                        let h = lds_u16(so_off + (i as u32) * 2);
                        *c.add(gm * n_u + gn + i) = h;
                        if has_peer { *peer_c.add(gm * n_u + gn + i) = h; }
                    }
                    i += 1;
                }
            }
        }
        step += 1;
    }
}

/// High-occupancy `64x64x32` double-buffered HMMA.884 GEMM with true `LDS.128`/`STS.128`!
/// Grid: (ceil(N/64), ceil(M/64), 1), Block: (128, 1, 1), smem: 20480 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemm_fp16_hmma_64x64(
    a: *const u16,
    b: *const u16,
    c: *mut u16,
    peer_c: *mut u16,
    m: i32,
    n: i32,
    k: i32,
) {
    const STRIDE_B: u32 = 80;
    const STAGE_B: u32 = 64 * STRIDE_B; // 5120 B

    let sb = smem_base_u32();
    let as0 = sb;
    let bs0 = sb + STAGE_B;
    let as1 = sb + 2 * STAGE_B;
    let bs1 = sb + 3 * STAGE_B;

    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let warp_m = (warp >> 1) * 32;
    let warp_n = (warp & 1) * 32;
    let block_m = (ctaid_y() as usize) * 64;
    let block_n = (ctaid_x() as usize) * 64;
    let m_u = m as usize;
    let n_u = n as usize;
    let k_u = k as usize;

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_frag_row = qp_m + group * 4 + t;
    let b_frag_row = qp_n + group * 4 + t;

    let mut acc00 = [0.0f32; 8]; let mut acc01 = [0.0f32; 8];
    let mut acc10 = [0.0f32; 8]; let mut acc11 = [0.0f32; 8];

    let lr0 = tid >> 2;
    let lc = (tid & 3) * 8;
    let lc_b = lc * 2;
    let st_off0 = lr0 * STRIDE_B + lc_b;
    let st_off1 = (lr0 + 32) * STRIDE_B + lc_b;

    let load_tile = |dst_a: u32, dst_b: u32, k0: usize| {
        let gk = k0 + (lc as usize);
        let full_k = (gk + 8 <= k_u) && ((k_u & 7) == 0);
        let mut h = 0usize;
        while h < 2 {
            let r = (lr0 as usize) + h * 32;
            let off_b = (r as u32) * STRIDE_B + lc_b;
            let gm = block_m + r;
            if gm < m_u && full_k {
                sts_u4(dst_a + off_b, ldg_u4(a.add(gm * k_u + gk) as *const u32));
            } else {
                let mut i = 0usize;
                while i < 8 {
                    let v = if gm < m_u && gk + i < k_u { *a.add(gm * k_u + gk + i) } else { 0 };
                    sts_u16(dst_a + off_b + (i as u32) * 2, v);
                    i += 1;
                }
            }
            let gn = block_n + r;
            if gn < n_u && full_k {
                sts_u4(dst_b + off_b, ldg_u4(b.add(gn * k_u + gk) as *const u32));
            } else {
                let mut i = 0usize;
                while i < 8 {
                    let v = if gn < n_u && gk + i < k_u { *b.add(gn * k_u + gk + i) } else { 0 };
                    sts_u16(dst_b + off_b + (i as u32) * 2, v);
                    i += 1;
                }
            }
            h += 1;
        }
    };

    if k_u > 0 { load_tile(as0, bs0, 0); }
    bar_sync();

    let a_row0 = (warp_m + a_frag_row) * STRIDE_B;
    let b_row0 = (warp_n + b_frag_row) * STRIDE_B;
    let mut stage = 0u32;
    let mut k0 = 0usize;
    while k0 < k_u {
        let (cur_a, cur_b, nxt_a, nxt_b) = if stage == 0 { (as0, bs0, as1, bs1) } else { (as1, bs1, as0, bs0) };
        let k_next = k0 + 32;
        let has_next = k_next < k_u;
        let full_next = has_next && (k_next + (lc as usize) + 8 <= k_u) && ((k_u & 7) == 0);
        let mut pa0 = [0u32; 4]; let mut pa1 = [0u32; 4];
        let mut pb0 = [0u32; 4]; let mut pb1 = [0u32; 4];
        if full_next {
            let gk = k_next + (lc as usize);
            let gm0 = block_m + (lr0 as usize);
            let gn0 = block_n + (lr0 as usize);
            if gm0 < m_u { pa0 = ldg_u4(a.add(gm0 * k_u + gk) as *const u32); }
            if gm0 + 32 < m_u { pa1 = ldg_u4(a.add((gm0 + 32) * k_u + gk) as *const u32); }
            if gn0 < n_u { pb0 = ldg_u4(b.add(gn0 * k_u + gk) as *const u32); }
            if gn0 + 32 < n_u { pb1 = ldg_u4(b.add((gn0 + 32) * k_u + gk) as *const u32); }
        }
        let mut kb_b = 0u32;
        while kb_b < 64 {
            let b0 = lds_u4(cur_b + b_row0 + kb_b);
            let b1 = lds_u4(cur_b + b_row0 + 16 * STRIDE_B + kb_b);
            let a0 = lds_u4(cur_a + a_row0 + kb_b);
            let a1 = lds_u4(cur_a + a_row0 + 16 * STRIDE_B + kb_b);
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
            if full_next {
                sts_u4(nxt_a + st_off0, pa0);
                sts_u4(nxt_a + st_off1, pa1);
                sts_u4(nxt_b + st_off0, pb0);
                sts_u4(nxt_b + st_off1, pb1);
            } else {
                load_tile(nxt_a, nxt_b, k_next);
            }
            bar_sync();
        }
        stage ^= 1;
        k0 = k_next;
    }

    bar_sync();
    const SO64_B: u32 = 144; // 72 f16 = 144 B (9216 B <= 20480 B -> 0 extra SMEM, zero 8-way bank conflicts!)
    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;
    let st_tile = |acc: [f32; 8], rm: u32, cn: u32| {
        let r0 = rm + r_base; let r1 = r0 + 2;
        let c0 = (cn + c_base) * 2;
        sts_u32(sb + r0 * SO64_B + c0, cvt_f32x2_to_f16x2(acc[0], acc[1]));
        sts_u32(sb + r0 * SO64_B + c0 + 8, cvt_f32x2_to_f16x2(acc[4], acc[5]));
        sts_u32(sb + r1 * SO64_B + c0, cvt_f32x2_to_f16x2(acc[2], acc[3]));
        sts_u32(sb + r1 * SO64_B + c0 + 8, cvt_f32x2_to_f16x2(acc[6], acc[7]));
    };
    st_tile(acc00, warp_m +  0 + qp_m, warp_n +  0 + qp_n);
    st_tile(acc01, warp_m +  0 + qp_m, warp_n + 16 + qp_n);
    st_tile(acc10, warp_m + 16 + qp_m, warp_n +  0 + qp_n);
    st_tile(acc11, warp_m + 16 + qp_m, warp_n + 16 + qp_n);
    bar_sync();

    let full_n = (block_n + 64 <= n_u) && ((n_u & 7) == 0);
    let has_peer = !peer_c.is_null();
    let oc = (tid & 7) * 8;
    let gn = block_n + (oc as usize);
    let mut step = 0u32;
    while step < 4 {
        let r = (tid >> 3) + step * 16;
        let gm = block_m + (r as usize);
        if gm < m_u {
            let so_off = sb + r * SO64_B + oc * 2;
            if full_n {
                let v = lds_u4(so_off);
                let dst_off = (gm * n_u + gn) >> 1;
                stg_u4((c as *mut u32).add(dst_off), v);
                if has_peer { stwt_u4((peer_c as *mut u32).add(dst_off), v); }
            } else {
                let mut i = 0usize;
                while i < 8 {
                    if gn + i < n_u {
                        let h = lds_u16(so_off + (i as u32) * 2);
                        *c.add(gm * n_u + gn + i) = h;
                        if has_peer { *peer_c.add(gm * n_u + gn + i) = h; }
                    }
                    i += 1;
                }
            }
        }
        step += 1;
    }
}

/// Deterministic Split-K `64x64x32` HMMA.884 GEMM with true `LDS.128`/`STS.128`!
/// Grid: (ceil(N/64), ceil(M/64), k_splits), Block: (128, 1, 1), smem: 20480 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemm_fp16_hmma_64x64_splitk(
    a: *const u16,
    b: *const u16,
    partial_f32: *mut f32,
    m: i32,
    n: i32,
    k: i32,
    k_splits: i32,
) {
    const STRIDE_B: u32 = 80;
    const STAGE_B: u32 = 64 * STRIDE_B;

    let sb = smem_base_u32();
    let as0 = sb;
    let bs0 = sb + STAGE_B;
    let as1 = sb + 2 * STAGE_B;
    let bs1 = sb + 3 * STAGE_B;

    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let warp_m = (warp >> 1) * 32;
    let warp_n = (warp & 1) * 32;
    let block_m = (ctaid_y() as usize) * 64;
    let block_n = (ctaid_x() as usize) * 64;
    if k_splits <= 0 { return; }
    let ks = k_splits as usize;
    let m_u = m as usize;
    let n_u = n as usize;
    let k_u = k as usize;

    let k_tiles = (k_u + 31) >> 5;
    let mut tiles_per_u64: u64;
    core::arch::asm!(
        "div.u64 {0}, {1}, {2};",
        out(reg64) tiles_per_u64,
        in(reg64) (k_tiles + ks - 1) as u64,
        in(reg64) ks as u64,
        options(pure, nomem, nostack),
    );
    let tiles_per = tiles_per_u64 as usize;
    let z0 = ctaid_z() as usize;
    let k_beg = (z0 * tiles_per * 32).min(k_u);
    let k_end = ((z0 + 1) * tiles_per * 32).min(k_u);

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_frag_row = qp_m + group * 4 + t;
    let b_frag_row = qp_n + group * 4 + t;

    let mut acc00 = [0.0f32; 8]; let mut acc01 = [0.0f32; 8];
    let mut acc10 = [0.0f32; 8]; let mut acc11 = [0.0f32; 8];

    let lr0 = tid >> 2;
    let lc = (tid & 3) * 8;
    let lc_b = lc * 2;
    let st_off0 = lr0 * STRIDE_B + lc_b;
    let st_off1 = (lr0 + 32) * STRIDE_B + lc_b;

    let load_tile = |dst_a: u32, dst_b: u32, k0: usize| {
        let gk = k0 + (lc as usize);
        let full_k = (gk + 8 <= k_end) && ((k_u & 7) == 0);
        let mut h = 0usize;
        while h < 2 {
            let r = (lr0 as usize) + h * 32;
            let off_b = (r as u32) * STRIDE_B + lc_b;
            let gm = block_m + r;
            if gm < m_u && full_k {
                sts_u4(dst_a + off_b, ldg_u4(a.add(gm * k_u + gk) as *const u32));
            } else {
                let mut i = 0usize;
                while i < 8 {
                    let v = if gm < m_u && gk + i < k_end { *a.add(gm * k_u + gk + i) } else { 0 };
                    sts_u16(dst_a + off_b + (i as u32) * 2, v);
                    i += 1;
                }
            }
            let gn = block_n + r;
            if gn < n_u && full_k {
                sts_u4(dst_b + off_b, ldg_u4(b.add(gn * k_u + gk) as *const u32));
            } else {
                let mut i = 0usize;
                while i < 8 {
                    let v = if gn < n_u && gk + i < k_end { *b.add(gn * k_u + gk + i) } else { 0 };
                    sts_u16(dst_b + off_b + (i as u32) * 2, v);
                    i += 1;
                }
            }
            h += 1;
        }
    };

    let a_row0 = (warp_m + a_frag_row) * STRIDE_B;
    let b_row0 = (warp_n + b_frag_row) * STRIDE_B;

    if k_beg < k_end {
        load_tile(as0, bs0, k_beg);
        bar_sync();
        let mut stage = 0u32;
        let mut k0 = k_beg;
        while k0 < k_end {
            let (cur_a, cur_b, nxt_a, nxt_b) = if stage == 0 { (as0, bs0, as1, bs1) } else { (as1, bs1, as0, bs0) };
            let k_next = k0 + 32;
            let has_next = k_next < k_end;
            let full_next = has_next && (k_next + (lc as usize) + 8 <= k_end) && ((k_u & 7) == 0);
            let mut pa0 = [0u32; 4]; let mut pa1 = [0u32; 4];
            let mut pb0 = [0u32; 4]; let mut pb1 = [0u32; 4];
            if full_next {
                let gk = k_next + (lc as usize);
                let gm0 = block_m + (lr0 as usize);
                let gn0 = block_n + (lr0 as usize);
                if gm0 < m_u { pa0 = ldg_u4(a.add(gm0 * k_u + gk) as *const u32); }
                if gm0 + 32 < m_u { pa1 = ldg_u4(a.add((gm0 + 32) * k_u + gk) as *const u32); }
                if gn0 < n_u { pb0 = ldg_u4(b.add(gn0 * k_u + gk) as *const u32); }
                if gn0 + 32 < n_u { pb1 = ldg_u4(b.add((gn0 + 32) * k_u + gk) as *const u32); }
            }
            let mut kb_b = 0u32;
            while kb_b < 64 {
                let b0 = lds_u4(cur_b + b_row0 + kb_b);
                let b1 = lds_u4(cur_b + b_row0 + 16 * STRIDE_B + kb_b);
                let a0 = lds_u4(cur_a + a_row0 + kb_b);
                let a1 = lds_u4(cur_a + a_row0 + 16 * STRIDE_B + kb_b);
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
                if full_next {
                    sts_u4(nxt_a + st_off0, pa0);
                    sts_u4(nxt_a + st_off1, pa1);
                    sts_u4(nxt_b + st_off0, pb0);
                    sts_u4(nxt_b + st_off1, pb1);
                } else {
                    load_tile(nxt_a, nxt_b, k_next);
                }
                bar_sync();
            }
            stage ^= 1;
            k0 = k_next;
        }
    }

    let out_base = partial_f32.add((ctaid_z() as usize) * m_u * n_u);
    let r_base = (group * 4 + (t & 1)) as usize;
    let c_base = (t & 2) as usize;
    let st_tile = |acc: [f32; 8], rm: usize, cn: usize| {
        let r0 = block_m + rm + r_base; let r1 = r0 + 2;
        let c0 = block_n + cn + c_base;
        if r0 < m_u {
            if c0 < n_u { *out_base.add(r0 * n_u + c0) = acc[0]; }
            if c0 + 1 < n_u { *out_base.add(r0 * n_u + c0 + 1) = acc[1]; }
            if c0 + 4 < n_u { *out_base.add(r0 * n_u + c0 + 4) = acc[4]; }
            if c0 + 5 < n_u { *out_base.add(r0 * n_u + c0 + 5) = acc[5]; }
        }
        if r1 < m_u {
            if c0 < n_u { *out_base.add(r1 * n_u + c0) = acc[2]; }
            if c0 + 1 < n_u { *out_base.add(r1 * n_u + c0 + 1) = acc[3]; }
            if c0 + 4 < n_u { *out_base.add(r1 * n_u + c0 + 4) = acc[6]; }
            if c0 + 5 < n_u { *out_base.add(r1 * n_u + c0 + 5) = acc[7]; }
        }
    };
    st_tile(acc00, (warp_m + qp_m) as usize, (warp_n + qp_n) as usize);
    st_tile(acc01, (warp_m + qp_m) as usize, (warp_n + 16 + qp_n) as usize);
    st_tile(acc10, (warp_m + 16 + qp_m) as usize, (warp_n + qp_n) as usize);
    st_tile(acc11, (warp_m + 16 + qp_m) as usize, (warp_n + 16 + qp_n) as usize);
}

/// High-throughput `128x128x32` double-buffered HMMA.884 GEMM with TRUE 128-bit `LDS.128`/`STS.128`,
/// ZERO bank conflicts (`STRIDE_B=80`), L2-swizzled CTA rasterization (`GROUP_N=4`), and fast `K%32==0` tail!
/// Keeps full 64 FLOPs/byte arithmetic intensity while cutting LDS instructions in HALF vs `128x128_v2`.
/// Grid: (ceil(N/128), ceil(M/128), 1), Block: (256, 1, 1), smem: 40960 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemm_fp16_hmma_128x128_v3(
    a: *const u16,
    b: *const u16,
    c: *mut u16,
    peer_c: *mut u16,
    m: i32,
    n: i32,
    k: i32,
) {
    const STRIDE_B: u32 = 80;              // 40 f16 * 2 B -> ZERO bank conflicts on STS.128 & LDS.128!
    const STAGE_B: u32 = 128 * STRIDE_B;   // 10240 B -> 4 stages = 40960 B <= 48 KiB (keeps 64 KiB L1!)

    let sb = smem_base_u32();
    let as0 = sb;
    let bs0 = sb + STAGE_B;
    let as1 = sb + 2 * STAGE_B;
    let bs1 = sb + 3 * STAGE_B;

    // L2-swizzled CTA mapping: sweep M inside 4-tile N-strips (512 cols = 2 MiB B-slice pinned in L2!)
    // Use inline PTX `div.u32` so LLVM emits ZERO Rust div-by-zero panic symbols!
    let nx = nctaid_x();
    let ny = nctaid_y();
    let pid = ctaid_y() * nx + ctaid_x();
    let group_n = 4u32;
    let group_size = ny * group_n;
    let mut group_id: u32;
    core::arch::asm!(
        "div.u32 {0}, {1}, {2};",
        out(reg32) group_id,
        in(reg32) pid,
        in(reg32) group_size,
        options(pure, nomem, nostack),
    );
    let first_n = group_id * group_n;
    let rem_n = nx - first_n;
    let gn_actual = if rem_n < group_n { rem_n } else { group_n };
    let in_group = pid - group_id * group_size;
    let mut bm_idx: u32;
    core::arch::asm!(
        "div.u32 {0}, {1}, {2};",
        out(reg32) bm_idx,
        in(reg32) in_group,
        in(reg32) gn_actual,
        options(pure, nomem, nostack),
    );
    let bn_idx = first_n + (in_group - bm_idx * gn_actual);

    let block_m = (bm_idx as usize) * 128;
    let block_n = (bn_idx as usize) * 128;
    let m_u = m as usize;
    let n_u = n as usize;
    let k_u = k as usize;
    if block_m >= m_u || block_n >= n_u {
        return;
    }

    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let warp_m = (warp >> 2) * 64; // 0, 64
    let warp_n = (warp & 3) * 32;  // 0, 32, 64, 96

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row0 = (warp_m + qp_m + group * 4 + t) * STRIDE_B;
    let b_row0 = (warp_n + qp_n + group * 4 + t) * STRIDE_B;

    let mut acc00 = [0.0f32; 8]; let mut acc01 = [0.0f32; 8];
    let mut acc10 = [0.0f32; 8]; let mut acc11 = [0.0f32; 8];
    let mut acc20 = [0.0f32; 8]; let mut acc21 = [0.0f32; 8];
    let mut acc30 = [0.0f32; 8]; let mut acc31 = [0.0f32; 8];

    let lr0 = tid >> 2;        // 0..63
    let lc = (tid & 3) * 8;    // 0, 8, 16, 24
    let lc_b = lc * 2;
    let st_off0 = lr0 * STRIDE_B + lc_b;
    let st_off1 = (lr0 + 64) * STRIDE_B + lc_b;

    let fast_tile = (block_m + 128 <= m_u) && (block_n + 128 <= n_u) && ((k_u & 31) == 0) && k_u > 0;
    let fast_k = ((k_u & 31) == 0) && k_u > 0;

    if fast_tile {
        let mut ap0 = a.add((block_m + (lr0 as usize)) * k_u + (lc as usize));
        let mut ap1 = ap0.add(64 * k_u);
        let mut bp0 = b.add((block_n + (lr0 as usize)) * k_u + (lc as usize));
        let mut bp1 = bp0.add(64 * k_u);

        sts_u4(as0 + st_off0, ldg_u4(ap0 as *const u32));
        sts_u4(as0 + st_off1, ldg_u4(ap1 as *const u32));
        sts_u4(bs0 + st_off0, ldg_u4(bp0 as *const u32));
        sts_u4(bs0 + st_off1, ldg_u4(bp1 as *const u32));
        bar_sync();

        let mut stage = 0u32;
        let mut k0 = 0usize;
        while k0 < k_u {
            let (cur_a, cur_b, nxt_a, nxt_b) = if stage == 0 { (as0, bs0, as1, bs1) } else { (as1, bs1, as0, bs0) };
            let k_next = k0 + 32;
            let has_next = k_next < k_u;

            let mut pa0 = [0u32; 4]; let mut pa1 = [0u32; 4];
            let mut pb0 = [0u32; 4]; let mut pb1 = [0u32; 4];
            if has_next {
                ap0 = ap0.add(32); ap1 = ap1.add(32);
                bp0 = bp0.add(32); bp1 = bp1.add(32);
                pa0 = ldg_u4(ap0 as *const u32);
                pa1 = ldg_u4(ap1 as *const u32);
                pb0 = ldg_u4(bp0 as *const u32);
                pb1 = ldg_u4(bp1 as *const u32);
            }

            let mut kb_b = 0u32;
            while kb_b < 64 {
                let b0 = lds_u4(cur_b + b_row0 + kb_b);
                let b1 = lds_u4(cur_b + b_row0 + 16 * STRIDE_B + kb_b);
                let a0 = lds_u4(cur_a + a_row0 + kb_b);
                let a1 = lds_u4(cur_a + a_row0 + 16 * STRIDE_B + kb_b);
                let a2 = lds_u4(cur_a + a_row0 + 32 * STRIDE_B + kb_b);
                let a3 = lds_u4(cur_a + a_row0 + 48 * STRIDE_B + kb_b);

                acc00 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc00);
                acc01 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc01);
                acc10 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b0[0], b0[1], acc10);
                acc11 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b1[0], b1[1], acc11);
                acc20 = mma_m8n8k4_row_col_f32(a2[0], a2[1], b0[0], b0[1], acc20);
                acc21 = mma_m8n8k4_row_col_f32(a2[0], a2[1], b1[0], b1[1], acc21);
                acc30 = mma_m8n8k4_row_col_f32(a3[0], a3[1], b0[0], b0[1], acc30);
                acc31 = mma_m8n8k4_row_col_f32(a3[0], a3[1], b1[0], b1[1], acc31);

                acc00 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b0[2], b0[3], acc00);
                acc01 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b1[2], b1[3], acc01);
                acc10 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b0[2], b0[3], acc10);
                acc11 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b1[2], b1[3], acc11);
                acc20 = mma_m8n8k4_row_col_f32(a2[2], a2[3], b0[2], b0[3], acc20);
                acc21 = mma_m8n8k4_row_col_f32(a2[2], a2[3], b1[2], b1[3], acc21);
                acc30 = mma_m8n8k4_row_col_f32(a3[2], a3[3], b0[2], b0[3], acc30);
                acc31 = mma_m8n8k4_row_col_f32(a3[2], a3[3], b1[2], b1[3], acc31);
                kb_b += 16;
            }

            if has_next {
                sts_u4(nxt_a + st_off0, pa0);
                sts_u4(nxt_a + st_off1, pa1);
                sts_u4(nxt_b + st_off0, pb0);
                sts_u4(nxt_b + st_off1, pb1);
                bar_sync();
            }
            stage ^= 1;
            k0 = k_next;
        }
    } else if fast_k {
        // Fast boundary path (e.g. N=6176 tail tile, M tail): 128-bit ldg_u4 + double-buffered prefetch!
        let gm0 = block_m + (lr0 as usize);
        let gm1 = gm0 + 64;
        let gn0 = block_n + (lr0 as usize);
        let gn1 = gn0 + 64;
        let mut ap0 = if gm0 < m_u { a.add(gm0 * k_u + (lc as usize)) } else { core::ptr::null() };
        let mut ap1 = if gm1 < m_u { a.add(gm1 * k_u + (lc as usize)) } else { core::ptr::null() };
        let mut bp0 = if gn0 < n_u { b.add(gn0 * k_u + (lc as usize)) } else { core::ptr::null() };
        let mut bp1 = if gn1 < n_u { b.add(gn1 * k_u + (lc as usize)) } else { core::ptr::null() };

        sts_u4(as0 + st_off0, if !ap0.is_null() { ldg_u4(ap0 as *const u32) } else { [0u32; 4] });
        sts_u4(as0 + st_off1, if !ap1.is_null() { ldg_u4(ap1 as *const u32) } else { [0u32; 4] });
        sts_u4(bs0 + st_off0, if !bp0.is_null() { ldg_u4(bp0 as *const u32) } else { [0u32; 4] });
        sts_u4(bs0 + st_off1, if !bp1.is_null() { ldg_u4(bp1 as *const u32) } else { [0u32; 4] });
        bar_sync();

        let mut stage = 0u32;
        let mut k0 = 0usize;
        while k0 < k_u {
            let (cur_a, cur_b, nxt_a, nxt_b) = if stage == 0 { (as0, bs0, as1, bs1) } else { (as1, bs1, as0, bs0) };
            let k_next = k0 + 32;
            let has_next = k_next < k_u;

            let mut pa0 = [0u32; 4]; let mut pa1 = [0u32; 4];
            let mut pb0 = [0u32; 4]; let mut pb1 = [0u32; 4];
            if has_next {
                if !ap0.is_null() { ap0 = ap0.add(32); pa0 = ldg_u4(ap0 as *const u32); }
                if !ap1.is_null() { ap1 = ap1.add(32); pa1 = ldg_u4(ap1 as *const u32); }
                if !bp0.is_null() { bp0 = bp0.add(32); pb0 = ldg_u4(bp0 as *const u32); }
                if !bp1.is_null() { bp1 = bp1.add(32); pb1 = ldg_u4(bp1 as *const u32); }
            }

            let mut kb_b = 0u32;
            while kb_b < 64 {
                let b0 = lds_u4(cur_b + b_row0 + kb_b);
                let b1 = lds_u4(cur_b + b_row0 + 16 * STRIDE_B + kb_b);
                let a0 = lds_u4(cur_a + a_row0 + kb_b);
                let a1 = lds_u4(cur_a + a_row0 + 16 * STRIDE_B + kb_b);
                let a2 = lds_u4(cur_a + a_row0 + 32 * STRIDE_B + kb_b);
                let a3 = lds_u4(cur_a + a_row0 + 48 * STRIDE_B + kb_b);

                acc00 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc00);
                acc01 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc01);
                acc10 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b0[0], b0[1], acc10);
                acc11 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b1[0], b1[1], acc11);
                acc20 = mma_m8n8k4_row_col_f32(a2[0], a2[1], b0[0], b0[1], acc20);
                acc21 = mma_m8n8k4_row_col_f32(a2[0], a2[1], b1[0], b1[1], acc21);
                acc30 = mma_m8n8k4_row_col_f32(a3[0], a3[1], b0[0], b0[1], acc30);
                acc31 = mma_m8n8k4_row_col_f32(a3[0], a3[1], b1[0], b1[1], acc31);

                acc00 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b0[2], b0[3], acc00);
                acc01 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b1[2], b1[3], acc01);
                acc10 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b0[2], b0[3], acc10);
                acc11 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b1[2], b1[3], acc11);
                acc20 = mma_m8n8k4_row_col_f32(a2[2], a2[3], b0[2], b0[3], acc20);
                acc21 = mma_m8n8k4_row_col_f32(a2[2], a2[3], b1[2], b1[3], acc21);
                acc30 = mma_m8n8k4_row_col_f32(a3[2], a3[3], b0[2], b0[3], acc30);
                acc31 = mma_m8n8k4_row_col_f32(a3[2], a3[3], b1[2], b1[3], acc31);
                kb_b += 16;
            }

            if has_next {
                sts_u4(nxt_a + st_off0, pa0);
                sts_u4(nxt_a + st_off1, pa1);
                sts_u4(nxt_b + st_off0, pb0);
                sts_u4(nxt_b + st_off1, pb1);
                bar_sync();
            }
            stage ^= 1;
            k0 = k_next;
        }
    } else {
        let mut k0 = 0usize;
        while k0 < k_u {
            let gk = k0 + (lc as usize);
            let mut h = 0usize;
            while h < 2 {
                let r = (lr0 as usize) + h * 64;
                let off_b = (r as u32) * STRIDE_B + lc_b;
                let gm = block_m + r;
                let gn = block_n + r;
                let mut i = 0usize;
                while i < 8 {
                    let va = if gm < m_u && gk + i < k_u { *a.add(gm * k_u + gk + i) } else { 0 };
                    let vb = if gn < n_u && gk + i < k_u { *b.add(gn * k_u + gk + i) } else { 0 };
                    sts_u16(as0 + off_b + (i as u32) * 2, va);
                    sts_u16(bs0 + off_b + (i as u32) * 2, vb);
                    i += 1;
                }
                h += 1;
            }
            bar_sync();
            let mut kb_b = 0u32;
            while kb_b < 64 {
                let b0 = lds_u4(bs0 + b_row0 + kb_b);
                let b1 = lds_u4(bs0 + b_row0 + 16 * STRIDE_B + kb_b);
                let a0 = lds_u4(as0 + a_row0 + kb_b);
                let a1 = lds_u4(as0 + a_row0 + 16 * STRIDE_B + kb_b);
                let a2 = lds_u4(as0 + a_row0 + 32 * STRIDE_B + kb_b);
                let a3 = lds_u4(as0 + a_row0 + 48 * STRIDE_B + kb_b);
                acc00 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b0[0], b0[1], acc00);
                acc01 = mma_m8n8k4_row_col_f32(a0[0], a0[1], b1[0], b1[1], acc01);
                acc10 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b0[0], b0[1], acc10);
                acc11 = mma_m8n8k4_row_col_f32(a1[0], a1[1], b1[0], b1[1], acc11);
                acc20 = mma_m8n8k4_row_col_f32(a2[0], a2[1], b0[0], b0[1], acc20);
                acc21 = mma_m8n8k4_row_col_f32(a2[0], a2[1], b1[0], b1[1], acc21);
                acc30 = mma_m8n8k4_row_col_f32(a3[0], a3[1], b0[0], b0[1], acc30);
                acc31 = mma_m8n8k4_row_col_f32(a3[0], a3[1], b1[0], b1[1], acc31);
                acc00 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b0[2], b0[3], acc00);
                acc01 = mma_m8n8k4_row_col_f32(a0[2], a0[3], b1[2], b1[3], acc01);
                acc10 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b0[2], b0[3], acc10);
                acc11 = mma_m8n8k4_row_col_f32(a1[2], a1[3], b1[2], b1[3], acc11);
                acc20 = mma_m8n8k4_row_col_f32(a2[2], a2[3], b0[2], b0[3], acc20);
                acc21 = mma_m8n8k4_row_col_f32(a2[2], a2[3], b1[2], b1[3], acc21);
                acc30 = mma_m8n8k4_row_col_f32(a3[2], a3[3], b0[2], b0[3], acc30);
                acc31 = mma_m8n8k4_row_col_f32(a3[2], a3[3], b1[2], b1[3], acc31);
                kb_b += 16;
            }
            bar_sync();
            k0 += 32;
        }
    }

    // Coalesced epilogue via s_out[128][136] f16 (stride 272 B -> 34816 B <= 40960 B, 0 extra SMEM!)
    bar_sync();
    const SO128_B: u32 = 272;
    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;
    let st_tile = |acc: [f32; 8], rm: u32, cn: u32| {
        let r0 = rm + r_base; let r1 = r0 + 2;
        let c0 = (cn + c_base) * 2;
        sts_u32(sb + r0 * SO128_B + c0, cvt_f32x2_to_f16x2(acc[0], acc[1]));
        sts_u32(sb + r0 * SO128_B + c0 + 8, cvt_f32x2_to_f16x2(acc[4], acc[5]));
        sts_u32(sb + r1 * SO128_B + c0, cvt_f32x2_to_f16x2(acc[2], acc[3]));
        sts_u32(sb + r1 * SO128_B + c0 + 8, cvt_f32x2_to_f16x2(acc[6], acc[7]));
    };
    st_tile(acc00, warp_m +  0 + qp_m, warp_n +  0 + qp_n);
    st_tile(acc01, warp_m +  0 + qp_m, warp_n + 16 + qp_n);
    st_tile(acc10, warp_m + 16 + qp_m, warp_n +  0 + qp_n);
    st_tile(acc11, warp_m + 16 + qp_m, warp_n + 16 + qp_n);
    st_tile(acc20, warp_m + 32 + qp_m, warp_n +  0 + qp_n);
    st_tile(acc21, warp_m + 32 + qp_m, warp_n + 16 + qp_n);
    st_tile(acc30, warp_m + 48 + qp_m, warp_n +  0 + qp_n);
    st_tile(acc31, warp_m + 48 + qp_m, warp_n + 16 + qp_n);
    bar_sync();

    let full_n = (block_n + 128 <= n_u) && ((n_u & 7) == 0);
    let has_peer = !peer_c.is_null();
    let oc = (tid & 15) * 8;
    let gn = block_n + (oc as usize);
    let mut step = 0u32;
    while step < 8 {
        let r = (tid >> 4) + step * 16;
        let gm = block_m + (r as usize);
        if gm < m_u {
            let so_off = sb + r * SO128_B + oc * 2;
            if full_n {
                let v = lds_u4(so_off);
                let dst_off = (gm * n_u + gn) >> 1;
                stg_u4((c as *mut u32).add(dst_off), v);
                if has_peer { stwt_u4((peer_c as *mut u32).add(dst_off), v); }
            } else {
                let mut i = 0usize;
                while i < 8 {
                    if gn + i < n_u {
                        let h = lds_u16(so_off + (i as u32) * 2);
                        *c.add(gm * n_u + gn + i) = h;
                        if has_peer { *peer_c.add(gm * n_u + gn + i) = h; }
                    }
                    i += 1;
                }
            }
        }
        step += 1;
    }
}

/// High-occupancy `32x32x32` double-buffered HMMA.884 GEMM for small-M prefill (`M = 17..128`)!
/// 4 warps (`2x2`, `16x16`/warp -> ONLY 1 acc -> ~56 regs -> 6 CTAs/SM!), eliminates SM underutilization!
/// Grid: (ceil(N/32), ceil(M/32), 1), Block: (128, 1, 1), smem: 10240 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemm_fp16_hmma_32x32(
    a: *const u16,
    b: *const u16,
    c: *mut u16,
    peer_c: *mut u16,
    m: i32,
    n: i32,
    k: i32,
) {
    const STRIDE_B: u32 = 80;
    const STAGE_B: u32 = 32 * STRIDE_B; // 2560 B

    let sb = smem_base_u32();
    let as0 = sb;
    let bs0 = sb + STAGE_B;
    let as1 = sb + 2 * STAGE_B;
    let bs1 = sb + 3 * STAGE_B;

    let block_m = (ctaid_y() as usize) * 32;
    let block_n = (ctaid_x() as usize) * 32;
    let m_u = m as usize;
    let n_u = n as usize;
    let k_u = k as usize;
    if block_m >= m_u || block_n >= n_u {
        return;
    }

    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let warp_m = (warp >> 1) * 16;
    let warp_n = (warp & 1) * 16;

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row0 = (warp_m + qp_m + group * 4 + t) * STRIDE_B;
    let b_row0 = (warp_n + qp_n + group * 4 + t) * STRIDE_B;

    let mut acc = [0.0f32; 8];

    let lr = tid >> 2;        // 0..31
    let lc = (tid & 3) * 8;   // 0, 8, 16, 24
    let st_off = lr * STRIDE_B + lc * 2;
    let gm = block_m + (lr as usize);
    let gn = block_n + (lr as usize);
    let fast_k = (k_u & 31) == 0 && k_u > 0;

    if fast_k {
        let mut ap = if gm < m_u { a.add(gm * k_u + (lc as usize)) } else { core::ptr::null() };
        let mut bp = if gn < n_u { b.add(gn * k_u + (lc as usize)) } else { core::ptr::null() };
        sts_u4(as0 + st_off, if !ap.is_null() { ldg_u4(ap as *const u32) } else { [0u32; 4] });
        sts_u4(bs0 + st_off, if !bp.is_null() { ldg_u4(bp as *const u32) } else { [0u32; 4] });
        bar_sync();

        let mut stage = 0u32;
        let mut k0 = 0usize;
        while k0 < k_u {
            let (cur_a, cur_b, nxt_a, nxt_b) = if stage == 0 { (as0, bs0, as1, bs1) } else { (as1, bs1, as0, bs0) };
            let k_next = k0 + 32;
            let has_next = k_next < k_u;
            let mut pa = [0u32; 4]; let mut pb = [0u32; 4];
            if has_next {
                if !ap.is_null() { ap = ap.add(32); pa = ldg_u4(ap as *const u32); }
                if !bp.is_null() { bp = bp.add(32); pb = ldg_u4(bp as *const u32); }
            }
            let mut kb_b = 0u32;
            while kb_b < 64 {
                let av = lds_u4(cur_a + a_row0 + kb_b);
                let bv = lds_u4(cur_b + b_row0 + kb_b);
                acc = mma_m8n8k4_row_col_f32(av[0], av[1], bv[0], bv[1], acc);
                acc = mma_m8n8k4_row_col_f32(av[2], av[3], bv[2], bv[3], acc);
                kb_b += 16;
            }
            if has_next {
                sts_u4(nxt_a + st_off, pa);
                sts_u4(nxt_b + st_off, pb);
                bar_sync();
            }
            stage ^= 1;
            k0 = k_next;
        }
    } else {
        let mut k0 = 0usize;
        while k0 < k_u {
            let gk = k0 + (lc as usize);
            let full_k = (gk + 8 <= k_u) && ((k_u & 7) == 0);
            if gm < m_u && full_k {
                sts_u4(as0 + st_off, ldg_u4(a.add(gm * k_u + gk) as *const u32));
            } else {
                let mut i = 0usize;
                while i < 8 {
                    let v = if gm < m_u && gk + i < k_u { *a.add(gm * k_u + gk + i) } else { 0 };
                    sts_u16(as0 + st_off + (i as u32) * 2, v);
                    i += 1;
                }
            }
            if gn < n_u && full_k {
                sts_u4(bs0 + st_off, ldg_u4(b.add(gn * k_u + gk) as *const u32));
            } else {
                let mut i = 0usize;
                while i < 8 {
                    let v = if gn < n_u && gk + i < k_u { *b.add(gn * k_u + gk + i) } else { 0 };
                    sts_u16(bs0 + st_off + (i as u32) * 2, v);
                    i += 1;
                }
            }
            bar_sync();
            let mut kb_b = 0u32;
            while kb_b < 64 {
                let av = lds_u4(as0 + a_row0 + kb_b);
                let bv = lds_u4(bs0 + b_row0 + kb_b);
                acc = mma_m8n8k4_row_col_f32(av[0], av[1], bv[0], bv[1], acc);
                acc = mma_m8n8k4_row_col_f32(av[2], av[3], bv[2], bv[3], acc);
                kb_b += 16;
            }
            bar_sync();
            k0 += 32;
        }
    }

    // Coalesced epilogue via s_out[32][40] f16 (stride 80 B -> 2560 B <= 10240 B!)
    bar_sync();
    const SO32_B: u32 = 80;
    let r0 = warp_m + qp_m + group * 4 + (t & 1);
    let r1 = r0 + 2;
    let c0 = (warp_n + qp_n + (t & 2)) * 2;
    sts_u32(sb + r0 * SO32_B + c0, cvt_f32x2_to_f16x2(acc[0], acc[1]));
    sts_u32(sb + r0 * SO32_B + c0 + 8, cvt_f32x2_to_f16x2(acc[4], acc[5]));
    sts_u32(sb + r1 * SO32_B + c0, cvt_f32x2_to_f16x2(acc[2], acc[3]));
    sts_u32(sb + r1 * SO32_B + c0 + 8, cvt_f32x2_to_f16x2(acc[6], acc[7]));
    bar_sync();

    let full_n = (block_n + 32 <= n_u) && ((n_u & 7) == 0);
    let has_peer = !peer_c.is_null();
    let oc = (tid & 3) * 8;
    let r = tid >> 2;
    let gm_out = block_m + (r as usize);
    let gn_out = block_n + (oc as usize);
    if gm_out < m_u {
        let so_off = sb + r * SO32_B + oc * 2;
        if full_n {
            let v = lds_u4(so_off);
            let dst_off = (gm_out * n_u + gn_out) >> 1;
            stg_u4((c as *mut u32).add(dst_off), v);
            if has_peer { stwt_u4((peer_c as *mut u32).add(dst_off), v); }
        } else {
            let mut i = 0usize;
            while i < 8 {
                if gn_out + i < n_u {
                    let h = lds_u16(so_off + (i as u32) * 2);
                    *c.add(gm_out * n_u + gn_out + i) = h;
                    if has_peer { *peer_c.add(gm_out * n_u + gn_out + i) = h; }
                }
                i += 1;
            }
        }
    }
}
