//! Fast Pure-Rust Volta SM70 QSA Prefill Attention Kernels!
//! Uses TRUE `.shared` 32-bit `LDS.128`/`STS.128` (zero `LD.E.*.SYS`!)
//! and branchless register-only `deq_fp8x4_pow_neg8` (ZERO LUT, ZERO bank conflicts!).

use crate::sm70_intrinsics::*;

/// Dequant 16 pre-loaded FP8 E4M3FN bytes (scaled by 2^-8) -> 2 x STS.128!
#[inline(always)]
unsafe fn deq_fp8_u4_sts(ku: [u32; 4], dst_off: u32) {
    let a = deq_fp8x4_pow_neg8(ku[0]);
    let b = deq_fp8x4_pow_neg8(ku[1]);
    let c = deq_fp8x4_pow_neg8(ku[2]);
    let d = deq_fp8x4_pow_neg8(ku[3]);
    sts_u4(dst_off, [a[0], a[1], b[0], b[1]]);
    sts_u4(dst_off + 16, [c[0], c[1], d[0], d[1]]);
}

/// Load 16 FP8 E4M3FN bytes -> dequant in registers (scaled by 2^-8) -> 2 x STS.128!
#[inline(always)]
unsafe fn deq_fp8_16_sts(src: *const u8, dst_off: u32) {
    deq_fp8_u4_sts(ldg_u4(src as *const u32), dst_off);
}

/// Pure-Rust SM70 HMMA.884 FP8 E4M3 Causal FlashAttention (`BQ=16, BKV=32`, 2 Q-heads/CTA)!
/// Zero-bank-conflict padded SMEM (`528 B` Q/KV stride, `80 B` P stride) + 100% 4-warp Tensor Core Q@K^T!
/// Grid: ((num_q + 15) / 16, (hq_local + 1) / 2, 1), Block: (256, 1, 1), smem: 45120 bytes (<= 48 KiB, 2 CTAs/SM!).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_fp8_causal_flash_hmma_f16(
    q_in: *const u16,
    gate_in: *const u16,
    k_cache_fp8: *const u8,
    v_cache_fp8: *const u8,
    block_table: *const i32,
    positions: *const i32,
    q_to_seq: *const i32,
    out: *mut u16,
    num_q: i32,
    hq_local: i32,
    block_size: i32,
    max_blocks_per_seq: i32,
    k_scale: f32,
    v_scale: f32,
    attn_scale: f32,
) {
    let qi0 = (ctaid_x() * 16) as i32;
    let h_grp = ctaid_y() as usize;
    let h0 = h_grp * 2;
    let hq = hq_local as usize;
    if qi0 >= num_q || h0 >= hq || block_size <= 0 { return; }
    let tid = tid_x();
    let warp = tid >> 5;
    let sub_h = warp >> 2;
    let hw = warp & 3;
    let lane = tid & 31;
    let h = h0 + (sub_h as usize);
    let bs = block_size as usize;
    let mb = max_blocks_per_seq as usize;
    let q_scale = attn_scale * k_scale * 256.0;
    let v_sc256 = v_scale * 256.0;

    // Padded SMEM layout (45120 B <= 49152 B -> 2 CTAs/SM on SM70, ZERO 16-way/4-way bank conflicts!):
    //   s_q[2][16][264]   f16 = 16896 B @ 0     (stride 528 B, sub_h stride 8448 B)
    //   s_kv[32][264]     f16 = 16896 B @ 16896 (stride 528 B)
    //   s_s[2][2][16][32] f32 =  8192 B @ 33792 (sub_h stride 4096 B, k_half stride 2048 B)
    //   s_p[2][16][40]    f16 =  2560 B @ 41984 (stride 80 B, sub_h stride 1280 B)
    //   s_m[2][16]        f32 =   128 B @ 44544
    //   s_l[2][16]        f32 =   128 B @ 44672
    //   s_alpha[2][16]    f32 =   128 B @ 44800
    //   s_pos[16]         i32 =    64 B @ 44928
    //   s_seq[16]         i32 =    64 B @ 44992
    const QKV_STRIDE: u32 = 528;
    const P_STRIDE: u32 = 80;
    let sb = smem_base_u32();
    let s_q_all = sb;
    let s_kv = sb + 16896;
    let s_s_all = sb + 33792;
    let s_p_all = sb + 41984;
    let s_m_all = sb + 44544;
    let s_l_all = sb + 44672;
    let s_alpha_all = sb + 44800;
    let s_pos = sb + 44928;
    let s_seq = sb + 44992;

    if tid < 16 {
        let qi = qi0 + (tid as i32);
        let (p, sq) = if qi < num_q {
            (*positions.add(qi as usize), *q_to_seq.add(qi as usize))
        } else {
            (-1, -1)
        };
        sts_u32(s_pos + tid * 4, p as u32);
        sts_u32(s_seq + tid * 4, sq as u32);
    }
    if tid < 32 {
        sts_f32(s_m_all + tid * 4, -1.0e30);
        sts_f32(s_l_all + tid * 4, 0.0);
        sts_f32(s_alpha_all + tid * 4, 1.0);
    }

    // Load s_q[2][16][256] into padded [2][16][264]
    let mut iq = 0u32;
    while iq < 4 {
        let idx = tid + iq * 256;
        let sh = idx >> 9;
        let rem = idx & 511;
        let r = rem >> 5;
        let c_blk = rem & 31;
        let qi = qi0 + (r as i32);
        let hh = h0 + (sh as usize);
        let qv = if qi < num_q && hh < hq {
            ldg_u4(q_in.add(((qi as usize) * hq + hh) * 256 + ((c_blk * 8) as usize)) as *const u32)
        } else {
            [0u32; 4]
        };
        sts_u4(s_q_all + sh * 8448 + r * QKV_STRIDE + c_blk * 16, qv);
        iq += 1;
    }
    bar_sync();

    let s_q = s_q_all + sub_h * 8448;
    let s_s0 = s_s_all + sub_h * 4096;
    let s_s1 = s_s0 + 2048;
    let s_p = s_p_all + sub_h * 1280;
    let s_m = s_m_all + sub_h * 64;
    let s_l = s_l_all + sub_h * 64;
    let s_alpha = s_alpha_all + sub_h * 64;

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
    let mut o2 = [0.0f32; 8];
    let mut o3 = [0.0f32; 8];

    // Iterate over distinct sequences present in this 16-query tile (almost always 1 iteration!).
    let seq0 = lds_u32(s_seq) as i32;
    let mut seq_mask_done = 0u32;
    let mut q_scan = 0u32;
    while q_scan < 16 {
        if (seq_mask_done & (1u32 << q_scan)) != 0 {
            q_scan += 1;
            continue;
        }
        let cur_seq = lds_u32(s_seq + q_scan * 4) as i32;
        if cur_seq < 0 {
            q_scan += 1;
            continue;
        }
        let mut max_p = -1i32;
        let mut qq = q_scan;
        while qq < 16 {
            if (lds_u32(s_seq + qq * 4) as i32) == cur_seq {
                seq_mask_done |= 1u32 << qq;
                let p = lds_u32(s_pos + qq * 4) as i32;
                if p > max_p { max_p = p; }
            }
            qq += 1;
        }
        let same_seq_all = seq_mask_done == 0xFFFF || (cur_seq == seq0 && (qi0 + 16 > num_q));
        let bt_row = block_table.add((cur_seq as usize) * mb);

        let mut kv_b = 0i32;
        while kv_b <= max_p {
            let mut i = 0u32;
            while i < 2 {
                let idx = tid + i * 256;
                let kr = idx >> 4;
                let kd = ((idx & 15) * 16) as usize;
                let kp = kv_b + (kr as i32);
                let dst = s_kv + kr * QKV_STRIDE + (idx & 15) * 32;
                if kp <= max_p {
                    let kpu = kp as usize;
                    let bidx = kpu / bs;
                    let boff = kpu - bidx * bs;
                    let pblk = *bt_row.add(bidx) as usize;
                    deq_fp8_16_sts(k_cache_fp8.add((pblk * bs + boff) * 256 + kd), dst);
                } else {
                    sts_u4(dst, [0u32; 4]);
                    sts_u4(dst + 16, [0u32; 4]);
                }
                i += 1;
            }
            bar_sync();

            // Q@K^T across ALL 4 warps (`n_tile = hw & 1`, `k_half = hw >> 1`) — 100% Tensor Core utilization!
            if h < hq {
                let n0 = (hw & 1) * 16;
                let k_half = hw >> 1;
                let kk_start = k_half * 256;
                let kk_end = kk_start + 256;
                let a_rb = s_q + a_frag_row * QKV_STRIDE;
                let b_rb = s_kv + (n0 + b_frag_row) * QKV_STRIDE;
                let mut s_acc = [0.0f32; 8];
                let mut kk_b = kk_start;
                while kk_b < kk_end {
                    let av = lds_u4(a_rb + kk_b);
                    let bv = lds_u4(b_rb + kk_b);
                    s_acc = mma_m8n8k4_row_col_f32(av[0], av[1], bv[0], bv[1], s_acc);
                    s_acc = mma_m8n8k4_row_col_f32(av[2], av[3], bv[2], bv[3], s_acc);
                    kk_b += 16;
                }
                let s_dst = if k_half == 0 { s_s0 } else { s_s1 };
                let r0 = qp_m + r_off; let r1 = r0 + 2;
                let c0 = n0 + qp_n + c_off;
                sts_f32(s_dst + (r0 * 32 + c0) * 4, s_acc[0]);
                sts_f32(s_dst + (r0 * 32 + c0 + 1) * 4, s_acc[1]);
                sts_f32(s_dst + (r0 * 32 + c0 + 4) * 4, s_acc[4]);
                sts_f32(s_dst + (r0 * 32 + c0 + 5) * 4, s_acc[5]);
                sts_f32(s_dst + (r1 * 32 + c0) * 4, s_acc[2]);
                sts_f32(s_dst + (r1 * 32 + c0 + 1) * 4, s_acc[3]);
                sts_f32(s_dst + (r1 * 32 + c0 + 4) * 4, s_acc[6]);
                sts_f32(s_dst + (r1 * 32 + c0 + 5) * 4, s_acc[7]);
            }
            bar_sync();

            if h < hq {
                let mut rr = 0u32;
                while rr < 4 {
                    let row = hw * 4 + rr;
                    let row_match = same_seq_all || (lds_u32(s_seq + row * 4) as i32) == cur_seq;
                    if row_match {
                        let pos_r = lds_u32(s_pos + row * 4) as i32;
                        let kp = kv_b + (lane as i32);
                        let off_s = (row * 32 + lane) * 4;
                        let sc = if pos_r >= 0 && kp <= pos_r {
                            (lds_f32(s_s0 + off_s) + lds_f32(s_s1 + off_s)) * q_scale
                        } else {
                            -1.0e30
                        };
                        let row_max = warp_reduce_max(sc);
                        let old_m = lds_f32(s_m + row * 4);
                        let new_m = fmax_f32(old_m, row_max);
                        let alpha = fast_exp(old_m - new_m);
                        let pr = if pos_r >= 0 && kp <= pos_r { fast_exp(sc - new_m) } else { 0.0 };
                        let l_sum = warp_reduce_sum(pr);
                        sts_u16(s_p + row * P_STRIDE + lane * 2, cvt_f32_to_f16(pr));
                        if lane == 0 {
                            sts_f32(s_m + row * 4, new_m);
                            sts_f32(s_l + row * 4, lds_f32(s_l + row * 4) * alpha + l_sum);
                            sts_f32(s_alpha + row * 4, alpha);
                        }
                    } else {
                        sts_u16(s_p + row * P_STRIDE + lane * 2, 0);
                        if lane == 0 {
                            sts_f32(s_alpha + row * 4, 1.0);
                        }
                    }
                    rr += 1;
                }
            }
            bar_sync();

            {
                let r0 = qp_m + r_off; let r1 = r0 + 2;
                let a0 = lds_f32(s_alpha + r0 * 4);
                let a1 = lds_f32(s_alpha + r1 * 4);
                macro_rules! scale_o {
                    ($o:expr) => {{
                        $o[0] *= a0; $o[1] *= a0; $o[4] *= a0; $o[5] *= a0;
                        $o[2] *= a1; $o[3] *= a1; $o[6] *= a1; $o[7] *= a1;
                    }};
                }
                scale_o!(o0); scale_o!(o1); scale_o!(o2); scale_o!(o3);
            }

            let mut iv = 0u32;
            while iv < 2 {
                let idx = tid + iv * 256;
                let kr = idx >> 4;
                let kd = ((idx & 15) * 16) as usize;
                let kp = kv_b + (kr as i32);
                let dst = s_kv + kr * QKV_STRIDE + (idx & 15) * 32;
                if kp <= max_p {
                    let kpu = kp as usize;
                    let bidx = kpu / bs;
                    let boff = kpu - bidx * bs;
                    let pblk = *bt_row.add(bidx) as usize;
                    deq_fp8_16_sts(v_cache_fp8.add((pblk * bs + boff) * 256 + kd), dst);
                } else {
                    sts_u4(dst, [0u32; 4]);
                    sts_u4(dst + 16, [0u32; 4]);
                }
                iv += 1;
            }
            bar_sync();

            if h < hq {
                let d0_b = (hw * 64 + qp_n + group * 4) * 2;
                let a_rb = s_p + a_frag_row * P_STRIDE;
                let mut kk = 0u32;
                while kk < 32 {
                    let ap = lds_u4(a_rb + kk * 2);
                    let row0 = s_kv + (kk + t) * QKV_STRIDE + d0_b;
                    let b00 = lds_u2(row0); let b01 = lds_u2(row0 + 32);
                    let b02 = lds_u2(row0 + 64); let b03 = lds_u2(row0 + 96);
                    o0 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b00[0], b00[1], o0);
                    o1 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b01[0], b01[1], o1);
                    o2 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b02[0], b02[1], o2);
                    o3 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b03[0], b03[1], o3);
                    let row1 = row0 + 4 * QKV_STRIDE;
                    let b10 = lds_u2(row1); let b11 = lds_u2(row1 + 32);
                    let b12 = lds_u2(row1 + 64); let b13 = lds_u2(row1 + 96);
                    o0 = mma_m8n8k4_row_row_f32(ap[2], ap[3], b10[0], b10[1], o0);
                    o1 = mma_m8n8k4_row_row_f32(ap[2], ap[3], b11[0], b11[1], o1);
                    o2 = mma_m8n8k4_row_row_f32(ap[2], ap[3], b12[0], b12[1], o2);
                    o3 = mma_m8n8k4_row_row_f32(ap[2], ap[3], b13[0], b13[1], o3);
                    kk += 8;
                }
            }
            bar_sync();
            kv_b += 32;
        }
        q_scan += 1;
    }

    if h < hq {
        let r0 = qp_m + r_off;
        let r1 = r0 + 2;
        let qi_r0 = qi0 + (r0 as i32);
        let qi_r1 = qi0 + (r1 as i32);
        let l0 = lds_f32(s_l + r0 * 4);
        let l1 = lds_f32(s_l + r1 * 4);
        let inv0 = v_sc256 / (if l0 > 0.0 { l0 } else { 1.0 });
        let inv1 = v_sc256 / (if l1 > 0.0 { l1 } else { 1.0 });
        let d_base = (hw * 64 + qp_n + c_off) as usize;
        let st_o = |o: [f32; 8], dc: usize| {
            if qi_r0 < num_q {
                let off = ((qi_r0 as usize) * hq + h) * 256 + dc;
                let gp = gate_in.add(off); let op = out.add(off);
                let g0 = fast_sigmoid(cvt_f16_to_f32(*gp));
                let g1 = fast_sigmoid(cvt_f16_to_f32(*gp.add(1)));
                let g4 = fast_sigmoid(cvt_f16_to_f32(*gp.add(4)));
                let g5 = fast_sigmoid(cvt_f16_to_f32(*gp.add(5)));
                *(op as *mut u32) = cvt_f32x2_to_f16x2(o[0] * inv0 * g0, o[1] * inv0 * g1);
                *(op.add(4) as *mut u32) = cvt_f32x2_to_f16x2(o[4] * inv0 * g4, o[5] * inv0 * g5);
            }
            if qi_r1 < num_q {
                let off = ((qi_r1 as usize) * hq + h) * 256 + dc;
                let gp = gate_in.add(off); let op = out.add(off);
                let g2 = fast_sigmoid(cvt_f16_to_f32(*gp));
                let g3 = fast_sigmoid(cvt_f16_to_f32(*gp.add(1)));
                let g6 = fast_sigmoid(cvt_f16_to_f32(*gp.add(4)));
                let g7 = fast_sigmoid(cvt_f16_to_f32(*gp.add(5)));
                *(op as *mut u32) = cvt_f32x2_to_f16x2(o[2] * inv1 * g2, o[3] * inv1 * g3);
                *(op.add(4) as *mut u32) = cvt_f32x2_to_f16x2(o[6] * inv1 * g6, o[7] * inv1 * g7);
            }
        };
        st_o(o0, d_base + 0); st_o(o1, d_base + 16);
        st_o(o2, d_base + 32); st_o(o3, d_base + 48);
    }
}

/// Pure-Rust SM70 HMMA.884 Batched Sparse FP8 E4M3 QSA Prefill Attention (`BKV=32`)!
/// Zero bank-conflict padded stride (`264 f16 = 528 B`), cached K/V offsets, 100% 32-lane softmax,
/// TRUE `.shared` `LDS`/`STS` + ZERO LUT register-only FP8 dequant!
/// Grid: (num_q, 1, 1), Block: (256, 1, 1), smem: 30080 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_fp8_sparse_attn_hmma_f16(
    q_in: *const u16,
    gate_in: *const u16,
    k_cache_fp8: *const u8,
    v_cache_fp8: *const u8,
    block_table: *const i32,
    topk_indices: *const i32,
    q_to_seq: *const i32,
    q_positions: *const i32,
    out: *mut u16,
    num_q: i32,
    hq_local: i32,
    block_size: i32,
    max_blocks_per_seq: i32,
    topk_width: i32,
    k_scale: f32,
    v_scale: f32,
    attn_scale: f32,
) {
    let qi = ctaid_x() as i32;
    if qi >= num_q || block_size <= 0 { return; }
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let hq = hq_local as usize;
    let bs = block_size as usize;
    let mb = max_blocks_per_seq as usize;
    let q_scale = attn_scale * k_scale * 256.0;
    let v_sc256 = v_scale * 256.0;

    // SMEM layout (30080 B, padded stride = 264 f16 = 528 B, zero LUT!):
    //   s_q[8][264]   f16 =  4224 B @ 0
    //   s_kv[32][264] f16 = 16896 B @ 4224 (reused K then V)
    //   s_s[8][8][32] f32 =  8192 B @ 21120
    //   s_p[8][32]    f16 =   512 B @ 29312
    //   s_m[8]        f32 =    32 B @ 29824
    //   s_l[8]        f32 =    32 B @ 29856
    //   s_alpha[8]    f32 =    32 B @ 29888
    //   s_valid[32]   i32 =   128 B @ 29920 (end = 30048 <= 30080)
    const STRIDE_B: u32 = 528;
    let sb = smem_base_u32();
    let s_q = sb;
    let s_kv = sb + 4224;
    let s_s = sb + 21120;
    let s_p = sb + 29312;
    let s_m = sb + 29824;
    let s_l = sb + 29856;
    let s_alpha = sb + 29888;
    let s_valid = sb + 29920;

    let qi_u = qi as usize;
    let seq = *q_to_seq.add(qi_u) as usize;
    let pos = *q_positions.add(qi_u);
    let bt_row = block_table.add(seq * mb);
    let idx_row = topk_indices.add(qi_u * (topk_width as usize));

    if tid < 8 {
        sts_f32(s_m + tid * 4, -1.0e30);
        sts_f32(s_l + tid * 4, 0.0);
        sts_f32(s_alpha + tid * 4, 1.0);
    }

    {
        let h = tid >> 5;
        let c32 = tid & 31;
        let c8 = (c32 * 8) as usize;
        let qv = if (h as usize) < hq {
            ldg_u4(q_in.add((qi_u * hq + (h as usize)) * 256 + c8) as *const u32)
        } else {
            [0u32; 4]
        };
        sts_u4(s_q + h * STRIDE_B + c32 * 16, qv);
    }
    bar_sync();

    let mma_row = (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 };
    let quad = (lane >> 2) & 3;
    let r_off = (if (lane & 16) != 0 { 4 } else { 0 }) | (lane & 1);
    let r0 = r_off;
    let r2 = r_off + 2;
    let c_b = quad * 8 + (lane & 2);
    let vn_col = quad * 8 + if (lane & 16) != 0 { 4 } else { 0 };
    let vk = lane & 3;

    let mut o_acc = [0.0f32; 8];
    let d_warp = warp * 32;
    let k_beg_b = warp * 64; // 32 f16 * 2 B = 64 B
    let ck_rc = (quad & 1) * 8 + mma_row;
    let s_s_w = s_s + warp * 1024;

    let kv_t0 = tid >> 4;
    let kv_t1 = kv_t0 + 16;
    let d16 = tid & 15;
    let d_off = (d16 * 16) as usize;
    let dst0 = s_kv + kv_t0 * STRIDE_B + d16 * 32;
    let dst1 = s_kv + kv_t1 * STRIDE_B + d16 * 32;

    let resolve_k_tile = |jb_cur: i32, kv_t: u32| -> (bool, usize, [u32; 4]) {
        let j = jb_cur + (kv_t as i32);
        let kp = if j < topk_width { *idx_row.add(j as usize) } else { -1 };
        if kp >= 0 && kp <= pos {
            let kpu = kp as usize;
            let (bidx, boff) = if bs == 4096 {
                (kpu >> 12, kpu & 4095)
            } else {
                let mut q: u64;
                core::arch::asm!("div.u64 {0}, {1}, {2};", out(reg64) q, in(reg64) kpu as u64, in(reg64) bs as u64, options(pure, nomem, nostack));
                let qu = q as usize;
                (qu, kpu - qu * bs)
            };
            let pblk_i = *bt_row.add(bidx);
            if pblk_i >= 0 {
                let off = ((pblk_i as usize) * bs + boff) * 256 + d_off;
                return (true, off, ldg_u4(k_cache_fp8.add(off) as *const u32));
            }
        }
        (false, 0usize, [0u32; 4])
    };

    // Prologue: load & dequant first K[32, 256] tile into s_kv
    let (mut valid0, mut off0, mut k_raw0) = if topk_width > 0 { resolve_k_tile(0, kv_t0) } else { (false, 0, [0u32; 4]) };
    let (mut valid1, mut off1, mut k_raw1) = if topk_width > 0 { resolve_k_tile(0, kv_t1) } else { (false, 0, [0u32; 4]) };
    if topk_width > 0 {
        if d16 == 0 {
            sts_u32(s_valid + kv_t0 * 4, if valid0 { 1 } else { 0 });
            sts_u32(s_valid + kv_t1 * 4, if valid1 { 1 } else { 0 });
        }
        if valid0 { deq_fp8_u4_sts(k_raw0, dst0); } else { sts_u4(dst0, [0u32; 4]); sts_u4(dst0 + 16, [0u32; 4]); }
        if valid1 { deq_fp8_u4_sts(k_raw1, dst1); } else { sts_u4(dst1, [0u32; 4]); sts_u4(dst1 + 16, [0u32; 4]); }
        bar_sync();
    }

    let mut jb = 0i32;
    while jb < topk_width {
        // Software-pipeline V[32, 256] HBM gather into 8 registers BEFORE Q@K^T + Softmax!
        let v_raw0 = if valid0 { ldg_u4(v_cache_fp8.add(off0) as *const u32) } else { [0u32; 4] };
        let v_raw1 = if valid1 { ldg_u4(v_cache_fp8.add(off1) as *const u32) } else { [0u32; 4] };

        // 1. Q[8, 256] @ K[32, 256]^T via 8-warp K-split HMMA.884 (two 8x16 tiles interleaved!)
        {
            let mut s_acc0 = [0.0f32; 8];
            let mut s_acc1 = [0.0f32; 8];
            let a_rb = s_q + mma_row * STRIDE_B + k_beg_b;
            let b_rb0 = s_kv + ck_rc * STRIDE_B + k_beg_b;
            let b_rb1 = b_rb0 + 16 * STRIDE_B;
            let mut kk_b = 0u32;
            while kk_b < 64 {
                let av = lds_u4(a_rb + kk_b);
                let bv0 = lds_u4(b_rb0 + kk_b);
                let bv1 = lds_u4(b_rb1 + kk_b);
                s_acc0 = mma_m8n8k4_row_col_f32(av[0], av[1], bv0[0], bv0[1], s_acc0);
                s_acc1 = mma_m8n8k4_row_col_f32(av[0], av[1], bv1[0], bv1[1], s_acc1);
                s_acc0 = mma_m8n8k4_row_col_f32(av[2], av[3], bv0[2], bv0[3], s_acc0);
                s_acc1 = mma_m8n8k4_row_col_f32(av[2], av[3], bv1[2], bv1[3], s_acc1);
                kk_b += 16;
            }
            if quad < 2 {
                let cb0 = quad * 8 + (lane & 2);
                let cb1 = cb0 + 16;
                sts_f32(s_s_w + (r0 * 32 + cb0) * 4, s_acc0[0]);
                sts_f32(s_s_w + (r0 * 32 + cb0 + 1) * 4, s_acc0[1]);
                sts_f32(s_s_w + (r0 * 32 + cb0 + 4) * 4, s_acc0[4]);
                sts_f32(s_s_w + (r0 * 32 + cb0 + 5) * 4, s_acc0[5]);
                sts_f32(s_s_w + (r2 * 32 + cb0) * 4, s_acc0[2]);
                sts_f32(s_s_w + (r2 * 32 + cb0 + 1) * 4, s_acc0[3]);
                sts_f32(s_s_w + (r2 * 32 + cb0 + 4) * 4, s_acc0[6]);
                sts_f32(s_s_w + (r2 * 32 + cb0 + 5) * 4, s_acc0[7]);

                sts_f32(s_s_w + (r0 * 32 + cb1) * 4, s_acc1[0]);
                sts_f32(s_s_w + (r0 * 32 + cb1 + 1) * 4, s_acc1[1]);
                sts_f32(s_s_w + (r0 * 32 + cb1 + 4) * 4, s_acc1[4]);
                sts_f32(s_s_w + (r0 * 32 + cb1 + 5) * 4, s_acc1[5]);
                sts_f32(s_s_w + (r2 * 32 + cb1) * 4, s_acc1[2]);
                sts_f32(s_s_w + (r2 * 32 + cb1 + 1) * 4, s_acc1[3]);
                sts_f32(s_s_w + (r2 * 32 + cb1 + 4) * 4, s_acc1[6]);
                sts_f32(s_s_w + (r2 * 32 + cb1 + 5) * 4, s_acc1[7]);
            }
        }
        bar_sync();

        // 2. Reduce 8 K-partials & online softmax across ALL 32 lanes (100% warp util, ITS-safe!)
        {
            let active = lds_u32(s_valid + lane * 4) != 0;
            let sc = if active {
                let col_b = (warp * 32 + lane) * 4;
                let tot = lds_f32(s_s + col_b)
                    + lds_f32(s_s + 1024 + col_b)
                    + lds_f32(s_s + 2048 + col_b)
                    + lds_f32(s_s + 3072 + col_b)
                    + lds_f32(s_s + 4096 + col_b)
                    + lds_f32(s_s + 5120 + col_b)
                    + lds_f32(s_s + 6144 + col_b)
                    + lds_f32(s_s + 7168 + col_b);
                tot * q_scale
            } else {
                -1.0e30
            };
            let mx = warp_reduce_max(sc);
            let old_m = lds_f32(s_m + warp * 4);
            let new_m = fmax_f32(old_m, mx);
            let alpha = fast_exp(old_m - new_m);
            let pr = if active { fast_exp(sc - new_m) } else { 0.0 };
            let ls = warp_reduce_sum(pr);
            sts_u16(s_p + (warp * 32 + lane) * 2, cvt_f32_to_f16(pr));
            if lane == 0 {
                sts_f32(s_m + warp * 4, new_m);
                sts_f32(s_l + warp * 4, lds_f32(s_l + warp * 4) * alpha + ls);
                sts_f32(s_alpha + warp * 4, alpha);
            }
        }
        // Note: all warps finished reading s_kv before bar_sync() after Q@K^T!
        // Dequant already-arrived V[32, 256] directly into s_kv right now (eliminating 1 bar_sync() per tile!)
        if valid0 {
            deq_fp8_u4_sts(v_raw0, dst0);
        } else {
            sts_u4(dst0, [0u32; 4]);
            sts_u4(dst0 + 16, [0u32; 4]);
        }
        if valid1 {
            deq_fp8_u4_sts(v_raw1, dst1);
        } else {
            sts_u4(dst1, [0u32; 4]);
            sts_u4(dst1 + 16, [0u32; 4]);
        }
        bar_sync();

        // Software-pipeline NEXT K[32, 256] HBM gather into 8 registers BEFORE P@V!
        let jb_n = jb + 32;
        let has_next = jb_n < topk_width;
        if has_next {
            let (v0n, o0n, k0n) = resolve_k_tile(jb_n, kv_t0);
            let (v1n, o1n, k1n) = resolve_k_tile(jb_n, kv_t1);
            valid0 = v0n; off0 = o0n; k_raw0 = k0n;
            valid1 = v1n; off1 = o1n; k_raw1 = k1n;
        }

        // 4. Rescale O & accumulate P[8, 32] @ V[32, 256] via LDS + HMMA.884 (row.row)!
        let a0 = lds_f32(s_alpha + r0 * 4);
        let a2 = lds_f32(s_alpha + r2 * 4);
        o_acc[0] *= a0; o_acc[1] *= a0; o_acc[4] *= a0; o_acc[5] *= a0;
        o_acc[2] *= a2; o_acc[3] *= a2; o_acc[6] *= a2; o_acc[7] *= a2;

        let a_rb = s_p + mma_row * 64;
        let b_cb = (d_warp + vn_col) * 2;
        let mut kk = 0u32;
        while kk < 32 {
            let av = lds_u4(a_rb + kk * 2);
            let b0 = lds_u2(s_kv + (kk + vk) * STRIDE_B + b_cb);
            let b1 = lds_u2(s_kv + (kk + 4 + vk) * STRIDE_B + b_cb);
            o_acc = mma_m8n8k4_row_row_f32(av[0], av[1], b0[0], b0[1], o_acc);
            o_acc = mma_m8n8k4_row_row_f32(av[2], av[3], b1[0], b1[1], o_acc);
            kk += 8;
        }
        if has_next {
            bar_sync();
            if d16 == 0 {
                sts_u32(s_valid + kv_t0 * 4, if valid0 { 1 } else { 0 });
                sts_u32(s_valid + kv_t1 * 4, if valid1 { 1 } else { 0 });
            }
            if valid0 { deq_fp8_u4_sts(k_raw0, dst0); } else { sts_u4(dst0, [0u32; 4]); sts_u4(dst0 + 16, [0u32; 4]); }
            if valid1 { deq_fp8_u4_sts(k_raw1, dst1); } else { sts_u4(dst1, [0u32; 4]); sts_u4(dst1 + 16, [0u32; 4]); }
            bar_sync();
        }
        jb = jb_n;
    }

    let l0 = lds_f32(s_l + r0 * 4);
    let l2 = lds_f32(s_l + r2 * 4);
    let inv0 = v_sc256 / (if l0 > 0.0 { l0 } else { 1.0 });
    let inv2 = v_sc256 / (if l2 > 0.0 { l2 } else { 1.0 });
    let dc = (d_warp + c_b) as usize;
    if (r0 as usize) < hq {
        let off = (qi_u * hq + (r0 as usize)) * 256 + dc;
        let gp = gate_in.add(off); let op = out.add(off);
        let g0 = fast_sigmoid(cvt_f16_to_f32(*gp));
        let g1 = fast_sigmoid(cvt_f16_to_f32(*gp.add(1)));
        let g4 = fast_sigmoid(cvt_f16_to_f32(*gp.add(4)));
        let g5 = fast_sigmoid(cvt_f16_to_f32(*gp.add(5)));
        *(op as *mut u32) = cvt_f32x2_to_f16x2(o_acc[0] * inv0 * g0, o_acc[1] * inv0 * g1);
        *(op.add(4) as *mut u32) = cvt_f32x2_to_f16x2(o_acc[4] * inv0 * g4, o_acc[5] * inv0 * g5);
    }
    if (r2 as usize) < hq {
        let off = (qi_u * hq + (r2 as usize)) * 256 + dc;
        let gp = gate_in.add(off); let op = out.add(off);
        let g2 = fast_sigmoid(cvt_f16_to_f32(*gp));
        let g3 = fast_sigmoid(cvt_f16_to_f32(*gp.add(1)));
        let g6 = fast_sigmoid(cvt_f16_to_f32(*gp.add(4)));
        let g7 = fast_sigmoid(cvt_f16_to_f32(*gp.add(5)));
        *(op as *mut u32) = cvt_f32x2_to_f16x2(o_acc[2] * inv2 * g2, o_acc[3] * inv2 * g3);
        *(op.add(4) as *mut u32) = cvt_f32x2_to_f16x2(o_acc[6] * inv2 * g6, o_acc[7] * inv2 * g7);
    }
}

/// Tensor-Core HMMA.884 QSA Indexer Score kernel (`BQ=16, BG=64, D=128`)!
/// Loads `comp_k_cache` ONCE per 16 queries (16x less HBM traffic!) and computes all 4 heads via HMMA.884!
/// Exact mathematical parity: `score[q, g] = sum_{h=0..3} relu(dot(iq[q, h], ck[g])) / sqrt(128)`.
/// Grid: (ceil(max_g / 64), ceil(num_q / 16), 1), Block: (128, 1, 1), smem: 21760 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_indexer_score_hmma_f16(
    iq: *const u16,            // [num_q, 4, 128] f16
    comp_k_cache: *const u16,  // [num_blocks, comp_block_size, 128] f16
    block_table: *const i32,   // [num_seqs, max_blocks_per_seq]
    q_to_seq: *const i32,      // [num_q] (single sequence per tile in prefill)
    q_num_groups: *const i32,  // [num_q]
    scores_out: *mut f32,      // [num_q, max_groups]
    num_q: i32,
    comp_block_size: i32,      // 1024
    max_blocks_per_seq: i32,
    max_groups: i32,
    active_max_g: i32,         // max visible groups across batch
) {
    let g0 = (ctaid_x() * 64) as i32;
    let q0 = (ctaid_y() * 16) as i32;
    if q0 >= num_q || g0 >= active_max_g || g0 >= max_groups || comp_block_size <= 0 {
        return;
    }

    const STRIDE_B: u32 = 272; // 136 f16 * 2 B -> ZERO bank conflicts on STS.128 & LDS.128!
    let sb = smem_base_u32();
    let s_k = sb;                     // [64][136] f16 = 17408 B
    let s_q = sb + 64 * STRIDE_B;     // [16][136] f16 =  4352 B (total = 21760 B)

    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let seq = if q_to_seq.is_null() { 0usize } else { (*q_to_seq.add(q0 as usize)).max(0) as usize };
    let bt_row = block_table.add(seq * (max_blocks_per_seq as usize));
    let cbs = comp_block_size as usize;

    // 1. Load 64 compressed K groups ONCE for all 16 queries (8 u4 loads/thread -> 1024 u4 = 64*128 f16)!
    let mut it = 0u32;
    while it < 8 {
        let idx = tid + it * 128;
        let gr = idx >> 4;    // 0..63
        let gc = idx & 15;    // 0..15 (each u4 = 8 f16)
        let g = g0 + (gr as i32);
        let dst = s_k + gr * STRIDE_B + gc * 16;
        if g < active_max_g && g < max_groups {
            let gu = g as usize;
            let (bidx, boff) = if cbs == 1024 { (gu >> 10, gu & 1023) } else { (gu / cbs, gu % cbs) };
            let pblk_i = *bt_row.add(bidx);
            if pblk_i >= 0 {
                let ptr = comp_k_cache.add(((pblk_i as usize) * cbs + boff) * 128 + ((gc * 8) as usize));
                sts_u4(dst, ldg_u4(ptr as *const u32));
            } else {
                sts_u4(dst, [0u32; 4]);
            }
        } else {
            sts_u4(dst, [0u32; 4]);
        }
        it += 1;
    }

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_row = s_q + (qp_m + group * 4 + t) * STRIDE_B;
    let b_row = s_k + (warp * 16 + qp_n + group * 4 + t) * STRIDE_B;

    let mut tot = [0.0f32; 8];

    // 2. Stream all 4 indexer Q heads, accumulating relu(dot) directly in registers!
    let mut h = 0usize;
    while h < 4 {
        let mut iq_it = 0u32;
        while iq_it < 2 {
            let idx = tid + iq_it * 128;
            let qr = idx >> 4; // 0..15
            let qc = idx & 15; // 0..15
            let qi = q0 + (qr as i32);
            let qv = if qi < num_q {
                ldg_u4(iq.add(((qi as usize) * 4 + h) * 128 + ((qc * 8) as usize)) as *const u32)
            } else {
                [0u32; 4]
            };
            sts_u4(s_q + qr * STRIDE_B + qc * 16, qv);
            iq_it += 1;
        }
        bar_sync();

        let mut acc = [0.0f32; 8];
        let mut kk_b = 0u32;
        while kk_b < 256 {
            let av = lds_u4(a_row + kk_b);
            let bv = lds_u4(b_row + kk_b);
            acc = mma_m8n8k4_row_col_f32(av[0], av[1], bv[0], bv[1], acc);
            acc = mma_m8n8k4_row_col_f32(av[2], av[3], bv[2], bv[3], acc);
            kk_b += 16;
        }
        if acc[0] > 0.0f32 { tot[0] += acc[0]; }
        if acc[1] > 0.0f32 { tot[1] += acc[1]; }
        if acc[2] > 0.0f32 { tot[2] += acc[2]; }
        if acc[3] > 0.0f32 { tot[3] += acc[3]; }
        if acc[4] > 0.0f32 { tot[4] += acc[4]; }
        if acc[5] > 0.0f32 { tot[5] += acc[5]; }
        if acc[6] > 0.0f32 { tot[6] += acc[6]; }
        if acc[7] > 0.0f32 { tot[7] += acc[7]; }
        bar_sync();
        h += 1;
    }

    // 3. Scale by 1/sqrt(128) and store with exact causal mask!
    const INV_SQRT128: f32 = 0.08838834764831845f32;
    let r0 = q0 + ((qp_m + group * 4 + (t & 1)) as i32);
    let r1 = r0 + 2;
    let c0 = g0 + ((warp * 16 + qp_n + (t & 2)) as i32);
    let c4 = c0 + 4;
    let mg_u = max_groups as usize;

    if r0 < num_q {
        let vis0 = *q_num_groups.add(r0 as usize);
        let row_out = scores_out.add((r0 as usize) * mg_u);
        if c0 < active_max_g && c0 < max_groups {
            *row_out.add(c0 as usize) = if c0 < vis0 { tot[0] * INV_SQRT128 } else { -1.0e30f32 };
        }
        if c0 + 1 < active_max_g && c0 + 1 < max_groups {
            *row_out.add((c0 + 1) as usize) = if c0 + 1 < vis0 { tot[1] * INV_SQRT128 } else { -1.0e30f32 };
        }
        if c4 < active_max_g && c4 < max_groups {
            *row_out.add(c4 as usize) = if c4 < vis0 { tot[4] * INV_SQRT128 } else { -1.0e30f32 };
        }
        if c4 + 1 < active_max_g && c4 + 1 < max_groups {
            *row_out.add((c4 + 1) as usize) = if c4 + 1 < vis0 { tot[5] * INV_SQRT128 } else { -1.0e30f32 };
        }
    }
    if r1 < num_q {
        let vis1 = *q_num_groups.add(r1 as usize);
        let row_out = scores_out.add((r1 as usize) * mg_u);
        if c0 < active_max_g && c0 < max_groups {
            *row_out.add(c0 as usize) = if c0 < vis1 { tot[2] * INV_SQRT128 } else { -1.0e30f32 };
        }
        if c0 + 1 < active_max_g && c0 + 1 < max_groups {
            *row_out.add((c0 + 1) as usize) = if c0 + 1 < vis1 { tot[3] * INV_SQRT128 } else { -1.0e30f32 };
        }
        if c4 < active_max_g && c4 < max_groups {
            *row_out.add(c4 as usize) = if c4 < vis1 { tot[6] * INV_SQRT128 } else { -1.0e30f32 };
        }
        if c4 + 1 < active_max_g && c4 + 1 < max_groups {
            *row_out.add((c4 + 1) as usize) = if c4 + 1 < vis1 { tot[7] * INV_SQRT128 } else { -1.0e30f32 };
        }
    }
}

#[inline(always)]
fn swz_qkv512(r: u32) -> u32 {
    (((r & 3) << 1) | ((r >> 3) & 1)) << 4
}

#[inline(always)]
fn swz_idx256(r: u32) -> u32 {
    ((r & 3) | ((r >> 1) & 4)) << 4
}

/// Wave 4 0-Bank-Conflict XOR-Swizzled (`STRIDE_B=256`, `20,480 B` SMEM, 4 CTAs/SM with `carve100`!)
/// Tensor-Core HMMA.884 QSA Indexer Score kernel (`BQ=16, BG=64, D=128`)!
/// Grid: (ceil(max_g / 64), ceil(num_q / 16), 1), Block: (128, 1, 1), smem: 20480 bytes (`carve100`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_indexer_score_hmma_v2_f16(
    iq: *const u16,            // [num_q, 4, 128] f16
    comp_k_cache: *const u16,  // [num_blocks, comp_block_size, 128] f16
    block_table: *const i32,   // [num_seqs, max_blocks_per_seq]
    q_to_seq: *const i32,      // [num_q]
    q_num_groups: *const i32,  // [num_q]
    scores_out: *mut f32,      // [num_q, max_groups]
    num_q: i32,
    comp_block_size: i32,      // 1024
    max_blocks_per_seq: i32,
    max_groups: i32,
    active_max_g: i32,
) {
    let g0 = (ctaid_x() * 64) as i32;
    let q0 = (ctaid_y() * 16) as i32;
    if q0 >= num_q || g0 >= active_max_g || g0 >= max_groups || comp_block_size <= 0 {
        return;
    }

    let sb = smem_base_u32();
    let s_k = sb;             // [64][128] f16 = 16384 B (XOR-swizzled stride 256 B)
    let s_q = sb + 16384;     // [16][128] f16 =  4096 B (total = 20480 B -> 4 CTAs/SM with carve100!)

    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let seq = if q_to_seq.is_null() { 0usize } else { (*q_to_seq.add(q0 as usize)).max(0) as usize };
    let bt_row = block_table.add(seq * (max_blocks_per_seq as usize));
    let cbs = comp_block_size as usize;

    let mut it = 0u32;
    while it < 8 {
        let idx = tid + it * 128;
        let gr = idx >> 4;
        let gc = idx & 15;
        let g = g0 + (gr as i32);
        let dst = s_k + (gr << 8) + ((gc << 4) ^ swz_idx256(gr));
        if g < active_max_g && g < max_groups {
            let gu = g as usize;
            let (bidx, boff) = if cbs == 1024 { (gu >> 10, gu & 1023) } else { (gu / cbs, gu % cbs) };
            let pblk_i = *bt_row.add(bidx);
            if pblk_i >= 0 {
                let ptr = comp_k_cache.add(((pblk_i as usize) * cbs + boff) * 128 + ((gc * 8) as usize));
                sts_u4(dst, ldg_u4(ptr as *const u32));
            } else {
                sts_u4(dst, [0u32; 4]);
            }
        } else {
            sts_u4(dst, [0u32; 4]);
        }
        it += 1;
    }

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let ar = qp_m + group * 4 + t;
    let br = warp * 16 + qp_n + group * 4 + t;
    let a_base = s_q + (ar << 8);
    let a_swz = swz_idx256(ar);
    let b_base = s_k + (br << 8);
    let b_swz = swz_idx256(br);

    let mut tot = [0.0f32; 8];
    let mut h = 0usize;
    while h < 4 {
        let mut iq_it = 0u32;
        while iq_it < 2 {
            let idx = tid + iq_it * 128;
            let qr = idx >> 4;
            let qc = idx & 15;
            let qi = q0 + (qr as i32);
            let qv = if qi < num_q {
                ldg_u4(iq.add(((qi as usize) * 4 + h) * 128 + ((qc * 8) as usize)) as *const u32)
            } else {
                [0u32; 4]
            };
            sts_u4(s_q + (qr << 8) + ((qc << 4) ^ swz_idx256(qr)), qv);
            iq_it += 1;
        }
        bar_sync();

        let mut acc = [0.0f32; 8];
        let mut kk_b = 0u32;
        while kk_b < 256 {
            let av = lds_u4(a_base + (kk_b ^ a_swz));
            let bv = lds_u4(b_base + (kk_b ^ b_swz));
            acc = mma_m8n8k4_row_col_f32(av[0], av[1], bv[0], bv[1], acc);
            acc = mma_m8n8k4_row_col_f32(av[2], av[3], bv[2], bv[3], acc);
            kk_b += 16;
        }
        if acc[0] > 0.0f32 { tot[0] += acc[0]; }
        if acc[1] > 0.0f32 { tot[1] += acc[1]; }
        if acc[2] > 0.0f32 { tot[2] += acc[2]; }
        if acc[3] > 0.0f32 { tot[3] += acc[3]; }
        if acc[4] > 0.0f32 { tot[4] += acc[4]; }
        if acc[5] > 0.0f32 { tot[5] += acc[5]; }
        if acc[6] > 0.0f32 { tot[6] += acc[6]; }
        if acc[7] > 0.0f32 { tot[7] += acc[7]; }
        bar_sync();
        h += 1;
    }

    const INV_SQRT128: f32 = 0.08838834764831845f32;
    let r0 = q0 + ((qp_m + group * 4 + (t & 1)) as i32);
    let r1 = r0 + 2;
    let c0 = g0 + ((warp * 16 + qp_n + (t & 2)) as i32);
    let c4 = c0 + 4;
    let mg_u = max_groups as usize;

    if r0 < num_q {
        let vis0 = *q_num_groups.add(r0 as usize);
        let row_out = scores_out.add((r0 as usize) * mg_u);
        if c0 < active_max_g && c0 < max_groups { *row_out.add(c0 as usize) = if c0 < vis0 { tot[0] * INV_SQRT128 } else { -1.0e30f32 }; }
        if c0 + 1 < active_max_g && c0 + 1 < max_groups { *row_out.add((c0 + 1) as usize) = if c0 + 1 < vis0 { tot[1] * INV_SQRT128 } else { -1.0e30f32 }; }
        if c4 < active_max_g && c4 < max_groups { *row_out.add(c4 as usize) = if c4 < vis0 { tot[4] * INV_SQRT128 } else { -1.0e30f32 }; }
        if c4 + 1 < active_max_g && c4 + 1 < max_groups { *row_out.add((c4 + 1) as usize) = if c4 + 1 < vis0 { tot[5] * INV_SQRT128 } else { -1.0e30f32 }; }
    }
    if r1 < num_q {
        let vis1 = *q_num_groups.add(r1 as usize);
        let row_out = scores_out.add((r1 as usize) * mg_u);
        if c0 < active_max_g && c0 < max_groups { *row_out.add(c0 as usize) = if c0 < vis1 { tot[2] * INV_SQRT128 } else { -1.0e30f32 }; }
        if c0 + 1 < active_max_g && c0 + 1 < max_groups { *row_out.add((c0 + 1) as usize) = if c0 + 1 < vis1 { tot[3] * INV_SQRT128 } else { -1.0e30f32 }; }
        if c4 < active_max_g && c4 < max_groups { *row_out.add(c4 as usize) = if c4 < vis1 { tot[6] * INV_SQRT128 } else { -1.0e30f32 }; }
        if c4 + 1 < active_max_g && c4 + 1 < max_groups { *row_out.add((c4 + 1) as usize) = if c4 + 1 < vis1 { tot[7] * INV_SQRT128 } else { -1.0e30f32 }; }
    }
}

/// Wave 4 0-Bank-Conflict (`P_STRIDE=80`, XOR-swizzled `s_kv` `STRIDE=512`!) + Half-Warp Metadata Broadcast
/// (16x fewer `topk_indices` / `block_table` loads!) + Paired `STS.32` Sparse FP8 QSA Prefill Attention!
/// Grid: (num_q, 1, 1), Block: (256, 1, 1), smem: 29568 bytes (`carve100`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_fp8_sparse_attn_hmma_v2_f16(
    q_in: *const u16,
    gate_in: *const u16,
    k_cache_fp8: *const u8,
    v_cache_fp8: *const u8,
    block_table: *const i32,
    topk_indices: *const i32,
    q_to_seq: *const i32,
    q_positions: *const i32,
    out: *mut u16,
    num_q: i32,
    hq_local: i32,
    block_size: i32,
    max_blocks_per_seq: i32,
    topk_width: i32,
    k_scale: f32,
    v_scale: f32,
    attn_scale: f32,
) {
    let qi = ctaid_x() as i32;
    if qi >= num_q || block_size <= 0 { return; }
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let hq = hq_local as usize;
    let bs = block_size as usize;
    let mb = max_blocks_per_seq as usize;
    let q_scale = attn_scale * k_scale * 256.0;
    let v_sc256 = v_scale * 256.0;

    // SMEM layout (29,440 B -> 3 CTAs/SM in 96 KiB with carve100!):
    //   s_q[8][256]   f16 =  4096 B @ 0     (stride 512 B, XOR-swizzled)
    //   s_kv[32][256] f16 = 16384 B @ 4096  (stride 512 B, XOR-swizzled)
    //   s_s[8][8][32] f32 =  8192 B @ 20480
    //   s_p[8][40]    f16 =   640 B @ 28672 (stride 80 B -> 0 bank conflicts for mma_row=0..7!)
    //   s_m[8]        f32 =    32 B @ 29312
    //   s_l[8]        f32 =    32 B @ 29344
    //   s_alpha[8]    f32 =    32 B @ 29376
    //   s_valid[32]   i32 =   128 B @ 29408 -> end 29536 B <= 29568 B!
    let sb = smem_base_u32();
    let s_q = sb;
    let s_kv = sb + 4096;
    let s_s = sb + 20480;
    let s_p = sb + 28672;
    let s_m = sb + 29312;
    let s_l = sb + 29344;
    let s_alpha = sb + 29376;
    let s_valid = sb + 29408;

    let qi_u = qi as usize;
    let seq = *q_to_seq.add(qi_u) as usize;
    let pos = *q_positions.add(qi_u);
    let bt_row = block_table.add(seq * mb);
    let idx_row = topk_indices.add(qi_u * (topk_width as usize));

    if tid < 8 {
        sts_f32(s_m + tid * 4, -1.0e30);
        sts_f32(s_l + tid * 4, 0.0);
        sts_f32(s_alpha + tid * 4, 1.0);
    }

    {
        let h = tid >> 5;
        let c32 = tid & 31;
        let c8 = (c32 * 8) as usize;
        let qv = if (h as usize) < hq {
            ldg_u4(q_in.add((qi_u * hq + (h as usize)) * 256 + c8) as *const u32)
        } else {
            [0u32; 4]
        };
        sts_u4(s_q + (h << 9) + ((c32 << 4) ^ swz_qkv512(h)), qv);
    }
    bar_sync();

    let mma_row = (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 };
    let quad = (lane >> 2) & 3;
    let r_off = (if (lane & 16) != 0 { 4 } else { 0 }) | (lane & 1);
    let r0 = r_off;
    let r2 = r_off + 2;
    let c_b = quad * 8 + (lane & 2);
    let vn_col = quad * 8 + if (lane & 16) != 0 { 4 } else { 0 };
    let vk = lane & 3;

    let mut o_acc = [0.0f32; 8];
    let d_warp = warp * 32;
    let k_beg_b = warp * 64;
    let ck_rc = (quad & 1) * 8 + mma_row;
    let s_s_w = s_s + warp * 1024;
    let a_q_rb = s_q + (mma_row << 9);
    let a_q_swz = swz_qkv512(mma_row);
    let b_k_rb0 = s_kv + (ck_rc << 9);
    let b_k_swz = swz_qkv512(ck_rc); // swz_qkv512(ck_rc + 16) == swz_qkv512(ck_rc)!
    let a_p_rb = s_p + mma_row * 80;
    let b_cb = (d_warp + vn_col) * 2;

    let kv_t0 = tid >> 4;
    let kv_t1 = kv_t0 + 16;
    let d16 = tid & 15;
    let d_off = (d16 * 16) as usize;
    let c32_st = d16 << 5;
    let swz0 = swz_qkv512(kv_t0);
    let swz1 = swz_qkv512(kv_t1);
    let dst0_a = s_kv + (kv_t0 << 9) + (c32_st ^ swz0);
    let dst0_b = s_kv + (kv_t0 << 9) + ((c32_st + 16) ^ swz0);
    let dst1_a = s_kv + (kv_t1 << 9) + (c32_st ^ swz1);
    let dst1_b = s_kv + (kv_t1 << 9) + ((c32_st + 16) ^ swz1);
    let hw_leader = lane & 16; // 0 for lanes 0..15, 16 for lanes 16..31

    // 16x fewer index/block-table lookups: 1 lane per half-warp resolves token base and broadcasts via shfl_idx_u32!
    let resolve_k_tile = |jb_cur: i32, kv_t: u32| -> (bool, usize, [u32; 4]) {
        let mut tok_idx_u32 = 0xFFFF_FFFFu32;
        if d16 == 0 {
            let j = jb_cur + (kv_t as i32);
            let kp = if j < topk_width { *idx_row.add(j as usize) } else { -1 };
            if kp >= 0 && kp <= pos {
                let kpu = kp as usize;
                let (bidx, boff) = if bs == 4096 {
                    (kpu >> 12, kpu & 4095)
                } else {
                    let mut q: u64;
                    core::arch::asm!("div.u64 {0}, {1}, {2};", out(reg64) q, in(reg64) kpu as u64, in(reg64) bs as u64, options(pure, nomem, nostack));
                    let qu = q as usize;
                    (qu, kpu - qu * bs)
                };
                let pblk_i = *bt_row.add(bidx);
                if pblk_i >= 0 {
                    tok_idx_u32 = ((pblk_i as usize) * bs + boff) as u32;
                }
            }
        }
        let bcast = shfl_idx_u32(tok_idx_u32, hw_leader);
        if bcast != 0xFFFF_FFFFu32 {
            let off = (bcast as usize) * 256 + d_off;
            (true, off, ldg_u4(k_cache_fp8.add(off) as *const u32))
        } else {
            (false, 0usize, [0u32; 4])
        }
    };

    let (mut valid0, mut off0, mut k_raw0) = if topk_width > 0 { resolve_k_tile(0, kv_t0) } else { (false, 0, [0u32; 4]) };
    let (mut valid1, mut off1, mut k_raw1) = if topk_width > 0 { resolve_k_tile(0, kv_t1) } else { (false, 0, [0u32; 4]) };
    if topk_width > 0 {
        if d16 == 0 {
            sts_u32(s_valid + kv_t0 * 4, if valid0 { 1 } else { 0 });
            sts_u32(s_valid + kv_t1 * 4, if valid1 { 1 } else { 0 });
        }
        if valid0 {
            let a = deq_fp8x4_pow_neg8(k_raw0[0]); let b = deq_fp8x4_pow_neg8(k_raw0[1]);
            let c = deq_fp8x4_pow_neg8(k_raw0[2]); let d = deq_fp8x4_pow_neg8(k_raw0[3]);
            sts_u4(dst0_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst0_b, [c[0], c[1], d[0], d[1]]);
        } else { sts_u4(dst0_a, [0u32; 4]); sts_u4(dst0_b, [0u32; 4]); }
        if valid1 {
            let a = deq_fp8x4_pow_neg8(k_raw1[0]); let b = deq_fp8x4_pow_neg8(k_raw1[1]);
            let c = deq_fp8x4_pow_neg8(k_raw1[2]); let d = deq_fp8x4_pow_neg8(k_raw1[3]);
            sts_u4(dst1_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst1_b, [c[0], c[1], d[0], d[1]]);
        } else { sts_u4(dst1_a, [0u32; 4]); sts_u4(dst1_b, [0u32; 4]); }
        bar_sync();
    }

    let mut jb = 0i32;
    while jb < topk_width {
        let v_raw0 = if valid0 { ldg_u4(v_cache_fp8.add(off0) as *const u32) } else { [0u32; 4] };
        let v_raw1 = if valid1 { ldg_u4(v_cache_fp8.add(off1) as *const u32) } else { [0u32; 4] };

        {
            let mut s_acc0 = [0.0f32; 8];
            let mut s_acc1 = [0.0f32; 8];
            let mut kk_b = k_beg_b;
            let kk_end = k_beg_b + 64;
            while kk_b < kk_end {
                let av = lds_u4(a_q_rb + (kk_b ^ a_q_swz));
                let kb_off = kk_b ^ b_k_swz;
                let bv0 = lds_u4(b_k_rb0 + kb_off);
                let bv1 = lds_u4(b_k_rb0 + 8192 + kb_off);
                s_acc0 = mma_m8n8k4_row_col_f32(av[0], av[1], bv0[0], bv0[1], s_acc0);
                s_acc1 = mma_m8n8k4_row_col_f32(av[0], av[1], bv1[0], bv1[1], s_acc1);
                s_acc0 = mma_m8n8k4_row_col_f32(av[2], av[3], bv0[2], bv0[3], s_acc0);
                s_acc1 = mma_m8n8k4_row_col_f32(av[2], av[3], bv1[2], bv1[3], s_acc1);
                kk_b += 16;
            }
            if quad < 2 {
                let cb0 = quad * 8 + (lane & 2);
                let cb1 = cb0 + 16;
                sts_f32(s_s_w + (r0 * 32 + cb0) * 4, s_acc0[0]);
                sts_f32(s_s_w + (r0 * 32 + cb0 + 1) * 4, s_acc0[1]);
                sts_f32(s_s_w + (r0 * 32 + cb0 + 4) * 4, s_acc0[4]);
                sts_f32(s_s_w + (r0 * 32 + cb0 + 5) * 4, s_acc0[5]);
                sts_f32(s_s_w + (r2 * 32 + cb0) * 4, s_acc0[2]);
                sts_f32(s_s_w + (r2 * 32 + cb0 + 1) * 4, s_acc0[3]);
                sts_f32(s_s_w + (r2 * 32 + cb0 + 4) * 4, s_acc0[6]);
                sts_f32(s_s_w + (r2 * 32 + cb0 + 5) * 4, s_acc0[7]);

                sts_f32(s_s_w + (r0 * 32 + cb1) * 4, s_acc1[0]);
                sts_f32(s_s_w + (r0 * 32 + cb1 + 1) * 4, s_acc1[1]);
                sts_f32(s_s_w + (r0 * 32 + cb1 + 4) * 4, s_acc1[4]);
                sts_f32(s_s_w + (r0 * 32 + cb1 + 5) * 4, s_acc1[5]);
                sts_f32(s_s_w + (r2 * 32 + cb1) * 4, s_acc1[2]);
                sts_f32(s_s_w + (r2 * 32 + cb1 + 1) * 4, s_acc1[3]);
                sts_f32(s_s_w + (r2 * 32 + cb1 + 4) * 4, s_acc1[6]);
                sts_f32(s_s_w + (r2 * 32 + cb1 + 5) * 4, s_acc1[7]);
            }
        }
        bar_sync();

        {
            let active = lds_u32(s_valid + lane * 4) != 0;
            let sc = if active {
                let col_b = (warp * 32 + lane) * 4;
                let tot = lds_f32(s_s + col_b)
                    + lds_f32(s_s + 1024 + col_b)
                    + lds_f32(s_s + 2048 + col_b)
                    + lds_f32(s_s + 3072 + col_b)
                    + lds_f32(s_s + 4096 + col_b)
                    + lds_f32(s_s + 5120 + col_b)
                    + lds_f32(s_s + 6144 + col_b)
                    + lds_f32(s_s + 7168 + col_b);
                tot * q_scale
            } else {
                -1.0e30
            };
            let mx = warp_reduce_max(sc);
            let old_m = lds_f32(s_m + warp * 4);
            let new_m = fmax_f32(old_m, mx);
            let alpha = fast_exp(old_m - new_m);
            let pr = if active { fast_exp(sc - new_m) } else { 0.0 };
            let ls = warp_reduce_sum(pr);
            let pr_peer = shfl_bfly_f32(pr, 1);
            if (lane & 1) == 0 {
                sts_u32(s_p + warp * 80 + lane * 2, cvt_f32x2_to_f16x2(pr, pr_peer));
            }
            if lane == 0 {
                sts_f32(s_m + warp * 4, new_m);
                sts_f32(s_l + warp * 4, lds_f32(s_l + warp * 4) * alpha + ls);
                sts_f32(s_alpha + warp * 4, alpha);
            }
        }
        if valid0 {
            let a = deq_fp8x4_pow_neg8(v_raw0[0]); let b = deq_fp8x4_pow_neg8(v_raw0[1]);
            let c = deq_fp8x4_pow_neg8(v_raw0[2]); let d = deq_fp8x4_pow_neg8(v_raw0[3]);
            sts_u4(dst0_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst0_b, [c[0], c[1], d[0], d[1]]);
        } else { sts_u4(dst0_a, [0u32; 4]); sts_u4(dst0_b, [0u32; 4]); }
        if valid1 {
            let a = deq_fp8x4_pow_neg8(v_raw1[0]); let b = deq_fp8x4_pow_neg8(v_raw1[1]);
            let c = deq_fp8x4_pow_neg8(v_raw1[2]); let d = deq_fp8x4_pow_neg8(v_raw1[3]);
            sts_u4(dst1_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst1_b, [c[0], c[1], d[0], d[1]]);
        } else { sts_u4(dst1_a, [0u32; 4]); sts_u4(dst1_b, [0u32; 4]); }
        bar_sync();

        let jb_n = jb + 32;
        let has_next = jb_n < topk_width;
        if has_next {
            let (v0n, o0n, k0n) = resolve_k_tile(jb_n, kv_t0);
            let (v1n, o1n, k1n) = resolve_k_tile(jb_n, kv_t1);
            valid0 = v0n; off0 = o0n; k_raw0 = k0n;
            valid1 = v1n; off1 = o1n; k_raw1 = k1n;
        }

        let a0 = lds_f32(s_alpha + r0 * 4);
        let a2 = lds_f32(s_alpha + r2 * 4);
        o_acc[0] *= a0; o_acc[1] *= a0; o_acc[4] *= a0; o_acc[5] *= a0;
        o_acc[2] *= a2; o_acc[3] *= a2; o_acc[6] *= a2; o_acc[7] *= a2;

        let mut kk = 0u32;
        while kk < 32 {
            let av = lds_u4(a_p_rb + kk * 2);
            let v_swz = swz_qkv512(kk + vk);
            let col_off = b_cb ^ v_swz;
            let r0_b = s_kv + ((kk + vk) << 9) + col_off;
            let b0 = lds_u2(r0_b);
            let b1 = lds_u2(r0_b + 2048);
            o_acc = mma_m8n8k4_row_row_f32(av[0], av[1], b0[0], b0[1], o_acc);
            o_acc = mma_m8n8k4_row_row_f32(av[2], av[3], b1[0], b1[1], o_acc);
            kk += 8;
        }
        if has_next {
            bar_sync();
            if d16 == 0 {
                sts_u32(s_valid + kv_t0 * 4, if valid0 { 1 } else { 0 });
                sts_u32(s_valid + kv_t1 * 4, if valid1 { 1 } else { 0 });
            }
            if valid0 {
                let a = deq_fp8x4_pow_neg8(k_raw0[0]); let b = deq_fp8x4_pow_neg8(k_raw0[1]);
                let c = deq_fp8x4_pow_neg8(k_raw0[2]); let d = deq_fp8x4_pow_neg8(k_raw0[3]);
                sts_u4(dst0_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst0_b, [c[0], c[1], d[0], d[1]]);
            } else { sts_u4(dst0_a, [0u32; 4]); sts_u4(dst0_b, [0u32; 4]); }
            if valid1 {
                let a = deq_fp8x4_pow_neg8(k_raw1[0]); let b = deq_fp8x4_pow_neg8(k_raw1[1]);
                let c = deq_fp8x4_pow_neg8(k_raw1[2]); let d = deq_fp8x4_pow_neg8(k_raw1[3]);
                sts_u4(dst1_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst1_b, [c[0], c[1], d[0], d[1]]);
            } else { sts_u4(dst1_a, [0u32; 4]); sts_u4(dst1_b, [0u32; 4]); }
            bar_sync();
        }
        jb = jb_n;
    }

    let l0 = lds_f32(s_l + r0 * 4);
    let l2 = lds_f32(s_l + r2 * 4);
    let inv0 = v_sc256 / (if l0 > 0.0 { l0 } else { 1.0 });
    let inv2 = v_sc256 / (if l2 > 0.0 { l2 } else { 1.0 });
    let dc = (d_warp + c_b) as usize;
    if (r0 as usize) < hq {
        let off = (qi_u * hq + (r0 as usize)) * 256 + dc;
        let gp = gate_in.add(off); let op = out.add(off);
        let g0 = fast_sigmoid(cvt_f16_to_f32(*gp));
        let g1 = fast_sigmoid(cvt_f16_to_f32(*gp.add(1)));
        let g4 = fast_sigmoid(cvt_f16_to_f32(*gp.add(4)));
        let g5 = fast_sigmoid(cvt_f16_to_f32(*gp.add(5)));
        *(op as *mut u32) = cvt_f32x2_to_f16x2(o_acc[0] * inv0 * g0, o_acc[1] * inv0 * g1);
        *(op.add(4) as *mut u32) = cvt_f32x2_to_f16x2(o_acc[4] * inv0 * g4, o_acc[5] * inv0 * g5);
    }
    if (r2 as usize) < hq {
        let off = (qi_u * hq + (r2 as usize)) * 256 + dc;
        let gp = gate_in.add(off); let op = out.add(off);
        let g2 = fast_sigmoid(cvt_f16_to_f32(*gp));
        let g3 = fast_sigmoid(cvt_f16_to_f32(*gp.add(1)));
        let g6 = fast_sigmoid(cvt_f16_to_f32(*gp.add(4)));
        let g7 = fast_sigmoid(cvt_f16_to_f32(*gp.add(5)));
        *(op as *mut u32) = cvt_f32x2_to_f16x2(o_acc[2] * inv2 * g2, o_acc[3] * inv2 * g3);
        *(op.add(4) as *mut u32) = cvt_f32x2_to_f16x2(o_acc[6] * inv2 * g6, o_acc[7] * inv2 * g7);
    }
}

/// Wave 5 Split-KV FlashDecoding Stage 1 (Dense Causal FP8 HMMA.884, 8-Head Shared KV, 0-Bank-Conflict)!
/// Splits `0..=pos` across `num_splits` CTAs per query (`16..32` splits -> fills all 80 SMs!), with 8x K/V reuse
/// across all 8 Q heads and Tensor Core `HMMA.884` — ~20-30x faster than scalar decode at `pos = 1K..4K`!
/// 100% CUDA-graph safe (fixed grid, dynamic `q_positions`, idle splits early-exit with `l=0`).
/// Grid: (num_splits, num_q, 1), Block: (256, 1, 1), smem: 29568 bytes (`carve100`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_fp8_causal_flash_decode_splitkv_f16(
    q_in: *const u16,            // [num_q, hq_local, 256] f16
    gate_in: *const u16,         // [num_q, hq_local, 256] f16 (direct epilogue when active_splits == 1)
    k_cache_fp8: *const u8,      // [num_blocks, block_size, 256] u8
    v_cache_fp8: *const u8,      // [num_blocks, block_size, 256] u8
    block_table: *const i32,     // [num_seqs, max_blocks_per_seq]
    q_to_seq: *const i32,        // [num_q] (or null -> 0)
    q_positions: *const i32,     // [num_q]
    partial_o: *mut f32,         // [num_q, num_splits, hq_local, 256] f32
    partial_ml: *mut f32,        // [num_q, num_splits, hq_local, 2] f32 (m_s, l_s)
    out: *mut u16,               // [num_q, hq_local, 256] f16 (direct epilogue when active_splits == 1)
    num_q: i32,
    hq_local: i32,
    block_size: i32,
    max_blocks_per_seq: i32,
    num_splits: i32,
    k_scale: f32,
    v_scale: f32,
    attn_scale: f32,
) {
    let split_id = ctaid_x() as i32;
    let qi = ctaid_y() as i32;
    if qi >= num_q || split_id >= num_splits || block_size <= 0 || num_splits <= 0 {
        return;
    }
    let tid = tid_x();
    let qi_u = qi as usize;
    let hq = hq_local as usize;
    let ns_u = num_splits as usize;
    let sp_u = split_id as usize;
    let pos = *q_positions.add(qi_u);
    let total_kv = pos + 1;
    if total_kv <= 0 {
        return;
    }

    let mut raw_per: u32;
    core::arch::asm!(
        "div.u32 {0}, {1}, {2};",
        out(reg32) raw_per,
        in(reg32) (total_kv + num_splits - 1) as u32,
        in(reg32) num_splits as u32,
        options(pure, nomem, nostack),
    );
    let kv_per_split = (((raw_per as i32) + 31) & !31).max(32);
    let mut act_u: u32;
    core::arch::asm!(
        "div.u32 {0}, {1}, {2};",
        out(reg32) act_u,
        in(reg32) (total_kv + kv_per_split - 1) as u32,
        in(reg32) kv_per_split as u32,
        options(pure, nomem, nostack),
    );
    let active_splits = (act_u as i32).min(num_splits);
    if split_id >= active_splits {
        return;
    }
    let k_beg = split_id * kv_per_split;
    let k_end = if k_beg + kv_per_split < total_kv { k_beg + kv_per_split } else { total_kv };

    let warp = tid >> 5;
    let lane = tid & 31;
    let bs = block_size as usize;
    let mb = max_blocks_per_seq as usize;
    let q_scale = attn_scale * k_scale * 256.0;

    let sb = smem_base_u32();
    let s_q = sb;
    let s_kv = sb + 4096;
    let s_s = sb + 20480;
    let s_p = sb + 28672;
    let s_m = sb + 29312;
    let s_l = sb + 29344;
    let s_alpha = sb + 29376;
    let s_valid = sb + 29408;

    let seq = if q_to_seq.is_null() { 0usize } else { (*q_to_seq.add(qi_u)).max(0) as usize };
    let bt_row = block_table.add(seq * mb);

    if tid < 8 {
        sts_f32(s_m + tid * 4, -1.0e30);
        sts_f32(s_l + tid * 4, 0.0);
        sts_f32(s_alpha + tid * 4, 1.0);
    }

    {
        let h = tid >> 5;
        let c32 = tid & 31;
        let c8 = (c32 * 8) as usize;
        let qv = if (h as usize) < hq {
            ldg_u4(q_in.add((qi_u * hq + (h as usize)) * 256 + c8) as *const u32)
        } else {
            [0u32; 4]
        };
        sts_u4(s_q + (h << 9) + ((c32 << 4) ^ swz_qkv512(h)), qv);
    }
    bar_sync();

    let mma_row = (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 };
    let quad = (lane >> 2) & 3;
    let r_off = (if (lane & 16) != 0 { 4 } else { 0 }) | (lane & 1);
    let r0 = r_off;
    let r2 = r_off + 2;
    let c_b = quad * 8 + (lane & 2);
    let vn_col = quad * 8 + if (lane & 16) != 0 { 4 } else { 0 };
    let vk = lane & 3;

    let mut o_acc = [0.0f32; 8];
    let d_warp = warp * 32;
    let k_beg_b = warp * 64;
    let ck_rc = (quad & 1) * 8 + mma_row;
    let s_s_w = s_s + warp * 1024;
    let a_q_rb = s_q + (mma_row << 9);
    let a_q_swz = swz_qkv512(mma_row);
    let b_k_rb0 = s_kv + (ck_rc << 9);
    let b_k_swz = swz_qkv512(ck_rc);
    let a_p_rb = s_p + mma_row * 80;
    let b_cb = (d_warp + vn_col) * 2;

    let kv_t0 = tid >> 4;
    let kv_t1 = kv_t0 + 16;
    let d16 = tid & 15;
    let d_off = (d16 * 16) as usize;
    let c32_st = d16 << 5;
    let swz0 = swz_qkv512(kv_t0);
    let swz1 = swz_qkv512(kv_t1);
    let dst0_a = s_kv + (kv_t0 << 9) + (c32_st ^ swz0);
    let dst0_b = s_kv + (kv_t0 << 9) + ((c32_st + 16) ^ swz0);
    let dst1_a = s_kv + (kv_t1 << 9) + (c32_st ^ swz1);
    let dst1_b = s_kv + (kv_t1 << 9) + ((c32_st + 16) ^ swz1);

    let resolve_k_tile = |jb_cur: i32, kv_t: u32| -> (bool, usize, [u32; 4]) {
        let j = jb_cur + (kv_t as i32);
        if j < k_end {
            let ju = j as usize;
            let (bidx, boff) = if bs == 4096 {
                (ju >> 12, ju & 4095)
            } else {
                let mut q: u64;
                core::arch::asm!("div.u64 {0}, {1}, {2};", out(reg64) q, in(reg64) ju as u64, in(reg64) bs as u64, options(pure, nomem, nostack));
                let qu = q as usize;
                (qu, ju - qu * bs)
            };
            let pblk_i = *bt_row.add(bidx);
            if pblk_i >= 0 {
                let off = ((pblk_i as usize) * bs + boff) * 256 + d_off;
                return (true, off, ldg_u4(k_cache_fp8.add(off) as *const u32));
            }
        }
        (false, 0usize, [0u32; 4])
    };

    let (mut valid0, mut off0, mut k_raw0) = resolve_k_tile(k_beg, kv_t0);
    let (mut valid1, mut off1, mut k_raw1) = resolve_k_tile(k_beg, kv_t1);
    if d16 == 0 {
        sts_u32(s_valid + kv_t0 * 4, if valid0 { 1 } else { 0 });
        sts_u32(s_valid + kv_t1 * 4, if valid1 { 1 } else { 0 });
    }
    if valid0 {
        let a = deq_fp8x4_pow_neg8(k_raw0[0]); let b = deq_fp8x4_pow_neg8(k_raw0[1]);
        let c = deq_fp8x4_pow_neg8(k_raw0[2]); let d = deq_fp8x4_pow_neg8(k_raw0[3]);
        sts_u4(dst0_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst0_b, [c[0], c[1], d[0], d[1]]);
    } else { sts_u4(dst0_a, [0u32; 4]); sts_u4(dst0_b, [0u32; 4]); }
    if valid1 {
        let a = deq_fp8x4_pow_neg8(k_raw1[0]); let b = deq_fp8x4_pow_neg8(k_raw1[1]);
        let c = deq_fp8x4_pow_neg8(k_raw1[2]); let d = deq_fp8x4_pow_neg8(k_raw1[3]);
        sts_u4(dst1_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst1_b, [c[0], c[1], d[0], d[1]]);
    } else { sts_u4(dst1_a, [0u32; 4]); sts_u4(dst1_b, [0u32; 4]); }
    bar_sync();

    let mut jb = k_beg;
    while jb < k_end {
        let v_raw0 = if valid0 { ldg_u4(v_cache_fp8.add(off0) as *const u32) } else { [0u32; 4] };
        let v_raw1 = if valid1 { ldg_u4(v_cache_fp8.add(off1) as *const u32) } else { [0u32; 4] };

        {
            let mut s_acc0 = [0.0f32; 8];
            let mut s_acc1 = [0.0f32; 8];
            let mut kk_b = k_beg_b;
            let kk_end = k_beg_b + 64;
            while kk_b < kk_end {
                let av = lds_u4(a_q_rb + (kk_b ^ a_q_swz));
                let kb_off = kk_b ^ b_k_swz;
                let bv0 = lds_u4(b_k_rb0 + kb_off);
                let bv1 = lds_u4(b_k_rb0 + 8192 + kb_off);
                s_acc0 = mma_m8n8k4_row_col_f32(av[0], av[1], bv0[0], bv0[1], s_acc0);
                s_acc1 = mma_m8n8k4_row_col_f32(av[0], av[1], bv1[0], bv1[1], s_acc1);
                s_acc0 = mma_m8n8k4_row_col_f32(av[2], av[3], bv0[2], bv0[3], s_acc0);
                s_acc1 = mma_m8n8k4_row_col_f32(av[2], av[3], bv1[2], bv1[3], s_acc1);
                kk_b += 16;
            }
            if quad < 2 {
                let cb0 = quad * 8 + (lane & 2);
                let cb1 = cb0 + 16;
                sts_f32(s_s_w + (r0 * 32 + cb0) * 4, s_acc0[0]);
                sts_f32(s_s_w + (r0 * 32 + cb0 + 1) * 4, s_acc0[1]);
                sts_f32(s_s_w + (r0 * 32 + cb0 + 4) * 4, s_acc0[4]);
                sts_f32(s_s_w + (r0 * 32 + cb0 + 5) * 4, s_acc0[5]);
                sts_f32(s_s_w + (r2 * 32 + cb0) * 4, s_acc0[2]);
                sts_f32(s_s_w + (r2 * 32 + cb0 + 1) * 4, s_acc0[3]);
                sts_f32(s_s_w + (r2 * 32 + cb0 + 4) * 4, s_acc0[6]);
                sts_f32(s_s_w + (r2 * 32 + cb0 + 5) * 4, s_acc0[7]);

                sts_f32(s_s_w + (r0 * 32 + cb1) * 4, s_acc1[0]);
                sts_f32(s_s_w + (r0 * 32 + cb1 + 1) * 4, s_acc1[1]);
                sts_f32(s_s_w + (r0 * 32 + cb1 + 4) * 4, s_acc1[4]);
                sts_f32(s_s_w + (r0 * 32 + cb1 + 5) * 4, s_acc1[5]);
                sts_f32(s_s_w + (r2 * 32 + cb1) * 4, s_acc1[2]);
                sts_f32(s_s_w + (r2 * 32 + cb1 + 1) * 4, s_acc1[3]);
                sts_f32(s_s_w + (r2 * 32 + cb1 + 4) * 4, s_acc1[6]);
                sts_f32(s_s_w + (r2 * 32 + cb1 + 5) * 4, s_acc1[7]);
            }
        }
        bar_sync();

        {
            let active = lds_u32(s_valid + lane * 4) != 0;
            let sc = if active {
                let col_b = (warp * 32 + lane) * 4;
                let tot = lds_f32(s_s + col_b)
                    + lds_f32(s_s + 1024 + col_b)
                    + lds_f32(s_s + 2048 + col_b)
                    + lds_f32(s_s + 3072 + col_b)
                    + lds_f32(s_s + 4096 + col_b)
                    + lds_f32(s_s + 5120 + col_b)
                    + lds_f32(s_s + 6144 + col_b)
                    + lds_f32(s_s + 7168 + col_b);
                tot * q_scale
            } else {
                -1.0e30
            };
            let mx = warp_reduce_max(sc);
            let old_m = lds_f32(s_m + warp * 4);
            let new_m = fmax_f32(old_m, mx);
            let alpha = fast_exp(old_m - new_m);
            let pr = if active { fast_exp(sc - new_m) } else { 0.0 };
            let ls = warp_reduce_sum(pr);
            let pr_peer = shfl_bfly_f32(pr, 1);
            if (lane & 1) == 0 {
                sts_u32(s_p + warp * 80 + lane * 2, cvt_f32x2_to_f16x2(pr, pr_peer));
            }
            if lane == 0 {
                sts_f32(s_m + warp * 4, new_m);
                sts_f32(s_l + warp * 4, lds_f32(s_l + warp * 4) * alpha + ls);
                sts_f32(s_alpha + warp * 4, alpha);
            }
        }
        if valid0 {
            let a = deq_fp8x4_pow_neg8(v_raw0[0]); let b = deq_fp8x4_pow_neg8(v_raw0[1]);
            let c = deq_fp8x4_pow_neg8(v_raw0[2]); let d = deq_fp8x4_pow_neg8(v_raw0[3]);
            sts_u4(dst0_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst0_b, [c[0], c[1], d[0], d[1]]);
        } else { sts_u4(dst0_a, [0u32; 4]); sts_u4(dst0_b, [0u32; 4]); }
        if valid1 {
            let a = deq_fp8x4_pow_neg8(v_raw1[0]); let b = deq_fp8x4_pow_neg8(v_raw1[1]);
            let c = deq_fp8x4_pow_neg8(v_raw1[2]); let d = deq_fp8x4_pow_neg8(v_raw1[3]);
            sts_u4(dst1_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst1_b, [c[0], c[1], d[0], d[1]]);
        } else { sts_u4(dst1_a, [0u32; 4]); sts_u4(dst1_b, [0u32; 4]); }
        bar_sync();

        let jb_n = jb + 32;
        let has_next = jb_n < k_end;
        if has_next {
            let (v0n, o0n, k0n) = resolve_k_tile(jb_n, kv_t0);
            let (v1n, o1n, k1n) = resolve_k_tile(jb_n, kv_t1);
            valid0 = v0n; off0 = o0n; k_raw0 = k0n;
            valid1 = v1n; off1 = o1n; k_raw1 = k1n;
        }

        let a0 = lds_f32(s_alpha + r0 * 4);
        let a2 = lds_f32(s_alpha + r2 * 4);
        o_acc[0] *= a0; o_acc[1] *= a0; o_acc[4] *= a0; o_acc[5] *= a0;
        o_acc[2] *= a2; o_acc[3] *= a2; o_acc[6] *= a2; o_acc[7] *= a2;

        let mut kk = 0u32;
        while kk < 32 {
            let av = lds_u4(a_p_rb + kk * 2);
            let v_swz = swz_qkv512(kk + vk);
            let col_off = b_cb ^ v_swz;
            let r0_b = s_kv + ((kk + vk) << 9) + col_off;
            let b0 = lds_u2(r0_b);
            let b1 = lds_u2(r0_b + 2048);
            o_acc = mma_m8n8k4_row_row_f32(av[0], av[1], b0[0], b0[1], o_acc);
            o_acc = mma_m8n8k4_row_row_f32(av[2], av[3], b1[0], b1[1], o_acc);
            kk += 8;
        }
        if has_next {
            bar_sync();
            if d16 == 0 {
                sts_u32(s_valid + kv_t0 * 4, if valid0 { 1 } else { 0 });
                sts_u32(s_valid + kv_t1 * 4, if valid1 { 1 } else { 0 });
            }
            if valid0 {
                let a = deq_fp8x4_pow_neg8(k_raw0[0]); let b = deq_fp8x4_pow_neg8(k_raw0[1]);
                let c = deq_fp8x4_pow_neg8(k_raw0[2]); let d = deq_fp8x4_pow_neg8(k_raw0[3]);
                sts_u4(dst0_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst0_b, [c[0], c[1], d[0], d[1]]);
            } else { sts_u4(dst0_a, [0u32; 4]); sts_u4(dst0_b, [0u32; 4]); }
            if valid1 {
                let a = deq_fp8x4_pow_neg8(k_raw1[0]); let b = deq_fp8x4_pow_neg8(k_raw1[1]);
                let c = deq_fp8x4_pow_neg8(k_raw1[2]); let d = deq_fp8x4_pow_neg8(k_raw1[3]);
                sts_u4(dst1_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst1_b, [c[0], c[1], d[0], d[1]]);
            } else { sts_u4(dst1_a, [0u32; 4]); sts_u4(dst1_b, [0u32; 4]); }
            bar_sync();
        }
        jb = jb_n;
    }

    let dc = (d_warp + c_b) as usize;
    if active_splits == 1 {
        let v_sc256 = v_scale * 256.0f32;
        let l0 = lds_f32(s_l + r0 * 4);
        let l2 = lds_f32(s_l + r2 * 4);
        let inv0 = v_sc256 / (if l0 > 0.0 { l0 } else { 1.0 });
        let inv2 = v_sc256 / (if l2 > 0.0 { l2 } else { 1.0 });
        if (r0 as usize) < hq {
            let off = (qi_u * hq + (r0 as usize)) * 256 + dc;
            let gp = gate_in.add(off); let op = out.add(off);
            let g0 = fast_sigmoid(cvt_f16_to_f32(*gp));
            let g1 = fast_sigmoid(cvt_f16_to_f32(*gp.add(1)));
            let g4 = fast_sigmoid(cvt_f16_to_f32(*gp.add(4)));
            let g5 = fast_sigmoid(cvt_f16_to_f32(*gp.add(5)));
            *(op as *mut u32) = cvt_f32x2_to_f16x2(o_acc[0] * inv0 * g0, o_acc[1] * inv0 * g1);
            *(op.add(4) as *mut u32) = cvt_f32x2_to_f16x2(o_acc[4] * inv0 * g4, o_acc[5] * inv0 * g5);
        }
        if (r2 as usize) < hq {
            let off = (qi_u * hq + (r2 as usize)) * 256 + dc;
            let gp = gate_in.add(off); let op = out.add(off);
            let g2 = fast_sigmoid(cvt_f16_to_f32(*gp));
            let g3 = fast_sigmoid(cvt_f16_to_f32(*gp.add(1)));
            let g6 = fast_sigmoid(cvt_f16_to_f32(*gp.add(4)));
            let g7 = fast_sigmoid(cvt_f16_to_f32(*gp.add(5)));
            *(op as *mut u32) = cvt_f32x2_to_f16x2(o_acc[2] * inv2 * g2, o_acc[3] * inv2 * g3);
            *(op.add(4) as *mut u32) = cvt_f32x2_to_f16x2(o_acc[6] * inv2 * g6, o_acc[7] * inv2 * g7);
        }
    } else {
        if (tid as usize) < hq {
            let ml_off = ((qi_u * ns_u + sp_u) * hq + (tid as usize)) * 2;
            *partial_ml.add(ml_off) = lds_f32(s_m + tid * 4);
            *partial_ml.add(ml_off + 1) = lds_f32(s_l + tid * 4);
        }
        if (r0 as usize) < hq {
            let base = ((qi_u * ns_u + sp_u) * hq + (r0 as usize)) * 256 + dc;
            stg_u2(partial_o.add(base) as *mut u32, [o_acc[0].to_bits(), o_acc[1].to_bits()]);
            stg_u2(partial_o.add(base + 4) as *mut u32, [o_acc[4].to_bits(), o_acc[5].to_bits()]);
        }
        if (r2 as usize) < hq {
            let base = ((qi_u * ns_u + sp_u) * hq + (r2 as usize)) * 256 + dc;
            stg_u2(partial_o.add(base) as *mut u32, [o_acc[2].to_bits(), o_acc[3].to_bits()]);
            stg_u2(partial_o.add(base + 4) as *mut u32, [o_acc[6].to_bits(), o_acc[7].to_bits()]);
        }
    }
}

/// Wave 5 Split-KV FlashDecoding Stage 1 (Sparse Top-K FP8 HMMA.884, 8-Head Shared KV, 0-Bank-Conflict)!
/// Splits `0..topk_width` across `num_splits` CTAs per query (`16..32` splits -> ~6-7x faster sparse decode!).
/// Grid: (num_splits, num_q, 1), Block: (256, 1, 1), smem: 29568 bytes (`carve100`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_fp8_sparse_attn_splitkv_hmma_f16(
    q_in: *const u16,
    k_cache_fp8: *const u8,
    v_cache_fp8: *const u8,
    block_table: *const i32,
    topk_indices: *const i32,
    q_to_seq: *const i32,
    q_positions: *const i32,
    partial_o: *mut f32,
    partial_ml: *mut f32,
    num_q: i32,
    hq_local: i32,
    block_size: i32,
    max_blocks_per_seq: i32,
    topk_width: i32,
    num_splits: i32,
    k_scale: f32,
    attn_scale: f32,
) {
    let split_id = ctaid_x() as i32;
    let qi = ctaid_y() as i32;
    if qi >= num_q || split_id >= num_splits || block_size <= 0 || num_splits <= 0 {
        return;
    }
    let tid = tid_x();
    let qi_u = qi as usize;
    let hq = hq_local as usize;
    let ns_u = num_splits as usize;
    let sp_u = split_id as usize;
    if topk_width <= 0 {
        if (tid as usize) < hq {
            let ml_off = ((qi_u * ns_u + sp_u) * hq + (tid as usize)) * 2;
            *partial_ml.add(ml_off) = -1.0e30f32;
            *partial_ml.add(ml_off + 1) = 0.0f32;
        }
        return;
    }

    let mut raw_per: u32;
    core::arch::asm!(
        "div.u32 {0}, {1}, {2};",
        out(reg32) raw_per,
        in(reg32) (topk_width + num_splits - 1) as u32,
        in(reg32) num_splits as u32,
        options(pure, nomem, nostack),
    );
    let kv_per_split = (((raw_per as i32) + 31) & !31).max(32);
    let jb_beg = split_id * kv_per_split;
    if jb_beg >= topk_width {
        if (tid as usize) < hq {
            let ml_off = ((qi_u * ns_u + sp_u) * hq + (tid as usize)) * 2;
            *partial_ml.add(ml_off) = -1.0e30f32;
            *partial_ml.add(ml_off + 1) = 0.0f32;
        }
        return;
    }
    let jb_end = if jb_beg + kv_per_split < topk_width { jb_beg + kv_per_split } else { topk_width };

    let warp = tid >> 5;
    let lane = tid & 31;
    let bs = block_size as usize;
    let mb = max_blocks_per_seq as usize;
    let q_scale = attn_scale * k_scale * 256.0;

    let sb = smem_base_u32();
    let s_q = sb;
    let s_kv = sb + 4096;
    let s_s = sb + 20480;
    let s_p = sb + 28672;
    let s_m = sb + 29312;
    let s_l = sb + 29344;
    let s_alpha = sb + 29376;
    let s_valid = sb + 29408;

    let seq = if q_to_seq.is_null() { 0usize } else { (*q_to_seq.add(qi_u)).max(0) as usize };
    let pos = *q_positions.add(qi_u);
    let bt_row = block_table.add(seq * mb);
    let idx_row = topk_indices.add(qi_u * (topk_width as usize));

    if tid < 8 {
        sts_f32(s_m + tid * 4, -1.0e30);
        sts_f32(s_l + tid * 4, 0.0);
        sts_f32(s_alpha + tid * 4, 1.0);
    }

    {
        let h = tid >> 5;
        let c32 = tid & 31;
        let c8 = (c32 * 8) as usize;
        let qv = if (h as usize) < hq {
            ldg_u4(q_in.add((qi_u * hq + (h as usize)) * 256 + c8) as *const u32)
        } else {
            [0u32; 4]
        };
        sts_u4(s_q + (h << 9) + ((c32 << 4) ^ swz_qkv512(h)), qv);
    }
    bar_sync();

    let mma_row = (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 };
    let quad = (lane >> 2) & 3;
    let r_off = (if (lane & 16) != 0 { 4 } else { 0 }) | (lane & 1);
    let r0 = r_off;
    let r2 = r_off + 2;
    let c_b = quad * 8 + (lane & 2);
    let vn_col = quad * 8 + if (lane & 16) != 0 { 4 } else { 0 };
    let vk = lane & 3;

    let mut o_acc = [0.0f32; 8];
    let d_warp = warp * 32;
    let k_beg_b = warp * 64;
    let ck_rc = (quad & 1) * 8 + mma_row;
    let s_s_w = s_s + warp * 1024;
    let a_q_rb = s_q + (mma_row << 9);
    let a_q_swz = swz_qkv512(mma_row);
    let b_k_rb0 = s_kv + (ck_rc << 9);
    let b_k_swz = swz_qkv512(ck_rc);
    let a_p_rb = s_p + mma_row * 80;
    let b_cb = (d_warp + vn_col) * 2;

    let kv_t0 = tid >> 4;
    let kv_t1 = kv_t0 + 16;
    let d16 = tid & 15;
    let d_off = (d16 * 16) as usize;
    let c32_st = d16 << 5;
    let swz0 = swz_qkv512(kv_t0);
    let swz1 = swz_qkv512(kv_t1);
    let dst0_a = s_kv + (kv_t0 << 9) + (c32_st ^ swz0);
    let dst0_b = s_kv + (kv_t0 << 9) + ((c32_st + 16) ^ swz0);
    let dst1_a = s_kv + (kv_t1 << 9) + (c32_st ^ swz1);
    let dst1_b = s_kv + (kv_t1 << 9) + ((c32_st + 16) ^ swz1);
    let hw_leader = lane & 16;

    let resolve_k_tile = |jb_cur: i32, kv_t: u32| -> (bool, usize, [u32; 4]) {
        let mut tok_idx_u32 = 0xFFFF_FFFFu32;
        if d16 == 0 {
            let j = jb_cur + (kv_t as i32);
            let kp = if j < jb_end { *idx_row.add(j as usize) } else { -1 };
            if kp >= 0 && kp <= pos {
                let kpu = kp as usize;
                let (bidx, boff) = if bs == 4096 {
                    (kpu >> 12, kpu & 4095)
                } else {
                    let mut q: u64;
                    core::arch::asm!("div.u64 {0}, {1}, {2};", out(reg64) q, in(reg64) kpu as u64, in(reg64) bs as u64, options(pure, nomem, nostack));
                    let qu = q as usize;
                    (qu, kpu - qu * bs)
                };
                let pblk_i = *bt_row.add(bidx);
                if pblk_i >= 0 {
                    tok_idx_u32 = ((pblk_i as usize) * bs + boff) as u32;
                }
            }
        }
        let bcast = shfl_idx_u32(tok_idx_u32, hw_leader);
        if bcast != 0xFFFF_FFFFu32 {
            let off = (bcast as usize) * 256 + d_off;
            (true, off, ldg_u4(k_cache_fp8.add(off) as *const u32))
        } else {
            (false, 0usize, [0u32; 4])
        }
    };

    let (mut valid0, mut off0, mut k_raw0) = resolve_k_tile(jb_beg, kv_t0);
    let (mut valid1, mut off1, mut k_raw1) = resolve_k_tile(jb_beg, kv_t1);
    if d16 == 0 {
        sts_u32(s_valid + kv_t0 * 4, if valid0 { 1 } else { 0 });
        sts_u32(s_valid + kv_t1 * 4, if valid1 { 1 } else { 0 });
    }
    if valid0 {
        let a = deq_fp8x4_pow_neg8(k_raw0[0]); let b = deq_fp8x4_pow_neg8(k_raw0[1]);
        let c = deq_fp8x4_pow_neg8(k_raw0[2]); let d = deq_fp8x4_pow_neg8(k_raw0[3]);
        sts_u4(dst0_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst0_b, [c[0], c[1], d[0], d[1]]);
    } else { sts_u4(dst0_a, [0u32; 4]); sts_u4(dst0_b, [0u32; 4]); }
    if valid1 {
        let a = deq_fp8x4_pow_neg8(k_raw1[0]); let b = deq_fp8x4_pow_neg8(k_raw1[1]);
        let c = deq_fp8x4_pow_neg8(k_raw1[2]); let d = deq_fp8x4_pow_neg8(k_raw1[3]);
        sts_u4(dst1_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst1_b, [c[0], c[1], d[0], d[1]]);
    } else { sts_u4(dst1_a, [0u32; 4]); sts_u4(dst1_b, [0u32; 4]); }
    bar_sync();

    let mut jb = jb_beg;
    while jb < jb_end {
        let v_raw0 = if valid0 { ldg_u4(v_cache_fp8.add(off0) as *const u32) } else { [0u32; 4] };
        let v_raw1 = if valid1 { ldg_u4(v_cache_fp8.add(off1) as *const u32) } else { [0u32; 4] };

        {
            let mut s_acc0 = [0.0f32; 8];
            let mut s_acc1 = [0.0f32; 8];
            let mut kk_b = k_beg_b;
            let kk_end = k_beg_b + 64;
            while kk_b < kk_end {
                let av = lds_u4(a_q_rb + (kk_b ^ a_q_swz));
                let kb_off = kk_b ^ b_k_swz;
                let bv0 = lds_u4(b_k_rb0 + kb_off);
                let bv1 = lds_u4(b_k_rb0 + 8192 + kb_off);
                s_acc0 = mma_m8n8k4_row_col_f32(av[0], av[1], bv0[0], bv0[1], s_acc0);
                s_acc1 = mma_m8n8k4_row_col_f32(av[0], av[1], bv1[0], bv1[1], s_acc1);
                s_acc0 = mma_m8n8k4_row_col_f32(av[2], av[3], bv0[2], bv0[3], s_acc0);
                s_acc1 = mma_m8n8k4_row_col_f32(av[2], av[3], bv1[2], bv1[3], s_acc1);
                kk_b += 16;
            }
            if quad < 2 {
                let cb0 = quad * 8 + (lane & 2);
                let cb1 = cb0 + 16;
                sts_f32(s_s_w + (r0 * 32 + cb0) * 4, s_acc0[0]);
                sts_f32(s_s_w + (r0 * 32 + cb0 + 1) * 4, s_acc0[1]);
                sts_f32(s_s_w + (r0 * 32 + cb0 + 4) * 4, s_acc0[4]);
                sts_f32(s_s_w + (r0 * 32 + cb0 + 5) * 4, s_acc0[5]);
                sts_f32(s_s_w + (r2 * 32 + cb0) * 4, s_acc0[2]);
                sts_f32(s_s_w + (r2 * 32 + cb0 + 1) * 4, s_acc0[3]);
                sts_f32(s_s_w + (r2 * 32 + cb0 + 4) * 4, s_acc0[6]);
                sts_f32(s_s_w + (r2 * 32 + cb0 + 5) * 4, s_acc0[7]);

                sts_f32(s_s_w + (r0 * 32 + cb1) * 4, s_acc1[0]);
                sts_f32(s_s_w + (r0 * 32 + cb1 + 1) * 4, s_acc1[1]);
                sts_f32(s_s_w + (r0 * 32 + cb1 + 4) * 4, s_acc1[4]);
                sts_f32(s_s_w + (r0 * 32 + cb1 + 5) * 4, s_acc1[5]);
                sts_f32(s_s_w + (r2 * 32 + cb1) * 4, s_acc1[2]);
                sts_f32(s_s_w + (r2 * 32 + cb1 + 1) * 4, s_acc1[3]);
                sts_f32(s_s_w + (r2 * 32 + cb1 + 4) * 4, s_acc1[6]);
                sts_f32(s_s_w + (r2 * 32 + cb1 + 5) * 4, s_acc1[7]);
            }
        }
        bar_sync();

        {
            let active = lds_u32(s_valid + lane * 4) != 0;
            let sc = if active {
                let col_b = (warp * 32 + lane) * 4;
                let tot = lds_f32(s_s + col_b)
                    + lds_f32(s_s + 1024 + col_b)
                    + lds_f32(s_s + 2048 + col_b)
                    + lds_f32(s_s + 3072 + col_b)
                    + lds_f32(s_s + 4096 + col_b)
                    + lds_f32(s_s + 5120 + col_b)
                    + lds_f32(s_s + 6144 + col_b)
                    + lds_f32(s_s + 7168 + col_b);
                tot * q_scale
            } else {
                -1.0e30
            };
            let mx = warp_reduce_max(sc);
            let old_m = lds_f32(s_m + warp * 4);
            let new_m = fmax_f32(old_m, mx);
            let alpha = fast_exp(old_m - new_m);
            let pr = if active { fast_exp(sc - new_m) } else { 0.0 };
            let ls = warp_reduce_sum(pr);
            let pr_peer = shfl_bfly_f32(pr, 1);
            if (lane & 1) == 0 {
                sts_u32(s_p + warp * 80 + lane * 2, cvt_f32x2_to_f16x2(pr, pr_peer));
            }
            if lane == 0 {
                sts_f32(s_m + warp * 4, new_m);
                sts_f32(s_l + warp * 4, lds_f32(s_l + warp * 4) * alpha + ls);
                sts_f32(s_alpha + warp * 4, alpha);
            }
        }
        if valid0 {
            let a = deq_fp8x4_pow_neg8(v_raw0[0]); let b = deq_fp8x4_pow_neg8(v_raw0[1]);
            let c = deq_fp8x4_pow_neg8(v_raw0[2]); let d = deq_fp8x4_pow_neg8(v_raw0[3]);
            sts_u4(dst0_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst0_b, [c[0], c[1], d[0], d[1]]);
        } else { sts_u4(dst0_a, [0u32; 4]); sts_u4(dst0_b, [0u32; 4]); }
        if valid1 {
            let a = deq_fp8x4_pow_neg8(v_raw1[0]); let b = deq_fp8x4_pow_neg8(v_raw1[1]);
            let c = deq_fp8x4_pow_neg8(v_raw1[2]); let d = deq_fp8x4_pow_neg8(v_raw1[3]);
            sts_u4(dst1_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst1_b, [c[0], c[1], d[0], d[1]]);
        } else { sts_u4(dst1_a, [0u32; 4]); sts_u4(dst1_b, [0u32; 4]); }
        bar_sync();

        let jb_n = jb + 32;
        let has_next = jb_n < jb_end;
        if has_next {
            let (v0n, o0n, k0n) = resolve_k_tile(jb_n, kv_t0);
            let (v1n, o1n, k1n) = resolve_k_tile(jb_n, kv_t1);
            valid0 = v0n; off0 = o0n; k_raw0 = k0n;
            valid1 = v1n; off1 = o1n; k_raw1 = k1n;
        }

        let a0 = lds_f32(s_alpha + r0 * 4);
        let a2 = lds_f32(s_alpha + r2 * 4);
        o_acc[0] *= a0; o_acc[1] *= a0; o_acc[4] *= a0; o_acc[5] *= a0;
        o_acc[2] *= a2; o_acc[3] *= a2; o_acc[6] *= a2; o_acc[7] *= a2;

        let mut kk = 0u32;
        while kk < 32 {
            let av = lds_u4(a_p_rb + kk * 2);
            let v_swz = swz_qkv512(kk + vk);
            let col_off = b_cb ^ v_swz;
            let r0_b = s_kv + ((kk + vk) << 9) + col_off;
            let b0 = lds_u2(r0_b);
            let b1 = lds_u2(r0_b + 2048);
            o_acc = mma_m8n8k4_row_row_f32(av[0], av[1], b0[0], b0[1], o_acc);
            o_acc = mma_m8n8k4_row_row_f32(av[2], av[3], b1[0], b1[1], o_acc);
            kk += 8;
        }
        if has_next {
            bar_sync();
            if d16 == 0 {
                sts_u32(s_valid + kv_t0 * 4, if valid0 { 1 } else { 0 });
                sts_u32(s_valid + kv_t1 * 4, if valid1 { 1 } else { 0 });
            }
            if valid0 {
                let a = deq_fp8x4_pow_neg8(k_raw0[0]); let b = deq_fp8x4_pow_neg8(k_raw0[1]);
                let c = deq_fp8x4_pow_neg8(k_raw0[2]); let d = deq_fp8x4_pow_neg8(k_raw0[3]);
                sts_u4(dst0_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst0_b, [c[0], c[1], d[0], d[1]]);
            } else { sts_u4(dst0_a, [0u32; 4]); sts_u4(dst0_b, [0u32; 4]); }
            if valid1 {
                let a = deq_fp8x4_pow_neg8(k_raw1[0]); let b = deq_fp8x4_pow_neg8(k_raw1[1]);
                let c = deq_fp8x4_pow_neg8(k_raw1[2]); let d = deq_fp8x4_pow_neg8(k_raw1[3]);
                sts_u4(dst1_a, [a[0], a[1], b[0], b[1]]); sts_u4(dst1_b, [c[0], c[1], d[0], d[1]]);
            } else { sts_u4(dst1_a, [0u32; 4]); sts_u4(dst1_b, [0u32; 4]); }
            bar_sync();
        }
        jb = jb_n;
    }

    if (tid as usize) < hq {
        let ml_off = ((qi_u * ns_u + sp_u) * hq + (tid as usize)) * 2;
        *partial_ml.add(ml_off) = lds_f32(s_m + tid * 4);
        *partial_ml.add(ml_off + 1) = lds_f32(s_l + tid * 4);
    }
    let dc = (d_warp + c_b) as usize;
    if (r0 as usize) < hq {
        let base = ((qi_u * ns_u + sp_u) * hq + (r0 as usize)) * 256 + dc;
        stg_u2(partial_o.add(base) as *mut u32, [o_acc[0].to_bits(), o_acc[1].to_bits()]);
        stg_u2(partial_o.add(base + 4) as *mut u32, [o_acc[4].to_bits(), o_acc[5].to_bits()]);
    }
    if (r2 as usize) < hq {
        let base = ((qi_u * ns_u + sp_u) * hq + (r2 as usize)) * 256 + dc;
        stg_u2(partial_o.add(base) as *mut u32, [o_acc[2].to_bits(), o_acc[3].to_bits()]);
        stg_u2(partial_o.add(base + 4) as *mut u32, [o_acc[6].to_bits(), o_acc[7].to_bits()]);
    }
}

/// Wave 5 Split-KV FlashDecoding Stage 2 (Exact FP32 LogSumExp Reduce + Sigmoid Gate, 0 SMEM, 0 Barriers)!
/// Grid: (num_q, hq_local, 1), Block: (256, 1, 1), smem: 0 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_fp8_flash_decode_reduce_f16(
    partial_o: *const f32,    // [num_q, num_splits, hq_local, 256] f32
    partial_ml: *const f32,   // [num_q, num_splits, hq_local, 2] f32
    gate_in: *const u16,      // [num_q, hq_local, 256] f16
    q_positions: *const i32,  // [num_q] (non-null for dense -> trims to active_splits; null for sparse)
    out: *mut u16,            // [num_q, hq_local, 256] f16
    num_q: i32,
    hq_local: i32,
    num_splits: i32,
    v_scale: f32,
) {
    let qi = ctaid_x() as i32;
    let h = ctaid_y() as i32;
    if qi >= num_q || h >= hq_local || num_splits <= 0 {
        return;
    }
    let d = tid_x() as usize; // 0..255
    let qi_u = qi as usize;
    let h_u = h as usize;
    let hq = hq_local as usize;
    let ns = num_splits as usize;

    let ns_loop = if !q_positions.is_null() {
        let total_kv = *q_positions.add(qi_u) + 1;
        if total_kv <= 0 {
            *out.add((qi_u * hq + h_u) * 256 + d) = 0u16;
            return;
        }
        let mut raw_per: u32;
        core::arch::asm!(
            "div.u32 {0}, {1}, {2};",
            out(reg32) raw_per,
            in(reg32) (total_kv + num_splits - 1) as u32,
            in(reg32) num_splits as u32,
            options(pure, nomem, nostack),
        );
        let kv_per_split = (((raw_per as i32) + 31) & !31).max(32);
        let mut act_u: u32;
        core::arch::asm!(
            "div.u32 {0}, {1}, {2};",
            out(reg32) act_u,
            in(reg32) (total_kv + kv_per_split - 1) as u32,
            in(reg32) kv_per_split as u32,
            options(pure, nomem, nostack),
        );
        let active_splits = (act_u as i32).min(num_splits);
        if active_splits <= 1 {
            return; // Stage 1 wrote directly to `out`!
        }
        active_splits as usize
    } else {
        ns
    };

    let mut m_tot = -1.0e30f32;
    let mut s = 0usize;
    while s < ns_loop {
        let ml_off = ((qi_u * ns + s) * hq + h_u) * 2;
        let ls = *partial_ml.add(ml_off + 1);
        if ls > 0.0f32 {
            let ms = *partial_ml.add(ml_off);
            if ms > m_tot {
                m_tot = ms;
            }
        }
        s += 1;
    }

    let mut l_tot = 0.0f32;
    let mut o_tot = 0.0f32;
    let mut s = 0usize;
    while s < ns_loop {
        let ml_off = ((qi_u * ns + s) * hq + h_u) * 2;
        let ls = *partial_ml.add(ml_off + 1);
        if ls > 0.0f32 {
            let ms = *partial_ml.add(ml_off);
            let w = fast_exp(ms - m_tot);
            l_tot += ls * w;
            let o_val = *partial_o.add(((qi_u * ns + s) * hq + h_u) * 256 + d);
            o_tot = fma_rn_f32(o_val, w, o_tot);
        }
        s += 1;
    }

    let inv_l = (v_scale * 256.0f32) / (if l_tot > 0.0f32 { l_tot } else { 1.0f32 });
    let off = (qi_u * hq + h_u) * 256 + d;
    let g = fast_sigmoid(cvt_f16_to_f32(*gate_in.add(off)));
    *out.add(off) = cvt_f32_to_f16(o_tot * inv_l * g);
}
