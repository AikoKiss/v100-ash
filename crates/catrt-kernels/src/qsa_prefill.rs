//! Fast Pure-Rust Volta SM70 QSA Prefill Attention Kernels!
//! Uses TRUE `.shared` 32-bit `LDS.128`/`STS.128` (zero `LD.E.*.SYS`!)
//! and branchless register-only `deq_fp8x4_pow_neg8` (ZERO LUT, ZERO bank conflicts!).

use crate::sm70_intrinsics::*;

/// Load 16 FP8 E4M3FN bytes -> dequant in registers (scaled by 2^-8) -> 2 x STS.128!
#[inline(always)]
unsafe fn deq_fp8_16_sts(src: *const u8, dst_off: u32) {
    let ku = ldg_u4(src as *const u32);
    let a = deq_fp8x4_pow_neg8(ku[0]);
    let b = deq_fp8x4_pow_neg8(ku[1]);
    let c = deq_fp8x4_pow_neg8(ku[2]);
    let d = deq_fp8x4_pow_neg8(ku[3]);
    sts_u4(dst_off, [a[0], a[1], b[0], b[1]]);
    sts_u4(dst_off + 16, [c[0], c[1], d[0], d[1]]);
}

/// Kept for fallback/comparison (uses true LDS/STS + register FP8 dequant).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn qsa_fp8_sparse_attn_prefill_f16(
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
    if qi >= num_q { return; }
    let tid = tid_x();
    let warp = tid >> 5;
    let lane = tid & 31;
    let hq = hq_local as usize;
    let bs = block_size as usize;
    let mb = max_blocks_per_seq as usize;
    let q_scale = attn_scale * k_scale * 256.0;
    let v_sc256 = v_scale * 256.0;

    let sb = smem_base_u32();
    let s_k = sb;             // 8192 B
    let s_v = sb + 8192;      // 8192 B
    let s_valid = sb + 16384; // 64 B

    let qi_u = qi as usize;
    let seq = *q_to_seq.add(qi_u) as usize;
    let pos = *q_positions.add(qi_u);
    let bt_row = block_table.add(seq * mb);
    let idx_row = topk_indices.add(qi_u * (topk_width as usize));

    let h_valid = (warp as usize) < hq;
    let d_u32 = (lane as usize) * 4;
    let qv = if h_valid { ldg_u4((q_in.add((qi_u * hq + (warp as usize)) * 256) as *const u32).add(d_u32)) } else { [0u32; 4] };

    let (mut m_i, mut l_i) = (-1.0e30f32, 0.0f32);
    let (mut o0, mut o1, mut o2, mut o3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut o4, mut o5, mut o6, mut o7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    let kv_t = tid >> 4;
    let d_off = ((tid & 15) * 16) as usize;
    let dst_off = kv_t * 512 + (tid & 15) * 32;

    let mut jb = 0i32;
    while jb < topk_width {
        let j = jb + (kv_t as i32);
        let kp = if j < topk_width { *idx_row.add(j as usize) } else { -1 };
        let valid = kp >= 0 && kp <= pos;
        if (tid & 15) == 0 { sts_u32(s_valid + kv_t * 4, if valid { 1 } else { 0 }); }
        if valid {
            let kpu = kp as usize;
            let bidx = kpu / bs;
            let boff = kpu - bidx * bs;
            let pblk = *bt_row.add(bidx) as usize;
            let off = (pblk * bs + boff) * 256 + d_off;
            deq_fp8_16_sts(k_cache_fp8.add(off), s_k + dst_off);
            deq_fp8_16_sts(v_cache_fp8.add(off), s_v + dst_off);
        }
        bar_sync();

        if h_valid {
            let mut t = 0u32;
            while t < 16 {
                if lds_u32(s_valid + t * 4) != 0 {
                    let row_b = t * 512 + lane * 16;
                    let kv = lds_u4(s_k + row_b);
                    let sc = warp_reduce_sum(dot8_u4_f32_exact(qv, kv, 0.0)) * q_scale;
                    let nm = fmax_f32(m_i, sc);
                    let al = fast_exp(m_i - nm);
                    let pr = fast_exp(sc - nm);
                    let vv = lds_u4(s_v + row_b);
                    let (v0, v1) = cvt_f16x2_to_f32x2(vv[0]);
                    let (v2, v3) = cvt_f16x2_to_f32x2(vv[1]);
                    let (v4, v5) = cvt_f16x2_to_f32x2(vv[2]);
                    let (v6, v7) = cvt_f16x2_to_f32x2(vv[3]);
                    o0 = o0 * al + pr * v0; o1 = o1 * al + pr * v1;
                    o2 = o2 * al + pr * v2; o3 = o3 * al + pr * v3;
                    o4 = o4 * al + pr * v4; o5 = o5 * al + pr * v5;
                    o6 = o6 * al + pr * v6; o7 = o7 * al + pr * v7;
                    l_i = l_i * al + pr;
                    m_i = nm;
                }
                t += 1;
            }
        }
        bar_sync();
        jb += 16;
    }

    if h_valid {
        let inv_l = v_sc256 / (if l_i > 0.0 { l_i } else { 1.0 });
        let gv = ldg_u4((gate_in.add((qi_u * hq + (warp as usize)) * 256) as *const u32).add(d_u32));
        let (g0, g1) = cvt_f16x2_to_f32x2(gv[0]);
        let (g2, g3) = cvt_f16x2_to_f32x2(gv[1]);
        let (g4, g5) = cvt_f16x2_to_f32x2(gv[2]);
        let (g6, g7) = cvt_f16x2_to_f32x2(gv[3]);
        let packed = [
            cvt_f32x2_to_f16x2(o0 * inv_l * fast_sigmoid(g0), o1 * inv_l * fast_sigmoid(g1)),
            cvt_f32x2_to_f16x2(o2 * inv_l * fast_sigmoid(g2), o3 * inv_l * fast_sigmoid(g3)),
            cvt_f32x2_to_f16x2(o4 * inv_l * fast_sigmoid(g4), o5 * inv_l * fast_sigmoid(g5)),
            cvt_f32x2_to_f16x2(o6 * inv_l * fast_sigmoid(g6), o7 * inv_l * fast_sigmoid(g7)),
        ];
        stg_u4((out.add((qi_u * hq + (warp as usize)) * 256) as *mut u32).add(d_u32), packed);
    }
}

/// Pure-Rust SM70 HMMA.884 FP8 E4M3 Causal FlashAttention (`BQ=16, BKV=32`, 2 Q-heads/CTA)!
/// TRUE `.shared` `LDS.128`/`STS.128` + ZERO LUT register-only FP8 dequant!
/// Grid: ((num_q + 15) / 16, (hq_local + 1) / 2, 1), Block: (256, 1, 1), smem: 39424 bytes.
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
    if qi0 >= num_q || h0 >= hq { return; }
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

    // SMEM layout (39424 B <= 48 KiB, zero LUT!):
    //   s_q[2][16][256] f16 = 16384 B @ 0
    //   s_kv[32][256]   f16 = 16384 B @ 16384
    //   s_s[2][16][32]  f32 =  4096 B @ 32768
    //   s_p[2][16][32]  f16 =  2048 B @ 36864
    //   s_m[2][16]      f32 =   128 B @ 38912
    //   s_l[2][16]      f32 =   128 B @ 39040
    //   s_alpha[2][16]  f32 =   128 B @ 39168
    //   s_pos[16]       i32 =    64 B @ 39296
    let sb = smem_base_u32();
    let s_q_all = sb;
    let s_kv = sb + 16384;
    let s_s_all = sb + 32768;
    let s_p_all = sb + 36864;
    let s_m_all = sb + 38912;
    let s_l_all = sb + 39040;
    let s_alpha_all = sb + 39168;
    let s_pos = sb + 39296;

    let seq = *q_to_seq.add(qi0 as usize) as usize;
    let bt_row = block_table.add(seq * mb);

    if tid < 16 {
        let qi = qi0 + (tid as i32);
        let p = if qi < num_q { *positions.add(qi as usize) } else { -1 };
        sts_u32(s_pos + tid * 4, p as u32);
    }
    if tid < 32 {
        sts_f32(s_m_all + tid * 4, -1.0e30);
        sts_f32(s_l_all + tid * 4, 0.0);
        sts_f32(s_alpha_all + tid * 4, 1.0);
    }

    // Load s_q[2][16][256] (4 u4 per thread)
    let mut iq = 0u32;
    while iq < 4 {
        let idx = tid + iq * 256;
        let sh = (idx >> 9) as usize;
        let rem = idx & 511;
        let r = (rem >> 5) as i32;
        let c8 = ((rem & 31) * 8) as usize;
        let qi = qi0 + r;
        let hh = h0 + sh;
        let qv = if qi < num_q && hh < hq {
            ldg_u4(q_in.add(((qi as usize) * hq + hh) * 256 + c8) as *const u32)
        } else {
            [0u32; 4]
        };
        sts_u4(s_q_all + idx * 16, qv);
        iq += 1;
    }
    bar_sync();

    let s_q = s_q_all + sub_h * 8192;
    let s_s = s_s_all + sub_h * 2048;
    let s_p = s_p_all + sub_h * 1024;
    let s_m = s_m_all + sub_h * 64;
    let s_l = s_l_all + sub_h * 64;
    let s_alpha = s_alpha_all + sub_h * 64;

    let mut max_p = -1i32;
    let mut qq = 0u32;
    while qq < 16 {
        let p = lds_u32(s_pos + qq * 4) as i32;
        if p > max_p { max_p = p; }
        qq += 1;
    }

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

    let mut kv_b = 0i32;
    while kv_b <= max_p {
        let mut i = 0u32;
        while i < 2 {
            let idx = tid + i * 256;
            let kr = idx >> 4;
            let kd = ((idx & 15) * 16) as usize;
            let kp = kv_b + (kr as i32);
            let dst = s_kv + kr * 512 + (idx & 15) * 32;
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

        // Q@K^T via LDS.128 (2 k_step=4 per load!)
        if hw < 2 && h < hq {
            let n0 = hw * 16;
            let a_rb = s_q + a_frag_row * 512;
            let b_rb = s_kv + (n0 + b_frag_row) * 512;
            let mut s_acc = [0.0f32; 8];
            let mut kk_b = 0u32;
            while kk_b < 512 {
                let av = lds_u4(a_rb + kk_b);
                let bv = lds_u4(b_rb + kk_b);
                s_acc = mma_m8n8k4_row_col_f32(av[0], av[1], bv[0], bv[1], s_acc);
                s_acc = mma_m8n8k4_row_col_f32(av[2], av[3], bv[2], bv[3], s_acc);
                kk_b += 16;
            }
            let r0 = qp_m + r_off; let r1 = r0 + 2;
            let c0 = n0 + qp_n + c_off;
            sts_f32(s_s + (r0 * 32 + c0) * 4, s_acc[0] * q_scale);
            sts_f32(s_s + (r0 * 32 + c0 + 1) * 4, s_acc[1] * q_scale);
            sts_f32(s_s + (r0 * 32 + c0 + 4) * 4, s_acc[4] * q_scale);
            sts_f32(s_s + (r0 * 32 + c0 + 5) * 4, s_acc[5] * q_scale);
            sts_f32(s_s + (r1 * 32 + c0) * 4, s_acc[2] * q_scale);
            sts_f32(s_s + (r1 * 32 + c0 + 1) * 4, s_acc[3] * q_scale);
            sts_f32(s_s + (r1 * 32 + c0 + 4) * 4, s_acc[6] * q_scale);
            sts_f32(s_s + (r1 * 32 + c0 + 5) * 4, s_acc[7] * q_scale);
        }
        bar_sync();

        if h < hq {
            let mut rr = 0u32;
            while rr < 4 {
                let row = hw * 4 + rr;
                let pos_r = lds_u32(s_pos + row * 4) as i32;
                let kp = kv_b + (lane as i32);
                let sc = if pos_r >= 0 && kp <= pos_r { lds_f32(s_s + (row * 32 + lane) * 4) } else { -1.0e30 };
                let row_max = warp_reduce_max(sc);
                let old_m = lds_f32(s_m + row * 4);
                let new_m = fmax_f32(old_m, row_max);
                let alpha = fast_exp(old_m - new_m);
                let pr = if pos_r >= 0 && kp <= pos_r { fast_exp(sc - new_m) } else { 0.0 };
                let l_sum = warp_reduce_sum(pr);
                sts_u16(s_p + (row * 32 + lane) * 2, cvt_f32_to_f16(pr));
                if lane == 0 {
                    sts_f32(s_m + row * 4, new_m);
                    sts_f32(s_l + row * 4, lds_f32(s_l + row * 4) * alpha + l_sum);
                    sts_f32(s_alpha + row * 4, alpha);
                }
                rr += 1;
            }
        }
        bar_sync();

        if h < hq {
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
            let dst = s_kv + kr * 512 + (idx & 15) * 32;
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
            let a_rb = s_p + a_frag_row * 64;
            let mut kk = 0u32;
            while kk < 32 {
                let ap = lds_u4(a_rb + kk * 2);
                let row0 = s_kv + (kk + t) * 512 + d0_b;
                let b00 = lds_u2(row0); let b01 = lds_u2(row0 + 32);
                let b02 = lds_u2(row0 + 64); let b03 = lds_u2(row0 + 96);
                o0 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b00[0], b00[1], o0);
                o1 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b01[0], b01[1], o1);
                o2 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b02[0], b02[1], o2);
                o3 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b03[0], b03[1], o3);
                let row1 = row0 + 4 * 512;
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
    if qi >= num_q { return; }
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

    let mut jb = 0i32;
    while jb < topk_width {
        // Load K[32, 256] and cache valid + physical offsets for V!
        let j0 = jb + (kv_t0 as i32);
        let kp0 = if j0 < topk_width { *idx_row.add(j0 as usize) } else { -1 };
        let valid0 = kp0 >= 0 && kp0 <= pos;
        let mut off0 = 0usize;
        if d16 == 0 { sts_u32(s_valid + kv_t0 * 4, if valid0 { 1 } else { 0 }); }
        if valid0 {
            let kpu = kp0 as usize;
            let bidx = kpu / bs;
            let boff = kpu - bidx * bs;
            let pblk = *bt_row.add(bidx) as usize;
            off0 = (pblk * bs + boff) * 256 + d_off;
            deq_fp8_16_sts(k_cache_fp8.add(off0), dst0);
        } else {
            sts_u4(dst0, [0u32; 4]);
            sts_u4(dst0 + 16, [0u32; 4]);
        }

        let j1 = jb + (kv_t1 as i32);
        let kp1 = if j1 < topk_width { *idx_row.add(j1 as usize) } else { -1 };
        let valid1 = kp1 >= 0 && kp1 <= pos;
        let mut off1 = 0usize;
        if d16 == 0 { sts_u32(s_valid + kv_t1 * 4, if valid1 { 1 } else { 0 }); }
        if valid1 {
            let kpu = kp1 as usize;
            let bidx = kpu / bs;
            let boff = kpu - bidx * bs;
            let pblk = *bt_row.add(bidx) as usize;
            off1 = (pblk * bs + boff) * 256 + d_off;
            deq_fp8_16_sts(k_cache_fp8.add(off1), dst1);
        } else {
            sts_u4(dst1, [0u32; 4]);
            sts_u4(dst1 + 16, [0u32; 4]);
        }
        bar_sync();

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
        bar_sync();

        // 3. Load V[32, 256] into s_kv using cached off0/off1 (zero div/mod/block_table!)
        if valid0 {
            deq_fp8_16_sts(v_cache_fp8.add(off0), dst0);
        } else {
            sts_u4(dst0, [0u32; 4]);
            sts_u4(dst0 + 16, [0u32; 4]);
        }
        if valid1 {
            deq_fp8_16_sts(v_cache_fp8.add(off1), dst1);
        } else {
            sts_u4(dst1, [0u32; 4]);
            sts_u4(dst1 + 16, [0u32; 4]);
        }
        bar_sync();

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
        bar_sync();
        jb += 32;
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
