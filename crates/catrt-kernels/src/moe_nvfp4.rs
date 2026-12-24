//! Pure-Rust SM70 NVFP4 MoE (E=256, top_k=8, I_local=256, H=2048) + Shared Expert + Fused TP2 P2P Push!
//! Zero-LUT branchless register E2M1 dequant + native Volta HFMA2 (`fma.rn.f16x2`) + ZERO stack spills!
use crate::sm70_intrinsics::*;

/// Register-only ZERO-LUT 32-element NVFP4 (prescaled x16384) x FP16 dot product using native Volta HFMA2.
/// Scales are fused directly into `deq_e2m1x8_prescaled_f16x2` (no LUT, no LDS bank conflicts, no FP32 scale mul).
#[inline(always)]
unsafe fn dot32_nvfp4_prescaled_f16(
    codes: [u32; 4],
    x_ptr: *const u32,
    scales_x16384: u32,
    acc: f32,
) -> f32 {
    let s0_h = scales_x16384 & 0xFFFF;
    let s0_h2 = s0_h | (s0_h << 16);
    let s1_h = scales_x16384 >> 16;
    let s1_h2 = s1_h | (s1_h << 16);

    let x0 = ldg_u4(x_ptr);
    let x1 = ldg_u4(x_ptr.add(4));
    let w0 = deq_e2m1x8_prescaled_f16x2(codes[0], s0_h2);
    let mut h0 = mul_rn_f16x2(w0[0], x0[0]);
    h0 = fma_rn_f16x2(w0[1], x0[1], h0);
    h0 = fma_rn_f16x2(w0[2], x0[2], h0);
    h0 = fma_rn_f16x2(w0[3], x0[3], h0);
    let w1 = deq_e2m1x8_prescaled_f16x2(codes[1], s0_h2);
    h0 = fma_rn_f16x2(w1[0], x1[0], h0);
    h0 = fma_rn_f16x2(w1[1], x1[1], h0);
    h0 = fma_rn_f16x2(w1[2], x1[2], h0);
    h0 = fma_rn_f16x2(w1[3], x1[3], h0);

    let x2 = ldg_u4(x_ptr.add(8));
    let x3 = ldg_u4(x_ptr.add(12));
    let w2 = deq_e2m1x8_prescaled_f16x2(codes[2], s1_h2);
    let mut h1 = mul_rn_f16x2(w2[0], x2[0]);
    h1 = fma_rn_f16x2(w2[1], x2[1], h1);
    h1 = fma_rn_f16x2(w2[2], x2[2], h1);
    h1 = fma_rn_f16x2(w2[3], x2[3], h1);
    let w3 = deq_e2m1x8_prescaled_f16x2(codes[3], s1_h2);
    h1 = fma_rn_f16x2(w3[0], x3[0], h1);
    h1 = fma_rn_f16x2(w3[1], x3[1], h1);
    h1 = fma_rn_f16x2(w3[2], x3[2], h1);
    h1 = fma_rn_f16x2(w3[3], x3[3], h1);

    let (a0, a1) = cvt_f16x2_to_f32x2(h0);
    let (b0, b1) = cvt_f16x2_to_f32x2(h1);
    acc + (a0 + a1) + (b0 + b1)
}

#[inline(always)]
unsafe fn dot8_prescaled_f16_sum(w: [u32; 4], x_ptr: *const u32) -> f32 {
    let x0 = ldg_u4(x_ptr);
    let mut h = mul_rn_f16x2(w[0], x0[0]);
    h = fma_rn_f16x2(w[1], x0[1], h);
    h = fma_rn_f16x2(w[2], x0[2], h);
    h = fma_rn_f16x2(w[3], x0[3], h);
    let (a0, a1) = cvt_f16x2_to_f32x2(h);
    a0 + a1
}

#[inline(always)]
unsafe fn dot16_prescaled_f16_sum(w0: [u32; 4], w1: [u32; 4], x_ptr: *const u32) -> f32 {
    let x0 = ldg_u4(x_ptr);
    let x1 = ldg_u4(x_ptr.add(4));
    let mut h = mul_rn_f16x2(w0[0], x0[0]);
    h = fma_rn_f16x2(w0[1], x0[1], h);
    h = fma_rn_f16x2(w0[2], x0[2], h);
    h = fma_rn_f16x2(w0[3], x0[3], h);
    h = fma_rn_f16x2(w1[0], x1[0], h);
    h = fma_rn_f16x2(w1[1], x1[1], h);
    h = fma_rn_f16x2(w1[2], x1[2], h);
    h = fma_rn_f16x2(w1[3], x1[3], h);
    let (a0, a1) = cvt_f16x2_to_f32x2(h);
    a0 + a1
}

/// Fused Softmax + TopK=8 + Renormalize for router logits `[M, 256]` FP16 -> `topk_ids [M, 8]` i32, `topk_weights [M, 8]` f32.
/// Grid: (M, 1, 1), Block: (256, 1, 1), smem: 2048 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_softmax_topk8_f16(
    logits: *const u16,
    topk_ids: *mut i32,
    topk_weights: *mut f32,
    m: i32,
) {
    let row = ctaid_x() as i32;
    let tid = tid_x() as usize;
    if row >= m {
        return;
    }
    let smem = dyn_smem_ptr() as *mut f32;
    let s_red = smem.add(256);
    let s_idx = smem.add(264) as *mut i32;

    let val = cvt_f16_to_f32(*logits.add((row as usize) * 256 + tid));
    let warp = tid >> 5;
    let lane = tid & 31;

    let wmax = warp_reduce_max(val);
    if lane == 0 {
        *s_red.add(warp) = wmax;
    }
    bar_sync();
    if warp == 0 {
        let v = if lane < 8 { *s_red.add(lane) } else { -1.0e30f32 };
        let gmax = warp_reduce_max(v);
        if lane == 0 {
            *s_red = gmax;
        }
    }
    bar_sync();
    let max_val = *s_red;
    bar_sync();

    let e = fast_exp(val - max_val);
    let wsum = warp_reduce_sum(e);
    if lane == 0 {
        *s_red.add(warp) = wsum;
    }
    bar_sync();
    if warp == 0 {
        let v = if lane < 8 { *s_red.add(lane) } else { 0.0f32 };
        let gsum = warp_reduce_sum(v);
        if lane == 0 {
            *s_red = 1.0f32 / gsum;
        }
    }
    bar_sync();
    let inv_sum = *s_red;
    let mut prob = e * inv_sum;
    bar_sync();

    let mut my_top_w = 0.0f32;
    let mut w_sum_top8 = 0.0f32;
    let mut k = 0usize;
    while k < 8 {
        let mut best_v = prob;
        let mut best_i = tid as i32;
        let mut off = 16u32;
        while off > 0 {
            let ov = shfl_bfly_f32(best_v, off);
            let oi = shfl_idx_u32(best_i as u32, (lane as u32) ^ off) as i32;
            if ov > best_v || (ov == best_v && oi < best_i) {
                best_v = ov;
                best_i = oi;
            }
            off >>= 1;
        }
        if lane == 0 {
            *s_red.add(warp) = best_v;
            *s_idx.add(warp) = best_i;
        }
        bar_sync();
        if warp == 0 {
            let mut bv = if lane < 8 { *s_red.add(lane) } else { -1.0f32 };
            let mut bi = if lane < 8 { *s_idx.add(lane) } else { i32::MAX };
            let mut o2 = 4u32;
            while o2 > 0 {
                let ov = shfl_bfly_f32(bv, o2);
                let oi = shfl_idx_u32(bi as u32, (lane as u32) ^ o2) as i32;
                if ov > bv || (ov == bv && oi < bi) {
                    bv = ov;
                    bi = oi;
                }
                o2 >>= 1;
            }
            if lane == 0 {
                *s_red = bv;
                *s_idx = bi;
                *topk_ids.add((row as usize) * 8 + k) = bi;
            }
        }
        bar_sync();
        let chosen_id = *s_idx;
        let chosen_v = *s_red;
        bar_sync();
        if tid == k {
            my_top_w = chosen_v;
        }
        w_sum_top8 += chosen_v;
        if (tid as i32) == chosen_id {
            prob = -1.0f32;
        }
        k += 1;
    }

    if tid < 8 {
        *topk_weights.add((row as usize) * 8 + tid) = my_top_w / w_sum_top8;
    }
}

/// Ultra-fast 1-CTA Parallel Softmax + TopK=8 + Renorm + Parallel Smem Route Compaction for M <= 8.
/// 1 warp per token (all M tokens in parallel, zero bar_sync during softmax/topk, register-held `my_top_w`
/// preventing Volta ITS race on `k=7`) + 256-thread parallel compact (only 3 bar_sync total).
/// Grid: (1, 1, 1), Block: (256, 1, 1), smem: 1024 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_softmax_topk8_plan_fast_m8(
    logits: *const u16,
    topk_ids: *mut i32,
    topk_weights: *mut f32,
    active_experts: *mut i32,
    active_counts: *mut i32,
    active_slots: *mut i32,
    num_active_out: *mut i32,
    m: i32,
) {
    let tid = tid_x() as usize;
    let warp = tid >> 5;  // 0..7 == token row
    let lane = tid & 31;  // 0..31 -> owns 8 experts: lane*8 .. +8
    let m_u = if m > 0 { m as usize } else { 0 };

    let smem = dyn_smem_ptr() as *mut i32;
    let s_topk = smem;          // [64] i32 (0..256B)
    let s_wsum = smem.add(64);  // [8] i32 (256..288B)
    let s_wpref = smem.add(72); // [8] i32 (288..320B)

    // Ultra-fast M=1 path: ZERO bar_sync(), ZERO Phase 2 (all 8 top experts are strictly distinct!)
    if m_u == 1 {
        if warp != 0 {
            return;
        }
        let lv = ldg_u4(logits.add(lane * 8) as *const u32);
        let (v0, v1) = cvt_f16x2_to_f32x2(lv[0]);
        let (v2, v3) = cvt_f16x2_to_f32x2(lv[1]);
        let (v4, v5) = cvt_f16x2_to_f32x2(lv[2]);
        let (v6, v7) = cvt_f16x2_to_f32x2(lv[3]);
        let mut lmax = v0;
        if v1 > lmax { lmax = v1; }
        if v2 > lmax { lmax = v2; }
        if v3 > lmax { lmax = v3; }
        if v4 > lmax { lmax = v4; }
        if v5 > lmax { lmax = v5; }
        if v6 > lmax { lmax = v6; }
        if v7 > lmax { lmax = v7; }
        let gmax = warp_reduce_max(lmax);

        let e0 = fast_exp(v0 - gmax); let e1 = fast_exp(v1 - gmax);
        let e2 = fast_exp(v2 - gmax); let e3 = fast_exp(v3 - gmax);
        let e4 = fast_exp(v4 - gmax); let e5 = fast_exp(v5 - gmax);
        let e6 = fast_exp(v6 - gmax); let e7 = fast_exp(v7 - gmax);
        let inv_sum = 1.0f32 / warp_reduce_sum(e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7);

        let (mut p0, mut p1, mut p2, mut p3) = (e0 * inv_sum, e1 * inv_sum, e2 * inv_sum, e3 * inv_sum);
        let (mut p4, mut p5, mut p6, mut p7) = (e4 * inv_sum, e5 * inv_sum, e6 * inv_sum, e7 * inv_sum);
        let base_e = (lane * 8) as i32;
        let mut my_top_w = 0.0f32;
        let mut w_sum = 0.0f32;
        let mut k = 0usize;
        while k < 8 {
            let mut bv = p0; let mut bi = base_e;
            if p1 > bv { bv = p1; bi = base_e + 1; }
            if p2 > bv { bv = p2; bi = base_e + 2; }
            if p3 > bv { bv = p3; bi = base_e + 3; }
            if p4 > bv { bv = p4; bi = base_e + 4; }
            if p5 > bv { bv = p5; bi = base_e + 5; }
            if p6 > bv { bv = p6; bi = base_e + 6; }
            if p7 > bv { bv = p7; bi = base_e + 7; }
            let mut off = 16u32;
            while off > 0 {
                let ov = shfl_bfly_f32(bv, off);
                let oi = shfl_idx_u32(bi as u32, (lane as u32) ^ off) as i32;
                if ov > bv || (ov == bv && oi < bi) {
                    bv = ov;
                    bi = oi;
                }
                off >>= 1;
            }
            if lane == 0 {
                *topk_ids.add(k) = bi;
                *active_experts.add(k) = bi;
                *active_counts.add(k) = 1;
                *active_slots.add(k * 8) = k as i32;
            }
            if lane == k {
                my_top_w = bv;
            }
            w_sum += bv;
            let li = bi - base_e;
            if li == 0 { p0 = -1.0f32; }
            else if li == 1 { p1 = -1.0f32; }
            else if li == 2 { p2 = -1.0f32; }
            else if li == 3 { p3 = -1.0f32; }
            else if li == 4 { p4 = -1.0f32; }
            else if li == 5 { p5 = -1.0f32; }
            else if li == 6 { p6 = -1.0f32; }
            else if li == 7 { p7 = -1.0f32; }
            k += 1;
        }
        if lane < 8 {
            let inv_w = 1.0f32 / w_sum;
            *topk_weights.add(lane) = my_top_w * inv_w;
        }
        if lane == 0 {
            *num_active_out = 8;
        }
        return;
    }

    // Phase 1: Parallel per-token softmax + TopK=8 (1 warp per token, zero bar_sync, ZERO local stack)
    if warp < m_u {
        let lv = ldg_u4(logits.add(warp * 256 + lane * 8) as *const u32);
        let (v0, v1) = cvt_f16x2_to_f32x2(lv[0]);
        let (v2, v3) = cvt_f16x2_to_f32x2(lv[1]);
        let (v4, v5) = cvt_f16x2_to_f32x2(lv[2]);
        let (v6, v7) = cvt_f16x2_to_f32x2(lv[3]);
        let mut lmax = v0;
        if v1 > lmax { lmax = v1; }
        if v2 > lmax { lmax = v2; }
        if v3 > lmax { lmax = v3; }
        if v4 > lmax { lmax = v4; }
        if v5 > lmax { lmax = v5; }
        if v6 > lmax { lmax = v6; }
        if v7 > lmax { lmax = v7; }
        let gmax = warp_reduce_max(lmax);

        let e0 = fast_exp(v0 - gmax); let e1 = fast_exp(v1 - gmax);
        let e2 = fast_exp(v2 - gmax); let e3 = fast_exp(v3 - gmax);
        let e4 = fast_exp(v4 - gmax); let e5 = fast_exp(v5 - gmax);
        let e6 = fast_exp(v6 - gmax); let e7 = fast_exp(v7 - gmax);
        let inv_sum = 1.0f32 / warp_reduce_sum(e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7);

        let (mut p0, mut p1, mut p2, mut p3) = (e0 * inv_sum, e1 * inv_sum, e2 * inv_sum, e3 * inv_sum);
        let (mut p4, mut p5, mut p6, mut p7) = (e4 * inv_sum, e5 * inv_sum, e6 * inv_sum, e7 * inv_sum);
        let base_e = (lane * 8) as i32;
        let mut my_top_w = 0.0f32;
        let mut w_sum = 0.0f32;
        let mut k = 0usize;
        while k < 8 {
            let mut bv = p0; let mut bi = base_e;
            if p1 > bv { bv = p1; bi = base_e + 1; }
            if p2 > bv { bv = p2; bi = base_e + 2; }
            if p3 > bv { bv = p3; bi = base_e + 3; }
            if p4 > bv { bv = p4; bi = base_e + 4; }
            if p5 > bv { bv = p5; bi = base_e + 5; }
            if p6 > bv { bv = p6; bi = base_e + 6; }
            if p7 > bv { bv = p7; bi = base_e + 7; }
            let mut off = 16u32;
            while off > 0 {
                let ov = shfl_bfly_f32(bv, off);
                let oi = shfl_idx_u32(bi as u32, (lane as u32) ^ off) as i32;
                if ov > bv || (ov == bv && oi < bi) {
                    bv = ov;
                    bi = oi;
                }
                off >>= 1;
            }
            if lane == 0 {
                *s_topk.add(warp * 8 + k) = bi;
                *topk_ids.add(warp * 8 + k) = bi;
            }
            if lane == k {
                my_top_w = bv;
            }
            w_sum += bv;
            let li = bi - base_e;
            if li == 0 { p0 = -1.0f32; }
            else if li == 1 { p1 = -1.0f32; }
            else if li == 2 { p2 = -1.0f32; }
            else if li == 3 { p3 = -1.0f32; }
            else if li == 4 { p4 = -1.0f32; }
            else if li == 5 { p5 = -1.0f32; }
            else if li == 6 { p6 = -1.0f32; }
            else if li == 7 { p7 = -1.0f32; }
            k += 1;
        }
        if lane < 8 {
            let inv_w = 1.0f32 / w_sum;
            *topk_weights.add(warp * 8 + lane) = my_top_w * inv_w;
        }
    }
    bar_sync();

    // Phase 2: All 256 threads scan s_topk[0..m*8] ONCE in parallel, packing matching slot indices into u64!
    let total = m_u * 8;
    let me = tid as i32;
    let mut cnt = 0i32;
    let mut packed_slots = 0u64;
    let mut idx = 0usize;
    while idx < total {
        if *s_topk.add(idx) == me {
            if cnt < 8 {
                packed_slots |= (idx as u64) << ((cnt as u32) * 8);
            }
            cnt += 1;
        }
        idx += 1;
    }

    let active = if cnt > 0 { 1i32 } else { 0i32 };
    let mut incl = active;
    let mut s = 1u32;
    while s < 32 {
        let up = shfl_up_i32(incl, s);
        if (lane as u32) >= s { incl += up; }
        s <<= 1;
    }
    if lane == 31 {
        *s_wsum.add(warp) = incl;
    }
    bar_sync();
    if warp == 0 {
        let mut v = if lane < 8 { *s_wsum.add(lane) } else { 0i32 };
        let mut s2 = 1u32;
        while s2 < 8 {
            let up = shfl_up_i32(v, s2);
            if (lane as u32) >= s2 { v += up; }
            s2 <<= 1;
        }
        if lane < 8 {
            *s_wpref.add(lane) = v;
        }
    }
    bar_sync();
    let total_active = *s_wpref.add(7);
    if active != 0 {
        let prev_w = if warp == 0 { 0i32 } else { *s_wpref.add(warp - 1) };
        let dst = (prev_w + incl - 1) as usize;
        *active_experts.add(dst) = me;
        *active_counts.add(dst) = cnt;
        let sb = active_slots.add(dst * 8);
        let n_wr = if cnt < 8 { cnt as usize } else { 8usize };
        let mut c2 = 0usize;
        while c2 < n_wr {
            *sb.add(c2) = ((packed_slots >> ((c2 as u32) * 8)) & 0xFF) as i32;
            c2 += 1;
        }
    }
    if tid == 0 {
        *num_active_out = total_active;
    }
}

/// Fused 256-CTA (no 513th straggler!) MoE Router + Shared Gate/Up SwiGLU + Shared Router Sigmoid for M <= 8.
/// Reuses `x` ONCE across all 3 rows (`router[r]`, `sh_g[r]`, `sh_u[r]`) per CTA! CTA 0 also computes `sh_r[0]`.
/// Grid: (256, 1, 1), Block: (128, 1, 1), smem: 384 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_router_shared_gu_v2_m8(
    x: *const u32,               // [M, 1024] u32 (= 2048 f16)
    router_sh_gu_w: *const u32,  // [776, 1024] u32
    logits_out: *mut u16,        // [M, 256] f16
    sh_inter_out: *mut u16,      // [M, 256] f16
    sh_sig_out: *mut f32,        // [M] f32
    m: i32,
) {
    let r = ctaid_x() as usize; // 0..255
    let tid = tid_x() as usize; // 0..127
    let warp = tid >> 5;        // 0..3
    let lane = tid & 31;
    let m_u = m as usize;
    let c0 = tid * 4;
    let c1 = c0 + 512;
    let smem = dyn_smem_ptr() as *mut f32; // [3, 8, 4] f32 = 384 B

    let wr_p = router_sh_gu_w.add(r * 1024);
    let wg_p = router_sh_gu_w.add((256 + r) * 1024);
    let wu_p = router_sh_gu_w.add((512 + r) * 1024);

    if m_u == 1 {
        let xv0 = ldg_u4(x.add(c0));
        let xv1 = ldg_u4(x.add(c1));
        let ar = dot16_u4_f16x2_f32(xv0, ldcs_u4(wr_p.add(c0)), xv1, ldcs_u4(wr_p.add(c1)), 0.0f32);
        let ag = dot16_u4_f16x2_f32(xv0, ldcs_u4(wg_p.add(c0)), xv1, ldcs_u4(wg_p.add(c1)), 0.0f32);
        let au = dot16_u4_f16x2_f32(xv0, ldcs_u4(wu_p.add(c0)), xv1, ldcs_u4(wu_p.add(c1)), 0.0f32);
        let sr = warp_reduce_sum(ar);
        let sg = warp_reduce_sum(ag);
        let su = warp_reduce_sum(au);
        if lane == 0 {
            *smem.add(warp) = sr;
            *smem.add(4 + warp) = sg;
            *smem.add(8 + warp) = su;
        }
        bar_sync();
        if tid == 0 {
            let vr = *smem + *smem.add(1) + *smem.add(2) + *smem.add(3);
            let vg = *smem.add(4) + *smem.add(5) + *smem.add(6) + *smem.add(7);
            let vu = *smem.add(8) + *smem.add(9) + *smem.add(10) + *smem.add(11);
            *logits_out.add(r) = cvt_f32_to_f16(vr);
            *sh_inter_out.add(r) = cvt_f32_to_f16(fast_silu(vg) * vu);
        }
        if r == 0 {
            let ws_p = router_sh_gu_w.add(768 * 1024);
            let ash = dot16_u4_f16x2_f32(xv0, ldcs_u4(ws_p.add(c0)), xv1, ldcs_u4(ws_p.add(c1)), 0.0f32);
            let ssh = warp_reduce_sum(ash);
            bar_sync();
            if lane == 0 { *smem.add(warp) = ssh; }
            bar_sync();
            if tid == 0 {
                let v = *smem + *smem.add(1) + *smem.add(2) + *smem.add(3);
                *sh_sig_out = fast_sigmoid(v);
            }
        }
        return;
    }

    let wr0 = ldcs_u4(wr_p.add(c0)); let wr1 = ldcs_u4(wr_p.add(c1));
    let wg0 = ldcs_u4(wg_p.add(c0)); let wg1 = ldcs_u4(wg_p.add(c1));
    let wu0 = ldcs_u4(wu_p.add(c0)); let wu1 = ldcs_u4(wu_p.add(c1));

    let (mut r0, mut r1, mut r2, mut r3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut r4, mut r5, mut r6, mut r7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut g0, mut g1, mut g2, mut g3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut g4, mut g5, mut g6, mut g7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut u0, mut u1, mut u2, mut u3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut u4, mut u5, mut u6, mut u7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    macro_rules! do_3 {
        ($i:expr, $ra:expr, $ga:expr, $ua:expr) => {
            if m_u > $i {
                let xv0 = ldg_u4(x.add($i * 1024 + c0));
                let xv1 = ldg_u4(x.add($i * 1024 + c1));
                $ra = dot16_u4_f16x2_f32(xv0, wr0, xv1, wr1, $ra);
                $ga = dot16_u4_f16x2_f32(xv0, wg0, xv1, wg1, $ga);
                $ua = dot16_u4_f16x2_f32(xv0, wu0, xv1, wu1, $ua);
            }
        };
    }
    do_3!(0, r0, g0, u0); do_3!(1, r1, g1, u1); do_3!(2, r2, g2, u2); do_3!(3, r3, g3, u3);
    do_3!(4, r4, g4, u4); do_3!(5, r5, g5, u5); do_3!(6, r6, g6, u6); do_3!(7, r7, g7, u7);

    macro_rules! wr3 {
        ($i:expr, $ra:expr, $ga:expr, $ua:expr) => {
            if m_u > $i {
                let sr = warp_reduce_sum($ra);
                let sg = warp_reduce_sum($ga);
                let su = warp_reduce_sum($ua);
                if lane == 0 {
                    *smem.add($i * 4 + warp) = sr;
                    *smem.add(32 + $i * 4 + warp) = sg;
                    *smem.add(64 + $i * 4 + warp) = su;
                }
            }
        };
    }
    wr3!(0, r0, g0, u0); wr3!(1, r1, g1, u1); wr3!(2, r2, g2, u2); wr3!(3, r3, g3, u3);
    wr3!(4, r4, g4, u4); wr3!(5, r5, g5, u5); wr3!(6, r6, g6, u6); wr3!(7, r7, g7, u7);
    bar_sync();

    if tid < m_u {
        let vr = *smem.add(tid * 4) + *smem.add(tid * 4 + 1) + *smem.add(tid * 4 + 2) + *smem.add(tid * 4 + 3);
        let vg = *smem.add(32 + tid * 4) + *smem.add(32 + tid * 4 + 1) + *smem.add(32 + tid * 4 + 2) + *smem.add(32 + tid * 4 + 3);
        let vu = *smem.add(64 + tid * 4) + *smem.add(64 + tid * 4 + 1) + *smem.add(64 + tid * 4 + 2) + *smem.add(64 + tid * 4 + 3);
        *logits_out.add(tid * 256 + r) = cvt_f32_to_f16(vr);
        *sh_inter_out.add(tid * 256 + r) = cvt_f32_to_f16(fast_silu(vg) * vu);
    }

    if r == 0 {
        let ws_p = router_sh_gu_w.add(768 * 1024);
        let ws0 = ldcs_u4(ws_p.add(c0));
        let ws1 = ldcs_u4(ws_p.add(c1));
        bar_sync();
        let mut ti = 0usize;
        while ti < m_u {
            let xv0 = ldg_u4(x.add(ti * 1024 + c0));
            let xv1 = ldg_u4(x.add(ti * 1024 + c1));
            let s = warp_reduce_sum(dot16_u4_f16x2_f32(xv0, ws0, xv1, ws1, 0.0f32));
            if lane == 0 { *smem.add(ti * 4 + warp) = s; }
            ti += 1;
        }
        bar_sync();
        if tid < m_u {
            let v = *smem.add(tid * 4) + *smem.add(tid * 4 + 1) + *smem.add(tid * 4 + 2) + *smem.add(tid * 4 + 3);
            *sh_sig_out.add(tid) = fast_sigmoid(v);
        }
    }
}

/// Zero-smem-loop 1-launch MoE Router + Shared Gate/Up SwiGLU + Shared Router Sigmoid for M <= 8.
/// `router_sh_gu_w`: `[776, 2048]` f16 (`0..256` router, `256..512` sh_g, `512..768` sh_u, `768` sh_r).
/// Grid: (513, 1, 1), Block: (128, 1, 1) (4 warps split K=2048 -> 2 unrolled `ldcs_u4`/thread), smem: 256 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_router_shared_gu_fast_m8(
    x: *const u32,               // [M, 1024] u32 (= 2048 f16)
    router_sh_gu_w: *const u32,  // [776, 1024] u32
    logits_out: *mut u16,        // [M, 256] f16
    sh_inter_out: *mut u16,      // [M, 256] f16
    sh_sig_out: *mut f32,        // [M] f32
    m: i32,
) {
    let bid = ctaid_x() as usize;
    let tid = tid_x() as usize;
    let warp = tid >> 5;  // 0..3
    let lane = tid & 31;
    let m_u = m as usize;
    let c0 = tid * 4;
    let c1 = c0 + 512;
    let smem = dyn_smem_ptr() as *mut f32; // up to [2, 8, 4] f32 = 256 B

    if bid < 256 || bid == 512 {
        let w_row = if bid < 256 { bid } else { 768 };
        let wp = router_sh_gu_w.add(w_row * 1024);
        let w0 = ldcs_u4(wp.add(c0));
        let w1 = ldcs_u4(wp.add(c1));
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        if m_u > 0 { a0 = dot8_u4_f32(ldg_u4(x.add(0 * 1024 + c0)), w0, a0); a0 = dot8_u4_f32(ldg_u4(x.add(0 * 1024 + c1)), w1, a0); }
        if m_u > 1 { a1 = dot8_u4_f32(ldg_u4(x.add(1 * 1024 + c0)), w0, a1); a1 = dot8_u4_f32(ldg_u4(x.add(1 * 1024 + c1)), w1, a1); }
        if m_u > 2 { a2 = dot8_u4_f32(ldg_u4(x.add(2 * 1024 + c0)), w0, a2); a2 = dot8_u4_f32(ldg_u4(x.add(2 * 1024 + c1)), w1, a2); }
        if m_u > 3 { a3 = dot8_u4_f32(ldg_u4(x.add(3 * 1024 + c0)), w0, a3); a3 = dot8_u4_f32(ldg_u4(x.add(3 * 1024 + c1)), w1, a3); }
        if m_u > 4 { a4 = dot8_u4_f32(ldg_u4(x.add(4 * 1024 + c0)), w0, a4); a4 = dot8_u4_f32(ldg_u4(x.add(4 * 1024 + c1)), w1, a4); }
        if m_u > 5 { a5 = dot8_u4_f32(ldg_u4(x.add(5 * 1024 + c0)), w0, a5); a5 = dot8_u4_f32(ldg_u4(x.add(5 * 1024 + c1)), w1, a5); }
        if m_u > 6 { a6 = dot8_u4_f32(ldg_u4(x.add(6 * 1024 + c0)), w0, a6); a6 = dot8_u4_f32(ldg_u4(x.add(6 * 1024 + c1)), w1, a6); }
        if m_u > 7 { a7 = dot8_u4_f32(ldg_u4(x.add(7 * 1024 + c0)), w0, a7); a7 = dot8_u4_f32(ldg_u4(x.add(7 * 1024 + c1)), w1, a7); }
        macro_rules! wr { ($i:expr, $a:expr) => { if m_u > $i { let s = warp_reduce_sum($a); if lane == 0 { *smem.add($i * 4 + warp) = s; } } }; }
        wr!(0, a0); wr!(1, a1); wr!(2, a2); wr!(3, a3); wr!(4, a4); wr!(5, a5); wr!(6, a6); wr!(7, a7);
        bar_sync();
        if tid < m_u {
            let v = *smem.add(tid * 4) + *smem.add(tid * 4 + 1) + *smem.add(tid * 4 + 2) + *smem.add(tid * 4 + 3);
            if bid < 256 {
                *logits_out.add(tid * 256 + bid) = cvt_f32_to_f16(v);
            } else {
                *sh_sig_out.add(tid) = fast_sigmoid(v);
            }
        }
    } else if bid < 512 {
        let r = bid - 256;
        let wg_p = router_sh_gu_w.add((256 + r) * 1024);
        let wu_p = router_sh_gu_w.add((512 + r) * 1024);
        let wg0 = ldcs_u4(wg_p.add(c0)); let wu0 = ldcs_u4(wu_p.add(c0));
        let wg1 = ldcs_u4(wg_p.add(c1)); let wu1 = ldcs_u4(wu_p.add(c1));
        let (mut g0, mut g1, mut g2, mut g3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut g4, mut g5, mut g6, mut g7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut u0, mut u1, mut u2, mut u3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut u4, mut u5, mut u6, mut u7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        macro_rules! do_gu {
            ($i:expr, $ga:expr, $ua:expr) => {
                if m_u > $i {
                    let xv0 = ldg_u4(x.add($i * 1024 + c0));
                    let xv1 = ldg_u4(x.add($i * 1024 + c1));
                    $ga = dot8_u4_f32(xv0, wg0, $ga); $ga = dot8_u4_f32(xv1, wg1, $ga);
                    $ua = dot8_u4_f32(xv0, wu0, $ua); $ua = dot8_u4_f32(xv1, wu1, $ua);
                }
            };
        }
        do_gu!(0, g0, u0); do_gu!(1, g1, u1); do_gu!(2, g2, u2); do_gu!(3, g3, u3);
        do_gu!(4, g4, u4); do_gu!(5, g5, u5); do_gu!(6, g6, u6); do_gu!(7, g7, u7);
        macro_rules! wr2 {
            ($i:expr, $ga:expr, $ua:expr) => {
                if m_u > $i {
                    let sg = warp_reduce_sum($ga);
                    let su = warp_reduce_sum($ua);
                    if lane == 0 {
                        *smem.add($i * 4 + warp) = sg;
                        *smem.add(32 + $i * 4 + warp) = su;
                    }
                }
            };
        }
        wr2!(0, g0, u0); wr2!(1, g1, u1); wr2!(2, g2, u2); wr2!(3, g3, u3);
        wr2!(4, g4, u4); wr2!(5, g5, u5); wr2!(6, g6, u6); wr2!(7, g7, u7);
        bar_sync();
        if tid < m_u {
            let g = *smem.add(tid * 4) + *smem.add(tid * 4 + 1) + *smem.add(tid * 4 + 2) + *smem.add(tid * 4 + 3);
            let u = *smem.add(32 + tid * 4) + *smem.add(32 + tid * 4 + 1) + *smem.add(32 + tid * 4 + 2) + *smem.add(32 + tid * 4 + 3);
            *sh_inter_out.add(tid * 256 + r) = cvt_f32_to_f16(fast_silu(g) * u);
        }
    }
}

/// Optimized Pure-Rust SM70 NVFP4 QPN2 W13 + SwiGLU for M <= 8.
/// Low-register (<= 64 regs, high occupancy) prescaled 4-byte E2M1 decode reused across 4-token batches.
/// Grid: (I_local / 16 = 16, M * 8, 1), Block: (128, 1, 1), smem: 3072 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w13_swiglu_v2_m8(
    x: *const u32,
    gate_codes: *const u32,
    gate_scales: *const u32,
    up_codes: *const u32,
    up_scales: *const u32,
    active_experts: *const i32,
    active_counts: *const i32,
    active_slots: *const i32,
    num_active: *const i32,
    inter_out: *mut u16,
    i_local: i32,
) {
    let slot_idx = ctaid_y() as i32;
    if slot_idx >= *num_active {
        return;
    }
    let n_blk = ctaid_x() as usize;
    let tid = tid_x() as usize;
    let hw = tid >> 4;
    let r = tid & 15;

    let s_red = dyn_smem_ptr() as *mut f32;

    let expert = *active_experts.add(slot_idx as usize) as usize;
    let cnt = *active_counts.add(slot_idx as usize) as usize;

    let nb_total = (i_local as usize) >> 4;
    let tile_idx = expert * nb_total + n_blk;
    let gc_base = gate_codes.add(tile_idx * 64 * 64);
    let gs_base = gate_scales.add(tile_idx * 64 * 16);
    let uc_base = up_codes.add(tile_idx * 64 * 64);
    let us_base = up_scales.add(tile_idx * 64 * 16);

    if cnt == 1 {
        let enc = *active_slots.add((slot_idx as usize) * 8) as usize;
        let x_tok = x.add((enc >> 3) * 1024);
        let mut g_acc = 0.0f32;
        let mut u_acc = 0.0f32;
        let mut kb = hw;
        while kb < 64 {
            let gc = ldcs_u4(gc_base.add(kb * 64 + r * 4));
            let gsw = *gs_base.add(kb * 16 + r);
            let uc = ldcs_u4(uc_base.add(kb * 64 + r * 4));
            let usw = *us_base.add(kb * 16 + r);
            let xp = x_tok.add(kb * 16);
            let x0 = ldg_u4(xp);
            let x1 = ldg_u4(xp.add(4));
            let x2 = ldg_u4(xp.add(8));
            let x3 = ldg_u4(xp.add(12));
            let gs0_h = gsw & 0xFFFF; let gs0_h2 = gs0_h | (gs0_h << 16);
            let gs1_h = gsw >> 16;    let gs1_h2 = gs1_h | (gs1_h << 16);
            let us0_h = usw & 0xFFFF; let us0_h2 = us0_h | (us0_h << 16);
            let us1_h = usw >> 16;    let us1_h2 = us1_h | (us1_h << 16);
            let gw0 = deq_e2m1x8_prescaled_f16x2(gc[0], gs0_h2);
            let mut gh0 = mul_rn_f16x2(gw0[0], x0[0]);
            gh0 = fma_rn_f16x2(gw0[1], x0[1], gh0);
            gh0 = fma_rn_f16x2(gw0[2], x0[2], gh0);
            gh0 = fma_rn_f16x2(gw0[3], x0[3], gh0);
            let gw1 = deq_e2m1x8_prescaled_f16x2(gc[1], gs0_h2);
            gh0 = fma_rn_f16x2(gw1[0], x1[0], gh0);
            gh0 = fma_rn_f16x2(gw1[1], x1[1], gh0);
            gh0 = fma_rn_f16x2(gw1[2], x1[2], gh0);
            gh0 = fma_rn_f16x2(gw1[3], x1[3], gh0);
            let gw2 = deq_e2m1x8_prescaled_f16x2(gc[2], gs1_h2);
            let mut gh1 = mul_rn_f16x2(gw2[0], x2[0]);
            gh1 = fma_rn_f16x2(gw2[1], x2[1], gh1);
            gh1 = fma_rn_f16x2(gw2[2], x2[2], gh1);
            gh1 = fma_rn_f16x2(gw2[3], x2[3], gh1);
            let gw3 = deq_e2m1x8_prescaled_f16x2(gc[3], gs1_h2);
            gh1 = fma_rn_f16x2(gw3[0], x3[0], gh1);
            gh1 = fma_rn_f16x2(gw3[1], x3[1], gh1);
            gh1 = fma_rn_f16x2(gw3[2], x3[2], gh1);
            gh1 = fma_rn_f16x2(gw3[3], x3[3], gh1);
            let (ga0, ga1) = cvt_f16x2_to_f32x2(gh0);
            let (gb0, gb1) = cvt_f16x2_to_f32x2(gh1);
            g_acc += (ga0 + ga1) + (gb0 + gb1);
            let uw0 = deq_e2m1x8_prescaled_f16x2(uc[0], us0_h2);
            let mut uh0 = mul_rn_f16x2(uw0[0], x0[0]);
            uh0 = fma_rn_f16x2(uw0[1], x0[1], uh0);
            uh0 = fma_rn_f16x2(uw0[2], x0[2], uh0);
            uh0 = fma_rn_f16x2(uw0[3], x0[3], uh0);
            let uw1 = deq_e2m1x8_prescaled_f16x2(uc[1], us0_h2);
            uh0 = fma_rn_f16x2(uw1[0], x1[0], uh0);
            uh0 = fma_rn_f16x2(uw1[1], x1[1], uh0);
            uh0 = fma_rn_f16x2(uw1[2], x1[2], uh0);
            uh0 = fma_rn_f16x2(uw1[3], x1[3], uh0);
            let uw2 = deq_e2m1x8_prescaled_f16x2(uc[2], us1_h2);
            let mut uh1 = mul_rn_f16x2(uw2[0], x2[0]);
            uh1 = fma_rn_f16x2(uw2[1], x2[1], uh1);
            uh1 = fma_rn_f16x2(uw2[2], x2[2], uh1);
            uh1 = fma_rn_f16x2(uw2[3], x2[3], uh1);
            let uw3 = deq_e2m1x8_prescaled_f16x2(uc[3], us1_h2);
            uh1 = fma_rn_f16x2(uw3[0], x3[0], uh1);
            uh1 = fma_rn_f16x2(uw3[1], x3[1], uh1);
            uh1 = fma_rn_f16x2(uw3[2], x3[2], uh1);
            uh1 = fma_rn_f16x2(uw3[3], x3[3], uh1);
            let (ua0, ua1) = cvt_f16x2_to_f32x2(uh0);
            let (ub0, ub1) = cvt_f16x2_to_f32x2(uh1);
            u_acc += (ua0 + ua1) + (ub0 + ub1);
            kb += 8;
        }
        *s_red.add(hw * 16 + r) = g_acc;
        *s_red.add(128 + hw * 16 + r) = u_acc;
        bar_sync();
        if hw == 0 {
            let (mut gs, mut us) = (0.0f32, 0.0f32);
            let mut w = 0usize;
            while w < 8 { gs += *s_red.add(w * 16 + r); us += *s_red.add(128 + w * 16 + r); w += 1; }
            *inter_out.add(enc * (i_local as usize) + n_blk * 16 + r) = cvt_f32_to_f16(fast_silu(gs) * us);
        }
    } else {
        let mut t0 = 0usize;
        while t0 < cnt {
            let has1 = (t0 + 1) < cnt;
            let has2 = (t0 + 2) < cnt;
            let has3 = (t0 + 3) < cnt;
            let e0 = *active_slots.add((slot_idx as usize) * 8 + t0) as usize;
            let e1 = if has1 { *active_slots.add((slot_idx as usize) * 8 + t0 + 1) as usize } else { e0 };
            let e2 = if has2 { *active_slots.add((slot_idx as usize) * 8 + t0 + 2) as usize } else { e0 };
            let e3 = if has3 { *active_slots.add((slot_idx as usize) * 8 + t0 + 3) as usize } else { e0 };
            let x0 = x.add((e0 >> 3) * 1024);
            let x1 = x.add((e1 >> 3) * 1024);
            let x2 = x.add((e2 >> 3) * 1024);
            let x3 = x.add((e3 >> 3) * 1024);
            let (mut g0, mut g1, mut g2, mut g3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let (mut u0, mut u1, mut u2, mut u3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

            let mut kb = hw;
            while kb < 64 {
                let k_off = kb * 16;
                let gc = ldcs_u4(gc_base.add(kb * 64 + r * 4));
                let gsw = *gs_base.add(kb * 16 + r);
                let gs0_h = gsw & 0xFFFF; let gs0_h2 = gs0_h | (gs0_h << 16);
                let gs1_h = gsw >> 16;    let gs1_h2 = gs1_h | (gs1_h << 16);
                macro_rules! acc_4tok {
                    ($c:expr, $sh2:expr, $off:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
                        let w = deq_e2m1x8_prescaled_f16x2($c, $sh2);
                        $a0 += dot8_prescaled_f16_sum(w, x0.add($off));
                        if has1 { $a1 += dot8_prescaled_f16_sum(w, x1.add($off)); }
                        if has2 { $a2 += dot8_prescaled_f16_sum(w, x2.add($off)); }
                        if has3 { $a3 += dot8_prescaled_f16_sum(w, x3.add($off)); }
                    }};
                }
                acc_4tok!(gc[0], gs0_h2, k_off,      g0, g1, g2, g3);
                acc_4tok!(gc[1], gs0_h2, k_off + 4,  g0, g1, g2, g3);
                acc_4tok!(gc[2], gs1_h2, k_off + 8,  g0, g1, g2, g3);
                acc_4tok!(gc[3], gs1_h2, k_off + 12, g0, g1, g2, g3);

                let uc = ldcs_u4(uc_base.add(kb * 64 + r * 4));
                let usw = *us_base.add(kb * 16 + r);
                let us0_h = usw & 0xFFFF; let us0_h2 = us0_h | (us0_h << 16);
                let us1_h = usw >> 16;    let us1_h2 = us1_h | (us1_h << 16);
                acc_4tok!(uc[0], us0_h2, k_off,      u0, u1, u2, u3);
                acc_4tok!(uc[1], us0_h2, k_off + 4,  u0, u1, u2, u3);
                acc_4tok!(uc[2], us1_h2, k_off + 8,  u0, u1, u2, u3);
                acc_4tok!(uc[3], us1_h2, k_off + 12, u0, u1, u2, u3);
                kb += 8;
            }

            *s_red.add(hw * 16 + r) = g0;
            *s_red.add(128 + hw * 16 + r) = u0;
            *s_red.add(256 + hw * 16 + r) = g1;
            *s_red.add(384 + hw * 16 + r) = u1;
            bar_sync();
            if hw == 0 {
                let (mut gs0, mut us0, mut gs1, mut us1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut w = 0usize;
                while w < 8 {
                    gs0 += *s_red.add(w * 16 + r); us0 += *s_red.add(128 + w * 16 + r);
                    gs1 += *s_red.add(256 + w * 16 + r); us1 += *s_red.add(384 + w * 16 + r);
                    w += 1;
                }
                *inter_out.add(e0 * (i_local as usize) + n_blk * 16 + r) = cvt_f32_to_f16(fast_silu(gs0) * us0);
                if has1 {
                    *inter_out.add(e1 * (i_local as usize) + n_blk * 16 + r) = cvt_f32_to_f16(fast_silu(gs1) * us1);
                }
            }
            if has2 {
                bar_sync();
                *s_red.add(hw * 16 + r) = g2;
                *s_red.add(128 + hw * 16 + r) = u2;
                *s_red.add(256 + hw * 16 + r) = g3;
                *s_red.add(384 + hw * 16 + r) = u3;
                bar_sync();
                if hw == 0 {
                    let (mut gs2, mut us2, mut gs3, mut us3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    let mut w = 0usize;
                    while w < 8 {
                        gs2 += *s_red.add(w * 16 + r); us2 += *s_red.add(128 + w * 16 + r);
                        gs3 += *s_red.add(256 + w * 16 + r); us3 += *s_red.add(384 + w * 16 + r);
                        w += 1;
                    }
                    *inter_out.add(e2 * (i_local as usize) + n_blk * 16 + r) = cvt_f32_to_f16(fast_silu(gs2) * us2);
                    if has3 {
                        *inter_out.add(e3 * (i_local as usize) + n_blk * 16 + r) = cvt_f32_to_f16(fast_silu(gs3) * us3);
                    }
                }
            }
            if t0 + 4 < cnt { bar_sync(); }
            t0 += 4;
        }
    }
}

/// Low-register (<= 72 regs -> 2x SM occupancy!) Pure-Rust SM70 NVFP4 QPN2 W13 + SwiGLU for M <= 8.
/// Splits 32-elem K-step into two 16-elem halves (halves live `x` regs) & uses 2-tok batches in `cnt > 1`.
/// Grid: (I_local / 16 = 16, M * 8, 1), Block: (128, 1, 1), smem: 2048 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w13_swiglu_v3_m8(
    x: *const u32,
    gate_codes: *const u32,
    gate_scales: *const u32,
    up_codes: *const u32,
    up_scales: *const u32,
    active_experts: *const i32,
    active_counts: *const i32,
    active_slots: *const i32,
    num_active: *const i32,
    inter_out: *mut u16,
    i_local: i32,
) {
    let slot_idx = ctaid_y() as i32;
    if slot_idx >= *num_active {
        return;
    }
    let n_blk = ctaid_x() as usize;
    let tid = tid_x() as usize;
    let hw = tid >> 4;
    let r = tid & 15;

    let s_red = dyn_smem_ptr() as *mut f32;

    let expert = *active_experts.add(slot_idx as usize) as usize;
    let cnt = *active_counts.add(slot_idx as usize) as usize;

    let nb_total = (i_local as usize) >> 4;
    let tile_idx = expert * nb_total + n_blk;
    let gc_base = gate_codes.add(tile_idx * 64 * 64);
    let gs_base = gate_scales.add(tile_idx * 64 * 16);
    let uc_base = up_codes.add(tile_idx * 64 * 64);
    let us_base = up_scales.add(tile_idx * 64 * 16);

    if cnt == 1 {
        let enc = *active_slots.add((slot_idx as usize) * 8) as usize;
        let x_tok = x.add((enc >> 3) * 1024);
        let mut g_acc = 0.0f32;
        let mut u_acc = 0.0f32;
        let mut kb = hw;
        while kb < 64 {
            let gc = ldcs_u4(gc_base.add(kb * 64 + r * 4));
            let gsw = *gs_base.add(kb * 16 + r);
            let uc = ldcs_u4(uc_base.add(kb * 64 + r * 4));
            let usw = *us_base.add(kb * 16 + r);
            let xp = x_tok.add(kb * 16);
            // Half 0 (16 elems): reuse x0, x1 across gate & up -> only 8 live x regs!
            {
                let x0 = ldg_u4(xp);
                let x1 = ldg_u4(xp.add(4));
                let gs0_h = gsw & 0xFFFF; let gs0_h2 = gs0_h | (gs0_h << 16);
                let gw0 = deq_e2m1x8_prescaled_f16x2(gc[0], gs0_h2);
                let mut gh0 = mul_rn_f16x2(gw0[0], x0[0]);
                gh0 = fma_rn_f16x2(gw0[1], x0[1], gh0);
                gh0 = fma_rn_f16x2(gw0[2], x0[2], gh0);
                gh0 = fma_rn_f16x2(gw0[3], x0[3], gh0);
                let gw1 = deq_e2m1x8_prescaled_f16x2(gc[1], gs0_h2);
                gh0 = fma_rn_f16x2(gw1[0], x1[0], gh0);
                gh0 = fma_rn_f16x2(gw1[1], x1[1], gh0);
                gh0 = fma_rn_f16x2(gw1[2], x1[2], gh0);
                gh0 = fma_rn_f16x2(gw1[3], x1[3], gh0);
                let (ga0, ga1) = cvt_f16x2_to_f32x2(gh0);
                g_acc += ga0 + ga1;

                let us0_h = usw & 0xFFFF; let us0_h2 = us0_h | (us0_h << 16);
                let uw0 = deq_e2m1x8_prescaled_f16x2(uc[0], us0_h2);
                let mut uh0 = mul_rn_f16x2(uw0[0], x0[0]);
                uh0 = fma_rn_f16x2(uw0[1], x0[1], uh0);
                uh0 = fma_rn_f16x2(uw0[2], x0[2], uh0);
                uh0 = fma_rn_f16x2(uw0[3], x0[3], uh0);
                let uw1 = deq_e2m1x8_prescaled_f16x2(uc[1], us0_h2);
                uh0 = fma_rn_f16x2(uw1[0], x1[0], uh0);
                uh0 = fma_rn_f16x2(uw1[1], x1[1], uh0);
                uh0 = fma_rn_f16x2(uw1[2], x1[2], uh0);
                uh0 = fma_rn_f16x2(uw1[3], x1[3], uh0);
                let (ua0, ua1) = cvt_f16x2_to_f32x2(uh0);
                u_acc += ua0 + ua1;
            }
            // Half 1 (16 elems): reuse x2, x3 across gate & up!
            {
                let x2 = ldg_u4(xp.add(8));
                let x3 = ldg_u4(xp.add(12));
                let gs1_h = gsw >> 16; let gs1_h2 = gs1_h | (gs1_h << 16);
                let gw2 = deq_e2m1x8_prescaled_f16x2(gc[2], gs1_h2);
                let mut gh1 = mul_rn_f16x2(gw2[0], x2[0]);
                gh1 = fma_rn_f16x2(gw2[1], x2[1], gh1);
                gh1 = fma_rn_f16x2(gw2[2], x2[2], gh1);
                gh1 = fma_rn_f16x2(gw2[3], x2[3], gh1);
                let gw3 = deq_e2m1x8_prescaled_f16x2(gc[3], gs1_h2);
                gh1 = fma_rn_f16x2(gw3[0], x3[0], gh1);
                gh1 = fma_rn_f16x2(gw3[1], x3[1], gh1);
                gh1 = fma_rn_f16x2(gw3[2], x3[2], gh1);
                gh1 = fma_rn_f16x2(gw3[3], x3[3], gh1);
                let (gb0, gb1) = cvt_f16x2_to_f32x2(gh1);
                g_acc += gb0 + gb1;

                let us1_h = usw >> 16; let us1_h2 = us1_h | (us1_h << 16);
                let uw2 = deq_e2m1x8_prescaled_f16x2(uc[2], us1_h2);
                let mut uh1 = mul_rn_f16x2(uw2[0], x2[0]);
                uh1 = fma_rn_f16x2(uw2[1], x2[1], uh1);
                uh1 = fma_rn_f16x2(uw2[2], x2[2], uh1);
                uh1 = fma_rn_f16x2(uw2[3], x2[3], uh1);
                let uw3 = deq_e2m1x8_prescaled_f16x2(uc[3], us1_h2);
                uh1 = fma_rn_f16x2(uw3[0], x3[0], uh1);
                uh1 = fma_rn_f16x2(uw3[1], x3[1], uh1);
                uh1 = fma_rn_f16x2(uw3[2], x3[2], uh1);
                uh1 = fma_rn_f16x2(uw3[3], x3[3], uh1);
                let (ub0, ub1) = cvt_f16x2_to_f32x2(uh1);
                u_acc += ub0 + ub1;
            }
            kb += 8;
        }
        *s_red.add(hw * 16 + r) = g_acc;
        *s_red.add(128 + hw * 16 + r) = u_acc;
        bar_sync();
        if hw == 0 {
            let (mut gs, mut us) = (0.0f32, 0.0f32);
            let mut w = 0usize;
            while w < 8 { gs += *s_red.add(w * 16 + r); us += *s_red.add(128 + w * 16 + r); w += 1; }
            *inter_out.add(enc * (i_local as usize) + n_blk * 16 + r) = cvt_f32_to_f16(fast_silu(gs) * us);
        }
    } else {
        let mut t0 = 0usize;
        while t0 < cnt {
            let has1 = (t0 + 1) < cnt;
            let e0 = *active_slots.add((slot_idx as usize) * 8 + t0) as usize;
            let e1 = if has1 { *active_slots.add((slot_idx as usize) * 8 + t0 + 1) as usize } else { e0 };
            let x0 = x.add((e0 >> 3) * 1024);
            let x1 = x.add((e1 >> 3) * 1024);
            let (mut g0, mut g1, mut u0, mut u1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

            let mut kb = hw;
            while kb < 64 {
                let k_off = kb * 16;
                let gc = ldcs_u4(gc_base.add(kb * 64 + r * 4));
                let gsw = *gs_base.add(kb * 16 + r);
                let gs0_h = gsw & 0xFFFF; let gs0_h2 = gs0_h | (gs0_h << 16);
                let gs1_h = gsw >> 16;    let gs1_h2 = gs1_h | (gs1_h << 16);
                macro_rules! acc_2tok {
                    ($c:expr, $sh2:expr, $off:expr, $a0:expr, $a1:expr) => {{
                        let w = deq_e2m1x8_prescaled_f16x2($c, $sh2);
                        $a0 += dot8_prescaled_f16_sum(w, x0.add($off));
                        if has1 { $a1 += dot8_prescaled_f16_sum(w, x1.add($off)); }
                    }};
                }
                acc_2tok!(gc[0], gs0_h2, k_off,      g0, g1);
                acc_2tok!(gc[1], gs0_h2, k_off + 4,  g0, g1);
                acc_2tok!(gc[2], gs1_h2, k_off + 8,  g0, g1);
                acc_2tok!(gc[3], gs1_h2, k_off + 12, g0, g1);

                let uc = ldcs_u4(uc_base.add(kb * 64 + r * 4));
                let usw = *us_base.add(kb * 16 + r);
                let us0_h = usw & 0xFFFF; let us0_h2 = us0_h | (us0_h << 16);
                let us1_h = usw >> 16;    let us1_h2 = us1_h | (us1_h << 16);
                acc_2tok!(uc[0], us0_h2, k_off,      u0, u1);
                acc_2tok!(uc[1], us0_h2, k_off + 4,  u0, u1);
                acc_2tok!(uc[2], us1_h2, k_off + 8,  u0, u1);
                acc_2tok!(uc[3], us1_h2, k_off + 12, u0, u1);
                kb += 8;
            }

            *s_red.add(hw * 16 + r) = g0;
            *s_red.add(128 + hw * 16 + r) = u0;
            *s_red.add(256 + hw * 16 + r) = g1;
            *s_red.add(384 + hw * 16 + r) = u1;
            bar_sync();
            if hw == 0 {
                let (mut gs0, mut us0, mut gs1, mut us1) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut w = 0usize;
                while w < 8 {
                    gs0 += *s_red.add(w * 16 + r); us0 += *s_red.add(128 + w * 16 + r);
                    gs1 += *s_red.add(256 + w * 16 + r); us1 += *s_red.add(384 + w * 16 + r);
                    w += 1;
                }
                *inter_out.add(e0 * (i_local as usize) + n_blk * 16 + r) = cvt_f32_to_f16(fast_silu(gs0) * us0);
                if has1 {
                    *inter_out.add(e1 * (i_local as usize) + n_blk * 16 + r) = cvt_f32_to_f16(fast_silu(gs1) * us1);
                }
            }
            if t0 + 2 < cnt { bar_sync(); }
            t0 += 2;
        }
    }
}

/// Expert-grouped single-launch NVFP4 W2 + SINGLE-READ Shared Expert + P2P push (`M <= 8`).
/// Bank-conflict-free `s_red[8, 144]` f32 (`144 % 32 == 16`) eliminates 2-way half-warp conflicts.
/// Grid: (H / 16 = 128, n_routed_ctas + 1, 1), Block: (128, 1, 1), smem: 5124 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_nvfp4_w2_shared_grouped_p2p_m8(
    inter_in: *const u32,
    down_codes: *const u32,
    down_scales: *const u32,
    active_experts: *const i32,
    active_counts: *const i32,
    active_slots: *const i32,
    num_active: *const i32,
    topk_weights: *const f32,
    sh_inter: *const u32,
    w_sh_down_packed: *const u32,
    sh_sig: *const f32,
    g_y: *mut u16,
    g_sh: *mut u16,
    g_done: *mut u32,
    local_out: *mut u16,
    peer_out: *mut u16,
    m: i32,
    h_dim: i32,
    i_local: i32,
    n_routed_ctas: i32,
) {
    const RED_STRIDE: usize = 144; // 128 + 16 -> 0 bank conflicts across full 32-lane warps
    let h_blk = ctaid_x() as usize;
    let by = ctaid_y() as usize;
    let n_r = n_routed_ctas as usize;
    let tid = tid_x() as usize;
    let hw = tid >> 4;
    let r = tid & 15;
    let m_u = m as usize;
    let h_u = h_dim as usize;
    let il_u2 = (i_local as usize) >> 1;

    let smem = dyn_smem_ptr();
    let s_red = smem as *mut f32;            // [8, 144] f32 = 4608 B
    let s_last = smem.add(4608) as *mut i32; // 4 B (4612 <= 5124 B)

    if by == 0 {
        let sw_base = w_sh_down_packed.add((h_blk * 8 + hw) * 256);
        let sw0 = ldcs_u4(sw_base.add(0 * 64 + r * 4));
        let sw1 = ldcs_u4(sw_base.add(1 * 64 + r * 4));
        let sw2 = ldcs_u4(sw_base.add(2 * 64 + r * 4));
        let sw3 = ldcs_u4(sw_base.add(3 * 64 + r * 4));

        macro_rules! sh_tok {
            ($t:expr) => {
                if m_u > $t {
                    let sx = sh_inter.add($t * 128 + hw * 16);
                    let mut acc = dot16_u4_f16x2_f32(ldg_u4(sx.add(0)), sw0, ldg_u4(sx.add(4)), sw1, 0.0f32);
                    acc = dot16_u4_f16x2_f32(ldg_u4(sx.add(8)), sw2, ldg_u4(sx.add(12)), sw3, acc);
                    *s_red.add($t * RED_STRIDE + hw * 16 + r) = acc;
                }
            };
        }
        sh_tok!(0); sh_tok!(1); sh_tok!(2); sh_tok!(3);
        sh_tok!(4); sh_tok!(5); sh_tok!(6); sh_tok!(7);
        bar_sync();

        let tok = hw;
        if tok < m_u {
            let base = tok * RED_STRIDE + r;
            let tot = *s_red.add(base) + *s_red.add(base + 16) + *s_red.add(base + 32) + *s_red.add(base + 48)
                    + *s_red.add(base + 64) + *s_red.add(base + 80) + *s_red.add(base + 96) + *s_red.add(base + 112);
            let sig = *sh_sig.add(tok);
            stcg_u16(g_sh.add((h_blk * 8 + tok) * 16 + r), cvt_f32_to_f16(tot * sig));
        }
    } else {
        let n_act = *num_active as usize;
        let nb_h = h_u >> 4;
        let mut grp = by - 1;
        while grp < n_act {
            let expert = *active_experts.add(grp) as usize;
            let cnt = *active_counts.add(grp) as usize;
            let tile_idx = expert * nb_h + h_blk;
            let dc_base = down_codes.add(tile_idx * 8 * 64);
            let ds_base = down_scales.add(tile_idx * 8 * 16);

            let dc = ldcs_u4(dc_base.add(hw * 64 + r * 4));
            let dsw = *ds_base.add(hw * 16 + r);

            if cnt == 1 {
                let enc = *active_slots.add(grp * 8) as usize;
                let x_slot = inter_in.add(enc * il_u2);
                let acc = dot32_nvfp4_prescaled_f16(dc, x_slot.add(hw * 16), dsw, 0.0f32);
                *s_red.add(hw * 16 + r) = acc;
                bar_sync();
                if hw == 0 {
                    let tot = *s_red.add(r) + *s_red.add(16 + r) + *s_red.add(32 + r) + *s_red.add(48 + r)
                            + *s_red.add(64 + r) + *s_red.add(80 + r) + *s_red.add(96 + r) + *s_red.add(112 + r);
                    stcg_u16(g_y.add((h_blk * 64 + enc) * 16 + r), cvt_f32_to_f16(tot));
                }
                if grp + n_r < n_act { bar_sync(); }
            } else {
                let ds0_h = dsw & 0xFFFF;
                let ds0_h2 = ds0_h | (ds0_h << 16);
                let ds1_h = dsw >> 16;
                let ds1_h2 = ds1_h | (ds1_h << 16);
                let w0 = deq_e2m1x8_prescaled_f16x2(dc[0], ds0_h2);
                let w1 = deq_e2m1x8_prescaled_f16x2(dc[1], ds0_h2);
                let w2 = deq_e2m1x8_prescaled_f16x2(dc[2], ds1_h2);
                let w3 = deq_e2m1x8_prescaled_f16x2(dc[3], ds1_h2);
                let mut t = 0usize;
                while t < cnt {
                    let enc = *active_slots.add(grp * 8 + t) as usize;
                    let xp = inter_in.add(enc * il_u2 + hw * 16);
                    let a0 = dot16_prescaled_f16_sum(w0, w1, xp);
                    let a1 = dot16_prescaled_f16_sum(w2, w3, xp.add(8));
                    *s_red.add(t * RED_STRIDE + hw * 16 + r) = a0 + a1;
                    t += 1;
                }
                bar_sync();
                if hw < cnt {
                    let enc = *active_slots.add(grp * 8 + hw) as usize;
                    let base = hw * RED_STRIDE + r;
                    let tot = *s_red.add(base) + *s_red.add(base + 16) + *s_red.add(base + 32) + *s_red.add(base + 48)
                            + *s_red.add(base + 64) + *s_red.add(base + 80) + *s_red.add(base + 96) + *s_red.add(base + 112);
                    stcg_u16(g_y.add((h_blk * 64 + enc) * 16 + r), cvt_f32_to_f16(tot));
                }
                if grp + n_r < n_act { bar_sync(); }
            }
            grp += n_r;
        }
    }

    threadfence();
    bar_sync();
    if tid == 0 {
        let prev = atomic_add_u32(g_done.add(h_blk), 1);
        let last = prev == (n_r as u32);
        if last {
            stcg_u32(g_done.add(h_blk), 0);
        }
        *s_last = if last { 1 } else { 0 };
    }
    bar_sync();
    if *s_last == 0 {
        return;
    }
    threadfence();

    let s_out = smem as *mut u16;
    let tok = hw;
    if tok < m_u {
        let mut sum = cvt_f16_to_f32(ldcg_u16(g_sh.add((h_blk * 8 + tok) * 16 + r)));
        let sb = tok * 8;
        let yb = (h_blk * 64 + sb) * 16 + r;
        let mut k = 0usize;
        while k < 8 {
            let tw = *topk_weights.add(sb + k);
            let yv = cvt_f16_to_f32(ldcg_u16(g_y.add(yb + k * 16)));
            sum += tw * yv;
            k += 1;
        }
        *s_out.add(tok * 16 + r) = cvt_f32_to_f16(sum);
    }
    bar_sync();

    if tid < m_u * 2 {
        let t_out = tid >> 1;
        let half = tid & 1;
        let src = (s_out as *const u32).add(t_out * 8 + half * 4);
        let v = [*src, *src.add(1), *src.add(2), *src.add(3)];
        let out_u32 = (t_out * h_u + h_blk * 16) / 2 + half * 4;
        stg_u4((local_out as *mut u32).add(out_u32), v);
        if !peer_out.is_null() {
            stwt_u4((peer_out as *mut u32).add(out_u32), v);
        }
    }
}

/// Vectorized 128-bit Split `[M, 776]` router+shared GEMM output into `logits[M,256]`, `sh_inter[M,256]`, `sh_sig[M]`.
/// `776 * 2 = 1552` B/row (16-byte aligned).
/// Grid: (M, 1, 1), Block: (32, 1, 1) (any block >= 32 safe).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_split_router_shared_swiglu_f16(
    rsh_raw: *const u16,      // [M, 776] f16
    logits_out: *mut u16,     // [M, 256] f16
    sh_inter_out: *mut u16,   // [M, 256] f16
    sh_sig_out: *mut f32,     // [M] f32
    m: i32,
) {
    let row = ctaid_x() as i32;
    let c8 = (tid_x() as usize) * 8;
    if row >= m || c8 >= 256 {
        return;
    }
    let ru = row as usize;
    let rbase = rsh_raw.add(ru * 776);
    stg_u4(
        logits_out.add(ru * 256 + c8) as *mut u32,
        ldg_u4(rbase.add(c8) as *const u32),
    );
    let gv = ldg_u4(rbase.add(256 + c8) as *const u32);
    let uv = ldg_u4(rbase.add(512 + c8) as *const u32);
    let (g0, g1) = cvt_f16x2_to_f32x2(gv[0]);
    let (g2, g3) = cvt_f16x2_to_f32x2(gv[1]);
    let (g4, g5) = cvt_f16x2_to_f32x2(gv[2]);
    let (g6, g7) = cvt_f16x2_to_f32x2(gv[3]);
    let (u0, u1) = cvt_f16x2_to_f32x2(uv[0]);
    let (u2, u3) = cvt_f16x2_to_f32x2(uv[1]);
    let (u4, u5) = cvt_f16x2_to_f32x2(uv[2]);
    let (u6, u7) = cvt_f16x2_to_f32x2(uv[3]);
    let packed = [
        cvt_f32x2_to_f16x2(fast_silu(g0) * u0, fast_silu(g1) * u1),
        cvt_f32x2_to_f16x2(fast_silu(g2) * u2, fast_silu(g3) * u3),
        cvt_f32x2_to_f16x2(fast_silu(g4) * u4, fast_silu(g5) * u5),
        cvt_f32x2_to_f16x2(fast_silu(g6) * u6, fast_silu(g7) * u7),
    ];
    stg_u4(sh_inter_out.add(ru * 256 + c8) as *mut u32, packed);
    if c8 == 0 {
        *sh_sig_out.add(ru) = fast_sigmoid(cvt_f16_to_f32(*rbase.add(768)));
    }
}

/// Fast shared-memory histogram + prefix-sum + compact route planner for prefill (any `total_slots`).
/// Grid: (1, 1, 1), Block: (256, 1, 1), smem: 3072 bytes (`s_cnt[256]`, `s_cur[256]`, `s_wsum[8]`, `s_wpref[8]`).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn moe_plan_routes_prefill(
    topk_ids: *const i32,        // [total_slots]
    offsets_out: *mut i32,       // [257]
    perm_out: *mut i32,          // [total_slots]
    active_experts_out: *mut i32,// [256]
    num_active_out: *mut i32,    // [1]
    total_slots: i32,
) {
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let smem = dyn_smem_ptr() as *mut u32;
    let s_cnt = smem;                         // [256] u32 (0..1024B)
    let s_cur = smem.add(256);                // [256] u32 (1024..2048B)
    let s_wsum = smem.add(512) as *mut i32;   // [8] (2048..2080B)
    let s_wpref = smem.add(520) as *mut i32;  // [8] (2080..2112B)
    let s_asum = smem.add(528) as *mut i32;   // [8] (2112..2144B)
    let s_apref = smem.add(536) as *mut i32;  // [8] (2144..2176B)

    *s_cnt.add(tid) = 0;
    bar_sync();

    let total = if total_slots > 0 { total_slots as usize } else { 0 };
    let mut idx = tid;
    while idx < total {
        let e = *topk_ids.add(idx) as usize;
        if e < 256 {
            atomic_add_shared_u32(s_cnt.add(e), 1);
        }
        idx += 256;
    }
    bar_sync();

    let cnt = *s_cnt.add(tid) as i32;
    let act = if cnt > 0 { 1i32 } else { 0i32 };

    let mut ci = cnt;
    let mut ai = act;
    macro_rules! shup {
        ($v:ident, $d:expr) => {{ let t = shfl_up_i32($v, $d); $v += if lane >= $d { t } else { 0 }; }};
    }
    shup!(ci, 1); shup!(ci, 2); shup!(ci, 4); shup!(ci, 8); shup!(ci, 16);
    shup!(ai, 1); shup!(ai, 2); shup!(ai, 4); shup!(ai, 8); shup!(ai, 16);
    let c_excl = ci - cnt;
    let a_excl = ai - act;
    if lane == 31 {
        *s_wsum.add(warp) = ci;
        *s_asum.add(warp) = ai;
    }
    bar_sync();

    if warp == 0 {
        let oc = if lane < 8 { *s_wsum.add(lane) } else { 0 };
        let oa = if lane < 8 { *s_asum.add(lane) } else { 0 };
        let mut wc = oc; let mut wa = oa;
        shup!(wc, 1); shup!(wc, 2); shup!(wc, 4);
        shup!(wa, 1); shup!(wa, 2); shup!(wa, 4);
        if lane < 8 {
            *s_wpref.add(lane) = wc - oc;
            *s_apref.add(lane) = wa - oa;
        }
    }
    bar_sync();

    let off = *s_wpref.add(warp) + c_excl;
    let aidx = *s_apref.add(warp) + a_excl;
    *offsets_out.add(tid) = off;
    *s_cur.add(tid) = off as u32;
    if tid == 255 {
        *offsets_out.add(256) = off + cnt;
        *num_active_out = aidx + act;
    }
    if act != 0 {
        *active_experts_out.add(aidx as usize) = tid as i32;
    }
    bar_sync();

    let mut j = tid;
    while j < total {
        let e = *topk_ids.add(j) as usize;
        if e < 256 {
            let pos = atomic_add_shared_u32(s_cur.add(e), 1) as usize;
            *perm_out.add(pos) = j as i32;
        }
        j += 256;
    }
}
