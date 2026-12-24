//! Pure-Rust Volta SM70 Chunk-64 WY Tensor-Core (HMMA.884) GDN Prefill!
//! Zero C/C++, zero local memory / register spills, exact algebraic equivalence
//! to the sequential DeltaRule recurrence (`gdn_delta_rule_gated_norm_f16`).
//!
//! State layout: `StateVK` (`ssm_state[hv * 128 * 128 + dv * 128 + dk]`).
//! Output gate:  `sigmoid(z)` (Qwen4 `output_gate_type = "sigmoid"`).

use crate::sm70_intrinsics::*;

const LOG2E: f32 = 1.44269504088896340736;
const INV_SQRT_128: f32 = 0.08838834764831845;

#[inline(always)]
unsafe fn f32_clamp(x: f32, lo: f32, hi: f32) -> f32 {
    fmin_f32(fmax_f32(x, lo), hi)
}

#[inline(always)]
unsafe fn clamp_f2h2(a: f32, b: f32) -> u32 {
    cvt_f32x2_to_f16x2(f32_clamp(a, -65504.0, 65504.0), f32_clamp(b, -65504.0, 65504.0))
}

#[inline(always)]
unsafe fn quad_reduce_max_abs(mut val: f32) -> f32 {
    let m1 = shfl_bfly_f32(val, 1);
    val = fmax_f32(val, m1);
    let m2 = shfl_bfly_f32(val, 2);
    val = fmax_f32(val, m2);
    let m16 = shfl_bfly_f32(val, 16);
    fmax_f32(val, m16)
}

/// Explicit 8-scalar HMMA.884 accumulator (NO indexed arrays -> guaranteed 0 bytes stack!).
#[derive(Copy, Clone)]
struct Mma8 {
    v0: f32, v1: f32, v2: f32, v3: f32,
    v4: f32, v5: f32, v6: f32, v7: f32,
}

impl Mma8 {
    #[inline(always)]
    fn zero() -> Self {
        Self { v0: 0.0, v1: 0.0, v2: 0.0, v3: 0.0, v4: 0.0, v5: 0.0, v6: 0.0, v7: 0.0 }
    }

    #[inline(always)]
    fn scale(&mut self, s: f32) {
        self.v0 *= s; self.v1 *= s; self.v2 *= s; self.v3 *= s;
        self.v4 *= s; self.v5 *= s; self.v6 *= s; self.v7 *= s;
    }

    #[inline(always)]
    fn add_acc(&mut self, o: &Self) {
        self.v0 += o.v0; self.v1 += o.v1; self.v2 += o.v2; self.v3 += o.v3;
        self.v4 += o.v4; self.v5 += o.v5; self.v6 += o.v6; self.v7 += o.v7;
    }

    #[inline(always)]
    unsafe fn max_abs(&self) -> f32 {
        let a01 = fmax_f32(fabs_f32(self.v0), fabs_f32(self.v1));
        let a23 = fmax_f32(fabs_f32(self.v2), fabs_f32(self.v3));
        let a45 = fmax_f32(fabs_f32(self.v4), fabs_f32(self.v5));
        let a67 = fmax_f32(fabs_f32(self.v6), fabs_f32(self.v7));
        fmax_f32(fmax_f32(a01, a23), fmax_f32(a45, a67))
    }

    #[inline(always)]
    unsafe fn mma_rc(&mut self, a0: u32, a1: u32, b0: u32, b1: u32) {
        let d = mma_m8n8k4_row_col_f32(
            a0, a1, b0, b1,
            [self.v0, self.v1, self.v2, self.v3, self.v4, self.v5, self.v6, self.v7],
        );
        self.v0 = d[0]; self.v1 = d[1]; self.v2 = d[2]; self.v3 = d[3];
        self.v4 = d[4]; self.v5 = d[5]; self.v6 = d[6]; self.v7 = d[7];
    }

    #[inline(always)]
    unsafe fn mma_rr(&mut self, a0: u32, a1: u32, b0: u32, b1: u32) {
        let d = mma_m8n8k4_row_row_f32(
            a0, a1, b0, b1,
            [self.v0, self.v1, self.v2, self.v3, self.v4, self.v5, self.v6, self.v7],
        );
        self.v0 = d[0]; self.v1 = d[1]; self.v2 = d[2]; self.v3 = d[3];
        self.v4 = d[4]; self.v5 = d[5]; self.v6 = d[6]; self.v7 = d[7];
    }

    #[inline(always)]
    unsafe fn mma_cr(&mut self, a0: u32, a1: u32, b0: u32, b1: u32) {
        let d = mma_m8n8k4_col_row_f32(
            a0, a1, b0, b1,
            [self.v0, self.v1, self.v2, self.v3, self.v4, self.v5, self.v6, self.v7],
        );
        self.v0 = d[0]; self.v1 = d[1]; self.v2 = d[2]; self.v3 = d[3];
        self.v4 = d[4]; self.v5 = d[5]; self.v6 = d[6]; self.v7 = d[7];
    }

    #[inline(always)]
    unsafe fn store_scaled_half_smem(
        &self,
        dst: *mut u16,
        stride: usize,
        k0: usize,
        r_e: usize,
        r_o: usize,
        c0: usize,
        inv_sc: f32,
    ) {
        *(dst.add((k0 + r_e) * stride + c0) as *mut u32) = cvt_f32x2_to_f16x2(self.v0 * inv_sc, self.v1 * inv_sc);
        *(dst.add((k0 + r_e) * stride + c0 + 4) as *mut u32) = cvt_f32x2_to_f16x2(self.v4 * inv_sc, self.v5 * inv_sc);
        *(dst.add((k0 + r_o) * stride + c0) as *mut u32) = cvt_f32x2_to_f16x2(self.v2 * inv_sc, self.v3 * inv_sc);
        *(dst.add((k0 + r_o) * stride + c0 + 4) as *mut u32) = cvt_f32x2_to_f16x2(self.v6 * inv_sc, self.v7 * inv_sc);
    }
}

/// Kernel 1a: Parallel CausalConv1D(k=4)+SiLU + L2-norm(Q, K) + Gate(g, beta).
/// Reads `conv_state_io` read-only (updated in `gdn_update_conv_state_f16`).
/// Grid: ((T + 3) / 4, 2 * Hk + Hv, 1), Block: (128, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_chunk_prep_qkv_gate_f16(
    qkvzab: *const u16,       // [T, 6176] f16: [Q, K, V, Z, a, b]
    conv_w: *const u16,       // [4096, 4] f16
    conv_state_ro: *const u16,// [4096, 3] f16
    a_log: *const f32,        // [Hv] f32
    dt_bias: *const f32,      // [Hv] f32
    q_norm: *mut u16,         // [Hk, T, 128] f16
    k_norm: *mut u16,         // [Hk, T, 128] f16
    v_buf: *mut u16,          // [Hv, T, 128] f16
    g_buf: *mut f32,          // [Hv, T] f32
    beta_buf: *mut f32,       // [Hv, T] f32
    t_len: i32,
    hk_local: i32,            // 8
    hv_local: i32,            // 16
    in_stride: i32,           // 6176
    a_offset: i32,            // 6144
    b_offset: i32,            // 6160
    eps: f32,
) {
    let t_start = (ctaid_x() * 4) as i32;
    let head_bid = ctaid_y() as i32;
    let d = tid_x() as usize;
    let warp = d >> 5;
    let lane = d & 31;
    let s_red = dyn_smem_ptr() as *mut f32;

    let hk = hk_local;
    let hv = hv_local;
    let tu = t_len as usize;
    let ist = in_stride as usize;

    let is_q = head_bid < hk;
    let is_k = !is_q && head_bid < 2 * hk;
    let local_h = if is_q { head_bid } else if is_k { head_bid - hk } else { head_bid - 2 * hk };
    let ch = (head_bid as usize) * 128 + d;

    let cw_p = conv_w.add(ch * 4);
    let w0 = cvt_f16_to_f32(*cw_p);
    let w1 = cvt_f16_to_f32(*cw_p.add(1));
    let w2 = cvt_f16_to_f32(*cw_p.add(2));
    let w3 = cvt_f16_to_f32(*cw_p.add(3));

    let cs_p = conv_state_ro.add(ch * 3);
    let ld_tap = |pos: i32| -> f32 {
        if pos >= 0 {
            cvt_f16_to_f32(*qkvzab.add((pos as usize) * ist + ch))
        } else {
            cvt_f16_to_f32(*cs_p.add((pos + 3) as usize))
        }
    };
    let mut x0 = ld_tap(t_start - 3);
    let mut x1 = ld_tap(t_start - 2);
    let mut x2 = ld_tap(t_start - 1);

    let dst_base = if is_q {
        q_norm.add((local_h as usize) * tu * 128)
    } else if is_k {
        k_norm.add((local_h as usize) * tu * 128)
    } else {
        v_buf.add((local_h as usize) * tu * 128)
    };

    let neg_exp_a = if !is_q && !is_k {
        -fast_exp(*a_log.add(local_h as usize))
    } else {
        0.0
    };
    let dt_b = if !is_q && !is_k {
        *dt_bias.add(local_h as usize)
    } else {
        0.0
    };

    let mut i = 0i32;
    while i < 4 {
        let t = t_start + i;
        if t >= t_len {
            break;
        }
        let x3 = cvt_f16_to_f32(*qkvzab.add((t as usize) * ist + ch));
        let conv_y = fma_rn_f32(x3, w3, fma_rn_f32(x2, w2, fma_rn_f32(x1, w1, x0 * w0)));
        let y = fast_silu(conv_y);
        x0 = x1;
        x1 = x2;
        x2 = x3;

        if is_q || is_k {
            let ss = warp_reduce_sum(y * y);
            if lane == 0 {
                *s_red.add(warp) = ss;
            }
            bar_sync();
            let tot = *s_red + *s_red.add(1) + *s_red.add(2) + *s_red.add(3);
            let inv = rsqrt_f32(tot + eps) * if is_q { INV_SQRT_128 } else { 1.0 };
            *dst_base.add((t as usize) * 128 + d) = cvt_f32_to_f16(y * inv);
            bar_sync();
        } else {
            *dst_base.add((t as usize) * 128 + d) = cvt_f32_to_f16(y);
            if d == 0 {
                let row_off = (t as usize) * ist;
                let a_in = cvt_f16_to_f32(*qkvzab.add(row_off + (a_offset as usize) + (local_h as usize)));
                let b_in = cvt_f16_to_f32(*qkvzab.add(row_off + (b_offset as usize) + (local_h as usize)));
                let g = neg_exp_a * fast_softplus(a_in + dt_b);
                let beta = fast_sigmoid(b_in);
                let g_idx = (local_h as usize) * tu + (t as usize);
                *g_buf.add(g_idx) = g;
                *beta_buf.add(g_idx) = beta;
            }
        }
        i += 1;
    }
    let _ = hv;
}

/// Kernel 1b: Commit last 3 tokens into `conv_state_io[channels, 3]` (handles T < 3 cleanly!).
/// Grid: ((channels + 255) / 256, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_update_conv_state_f16(
    qkvzab: *const u16,
    conv_state_io: *mut u16,
    t_len: i32,
    channels: i32,
    in_stride: i32,
) {
    let c = (ctaid_x() * 256 + tid_x()) as usize;
    if c >= (channels as usize) {
        return;
    }
    let ist = in_stride as usize;
    let cs_p = conv_state_io.add(c * 3);
    let old0 = *cs_p;
    let old1 = *cs_p.add(1);
    let old2 = *cs_p.add(2);
    let ld = |pos: i32| -> u16 {
        if pos >= 0 {
            *qkvzab.add((pos as usize) * ist + c)
        } else {
            let idx = pos + 3;
            if idx == 0 { old0 } else if idx == 1 { old1 } else { old2 }
        }
    };
    let n0 = ld(t_len - 3);
    let n1 = ld(t_len - 2);
    let n2 = ld(t_len - 1);
    *cs_p = n0;
    *cs_p.add(1) = n1;
    *cs_p.add(2) = n2;
}

/// Kernel 2: GQA-Shared Fused HMMA.884 Q@K^T & K@K^T + chunk cumsum + hierarchical
/// 8x8 -> 16x16 -> 32x32 -> 64x64 triangular inverse -> A_bar & P.
/// Grid: ((T + 63) / 64, Hk, 1), Block: (256, 1, 1), smem: 35328 bytes (2 CTAs/SM on V100!).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_chunk_prep_ap_sm70_f16(
    q_norm: *const u16,       // [Hk, T, 128] f16
    k_norm: *const u16,       // [Hk, T, 128] f16
    g_buf: *mut f32,          // [Hv, T] f32 (in: g_step, out: chunk cumsum!)
    beta_buf: *const f32,     // [Hv, T] f32
    a_bar_out: *mut u16,      // [Hv, T, 64] f16
    p_out: *mut u16,          // [Hv, T, 64] f16
    t_len: i32,
    hk_local: i32,
    hv_local: i32,
) {
    // SMEM layout (35328 B <= 48 KiB -> 2 CTAs/SM on SM70):
    // Union @ 0:
    //   qk:  s_q[64][136] f16 (17408 B), s_k[64][136] f16 (17408 B) -> 34816 B
    //   inv: s_A[64][65] f32  (16640 B), s_p[64][72] f16 (9216 B) / s_tmp[32][65] f32 (8320 B)
    // Tail @ 34816:
    //   s_g[64] f32 (256 B), s_b[64] f32 (256 B)
    let sm_u8 = dyn_smem_ptr();
    let s_q = sm_u8 as *mut u16;
    let s_k = sm_u8.add(17408) as *mut u16;
    let s_a = sm_u8 as *mut f32;             // stride 65 floats
    let s_p = sm_u8.add(16640) as *mut u16;  // stride 72 halfs
    let s_tmp = sm_u8.add(16640) as *mut f32;// stride 65 floats (reuses dead s_p)
    let s_g = sm_u8.add(34816) as *mut f32;  // 64 floats
    let s_b = sm_u8.add(35072) as *mut f32;  // 64 floats

    let chunk_idx = ctaid_x() as i32;
    let kh = ctaid_y() as i32;
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;

    let chunk_off = chunk_idx * 64;
    if chunk_off >= t_len || hk_local <= 0 || hv_local <= 0 {
        return;
    }
    let chunk_len = if t_len - chunk_off < 64 { t_len - chunk_off } else { 64 };
    let tu = t_len as usize;
    let gqa = ((hv_local as u32) / (hk_local as u32)) as i32;
    let vh_start = kh * gqa;
    let kh_tok_base = (kh as usize) * tu + (chunk_off as usize);

    // 1. Stage Q_norm & K_norm ONCE for all GQA V-heads sharing `kh`.
    let mut ii = 0usize;
    while ii < 4 {
        let idx = tid + ii * 256;
        let r = idx >> 4;
        let c8 = (idx & 15) * 8;
        let (qv, kv) = if (r as i32) < chunk_len {
            let off = (kh_tok_base + r) * 128 + c8;
            (ldg_u4(q_norm.add(off) as *const u32), ldg_u4(k_norm.add(off) as *const u32))
        } else {
            ([0u32; 4], [0u32; 4])
        };
        let sm_off = r * 136 + c8;
        st_u4_gen(s_q.add(sm_off) as *mut u32, qv);
        st_u4_gen(s_k.add(sm_off) as *mut u32, kv);
        ii += 1;
    }
    bar_sync();

    // 2. Simultaneously compute Q@K^T (p0, p1) & K@K^T (k0, k1) with 4-accum HMMA.884.
    let mma_row = (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 };
    let quad = (lane >> 2) & 3;
    let rq = warp * 8 + mma_row;
    let ck0 = quad * 8 + mma_row;
    let ck1 = 32 + ck0;

    let mut p0 = Mma8::zero();
    let mut p1 = Mma8::zero();
    let mut k0 = Mma8::zero();
    let mut k1 = Mma8::zero();
    let mut k_off = 0usize;
    while k_off < 128 {
        let qa = *(s_q.add(rq * 136 + k_off) as *const [u32; 4]);
        let ka = *(s_k.add(rq * 136 + k_off) as *const [u32; 4]);
        let kb0 = *(s_k.add(ck0 * 136 + k_off) as *const [u32; 4]);
        let kb1 = *(s_k.add(ck1 * 136 + k_off) as *const [u32; 4]);
        p0.mma_rc(qa[0], qa[1], kb0[0], kb0[1]);
        p1.mma_rc(qa[0], qa[1], kb1[0], kb1[1]);
        k0.mma_rc(ka[0], ka[1], kb0[0], kb0[1]);
        k1.mma_rc(ka[0], ka[1], kb1[0], kb1[1]);
        p0.mma_rc(qa[2], qa[3], kb0[2], kb0[3]);
        p1.mma_rc(qa[2], qa[3], kb1[2], kb1[3]);
        k0.mma_rc(ka[2], ka[3], kb0[2], kb0[3]);
        k1.mma_rc(ka[2], ka[3], kb1[2], kb1[3]);
        k_off += 8;
    }
    bar_sync();

    let r_off = (if (lane & 16) != 0 { 4 } else { 0 }) | (lane & 1);
    let r0 = warp * 8 + r_off;
    let r2 = r0 + 2;
    let c_sub = quad * 8 + (lane & 2);

    let mut vi = 0i32;
    while vi < gqa {
        let vh = vh_start + vi;
        let vh_tok_base = (vh as usize) * tu + (chunk_off as usize);

        if warp == 0 {
            let tr0 = lane;
            let tr1 = lane + 32;
            let mut gv0 = if (tr0 as i32) < chunk_len { *g_buf.add(vh_tok_base + tr0) } else { 0.0 };
            let mut gv1 = if (tr1 as i32) < chunk_len { *g_buf.add(vh_tok_base + tr1) } else { 0.0 };
            let mut d = 1usize;
            while d < 32 {
                let n0 = shfl_up_f32(gv0, d as u32);
                let n1 = shfl_up_f32(gv1, d as u32);
                if lane >= d {
                    gv0 += n0;
                    gv1 += n1;
                }
                d <<= 1;
            }
            gv1 += shfl_idx_f32(gv0, 31);
            *s_g.add(tr0) = gv0 * LOG2E;
            *s_g.add(tr1) = gv1 * LOG2E;
            if (tr0 as i32) < chunk_len { *g_buf.add(vh_tok_base + tr0) = gv0; }
            if (tr1 as i32) < chunk_len { *g_buf.add(vh_tok_base + tr1) = gv1; }
        } else if warp == 1 {
            *s_b.add(lane) = if (lane as i32) < chunk_len { *beta_buf.add(vh_tok_base + lane) } else { 0.0 };
            *s_b.add(lane + 32) = if ((lane + 32) as i32) < chunk_len { *beta_buf.add(vh_tok_base + lane + 32) } else { 0.0 };
        }
        bar_sync();

        let gr0 = *s_g.add(r0);
        let gr2 = *s_g.add(r2);
        let br0 = *s_b.add(r0);
        let br2 = *s_b.add(r2);
        let cl_u = chunk_len as usize;

        let stage_pk = |pa: &Mma8, ka: &Mma8, c_half: usize| {
            let cb = c_half + c_sub;
            let gc0 = *s_g.add(cb);
            let gc1 = *s_g.add(cb + 1);
            let gc4 = *s_g.add(cb + 4);
            let gc5 = *s_g.add(cb + 5);
            let gf00 = if r0 >= cb { ex2_approx(gr0 - gc0) } else { 0.0 };
            let gf01 = if r0 >= cb + 1 { ex2_approx(gr0 - gc1) } else { 0.0 };
            let gf20 = if r2 >= cb { ex2_approx(gr2 - gc0) } else { 0.0 };
            let gf21 = if r2 >= cb + 1 { ex2_approx(gr2 - gc1) } else { 0.0 };
            let gf04 = if r0 >= cb + 4 { ex2_approx(gr0 - gc4) } else { 0.0 };
            let gf05 = if r0 >= cb + 5 { ex2_approx(gr0 - gc5) } else { 0.0 };
            let gf24 = if r2 >= cb + 4 { ex2_approx(gr2 - gc4) } else { 0.0 };
            let gf25 = if r2 >= cb + 5 { ex2_approx(gr2 - gc5) } else { 0.0 };

            *(s_p.add(r0 * 72 + cb) as *mut u32) = cvt_f32x2_to_f16x2(
                if r0 >= cb { pa.v0 * gf00 } else { 0.0 },
                if r0 >= cb + 1 { pa.v1 * gf01 } else { 0.0 },
            );
            *(s_p.add(r2 * 72 + cb) as *mut u32) = cvt_f32x2_to_f16x2(
                if r2 >= cb { pa.v2 * gf20 } else { 0.0 },
                if r2 >= cb + 1 { pa.v3 * gf21 } else { 0.0 },
            );
            *(s_p.add(r0 * 72 + cb + 4) as *mut u32) = cvt_f32x2_to_f16x2(
                if r0 >= cb + 4 { pa.v4 * gf04 } else { 0.0 },
                if r0 >= cb + 5 { pa.v5 * gf05 } else { 0.0 },
            );
            *(s_p.add(r2 * 72 + cb + 4) as *mut u32) = cvt_f32x2_to_f16x2(
                if r2 >= cb + 4 { pa.v6 * gf24 } else { 0.0 },
                if r2 >= cb + 5 { pa.v7 * gf25 } else { 0.0 },
            );

            let init_a = |r: usize, c: usize, br: f32, kv: f32, gf: f32| -> f32 {
                if r == c { 1.0 }
                else if r > c && r < cl_u && c < cl_u { -br * kv * gf }
                else { 0.0 }
            };
            *s_a.add(r0 * 65 + cb) = init_a(r0, cb, br0, ka.v0, gf00);
            *s_a.add(r0 * 65 + cb + 1) = init_a(r0, cb + 1, br0, ka.v1, gf01);
            *s_a.add(r2 * 65 + cb) = init_a(r2, cb, br2, ka.v2, gf20);
            *s_a.add(r2 * 65 + cb + 1) = init_a(r2, cb + 1, br2, ka.v3, gf21);
            *s_a.add(r0 * 65 + cb + 4) = init_a(r0, cb + 4, br0, ka.v4, gf04);
            *s_a.add(r0 * 65 + cb + 5) = init_a(r0, cb + 5, br0, ka.v5, gf05);
            *s_a.add(r2 * 65 + cb + 4) = init_a(r2, cb + 4, br2, ka.v6, gf24);
            *s_a.add(r2 * 65 + cb + 5) = init_a(r2, cb + 5, br2, ka.v7, gf25);
        };
        stage_pk(&p0, &k0, 0);
        stage_pk(&p1, &k1, 32);
        bar_sync();

        // 3. Flush P out to HBM before s_p is reused as s_tmp.
        let mut wi = 0usize;
        while wi < 2 {
            let idx = tid + wi * 256;
            let r = idx >> 3;
            let c0 = (idx & 7) * 8;
            if r < cl_u {
                let pv = *(s_p.add(r * 72 + c0) as *const [u32; 4]);
                stg_u4(p_out.add((vh_tok_base + r) * 64 + c0) as *mut u32, pv);
            }
            wi += 1;
        }

        // 4a-1: All 8 warps invert eight 8x8 diagonal blocks in parallel.
        {
            let base = warp * 8;
            let mut i = 1usize;
            while i < 8 {
                let r = base + i;
                let a_rc = if lane < i { *s_a.add(r * 65 + base + lane) } else { 0.0 };
                let mut sum = 0.0f32;
                let mut m = 1usize;
                while m < i {
                    let nl = shfl_idx_f32(a_rc, m as u32);
                    if lane < m {
                        sum = fma_rn_f32(nl, *s_a.add((base + m) * 65 + base + lane), sum);
                    }
                    m += 1;
                }
                if lane < i {
                    *s_a.add(r * 65 + base + lane) = a_rc + sum;
                }
                syncwarp(0xFFFFFFFF);
                i += 1;
            }
        }
        bar_sync();

        // 4a-2: Merge 8x8 -> four 16x16 blocks via s_tmp.
        {
            let blk = tid >> 6;
            let lr = (tid >> 3) & 7;
            let lc = tid & 7;
            let b0 = blk * 16;
            let mut t = *s_a.add((b0 + 8 + lr) * 65 + b0 + lc);
            let mut m = lc + 1;
            while m < 8 {
                t = fma_rn_f32(*s_a.add((b0 + 8 + lr) * 65 + b0 + m), *s_a.add((b0 + m) * 65 + b0 + lc), t);
                m += 1;
            }
            *s_tmp.add((blk * 8 + lr) * 65 + lc) = t;
            bar_sync();
            let mut a = t;
            let mut m = 0usize;
            while m < lr {
                a = fma_rn_f32(*s_a.add((b0 + 8 + lr) * 65 + b0 + 8 + m), *s_tmp.add((blk * 8 + m) * 65 + lc), a);
                m += 1;
            }
            *s_a.add((b0 + 8 + lr) * 65 + b0 + lc) = a;
            bar_sync();
        }

        // 4b: Merge 16x16 -> two 32x32 blocks via s_tmp.
        {
            let lr = tid >> 4;
            let lc = tid & 15;
            let mut t10 = *s_a.add((16 + lr) * 65 + lc);
            let mut t32 = *s_a.add((48 + lr) * 65 + 32 + lc);
            let mut m = lc + 1;
            while m < 16 {
                t10 = fma_rn_f32(*s_a.add((16 + lr) * 65 + m), *s_a.add(m * 65 + lc), t10);
                t32 = fma_rn_f32(*s_a.add((48 + lr) * 65 + 32 + m), *s_a.add((32 + m) * 65 + 32 + lc), t32);
                m += 1;
            }
            *s_tmp.add(lr * 65 + lc) = t10;
            *s_tmp.add((16 + lr) * 65 + lc) = t32;
            bar_sync();
            let mut a10 = t10;
            let mut a32 = t32;
            let mut m = 0usize;
            while m < lr {
                a10 = fma_rn_f32(*s_a.add((16 + lr) * 65 + 16 + m), *s_tmp.add(m * 65 + lc), a10);
                a32 = fma_rn_f32(*s_a.add((48 + lr) * 65 + 48 + m), *s_tmp.add((16 + m) * 65 + lc), a32);
                m += 1;
            }
            *s_a.add((16 + lr) * 65 + lc) = a10;
            *s_a.add((48 + lr) * 65 + 32 + lc) = a32;
            bar_sync();
        }

        // 4c: Merge 32x32 -> 64x64 via s_tmp.
        {
            let lr = tid >> 3;
            let c_base = (tid & 7) * 4;
            let mut t0 = 0.0f32; let mut t1 = 0.0f32; let mut t2 = 0.0f32; let mut t3 = 0.0f32;
            let mut m = c_base;
            while m < 32 {
                let lhs = *s_a.add((32 + lr) * 65 + m);
                t0 = fma_rn_f32(lhs, *s_a.add(m * 65 + c_base + 0), t0);
                t1 = fma_rn_f32(lhs, *s_a.add(m * 65 + c_base + 1), t1);
                t2 = fma_rn_f32(lhs, *s_a.add(m * 65 + c_base + 2), t2);
                t3 = fma_rn_f32(lhs, *s_a.add(m * 65 + c_base + 3), t3);
                m += 1;
            }
            *s_tmp.add(lr * 65 + c_base + 0) = t0;
            *s_tmp.add(lr * 65 + c_base + 1) = t1;
            *s_tmp.add(lr * 65 + c_base + 2) = t2;
            *s_tmp.add(lr * 65 + c_base + 3) = t3;
            bar_sync();
            let mut m0 = t0; let mut m1 = t1; let mut m2 = t2; let mut m3 = t3;
            let mut m = 0usize;
            while m < lr {
                let lhs = *s_a.add((32 + lr) * 65 + 32 + m);
                m0 = fma_rn_f32(lhs, *s_tmp.add(m * 65 + c_base + 0), m0);
                m1 = fma_rn_f32(lhs, *s_tmp.add(m * 65 + c_base + 1), m1);
                m2 = fma_rn_f32(lhs, *s_tmp.add(m * 65 + c_base + 2), m2);
                m3 = fma_rn_f32(lhs, *s_tmp.add(m * 65 + c_base + 3), m3);
                m += 1;
            }
            *s_a.add((32 + lr) * 65 + c_base + 0) = m0;
            *s_a.add((32 + lr) * 65 + c_base + 1) = m1;
            *s_a.add((32 + lr) * 65 + c_base + 2) = m2;
            *s_a.add((32 + lr) * 65 + c_base + 3) = m3;
            bar_sync();
        }

        // 5. Scale damped inverse A -> A_bar = A[r,c] * beta[c] & store uint4.
        let mut ai = 0usize;
        while ai < 2 {
            let idx = tid + ai * 256;
            let r = idx >> 3;
            let c0 = (idx & 7) * 8;
            if r < cl_u {
                let eval_ab = |c: usize| -> f32 {
                    let v = if r >= c && c < cl_u { *s_a.add(r * 65 + c) * *s_b.add(c) } else { 0.0 };
                    f32_clamp(v, -65504.0, 65504.0)
                };
                let packed = [
                    cvt_f32x2_to_f16x2(eval_ab(c0 + 0), eval_ab(c0 + 1)),
                    cvt_f32x2_to_f16x2(eval_ab(c0 + 2), eval_ab(c0 + 3)),
                    cvt_f32x2_to_f16x2(eval_ab(c0 + 4), eval_ab(c0 + 5)),
                    cvt_f32x2_to_f16x2(eval_ab(c0 + 6), eval_ab(c0 + 7)),
                ];
                stg_u4(a_bar_out.add((vh_tok_base + r) * 64 + c0) as *mut u32, packed);
            }
            ai += 1;
        }
        if vi + 1 < gqa {
            bar_sync();
        }
        vi += 1;
    }
}

/// Kernel 3: Single-slice 64-CTA (Hv=16 x 4 slices of 32 V-cols) software-pipelined
/// Volta HMMA.884 inter-chunk recurrence (`StateVK = true`, ZERO K transpose via MMA_884_CR!).
/// Grid: (Hv * 4, 1, 1), Block: (256, 1, 1), smem: 65152 bytes (call `set_max_dynamic_smem(65152)` once!).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_chunk_recurrent_sm70_f32(
    q_norm: *const u16,     // [Hk, T, 128] f16
    k_norm: *const u16,     // [Hk, T, 128] f16
    v_act: *const u16,      // [Hv, T, 128] f16
    a_bar: *const u16,      // [Hv, T, 64] f16
    p_mat: *const u16,      // [Hv, T, 64] f16
    g_cum_buf: *const f32,  // [Hv, T] f32
    ssm_state: *mut f32,    // [Hv, 128, 128] f32 (`[dv, dk]`, StateVK=true)
    o_f32: *mut f32,        // [Hv, T, 128] f32
    t_len: i32,
    hk_local: i32,
    hv_local: i32,
) {
    // SMEM layout (65152 B <= 96 KiB, zero bank conflicts on s_h/s_v/s_vd with stride 40 f16 = 80 B!):
    //   s_k[64][136]  f16 = 17408 B @ 0
    //   s_q[64][136]  f16 = 17408 B @ 17408
    //   s_ap[64][72]  f16 =  9216 B @ 34816
    //   s_h[128][40]  f16 = 10240 B @ 44032
    //   s_v[64][40]   f16 =  5120 B @ 54272
    //   s_vd[64][40]  f16 =  5120 B @ 59392
    //   s_gexp[64]    f32 =   256 B @ 64512
    //   s_grev[64]    f32 =   256 B @ 64768
    //   warp_max[8][4]f32 =   128 B @ 65024
    let sm_u8 = dyn_smem_ptr();
    let s_k = sm_u8 as *mut u16;
    let s_q = sm_u8.add(17408) as *mut u16;
    let s_ap = sm_u8.add(34816) as *mut u16;
    let s_h = sm_u8.add(44032) as *mut u16;
    let s_v = sm_u8.add(54272) as *mut u16;
    let s_vd = sm_u8.add(59392) as *mut u16;
    let s_gexp = sm_u8.add(64512) as *mut f32;
    let s_grev = sm_u8.add(64768) as *mut f32;
    let warp_max = sm_u8.add(65024) as *mut f32;

    if t_len <= 0 || hk_local <= 0 || hv_local <= 0 {
        return;
    }

    let cta_id = ctaid_x() as usize;
    let vh = cta_id >> 2;
    let col_start = (cta_id & 3) * 32;
    let gqa_u = ((hv_local as u32) / (hk_local as u32)) as usize;
    if gqa_u == 0 {
        return;
    }
    let kh = vh / gqa_u;
    let tu = t_len as usize;

    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let quad = (lane >> 2) & 3;
    let mma_row = (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 };
    let r_off = (if (lane & 16) != 0 { 4 } else { 0 }) | (lane & 1);
    let c_b = quad * 8 + (lane & 2);
    let vn_col = quad * 8 + if (lane & 16) != 0 { 4 } else { 0 };
    let vk = lane & 3;
    let am = if (lane & 16) != 0 { 4 } else { 0 };
    let kb0 = warp * 16 + am;
    let kb1 = warp * 16 + 8 + am;

    let st_head = ssm_state.add(vh * 16384);

    // Load initial state S[128, 32] into FP32 registers (`StateVK`: st_head[gc * 128 + kr])
    let load_h_tile = |kb: usize| -> Mma8 {
        let kr0 = kb + r_off;
        let kr2 = kr0 + 2;
        let rd = |kr: usize, vc: usize| -> f32 {
            *st_head.add((col_start + vc) * 128 + kr)
        };
        Mma8 {
            v0: rd(kr0, c_b + 0), v1: rd(kr0, c_b + 1),
            v2: rd(kr2, c_b + 0), v3: rd(kr2, c_b + 1),
            v4: rd(kr0, c_b + 4), v5: rd(kr0, c_b + 5),
            v6: rd(kr2, c_b + 4), v7: rd(kr2, c_b + 5),
        }
    };
    let mut h0 = load_h_tile(warp * 16);
    let mut h1 = load_h_tile(warp * 16 + 8);
    {
        let qm = quad_reduce_max_abs(fmax_f32(h0.max_abs(), h1.max_abs()));
        if (lane & 19) == 0 {
            *warp_max.add(warp * 4 + quad) = qm;
        }
    }

    // Explicit scalar prefetch registers (NO arrays -> 0 bytes stack frame!)
    let mut kv0: [u32; 4]; let mut kv1: [u32; 4]; let mut kv2: [u32; 4]; let mut kv3: [u32; 4];
    let mut qv0: [u32; 4]; let mut qv1: [u32; 4]; let mut qv2: [u32; 4]; let mut qv3: [u32; 4];
    let mut av0: [u32; 4]; let mut av1: [u32; 4];
    let mut vv: [u32; 4];
    let mut g0_pre = 0.0f32;
    let mut g1_pre = 0.0f32;

    macro_rules! prefetch_chunk {
        ($chunk_tok:expr, $valid:expr) => {{
            let ct = $chunk_tok as usize;
            let cv = $valid as usize;
            let vh_base = vh * tu + ct;
            let kh_base = kh * tu + ct;
            if warp == 0 {
                let l0 = if lane < cv { lane } else { cv - 1 };
                let l1 = if lane + 32 < cv { lane + 32 } else { cv - 1 };
                g0_pre = *g_cum_buf.add(vh_base + l0);
                g1_pre = *g_cum_buf.add(vh_base + l1);
            }
            macro_rules! ld_qk {
                ($slot:expr, $kd:expr, $qd:expr) => {{
                    let idx = tid + $slot * 256;
                    let r = idx >> 4;
                    let c8 = (idx & 15) * 8;
                    if r < cv {
                        let off = (kh_base + r) * 128 + c8;
                        $kd = ldg_u4(k_norm.add(off) as *const u32);
                        $qd = ldg_u4(q_norm.add(off) as *const u32);
                    } else {
                        $kd = [0u32; 4];
                        $qd = [0u32; 4];
                    }
                }};
            }
            ld_qk!(0, kv0, qv0);
            ld_qk!(1, kv1, qv1);
            ld_qk!(2, kv2, qv2);
            ld_qk!(3, kv3, qv3);
            let r0a = tid >> 3; let c0a = (tid & 7) * 8;
            let r1a = (tid + 256) >> 3; let c1a = ((tid + 256) & 7) * 8;
            av0 = if r0a < cv { ldg_u4(a_bar.add((vh_base + r0a) * 64 + c0a) as *const u32) } else { [0u32; 4] };
            av1 = if r1a < cv { ldg_u4(a_bar.add((vh_base + r1a) * 64 + c1a) as *const u32) } else { [0u32; 4] };
            let vr = tid >> 2; let vc8 = (tid & 3) * 8;
            vv = if vr < cv { ldg_u4(v_act.add((vh_base + vr) * 128 + col_start + vc8) as *const u32) } else { [0u32; 4] };
        }};
    }

    let init_valid = if t_len < 64 { t_len } else { 64 };
    prefetch_chunk!(0, init_valid);
    bar_sync();

    let num_iters = (t_len + 63) >> 6;
    let sb = warp * 8;
    let sr0 = sb + r_off;
    let sr2 = sr0 + 2;

    let mut i_s = 0i32;
    while i_s < num_iters {
        let left = i_s * 64;
        let valid_len = if t_len - left < 64 { t_len - left } else { 64 };
        let vh_tok_base = vh * tu + (left as usize);

        // Zero-extra-barrier per-8-col quad dynamic H_old scale.
        let qm = fmax_f32(
            fmax_f32(
                fmax_f32(*warp_max.add(0 * 4 + quad), *warp_max.add(1 * 4 + quad)),
                fmax_f32(*warp_max.add(2 * 4 + quad), *warp_max.add(3 * 4 + quad)),
            ),
            fmax_f32(
                fmax_f32(*warp_max.add(4 * 4 + quad), *warp_max.add(5 * 4 + quad)),
                fmax_f32(*warp_max.add(6 * 4 + quad), *warp_max.add(7 * 4 + quad)),
            ),
        );
        let s_sc = if qm > 1.0e-30 { qm * (1.0 / 64.0) } else { 0.0 };
        let inv_sc = if qm > 1.0e-30 { 64.0 / qm } else { 0.0 };
        let cta_has_h = vote_any_sync(qm > 1.0e-30);

        // 1. Stage prefetched K, Q, A_bar, V, g + scaled H_old in ONE barrier!
        if warp == 0 {
            let r0 = lane;
            let r1 = lane + 32;
            let g_last_val = shfl_idx_f32(g1_pre, 31);
            *s_gexp.add(r0) = ex2_approx(g0_pre * LOG2E);
            *s_gexp.add(r1) = ex2_approx(g1_pre * LOG2E);
            *s_grev.add(r0) = if (r0 as i32) < valid_len { ex2_approx((g_last_val - g0_pre) * LOG2E) } else { 0.0 };
            *s_grev.add(r1) = if (r1 as i32) < valid_len { ex2_approx((g_last_val - g1_pre) * LOG2E) } else { 0.0 };
        }
        macro_rules! st_qk {
            ($slot:expr, $kv:expr, $qv:expr) => {{
                let idx = tid + $slot * 256;
                let off = (idx >> 4) * 136 + (idx & 15) * 8;
                st_u4_gen(s_k.add(off) as *mut u32, $kv);
                st_u4_gen(s_q.add(off) as *mut u32, $qv);
            }};
        }
        st_qk!(0, kv0, qv0);
        st_qk!(1, kv1, qv1);
        st_qk!(2, kv2, qv2);
        st_qk!(3, kv3, qv3);
        st_u4_gen(s_ap.add((tid >> 3) * 72 + (tid & 7) * 8) as *mut u32, av0);
        st_u4_gen(s_ap.add(((tid + 256) >> 3) * 72 + ((tid + 256) & 7) * 8) as *mut u32, av1);
        st_u4_gen(s_v.add((tid >> 2) * 40 + (tid & 3) * 8) as *mut u32, vv);
        if cta_has_h {
            h0.store_scaled_half_smem(s_h, 40, warp * 16, r_off, r_off + 2, c_b, inv_sc);
            h1.store_scaled_half_smem(s_h, 40, warp * 16 + 8, r_off, r_off + 2, c_b, inv_sc);
        }
        bar_sync(); // Barrier #1

        // 2. u = V - (g_exp * s_scale) * (K @ s_H_old), while prefetching P!
        let pr0 = tid >> 3; let pc0 = (tid & 7) * 8;
        let pr1 = (tid + 256) >> 3; let pc1 = ((tid + 256) & 7) * 8;
        let p_pre0 = if (pr0 as i32) < valid_len { ldg_u4(p_mat.add((vh_tok_base + pr0) * 64 + pc0) as *const u32) } else { [0u32; 4] };
        let p_pre1 = if (pr1 as i32) < valid_len { ldg_u4(p_mat.add((vh_tok_base + pr1) * 64 + pc1) as *const u32) } else { [0u32; 4] };

        if cta_has_h {
            let mut u0 = Mma8::zero();
            let mut u1 = Mma8::zero();
            let mut k_off = 0usize;
            while k_off < 128 {
                let ka = *(s_k.add((sb + mma_row) * 136 + k_off) as *const [u32; 4]);
                let hb0 = *(s_h.add((k_off + vk) * 40 + vn_col) as *const [u32; 2]);
                let hb1 = *(s_h.add((k_off + 4 + vk) * 40 + vn_col) as *const [u32; 2]);
                u0.mma_rr(ka[0], ka[1], hb0[0], hb0[1]);
                u1.mma_rr(ka[2], ka[3], hb1[0], hb1[1]);
                k_off += 8;
            }
            u0.add_acc(&u1);
            if s_sc > 0.0 {
                let ge0 = *s_gexp.add(sr0) * s_sc;
                let ge2 = *s_gexp.add(sr2) * s_sc;
                let (v0, v1) = cvt_f16x2_to_f32x2(*(s_v.add(sr0 * 40 + c_b) as *const u32));
                let (v2, v3) = cvt_f16x2_to_f32x2(*(s_v.add(sr2 * 40 + c_b) as *const u32));
                let (v4, v5) = cvt_f16x2_to_f32x2(*(s_v.add(sr0 * 40 + c_b + 4) as *const u32));
                let (v6, v7) = cvt_f16x2_to_f32x2(*(s_v.add(sr2 * 40 + c_b + 4) as *const u32));
                *(s_v.add(sr0 * 40 + c_b) as *mut u32) = clamp_f2h2(v0 - ge0 * u0.v0, v1 - ge0 * u0.v1);
                *(s_v.add(sr2 * 40 + c_b) as *mut u32) = clamp_f2h2(v2 - ge2 * u0.v2, v3 - ge2 * u0.v3);
                *(s_v.add(sr0 * 40 + c_b + 4) as *mut u32) = clamp_f2h2(v4 - ge0 * u0.v4, v5 - ge0 * u0.v5);
                *(s_v.add(sr2 * 40 + c_b + 4) as *mut u32) = clamp_f2h2(v6 - ge2 * u0.v6, v7 - ge2 * u0.v7);
            }
            bar_sync(); // Barrier #2 (CTA-uniform!)
        }

        // 3. vd = A_bar @ u -> s_vd, vn = vd * grev -> s_v, P -> s_ap
        let mut vd0 = Mma8::zero();
        let mut vd1 = Mma8::zero();
        let mut k_off = 0usize;
        while k_off < 64 {
            let aa = *(s_ap.add((sb + mma_row) * 72 + k_off) as *const [u32; 4]);
            let ub0 = *(s_v.add((k_off + vk) * 40 + vn_col) as *const [u32; 2]);
            let ub1 = *(s_v.add((k_off + 4 + vk) * 40 + vn_col) as *const [u32; 2]);
            vd0.mma_rr(aa[0], aa[1], ub0[0], ub0[1]);
            vd1.mma_rr(aa[2], aa[3], ub1[0], ub1[1]);
            k_off += 8;
        }
        vd0.add_acc(&vd1);
        bar_sync();
        {
            let grv0 = *s_grev.add(sr0);
            let grv2 = *s_grev.add(sr2);
            *(s_vd.add(sr0 * 40 + c_b) as *mut u32) = clamp_f2h2(vd0.v0, vd0.v1);
            *(s_vd.add(sr2 * 40 + c_b) as *mut u32) = clamp_f2h2(vd0.v2, vd0.v3);
            *(s_vd.add(sr0 * 40 + c_b + 4) as *mut u32) = clamp_f2h2(vd0.v4, vd0.v5);
            *(s_vd.add(sr2 * 40 + c_b + 4) as *mut u32) = clamp_f2h2(vd0.v6, vd0.v7);
            *(s_v.add(sr0 * 40 + c_b) as *mut u32) = clamp_f2h2(vd0.v0 * grv0, vd0.v1 * grv0);
            *(s_v.add(sr2 * 40 + c_b) as *mut u32) = clamp_f2h2(vd0.v2 * grv2, vd0.v3 * grv2);
            *(s_v.add(sr0 * 40 + c_b + 4) as *mut u32) = clamp_f2h2(vd0.v4 * grv0, vd0.v5 * grv0);
            *(s_v.add(sr2 * 40 + c_b + 4) as *mut u32) = clamp_f2h2(vd0.v6 * grv2, vd0.v7 * grv2);
            st_u4_gen(s_ap.add(pr0 * 72 + pc0) as *mut u32, p_pre0);
            st_u4_gen(s_ap.add(pr1 * 72 + pc1) as *mut u32, p_pre1);
        }
        bar_sync(); // Barrier #3

        // Overlap chunk (i_s + 1)'s global loads with Step 4 Tensor Core HMMAs!
        if i_s + 1 < num_iters {
            let nl = left + 64;
            let nv = if t_len - nl < 64 { t_len - nl } else { 64 };
            prefetch_chunk!(nl, nv);
        }

        // 4. O = (g_exp * s_scale) * (Q @ s_H_old) + P @ vd -> FP32 o_f32
        let mut o_acc = Mma8::zero();
        if cta_has_h {
            let mut o_acc1 = Mma8::zero();
            let mut k_off = 0usize;
            while k_off < 128 {
                let qa = *(s_q.add((sb + mma_row) * 136 + k_off) as *const [u32; 4]);
                let hb0 = *(s_h.add((k_off + vk) * 40 + vn_col) as *const [u32; 2]);
                let hb1 = *(s_h.add((k_off + 4 + vk) * 40 + vn_col) as *const [u32; 2]);
                o_acc.mma_rr(qa[0], qa[1], hb0[0], hb0[1]);
                o_acc1.mma_rr(qa[2], qa[3], hb1[0], hb1[1]);
                k_off += 8;
            }
            o_acc.add_acc(&o_acc1);
            let sge0 = *s_gexp.add(sr0) * s_sc;
            let sge2 = *s_gexp.add(sr2) * s_sc;
            o_acc.v0 *= sge0; o_acc.v1 *= sge0; o_acc.v4 *= sge0; o_acc.v5 *= sge0;
            o_acc.v2 *= sge2; o_acc.v3 *= sge2; o_acc.v6 *= sge2; o_acc.v7 *= sge2;
        }
        {
            let mut o_p1 = Mma8::zero();
            let mut k_off = 0usize;
            while k_off < 64 {
                let pa = *(s_ap.add((sb + mma_row) * 72 + k_off) as *const [u32; 4]);
                let vdb0 = *(s_vd.add((k_off + vk) * 40 + vn_col) as *const [u32; 2]);
                let vdb1 = *(s_vd.add((k_off + 4 + vk) * 40 + vn_col) as *const [u32; 2]);
                o_acc.mma_rr(pa[0], pa[1], vdb0[0], vdb0[1]);
                o_p1.mma_rr(pa[2], pa[3], vdb1[0], vdb1[1]);
                k_off += 8;
            }
            o_acc.add_acc(&o_p1);
        }
        let emit_o2 = |sr: usize, cb_off: usize, v0: f32, v1: f32| {
            if (sr as i32) < valid_len {
                stcs_u2(
                    o_f32.add((vh_tok_base + sr) * 128 + col_start + cb_off) as *mut u32,
                    [v0.to_bits(), v1.to_bits()],
                );
            }
        };
        emit_o2(sr0, c_b + 0, o_acc.v0, o_acc.v1);
        emit_o2(sr2, c_b + 0, o_acc.v2, o_acc.v3);
        emit_o2(sr0, c_b + 4, o_acc.v4, o_acc.v5);
        emit_o2(sr2, c_b + 4, o_acc.v6, o_acc.v7);

        // H_new = g_last * H_old + K^T @ vn via MMA_884_CR (ZERO K transpose!)
        let g_last = *s_gexp.add(63);
        h0.scale(g_last);
        h1.scale(g_last);
        {
            let mut k_off = 0usize;
            while k_off < 64 {
                let vnb = *(s_v.add((k_off + vk) * 40 + vn_col) as *const [u32; 2]);
                let ka0 = *(s_k.add((k_off + vk) * 136 + kb0) as *const [u32; 2]);
                let ka1 = *(s_k.add((k_off + vk) * 136 + kb1) as *const [u32; 2]);
                h0.mma_cr(ka0[0], ka0[1], vnb[0], vnb[1]);
                h1.mma_cr(ka1[0], ka1[1], vnb[0], vnb[1]);
                k_off += 4;
            }
        }
        if i_s + 1 < num_iters {
            let qm_n = quad_reduce_max_abs(fmax_f32(h0.max_abs(), h1.max_abs()));
            if (lane & 19) == 0 {
                *warp_max.add(warp * 4 + quad) = qm_n;
            }
            bar_sync(); // Barrier #4 before next chunk overwrites smem!
        }
        i_s += 1;
    }

    // Persist final FP32 state S[128, 32] back to HBM once (`StateVK`: st_head[gc * 128 + kr])!
    let store_h_tile = |acc: &Mma8, kb: usize| {
        let kr0 = kb + r_off;
        let kr2 = kr0 + 2;
        let wr = |kr: usize, vc: usize, val: f32| {
            *st_head.add((col_start + vc) * 128 + kr) = val;
        };
        wr(kr0, c_b + 0, acc.v0); wr(kr0, c_b + 1, acc.v1);
        wr(kr2, c_b + 0, acc.v2); wr(kr2, c_b + 1, acc.v3);
        wr(kr0, c_b + 4, acc.v4); wr(kr0, c_b + 5, acc.v5);
        wr(kr2, c_b + 4, acc.v6); wr(kr2, c_b + 5, acc.v7);
    };
    store_h_tile(&h0, warp * 16);
    store_h_tile(&h1, warp * 16 + 8);
}

/// Kernel 4: Gated RMSNorm from FP32 `o_f32[Hv, T, 128]` -> FP16 `y_out[T, Hv, 128]`.
/// Gate = `sigmoid(z)` (Qwen4 `output_gate_type = "sigmoid"`!).
/// Grid: (Hv, T, 1), Block: (128, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_chunk_gated_rmsnorm_f16(
    o_f32: *const f32,    // [Hv, T, 128] f32
    z: *const u16,        // [T, z_stride] f16 (point to qkvzab + 4096)
    norm_w: *const u16,   // [128] f16
    y_out: *mut u16,      // [T, Hv * 128] f16
    t_len: i32,
    hv_local: i32,
    z_stride_in: i32,     // 6176
    eps: f32,
) {
    let hv = ctaid_x() as usize;
    let tok = ctaid_y() as usize;
    let d = tid_x() as usize;
    let warp = d >> 5;
    let lane = d & 31;
    let smem = dyn_smem_ptr() as *mut f32;

    let yv = *o_f32.add((hv * (t_len as usize) + tok) * 128 + d);
    let zv = cvt_f16_to_f32(*z.add(tok * (z_stride_in as usize) + hv * 128 + d));
    let wv = cvt_f16_to_f32(*norm_w.add(d));

    let ss = warp_reduce_sum(yv * yv);
    if lane == 0 {
        *smem.add(warp) = ss;
    }
    bar_sync();
    let inv = rsqrt_f32((*smem + *smem.add(1) + *smem.add(2) + *smem.add(3)) * (1.0 / 128.0) + eps);
    *y_out.add((tok * (hv_local as usize) + hv) * 128 + d) = cvt_f32_to_f16(yv * inv * wv * fast_sigmoid(zv));
}
