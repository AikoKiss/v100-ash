//! Pure-Rust Volta SM70 Kernels for `hs-decide-1-flash` (`Qwen3.5-0.8B` single-pass slot classifier).
//! Zero C/C++, zero Python/PyTorch, exact GemmaRMSNorm (+1), partial NeoX RoPE (rotary_dim=64),
//! causal gated GQA FlashAttention (Hq=8, Hkv=2, D=256), and GDN SiLU-gated RMSNorm!

use crate::sm70_intrinsics::*;

/// Reduce sum of squares across 256 threads (8 warps) using `SMEM[8]` f32.
#[inline(always)]
unsafe fn reduce_invrms_1024(
    v0: f32,
    v1: f32,
    v2: f32,
    v3: f32,
    tid: usize,
    s_red: *mut f32,
    eps: f32,
) -> f32 {
    let warp = tid >> 5;
    let lane = tid & 31;
    let ss = warp_reduce_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    if lane == 0 {
        *s_red.add(warp) = ss;
    }
    bar_sync();
    let tot = *s_red
        + *s_red.add(1)
        + *s_red.add(2)
        + *s_red.add(3)
        + *s_red.add(4)
        + *s_red.add(5)
        + *s_red.add(6)
        + *s_red.add(7);
    rsqrt_f32(tot * (1.0f32 / 1024.0f32) + eps)
}

/// Bounds-checked 128-bit embedding lookup `[vocab, 1024]` f16.
/// Grid: (T, 1, 1), Block: (128, 1, 1) (any block >= 128 safe).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q35_embed_lookup_f16(
    token_ids: *const i32,
    tok_emb: *const u32, // [vocab, 512] u32 (= [vocab, 1024] f16)
    out: *mut u32,       // [T, 512] u32
    t_len: i32,
    vocab_size: i32,
) {
    let row = ctaid_x() as i32;
    let tid = tid_x() as usize;
    if row >= t_len || tid >= 128 {
        return;
    }
    let raw_tok = *token_ids.add(row as usize);
    let vals = if raw_tok >= 0 && raw_tok < vocab_size {
        ldg_u4(tok_emb.add((raw_tok as usize) * 512 + tid * 4))
    } else {
        [0u32; 4]
    };
    stg_u4(out.add((row as usize) * 512 + tid * 4), vals);
}

/// Fused residual add (in-place on `h_io` if `delta` non-null) + GemmaRMSNorm (`1 + w`, H=1024) -> `norm_out`.
/// Grid: (T, 1, 1), Block: (256, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q35_residual_gemma_rmsnorm_f16(
    h_io: *mut u32,      // [T, 512] u32 (= [T, 1024] f16)
    delta: *const u32,   // [T, 512] u32 (or null)
    norm_w: *const u32,  // [512] u32
    norm_out: *mut u32,  // [T, 512] u32
    t_len: i32,
    eps: f32,
) {
    let row = ctaid_x() as i32;
    if row >= t_len {
        return;
    }
    let tid = tid_x() as usize;
    let off = (row as usize) * 512 + tid * 2;
    let hv = ldg_u2(h_io.add(off));
    let (mut v0, mut v1) = cvt_f16x2_to_f32x2(hv[0]);
    let (mut v2, mut v3) = cvt_f16x2_to_f32x2(hv[1]);
    if !delta.is_null() {
        let dv = ldg_u2(delta.add(off));
        let (d0, d1) = cvt_f16x2_to_f32x2(dv[0]);
        let (d2, d3) = cvt_f16x2_to_f32x2(dv[1]);
        v0 += d0;
        v1 += d1;
        v2 += d2;
        v3 += d3;
        let nh0 = cvt_f32x2_to_f16x2(v0, v1);
        let nh1 = cvt_f32x2_to_f16x2(v2, v3);
        stg_u2(h_io.add(off), [nh0, nh1]);
        // Re-convert from rounded FP16 residual for bit-exact parity with PyTorch/FP16 residual stream
        let (r0, r1) = cvt_f16x2_to_f32x2(nh0);
        let (r2, r3) = cvt_f16x2_to_f32x2(nh1);
        v0 = r0; v1 = r1; v2 = r2; v3 = r3;
    }
    let s_red = dyn_smem_ptr() as *mut f32;
    let inv = reduce_invrms_1024(v0, v1, v2, v3, tid, s_red, eps);
    let wv = ldg_u2(norm_w.add(tid * 2));
    let (w0, w1) = cvt_f16x2_to_f32x2(wv[0]);
    let (w2, w3) = cvt_f16x2_to_f32x2(wv[1]);
    stg_u2(
        norm_out.add(off),
        [
            cvt_f32x2_to_f16x2(v0 * inv * (1.0f32 + w0), v1 * inv * (1.0f32 + w1)),
            cvt_f32x2_to_f16x2(v2 * inv * (1.0f32 + w2), v3 * inv * (1.0f32 + w3)),
        ],
    );
}

/// GDN output RMSNormGated with **SiLU** gate (`y * rsqrt(ms + eps) * w * silu(z)`).
/// Qwen3.5-0.8B uses `silu(z)` (NOT `sigmoid(z)` like Qwen4!).
/// Grid: (Hv, T, 1), Block: (128, 1, 1), smem: 16 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q35_gdn_chunk_silu_rmsnorm_f16(
    o_f32: *const f32,  // [Hv, T, 128] f32
    z: *const u16,      // [T, z_stride_in] f16 (point to qkvzab + 6144)
    norm_w: *const u16, // [128] f16 (standard weight, NOT +1!)
    y_out: *mut u16,    // [T, Hv * 128] f16
    t_len: i32,
    hv_local: i32,
    z_stride_in: i32,
    eps: f32,
) {
    let hv = ctaid_x() as usize;
    let tok = ctaid_y() as usize;
    if tok >= (t_len as usize) || hv >= (hv_local as usize) {
        return;
    }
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
    let inv = rsqrt_f32((*smem + *smem.add(1) + *smem.add(2) + *smem.add(3)) * (1.0f32 / 128.0f32) + eps);
    *y_out.add((tok * (hv_local as usize) + hv) * 128 + d) =
        cvt_f32_to_f16(yv * inv * wv * fast_silu(zv));
}

/// Wave 5 Zero-Barrier Warp-Vectorized SiLU-Gated RMSNorm for Qwen3.5-0.8B GDN:
/// 1 warp (32 lanes x 4 elems) per `(hv, tok)`, ZERO `bar_sync()`, ZERO SMEM, 128-bit `ldg_u4` / 64-bit `ldg_u2`+`stg_u2`!
/// Grid: (Hv, (T + 3) / 4, 1), Block: (128, 1, 1), smem: 0 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q35_gdn_chunk_silu_rmsnorm_v2_f16(
    o_f32: *const f32,  // [Hv, T, 128] f32
    z: *const u16,      // [T, z_stride_in] f16
    norm_w: *const u16, // [128] f16 (standard weight, NOT +1!)
    y_out: *mut u16,    // [T, Hv * 128] f16
    t_len: i32,
    hv_local: i32,
    z_stride_in: i32,
    eps: f32,
) {
    let hv = ctaid_x() as usize;
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let tok = (ctaid_y() as usize) * 4 + warp;
    if tok >= (t_len as usize) || hv >= (hv_local as usize) {
        return;
    }
    let d4 = lane * 4;
    let ov = ldg_u4(o_f32.add((hv * (t_len as usize) + tok) * 128 + d4) as *const u32);
    let y0 = f32::from_bits(ov[0]);
    let y1 = f32::from_bits(ov[1]);
    let y2 = f32::from_bits(ov[2]);
    let y3 = f32::from_bits(ov[3]);

    let zv = ldg_u2(z.add(tok * (z_stride_in as usize) + hv * 128 + d4) as *const u32);
    let wv = ldg_u2(norm_w.add(d4) as *const u32);

    let ss = warp_reduce_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
    let inv = rsqrt_f32(ss * (1.0f32 / 128.0f32) + eps);

    let (z0, z1) = cvt_f16x2_to_f32x2(zv[0]);
    let (z2, z3) = cvt_f16x2_to_f32x2(zv[1]);
    let (w0, w1) = cvt_f16x2_to_f32x2(wv[0]);
    let (w2, w3) = cvt_f16x2_to_f32x2(wv[1]);

    let out_p = [
        cvt_f32x2_to_f16x2(y0 * inv * w0 * fast_silu(z0), y1 * inv * w1 * fast_silu(z1)),
        cvt_f32x2_to_f16x2(y2 * inv * w2 * fast_silu(z2), y3 * inv * w3 * fast_silu(z3)),
    ];
    stg_u2(y_out.add((tok * (hv_local as usize) + hv) * 128 + d4) as *mut u32, out_p);
}

/// De-interleave `qkv [T, 5120]`, apply GemmaRMSNorm (+1) on Q & K, apply partial NeoX RoPE (`rotary_dim=64`),
/// and write `q_out [T, 8, 256]`, `gate_out [T, 8, 256]`, `k_cache [kv_len, 2, 256]`, `v_cache [kv_len, 2, 256]`.
/// Grid: (T, 10, 1) where `by = 0..7` -> Q+gate head, `by = 8..9` -> K+V head. Block: (256, 1, 1), smem: 1056 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q35_qk_norm_partial_rope_f16(
    qkv: *const u16,       // [T, 5120] f16
    q_norm_w: *const u16,  // [256] f16
    k_norm_w: *const u16,  // [256] f16
    inv_freqs: *const f32, // [32] f32 (rotary_dim=64, theta=1e7)
    q_out: *mut u16,       // [T, 2048] f16
    gate_out: *mut u16,    // [T, 2048] f16
    k_cache: *mut u16,     // [max_kv, 512] f16
    v_cache: *mut u16,     // [max_kv, 512] f16
    t_len: i32,
    start_pos: i32,
    eps: f32,
) {
    let tok = ctaid_x() as i32;
    if tok >= t_len {
        return;
    }
    let h = ctaid_y() as usize; // 0..9
    let d = tid_x() as usize;   // 0..255
    let warp = d >> 5;
    let lane = d & 31;
    let s_red = dyn_smem_ptr() as *mut f32;
    let s_norm = s_red.add(8);
    let tu = tok as usize;

    if h < 8 {
        let src = qkv.add(tu * 5120 + h * 512);
        let qv = cvt_f16_to_f32(*src.add(d));
        let gv = *src.add(256 + d);
        *gate_out.add(tu * 2048 + h * 256 + d) = gv;

        let ss = warp_reduce_sum(qv * qv);
        if lane == 0 {
            *s_red.add(warp) = ss;
        }
        bar_sync();
        let tot = *s_red + *s_red.add(1) + *s_red.add(2) + *s_red.add(3)
            + *s_red.add(4) + *s_red.add(5) + *s_red.add(6) + *s_red.add(7);
        let inv = rsqrt_f32(tot * (1.0f32 / 256.0f32) + eps);
        let qn = qv * inv * (1.0f32 + cvt_f16_to_f32(*q_norm_w.add(d)));
        if d < 64 {
            *s_norm.add(d) = qn;
        }
        bar_sync();

        let out_v = if d < 32 {
            let pos = (start_pos + tok) as f32;
            let (si, co) = sin_cos_f32(pos * *inv_freqs.add(d));
            qn * co - *s_norm.add(d + 32) * si
        } else if d < 64 {
            let pos = (start_pos + tok) as f32;
            let (si, co) = sin_cos_f32(pos * *inv_freqs.add(d - 32));
            qn * co + *s_norm.add(d - 32) * si
        } else {
            qn
        };
        *q_out.add(tu * 2048 + h * 256 + d) = cvt_f32_to_f16(out_v);
    } else {
        let kh = h - 8;
        let k_pos = (start_pos + tok) as usize;
        let src_k = qkv.add(tu * 5120 + 4096 + kh * 256);
        let src_v = qkv.add(tu * 5120 + 4608 + kh * 256);
        *v_cache.add(k_pos * 512 + kh * 256 + d) = *src_v.add(d);

        let kv = cvt_f16_to_f32(*src_k.add(d));
        let ss = warp_reduce_sum(kv * kv);
        if lane == 0 {
            *s_red.add(warp) = ss;
        }
        bar_sync();
        let tot = *s_red + *s_red.add(1) + *s_red.add(2) + *s_red.add(3)
            + *s_red.add(4) + *s_red.add(5) + *s_red.add(6) + *s_red.add(7);
        let inv = rsqrt_f32(tot * (1.0f32 / 256.0f32) + eps);
        let kn = kv * inv * (1.0f32 + cvt_f16_to_f32(*k_norm_w.add(d)));
        if d < 64 {
            *s_norm.add(d) = kn;
        }
        bar_sync();

        let out_v = if d < 32 {
            let pos = (start_pos + tok) as f32;
            let (si, co) = sin_cos_f32(pos * *inv_freqs.add(d));
            kn * co - *s_norm.add(d + 32) * si
        } else if d < 64 {
            let pos = (start_pos + tok) as f32;
            let (si, co) = sin_cos_f32(pos * *inv_freqs.add(d - 32));
            kn * co + *s_norm.add(d - 32) * si
        } else {
            kn
        };
        *k_cache.add(k_pos * 512 + kh * 256 + d) = cvt_f32_to_f16(out_v);
    }
}

/// Causal GQA FlashAttention for short sequences (`t_len <= 16`) with fused sigmoid output gate (`Hq=8, Hkv=2, D=256`).
/// Grid: (ceil(t_len / 4), 8, 1), Block: (128, 1, 1), smem: 16384 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q35_causal_flash_attn_gated_f16(
    q_in: *const u32,    // [t_len, 1024] u32 (= [t_len, 8, 256] f16)
    gate_in: *const u32, // [t_len, 1024] u32
    k_cache: *const u32, // [max_kv, 256] u32 (= [max_kv, 2, 256] f16)
    v_cache: *const u32, // [max_kv, 256] u32
    out: *mut u32,       // [t_len, 1024] u32
    t_len: i32,
    start_pos: i32,
) {
    if t_len <= 0 || start_pos < 0 {
        return;
    }
    let q_tile = ctaid_x() as usize;
    let q_head = ctaid_y() as usize; // 0..7
    let kv_head = q_head >> 2;       // 0..1
    let tid = tid_x() as usize;
    let warp = tid >> 5;             // 0..3
    let lane = tid & 31;             // 0..31

    let tu = t_len as usize;
    let q_rel = q_tile * 4 + warp;
    let valid_q = q_rel < tu;
    let q_abs = (start_pos as usize) + q_rel;

    let mut q = [0.0f32; 8];
    if valid_q {
        let qv = ldg_u4(q_in.add(q_rel * 1024 + q_head * 128 + lane * 4));
        let (a0, a1) = cvt_f16x2_to_f32x2(qv[0]);
        let (a2, a3) = cvt_f16x2_to_f32x2(qv[1]);
        let (a4, a5) = cvt_f16x2_to_f32x2(qv[2]);
        let (a6, a7) = cvt_f16x2_to_f32x2(qv[3]);
        q = [
            a0 * 0.0625f32, a1 * 0.0625f32, a2 * 0.0625f32, a3 * 0.0625f32,
            a4 * 0.0625f32, a5 * 0.0625f32, a6 * 0.0625f32, a7 * 0.0625f32,
        ];
    }

    let q_max_abs = (start_pos as usize) + if q_tile * 4 + 3 < tu { q_tile * 4 + 3 } else { tu - 1 };
    let k_total = q_max_abs + 1;

    let s_k = dyn_smem_ptr() as *mut u32; // [16, 128] u32 = 8192 B
    let s_v = s_k.add(2048);              // [16, 128] u32 = 8192 B

    let mut m_run = -1.0e30f32;
    let mut l_run = 0.0f32;
    let mut o = [0.0f32; 8];

    let load_row = tid >> 5;
    let load_col4 = (tid & 31) * 4;

    let mut k0 = 0usize;
    while k0 < k_total {
        let k_cnt = if k_total - k0 < 16 { k_total - k0 } else { 16 };
        let mut r = load_row;
        while r < 16 {
            if r < k_cnt {
                let kv_off = (k0 + r) * 256 + kv_head * 128 + load_col4;
                let dst = r * 128 + load_col4;
                let dst_b = (dst * 4) as u32;
                sts_u4(smem_base_u32() + dst_b, ldg_u4(k_cache.add(kv_off)));
                sts_u4(smem_base_u32() + 8192 + dst_b, ldg_u4(v_cache.add(kv_off)));
            }
            r += 4;
        }
        bar_sync();

        if valid_q {
            let max_j = if q_abs >= k0 {
                let d = q_abs - k0 + 1;
                if d < k_cnt { d } else { k_cnt }
            } else {
                0
            };
            let mut j = 0usize;
            while j < max_j {
                let off = j * 128 + lane * 4;
                let kw = [
                    *s_k.add(off),
                    *s_k.add(off + 1),
                    *s_k.add(off + 2),
                    *s_k.add(off + 3),
                ];
                let (k0v, k1v) = cvt_f16x2_to_f32x2(kw[0]);
                let (k2v, k3v) = cvt_f16x2_to_f32x2(kw[1]);
                let (k4v, k5v) = cvt_f16x2_to_f32x2(kw[2]);
                let (k6v, k7v) = cvt_f16x2_to_f32x2(kw[3]);
                let partial = q[0] * k0v + q[1] * k1v + q[2] * k2v + q[3] * k3v
                    + q[4] * k4v + q[5] * k5v + q[6] * k6v + q[7] * k7v;
                let dot = warp_reduce_sum(partial);
                let m_new = fmax_f32(m_run, dot);
                let alpha = fast_exp(m_run - m_new);
                let p = fast_exp(dot - m_new);

                let vw = [
                    *s_v.add(off),
                    *s_v.add(off + 1),
                    *s_v.add(off + 2),
                    *s_v.add(off + 3),
                ];
                let (v0, v1) = cvt_f16x2_to_f32x2(vw[0]);
                let (v2, v3) = cvt_f16x2_to_f32x2(vw[1]);
                let (v4, v5) = cvt_f16x2_to_f32x2(vw[2]);
                let (v6, v7) = cvt_f16x2_to_f32x2(vw[3]);
                o[0] = o[0] * alpha + p * v0;
                o[1] = o[1] * alpha + p * v1;
                o[2] = o[2] * alpha + p * v2;
                o[3] = o[3] * alpha + p * v3;
                o[4] = o[4] * alpha + p * v4;
                o[5] = o[5] * alpha + p * v5;
                o[6] = o[6] * alpha + p * v6;
                o[7] = o[7] * alpha + p * v7;
                l_run = l_run * alpha + p;
                m_run = m_new;
                j += 1;
            }
        }
        bar_sync();
        k0 += 16;
    }

    if valid_q {
        let inv_l = 1.0f32 / fmax_f32(l_run, 1.0e-30f32);
        let goff = q_rel * 1024 + q_head * 128 + lane * 4;
        let gv = ldg_u4(gate_in.add(goff));
        let (g0, g1) = cvt_f16x2_to_f32x2(gv[0]);
        let (g2, g3) = cvt_f16x2_to_f32x2(gv[1]);
        let (g4, g5) = cvt_f16x2_to_f32x2(gv[2]);
        let (g6, g7) = cvt_f16x2_to_f32x2(gv[3]);
        let packed = [
            cvt_f32x2_to_f16x2(o[0] * inv_l * fast_sigmoid(g0), o[1] * inv_l * fast_sigmoid(g1)),
            cvt_f32x2_to_f16x2(o[2] * inv_l * fast_sigmoid(g2), o[3] * inv_l * fast_sigmoid(g3)),
            cvt_f32x2_to_f16x2(o[4] * inv_l * fast_sigmoid(g4), o[5] * inv_l * fast_sigmoid(g5)),
            cvt_f32x2_to_f16x2(o[6] * inv_l * fast_sigmoid(g6), o[7] * inv_l * fast_sigmoid(g7)),
        ];
        stg_u4(out.add(goff), packed);
    }
}

/// Vectorized 128-bit Dense SwiGLU on `[T, 7168]` f16 (`[gate(3584), up(3584)]`) -> `[T, 3584]` f16.
/// `3584 / 8 = 448 = 2 * 224` (7x fewer CTAs, 8x wider 128-bit memory transactions!).
/// Grid: (T, 2, 1), Block: (224, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q35_swiglu_f16(
    gu: *const u16,
    out: *mut u16,
    t_len: i32,
) {
    let row = ctaid_x() as i32;
    let col8 = ((ctaid_y() * 224 + tid_x()) as usize) * 8;
    if row >= t_len || col8 >= 3584 {
        return;
    }
    let ru = row as usize;
    let gv = ldg_u4(gu.add(ru * 7168 + col8) as *const u32);
    let uv = ldg_u4(gu.add(ru * 7168 + 3584 + col8) as *const u32);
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
    stg_u4(out.add(ru * 3584 + col8) as *mut u32, packed);
}

/// Gather question slot rows (`slot_pos[0..num_q]`), optionally fuse final-layer `delta` residual add,
/// apply final GemmaRMSNorm (`+1, H=1024`), and write `[num_q, 1024]` f16 to `out`.
/// Eliminates the redundant full-chunk `res_gemma_norm` pass on the final chunk!
/// Grid: (num_q, 1, 1), Block: (256, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q35_gather_gemma_rmsnorm_f16(
    hidden: *const u32,    // [T, 512] u32
    delta: *const u32,     // [T, 512] u32 (optional final-layer MLP residual, or null)
    slot_pos: *const i32,  // [num_q] local indices into chunk
    norm_w: *const u32,    // [512] u32
    out: *mut u32,         // [num_q, 512] u32
    num_q: i32,
    t_len: i32,
    eps: f32,
) {
    let qi = ctaid_x() as i32;
    if qi >= num_q {
        return;
    }
    let raw_row = *slot_pos.add(qi as usize);
    if raw_row < 0 || raw_row >= t_len {
        return;
    }
    let tid = tid_x() as usize;
    let src_off = (raw_row as usize) * 512 + tid * 2;
    let hv = ldg_u2(hidden.add(src_off));
    let (mut v0, mut v1) = cvt_f16x2_to_f32x2(hv[0]);
    let (mut v2, mut v3) = cvt_f16x2_to_f32x2(hv[1]);
    if !delta.is_null() {
        let dv = ldg_u2(delta.add(src_off));
        let (d0, d1) = cvt_f16x2_to_f32x2(dv[0]);
        let (d2, d3) = cvt_f16x2_to_f32x2(dv[1]);
        let nh0 = cvt_f32x2_to_f16x2(v0 + d0, v1 + d1);
        let nh1 = cvt_f32x2_to_f16x2(v2 + d2, v3 + d3);
        let (r0, r1) = cvt_f16x2_to_f32x2(nh0);
        let (r2, r3) = cvt_f16x2_to_f32x2(nh1);
        v0 = r0; v1 = r1; v2 = r2; v3 = r3;
    }
    let s_red = dyn_smem_ptr() as *mut f32;
    let inv = reduce_invrms_1024(v0, v1, v2, v3, tid, s_red, eps);
    let wv = ldg_u2(norm_w.add(tid * 2));
    let (w0, w1) = cvt_f16x2_to_f32x2(wv[0]);
    let (w2, w3) = cvt_f16x2_to_f32x2(wv[1]);
    let dst_off = (qi as usize) * 512 + tid * 2;
    stg_u2(
        out.add(dst_off),
        [
            cvt_f32x2_to_f16x2(v0 * inv * (1.0f32 + w0), v1 * inv * (1.0f32 + w1)),
            cvt_f32x2_to_f16x2(v2 * inv * (1.0f32 + w2), v3 * inv * (1.0f32 + w3)),
        ],
    );
}

/// 1-warp-per-class exact FP32 classifier dot product: `[num_q, 1024] f16 x [num_cls, 1024]^T f16 -> [num_q, num_cls] f32`.
/// 8 warps = 8 classes/CTA, 128-bit `ldg_u4`/`ldcs_u4` loads, zero `bar_sync()`, zero SMEM!
/// Grid: ((num_cls + 7) / 8, num_q, 1), Block: (256, 1, 1), smem: 0 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q35_classify_f32(
    slot_h: *const u32, // [num_q, 512] u32 (= 1024 f16)
    cls_w: *const u32,  // [num_cls, 512] u32
    logits: *mut f32,   // [num_q, num_cls] f32
    num_q: i32,
    num_cls: i32,
) {
    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let c = (ctaid_x() as usize) * 8 + warp;
    let q = ctaid_y() as i32;
    if q >= num_q || (c as i32) >= num_cls {
        return;
    }
    let h_base = slot_h.add((q as usize) * 512);
    let w_base = cls_w.add(c * 512);

    let mut acc = 0.0f32;
    let mut it = 0usize;
    while it < 4 {
        let off = it * 128 + lane * 4;
        let hv = ldg_u4(h_base.add(off));
        let wv = ldcs_u4(w_base.add(off));
        acc = dot2_f16x2_f32(hv[0], wv[0], acc);
        acc = dot2_f16x2_f32(hv[1], wv[1], acc);
        acc = dot2_f16x2_f32(hv[2], wv[2], acc);
        acc = dot2_f16x2_f32(hv[3], wv[3], acc);
        it += 1;
    }
    let tot = warp_reduce_sum(acc);
    if lane == 0 {
        *logits.add((q as usize) * (num_cls as usize) + c) = tot;
    }
}

/// Pure-Rust Volta SM70 HMMA.884 Gated Causal FlashAttention for Qwen3.5-0.8B (`D=256, Hq=8, Hkv=2, BM=16, BN=32`).
/// Padded `528`-byte Q/KV stride + `80`-byte P stride (0 bank conflicts) + all 4 warps active in `Q@K^T` (2x Tensor Core utilization!).
/// `28,864 B` SMEM <= 32 KiB -> preserves 3 CTAs/SM occupancy in 96 KiB SMEM!
/// Grid: (ceil(t_len / 16), 8, 1), Block: (128, 1, 1), smem: 28864 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn q35_causal_flash_attn_gated_hmma_f16(
    q_in: *const u16,    // [t_len, 8, 256] f16
    gate_in: *const u16, // [t_len, 8, 256] f16
    k_cache: *const u16, // [max_kv, 2, 256] f16
    v_cache: *const u16, // [max_kv, 2, 256] f16
    out: *mut u16,       // [t_len, 8, 256] f16
    t_len: i32,
    start_pos: i32,
) {
    let qi0 = (ctaid_x() * 16) as i32;
    if qi0 >= t_len || t_len <= 0 { return; }
    let h = ctaid_y() as usize; // 0..7
    let kvh = h >> 2;           // 0..1
    let tid = tid_x();
    let hw = tid >> 5;          // 0..3
    let lane = tid & 31;
    let q_scale = 0.0625f32;    // 1 / sqrt(256)

    const QKV_STRIDE_B: u32 = 528; // 264 f16 (256 + 8 pad)
    const P_STRIDE_B: u32 = 80;    // 40 f16 (32 + 8 pad)

    // SMEM layout (28,864 B <= 32 KiB -> 3 CTAs/SM in 96 KiB SMEM!):
    //   s_q[16][264]  f16 =  8448 B @ 0
    //   s_kv[32][264] f16 = 16896 B @ 8448
    //   s_s[16][32]   f32 =  2048 B @ 25344
    //   s_p[16][40]   f16 =  1280 B @ 27392
    //   s_m[16]       f32 =    64 B @ 28672
    //   s_l[16]       f32 =    64 B @ 28736
    //   s_alpha[16]   f32 =    64 B @ 28800
    let sb = smem_base_u32();
    let s_q = sb;
    let s_kv = sb + 8448;
    let s_s = sb + 25344;
    let s_p = sb + 27392;
    let s_m = sb + 28672;
    let s_l = sb + 28736;
    let s_alpha = sb + 28800;

    if tid < 16 {
        sts_f32(s_m + tid * 4, -1.0e30);
        sts_f32(s_l + tid * 4, 0.0);
        sts_f32(s_alpha + tid * 4, 1.0);
    }

    let mut iq = 0u32;
    while iq < 4 {
        let idx = tid + iq * 128;
        let r = idx >> 5;
        let c8 = idx & 31;
        let qi = qi0 + (r as i32);
        let qv = if qi < t_len {
            ldg_u4(q_in.add(((qi as usize) * 8 + h) * 256 + ((c8 * 8) as usize)) as *const u32)
        } else {
            [0u32; 4]
        };
        sts_u4(s_q + r * QKV_STRIDE_B + c8 * 16, qv);
        iq += 1;
    }
    bar_sync();

    let max_q_rel = if qi0 + 15 < t_len { qi0 + 15 } else { t_len - 1 };
    let max_p = start_pos + max_q_rel;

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
        let mut ik = 0u32;
        while ik < 8 {
            let idx = tid + ik * 128;
            let kr = idx >> 5;
            let kc8 = idx & 31;
            let kp = kv_b + (kr as i32);
            let kv = if kp <= max_p {
                ldg_u4(k_cache.add(((kp as usize) * 2 + kvh) * 256 + ((kc8 * 8) as usize)) as *const u32)
            } else {
                [0u32; 4]
            };
            sts_u4(s_kv + kr * QKV_STRIDE_B + kc8 * 16, kv);
            ik += 1;
        }
        bar_sync();

        // Q@K^T: ALL 4 warps active! (hw & 1 -> N half 0/16, hw >> 1 -> K half 0..256B / 256..512B)
        {
            let n0 = (hw & 1) * 16;
            let k_half_b = (hw >> 1) * 256;
            let a_rb = s_q + a_frag_row * QKV_STRIDE_B + k_half_b;
            let b_rb = s_kv + (n0 + b_frag_row) * QKV_STRIDE_B + k_half_b;
            let mut s_acc = [0.0f32; 8];
            let mut kk_b = 0u32;
            while kk_b < 256 {
                let av = lds_u4(a_rb + kk_b);
                let bv = lds_u4(b_rb + kk_b);
                s_acc = mma_m8n8k4_row_col_f32(av[0], av[1], bv[0], bv[1], s_acc);
                s_acc = mma_m8n8k4_row_col_f32(av[2], av[3], bv[2], bv[3], s_acc);
                kk_b += 16;
            }
            let r0 = qp_m + r_off; let r1 = r0 + 2;
            let c0 = n0 + qp_n + c_off;
            if hw < 2 {
                sts_f32(s_s + (r0 * 32 + c0) * 4, s_acc[0]);
                sts_f32(s_s + (r0 * 32 + c0 + 1) * 4, s_acc[1]);
                sts_f32(s_s + (r0 * 32 + c0 + 4) * 4, s_acc[4]);
                sts_f32(s_s + (r0 * 32 + c0 + 5) * 4, s_acc[5]);
                sts_f32(s_s + (r1 * 32 + c0) * 4, s_acc[2]);
                sts_f32(s_s + (r1 * 32 + c0 + 1) * 4, s_acc[3]);
                sts_f32(s_s + (r1 * 32 + c0 + 4) * 4, s_acc[6]);
                sts_f32(s_s + (r1 * 32 + c0 + 5) * 4, s_acc[7]);
            }
            bar_sync();
            if hw >= 2 {
                macro_rules! add_scale {
                    ($off:expr, $val:expr) => {{
                        let addr = s_s + ($off) * 4;
                        sts_f32(addr, (lds_f32(addr) + $val) * q_scale);
                    }};
                }
                add_scale!(r0 * 32 + c0, s_acc[0]);
                add_scale!(r0 * 32 + c0 + 1, s_acc[1]);
                add_scale!(r0 * 32 + c0 + 4, s_acc[4]);
                add_scale!(r0 * 32 + c0 + 5, s_acc[5]);
                add_scale!(r1 * 32 + c0, s_acc[2]);
                add_scale!(r1 * 32 + c0 + 1, s_acc[3]);
                add_scale!(r1 * 32 + c0 + 4, s_acc[6]);
                add_scale!(r1 * 32 + c0 + 5, s_acc[7]);
            }
        }
        bar_sync();

        // Online causal softmax (4 warps x 4 rows = 16 rows, paired 32-bit `s_p` store)
        {
            let mut rr = 0u32;
            while rr < 4 {
                let row = hw * 4 + rr;
                let qi = qi0 + (row as i32);
                let pos_r = if qi < t_len { start_pos + qi } else { -1 };
                let kp = kv_b + (lane as i32);
                let sc = if pos_r >= 0 && kp <= pos_r { lds_f32(s_s + (row * 32 + lane) * 4) } else { -1.0e30 };
                let row_max = warp_reduce_max(sc);
                let old_m = lds_f32(s_m + row * 4);
                let new_m = fmax_f32(old_m, row_max);
                let alpha = fast_exp(old_m - new_m);
                let pr = if pos_r >= 0 && kp <= pos_r { fast_exp(sc - new_m) } else { 0.0 };
                let l_sum = warp_reduce_sum(pr);
                let pr_peer = shfl_bfly_f32(pr, 1);
                if (lane & 1) == 0 {
                    sts_u32(s_p + row * P_STRIDE_B + lane * 2, cvt_f32x2_to_f16x2(pr, pr_peer));
                }
                if lane == 0 {
                    sts_f32(s_m + row * 4, new_m);
                    sts_f32(s_l + row * 4, lds_f32(s_l + row * 4) * alpha + l_sum);
                    sts_f32(s_alpha + row * 4, alpha);
                }
                rr += 1;
            }
        }

        // All warps finished reading s_kv (K) before bar_sync() after Q@K^T; load V directly into s_kv
        // before the single post-softmax+V bar_sync() (eliminates 1 CTA barrier per 32-KV tile!).
        let mut iv = 0u32;
        while iv < 8 {
            let idx = tid + iv * 128;
            let kr = idx >> 5;
            let kc8 = idx & 31;
            let kp = kv_b + (kr as i32);
            let vv = if kp <= max_p {
                ldg_u4(v_cache.add(((kp as usize) * 2 + kvh) * 256 + ((kc8 * 8) as usize)) as *const u32)
            } else {
                [0u32; 4]
            };
            sts_u4(s_kv + kr * QKV_STRIDE_B + kc8 * 16, vv);
            iv += 1;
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

        {
            let d0_b = (hw * 64 + qp_n + group * 4) * 2;
            let a_rb = s_p + a_frag_row * P_STRIDE_B;
            let mut kk = 0u32;
            while kk < 32 {
                let ap = lds_u4(a_rb + kk * 2);
                let row0 = s_kv + (kk + t) * QKV_STRIDE_B + d0_b;
                let b00 = lds_u2(row0); let b01 = lds_u2(row0 + 32);
                let b02 = lds_u2(row0 + 64); let b03 = lds_u2(row0 + 96);
                o0 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b00[0], b00[1], o0);
                o1 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b01[0], b01[1], o1);
                o2 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b02[0], b02[1], o2);
                o3 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b03[0], b03[1], o3);
                let row1 = row0 + 4 * QKV_STRIDE_B;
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

    let r0 = qp_m + r_off;
    let r1 = r0 + 2;
    let qi_r0 = qi0 + (r0 as i32);
    let qi_r1 = qi0 + (r1 as i32);
    let l0 = lds_f32(s_l + r0 * 4);
    let l1 = lds_f32(s_l + r1 * 4);
    let inv0 = 1.0f32 / (if l0 > 0.0 { l0 } else { 1.0 });
    let inv1 = 1.0f32 / (if l1 > 0.0 { l1 } else { 1.0 });
    let d_base = (hw * 64 + qp_n + c_off) as usize;
    let st_o = |o: [f32; 8], dc: usize| {
        if qi_r0 < t_len {
            let off = ((qi_r0 as usize) * 8 + h) * 256 + dc;
            let gp = gate_in.add(off); let op = out.add(off);
            let g0 = fast_sigmoid(cvt_f16_to_f32(*gp));
            let g1 = fast_sigmoid(cvt_f16_to_f32(*gp.add(1)));
            let g4 = fast_sigmoid(cvt_f16_to_f32(*gp.add(4)));
            let g5 = fast_sigmoid(cvt_f16_to_f32(*gp.add(5)));
            *(op as *mut u32) = cvt_f32x2_to_f16x2(o[0] * inv0 * g0, o[1] * inv0 * g1);
            *(op.add(4) as *mut u32) = cvt_f32x2_to_f16x2(o[4] * inv0 * g4, o[5] * inv0 * g5);
        }
        if qi_r1 < t_len {
            let off = ((qi_r1 as usize) * 8 + h) * 256 + dc;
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
