//! Pure-Rust Volta SM70 Kernels for ModernBERT (`hs-embed-1` & `hs-rerank-1`).
//! Zero C/C++, zero Python/PyTorch, exact FP32 reductions & online softmax!

use crate::sm70_intrinsics::*;

#[inline(always)]
unsafe fn tanh_approx_f32(x: f32) -> f32 {
    let cx = fmax_f32(-9.0f32, fmin_f32(9.0f32, x));
    let e2 = ex2_approx(2.0f32 * cx * 1.4426950408889634f32);
    (e2 - 1.0f32) / (e2 + 1.0f32)
}

#[inline(always)]
unsafe fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654f32;
    const K: f32 = 0.044715f32;
    let inner = SQRT_2_OVER_PI * (x + K * x * x * x);
    0.5f32 * x * (1.0f32 + tanh_approx_f32(inner))
}

/// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7).
#[inline(always)]
unsafe fn erf_approx_f32(x: f32) -> f32 {
    let sign = if x < 0.0f32 { -1.0f32 } else { 1.0f32 };
    let ax = fabs_f32(x);
    let t = 1.0f32 / (1.0f32 + 0.3275911f32 * ax);
    let y = 1.0f32
        - (((((1.061405429f32 * t - 1.453152027f32) * t) + 1.421413741f32) * t - 0.284496736f32)
            * t
            + 0.254829592f32)
            * t
            * fast_exp(-ax * ax);
    sign * y
}

#[inline(always)]
unsafe fn gelu_exact_f32(x: f32) -> f32 {
    const INV_SQRT2: f32 = 0.7071067811865475f32;
    0.5f32 * x * (1.0f32 + erf_approx_f32(x * INV_SQRT2))
}

/// Reduce (sum, sum_sq) across 192 threads (6 warps) using SMEM[12] f32.
#[inline(always)]
unsafe fn reduce_mean_invstd_384(
    a: f32,
    b: f32,
    tid: usize,
    s_red: *mut f32,
    eps: f32,
) -> (f32, f32) {
    let warp = tid >> 5;
    let lane = tid & 31;
    let ws = warp_reduce_sum(a + b);
    let wsq = warp_reduce_sum(a * a + b * b);
    if lane == 0 {
        *s_red.add(warp) = ws;
        *s_red.add(6 + warp) = wsq;
    }
    bar_sync();
    let tot_s = *s_red + *s_red.add(1) + *s_red.add(2) + *s_red.add(3) + *s_red.add(4) + *s_red.add(5);
    let tot_sq = *s_red.add(6)
        + *s_red.add(7)
        + *s_red.add(8)
        + *s_red.add(9)
        + *s_red.add(10)
        + *s_red.add(11);
    let mean = tot_s * (1.0f32 / 384.0f32);
    let var = fmax_f32(0.0f32, tot_sq * (1.0f32 / 384.0f32) - mean * mean);
    let inv = rsqrt_f32(var + eps);
    (mean, inv)
}

/// Fused token embedding gather + LayerNorm (no bias, H=384).
/// Grid: (T, 1, 1), Block: (192, 1, 1), smem: 64 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mb_embed_layernorm_f16(
    token_ids: *const i32,
    tok_emb: *const u32,  // [vocab, 192] u32 (= [vocab, 384] f16)
    norm_w: *const u32,   // [192] u32
    out: *mut u32,        // [T, 192] u32
    t_len: i32,
    eps: f32,
) {
    let row = ctaid_x() as i32;
    if row >= t_len {
        return;
    }
    let tid = tid_x() as usize;
    let tok = *token_ids.add(row as usize) as usize;
    let ev = *tok_emb.add(tok * 192 + tid);
    let (a, b) = cvt_f16x2_to_f32x2(ev);
    let s_red = dyn_smem_ptr() as *mut f32;
    let (mean, inv) = reduce_mean_invstd_384(a, b, tid, s_red, eps);
    let (w0, w1) = cvt_f16x2_to_f32x2(*norm_w.add(tid));
    let y0 = (a - mean) * inv * w0;
    let y1 = (b - mean) * inv * w1;
    *out.add((row as usize) * 192 + tid) = cvt_f32x2_to_f16x2(y0, y1);
}

/// Fused residual add (in-place on `h_io`) + LayerNorm (no bias, H=384) -> `norm_out`.
/// If `delta` is null, only computes LayerNorm(`h_io`).
/// Grid: (T, 1, 1), Block: (192, 1, 1), smem: 64 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mb_residual_layernorm_f16(
    h_io: *mut u32,      // [T, 192] u32
    delta: *const u32,   // [T, 192] u32 (or null)
    norm_w: *const u32,  // [192] u32
    norm_out: *mut u32,  // [T, 192] u32
    t_len: i32,
    eps: f32,
) {
    let row = ctaid_x() as i32;
    if row >= t_len {
        return;
    }
    let tid = tid_x() as usize;
    let off = (row as usize) * 192 + tid;
    let (mut a, mut b) = cvt_f16x2_to_f32x2(*h_io.add(off));
    if !delta.is_null() {
        let (da, db) = cvt_f16x2_to_f32x2(*delta.add(off));
        a += da;
        b += db;
        *h_io.add(off) = cvt_f32x2_to_f16x2(a, b);
    }
    let s_red = dyn_smem_ptr() as *mut f32;
    let (mean, inv) = reduce_mean_invstd_384(a, b, tid, s_red, eps);
    let (w0, w1) = cvt_f16x2_to_f32x2(*norm_w.add(tid));
    *norm_out.add(off) = cvt_f32x2_to_f16x2((a - mean) * inv * w0, (b - mean) * inv * w1);
}

/// Apply NeoX rotate-half RoPE (D=64) in-place on Q and K slices of packed QKV `[T, 1152]` f16.
/// Layout per token: `Q[0..384], K[384..768], V[768..1152]` (6 heads x 64).
/// Grid: (T, 12, 1) where `by = 0..5` -> Q head, `by = 6..11` -> K head. Block: (32, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mb_rope_qkv_unpad_f16(
    qkv: *mut u16,          // [T, 1152] f16
    pos_ids: *const i32,    // [T] i32
    inv_freqs: *const f32,  // [32] f32 (1 / theta^(2*d/64))
    t_len: i32,
) {
    let tok = ctaid_x() as i32;
    if tok >= t_len {
        return;
    }
    let d = tid_x() as usize; // 0..31
    let hk = ctaid_y() as usize; // 0..11 (Q: 0..5, K: 6..11)
    let pos = *pos_ids.add(tok as usize) as f32;
    let (s, c) = sin_cos_f32(pos * *inv_freqs.add(d));
    let base = qkv.add((tok as usize) * 1152 + hk * 64);
    let x0 = cvt_f16_to_f32(*base.add(d));
    let x1 = cvt_f16_to_f32(*base.add(d + 32));
    *base.add(d) = cvt_f32_to_f16(x0 * c - x1 * s);
    *base.add(d + 32) = cvt_f32_to_f16(x1 * c + x0 * s);
}

/// Bidirectional varlen FlashAttention for ModernBERT (`Hq=Hkv=6, D=64, scale=0.125`).
/// Processes packed unpadded QKV `[T, 1152]` using per-CTA `(seq_start, seq_len, q_offset)` from `tile_meta`.
/// `tile_meta` has 3 i32s per tile: `[seq_start, seq_len, q_rel_start]`.
/// `window_half == 0` -> full bidirectional; `window_half == 64` -> `|qi - kj| <= 64`.
/// 4 warps/CTA = 4 query tokens/CTA (each warp: 32 lanes x 2 f32 elems = D=64).
/// Grid: (num_q_tiles, 6, 1), Block: (128, 1, 1), smem: 8192 bytes (s_k[32][64] + s_v[32][64] f16).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mb_flash_attn_varlen_f16(
    qkv: *const u32,       // [T, 576] u32 (= [T, 1152] f16)
    tile_meta: *const i32, // [num_tiles, 3]: (seq_start, seq_len, q_rel_start)
    out: *mut u32,         // [T, 192] u32 (= [T, 384] f16)
    num_tiles: i32,
    window_half: i32,
) {
    let tidx = ctaid_x() as i32;
    if tidx >= num_tiles {
        return;
    }
    let head = ctaid_y() as usize; // 0..5
    let tid = tid_x() as usize;
    let warp = tid >> 5;           // 0..3
    let lane = tid & 31;           // 0..31

    let meta_base = (tidx as usize) * 3;
    let seq_start = *tile_meta.add(meta_base) as usize;
    let seq_len = *tile_meta.add(meta_base + 1) as usize;
    let q_rel = *tile_meta.add(meta_base + 2) as usize + warp;
    let valid_q = q_rel < seq_len;

    let mut q0 = 0.0f32;
    let mut q1 = 0.0f32;
    if valid_q {
        let qp = qkv.add((seq_start + q_rel) * 576 + head * 32 + lane);
        let (qa, qb) = cvt_f16x2_to_f32x2(*qp);
        q0 = qa * 0.125f32;
        q1 = qb * 0.125f32;
    }

    // Tile K/V range over union of the 4 queries in this CTA
    let q_min = *tile_meta.add(meta_base + 2) as usize;
    let q_max = if q_min + 3 < seq_len { q_min + 3 } else { seq_len - 1 };
    let (k_beg, k_end) = if window_half > 0 {
        let wh = window_half as usize;
        let kb = if q_min > wh { q_min - wh } else { 0 };
        let ke = if q_max + wh + 1 < seq_len { q_max + wh + 1 } else { seq_len };
        (kb, ke)
    } else {
        (0, seq_len)
    };

    let s_k = dyn_smem_ptr() as *mut u32; // [32, 32] u32 = 4096 B
    let s_v = s_k.add(1024);              // [32, 32] u32 = 4096 B

    let mut m_run = -1.0e30f32;
    let mut l_run = 0.0f32;
    let mut o0 = 0.0f32;
    let mut o1 = 0.0f32;

    let load_row = tid >> 5;   // 0..3 -> load 8 rows each (stride 4)
    let load_col = tid & 31;   // 0..31 (f16x2)
    let wh_i = window_half;

    let mut k0 = k_beg;
    while k0 < k_end {
        let k_cnt = if k_end - k0 < 32 { k_end - k0 } else { 32 };
        let mut r = load_row;
        while r < 32 {
            let dst = r * 32 + load_col;
            if r < k_cnt {
                let row_ptr = qkv.add((seq_start + k0 + r) * 576 + head * 32 + load_col);
                *s_k.add(dst) = *row_ptr.add(192); // K at +384 f16 = +192 u32
                *s_v.add(dst) = *row_ptr.add(384); // V at +768 f16 = +384 u32
            }
            r += 4;
        }
        bar_sync();

        if valid_q {
            let mut j = 0usize;
            while j < k_cnt {
                let kj = k0 + j;
                let in_win = wh_i == 0 || ((q_rel as i32) - (kj as i32)).abs() <= wh_i;
                if in_win {
                    let (ka, kb) = cvt_f16x2_to_f32x2(*s_k.add(j * 32 + lane));
                    let dot = warp_reduce_sum(q0 * ka + q1 * kb);
                    let m_new = fmax_f32(m_run, dot);
                    let alpha = fast_exp(m_run - m_new);
                    let p = fast_exp(dot - m_new);
                    let (va, vb) = cvt_f16x2_to_f32x2(*s_v.add(j * 32 + lane));
                    o0 = o0 * alpha + p * va;
                    o1 = o1 * alpha + p * vb;
                    l_run = l_run * alpha + p;
                    m_run = m_new;
                }
                j += 1;
            }
        }
        bar_sync();
        k0 += 32;
    }

    if valid_q {
        let inv_l = 1.0f32 / fmax_f32(l_run, 1.0e-30f32);
        *out.add((seq_start + q_rel) * 192 + head * 32 + lane) =
            cvt_f32x2_to_f16x2(o0 * inv_l, o1 * inv_l);
    }
}

/// Fused GeGLU on `[T, 2304]` f16 -> `[T, 1152]` f16.
/// `use_tanh == 0`: exact `gelu` (`hs-embed-1`); `use_tanh != 0`: `gelu_pytorch_tanh` (`hs-rerank-1`).
/// Grid: (T, 5, 1) (5*256=1280 >= 1152), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mb_geglu_f16(
    inp: *const u16, // [T, 2304] f16: [input(1152), gate(1152)]
    out: *mut u16,   // [T, 1152] f16
    t_len: i32,
    use_tanh: i32,
) {
    let row = ctaid_x() as i32;
    let col = (ctaid_y() * 256 + tid_x()) as usize;
    if row >= t_len || col >= 1152 {
        return;
    }
    let ru = row as usize;
    let x = cvt_f16_to_f32(*inp.add(ru * 2304 + col));
    let g = cvt_f16_to_f32(*inp.add(ru * 2304 + 1152 + col));
    let act = if use_tanh != 0 { gelu_tanh_f32(x) } else { gelu_exact_f32(x) };
    *out.add(ru * 1152 + col) = cvt_f32_to_f16(act * g);
}

/// Raw unnormalized varlen mean pooling over `cu_seqlens[B+1]` -> `[B, 384]` f32.
/// Grid: (B, 1, 1), Block: (192, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mb_mean_pool_f32(
    hidden: *const u32,      // [T, 192] u32
    cu_seqlens: *const i32,  // [B+1]
    out_f32: *mut f32,       // [B, 384] f32
    batch: i32,
) {
    let b = ctaid_x() as i32;
    if b >= batch {
        return;
    }
    let tid = tid_x() as usize;
    let beg = *cu_seqlens.add(b as usize) as usize;
    let end = *cu_seqlens.add((b as usize) + 1) as usize;
    let len = if end > beg { end - beg } else { 1 };
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut t = beg;
    while t < end {
        let (a, c) = cvt_f16x2_to_f32x2(*hidden.add(t * 192 + tid));
        s0 += a;
        s1 += c;
        t += 1;
    }
    let inv = 1.0f32 / (len as f32);
    *out_f32.add((b as usize) * 384 + tid * 2) = s0 * inv;
    *out_f32.add((b as usize) * 384 + tid * 2 + 1) = s1 * inv;
}

/// Gather CLS tokens (`cu_seqlens[b]`) from `[T, 384]` f16 -> `[B, 384]` f16.
/// Grid: (B, 1, 1), Block: (192, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mb_cls_gather_f16(
    hidden: *const u32,     // [T, 192] u32
    cu_seqlens: *const i32, // [B+1]
    cls_out: *mut u32,      // [B, 192] u32
    batch: i32,
) {
    let b = ctaid_x() as i32;
    if b >= batch {
        return;
    }
    let tid = tid_x() as usize;
    let pos = *cu_seqlens.add(b as usize) as usize;
    *cls_out.add((b as usize) * 192 + tid) = *hidden.add(pos * 192 + tid);
}

/// Fused GELU + LayerNorm (no bias, H=384) + linear classifier `[1, 384] + bias` + sigmoid -> `[B]` f32.
/// Operates on the `[B, 384]` output of `head.dense`!
/// Grid: (B, 1, 1), Block: (192, 1, 1), smem: 64 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mb_head_norm_classify_sigmoid_f32(
    dense_out: *const u32, // [B, 192] u32
    head_norm_w: *const u32, // [192] u32
    cls_w: *const u32,     // [192] u32
    cls_bias: *const u16,  // [1] f16
    scores_out: *mut f32,  // [B] f32
    batch: i32,
    eps: f32,
    use_tanh: i32,
) {
    let b = ctaid_x() as i32;
    if b >= batch {
        return;
    }
    let tid = tid_x() as usize;
    let (x0, x1) = cvt_f16x2_to_f32x2(*dense_out.add((b as usize) * 192 + tid));
    let a = if use_tanh != 0 { gelu_tanh_f32(x0) } else { gelu_exact_f32(x0) };
    let c = if use_tanh != 0 { gelu_tanh_f32(x1) } else { gelu_exact_f32(x1) };
    let s_red = dyn_smem_ptr() as *mut f32;
    let (mean, inv) = reduce_mean_invstd_384(a, c, tid, s_red, eps);
    let (w0, w1) = cvt_f16x2_to_f32x2(*head_norm_w.add(tid));
    let (c0, c1) = cvt_f16x2_to_f32x2(*cls_w.add(tid));
    let y0 = (a - mean) * inv * w0;
    let y1 = (c - mean) * inv * w1;
    let part = warp_reduce_sum(y0 * c0 + y1 * c1);
    let warp = tid >> 5;
    let lane = tid & 31;
    bar_sync();
    if lane == 0 {
        *s_red.add(warp) = part;
    }
    bar_sync();
    if tid == 0 {
        let dot = *s_red + *s_red.add(1) + *s_red.add(2) + *s_red.add(3) + *s_red.add(4) + *s_red.add(5);
        let bias = cvt_f16_to_f32(*cls_bias);
        *scores_out.add(b as usize) = fast_sigmoid(dot + bias);
    }
}

/// Pure-Rust Volta SM70 HMMA.884 Bidirectional Varlen FlashAttention for ModernBERT (`Hq=Hkv=6, D=64, BM=16, BN=32`).
/// `tile_meta` has 3 i32s per tile: `[seq_start, seq_len, q_rel_start]` (stride 16!).
/// Grid: (num_q_tiles, 6, 1), Block: (128, 1, 1), smem: 13568 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn mb_flash_attn_varlen_hmma_f16(
    qkv: *const u16,       // [T, 1152] f16 (Q:+0, K:+384, V:+768)
    tile_meta: *const i32, // [num_tiles, 3]
    out: *mut u16,         // [T, 384] f16
    num_tiles: i32,
    window_half: i32,
) {
    let tidx = ctaid_x() as i32;
    if tidx >= num_tiles { return; }
    let head = ctaid_y() as usize; // 0..5
    let tid = tid_x();
    let hw = tid >> 5;             // 0..3
    let lane = tid & 31;

    let meta_base = (tidx as usize) * 3;
    let seq_start = *tile_meta.add(meta_base) as usize;
    let seq_len = *tile_meta.add(meta_base + 1) as usize;
    let q_min = *tile_meta.add(meta_base + 2) as usize;
    let q_max = if q_min + 15 < seq_len { q_min + 15 } else { seq_len - 1 };

    let (k_beg, k_end) = if window_half > 0 {
        let wh = window_half as usize;
        let kb = if q_min > wh { q_min - wh } else { 0 };
        let ke = if q_max + wh + 1 < seq_len { q_max + wh + 1 } else { seq_len };
        (kb, ke)
    } else {
        (0, seq_len)
    };

    // SMEM layout (13568 B <= 16 KiB -> 4+ CTAs/SM!):
    //   s_q[16][64]  f16 = 2048 B @ 0
    //   s_k[32][64]  f16 = 4096 B @ 2048
    //   s_v[32][64]  f16 = 4096 B @ 6144
    //   s_s[16][32]  f32 = 2048 B @ 10240
    //   s_p[16][32]  f16 = 1024 B @ 12288
    //   s_m[16]      f32 =   64 B @ 13312
    //   s_l[16]      f32 =   64 B @ 13376
    //   s_alpha[16]  f32 =   64 B @ 13440
    let sb = smem_base_u32();
    let s_q = sb;
    let s_k = sb + 2048;
    let s_v = sb + 6144;
    let s_s = sb + 10240;
    let s_p = sb + 12288;
    let s_m = sb + 13312;
    let s_l = sb + 13376;
    let s_alpha = sb + 13440;

    if tid < 16 {
        sts_f32(s_m + tid * 4, -1.0e30);
        sts_f32(s_l + tid * 4, 0.0);
        sts_f32(s_alpha + tid * 4, 1.0);
    }

    // Load s_q[16][64] f16 (128 threads x 1 u4 = 128 u4!)
    {
        let r = (tid >> 3) as usize;
        let c8 = ((tid & 7) * 8) as usize;
        let qv = if q_min + r < seq_len {
            ldg_u4(qkv.add((seq_start + q_min + r) * 1152 + head * 64 + c8) as *const u32)
        } else {
            [0u32; 4]
        };
        sts_u4(s_q + tid * 16, qv);
    }
    bar_sync();

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_frag_row = qp_m + group * 4 + t;
    let b_frag_row = qp_n + group * 4 + t;
    let r_off = group * 4 + (t & 1);
    let c_off = t & 2;

    let mut o0 = [0.0f32; 8];
    let q_scale = 0.125f32; // 1 / sqrt(64)
    let wh_i = window_half;

    let mut k0 = k_beg;
    while k0 < k_end {
        let k_cnt = if k_end - k0 < 32 { k_end - k0 } else { 32 };
        // Load K[32][64] and V[32][64] f16 (128 threads x 2 u4 each!)
        let mut ik = 0u32;
        while ik < 2 {
            let idx = tid + ik * 128;
            let kr = (idx >> 3) as usize;
            let kc8 = ((idx & 7) * 8) as usize;
            if kr < k_cnt {
                let rp = qkv.add((seq_start + k0 + kr) * 1152 + head * 64 + kc8);
                sts_u4(s_k + idx * 16, ldg_u4(rp.add(384) as *const u32));
                sts_u4(s_v + idx * 16, ldg_u4(rp.add(768) as *const u32));
            } else {
                sts_u4(s_k + idx * 16, [0u32; 4]);
                sts_u4(s_v + idx * 16, [0u32; 4]);
            }
            ik += 1;
        }
        bar_sync();

        // Q@K^T (hw=0 -> n=0..16, hw=1 -> n=16..32, stride=128 B/row)
        if hw < 2 {
            let n0 = hw * 16;
            let a_rb = s_q + a_frag_row * 128;
            let b_rb = s_k + (n0 + b_frag_row) * 128;
            let mut s_acc = [0.0f32; 8];
            let mut kk_b = 0u32;
            while kk_b < 128 {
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

        // Online bidirectional/windowed softmax (4 warps x 4 rows = 16 rows!)
        {
            let mut rr = 0u32;
            while rr < 4 {
                let row = hw * 4 + rr;
                let qr = q_min + (row as usize);
                let valid_q = qr < seq_len;
                let kj = k0 + (lane as usize);
                let in_k = (lane as usize) < k_cnt;
                let in_win = wh_i == 0 || ((qr as i32) - (kj as i32)).abs() <= wh_i;
                let active = valid_q && in_k && in_win;
                let sc = if active { lds_f32(s_s + (row * 32 + lane) * 4) } else { -1.0e30 };
                let row_max = warp_reduce_max(sc);
                let old_m = lds_f32(s_m + row * 4);
                let new_m = fmax_f32(old_m, row_max);
                let alpha = fast_exp(old_m - new_m);
                let pr = if active { fast_exp(sc - new_m) } else { 0.0 };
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

        // P@V: 4 warps x 16 cols = 64 cols (stride = 128 B/row)
        {
            let r0 = qp_m + r_off; let r1 = r0 + 2;
            let a0 = lds_f32(s_alpha + r0 * 4);
            let a1 = lds_f32(s_alpha + r1 * 4);
            o0[0] *= a0; o0[1] *= a0; o0[4] *= a0; o0[5] *= a0;
            o0[2] *= a1; o0[3] *= a1; o0[6] *= a1; o0[7] *= a1;

            let d0_b = (hw * 16 + qp_n + group * 4) * 2;
            let a_rb = s_p + a_frag_row * 64;
            let mut kk = 0u32;
            while kk < 32 {
                let ap = lds_u4(a_rb + kk * 2);
                let row0 = s_v + (kk + t) * 128 + d0_b;
                let b00 = lds_u2(row0);
                o0 = mma_m8n8k4_row_row_f32(ap[0], ap[1], b00[0], b00[1], o0);
                let row1 = row0 + 4 * 128;
                let b10 = lds_u2(row1);
                o0 = mma_m8n8k4_row_row_f32(ap[2], ap[3], b10[0], b10[1], o0);
                kk += 8;
            }
        }
        bar_sync();
        k0 += 32;
    }

    let r0 = qp_m + r_off; let r1 = r0 + 2;
    let qr0 = q_min + (r0 as usize);
    let qr1 = q_min + (r1 as usize);
    let l0 = lds_f32(s_l + r0 * 4);
    let l1 = lds_f32(s_l + r1 * 4);
    let inv0 = 1.0f32 / (if l0 > 0.0 { l0 } else { 1.0 });
    let inv1 = 1.0f32 / (if l1 > 0.0 { l1 } else { 1.0 });
    let dc = (hw * 16 + qp_n + c_off) as usize;
    if qr0 < seq_len {
        let op = out.add((seq_start + qr0) * 384 + head * 64 + dc);
        *(op as *mut u32) = cvt_f32x2_to_f16x2(o0[0] * inv0, o0[1] * inv0);
        *(op.add(4) as *mut u32) = cvt_f32x2_to_f16x2(o0[4] * inv0, o0[5] * inv0);
    }
    if qr1 < seq_len {
        let op = out.add((seq_start + qr1) * 384 + head * 64 + dc);
        *(op as *mut u32) = cvt_f32x2_to_f16x2(o0[2] * inv1, o0[3] * inv1);
        *(op.add(4) as *mut u32) = cvt_f32x2_to_f16x2(o0[6] * inv1, o0[7] * inv1);
    }
}
