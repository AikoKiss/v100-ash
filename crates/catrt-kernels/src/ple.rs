//! Pure-Rust SM70 PLE (Per-Layer Embedding) kernels for Qwen4 Layer 1!
//! Exact Qwen4ExpPLELayer math:
//!   - 16 n-gram heads (8 bigram + 8 trigram), head_dim = 128 -> emb_dim = 2048
//!   - EOS reset rule: previous2 = eos if previous == eos else seq[col]
//!   - Euclidean modulo matching Python `%`: ((mixed % size) + size) % size
//!   - UVA / pinned-host BF16 -> FP16 gather (overlapped with Layer 0!)
//!   - key = GemmaRMSNorm(key_proj(emb), norm_key)  [M, 4, 2048]
//!   - query = GemmaRMSNorm(H, norm_query)          [M, 4, 2048]
//!   - raw_g = sum(key * query, dim=-1) / sqrt(2048)
//!   - gate = sigmoid(sign(raw_g) * sqrt(max(|raw_g|, 1e-6)))
//!   - gated_value = gate * value.unsqueeze(1)      [M, 4, 2048]
//!   - conv_in = GemmaRMSNorm(gated_value, norm_conv).flatten(-2) [M, 8192]
//!   - dilated causal conv1d(k=4, dilation=3, state_len=9) -> silu(conv_out) (See ple_layer.py:2463)
//!   - H += gated_value.flatten(-2) + conv_out
use crate::sm70_intrinsics::*;

#[inline(always)]
fn py_mod_i64(a: i64, m: i64) -> i64 {
    if m <= 0 {
        return 0;
    }
    let mu = m as u64;
    let rem = if a >= 0 {
        (a as u64) % mu
    } else {
        let r_neg = (a.wrapping_neg() as u64) % mu;
        if r_neg == 0 { 0 } else { mu - r_neg }
    };
    rem as i64
}

/// Exact Qwen4 PLE n-gram hash kernel on GPU.
/// Grid: ((num_tokens + 127) / 128, 1, 1), Block: (128, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn ple_ngram_hash_i64(
    input_ids: *const i32,         // [num_tokens]
    ngram_context: *const i32,     // [num_seqs, 2] (prev2, prev1 before seq start)
    query_start_loc: *const i32,   // [num_seqs + 1]
    multipliers: *const i64,       // [3]
    vocab_sizes: *const i64,       // [16]
    offsets: *const i64,           // [16]
    out_ids: *mut i64,             // [num_tokens, 16]
    num_tokens: i32,
    num_seqs: i32,
    eos_id: i32,
) {
    let pos = (ctaid_x() * 128 + tid_x()) as i32;
    if pos >= num_tokens {
        return;
    }
    // Find owning sequence
    let mut seq = 0i32;
    while seq + 1 < num_seqs && pos >= *query_start_loc.add((seq + 1) as usize) {
        seq += 1;
    }
    let start = *query_start_loc.add(seq as usize);
    let local = pos - start;

    let current = *input_ids.add(pos as usize) as u64;
    let previous = if local >= 1 {
        *input_ids.add((pos - 1) as usize) as u64
    } else {
        *ngram_context.add((seq as usize) * 2 + 1) as u64
    };
    let prev2_raw = if local >= 2 {
        *input_ids.add((pos - 2) as usize) as u64
    } else if local == 1 {
        *ngram_context.add((seq as usize) * 2 + 1) as u64
    } else {
        *ngram_context.add((seq as usize) * 2) as u64
    };
    let previous2 = if (previous as i32) == eos_id {
        eos_id as u64
    } else {
        prev2_raw
    };

    let m0 = *multipliers as u64;
    let m1 = *multipliers.add(1) as u64;
    let m2 = *multipliers.add(2) as u64;

    let mixed2_u = current.wrapping_mul(m0) ^ previous.wrapping_mul(m1);
    let mixed3_u = mixed2_u ^ previous2.wrapping_mul(m2);
    let mixed2 = mixed2_u as i64;
    let mixed3 = mixed3_u as i64;

    let dst = out_ids.add((pos as usize) * 16);
    let mut h = 0usize;
    while h < 8 {
        *dst.add(h) = py_mod_i64(mixed2, *vocab_sizes.add(h)) + *offsets.add(h);
        h += 1;
    }
    while h < 16 {
        *dst.add(h) = py_mod_i64(mixed3, *vocab_sizes.add(h)) + *offsets.add(h);
        h += 1;
    }
}

/// Gather 16 x 128 BF16 rows per token from pinned UVA host table -> FP16 [num_tokens, 2048].
/// Grid: (num_tokens, 16, 1), Block: (128, 1, 1) (1 thread per dim within head_dim=128!).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn ple_gather_uva_bf16_to_f16(
    uva_table_bf16: *const u16, // [padded_vocab_size, 128] BF16 mapped in pinned host RAM
    ngram_ids: *const i64,      // [num_tokens, 16]
    emb_out_f16: *mut u16,      // [num_tokens, 2048] FP16
    num_tokens: i32,
) {
    let tok = ctaid_x() as i32;
    let head = ctaid_y() as usize;
    let d = tid_x() as usize; // 0..127
    if tok >= num_tokens {
        return;
    }
    let row = *ngram_ids.add((tok as usize) * 16 + head) as usize;
    let b = *uva_table_bf16.add(row * 128 + d);
    *emb_out_f16.add((tok as usize) * 2048 + head * 128 + d) = cvt_f32_to_f16(bf16_to_f32(b));
}

/// Fused PLE Gate + GemmaRMSNorm(key, query, conv) -> gated_value [M, 8192] + conv_in [M, 8192].
/// Grid: (M, 4, 1), Block: (256, 1, 1), smem: 128 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn ple_gate_norm_f16(
    key_in: *const u32,     // [M, 4096] u32 (= [M, 4, 2048] f16)
    val_in: *const u32,     // [M, 1024] u32 (= [M, 2048] f16)
    h_in: *const u32,       // [M, 4096] u32 (= [M, 4, 2048] f16)
    norm_key: *const u32,   // [4096] u32
    norm_query: *const u32, // [4096] u32
    norm_conv: *const u32,  // [4096] u32
    gv_out: *mut u32,       // [M, 4096] u32
    conv_in_out: *mut u32,  // [M, 4096] u32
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
    let voff = (row as usize) * 1024 + tid * 4;
    let woff = stream * 1024 + tid * 4;

    let kv = ldg_u4(key_in.add(off));
    let qv = ldg_u4(h_in.add(off));
    let nkw = ldg_u4(norm_key.add(woff));
    let nqw = ldg_u4(norm_query.add(woff));

    // Unpack k & q
    let (k0,k1)=cvt_f16x2_to_f32x2(kv[0]); let (k2,k3)=cvt_f16x2_to_f32x2(kv[1]);
    let (k4,k5)=cvt_f16x2_to_f32x2(kv[2]); let (k6,k7)=cvt_f16x2_to_f32x2(kv[3]);
    let (q0,q1)=cvt_f16x2_to_f32x2(qv[0]); let (q2,q3)=cvt_f16x2_to_f32x2(qv[1]);
    let (q4,q5)=cvt_f16x2_to_f32x2(qv[2]); let (q6,q7)=cvt_f16x2_to_f32x2(qv[3]);

    let warp = tid >> 5;
    let lane = tid & 31;
    let mut kss = k0*k0+k1*k1+k2*k2+k3*k3+k4*k4+k5*k5+k6*k6+k7*k7;
    let mut qss = q0*q0+q1*q1+q2*q2+q3*q3+q4*q4+q5*q5+q6*q6+q7*q7;
    kss = warp_reduce_sum(kss);
    qss = warp_reduce_sum(qss);
    if lane == 0 { *smem.add(warp) = kss; *smem.add(8 + warp) = qss; }
    bar_sync();
    if warp == 0 {
        let ks = warp_reduce_sum(if lane < 8 { *smem.add(lane) } else { 0.0 });
        let qs = warp_reduce_sum(if lane < 8 { *smem.add(8 + lane) } else { 0.0 });
        if lane == 0 {
            *smem = rsqrt_f32(ks * (1.0 / 2048.0) + eps);
            *smem.add(1) = rsqrt_f32(qs * (1.0 / 2048.0) + eps);
        }
    }
    bar_sync();
    let k_inv = *smem;
    let q_inv = *smem.add(1);

    let (nk0,nk1)=cvt_f16x2_to_f32x2(nkw[0]); let (nk2,nk3)=cvt_f16x2_to_f32x2(nkw[1]);
    let (nk4,nk5)=cvt_f16x2_to_f32x2(nkw[2]); let (nk6,nk7)=cvt_f16x2_to_f32x2(nkw[3]);
    let (nq0,nq1)=cvt_f16x2_to_f32x2(nqw[0]); let (nq2,nq3)=cvt_f16x2_to_f32x2(nqw[1]);
    let (nq4,nq5)=cvt_f16x2_to_f32x2(nqw[2]); let (nq6,nq7)=cvt_f16x2_to_f32x2(nqw[3]);

    let mut dot = 0.0f32;
    dot += (k0*k_inv*(1.0+nk0)) * (q0*q_inv*(1.0+nq0));
    dot += (k1*k_inv*(1.0+nk1)) * (q1*q_inv*(1.0+nq1));
    dot += (k2*k_inv*(1.0+nk2)) * (q2*q_inv*(1.0+nq2));
    dot += (k3*k_inv*(1.0+nk3)) * (q3*q_inv*(1.0+nq3));
    dot += (k4*k_inv*(1.0+nk4)) * (q4*q_inv*(1.0+nq4));
    dot += (k5*k_inv*(1.0+nk5)) * (q5*q_inv*(1.0+nq5));
    dot += (k6*k_inv*(1.0+nk6)) * (q6*q_inv*(1.0+nq6));
    dot += (k7*k_inv*(1.0+nk7)) * (q7*q_inv*(1.0+nq7));
    dot = warp_reduce_sum(dot);
    if lane == 0 { *smem.add(16 + warp) = dot; }
    bar_sync();
    if warp == 0 {
        let tot = warp_reduce_sum(if lane < 8 { *smem.add(16 + lane) } else { 0.0 });
        if lane == 0 {
            let scaled = tot * 0.02209708691207961f32; // 1 / sqrt(2048)
            let abs_s = if scaled < 0.0 { -scaled } else { scaled };
            let mag = sqrt_f32(if abs_s < 1e-6 { 1e-6 } else { abs_s });
            let signed = if scaled < 0.0 { -mag } else { mag };
            *smem = fast_sigmoid(signed);
        }
    }
    bar_sync();
    let gate = *smem;

    let vv = ldg_u4(val_in.add(voff));
    let (v0,v1)=cvt_f16x2_to_f32x2(vv[0]); let (v2,v3)=cvt_f16x2_to_f32x2(vv[1]);
    let (v4,v5)=cvt_f16x2_to_f32x2(vv[2]); let (v6,v7)=cvt_f16x2_to_f32x2(vv[3]);
    let g0=gate*v0; let g1=gate*v1; let g2=gate*v2; let g3=gate*v3;
    let g4=gate*v4; let g5=gate*v5; let g6=gate*v6; let g7=gate*v7;
    stg_u4(gv_out.add(off), [
        cvt_f32x2_to_f16x2(g0, g1), cvt_f32x2_to_f16x2(g2, g3),
        cvt_f32x2_to_f16x2(g4, g5), cvt_f32x2_to_f16x2(g6, g7),
    ]);

    let mut gss = g0*g0+g1*g1+g2*g2+g3*g3+g4*g4+g5*g5+g6*g6+g7*g7;
    gss = warp_reduce_sum(gss);
    if lane == 0 { *smem.add(warp) = gss; }
    bar_sync();
    if warp == 0 {
        let tot = warp_reduce_sum(if lane < 8 { *smem.add(lane) } else { 0.0 });
        if lane == 0 { *smem = rsqrt_f32(tot * (1.0 / 2048.0) + eps); }
    }
    bar_sync();
    let g_inv = *smem;
    let ncw = ldg_u4(norm_conv.add(woff));
    let (c0,c1)=cvt_f16x2_to_f32x2(ncw[0]); let (c2,c3)=cvt_f16x2_to_f32x2(ncw[1]);
    let (c4,c5)=cvt_f16x2_to_f32x2(ncw[2]); let (c6,c7)=cvt_f16x2_to_f32x2(ncw[3]);
    stg_u4(conv_in_out.add(off), [
        cvt_f32x2_to_f16x2(g0*g_inv*(1.0+c0), g1*g_inv*(1.0+c1)),
        cvt_f32x2_to_f16x2(g2*g_inv*(1.0+c2), g3*g_inv*(1.0+c3)),
        cvt_f32x2_to_f16x2(g4*g_inv*(1.0+c4), g5*g_inv*(1.0+c5)),
        cvt_f32x2_to_f16x2(g6*g_inv*(1.0+c6), g7*g_inv*(1.0+c7)),
    ]);
}

/// Fused PLE Dilated Causal Conv1D (k=4, dilation=3, state_len=9) + Residual Add into H!
/// Grid: (32, num_seqs, 1), Block: (256, 1, 1) -> 32 * 256 = 8192 channels.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn ple_dilated_conv_add_f16(
    conv_in: *const u16,     // [num_seqs, T, 8192] f16
    gv_in: *const u16,       // [num_seqs, T, 8192] f16
    conv_w: *const u16,      // [8192, 4] f16
    conv_state_io: *mut u16, // [num_seqs, 8192, 9] f16 (dilation=3, k=4 -> 9 ring slots)
    conv_snap_out: *mut u16, // optional [num_seqs, T, 8192, 9] f16 (for spec-verify rollback, or null)
    h_io: *mut u16,          // [num_seqs, T, 8192] f16 (adds gv + conv_out)
    t_len: i32,
    update_state: i32,
    seq_slots: *const i32,
) {
    let ch = (ctaid_x() * 256 + tid_x()) as usize;
    let seq_batch = ctaid_y() as usize;
    let seq = if seq_slots.is_null() { seq_batch } else { *seq_slots.add(seq_batch) as usize };
    if ch >= 8192 {
        return;
    }
    let wp = conv_w.add(ch * 4);
    let w0 = cvt_f16_to_f32(*wp);
    let w1 = cvt_f16_to_f32(*wp.add(1));
    let w2 = cvt_f16_to_f32(*wp.add(2));
    let w3 = cvt_f16_to_f32(*wp.add(3));

    // Load 9-element dilated history buffer: ring[0] oldest (t-9), ring[8] newest (t-1)
    let stp = conv_state_io.add((seq * 8192 + ch) * 9);
    let mut ring = [0.0f32; 9];
    let mut i = 0usize;
    while i < 9 {
        ring[i] = cvt_f16_to_f32(*stp.add(i));
        i += 1;
    }

    let t_u = t_len as usize;
    let mut t = 0usize;
    while t < t_u {
        let off = (seq_batch * t_u + t) * 8192 + ch;
        let x = cvt_f16_to_f32(*conv_in.add(off));
        // Dilated taps at t-9 (ring[0]), t-6 (ring[3]), t-3 (ring[6]), t (x)
        let conv_out = fast_silu(ring[0] * w0 + ring[3] * w1 + ring[6] * w2 + x * w3);
        let gv = cvt_f16_to_f32(*gv_in.add(off));
        let h_old = cvt_f16_to_f32(*h_io.add(off));
        *h_io.add(off) = cvt_f32_to_f16(h_old + gv + conv_out);

        let mut j = 0usize;
        while j < 8 {
            ring[j] = ring[j + 1];
            j += 1;
        }
        ring[8] = x;
        if !conv_snap_out.is_null() {
            let sp = conv_snap_out.add(((seq_batch * t_u + t) * 8192 + ch) * 9);
            let mut j = 0usize;
            while j < 9 {
                *sp.add(j) = cvt_f32_to_f16(ring[j]);
                j += 1;
            }
        }
        t += 1;
    }

    if update_state != 0 {
        let mut j = 0usize;
        while j < 9 {
            *stp.add(j) = cvt_f32_to_f16(ring[j]);
            j += 1;
        }
    }
}

/// Parallel 128-bit vectorized PLE Dilated Causal Conv1D + Residual Add for Prefill (`T > 8`)!
/// Reads `conv_in[t - 9, t - 6, t - 3, t]` (or `conv_state_io` for `t < 9`) in parallel across all 80 SMs.
/// Grid: (t_len, 4, 1), Block: (256, 1, 1) -> 4 * 256 * 8 = 8192 channels per token!
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn ple_dilated_conv_add_prefill_f16(
    conv_in: *const u16,       // [T_total, 8192] f16
    gv_in: *const u32,         // [T_total, 4096] u32 (= 8192 f16)
    conv_w: *const u32,        // [8192, 2] u32 (= [8192, 4] f16)
    conv_state_ro: *const u16, // [8192, 9] f16 (read-only initial state for this sequence slot)
    h_io: *mut u32,            // [T_total, 4096] u32 (adds gv + conv_out)
    t_len: i32,
    row_off: i32,
) {
    let local_t = ctaid_x() as i32;
    if local_t >= t_len {
        return;
    }
    let t = row_off + local_t;
    let ch0 = (ctaid_y() as usize) * 2048 + (tid_x() as usize) * 8;
    let tu = t as usize;
    let u32_off = tu * 4096 + (ch0 >> 1);

    let gv = ldg_u4(gv_in.add(u32_off));
    let hv = ldg_u4(h_io.add(u32_off));
    let x_cur = ldg_u4(conv_in.add(tu * 8192 + ch0) as *const u32);

    let load_tap = |dt: i32| -> [f32; 8] {
        let tp = t - dt;
        if tp >= 0 {
            let v = ldg_u4(conv_in.add((tp as usize) * 8192 + ch0) as *const u32);
            let (a0, a1) = cvt_f16x2_to_f32x2(v[0]);
            let (a2, a3) = cvt_f16x2_to_f32x2(v[1]);
            let (a4, a5) = cvt_f16x2_to_f32x2(v[2]);
            let (a6, a7) = cvt_f16x2_to_f32x2(v[3]);
            [a0, a1, a2, a3, a4, a5, a6, a7]
        } else {
            let r_idx = (9 + tp) as usize;
            [
                cvt_f16_to_f32(*conv_state_ro.add((ch0 + 0) * 9 + r_idx)),
                cvt_f16_to_f32(*conv_state_ro.add((ch0 + 1) * 9 + r_idx)),
                cvt_f16_to_f32(*conv_state_ro.add((ch0 + 2) * 9 + r_idx)),
                cvt_f16_to_f32(*conv_state_ro.add((ch0 + 3) * 9 + r_idx)),
                cvt_f16_to_f32(*conv_state_ro.add((ch0 + 4) * 9 + r_idx)),
                cvt_f16_to_f32(*conv_state_ro.add((ch0 + 5) * 9 + r_idx)),
                cvt_f16_to_f32(*conv_state_ro.add((ch0 + 6) * 9 + r_idx)),
                cvt_f16_to_f32(*conv_state_ro.add((ch0 + 7) * 9 + r_idx)),
            ]
        }
    };

    let t9 = load_tap(9);
    let t6 = load_tap(6);
    let t3 = load_tap(3);
    let (x0, x1) = cvt_f16x2_to_f32x2(x_cur[0]);
    let (x2, x3) = cvt_f16x2_to_f32x2(x_cur[1]);
    let (x4, x5) = cvt_f16x2_to_f32x2(x_cur[2]);
    let (x6, x7) = cvt_f16x2_to_f32x2(x_cur[3]);
    let tc = [x0, x1, x2, x3, x4, x5, x6, x7];

    let (g0, g1) = cvt_f16x2_to_f32x2(gv[0]);
    let (g2, g3) = cvt_f16x2_to_f32x2(gv[1]);
    let (g4, g5) = cvt_f16x2_to_f32x2(gv[2]);
    let (g6, g7) = cvt_f16x2_to_f32x2(gv[3]);
    let gf = [g0, g1, g2, g3, g4, g5, g6, g7];

    let (h0, h1) = cvt_f16x2_to_f32x2(hv[0]);
    let (h2, h3) = cvt_f16x2_to_f32x2(hv[1]);
    let (h4, h5) = cvt_f16x2_to_f32x2(hv[2]);
    let (h6, h7) = cvt_f16x2_to_f32x2(hv[3]);
    let hf = [h0, h1, h2, h3, h4, h5, h6, h7];

    let w_a = ldg_u4(conv_w.add(ch0 * 2));
    let w_c = ldg_u4(conv_w.add((ch0 + 2) * 2));
    let w_b = ldg_u4(conv_w.add((ch0 + 4) * 2));
    let w_d = ldg_u4(conv_w.add((ch0 + 6) * 2));
    let eval_ch = |k: usize, wp0: u32, wp1: u32| -> f32 {
        let (w0, w1) = cvt_f16x2_to_f32x2(wp0);
        let (w2, w3) = cvt_f16x2_to_f32x2(wp1);
        let co = fast_silu(t9[k] * w0 + t6[k] * w1 + t3[k] * w2 + tc[k] * w3);
        hf[k] + gf[k] + co
    };

    let o0 = eval_ch(0, w_a[0], w_a[1]);
    let o1 = eval_ch(1, w_a[2], w_a[3]);
    let o2 = eval_ch(2, w_c[0], w_c[1]);
    let o3 = eval_ch(3, w_c[2], w_c[3]);
    let o4 = eval_ch(4, w_b[0], w_b[1]);
    let o5 = eval_ch(5, w_b[2], w_b[3]);
    let o6 = eval_ch(6, w_d[0], w_d[1]);
    let o7 = eval_ch(7, w_d[2], w_d[3]);

    stg_u4(h_io.add(u32_off), [
        cvt_f32x2_to_f16x2(o0, o1),
        cvt_f32x2_to_f16x2(o2, o3),
        cvt_f32x2_to_f16x2(o4, o5),
        cvt_f32x2_to_f16x2(o6, o7),
    ]);
}

/// Commit final 9 tokens of `conv_in[T, 8192]` into `conv_state_io[8192, 9]` after `ple_dilated_conv_add_prefill_f16`.
/// Grid: (32, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn ple_update_conv_state_f16(
    conv_in: *const u16,     // [T, 8192] f16
    conv_state_io: *mut u16, // [8192, 9] f16
    t_len: i32,
) {
    let ch = (ctaid_x() * 256 + tid_x()) as usize;
    if ch >= 8192 || t_len <= 0 {
        return;
    }
    let stp = conv_state_io.add(ch * 9);
    let tu = t_len as usize;
    if tu >= 9 {
        let start = tu - 9;
        let mut j = 0usize;
        while j < 9 {
            *stp.add(j) = *conv_in.add((start + j) * 8192 + ch);
            j += 1;
        }
    } else {
        let keep = 9 - tu;
        let mut j = 0usize;
        while j < keep {
            *stp.add(j) = *stp.add(tu + j);
            j += 1;
        }
        let mut j = 0usize;
        while j < tu {
            *stp.add(keep + j) = *conv_in.add(j * 8192 + ch);
            j += 1;
        }
    }
}
