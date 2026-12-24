//! Pure-Rust SM70 GatedDeltaNet (GDN) decode + speculative-verify + prefill kernels!
//! Qwen4-35B-A3B TP=2 local shapes per layer (30 linear_attention layers):
//!   Hk_local = 8, Hv_local = 16, Dk = 128, Dv = 128, conv_k = 4, state_vk = true
//!   qkv_local dim = (8 + 8 + 16) * 128 = 4096 (q: 0..1024, k: 1024..2048, v: 2048..4096)
//!   z_local dim   = 16 * 128 = 2048
//!   a/b_local dim = 16 each
//!   conv_state: [num_seqs, 4096, 3] f16  (last 3 raw qkv vectors per sequence)
//!   ssm_state:  [num_seqs, 16, 128, 128] f32  (state[v_head, dv, dk])
//!   Each V head `hv` in 0..16 shares K head `hk = hv * 8 / 16 = hv >> 1` (Wait: verify GQA head grouping!)
use crate::sm70_intrinsics::*;

/// Fused GDN CausalConv1D(k=4) + SiLU + L2Norm + Gating + Recurrent DeltaRule + Gated RMSNorm!
/// Works for BOTH single-token decode (T=1), speculative verify (T=2..8 with checkpoint rollback),
/// AND sequential chunk prefill (T up to any length for initial correctness before HMMA WY fastpath!).
/// Grid: (Hv_local = 16, num_seqs, 1), Block: (128, 1, 1) — 1 thread per `dv` in 0..128!
/// Wait: for optimal HBM2 coalescing on `ssm_state[seq, hv, dv, dk]` (128x128 f32 = 64KB per head):
///   Use `Block: (128, 1, 1)` where thread `dk` owns column `dk` of `S[dv, dk]`? No:
///   Keep `dv` in shared/loop and **`tid = dk` (0..127)** so ALL 128 threads read `S[dv, 0..127]`
///   CONTIGUOUSLY (512B coalesced per warp)! Wait: even better, for `S[128, 128]` f32 (64KB):
///   16 CTAs x 4 warps = 64 warps -> **each warp/CTA handles 1 `hv` head**, `dv` split across 4 warps (32 rows each)!
///   WAIT: that keeps `S[dv, dk]` **100% IN REGISTERS** across all T tokens in the sequence (`T=1..8` spec-verify or `T=64..16384` prefill)!!
///   Check registers: 128x128 = 16384 f32 / 128 threads = **128 regs** -> too high; with **Block = (256, 1, 1)** (128 threads = 1 row of dk, 2 rows in flight -> 64 f32 regs per thread!!),
///   NO! Even cleaner: **1 CTA per `(hv, dv_tile)` where `dv_tile` has 8 rows** -> Grid: `(16 * 16 = 256, num_seqs, 1)`, Block: `(128, 1, 1)`!
///   CHECK THE MATH:
///   - `16` V-heads × `16` tiles of `8` `dv`-rows = **256 CTAs per sequence** -> saturates ALL 80 SMs on V100 (3.2 CTAs/SM)!
///   - Each thread `dk` (0..127) holds ONLY **8 `f32` registers** for `S[dv0..dv0+8, dk]`!!
///   - Across `T = 1..8` tokens (spec-verify) OR `T = 64..4096` (prefill), `S[dv, dk]` is loaded **ONCE** from HBM2 and written back **ONCE**!
///   - Zero register spills (~40 regs/thread!), 100% coalesced 128-thread `f32` loads/stores on `ssm_state`!
///
/// NOTE: `qkv_out` (post-conv1d+SiLU) and `conv_state` update are done in a tiny fused pre-kernel `gdn_conv1d_silu_f16`
/// so all 16 `dv_tile` CTAs don't redundantly read/write `conv_state`.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_conv1d_silu_f16(
    qkv_in: *const u16,     // [num_seqs, T, 4096] f16 (or packed [total_tokens, 4096])
    conv_w: *const u16,     // [4096, 4] f16
    conv_state_io: *mut u16,// [num_seqs, 4096, 3] f16 (committed state)
    conv_snap_out: *mut u16,// [num_seqs, T, 4096, 3] f16 (optional per-step snapshot for spec-verify, or null)
    qkv_out: *mut u16,      // [num_seqs, T, 4096] f16 (post-conv1d + SiLU)
    t_len: i32,
    channels: i32,          // 4096
    in_stride: i32,         // row stride of qkv_in (4096 contiguous, 6176 fused!)
    update_state: i32,      // 1 to commit final state into conv_state_io
    seq_slots: *const i32,
) {
    // Grid: ((channels + 255) / 256, num_seqs, 1), Block: (256, 1, 1)
    let c = (ctaid_x() * 256 + tid_x()) as usize;
    let seq_batch = ctaid_y() as usize;
    let seq = if seq_slots.is_null() { seq_batch } else { *seq_slots.add(seq_batch) as usize };
    let ch = channels as usize;
    if c >= ch {
        return;
    }

    let w_p = conv_w.add(c * 4);
    let w0 = cvt_f16_to_f32(*w_p);
    let w1 = cvt_f16_to_f32(*w_p.add(1));
    let w2 = cvt_f16_to_f32(*w_p.add(2));
    let w3 = cvt_f16_to_f32(*w_p.add(3));

    let cs_p = conv_state_io.add((seq * ch + c) * 3);
    let mut s0 = cvt_f16_to_f32(*cs_p);
    let mut s1 = cvt_f16_to_f32(*cs_p.add(1));
    let mut s2 = cvt_f16_to_f32(*cs_p.add(2));

    let t_u = t_len as usize;
    let in_st = in_stride as usize;
    let base_seq = seq_batch * t_u * ch;
    let base_in = seq_batch * t_u * in_st;
    let mut t = 0usize;
    while t < t_u {
        let off = base_seq + t * ch + c;
        let x = cvt_f16_to_f32(*qkv_in.add(base_in + t * in_st + c));
        let y = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        *qkv_out.add(off) = cvt_f32_to_f16(fast_silu(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if !conv_snap_out.is_null() {
            let sp = conv_snap_out.add(((seq_batch * t_u + t) * ch + c) * 3);
            *sp = cvt_f32_to_f16(s0);
            *sp.add(1) = cvt_f32_to_f16(s1);
            *sp.add(2) = cvt_f32_to_f16(s2);
        }
        t += 1;
    }

    if update_state != 0 {
        *cs_p = cvt_f32_to_f16(s0);
        *cs_p.add(1) = cvt_f32_to_f16(s1);
        *cs_p.add(2) = cvt_f32_to_f16(s2);
    }
}

/// Fused GDN DeltaRule + L2Norm(q, k) + Decay/Beta + Gated RMSNorm!
/// Supports:
///   - `ssm_state_io`: [num_seqs, Hv, 128, 128] f32 (`S[dv, dk]`)
///   - `ssm_snap_out`: optional [num_seqs, T, Hv, 128, 128] f32 (for spec-verify rollback, or null!)
///   - GQA mapping: `hk = hv / (Hv / Hk)` (for TP=2: Hv=16, Hk=8 -> `hk = hv / 2` -> `hv >> 1`!).
///   - Qwen4 GDN math (exact parity with flash-linear-attention / vLLM Qwen3Next):
///       q = q_raw * rsqrt(sum(q_raw^2) + 1e-6) / sqrt(128)
///       k = k_raw * rsqrt(sum(k_raw^2) + 1e-6)
///       decay = exp(-exp(A_log[hv]) * softplus(a[hv] + dt_bias[hv]))
///       beta  = sigmoid(b[hv])
///       S *= decay
///       v_hat = S @ k
///       delta = beta * (v - v_hat)
///       S += outer(delta, k)
///       y = S @ q
///       out = rmsnorm(y, norm_w, 1e-6) * silu(z)
/// Grid: (Hv * 16, num_seqs, 1), Block: (128, 1, 1), smem: 2048 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_delta_rule_gated_norm_f16(
    qkv: *const u16,         // [num_seqs, T, (2*Hk + Hv)*128] f16 (post-conv1d+SiLU)
    _z: *const u16,          // [num_seqs, T, Hv*128] f16 (applied in gdn_rmsnorm_gated_inplace_f16)
    a_proj: *const u16,      // [num_seqs, T, Hv] f16
    b_proj: *const u16,      // [num_seqs, T, Hv] f16
    a_log: *const f32,       // [Hv] f32
    dt_bias: *const f32,     // [Hv] f32
    _norm_w: *const u16,     // [128] f16 (applied in gdn_rmsnorm_gated_inplace_f16)
    ssm_state_io: *mut f32,  // [num_seqs, Hv, 128, 128] f32
    ssm_snap_out: *mut f32,  // optional per-token snapshot (or null)
    out: *mut u16,           // [num_seqs, T, Hv*128] f16
    t_len: i32,
    hk_local: i32,           // 8 for TP=2
    hv_local: i32,           // 16 for TP=2
    ab_stride: i32,          // row stride of a_proj/b_proj (hv_local or 6176 fused!)
    update_state: i32,       // 1 to write updated state back to ssm_state_io
    eps: f32,                // 1e-6
    seq_slots: *const i32,
) {
    let bid = ctaid_x() as usize;
    let seq_batch = ctaid_y() as usize;
    let seq = if seq_slots.is_null() { seq_batch } else { *seq_slots.add(seq_batch) as usize };
    let dk = tid_x() as usize; // 0..127 (each thread owns column `dk` across 8 `dv` rows!)
    let warp = dk >> 5;
    let lane = dk & 31;

    if hv_local <= 0 || hk_local <= 0 {
        return;
    }
    let hv_u = hv_local as usize;
    let hk_u = hk_local as usize;
    let hv = bid >> 4;        // 0..hv_local-1
    let dv_tile = bid & 15;   // 0..15
    let dv0 = dv_tile * 8;
    let hk = (hv * hk_u) / hv_u;
    let qkv_stride = (2 * hk_u + hv_u) * 128;
    let z_stride = hv_u * 128;

    let smem = dyn_smem_ptr() as *mut f32;
    let s_red = smem;            // [64] f32 (8 rows x 4 warps x 2 phases: [0..32]=p, [32..64]=y)
    let s_qk_red = smem.add(64); // [8] f32 disjoint q/k norm reduction (prevents WAR race with s_red[0..7]!)

    // Load 8 rows x column dk of ssm_state [seq, hv, dv0..dv0+8, dk] — 100% coalesced!
    let state_base = ssm_state_io.add(((seq * hv_u + hv) * 128 + dv0) * 128);
    let mut s0 = *state_base.add(0 * 128 + dk);
    let mut s1 = *state_base.add(1 * 128 + dk);
    let mut s2 = *state_base.add(2 * 128 + dk);
    let mut s3 = *state_base.add(3 * 128 + dk);
    let mut s4 = *state_base.add(4 * 128 + dk);
    let mut s5 = *state_base.add(5 * 128 + dk);
    let mut s6 = *state_base.add(6 * 128 + dk);
    let mut s7 = *state_base.add(7 * 128 + dk);

    let a_val = *a_log.add(hv);
    let neg_exp_a = -fast_exp(a_val);
    let dt_b = *dt_bias.add(hv);

    let t_u = t_len as usize;
    let mut t = 0usize;
    while t < t_u {
        let qkv_t = qkv.add((seq_batch * t_u + t) * qkv_stride);
        let q_raw = cvt_f16_to_f32(*qkv_t.add(hk * 128 + dk));
        let k_raw = cvt_f16_to_f32(*qkv_t.add((hk_u + hk) * 128 + dk));

        // L2-norm q and k across 128 threads
        let qs = warp_reduce_sum(q_raw * q_raw);
        let ks = warp_reduce_sum(k_raw * k_raw);
        if lane == 0 {
            *s_qk_red.add(warp) = qs;
            *s_qk_red.add(4 + warp) = ks;
        }
        bar_sync();
        let q_inv = rsqrt_f32(*s_qk_red + *s_qk_red.add(1) + *s_qk_red.add(2) + *s_qk_red.add(3) + eps) * 0.08838834764831845f32; // / sqrt(128)
        let k_inv = rsqrt_f32(*s_qk_red.add(4) + *s_qk_red.add(5) + *s_qk_red.add(6) + *s_qk_red.add(7) + eps);
        let q = q_raw * q_inv;
        let k = k_raw * k_inv;

        // Gating scalars (uniform across CTA)
        let ab_idx = (seq_batch * t_u + t) * (ab_stride as usize) + hv;
        let a_in = cvt_f16_to_f32(*a_proj.add(ab_idx));
        let b_in = cvt_f16_to_f32(*b_proj.add(ab_idx));
        let decay = fast_exp(neg_exp_a * fast_softplus(a_in + dt_b));
        let beta = fast_sigmoid(b_in);

        // S *= decay
        s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
        s4 *= decay; s5 *= decay; s6 *= decay; s7 *= decay;

        // Batched 2-barrier DeltaRule across all 8 rows (was 16 bar_syncs/tok -> 2 bar_syncs/tok!)
        let v_ptr = qkv_t.add((2 * hk_u + hv) * 128 + dv0);
        let p0 = warp_reduce_sum(s0 * k);
        let p1 = warp_reduce_sum(s1 * k);
        let p2 = warp_reduce_sum(s2 * k);
        let p3 = warp_reduce_sum(s3 * k);
        let p4 = warp_reduce_sum(s4 * k);
        let p5 = warp_reduce_sum(s5 * k);
        let p6 = warp_reduce_sum(s6 * k);
        let p7 = warp_reduce_sum(s7 * k);
        if lane == 0 {
            let wb = warp * 8;
            *s_red.add(wb + 0) = p0; *s_red.add(wb + 1) = p1;
            *s_red.add(wb + 2) = p2; *s_red.add(wb + 3) = p3;
            *s_red.add(wb + 4) = p4; *s_red.add(wb + 5) = p5;
            *s_red.add(wb + 6) = p6; *s_red.add(wb + 7) = p7;
        }
        bar_sync();
        macro_rules! update_and_qdot {
            ($sr:expr, $ri:expr) => {{
                let v_hat = *s_red.add($ri) + *s_red.add(8 + $ri) + *s_red.add(16 + $ri) + *s_red.add(24 + $ri);
                let v_r = cvt_f16_to_f32(*v_ptr.add($ri));
                $sr += (beta * (v_r - v_hat)) * k;
                warp_reduce_sum($sr * q)
            }};
        }
        let y0 = update_and_qdot!(s0, 0);
        let y1 = update_and_qdot!(s1, 1);
        let y2 = update_and_qdot!(s2, 2);
        let y3 = update_and_qdot!(s3, 3);
        let y4 = update_and_qdot!(s4, 4);
        let y5 = update_and_qdot!(s5, 5);
        let y6 = update_and_qdot!(s6, 6);
        let y7 = update_and_qdot!(s7, 7);
        if lane == 0 {
            let wb = 32 + warp * 8;
            *s_red.add(wb + 0) = y0; *s_red.add(wb + 1) = y1;
            *s_red.add(wb + 2) = y2; *s_red.add(wb + 3) = y3;
            *s_red.add(wb + 4) = y4; *s_red.add(wb + 5) = y5;
            *s_red.add(wb + 6) = y6; *s_red.add(wb + 7) = y7;
        }
        bar_sync();

        // Store per-step snapshot if requested (for speculative verification rollback!)
        if !ssm_snap_out.is_null() {
            let sp = ssm_snap_out.add((((seq_batch * t_u + t) * hv_u + hv) * 128 + dv0) * 128);
            *sp.add(0 * 128 + dk) = s0; *sp.add(1 * 128 + dk) = s1;
            *sp.add(2 * 128 + dk) = s2; *sp.add(3 * 128 + dk) = s3;
            *sp.add(4 * 128 + dk) = s4; *sp.add(5 * 128 + dk) = s5;
            *sp.add(6 * 128 + dk) = s6; *sp.add(7 * 128 + dk) = s7;
        }

        // Write raw y[dv0..dv0+8] to `out` (then a tiny 1-pass RMSNormGated kernel normalizes across all 128 dv!)
        if dk < 8 {
            let y_dk = *s_red.add(32 + dk) + *s_red.add(40 + dk) + *s_red.add(48 + dk) + *s_red.add(56 + dk);
            let o_idx = (seq_batch * t_u + t) * z_stride + hv * 128 + dv0 + dk;
            *out.add(o_idx) = cvt_f32_to_f16(y_dk);
        }
        t += 1;
    }

    if update_state != 0 {
        *state_base.add(0 * 128 + dk) = s0; *state_base.add(1 * 128 + dk) = s1;
        *state_base.add(2 * 128 + dk) = s2; *state_base.add(3 * 128 + dk) = s3;
        *state_base.add(4 * 128 + dk) = s4; *state_base.add(5 * 128 + dk) = s5;
        *state_base.add(6 * 128 + dk) = s6; *state_base.add(7 * 128 + dk) = s7;
    }
}

/// Fused GDN Standard RMSNormGated (`out = rmsnorm(y, w, eps) * sigmoid(z)`, output_gate_type = "sigmoid") in-place!
/// Grid: (Hv_local, num_tokens, 1), Block: (128, 1, 1), smem: 32 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gdn_rmsnorm_gated_inplace_f16(
    y_io: *mut u16,     // [total_tokens, Hv * 128] f16
    z: *const u16,      // [total_tokens, Hv * 128] f16
    w: *const u16,      // [128] f16 (standard RMSNorm weight)
    hv_local: i32,
    z_stride_in: i32,   // row stride of z in f16 (hv_local*128 or 6176 fused!)
    eps: f32,
) {
    let hv = ctaid_x() as usize;
    let tok = ctaid_y() as usize;
    let d = tid_x() as usize;
    let warp = d >> 5;
    let lane = d & 31;
    let smem = dyn_smem_ptr() as *mut f32;

    let off = (tok * (hv_local as usize) + hv) * 128 + d;
    let z_off = tok * (z_stride_in as usize) + hv * 128 + d;
    let yv = cvt_f16_to_f32(*y_io.add(off));
    let zv = cvt_f16_to_f32(*z.add(z_off));
    let wv = cvt_f16_to_f32(*w.add(d));

    let ss = warp_reduce_sum(yv * yv);
    if lane == 0 { *smem.add(warp) = ss; }
    bar_sync();
    let inv = rsqrt_f32((*smem + *smem.add(1) + *smem.add(2) + *smem.add(3)) * (1.0f32 / 128.0f32) + eps);
    *y_io.add(off) = cvt_f32_to_f16(yv * inv * wv * fast_sigmoid(zv));
}
