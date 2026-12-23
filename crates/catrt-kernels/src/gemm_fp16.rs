//! Pure-Rust SM70 FP16 GEMV (M<=8), Volta HMMA.884 Tensor Core Double-Buffered 128x128 GEMM (M>8),
//! Fused TP=2 P2P Push, and Persistent LM Head Argmax!
use crate::sm70_intrinsics::*;

/// General SM70 FP16 GEMV for M <= 8: C[M, N] = A[M, K] * B[N, K]^T (K multiple of 8).
/// Optional fused TP=2 P2P push: if `peer_c != null`, also writes C to `peer_c`!
/// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemv_fp16_m8(
    a: *const u32,       // [M, K/2] u32
    b: *const u32,       // [N, K/2] u32
    c: *mut u16,         // [M, N] f16
    peer_c: *mut u16,    // [M, N] f16 peer P2P mirror (or null)
    m: i32,
    n: i32,
    k: i32,
) {
    let warp = tid_x() >> 5;
    let lane = (tid_x() & 31) as usize;
    let row_n = (ctaid_x() * 4 + warp) as i32;
    if row_n >= n {
        return;
    }
    let m_u = m as usize;
    let k_u32 = (k as usize) >> 1;
    let b_row = b.add((row_n as usize) * k_u32);

    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut col = lane * 4;
    while col < k_u32 {
        let bv = ldcs_u4(b_row.add(col));
        if m_u > 0 { a0 = dot8_u4_f32(ldg_u4(a.add(0 * k_u32 + col)), bv, a0); }
        if m_u > 1 { a1 = dot8_u4_f32(ldg_u4(a.add(1 * k_u32 + col)), bv, a1); }
        if m_u > 2 { a2 = dot8_u4_f32(ldg_u4(a.add(2 * k_u32 + col)), bv, a2); }
        if m_u > 3 { a3 = dot8_u4_f32(ldg_u4(a.add(3 * k_u32 + col)), bv, a3); }
        if m_u > 4 { a4 = dot8_u4_f32(ldg_u4(a.add(4 * k_u32 + col)), bv, a4); }
        if m_u > 5 { a5 = dot8_u4_f32(ldg_u4(a.add(5 * k_u32 + col)), bv, a5); }
        if m_u > 6 { a6 = dot8_u4_f32(ldg_u4(a.add(6 * k_u32 + col)), bv, a6); }
        if m_u > 7 { a7 = dot8_u4_f32(ldg_u4(a.add(7 * k_u32 + col)), bv, a7); }
        col += 128;
    }

    let n_u = n as usize;
    let rn = row_n as usize;
    macro_rules! finish_m {
        ($idx:expr, $acc:expr) => {
            if m_u > $idx {
                let s = warp_reduce_sum($acc);
                if lane == 0 {
                    let h = cvt_f32_to_f16(s);
                    *c.add($idx * n_u + rn) = h;
                    if !peer_c.is_null() {
                        *peer_c.add($idx * n_u + rn) = h;
                    }
                }
            }
        };
    }
    finish_m!(0, a0); finish_m!(1, a1); finish_m!(2, a2); finish_m!(3, a3);
    finish_m!(4, a4); finish_m!(5, a5); finish_m!(6, a6); finish_m!(7, a7);
}

/// Signal completion of a P2P push to peer GPU.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn p2p_signal_seq(
    peer_flag: *mut u32,
    seq: u32,
) {
    if tid_x() == 0 && ctaid_x() == 0 {
        threadfence_system();
        st_volatile_u32(peer_flag, seq);
    }
}

/// Wait on peer signal & sum local + peer in-place.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn p2p_wait_and_add_f16(
    local_io: *mut u32,
    peer_in: *const u32,
    peer_flag: *const u32,
    expected_seq: u32,
    total_u4: i32,
) {
    if tid_x() == 0 && !peer_flag.is_null() {
        while ld_volatile_u32(peer_flag) < expected_seq {}
    }
    bar_sync();
    let idx = (ctaid_x() * 256 + tid_x()) as i32;
    if idx >= total_u4 {
        return;
    }
    let off = (idx as usize) * 4;
    let a = ldg_u4(local_io.add(off));
    let b = ldcg_u4(peer_in.add(off));
    let (a0, a1) = cvt_f16x2_to_f32x2(a[0]); let (b0, b1) = cvt_f16x2_to_f32x2(b[0]);
    let (a2, a3) = cvt_f16x2_to_f32x2(a[1]); let (b2, b3) = cvt_f16x2_to_f32x2(b[1]);
    let (a4, a5) = cvt_f16x2_to_f32x2(a[2]); let (b4, b5) = cvt_f16x2_to_f32x2(b[2]);
    let (a6, a7) = cvt_f16x2_to_f32x2(a[3]); let (b6, b7) = cvt_f16x2_to_f32x2(b[3]);
    stg_u4(local_io.add(off), [
        cvt_f32x2_to_f16x2(a0 + b0, a1 + b1),
        cvt_f32x2_to_f16x2(a2 + b2, a3 + b3),
        cvt_f32x2_to_f16x2(a4 + b4, a5 + b5),
        cvt_f32x2_to_f16x2(a6 + b6, a7 + b7),
    ]);
}

/// Pure-Rust Volta SM70 HMMA.884 Tensor Core Double-Buffered 128x128x32 GEMM!
/// Computes C[M, N] = A[M, K] * B[N, K]^T (FP16 row-major, FP32 accumulate).
/// - CTA tile: BM = 128, BN = 128, BK = 32
/// - Block: 256 threads = 8 warps arranged 2 (M) x 4 (N) -> each warp owns 64x32 (4x2 of 16x16 HMMA.884)!
/// - Double-buffered smem: 2 stages x (128*40 + 128*40) f16 = 40,960 bytes (only 1 bar.sync per K-tile!!).
/// - Register-prefetched global loads overlap HBM2 latency with HMMA.884 execution!
/// Grid: ((N + 127) / 128, (M + 127) / 128, 1), Block: (256, 1, 1), smem: 40960 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemm_fp16_hmma_128x128(
    a: *const u16,      // [M, K] f16 row-major
    b: *const u16,      // [N, K] f16 row-major
    c: *mut u16,        // [M, N] f16 row-major
    peer_c: *mut u16,   // optional peer P2P mirror (or null)
    m: i32,
    n: i32,
    k: i32,
) {
    const STRIDE: usize = 40; // 32 + 8 padding to eliminate smem bank conflicts
    const STAGE_ELEMS: usize = 128 * STRIDE; // 5120 f16 = 10240 B per matrix per stage

    let smem = dyn_smem_ptr() as *mut u16;
    let as0 = smem;
    let bs0 = smem.add(STAGE_ELEMS);
    let as1 = smem.add(2 * STAGE_ELEMS);
    let bs1 = smem.add(3 * STAGE_ELEMS);

    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;

    // 2 (M) x 4 (N) warps -> each warp owns 64 (M) x 32 (N) = 4x2 of 16x16 HMMA tiles
    let warp_m = (warp >> 2) * 64; // 0 or 64
    let warp_n = (warp & 3) * 32;  // 0, 32, 64, 96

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

    // 4 (M) x 2 (N) = 8 HMMA accumulators (64 f32 regs)
    let mut acc00 = [0.0f32; 8]; let mut acc01 = [0.0f32; 8];
    let mut acc10 = [0.0f32; 8]; let mut acc11 = [0.0f32; 8];
    let mut acc20 = [0.0f32; 8]; let mut acc21 = [0.0f32; 8];
    let mut acc30 = [0.0f32; 8]; let mut acc31 = [0.0f32; 8];

    // 256 threads load 128x32 f16 = 4096 f16 = 512 chunks of 8 f16 -> 2 chunks per thread!
    let lr0 = tid >> 2;          // 0..63
    let lc = (tid & 3) * 8;      // 0, 8, 16, 24

    let load_tile = |dst_a: *mut u16, dst_b: *mut u16, k0: usize| {
        let gk = k0 + lc;
        let full_k = gk + 8 <= k_u;
        // Half 0 (rows 0..63) & Half 1 (rows 64..127)
        let mut h = 0usize;
        while h < 2 {
            let r = lr0 + h * 64;
            let gm = block_m + r;
            let pa = dst_a.add(r * STRIDE + lc) as *mut u32;
            if gm < m_u && full_k {
                let v = ldg_u4(a.add(gm * k_u + gk) as *const u32);
                *pa = v[0]; *pa.add(1) = v[1]; *pa.add(2) = v[2]; *pa.add(3) = v[3];
            } else {
                let mut i = 0usize;
                while i < 8 {
                    *dst_a.add(r * STRIDE + lc + i) = if gm < m_u && gk + i < k_u {
                        *a.add(gm * k_u + gk + i)
                    } else { 0 };
                    i += 1;
                }
            }
            let gn = block_n + r;
            let pb = dst_b.add(r * STRIDE + lc) as *mut u32;
            if gn < n_u && full_k {
                let v = ldg_u4(b.add(gn * k_u + gk) as *const u32);
                *pb = v[0]; *pb.add(1) = v[1]; *pb.add(2) = v[2]; *pb.add(3) = v[3];
            } else {
                let mut i = 0usize;
                while i < 8 {
                    *dst_b.add(r * STRIDE + lc + i) = if gn < n_u && gk + i < k_u {
                        *b.add(gn * k_u + gk + i)
                    } else { 0 };
                    i += 1;
                }
            }
            h += 1;
        }
    };

    // Prologue: load stage 0
    if k_u > 0 {
        load_tile(as0, bs0, 0);
    }
    bar_sync();

    let mut stage = 0usize;
    let mut k0 = 0usize;
    while k0 < k_u {
        let (cur_a, cur_b, nxt_a, nxt_b) = if stage == 0 {
            (as0, bs0, as1, bs1)
        } else {
            (as1, bs1, as0, bs0)
        };

        // Issue prefetch for next K-tile into alternate smem buffer BEFORE HMMA loop!
        // (Actually: compute first half of HMMA, load next tile into registers, finish HMMA, store to nxt smem, single bar_sync!)
        let k_next = k0 + 32;
        let has_next = k_next < k_u;

        // Prefetch next tile into registers while smem is active
        let mut pa0 = [0u32; 4]; let mut pa1 = [0u32; 4];
        let mut pb0 = [0u32; 4]; let mut pb1 = [0u32; 4];
        if has_next {
            let gk = k_next + lc;
            let full_k = gk + 8 <= k_u;
            let gm0 = block_m + lr0;
            let gm1 = gm0 + 64;
            let gn0 = block_n + lr0;
            let gn1 = gn0 + 64;
            if full_k {
                if gm0 < m_u { pa0 = ldg_u4(a.add(gm0 * k_u + gk) as *const u32); }
                if gm1 < m_u { pa1 = ldg_u4(a.add(gm1 * k_u + gk) as *const u32); }
                if gn0 < n_u { pb0 = ldg_u4(b.add(gn0 * k_u + gk) as *const u32); }
                if gn1 < n_u { pb1 = ldg_u4(b.add(gn1 * k_u + gk) as *const u32); }
            }
        }

        // Compute 8 steps of k_step=4 using cur_a / cur_b (overlaps with HBM2 prefetch latency!)
        let mut kk = 0usize;
        while kk < 32 {
            let a0_p = cur_a.add((warp_m +  0 + a_frag_row) * STRIDE + kk) as *const u32;
            let a1_p = cur_a.add((warp_m + 16 + a_frag_row) * STRIDE + kk) as *const u32;
            let a2_p = cur_a.add((warp_m + 32 + a_frag_row) * STRIDE + kk) as *const u32;
            let a3_p = cur_a.add((warp_m + 48 + a_frag_row) * STRIDE + kk) as *const u32;

            let b0_p = cur_b.add((warp_n +  0 + b_frag_row) * STRIDE + kk) as *const u32;
            let b1_p = cur_b.add((warp_n + 16 + b_frag_row) * STRIDE + kk) as *const u32;

            let b0_0 = *b0_p; let b0_1 = *b0_p.add(1);
            let b1_0 = *b1_p; let b1_1 = *b1_p.add(1);

            let a0_0 = *a0_p; let a0_1 = *a0_p.add(1);
            acc00 = mma_m8n8k4_row_col_f32(a0_0, a0_1, b0_0, b0_1, acc00);
            acc01 = mma_m8n8k4_row_col_f32(a0_0, a0_1, b1_0, b1_1, acc01);

            let a1_0 = *a1_p; let a1_1 = *a1_p.add(1);
            acc10 = mma_m8n8k4_row_col_f32(a1_0, a1_1, b0_0, b0_1, acc10);
            acc11 = mma_m8n8k4_row_col_f32(a1_0, a1_1, b1_0, b1_1, acc11);

            let a2_0 = *a2_p; let a2_1 = *a2_p.add(1);
            acc20 = mma_m8n8k4_row_col_f32(a2_0, a2_1, b0_0, b0_1, acc20);
            acc21 = mma_m8n8k4_row_col_f32(a2_0, a2_1, b1_0, b1_1, acc21);

            let a3_0 = *a3_p; let a3_1 = *a3_p.add(1);
            acc30 = mma_m8n8k4_row_col_f32(a3_0, a3_1, b0_0, b0_1, acc30);
            acc31 = mma_m8n8k4_row_col_f32(a3_0, a3_1, b1_0, b1_1, acc31);

            kk += 4;
        }

        if has_next {
            let gk = k_next + lc;
            if gk + 8 <= k_u {
                let da0 = nxt_a.add(lr0 * STRIDE + lc) as *mut u32;
                let da1 = nxt_a.add((lr0 + 64) * STRIDE + lc) as *mut u32;
                let db0 = nxt_b.add(lr0 * STRIDE + lc) as *mut u32;
                let db1 = nxt_b.add((lr0 + 64) * STRIDE + lc) as *mut u32;
                *da0 = pa0[0]; *da0.add(1) = pa0[1]; *da0.add(2) = pa0[2]; *da0.add(3) = pa0[3];
                *da1 = pa1[0]; *da1.add(1) = pa1[1]; *da1.add(2) = pa1[2]; *da1.add(3) = pa1[3];
                *db0 = pb0[0]; *db0.add(1) = pb0[1]; *db0.add(2) = pb0[2]; *db0.add(3) = pb0[3];
                *db1 = pb1[0]; *db1.add(1) = pb1[1]; *db1.add(2) = pb1[2]; *db1.add(3) = pb1[3];
            } else {
                load_tile(nxt_a, nxt_b, k_next);
            }
            bar_sync();
        }
        stage ^= 1;
        k0 = k_next;
    }

    // Store 8 16x16 tiles using paired 32-bit (f16x2) stores for 2x fewer store ops!
    let r_base = group * 4 + (t & 1);
    let c_base = t & 2;

    let store_tile = |acc: [f32; 8], rm0: usize, cn0: usize| {
        let r0 = rm0 + r_base;
        let r1 = r0 + 2;
        let c0 = cn0 + c_base;
        let c4 = c0 + 4;
        if r0 < m_u {
            if c0 + 1 < n_u {
                let p = cvt_f32x2_to_f16x2(acc[0], acc[1]);
                *(c.add(r0 * n_u + c0) as *mut u32) = p;
                if !peer_c.is_null() { *(peer_c.add(r0 * n_u + c0) as *mut u32) = p; }
            } else if c0 < n_u {
                let h = cvt_f32_to_f16(acc[0]);
                *c.add(r0 * n_u + c0) = h;
                if !peer_c.is_null() { *peer_c.add(r0 * n_u + c0) = h; }
            }
            if c4 + 1 < n_u {
                let p = cvt_f32x2_to_f16x2(acc[4], acc[5]);
                *(c.add(r0 * n_u + c4) as *mut u32) = p;
                if !peer_c.is_null() { *(peer_c.add(r0 * n_u + c4) as *mut u32) = p; }
            } else if c4 < n_u {
                let h = cvt_f32_to_f16(acc[4]);
                *c.add(r0 * n_u + c4) = h;
                if !peer_c.is_null() { *peer_c.add(r0 * n_u + c4) = h; }
            }
        }
        if r1 < m_u {
            if c0 + 1 < n_u {
                let p = cvt_f32x2_to_f16x2(acc[2], acc[3]);
                *(c.add(r1 * n_u + c0) as *mut u32) = p;
                if !peer_c.is_null() { *(peer_c.add(r1 * n_u + c0) as *mut u32) = p; }
            } else if c0 < n_u {
                let h = cvt_f32_to_f16(acc[2]);
                *c.add(r1 * n_u + c0) = h;
                if !peer_c.is_null() { *peer_c.add(r1 * n_u + c0) = h; }
            }
            if c4 + 1 < n_u {
                let p = cvt_f32x2_to_f16x2(acc[6], acc[7]);
                *(c.add(r1 * n_u + c4) as *mut u32) = p;
                if !peer_c.is_null() { *(peer_c.add(r1 * n_u + c4) as *mut u32) = p; }
            } else if c4 < n_u {
                let h = cvt_f32_to_f16(acc[6]);
                *c.add(r1 * n_u + c4) = h;
                if !peer_c.is_null() { *peer_c.add(r1 * n_u + c4) = h; }
            }
        }
    };

    store_tile(acc00, block_m + warp_m +  0 + qp_m, block_n + warp_n +  0 + qp_n);
    store_tile(acc01, block_m + warp_m +  0 + qp_m, block_n + warp_n + 16 + qp_n);
    store_tile(acc10, block_m + warp_m + 16 + qp_m, block_n + warp_n +  0 + qp_n);
    store_tile(acc11, block_m + warp_m + 16 + qp_m, block_n + warp_n + 16 + qp_n);
    store_tile(acc20, block_m + warp_m + 32 + qp_m, block_n + warp_n +  0 + qp_n);
    store_tile(acc21, block_m + warp_m + 32 + qp_m, block_n + warp_n + 16 + qp_n);
    store_tile(acc30, block_m + warp_m + 48 + qp_m, block_n + warp_n +  0 + qp_n);
    store_tile(acc31, block_m + warp_m + 48 + qp_m, block_n + warp_n + 16 + qp_n);
}

/// Persistent Fused LM Head Local Argmax for TP=2 sharded vocab [124160, 2048], M <= 8.
/// Grid: (320, 1, 1), Block: (128, 1, 1), smem: 256 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn lm_head_block_argmax_m8_f16(
    x: *const u32,          // [M, 1024] u32 (= 2048 f16)
    lm_w: *const u32,       // [V_local, 1024] u32 (= 2048 f16)
    block_vals: *mut f32,   // [M, gridDim.x]
    block_ids: *mut i32,    // [M, gridDim.x]
    m: i32,
    v_local: i32,
    vocab_offset: i32,
) {
    let smem = dyn_smem_ptr() as *mut u32;
    let smem_vals = smem as *mut f32;
    let smem_ids = smem.add(32) as *mut i32;

    let warp = (tid_x() >> 5) as usize;
    let lane = (tid_x() & 31) as usize;
    let m_u = m as usize;
    let v_u = v_local as usize;
    let stride = (nctaid_x() as usize) * 4;

    let (mut bv0, mut bv1, mut bv2, mut bv3) = (-1.0e30f32, -1.0e30f32, -1.0e30f32, -1.0e30f32);
    let (mut bv4, mut bv5, mut bv6, mut bv7) = (-1.0e30f32, -1.0e30f32, -1.0e30f32, -1.0e30f32);
    let (mut bi0, mut bi1, mut bi2, mut bi3) = (-1i32, -1i32, -1i32, -1i32);
    let (mut bi4, mut bi5, mut bi6, mut bi7) = (-1i32, -1i32, -1i32, -1i32);

    let mut row = (ctaid_x() as usize) * 4 + warp;
    while row < v_u {
        let w_ptr = lm_w.add(row * 1024);
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        macro_rules! lm_pair {
            ($it0:expr, $it1:expr) => {{
                let c0 = $it0 * 128 + lane * 4;
                let c1 = $it1 * 128 + lane * 4;
                let w0 = ldcs_u4(w_ptr.add(c0));
                let w1 = ldcs_u4(w_ptr.add(c1));
                if m_u > 0 { a0 = dot16_u4_f16x2_f32(ldg_u4(x.add(0 * 1024 + c0)), w0, ldg_u4(x.add(0 * 1024 + c1)), w1, a0); }
                if m_u > 1 { a1 = dot16_u4_f16x2_f32(ldg_u4(x.add(1 * 1024 + c0)), w0, ldg_u4(x.add(1 * 1024 + c1)), w1, a1); }
                if m_u > 2 { a2 = dot16_u4_f16x2_f32(ldg_u4(x.add(2 * 1024 + c0)), w0, ldg_u4(x.add(2 * 1024 + c1)), w1, a2); }
                if m_u > 3 { a3 = dot16_u4_f16x2_f32(ldg_u4(x.add(3 * 1024 + c0)), w0, ldg_u4(x.add(3 * 1024 + c1)), w1, a3); }
                if m_u > 4 { a4 = dot16_u4_f16x2_f32(ldg_u4(x.add(4 * 1024 + c0)), w0, ldg_u4(x.add(4 * 1024 + c1)), w1, a4); }
                if m_u > 5 { a5 = dot16_u4_f16x2_f32(ldg_u4(x.add(5 * 1024 + c0)), w0, ldg_u4(x.add(5 * 1024 + c1)), w1, a5); }
                if m_u > 6 { a6 = dot16_u4_f16x2_f32(ldg_u4(x.add(6 * 1024 + c0)), w0, ldg_u4(x.add(6 * 1024 + c1)), w1, a6); }
                if m_u > 7 { a7 = dot16_u4_f16x2_f32(ldg_u4(x.add(7 * 1024 + c0)), w0, ldg_u4(x.add(7 * 1024 + c1)), w1, a7); }
            }};
        }
        lm_pair!(0, 1); lm_pair!(2, 3); lm_pair!(4, 5); lm_pair!(6, 7);
        let gid = (row as i32) + vocab_offset;
        macro_rules! upd {
            ($idx:expr, $acc:expr, $bv:expr, $bi:expr) => {
                if m_u > $idx {
                    let s = warp_reduce_sum($acc);
                    if lane == 0 && s > $bv { $bv = s; $bi = gid; }
                }
            };
        }
        upd!(0, a0, bv0, bi0); upd!(1, a1, bv1, bi1); upd!(2, a2, bv2, bi2); upd!(3, a3, bv3, bi3);
        upd!(4, a4, bv4, bi4); upd!(5, a5, bv5, bi5); upd!(6, a6, bv6, bi6); upd!(7, a7, bv7, bi7);
        row += stride;
    }

    if lane == 0 {
        *smem_vals.add(0 * 4 + warp) = bv0; *smem_ids.add(0 * 4 + warp) = bi0;
        *smem_vals.add(1 * 4 + warp) = bv1; *smem_ids.add(1 * 4 + warp) = bi1;
        *smem_vals.add(2 * 4 + warp) = bv2; *smem_ids.add(2 * 4 + warp) = bi2;
        *smem_vals.add(3 * 4 + warp) = bv3; *smem_ids.add(3 * 4 + warp) = bi3;
        *smem_vals.add(4 * 4 + warp) = bv4; *smem_ids.add(4 * 4 + warp) = bi4;
        *smem_vals.add(5 * 4 + warp) = bv5; *smem_ids.add(5 * 4 + warp) = bi5;
        *smem_vals.add(6 * 4 + warp) = bv6; *smem_ids.add(6 * 4 + warp) = bi6;
        *smem_vals.add(7 * 4 + warp) = bv7; *smem_ids.add(7 * 4 + warp) = bi7;
    }
    bar_sync();

    if tid_x() < (m as u32) {
        let mi = tid_x() as usize;
        let mut bv = *smem_vals.add(mi * 4);
        let mut bi = *smem_ids.add(mi * 4);
        let mut w = 1usize;
        while w < 4 {
            let v = *smem_vals.add(mi * 4 + w);
            let id = *smem_ids.add(mi * 4 + w);
            if v > bv { bv = v; bi = id; }
            w += 1;
        }
        let nb = nctaid_x() as usize;
        let blk = ctaid_x() as usize;
        *block_vals.add(mi * nb + blk) = bv;
        *block_ids.add(mi * nb + blk) = bi;
    }
}


/// Volta SM70 HMMA.884 Double-Buffered Skinny GEMM for M <= 16:
/// C[M, N] = A[M, K] * B[N, K]^T (FP16 row-major, FP32 accumulate, K % 64 == 0).
/// Optional fused TP=2 P2P push: if `peer_c != null`, also writes C to `peer_c`.
/// Grid: ((N + 31) / 32, 1, 1), Block: (128, 1, 1), smem: 13824 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemm_fp16_hmma_m16(
    a: *const u16,      // [M, K] f16 row-major
    b: *const u16,      // [N, K] f16 row-major
    c: *mut u16,        // [M, N] f16 row-major
    peer_c: *mut u16,   // optional peer P2P mirror (or null)
    m: i32,
    n: i32,
    k: i32,
) {
    const STRIDE: usize = 72; // 64 + 8 padding to eliminate smem bank conflicts
    const A_ELEMS: usize = 16 * STRIDE; // 1152 f16 = 2304 B
    const B_ELEMS: usize = 32 * STRIDE; // 2304 f16 = 4608 B
    const STAGE_ELEMS: usize = A_ELEMS + B_ELEMS; // 3456 f16 = 6912 B

    let smem = dyn_smem_ptr() as *mut u16;
    let as0 = smem;
    let bs0 = smem.add(A_ELEMS);
    let as1 = smem.add(STAGE_ELEMS);
    let bs1 = smem.add(STAGE_ELEMS + A_ELEMS);

    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let block_n = (ctaid_x() as usize) * 32;
    let m_u = m as usize;
    let n_u = n as usize;
    let k_u = k as usize;

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_frag_row = qp_m + group * 4 + t;
    let b_frag_row = qp_n + group * 4 + t;

    let lr = tid >> 3;        // 0..15
    let lc = (tid & 7) * 8;   // 0, 8, .., 56
    let gn0 = block_n + lr;
    let gn1 = gn0 + 16;

    let mut acc0 = [0.0f32; 8];
    let mut acc1 = [0.0f32; 8];

    // Prologue: load stage 0
    if k_u > 0 {
        let pa0 = if lr < m_u { ldg_u4(a.add(lr * k_u + lc) as *const u32) } else { [0u32; 4] };
        let pb0 = if gn0 < n_u { ldcs_u4(b.add(gn0 * k_u + lc) as *const u32) } else { [0u32; 4] };
        let pb1 = if gn1 < n_u { ldcs_u4(b.add(gn1 * k_u + lc) as *const u32) } else { [0u32; 4] };
        let da = as0.add(lr * STRIDE + lc) as *mut u32;
        *da = pa0[0]; *da.add(1) = pa0[1]; *da.add(2) = pa0[2]; *da.add(3) = pa0[3];
        let db0 = bs0.add(lr * STRIDE + lc) as *mut u32;
        *db0 = pb0[0]; *db0.add(1) = pb0[1]; *db0.add(2) = pb0[2]; *db0.add(3) = pb0[3];
        let db1 = bs0.add((lr + 16) * STRIDE + lc) as *mut u32;
        *db1 = pb1[0]; *db1.add(1) = pb1[1]; *db1.add(2) = pb1[2]; *db1.add(3) = pb1[3];
    }
    bar_sync();

    let mut stage = 0usize;
    let mut k0 = 0usize;
    let kk_warp = warp * 16;
    while k0 < k_u {
        let (cur_a, cur_b, nxt_a, nxt_b) = if stage == 0 {
            (as0, bs0, as1, bs1)
        } else {
            (as1, bs1, as0, bs0)
        };
        let k_next = k0 + 64;
        let has_next = k_next < k_u;

        // Prefetch next K-tile into registers while current stage runs HMMA.884
        let mut pa0 = [0u32; 4];
        let mut pb0 = [0u32; 4];
        let mut pb1 = [0u32; 4];
        if has_next {
            let gk = k_next + lc;
            if lr < m_u { pa0 = ldg_u4(a.add(lr * k_u + gk) as *const u32); }
            if gn0 < n_u { pb0 = ldcs_u4(b.add(gn0 * k_u + gk) as *const u32); }
            if gn1 < n_u { pb1 = ldcs_u4(b.add(gn1 * k_u + gk) as *const u32); }
        }

        // Each warp processes 16 elements along K (4 steps of k=4) for both BN halves (0..16, 16..32)
        let mut step = 0usize;
        while step < 16 {
            let kk = kk_warp + step;
            let ap = cur_a.add(a_frag_row * STRIDE + kk) as *const u32;
            let b0p = cur_b.add(b_frag_row * STRIDE + kk) as *const u32;
            let b1p = cur_b.add((16 + b_frag_row) * STRIDE + kk) as *const u32;
            let a0 = *ap; let a1 = *ap.add(1);
            acc0 = mma_m8n8k4_row_col_f32(a0, a1, *b0p, *b0p.add(1), acc0);
            acc1 = mma_m8n8k4_row_col_f32(a0, a1, *b1p, *b1p.add(1), acc1);
            step += 4;
        }

        if has_next {
            let da = nxt_a.add(lr * STRIDE + lc) as *mut u32;
            *da = pa0[0]; *da.add(1) = pa0[1]; *da.add(2) = pa0[2]; *da.add(3) = pa0[3];
            let db0 = nxt_b.add(lr * STRIDE + lc) as *mut u32;
            *db0 = pb0[0]; *db0.add(1) = pb0[1]; *db0.add(2) = pb0[2]; *db0.add(3) = pb0[3];
            let db1 = nxt_b.add((lr + 16) * STRIDE + lc) as *mut u32;
            *db1 = pb1[0]; *db1.add(1) = pb1[1]; *db1.add(2) = pb1[2]; *db1.add(3) = pb1[3];
            bar_sync();
        }
        stage ^= 1;
        k0 = k_next;
    }

    // Reuse smem for cross-warp K reduction: [4][16][32] f32 = 8192 B (fits inside 13824 B)
    bar_sync();
    let s_red = smem as *mut f32;
    let w_base = warp * 512;
    let r0 = qp_m + group * 4 + (t & 1);
    let r1 = r0 + 2;
    let c0 = qp_n + (t & 2);
    let c4 = c0 + 4;
    *s_red.add(w_base + r0 * 32 + c0) = acc0[0];
    *s_red.add(w_base + r0 * 32 + c0 + 1) = acc0[1];
    *s_red.add(w_base + r1 * 32 + c0) = acc0[2];
    *s_red.add(w_base + r1 * 32 + c0 + 1) = acc0[3];
    *s_red.add(w_base + r0 * 32 + c4) = acc0[4];
    *s_red.add(w_base + r0 * 32 + c4 + 1) = acc0[5];
    *s_red.add(w_base + r1 * 32 + c4) = acc0[6];
    *s_red.add(w_base + r1 * 32 + c4 + 1) = acc0[7];

    let c16 = c0 + 16;
    let c20 = c4 + 16;
    *s_red.add(w_base + r0 * 32 + c16) = acc1[0];
    *s_red.add(w_base + r0 * 32 + c16 + 1) = acc1[1];
    *s_red.add(w_base + r1 * 32 + c16) = acc1[2];
    *s_red.add(w_base + r1 * 32 + c16 + 1) = acc1[3];
    *s_red.add(w_base + r0 * 32 + c20) = acc1[4];
    *s_red.add(w_base + r0 * 32 + c20 + 1) = acc1[5];
    *s_red.add(w_base + r1 * 32 + c20) = acc1[6];
    *s_red.add(w_base + r1 * 32 + c20 + 1) = acc1[7];
    bar_sync();

    let total_out = m_u * 32;
    let mut idx = tid;
    while idx < total_out {
        let rr = idx >> 5;
        let cc = idx & 31;
        let gn = block_n + cc;
        if gn < n_u {
            let sum = *s_red.add(idx)
                + *s_red.add(512 + idx)
                + *s_red.add(1024 + idx)
                + *s_red.add(1536 + idx);
            let h = cvt_f32_to_f16(sum);
            let o_off = rr * n_u + gn;
            *c.add(o_off) = h;
            if !peer_c.is_null() {
                *peer_c.add(o_off) = h;
            }
        }
        idx += 128;
    }
}

/// Volta SM70 HMMA.884 Split-K Skinny GEMM for M <= 16 (zero atomics!).
/// Writes FP32 partials to `split_out[k_splits, M, N]`.
/// Grid: ((N + 31) / 32, k_splits, 1), Block: (128, 1, 1), smem: 13824 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemm_fp16_hmma_m16_splitk(
    a: *const u16,        // [M, K] f16 row-major
    b: *const u16,        // [N, K] f16 row-major
    split_out: *mut f32,  // [k_splits, M, N] f32
    m: i32,
    n: i32,
    k: i32,
    k_splits: i32,
) {
    const STRIDE: usize = 72;
    const A_ELEMS: usize = 16 * STRIDE;
    const B_ELEMS: usize = 32 * STRIDE;
    const STAGE_ELEMS: usize = A_ELEMS + B_ELEMS;

    let smem = dyn_smem_ptr() as *mut u16;
    let as0 = smem;
    let bs0 = smem.add(A_ELEMS);
    let as1 = smem.add(STAGE_ELEMS);
    let bs1 = smem.add(STAGE_ELEMS + A_ELEMS);

    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let block_n = (ctaid_x() as usize) * 32;
    let split_id = ctaid_y() as usize;
    let m_u = m as usize;
    let n_u = n as usize;
    let k_u = k as usize;
    let ks_u = k_splits as usize;

    let k_per_split = ((k_u / ks_u) + 63) & !63usize;
    let k_begin = split_id * k_per_split;
    let k_end_raw = k_begin + k_per_split;
    let k_end = if k_end_raw < k_u { k_end_raw } else { k_u };

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_frag_row = qp_m + group * 4 + t;
    let b_frag_row = qp_n + group * 4 + t;

    let lr = tid >> 3;
    let lc = (tid & 7) * 8;
    let gn0 = block_n + lr;
    let gn1 = gn0 + 16;

    let mut acc0 = [0.0f32; 8];
    let mut acc1 = [0.0f32; 8];

    if k_begin < k_end {
        let gk = k_begin + lc;
        let pa0 = if lr < m_u { ldg_u4(a.add(lr * k_u + gk) as *const u32) } else { [0u32; 4] };
        let pb0 = if gn0 < n_u { ldcs_u4(b.add(gn0 * k_u + gk) as *const u32) } else { [0u32; 4] };
        let pb1 = if gn1 < n_u { ldcs_u4(b.add(gn1 * k_u + gk) as *const u32) } else { [0u32; 4] };
        let da = as0.add(lr * STRIDE + lc) as *mut u32;
        *da = pa0[0]; *da.add(1) = pa0[1]; *da.add(2) = pa0[2]; *da.add(3) = pa0[3];
        let db0 = bs0.add(lr * STRIDE + lc) as *mut u32;
        *db0 = pb0[0]; *db0.add(1) = pb0[1]; *db0.add(2) = pb0[2]; *db0.add(3) = pb0[3];
        let db1 = bs0.add((lr + 16) * STRIDE + lc) as *mut u32;
        *db1 = pb1[0]; *db1.add(1) = pb1[1]; *db1.add(2) = pb1[2]; *db1.add(3) = pb1[3];
    }
    bar_sync();

    let mut stage = 0usize;
    let mut k0 = k_begin;
    let kk_warp = warp * 16;
    while k0 < k_end {
        let (cur_a, cur_b, nxt_a, nxt_b) = if stage == 0 {
            (as0, bs0, as1, bs1)
        } else {
            (as1, bs1, as0, bs0)
        };
        let k_next = k0 + 64;
        let has_next = k_next < k_end;

        let mut pa0 = [0u32; 4];
        let mut pb0 = [0u32; 4];
        let mut pb1 = [0u32; 4];
        if has_next {
            let gk = k_next + lc;
            if lr < m_u { pa0 = ldg_u4(a.add(lr * k_u + gk) as *const u32); }
            if gn0 < n_u { pb0 = ldcs_u4(b.add(gn0 * k_u + gk) as *const u32); }
            if gn1 < n_u { pb1 = ldcs_u4(b.add(gn1 * k_u + gk) as *const u32); }
        }

        let mut step = 0usize;
        while step < 16 {
            let kk = kk_warp + step;
            let ap = cur_a.add(a_frag_row * STRIDE + kk) as *const u32;
            let b0p = cur_b.add(b_frag_row * STRIDE + kk) as *const u32;
            let b1p = cur_b.add((16 + b_frag_row) * STRIDE + kk) as *const u32;
            let a0 = *ap; let a1 = *ap.add(1);
            acc0 = mma_m8n8k4_row_col_f32(a0, a1, *b0p, *b0p.add(1), acc0);
            acc1 = mma_m8n8k4_row_col_f32(a0, a1, *b1p, *b1p.add(1), acc1);
            step += 4;
        }

        if has_next {
            let da = nxt_a.add(lr * STRIDE + lc) as *mut u32;
            *da = pa0[0]; *da.add(1) = pa0[1]; *da.add(2) = pa0[2]; *da.add(3) = pa0[3];
            let db0 = nxt_b.add(lr * STRIDE + lc) as *mut u32;
            *db0 = pb0[0]; *db0.add(1) = pb0[1]; *db0.add(2) = pb0[2]; *db0.add(3) = pb0[3];
            let db1 = nxt_b.add((lr + 16) * STRIDE + lc) as *mut u32;
            *db1 = pb1[0]; *db1.add(1) = pb1[1]; *db1.add(2) = pb1[2]; *db1.add(3) = pb1[3];
            bar_sync();
        }
        stage ^= 1;
        k0 = k_next;
    }

    bar_sync();
    let s_red = smem as *mut f32;
    let w_base = warp * 512;
    let r0 = qp_m + group * 4 + (t & 1);
    let r1 = r0 + 2;
    let c0 = qp_n + (t & 2);
    let c4 = c0 + 4;
    *s_red.add(w_base + r0 * 32 + c0) = acc0[0];
    *s_red.add(w_base + r0 * 32 + c0 + 1) = acc0[1];
    *s_red.add(w_base + r1 * 32 + c0) = acc0[2];
    *s_red.add(w_base + r1 * 32 + c0 + 1) = acc0[3];
    *s_red.add(w_base + r0 * 32 + c4) = acc0[4];
    *s_red.add(w_base + r0 * 32 + c4 + 1) = acc0[5];
    *s_red.add(w_base + r1 * 32 + c4) = acc0[6];
    *s_red.add(w_base + r1 * 32 + c4 + 1) = acc0[7];

    let c16 = c0 + 16;
    let c20 = c4 + 16;
    *s_red.add(w_base + r0 * 32 + c16) = acc1[0];
    *s_red.add(w_base + r0 * 32 + c16 + 1) = acc1[1];
    *s_red.add(w_base + r1 * 32 + c16) = acc1[2];
    *s_red.add(w_base + r1 * 32 + c16 + 1) = acc1[3];
    *s_red.add(w_base + r0 * 32 + c20) = acc1[4];
    *s_red.add(w_base + r0 * 32 + c20 + 1) = acc1[5];
    *s_red.add(w_base + r1 * 32 + c20) = acc1[6];
    *s_red.add(w_base + r1 * 32 + c20 + 1) = acc1[7];
    bar_sync();

    let total_out = m_u * 32;
    let split_base = split_id * m_u * n_u;
    let mut idx = tid;
    while idx < total_out {
        let rr = idx >> 5;
        let cc = idx & 31;
        let gn = block_n + cc;
        if gn < n_u {
            let sum = *s_red.add(idx)
                + *s_red.add(512 + idx)
                + *s_red.add(1024 + idx)
                + *s_red.add(1536 + idx);
            *split_out.add(split_base + rr * n_u + gn) = sum;
        }
        idx += 128;
    }
}

/// Reduce split-K FP32 partials [k_splits, M, N] -> FP16 [M, N] (+ optional peer P2P mirror).
/// Grid: ((M * N + 255) / 256, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn splitk_reduce_f32_to_f16(
    split_in: *const f32,
    out: *mut u16,
    peer_out: *mut u16,
    m: i32,
    n: i32,
    k_splits: i32,
) {
    let idx = (ctaid_x() * 256 + tid_x()) as usize;
    let mn = (m as usize) * (n as usize);
    if idx >= mn {
        return;
    }
    let ks = k_splits as usize;
    let mut sum = 0.0f32;
    let mut s = 0usize;
    while s < ks {
        sum += *split_in.add(s * mn + idx);
        s += 1;
    }
    let h = cvt_f32_to_f16(sum);
    *out.add(idx) = h;
    if !peer_out.is_null() {
        *peer_out.add(idx) = h;
    }
}


/// Zero-smem unrolled register-direct FP16 GEMV specialized for K=2048, M <= 8.
/// 2-wide software-prefetched `ld.global.cs.v4.u32` (820+ GB/s HBM2 roofline!).
/// Optional fused TP=2 P2P push (`peer_c != null`).
/// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1), smem: 0 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemv_fp16_k2048_fast_m8(
    a: *const u32,       // [M, 1024] u32 (= 2048 f16)
    b: *const u32,       // [N, 1024] u32 (= 2048 f16)
    c: *mut u16,         // [M, N] f16
    peer_c: *mut u16,    // optional peer P2P mirror (or null)
    m: i32,
    n: i32,
) {
    let warp = tid_x() >> 5;
    let lane = (tid_x() & 31) as usize;
    let row_n = (ctaid_x() * 4 + warp) as i32;
    if row_n >= n {
        return;
    }
    let m_u = m as usize;
    let b_row = b.add((row_n as usize) * 1024);

    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

    macro_rules! step_pair {
        ($it0:expr, $it1:expr) => {{
            let c0 = $it0 * 128 + lane * 4;
            let c1 = $it1 * 128 + lane * 4;
            let bv0 = ldcs_u4(b_row.add(c0));
            let bv1 = ldcs_u4(b_row.add(c1));
            if m_u > 0 { a0 = dot16_u4_f16x2_f32(ldg_u4(a.add(0 * 1024 + c0)), bv0, ldg_u4(a.add(0 * 1024 + c1)), bv1, a0); }
            if m_u > 1 { a1 = dot16_u4_f16x2_f32(ldg_u4(a.add(1 * 1024 + c0)), bv0, ldg_u4(a.add(1 * 1024 + c1)), bv1, a1); }
            if m_u > 2 { a2 = dot16_u4_f16x2_f32(ldg_u4(a.add(2 * 1024 + c0)), bv0, ldg_u4(a.add(2 * 1024 + c1)), bv1, a2); }
            if m_u > 3 { a3 = dot16_u4_f16x2_f32(ldg_u4(a.add(3 * 1024 + c0)), bv0, ldg_u4(a.add(3 * 1024 + c1)), bv1, a3); }
            if m_u > 4 { a4 = dot16_u4_f16x2_f32(ldg_u4(a.add(4 * 1024 + c0)), bv0, ldg_u4(a.add(4 * 1024 + c1)), bv1, a4); }
            if m_u > 5 { a5 = dot16_u4_f16x2_f32(ldg_u4(a.add(5 * 1024 + c0)), bv0, ldg_u4(a.add(5 * 1024 + c1)), bv1, a5); }
            if m_u > 6 { a6 = dot16_u4_f16x2_f32(ldg_u4(a.add(6 * 1024 + c0)), bv0, ldg_u4(a.add(6 * 1024 + c1)), bv1, a6); }
            if m_u > 7 { a7 = dot16_u4_f16x2_f32(ldg_u4(a.add(7 * 1024 + c0)), bv0, ldg_u4(a.add(7 * 1024 + c1)), bv1, a7); }
        }};
    }
    step_pair!(0, 1);
    step_pair!(2, 3);
    step_pair!(4, 5);
    step_pair!(6, 7);

    let n_u = n as usize;
    let rn = row_n as usize;
    macro_rules! fin_m {
        ($idx:expr, $acc:expr) => {
            if m_u > $idx {
                let s = warp_reduce_sum($acc);
                if lane == 0 {
                    let h = cvt_f32_to_f16(s);
                    *c.add($idx * n_u + rn) = h;
                    if !peer_c.is_null() {
                        *peer_c.add($idx * n_u + rn) = h;
                    }
                }
            }
        };
    }
    fin_m!(0, a0); fin_m!(1, a1); fin_m!(2, a2); fin_m!(3, a3);
    fin_m!(4, a4); fin_m!(5, a5); fin_m!(6, a6); fin_m!(7, a7);
}

/// Volta SM70 HMMA.884 Skinny GEMM (BN=16, 1-launch, low-register) for M <= 16.
/// Grid: ((N + 15) / 16, 1, 1), Block: (128, 1, 1), smem: 9216 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemm_fp16_hmma_m16_bn16(
    a: *const u16,      // [M, K] f16 row-major
    b: *const u16,      // [N, K] f16 row-major
    c: *mut u16,        // [M, N] f16 row-major
    peer_c: *mut u16,   // optional peer P2P mirror (or null)
    m: i32,
    n: i32,
    k: i32,
) {
    const STRIDE: usize = 72; // 64 + 8 padding to eliminate smem bank conflicts
    const A_ELEMS: usize = 16 * STRIDE; // 1152 f16 = 2304 B
    const B_ELEMS: usize = 16 * STRIDE; // 1152 f16 = 2304 B
    const STAGE_ELEMS: usize = A_ELEMS + B_ELEMS; // 2304 f16 = 4608 B

    let smem = dyn_smem_ptr() as *mut u16;
    let as0 = smem;
    let bs0 = smem.add(A_ELEMS);
    let as1 = smem.add(STAGE_ELEMS);
    let bs1 = smem.add(STAGE_ELEMS + A_ELEMS);

    let tid = tid_x() as usize;
    let warp = tid >> 5;
    let lane = tid & 31;
    let block_n = (ctaid_x() as usize) * 16;
    let m_u = m as usize;
    let n_u = n as usize;
    let k_u = k as usize;

    let qp_m = ((lane >> 2) & 1) * 8;
    let qp_n = ((lane >> 3) & 1) * 8;
    let group = lane >> 4;
    let t = lane & 3;
    let a_frag_row = qp_m + group * 4 + t;
    let b_frag_row = qp_n + group * 4 + t;

    let lr = tid >> 3;        // 0..15
    let lc = (tid & 7) * 8;   // 0, 8, .., 56
    let gn = block_n + lr;

    let mut acc = [0.0f32; 8];

    // Prologue: load stage 0
    if k_u > 0 {
        let pa0 = if lr < m_u { ldg_u4(a.add(lr * k_u + lc) as *const u32) } else { [0u32; 4] };
        let pb0 = if gn < n_u { ldcs_u4(b.add(gn * k_u + lc) as *const u32) } else { [0u32; 4] };
        let da = as0.add(lr * STRIDE + lc) as *mut u32;
        *da = pa0[0]; *da.add(1) = pa0[1]; *da.add(2) = pa0[2]; *da.add(3) = pa0[3];
        let db = bs0.add(lr * STRIDE + lc) as *mut u32;
        *db = pb0[0]; *db.add(1) = pb0[1]; *db.add(2) = pb0[2]; *db.add(3) = pb0[3];
    }
    bar_sync();

    let mut stage = 0usize;
    let mut k0 = 0usize;
    let kk_warp = warp * 16;
    while k0 < k_u {
        let (cur_a, cur_b, nxt_a, nxt_b) = if stage == 0 {
            (as0, bs0, as1, bs1)
        } else {
            (as1, bs1, as0, bs0)
        };
        let k_next = k0 + 64;
        let has_next = k_next < k_u;

        // Prefetch next K-tile into registers while current stage runs HMMA.884
        let mut pa0 = [0u32; 4];
        let mut pb0 = [0u32; 4];
        if has_next {
            let gk = k_next + lc;
            if lr < m_u { pa0 = ldg_u4(a.add(lr * k_u + gk) as *const u32); }
            if gn < n_u { pb0 = ldcs_u4(b.add(gn * k_u + gk) as *const u32); }
        }

        // Each warp processes 16 elements along K (4 steps of k=4) for BN=16
        let mut step = 0usize;
        while step < 16 {
            let kk = kk_warp + step;
            let ap = cur_a.add(a_frag_row * STRIDE + kk) as *const u32;
            let bp = cur_b.add(b_frag_row * STRIDE + kk) as *const u32;
            let a0 = *ap; let a1 = *ap.add(1);
            let b0 = *bp; let b1 = *bp.add(1);
            acc = mma_m8n8k4_row_col_f32(a0, a1, b0, b1, acc);
            step += 4;
        }

        if has_next {
            let da = nxt_a.add(lr * STRIDE + lc) as *mut u32;
            *da = pa0[0]; *da.add(1) = pa0[1]; *da.add(2) = pa0[2]; *da.add(3) = pa0[3];
            let db = nxt_b.add(lr * STRIDE + lc) as *mut u32;
            *db = pb0[0]; *db.add(1) = pb0[1]; *db.add(2) = pb0[2]; *db.add(3) = pb0[3];
            bar_sync();
        }
        stage ^= 1;
        k0 = k_next;
    }

    // Reuse smem for cross-warp K reduction: [4][16][16] f32 = 4096 B (fits inside 9216 B)
    bar_sync();
    let s_red = smem as *mut f32;
    let w_base = warp * 256;
    let r0 = qp_m + group * 4 + (t & 1);
    let r1 = r0 + 2;
    let c0 = qp_n + (t & 2);
    let c4 = c0 + 4;
    *s_red.add(w_base + r0 * 16 + c0) = acc[0];
    *s_red.add(w_base + r0 * 16 + c0 + 1) = acc[1];
    *s_red.add(w_base + r1 * 16 + c0) = acc[2];
    *s_red.add(w_base + r1 * 16 + c0 + 1) = acc[3];
    *s_red.add(w_base + r0 * 16 + c4) = acc[4];
    *s_red.add(w_base + r0 * 16 + c4 + 1) = acc[5];
    *s_red.add(w_base + r1 * 16 + c4) = acc[6];
    *s_red.add(w_base + r1 * 16 + c4 + 1) = acc[7];
    bar_sync();

    if tid < 32 {
        let row = tid >> 1;          // 0..15
        let col_off = (tid & 1) * 8; // 0 or 8
        if row < m_u {
            let base_idx = row * 16 + col_off;
            let mut vals = [0.0f32; 8];
            let mut j = 0usize;
            while j < 8 {
                let idx = base_idx + j;
                vals[j] = *s_red.add(idx)
                    + *s_red.add(256 + idx)
                    + *s_red.add(512 + idx)
                    + *s_red.add(768 + idx);
                j += 1;
            }
            let out_col = block_n + col_off;
            let o_ptr = c.add(row * n_u + out_col);
            let aligned_vec = (out_col + 8 <= n_u)
                && ((n_u & 7) == 0)
                && (((o_ptr as usize) & 15) == 0);
            if aligned_vec {
                let packed = [
                    cvt_f32x2_to_f16x2(vals[0], vals[1]),
                    cvt_f32x2_to_f16x2(vals[2], vals[3]),
                    cvt_f32x2_to_f16x2(vals[4], vals[5]),
                    cvt_f32x2_to_f16x2(vals[6], vals[7]),
                ];
                stg_u4(o_ptr as *mut u32, packed);
                if !peer_c.is_null() {
                    let p_ptr = peer_c.add(row * n_u + out_col);
                    stwt_u4(p_ptr as *mut u32, packed);
                }
            } else {
                let mut j = 0usize;
                while j < 8 {
                    let gn_j = out_col + j;
                    if gn_j < n_u {
                        let h = cvt_f32_to_f16(vals[j]);
                        *o_ptr.add(j) = h;
                        if !peer_c.is_null() {
                            *peer_c.add(row * n_u + gn_j) = h;
                        }
                    }
                    j += 1;
                }
            }
        }
    }
}


/// Persistent 8-warp HBM2-roofline GEMV for K=2048, M<=8, (N & 7) == 0.
/// Coalesced 128-bit `stg_u4`/`stwt_u4` writeback across 8 consecutive rows per tile.
/// Grid: (min(320, (N + 7) / 8), 1, 1), Block: (256, 1, 1), smem: 128 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemv_fp16_k2048_persist_m8(
    a: *const u32,       // [M, 1024] u32 (= 2048 f16)
    b: *const u32,       // [N, 1024] u32 (= 2048 f16)
    c: *mut u16,         // [M, N] f16
    peer_c: *mut u16,    // optional peer P2P mirror (or null)
    m: i32,
    n: i32,
) {
    let smem_u16 = dyn_smem_ptr() as *mut u16; // [8, 8] f16 = 128 B
    let warp = (tid_x() >> 5) as usize;
    let lane = (tid_x() & 31) as usize;
    let m_u = m as usize;
    let n_u = n as usize;
    let stride = (nctaid_x() as usize) * 8;
    let has_peer = !peer_c.is_null();

    let mut row_base = (ctaid_x() as usize) * 8;
    while row_base < n_u {
        let row_n = row_base + warp;
        let b_row = b.add(row_n * 1024);

        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut a4, mut a5, mut a6, mut a7) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        macro_rules! step_pair {
            ($it0:expr, $it1:expr) => {{
                let c0 = $it0 * 128 + lane * 4;
                let c1 = $it1 * 128 + lane * 4;
                let bv0 = ldcs_u4(b_row.add(c0));
                let bv1 = ldcs_u4(b_row.add(c1));
                if m_u > 0 { a0 = dot16_u4_f16x2_f32(ldg_u4(a.add(0 * 1024 + c0)), bv0, ldg_u4(a.add(0 * 1024 + c1)), bv1, a0); }
                if m_u > 1 { a1 = dot16_u4_f16x2_f32(ldg_u4(a.add(1 * 1024 + c0)), bv0, ldg_u4(a.add(1 * 1024 + c1)), bv1, a1); }
                if m_u > 2 { a2 = dot16_u4_f16x2_f32(ldg_u4(a.add(2 * 1024 + c0)), bv0, ldg_u4(a.add(2 * 1024 + c1)), bv1, a2); }
                if m_u > 3 { a3 = dot16_u4_f16x2_f32(ldg_u4(a.add(3 * 1024 + c0)), bv0, ldg_u4(a.add(3 * 1024 + c1)), bv1, a3); }
                if m_u > 4 { a4 = dot16_u4_f16x2_f32(ldg_u4(a.add(4 * 1024 + c0)), bv0, ldg_u4(a.add(4 * 1024 + c1)), bv1, a4); }
                if m_u > 5 { a5 = dot16_u4_f16x2_f32(ldg_u4(a.add(5 * 1024 + c0)), bv0, ldg_u4(a.add(5 * 1024 + c1)), bv1, a5); }
                if m_u > 6 { a6 = dot16_u4_f16x2_f32(ldg_u4(a.add(6 * 1024 + c0)), bv0, ldg_u4(a.add(6 * 1024 + c1)), bv1, a6); }
                if m_u > 7 { a7 = dot16_u4_f16x2_f32(ldg_u4(a.add(7 * 1024 + c0)), bv0, ldg_u4(a.add(7 * 1024 + c1)), bv1, a7); }
            }};
        }
        step_pair!(0, 1);
        step_pair!(2, 3);
        step_pair!(4, 5);
        step_pair!(6, 7);

        macro_rules! red_s {
            ($idx:expr, $acc:expr) => {
                if m_u > $idx {
                    let s = warp_reduce_sum($acc);
                    if lane == 0 {
                        *smem_u16.add($idx * 8 + warp) = cvt_f32_to_f16(s);
                    }
                }
            };
        }
        red_s!(0, a0); red_s!(1, a1); red_s!(2, a2); red_s!(3, a3);
        red_s!(4, a4); red_s!(5, a5); red_s!(6, a6); red_s!(7, a7);
        bar_sync();

        if warp == 0 && lane < m_u {
            let sp = (smem_u16 as *const u32).add(lane * 4);
            let packed = [*sp, *sp.add(1), *sp.add(2), *sp.add(3)];
            let out_off = (lane * n_u + row_base) >> 1;
            stg_u4((c as *mut u32).add(out_off), packed);
            if has_peer {
                stwt_u4((peer_c as *mut u32).add(out_off), packed);
            }
        }
        row_base += stride;
        if row_base < n_u {
            bar_sync();
        }
    }
}


// ============================================================================
// Pure-Rust SM70 HMMA.884 Tile-Swizzled Packed K=2048 GEMM (M <= 8, ZERO atomics!)
// Packs [N, 2048] FP16 -> [N/16, 128, 16, 16] FP16 so `ldcs_u4` feeds HMMA.884
// directly with 16 K-splits inside ONE CTA (16 * 8 = 128 groups = K=2048).
// Coalesced 128-bit `stg_u4` / `stwt_u4` writeback across each 16-col tile.
// ============================================================================

#[inline(always)]
fn k2048_slot_to_col16(slot: usize) -> usize {
    (slot & 3) | ((slot & 4) << 1) | ((slot & 8) >> 1)
}

/// Pack `[N, 2048]` FP16 weight into `[N/16, 128, 16, 16]` FP16.
/// Grid: ((N * 128 + 255) / 256, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn pack_fp16_k2048_hmma_m8(
    w_src: *const u32,      // [N, 1024] u32 (= [N, 2048] f16)
    dst_packed: *mut u32,   // [(N/16) * 128 * 16 * 8] u32
    n: i32,
) {
    let idx = (ctaid_x() as usize) * 256 + (tid_x() as usize);
    let total_slots = (n as usize) * 128; // (N/16) * 128 * 16
    if idx >= total_slots {
        return;
    }
    let slot = idx & 15;
    let group = (idx >> 4) & 127;
    let tile_idx = idx >> 11;
    let col = k2048_slot_to_col16(slot);
    let src = w_src.add((tile_idx * 16 + col) * 1024 + group * 8);
    let dst_off = idx * 8;
    stg_u4(dst_packed.add(dst_off), ldg_u4(src));
    stg_u4(dst_packed.add(dst_off + 4), ldg_u4(src.add(4)));
}

/// Packed HMMA.884 K=2048 Linear for M <= 8, (N & 15) == 0.
/// Grid: (N / 16, 1, 1), Block: (256, 1, 1), smem: 8448 bytes (8192 B partials + 256 B out).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemm_fp16_k2048_m8_packed(
    a: *const u32,        // [M, 1024] u32 (= [M, 2048] f16)
    w_packed: *const u32, // [(N/16) * 128 * 16 * 8] u32
    c: *mut u16,          // [M, N] f16
    peer_c: *mut u16,     // optional P2P mirror (or null)
    m: i32,
    n: i32,
) {
    let smem = dyn_smem_ptr();
    let s_part = smem as *mut f32;            // [16][8][16] f32 = 8192 B
    let s_out = smem.add(8192) as *mut u16;   // [8][16] f16 = 256 B

    let tid = tid_x() as usize;
    let lane = tid & 31;
    let warp = tid >> 5;                        // 0..7
    let quad = (lane >> 2) & 3;                 // 0..3
    let split = warp * 2 + (quad >> 1);         // 0..15 (16 K-splits!)
    let tile_quad = quad & 1;                   // 0..1 (left/right 8 cols)
    let slot = (lane & 7) | ((lane & 16) >> 1); // 0..15
    let row = (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 };
    let tile_idx = ctaid_x() as usize;          // 0..N/16-1
    let m_u = m as usize;
    let n_u = n as usize;
    let begin = split * 8;

    let has_row = row < m_u;
    let x_row = if has_row { a.add(row * 1024) } else { a };
    let w_tile_base = tile_idx * (128 * 16);

    let mut acc0 = [0.0f32; 8];
    let mut acc1 = [0.0f32; 8];

    let mut i = 0usize;
    while i < 8 {
        let group = begin + i;
        let wp = w_packed.add((w_tile_base + group * 16 + slot) * 8);
        let w0 = ldcs_u4(wp);
        let w1 = ldcs_u4(wp.add(4));
        let (a0, a1) = if has_row {
            let xp = x_row.add(group * 8);
            (ldg_u4(xp), ldg_u4(xp.add(4)))
        } else {
            ([0u32; 4], [0u32; 4])
        };
        acc0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], w0[0], w0[1], acc0);
        acc1 = mma_m8n8k4_row_col_f32(a0[2], a0[3], w0[2], w0[3], acc1);
        acc0 = mma_m8n8k4_row_col_f32(a1[0], a1[1], w1[0], w1[1], acc0);
        acc1 = mma_m8n8k4_row_col_f32(a1[2], a1[3], w1[2], w1[3], acc1);
        i += 1;
    }

    let pbase = split * 128 + tile_quad * 8;
    macro_rules! store_p {
        ($j:expr) => {{
            let out_row = ($j & 2) + if (lane & 16) != 0 { 4 } else { 0 } + (lane & 1);
            let out_col = ($j & 1) | (((lane >> 1) & 1) << 1) | (($j >> 2) << 2);
            *s_part.add(pbase + out_row * 16 + out_col) = acc0[$j] + acc1[$j];
        }};
    }
    store_p!(0); store_p!(1); store_p!(2); store_p!(3);
    store_p!(4); store_p!(5); store_p!(6); store_p!(7);
    bar_sync();

    if tid < m_u * 16 {
        let mut s = 0.0f32;
        let mut sp = 0usize;
        while sp < 16 {
            s += *s_part.add(sp * 128 + tid);
            sp += 1;
        }
        let val = cvt_f32_to_f16(s);
        if peer_c.is_null() {
            let rr = tid >> 4;
            let cc = tid & 15;
            *c.add(rr * n_u + tile_idx * 16 + cc) = val;
        } else {
            *s_out.add(tid) = val;
        }
    }
    if !peer_c.is_null() {
        bar_sync();
        if tid < m_u * 2 {
            let rr = tid >> 1;
            let half = tid & 1; // 0 = cols 0..7, 1 = cols 8..15
            let src = (s_out as *const u32).add(rr * 8 + half * 4);
            let packed = [*src, *src.add(1), *src.add(2), *src.add(3)];
            let dst_off = (rr * n_u + tile_idx * 16 + half * 8) >> 1;
            stg_u4((c as *mut u32).add(dst_off), packed);
            stwt_u4((peer_c as *mut u32).add(dst_off), packed);
        }
    }
}


/// General pack `[N, K]` FP16 (N % 16 == 0, K % 256 == 0) -> `[N/16, K/16, 16, 16]` FP16.
/// Grid: ((N * (K/16) + 255) / 256, 1, 1), Block: (256, 1, 1).
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn pack_fp16_hmma_m8(
    w_src: *const u32,      // [N, K/2] u32
    dst_packed: *mut u32,   // [(N/16) * (K/16) * 16 * 8] u32
    n: i32,
    k: i32,
) {
    let idx = (ctaid_x() as usize) * 256 + (tid_x() as usize);
    let n_groups = (k as usize) >> 4;
    let total_slots = (n as usize) * n_groups;
    if idx >= total_slots {
        return;
    }
    let slot = idx & 15;
    let tg = idx >> 4;
    let group = tg % n_groups;
    let tile_idx = tg / n_groups;
    let col = k2048_slot_to_col16(slot);
    let k_u32 = (k as usize) >> 1;
    let src = w_src.add((tile_idx * 16 + col) * k_u32 + group * 8);
    let dst_off = idx * 8;
    stg_u4(dst_packed.add(dst_off), ldg_u4(src));
    stg_u4(dst_packed.add(dst_off + 4), ldg_u4(src.add(4)));
}

/// General Packed HMMA.884 Linear for M <= 8, (N & 15) == 0, (K & 255) == 0 (ZERO atomics!).
/// Grid: (N / 16, 1, 1), Block: (256, 1, 1), smem: 8448 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn gemm_fp16_m8_packed(
    a: *const u32,        // [M, K/2] u32
    w_packed: *const u32, // [(N/16) * (K/16) * 16 * 8] u32
    c: *mut u16,          // [M, N] f16
    peer_c: *mut u16,     // optional P2P mirror (or null)
    m: i32,
    n: i32,
    k: i32,
) {
    let smem = dyn_smem_ptr();
    let s_part = smem as *mut f32;            // [16][8][16] f32 = 8192 B
    let s_out = smem.add(8192) as *mut u16;   // [8][16] f16 = 256 B

    let tid = tid_x() as usize;
    let lane = tid & 31;
    let warp = tid >> 5;
    let quad = (lane >> 2) & 3;
    let split = warp * 2 + (quad >> 1);
    let tile_quad = quad & 1;
    let slot = (lane & 7) | ((lane & 16) >> 1);
    let row = (lane & 3) + if (lane & 16) != 0 { 4 } else { 0 };
    let tile_idx = ctaid_x() as usize;
    let m_u = m as usize;
    let n_u = n as usize;
    let n_groups = (k as usize) >> 4;
    let g_per_split = n_groups >> 4;
    let k_u32 = (k as usize) >> 1;
    let begin = split * g_per_split;

    let has_row = row < m_u;
    let x_row = if has_row { a.add(row * k_u32) } else { a };
    let w_tile_base = tile_idx * (n_groups * 16);

    let mut acc0 = [0.0f32; 8];
    let mut acc1 = [0.0f32; 8];

    let mut i = 0usize;
    while i < g_per_split {
        let group = begin + i;
        let wp = w_packed.add((w_tile_base + group * 16 + slot) * 8);
        let w0 = ldcs_u4(wp);
        let w1 = ldcs_u4(wp.add(4));
        let (a0, a1) = if has_row {
            let xp = x_row.add(group * 8);
            (ldg_u4(xp), ldg_u4(xp.add(4)))
        } else {
            ([0u32; 4], [0u32; 4])
        };
        acc0 = mma_m8n8k4_row_col_f32(a0[0], a0[1], w0[0], w0[1], acc0);
        acc1 = mma_m8n8k4_row_col_f32(a0[2], a0[3], w0[2], w0[3], acc1);
        acc0 = mma_m8n8k4_row_col_f32(a1[0], a1[1], w1[0], w1[1], acc0);
        acc1 = mma_m8n8k4_row_col_f32(a1[2], a1[3], w1[2], w1[3], acc1);
        i += 1;
    }

    let pbase = split * 128 + tile_quad * 8;
    macro_rules! store_p {
        ($j:expr) => {{
            let out_row = ($j & 2) + if (lane & 16) != 0 { 4 } else { 0 } + (lane & 1);
            let out_col = ($j & 1) | (((lane >> 1) & 1) << 1) | (($j >> 2) << 2);
            *s_part.add(pbase + out_row * 16 + out_col) = acc0[$j] + acc1[$j];
        }};
    }
    store_p!(0); store_p!(1); store_p!(2); store_p!(3);
    store_p!(4); store_p!(5); store_p!(6); store_p!(7);
    bar_sync();

    if tid < m_u * 16 {
        let mut s = 0.0f32;
        let mut sp = 0usize;
        while sp < 16 {
            s += *s_part.add(sp * 128 + tid);
            sp += 1;
        }
        let val = cvt_f32_to_f16(s);
        if peer_c.is_null() {
            let rr = tid >> 4;
            let cc = tid & 15;
            *c.add(rr * n_u + tile_idx * 16 + cc) = val;
        } else {
            *s_out.add(tid) = val;
        }
    }
    if !peer_c.is_null() {
        bar_sync();
        if tid < m_u * 2 {
            let rr = tid >> 1;
            let half = tid & 1;
            let src = (s_out as *const u32).add(rr * 8 + half * 4);
            let packed = [*src, *src.add(1), *src.add(2), *src.add(3)];
            let dst_off = (rr * n_u + tile_idx * 16 + half * 8) >> 1;
            stg_u4((c as *mut u32).add(dst_off), packed);
            stwt_u4((peer_c as *mut u32).add(dst_off), packed);
        }
    }
}
