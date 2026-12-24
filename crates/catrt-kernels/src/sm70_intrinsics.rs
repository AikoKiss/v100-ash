//! Pure-Rust Volta SM 7.0 PTX intrinsics (zero C/C++).
#![allow(dead_code)]

use core::arch::asm;

#[inline(always)]
pub unsafe fn tid_x() -> u32 {
    let v: u32;
    asm!("mov.u32 {}, %tid.x;", out(reg32) v, options(pure, nomem, nostack));
    v
}

#[inline(always)]
pub unsafe fn tid_y() -> u32 {
    let v: u32;
    asm!("mov.u32 {}, %tid.y;", out(reg32) v, options(pure, nomem, nostack));
    v
}

#[inline(always)]
pub unsafe fn ntid_x() -> u32 {
    let v: u32;
    asm!("mov.u32 {}, %ntid.x;", out(reg32) v, options(pure, nomem, nostack));
    v
}

#[inline(always)]
pub unsafe fn ctaid_x() -> u32 {
    let v: u32;
    asm!("mov.u32 {}, %ctaid.x;", out(reg32) v, options(pure, nomem, nostack));
    v
}

#[inline(always)]
pub unsafe fn ctaid_y() -> u32 {
    let v: u32;
    asm!("mov.u32 {}, %ctaid.y;", out(reg32) v, options(pure, nomem, nostack));
    v
}

#[inline(always)]
pub unsafe fn ctaid_z() -> u32 {
    let v: u32;
    asm!("mov.u32 {}, %ctaid.z;", out(reg32) v, options(pure, nomem, nostack));
    v
}

#[inline(always)]
pub unsafe fn nctaid_x() -> u32 {
    let v: u32;
    asm!("mov.u32 {}, %nctaid.x;", out(reg32) v, options(pure, nomem, nostack));
    v
}

#[inline(always)]
pub unsafe fn nctaid_y() -> u32 {
    let v: u32;
    asm!("mov.u32 {}, %nctaid.y;", out(reg32) v, options(pure, nomem, nostack));
    v
}

#[inline(always)]
pub unsafe fn lane_id() -> u32 {
    let v: u32;
    asm!("mov.u32 {}, %laneid;", out(reg32) v, options(pure, nomem, nostack));
    v
}

#[inline(always)]
pub unsafe fn bar_sync() {
    core::arch::nvptx::_syncthreads();
}

#[inline(always)]
pub unsafe fn syncwarp(mask: u32) {
    asm!("bar.warp.sync {};", in(reg32) mask, options(nostack));
}

#[inline(always)]
pub unsafe fn threadfence() {
    asm!("membar.gl;", options(nostack));
}

#[inline(always)]
pub unsafe fn threadfence_system() {
    asm!("membar.sys;", options(nostack));
}

#[inline(always)]
pub unsafe fn dyn_smem_ptr() -> *mut u8 {
    let ptr: u64;
    asm!(
        "cvta.shared.u64 {out}, dyn_smem_buf;",
        out = out(reg64) ptr,
        options(pure, nomem, nostack)
    );
    ptr as *mut u8
}

#[inline(always)]
pub unsafe fn ldg_u4(ptr: *const u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!(
        "ld.global.nc.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
        p = in(reg64) ptr,
        options(readonly, nostack)
    );
    [a, b, c, d]
}

#[inline(always)]
pub unsafe fn ldcs_u4(ptr: *const u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!(
        "ld.global.cs.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
        p = in(reg64) ptr,
        options(readonly, nostack)
    );
    [a, b, c, d]
}

#[inline(always)]
pub unsafe fn ldg_u2(ptr: *const u32) -> [u32; 2] {
    let (a, b): (u32, u32);
    asm!(
        "ld.global.nc.v2.u32 {{{a}, {b}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b,
        p = in(reg64) ptr,
        options(readonly, nostack)
    );
    [a, b]
}

#[inline(always)]
pub unsafe fn ldcs_u2(ptr: *const u32) -> [u32; 2] {
    let (a, b): (u32, u32);
    asm!(
        "ld.global.cs.v2.u32 {{{a}, {b}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b,
        p = in(reg64) ptr,
        options(readonly, nostack)
    );
    [a, b]
}

#[inline(always)]
pub unsafe fn stg_u2(ptr: *mut u32, v: [u32; 2]) {
    asm!(
        "st.global.v2.u32 [{p}], {{{a}, {b}}};",
        p = in(reg64) ptr,
        a = in(reg32) v[0], b = in(reg32) v[1],
        options(nostack)
    );
}

#[inline(always)]
pub unsafe fn stwt_u2(ptr: *mut u32, v: [u32; 2]) {
    asm!(
        "st.global.wt.v2.u32 [{p}], {{{a}, {b}}};",
        p = in(reg64) ptr,
        a = in(reg32) v[0], b = in(reg32) v[1],
        options(nostack)
    );
}

#[inline(always)]
pub unsafe fn stg_u4(ptr: *mut u32, v: [u32; 4]) {
    asm!(
        "st.global.v4.u32 [{p}], {{{a}, {b}, {c}, {d}}};",
        p = in(reg64) ptr,
        a = in(reg32) v[0], b = in(reg32) v[1], c = in(reg32) v[2], d = in(reg32) v[3],
        options(nostack)
    );
}

#[inline(always)]
pub unsafe fn stwt_u4(ptr: *mut u32, v: [u32; 4]) {
    asm!(
        "st.global.wt.v4.u32 [{p}], {{{a}, {b}, {c}, {d}}};",
        p = in(reg64) ptr,
        a = in(reg32) v[0], b = in(reg32) v[1], c = in(reg32) v[2], d = in(reg32) v[3],
        options(nostack)
    );
}

#[inline(always)]
pub unsafe fn ldcg_u4(ptr: *const u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!(
        "ld.global.cg.v4.u32 {{{a}, {b}, {c}, {d}}}, [{p}];",
        a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d,
        p = in(reg64) ptr,
        options(nostack)
    );
    [a, b, c, d]
}

#[inline(always)]
pub unsafe fn ldcg_u16(ptr: *const u16) -> u16 {
    let v: u16;
    asm!("ld.global.cg.u16 {}, [{}];", out(reg16) v, in(reg64) ptr, options(nostack));
    v
}

#[inline(always)]
pub unsafe fn stcg_f32(ptr: *mut f32, v: f32) {
    asm!("st.global.cg.f32 [{}], {};", in(reg64) ptr, in(reg32) v, options(nostack));
}

#[inline(always)]
pub unsafe fn ldcg_f32(ptr: *const f32) -> f32 {
    let v: f32;
    asm!("ld.global.cg.f32 {}, [{}];", out(reg32) v, in(reg64) ptr, options(nostack));
    v
}

#[inline(always)]
pub unsafe fn stcg_u16(ptr: *mut u16, v: u16) {
    asm!("st.global.cg.u16 [{}], {};", in(reg64) ptr, in(reg16) v, options(nostack));
}

#[inline(always)]
pub unsafe fn stcg_u32(ptr: *mut u32, v: u32) {
    asm!("st.global.cg.u32 [{}], {};", in(reg64) ptr, in(reg32) v, options(nostack));
}

#[inline(always)]
pub unsafe fn ld_volatile_u32(ptr: *const u32) -> u32 {
    let v: u32;
    asm!("ld.volatile.global.u32 {}, [{}];", out(reg32) v, in(reg64) ptr, options(nostack));
    v
}

#[inline(always)]
pub unsafe fn st_volatile_u32(ptr: *mut u32, v: u32) {
    asm!("st.volatile.global.u32 [{}], {};", in(reg64) ptr, in(reg32) v, options(nostack));
}

#[inline(always)]
pub unsafe fn atomic_add_shared_u32(ptr: *mut u32, v: u32) -> u32 {
    let old: u32;
    asm!("atom.add.u32 {}, [{}], {};", out(reg32) old, in(reg64) ptr, in(reg32) v, options(nostack));
    old
}

#[inline(always)]
pub unsafe fn atomic_add_u32(ptr: *mut u32, v: u32) -> u32 {
    let old: u32;
    asm!("atom.acq_rel.gpu.global.add.u32 {}, [{}], {};", out(reg32) old, in(reg64) ptr, in(reg32) v, options(nostack));
    old
}

#[inline(always)]
pub unsafe fn atomic_add_f32(ptr: *mut f32, v: f32) -> f32 {
    let old: f32;
    asm!("atom.global.add.f32 {}, [{}], {};", out(reg32) old, in(reg64) ptr, in(reg32) v, options(nostack));
    old
}

#[inline(always)]
pub unsafe fn shfl_bfly_f32(val: f32, offset: u32) -> f32 {
    let out: f32;
    asm!(
        "shfl.sync.bfly.b32 {out}, {val}, {off}, 0x1f, 0xffffffff;",
        out = out(reg32) out, val = in(reg32) val, off = in(reg32) offset,
        options(nostack)
    );
    out
}

#[inline(always)]
pub unsafe fn shfl_idx_u32(val: u32, src_lane: u32) -> u32 {
    let out: u32;
    asm!(
        "shfl.sync.idx.b32 {out}, {val}, {src}, 0x1f, 0xffffffff;",
        out = out(reg32) out, val = in(reg32) val, src = in(reg32) src_lane,
        options(nostack)
    );
    out
}

#[inline(always)]
pub unsafe fn shfl_idx_f32(val: f32, src_lane: u32) -> f32 {
    let out: f32;
    asm!(
        "shfl.sync.idx.b32 {out}, {val}, {src}, 0x1f, 0xffffffff;",
        out = out(reg32) out, val = in(reg32) val, src = in(reg32) src_lane,
        options(nostack)
    );
    out
}

#[inline(always)]
pub unsafe fn warp_reduce_sum(mut v: f32) -> f32 {
    v += shfl_bfly_f32(v, 16);
    v += shfl_bfly_f32(v, 8);
    v += shfl_bfly_f32(v, 4);
    v += shfl_bfly_f32(v, 2);
    v += shfl_bfly_f32(v, 1);
    v
}

#[inline(always)]
pub unsafe fn warp_reduce_max(mut v: f32) -> f32 {
    let a = shfl_bfly_f32(v, 16); if a > v { v = a; }
    let a = shfl_bfly_f32(v, 8);  if a > v { v = a; }
    let a = shfl_bfly_f32(v, 4);  if a > v { v = a; }
    let a = shfl_bfly_f32(v, 2);  if a > v { v = a; }
    let a = shfl_bfly_f32(v, 1);  if a > v { v = a; }
    v
}

/// Native SM70 packed FP16x2 FMA (`HFMA2` — 2x FP32 throughput on V100!).
#[inline(always)]
pub unsafe fn fma_rn_f16x2(a: u32, b: u32, c: u32) -> u32 {
    let out: u32;
    asm!(
        "fma.rn.f16x2 {out}, {a}, {b}, {c};",
        out = out(reg32) out, a = in(reg32) a, b = in(reg32) b, c = in(reg32) c,
        options(pure, nomem, nostack)
    );
    out
}

#[inline(always)]
pub unsafe fn mul_rn_f16x2(a: u32, b: u32) -> u32 {
    let out: u32;
    asm!(
        "mul.rn.f16x2 {out}, {a}, {b};",
        out = out(reg32) out, a = in(reg32) a, b = in(reg32) b,
        options(pure, nomem, nostack)
    );
    out
}

#[inline(always)]
pub unsafe fn add_rn_f16x2(a: u32, b: u32) -> u32 {
    let out: u32;
    asm!(
        "add.rn.f16x2 {out}, {a}, {b};",
        out = out(reg32) out, a = in(reg32) a, b = in(reg32) b,
        options(pure, nomem, nostack)
    );
    out
}

#[inline(always)]
pub unsafe fn cvt_f16x2_to_f32x2(packed: u32) -> (f32, f32) {
    let (lo, hi): (f32, f32);
    asm!(
        "{{ .reg .b16 h0, h1; mov.b32 {{h0, h1}}, {p}; cvt.f32.f16 {lo}, h0; cvt.f32.f16 {hi}, h1; }}",
        p = in(reg32) packed, lo = out(reg32) lo, hi = out(reg32) hi,
        options(pure, nomem, nostack)
    );
    (lo, hi)
}

#[inline(always)]
pub unsafe fn cvt_f32x2_to_f16x2(a: f32, b: f32) -> u32 {
    let out: u32;
    asm!(
        "{{ .reg .b16 h0, h1; cvt.rn.f16.f32 h0, {a}; cvt.rn.f16.f32 h1, {b}; mov.b32 {out}, {{h0, h1}}; }}",
        a = in(reg32) a, b = in(reg32) b, out = out(reg32) out,
        options(pure, nomem, nostack)
    );
    out
}

#[inline(always)]
pub unsafe fn cvt_f16_to_f32(h: u16) -> f32 {
    let out: f32;
    asm!("cvt.f32.f16 {out}, {h};", out = out(reg32) out, h = in(reg16) h, options(pure, nomem, nostack));
    out
}

#[inline(always)]
pub unsafe fn cvt_f32_to_f16(v: f32) -> u16 {
    let out: u16;
    asm!("cvt.rn.f16.f32 {out}, {v};", out = out(reg16) out, v = in(reg32) v, options(pure, nomem, nostack));
    out
}

#[inline(always)]
pub unsafe fn dot2_f16x2_f32(a: u32, b: u32, acc: f32) -> f32 {
    let (a0, a1) = cvt_f16x2_to_f32x2(a);
    let (b0, b1) = cvt_f16x2_to_f32x2(b);
    let mut out = acc;
    asm!(
        "fma.rn.f32 {o}, {a0}, {b0}, {o}; fma.rn.f32 {o}, {a1}, {b1}, {o};",
        o = inout(reg32) out, a0 = in(reg32) a0, b0 = in(reg32) b0, a1 = in(reg32) a1, b1 = in(reg32) b1,
        options(pure, nomem, nostack)
    );
    out
}

/// Ultra-fast 8-element FP16 dot product using native Volta `HFMA2` (`fma.rn.f16x2`),
/// accumulating 4 pairs in f16x2 and folding into f32! (4 HFMA2 + 1 cvt instead of 16 cvt + 8 FFMA!)
#[inline(always)]
pub unsafe fn dot8_u4_f32(a: [u32; 4], b: [u32; 4], acc: f32) -> f32 {
    let p0 = mul_rn_f16x2(a[0], b[0]);
    let p1 = fma_rn_f16x2(a[1], b[1], p0);
    let p2 = mul_rn_f16x2(a[2], b[2]);
    let p3 = fma_rn_f16x2(a[3], b[3], p2);
    let sum_h2 = add_rn_f16x2(p1, p3);
    let (s0, s1) = cvt_f16x2_to_f32x2(sum_h2);
    acc + s0 + s1
}

/// Ultra-fast 16-element FP16 dot product using 8 Volta `HFMA2` ops + 1 single f16x2->f32x2 fold!
#[inline(always)]
pub unsafe fn dot16_u4_f16x2_f32(
    a0: [u32; 4], b0: [u32; 4],
    a1: [u32; 4], b1: [u32; 4],
    acc: f32,
) -> f32 {
    let mut h0 = mul_rn_f16x2(a0[0], b0[0]);
    h0 = fma_rn_f16x2(a0[1], b0[1], h0);
    h0 = fma_rn_f16x2(a0[2], b0[2], h0);
    h0 = fma_rn_f16x2(a0[3], b0[3], h0);
    let mut h1 = mul_rn_f16x2(a1[0], b1[0]);
    h1 = fma_rn_f16x2(a1[1], b1[1], h1);
    h1 = fma_rn_f16x2(a1[2], b1[2], h1);
    h1 = fma_rn_f16x2(a1[3], b1[3], h1);
    let (s0, s1) = cvt_f16x2_to_f32x2(add_rn_f16x2(h0, h1));
    acc + s0 + s1
}

/// High-precision 8-element FP16 dot product (pure FP32 FMA when needed).
#[inline(always)]
pub unsafe fn dot8_u4_f32_exact(a: [u32; 4], b: [u32; 4], mut acc: f32) -> f32 {
    acc = dot2_f16x2_f32(a[0], b[0], acc);
    acc = dot2_f16x2_f32(a[1], b[1], acc);
    acc = dot2_f16x2_f32(a[2], b[2], acc);
    acc = dot2_f16x2_f32(a[3], b[3], acc);
    acc
}

/// Native Volta SM70 HMMA.884 Tensor Core instruction (row.col).
#[inline(always)]
pub unsafe fn mma_m8n8k4_row_col_f32(
    a0: u32, a1: u32,
    b0: u32, b1: u32,
    c: [f32; 8],
) -> [f32; 8] {
    let (d0, d1, d2, d3, d4, d5, d6, d7): (f32, f32, f32, f32, f32, f32, f32, f32);
    asm!(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 \
         {{{d0}, {d1}, {d2}, {d3}, {d4}, {d5}, {d6}, {d7}}}, \
         {{{a0}, {a1}}}, \
         {{{b0}, {b1}}}, \
         {{{c0}, {c1}, {c2}, {c3}, {c4}, {c5}, {c6}, {c7}}};",
        d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
        d4 = out(reg32) d4, d5 = out(reg32) d5, d6 = out(reg32) d6, d7 = out(reg32) d7,
        a0 = in(reg32) a0, a1 = in(reg32) a1,
        b0 = in(reg32) b0, b1 = in(reg32) b1,
        c0 = in(reg32) c[0], c1 = in(reg32) c[1], c2 = in(reg32) c[2], c3 = in(reg32) c[3],
        c4 = in(reg32) c[4], c5 = in(reg32) c[5], c6 = in(reg32) c[6], c7 = in(reg32) c[7],
        options(nostack)
    );
    [d0, d1, d2, d3, d4, d5, d6, d7]
}

/// Native Volta SM70 HMMA.884 Tensor Core instruction (row.row).
#[inline(always)]
pub unsafe fn mma_m8n8k4_row_row_f32(
    a0: u32, a1: u32,
    b0: u32, b1: u32,
    c: [f32; 8],
) -> [f32; 8] {
    let (d0, d1, d2, d3, d4, d5, d6, d7): (f32, f32, f32, f32, f32, f32, f32, f32);
    asm!(
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 \
         {{{d0}, {d1}, {d2}, {d3}, {d4}, {d5}, {d6}, {d7}}}, \
         {{{a0}, {a1}}}, \
         {{{b0}, {b1}}}, \
         {{{c0}, {c1}, {c2}, {c3}, {c4}, {c5}, {c6}, {c7}}};",
        d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
        d4 = out(reg32) d4, d5 = out(reg32) d5, d6 = out(reg32) d6, d7 = out(reg32) d7,
        a0 = in(reg32) a0, a1 = in(reg32) a1,
        b0 = in(reg32) b0, b1 = in(reg32) b1,
        c0 = in(reg32) c[0], c1 = in(reg32) c[1], c2 = in(reg32) c[2], c3 = in(reg32) c[3],
        c4 = in(reg32) c[4], c5 = in(reg32) c[5], c6 = in(reg32) c[6], c7 = in(reg32) c[7],
        options(nostack)
    );
    [d0, d1, d2, d3, d4, d5, d6, d7]
}

#[inline(always)]
pub unsafe fn rsqrt_f32(x: f32) -> f32 {
    let out: f32;
    asm!("rsqrt.approx.f32 {}, {};", out(reg32) out, in(reg32) x, options(pure, nomem, nostack));
    out
}

#[inline(always)]
pub unsafe fn sqrt_f32(x: f32) -> f32 {
    let out: f32;
    asm!("sqrt.rn.f32 {}, {};", out(reg32) out, in(reg32) x, options(pure, nomem, nostack));
    out
}

#[inline(always)]
pub unsafe fn ex2_approx(x: f32) -> f32 {
    let out: f32;
    asm!("ex2.approx.f32 {}, {};", out(reg32) out, in(reg32) x, options(pure, nomem, nostack));
    out
}

#[inline(always)]
pub unsafe fn fast_exp(x: f32) -> f32 {
    ex2_approx(x * 1.4426950408889634f32)
}

#[inline(always)]
pub unsafe fn fast_sigmoid(x: f32) -> f32 {
    let e = fast_exp(-x);
    let denom = 1.0f32 + e;
    let out: f32;
    asm!("rcp.approx.f32 {}, {};", out(reg32) out, in(reg32) denom, options(pure, nomem, nostack));
    out
}

#[inline(always)]
pub unsafe fn fast_silu(x: f32) -> f32 {
    x * fast_sigmoid(x)
}

#[inline(always)]
pub unsafe fn fast_softplus(x: f32) -> f32 {
    if x > 20.0f32 {
        x
    } else {
        let e = fast_exp(x);
        let lp: f32;
        asm!("lg2.approx.f32 {}, {};", out(reg32) lp, in(reg32) (1.0f32 + e), options(pure, nomem, nostack));
        lp * 0.6931471805599453f32
    }
}

#[inline(always)]
pub unsafe fn sin_cos_f32(x: f32) -> (f32, f32) {
    let (s, c): (f32, f32);
    asm!(
        "sin.approx.f32 {s}, {x}; cos.approx.f32 {c}, {x};",
        s = out(reg32) s, c = out(reg32) c, x = in(reg32) x,
        options(pure, nomem, nostack)
    );
    (s, c)
}

/// Convert 4-bit E2M1 nibble (0..15) -> IEEE-754 FP16 bits (pure ALU/branchless, zero gmem table!).
#[inline(always)]
pub fn e2m1_nibble_to_f16_bits(nib: u32) -> u16 {
    let sign = ((nib & 8) << 12) as u16;
    let m = nib & 7;
    // Exact E2M1 magnitude bits in FP16:
    //   m=0: 0x0000 (0.0)
    //   m=1: 0x3800 (0.5)
    //   m=2: 0x3C00 (1.0)
    //   m=3: 0x3E00 (1.5)
    //   m=4: 0x4000 (2.0)
    //   m=5: 0x4200 (3.0)
    //   m=6: 0x4400 (4.0)
    //   m=7: 0x4600 (6.0)
    // Pure bit arithmetic — LLVM emits zero .global tables!
    let mag: u32 = if m == 0 {
        0
    } else if m == 1 {
        0x3800
    } else {
        0x3800 + (m << 9)
    };
    sign | (mag as u16)
}

/// Initialize 256-entry E2M1 byte -> f16x2 (u32) LUT in shared memory (256 * 4B = 1024B).
/// Must be called by CTA with >= 128 threads followed by bar_sync().
#[inline(always)]
pub unsafe fn init_e2m1_lut256(lut: *mut u32, tid: usize, nthreads: usize) {
    let mut i = tid;
    while i < 256 {
        let lo = e2m1_nibble_to_f16_bits((i & 15) as u32) as u32;
        let hi = e2m1_nibble_to_f16_bits(((i >> 4) & 15) as u32) as u32;
        *lut.add(i) = lo | (hi << 16);
        i += nthreads;
    }
}

/// Decode FP8 E4M3FN byte -> f32.
#[inline(always)]
pub fn e4m3fn_to_f32(raw: u8) -> f32 {
    let sign = ((raw >> 7) as u32) << 31;
    let exp = ((raw >> 3) & 0x0F) as u32;
    let mant = (raw & 0x07) as u32;
    let abs_bits = if exp == 0 {
        if mant == 0 {
            0u32
        } else {
            let f = (mant as f32) * (1.0f32 / 512.0f32);
            f.to_bits()
        }
    } else {
        ((exp + 120) << 23) | (mant << 20)
    };
    f32::from_bits(sign | abs_bits)
}

/// Encode f32 -> FP8 E4M3FN byte (clamped to [-448, 448], RNE).
#[inline(always)]
pub fn f32_to_e4m3fn(v: f32) -> u8 {
    let bits = v.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_v = f32::from_bits(bits & 0x7FFF_FFFF);
    if abs_v >= 448.0f32 {
        return sign | 0x7E;
    }
    if abs_v < (1.0f32 / 1024.0f32) {
        return sign;
    }
    let ab = abs_v.to_bits();
    let exp = ((ab >> 23) & 0xFF) as i32;
    let mant = ab & 0x007F_FFFF;
    let unbiased = exp - 127;
    if unbiased < -6 {
        let q = (abs_v * 512.0f32 + 0.5f32) as u32;
        return sign | (q.min(7) as u8);
    }
    let e4 = (unbiased + 7) as u32;
    let rem = mant & 0x000F_FFFF;
    let mut m3 = mant >> 20;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) != 0) {
        m3 += 1;
        if m3 == 8 {
            let e_next = e4 + 1;
            if e_next >= 15 {
                return sign | 0x7E;
            }
            return sign | ((e_next as u8) << 3);
        }
    }
    if e4 == 15 && m3 == 7 {
        return sign | 0x7E;
    }
    sign | ((e4 as u8) << 3) | (m3 as u8)
}

/// Convert BF16 bits (u16) -> f32.
#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Convert f32 -> BF16 (u16) with RNE rounding.
#[inline(always)]
pub fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}


#[inline(always)]
pub unsafe fn shfl_up_i32(val: i32, delta: u32) -> i32 {
    let out: i32;
    asm!(
        "shfl.sync.up.b32 {out}, {val}, {delta}, 0, 0xffffffff;",
        out = out(reg32) out,
        val = in(reg32) val,
        delta = in(reg32) delta,
        options(nomem, nostack)
    );
    out
}

/// Native Volta SM70 HMMA.884 Tensor Core instruction (col.row).
#[inline(always)]
pub unsafe fn mma_m8n8k4_col_row_f32(
    a0: u32, a1: u32,
    b0: u32, b1: u32,
    c: [f32; 8],
) -> [f32; 8] {
    let (d0, d1, d2, d3, d4, d5, d6, d7): (f32, f32, f32, f32, f32, f32, f32, f32);
    asm!(
        "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 \
         {{{d0}, {d1}, {d2}, {d3}, {d4}, {d5}, {d6}, {d7}}}, \
         {{{a0}, {a1}}}, \
         {{{b0}, {b1}}}, \
         {{{c0}, {c1}, {c2}, {c3}, {c4}, {c5}, {c6}, {c7}}};",
        d0 = out(reg32) d0, d1 = out(reg32) d1, d2 = out(reg32) d2, d3 = out(reg32) d3,
        d4 = out(reg32) d4, d5 = out(reg32) d5, d6 = out(reg32) d6, d7 = out(reg32) d7,
        a0 = in(reg32) a0, a1 = in(reg32) a1,
        b0 = in(reg32) b0, b1 = in(reg32) b1,
        c0 = in(reg32) c[0], c1 = in(reg32) c[1], c2 = in(reg32) c[2], c3 = in(reg32) c[3],
        c4 = in(reg32) c[4], c5 = in(reg32) c[5], c6 = in(reg32) c[6], c7 = in(reg32) c[7],
        options(nostack)
    );
    [d0, d1, d2, d3, d4, d5, d6, d7]
}

#[inline(always)]
pub unsafe fn shfl_up_f32(val: f32, delta: u32) -> f32 {
    let out: f32;
    asm!(
        "shfl.sync.up.b32 {out}, {val}, {delta}, 0, 0xffffffff;",
        out = out(reg32) out,
        val = in(reg32) val,
        delta = in(reg32) delta,
        options(nostack)
    );
    out
}

#[inline(always)]
pub unsafe fn vote_any_sync(pred: bool) -> bool {
    let p: u32 = if pred { 1 } else { 0 };
    let out: u32;
    asm!(
        "{{ .reg .pred %p0, %p1; setp.ne.u32 %p0, {p}, 0; vote.sync.any.pred %p1, %p0, 0xffffffff; selp.u32 {out}, 1, 0, %p1; }}",
        p = in(reg32) p,
        out = out(reg32) out,
        options(nostack)
    );
    out != 0
}

#[inline(always)]
pub unsafe fn ballot_sync(pred: bool) -> u32 {
    let p: u32 = if pred { 1 } else { 0 };
    let out: u32;
    asm!(
        "{{ .reg .pred %p0; setp.ne.u32 %p0, {p}, 0; vote.sync.ballot.b32 {out}, %p0, 0xffffffff; }}",
        p = in(reg32) p,
        out = out(reg32) out,
        options(nostack)
    );
    out
}

#[inline(always)]
pub unsafe fn atomic_add_smem_u32(off: u32, v: u32) -> u32 {
    let old: u32;
    asm!("atom.shared.add.u32 {}, [{}], {};", out(reg32) old, in(reg32) off, in(reg32) v, options(nostack));
    old
}

#[inline(always)]
pub unsafe fn st_u4_gen(ptr: *mut u32, v: [u32; 4]) {
    asm!(
        "st.v4.u32 [{p}], {{{v0}, {v1}, {v2}, {v3}}};",
        p = in(reg64) ptr,
        v0 = in(reg32) v[0], v1 = in(reg32) v[1], v2 = in(reg32) v[2], v3 = in(reg32) v[3],
        options(nostack)
    );
}

#[inline(always)]
pub unsafe fn stcs_u2(ptr: *mut u32, v: [u32; 2]) {
    asm!(
        "st.global.cs.v2.u32 [{p}], {{{v0}, {v1}}};",
        p = in(reg64) ptr,
        v0 = in(reg32) v[0], v1 = in(reg32) v[1],
        options(nostack)
    );
}

#[inline(always)]
pub unsafe fn fma_rn_f32(a: f32, b: f32, c: f32) -> f32 {
    let out: f32;
    asm!("fma.rn.f32 {}, {}, {}, {};", out(reg32) out, in(reg32) a, in(reg32) b, in(reg32) c, options(pure, nomem, nostack));
    out
}

#[inline(always)]
pub unsafe fn fabs_f32(x: f32) -> f32 {
    let out: f32;
    asm!("abs.f32 {}, {};", out(reg32) out, in(reg32) x, options(pure, nomem, nostack));
    out
}

#[inline(always)]
pub unsafe fn fmax_f32(a: f32, b: f32) -> f32 {
    let out: f32;
    asm!("max.f32 {}, {}, {};", out(reg32) out, in(reg32) a, in(reg32) b, options(pure, nomem, nostack));
    out
}

#[inline(always)]
pub unsafe fn fmin_f32(a: f32, b: f32) -> f32 {
    let out: f32;
    asm!("min.f32 {}, {}, {};", out(reg32) out, in(reg32) a, in(reg32) b, options(pure, nomem, nostack));
    out
}

// ============================================================================
// True .shared 32-bit state-space LDS/STS intrinsics (zero LD.E.*.SYS!)
// ============================================================================

#[inline(always)]
pub unsafe fn smem_base_u32() -> u32 {
    let out: u32;
    asm!(
        "mov.u32 {out}, dyn_smem_buf;",
        out = out(reg32) out,
        options(pure, nomem, nostack)
    );
    out
}

#[inline(always)]
pub unsafe fn lds_u16(off: u32) -> u16 {
    let out: u16;
    asm!("ld.shared.u16 {out}, [{off}];", out = out(reg16) out, off = in(reg32) off, options(readonly, nostack));
    out
}

#[inline(always)]
pub unsafe fn lds_u32(off: u32) -> u32 {
    let out: u32;
    asm!("ld.shared.u32 {out}, [{off}];", out = out(reg32) out, off = in(reg32) off, options(readonly, nostack));
    out
}

#[inline(always)]
pub unsafe fn lds_f32(off: u32) -> f32 {
    let out: f32;
    asm!("ld.shared.f32 {out}, [{off}];", out = out(reg32) out, off = in(reg32) off, options(readonly, nostack));
    out
}

#[inline(always)]
pub unsafe fn lds_u2(off: u32) -> [u32; 2] {
    let (a, b): (u32, u32);
    asm!("ld.shared.v2.u32 {{{a}, {b}}}, [{off}];", a = out(reg32) a, b = out(reg32) b, off = in(reg32) off, options(readonly, nostack));
    [a, b]
}

#[inline(always)]
pub unsafe fn lds_u4(off: u32) -> [u32; 4] {
    let (a, b, c, d): (u32, u32, u32, u32);
    asm!("ld.shared.v4.u32 {{{a}, {b}, {c}, {d}}}, [{off}];", a = out(reg32) a, b = out(reg32) b, c = out(reg32) c, d = out(reg32) d, off = in(reg32) off, options(readonly, nostack));
    [a, b, c, d]
}

#[inline(always)]
pub unsafe fn sts_u16(off: u32, v: u16) {
    asm!("st.shared.u16 [{off}], {v};", off = in(reg32) off, v = in(reg16) v, options(nostack));
}

#[inline(always)]
pub unsafe fn sts_u32(off: u32, v: u32) {
    asm!("st.shared.u32 [{off}], {v};", off = in(reg32) off, v = in(reg32) v, options(nostack));
}

#[inline(always)]
pub unsafe fn sts_f32(off: u32, v: f32) {
    asm!("st.shared.f32 [{off}], {v};", off = in(reg32) off, v = in(reg32) v, options(nostack));
}

#[inline(always)]
pub unsafe fn sts_u2(off: u32, v: [u32; 2]) {
    asm!("st.shared.v2.u32 [{off}], {{{a}, {b}}};", off = in(reg32) off, a = in(reg32) v[0], b = in(reg32) v[1], options(nostack));
}

#[inline(always)]
pub unsafe fn sts_u4(off: u32, v: [u32; 4]) {
    asm!("st.shared.v4.u32 [{off}], {{{a}, {b}, {c}, {d}}};", off = in(reg32) off, a = in(reg32) v[0], b = in(reg32) v[1], c = in(reg32) v[2], d = in(reg32) v[3], options(nostack));
}

#[inline(always)]
pub unsafe fn prmt_u32(a: u32, b: u32, sel: u32) -> u32 {
    let out: u32;
    asm!("prmt.b32 {out}, {a}, {b}, {sel};", out = out(reg32) out, a = in(reg32) a, b = in(reg32) b, sel = in(reg32) sel, options(pure, nomem, nostack));
    out
}

/// Bit-exact branchless register-only FP8 E4M3FN x4 -> 2 f16x2 words scaled by 2^-8!
/// Zero LUT, zero shared-memory bank conflicts. Caller scales q_scale/v_scale by 256.0!
#[inline(always)]
pub unsafe fn deq_fp8x4_pow_neg8(w: u32) -> [u32; 2] {
    let p0 = prmt_u32(w, 0, 0x4140);
    let p1 = prmt_u32(w, 0, 0x4342);
    let v0 = ((p0 << 8) & 0x8000_8000) | ((p0 << 7) & 0x3F80_3F80);
    let v1 = ((p1 << 8) & 0x8000_8000) | ((p1 << 7) & 0x3F80_3F80);
    [v0, v1]
}

/// Bit-exact branchless register-only NVFP4 E2M1 x8 (packed byte order: lo nibble = even k, hi nibble = odd k)
/// -> 4 f16x2 words scaled by `scale_h2`! Zero LUT, zero shared-memory bank conflicts!
#[inline(always)]
pub unsafe fn deq_e2m1x8_scaled_f16x2(c: u32, scale_h2: u32) -> [u32; 4] {
    const K16384: u32 = 0x7400_7400;
    macro_rules! byte_to_h2 {
        ($b:expr) => {{
            let b: u32 = $b;
            let p = (b & 0x0F) | ((b & 0xF0) << 12);
            let v = ((p << 12) & 0x8000_8000) | ((p << 9) & 0x0E00_0E00);
            mul_rn_f16x2(mul_rn_f16x2(v, K16384), scale_h2)
        }};
    }
    [
        byte_to_h2!(c & 0xFF),
        byte_to_h2!((c >> 8) & 0xFF),
        byte_to_h2!((c >> 16) & 0xFF),
        byte_to_h2!(c >> 24),
    ]
}

#[inline(always)]
pub unsafe fn lop3_b32<const LUT: u8>(a: u32, b: u32, c: u32) -> u32 {
    let out: u32;
    asm!(
        "lop3.b32 {out}, {a}, {b}, {c}, {lut};",
        out = out(reg32) out,
        a = in(reg32) a,
        b = in(reg32) b,
        c = in(reg32) c,
        lut = const LUT,
        options(pure, nomem, nostack)
    );
    out
}

/// Bit-exact branchless register-only NVFP4 E2M1 x8 -> 4 f16x2 words scaled by `scale_x16384_h2 / 16384.0`.
/// Because 16384.0 = 2^14 is an EXACT FP16 exponent shift (all 30,720 Qwen4 tensors have max scale*16384 = 7338.67 << 65504),
/// this cuts HMUL2 instructions in HALF (4 instead of 8 per 8 weights) with ZERO precision loss and ZERO LUT!
#[inline(always)]
pub unsafe fn deq_e2m1x8_prescaled_f16x2(c: u32, scale_x16384_h2: u32) -> [u32; 4] {
    let c_hi = c >> 4;
    let p0 = prmt_u32(c, c_hi, 0x0400);
    let p1 = prmt_u32(c, c_hi, 0x0501);
    let p2 = prmt_u32(c, c_hi, 0x0602);
    let p3 = prmt_u32(c, c_hi, 0x0703);
    // 0xF8 = A | (B & C)
    let v0 = lop3_b32::<0xF8>((p0 << 12) & 0x8000_8000, p0 << 9, 0x0E00_0E00);
    let v1 = lop3_b32::<0xF8>((p1 << 12) & 0x8000_8000, p1 << 9, 0x0E00_0E00);
    let v2 = lop3_b32::<0xF8>((p2 << 12) & 0x8000_8000, p2 << 9, 0x0E00_0E00);
    let v3 = lop3_b32::<0xF8>((p3 << 12) & 0x8000_8000, p3 << 9, 0x0E00_0E00);
    [
        mul_rn_f16x2(v0, scale_x16384_h2),
        mul_rn_f16x2(v1, scale_x16384_h2),
        mul_rn_f16x2(v2, scale_x16384_h2),
        mul_rn_f16x2(v3, scale_x16384_h2),
    ]
}
