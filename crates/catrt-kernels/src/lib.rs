#![no_std]
#![feature(abi_ptx, asm_experimental_arch, stdarch_nvptx)]
#![allow(unsafe_op_in_unsafe_fn)]

use core::arch::{asm, global_asm};
use core::panic::PanicInfo;

global_asm!(".extern .shared .align 16 .b8 dyn_smem_buf[];");

pub mod sm70_intrinsics;
pub mod hc;
pub mod gemm_fp16;
pub mod gemm_prefill;
pub mod moe_nvfp4;
pub mod moe_prefill_hmma;
pub mod gdn;
pub mod gdn_wy;
pub mod ple;
pub mod qsa;
pub mod qsa_prefill;
pub mod dflash2;
pub mod extra;
pub mod modernbert;
pub mod qwen35_decide;

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    unsafe { asm!("trap;", options(noreturn)) }
}
