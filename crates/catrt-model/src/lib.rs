//! Pure-Rust TP=2 Qwen4-35B-A3B + PLE + DFlash2 Engine on 2x V100 SM70.
pub mod kernels;
pub mod weights;
pub mod engine;
pub mod dflash;
pub mod sampler;
pub mod prefix_cache;

pub use engine::{BatchDecodeItem, Tp2Engine};
pub use sampler::{SampleOutcome, SamplingParams};
