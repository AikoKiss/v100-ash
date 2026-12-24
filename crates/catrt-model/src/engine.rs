//! Complete pure-Rust TP=2 Qwen4-35B-A3B + PLE + NVFP4 Execution Engine on 2x V100 SM70.

use crate::kernels::Sm70Kernels;
use crate::weights::*;
use catrt_cuda::{CUdeviceptr, CudaContext, CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, PinnedBuf};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Barrier};
use std::time::Instant;

pub const MAX_BATCH_TOKENS: usize = 2048;
pub const MAX_SEQS: usize = 8;
pub const LM_HEAD_BLOCKS: usize = 320;

pub const LM_FILTER_MAX_CANDS: usize = 4096;
pub const LM_SPEC_CANDS: usize = 256;

pub struct RankScratch {
    // Persistent activations
    pub h_buf: DeviceBuf,       // [MAX_T, 8192] f16
    pub xn_buf: DeviceBuf,      // [MAX_T, 8192] f16
    pub hc_down: DeviceBuf,     // [MAX_T, 260] f16
    pub hc_down_raw: DeviceBuf, // [MAX_T, 260] f16 (prefill GEMM output)
    pub inj_buf: DeviceBuf,     // [MAX_T, 4] f16
    pub inj_part_f32: DeviceBuf,// [MAX_T, 4, 4] f32 (128 KB)
    pub blk_in: DeviceBuf,      // [MAX_T, 2048] f16
    pub blk_out: DeviceBuf,     // [MAX_T, 2048] f16

    // P2P receive buffers (written directly by peer GPU over PCIe Gen3 x16!)
    // 4-slot ring for peer_recv_blk prevents GPU0 step seq+1 overwriting GPU1 step seq before read!
    pub peer_recv_blk: DeviceBuf, // 4 x [MAX_T, 2048] f16
    pub peer_flag: DeviceBuf,     // [1] u32 (monotonic seq written by peer!)
    pub p2p_seq_table: DeviceBuf, // [65536] u32 = [0..65535] for zero-SM Copy-Engine P2P signaling!
    pub hc_down_part: DeviceBuf,  // [4, 33, 8, 8] f32
    pub hc_down_cnt: DeviceBuf,   // [33] u32 (self-resetting)
    pub peer_arg_val: DeviceBuf,  // [8] f32
    pub peer_arg_id: DeviceBuf,   // [8] i32

    // Inputs
    pub tok_ids: DeviceBuf,       // [MAX_T] i32
    pub positions: DeviceBuf,     // [MAX_T] i32
    pub q_to_seq: DeviceBuf,      // [MAX_T] i32
    pub qsl: DeviceBuf,           // [MAX_SEQS + 1] i32
    pub ngram_ctx: DeviceBuf,     // [MAX_SEQS, 2] i32
    pub slot_map: DeviceBuf,      // [MAX_T] i64
    pub comp_slot_map: DeviceBuf, // [MAX_T] i64

    // PLE scratch
    pub ple_ids: DeviceBuf,       // [MAX_T, 16] i64
    pub ple_emb: DeviceBuf,       // [MAX_T, 2048] f16
    pub ple_k: DeviceBuf,         // [MAX_T, 8192] f16
    pub ple_v: DeviceBuf,         // [MAX_T, 2048] f16
    pub ple_gv: DeviceBuf,        // [MAX_T, 8192] f16
    pub ple_ci: DeviceBuf,        // [MAX_T, 8192] f16
    pub ple_conv_state: DeviceBuf,// [MAX_SEQS, 8192, 9] f16

    // GDN scratch + per-layer persistent states (30 GDN layers indexed 0..30)
    pub splitk_f32: DeviceBuf,    // [8, 16, 2048] f32 (1 MiB)
    pub gdn_qkvzab: DeviceBuf,    // [MAX_T, 6176] f16
    pub qsa_qkv: DeviceBuf,       // [MAX_T, 4608] f16
    pub gdn_qkv_c: DeviceBuf,     // [MAX_T, 4096] f16
    pub gdn_y: DeviceBuf,         // [MAX_T, 2048] f16
    pub gdn_q_norm: DeviceBuf,    // [Hk, MAX_T, 128] f16
    pub gdn_k_norm: DeviceBuf,    // [Hk, MAX_T, 128] f16
    pub gdn_v_buf: DeviceBuf,     // [Hv, MAX_T, 128] f16
    pub gdn_g_buf: DeviceBuf,     // [Hv, MAX_T] f32
    pub gdn_b_buf: DeviceBuf,     // [Hv, MAX_T] f32
    pub gdn_a_bar: DeviceBuf,     // [Hv, MAX_T, 64] f16
    pub gdn_p_out: DeviceBuf,     // [Hv, MAX_T, 64] f16
    pub gdn_o_f32: DeviceBuf,     // [Hv, MAX_T, 128] f32
    pub gdn_conv_states: Vec<DeviceBuf>, // 30 x [MAX_SEQS, 4096, 3] f16
    pub gdn_ssm_states: Vec<DeviceBuf>,  // 30 x [MAX_SEQS, 16, 128, 128] f32

    // QSA scratch + per-layer persistent FP8 E4M3 paged KV cache (10 QSA layers)
    pub qsa_q: DeviceBuf,         // [MAX_T, 8, 256] f16
    pub qsa_gate: DeviceBuf,      // [MAX_T, 8, 256] f16
    pub qsa_ao: DeviceBuf,        // [MAX_T, 8, 256] f16
    pub qsa_idx_qk: DeviceBuf,    // [MAX_T, 640] f16
    pub qsa_iq: DeviceBuf,        // [MAX_T, 4, 128] f16
    pub qsa_scores: DeviceBuf,    // [512, 32768] f32 (64 MiB, 8x higher occupancy in sparse prefill!)
    pub qsa_topk: DeviceBuf,      // [MAX_T, 2051] i32
    pub qsa_num_groups: DeviceBuf,// [MAX_T] i32
    pub qsa_block_table: DeviceBuf,// [MAX_SEQS, 32] i32
    pub qsa_split_o: DeviceBuf,   // [8, 32, 8, 256] f32 (2 MiB, Split-KV FlashDecoding partial O)
    pub qsa_split_ml: DeviceBuf,  // [8, 32, 8, 2] f32 (16 KiB, Split-KV FlashDecoding partial m,l)
    pub qsa_k_caches: Vec<DeviceBuf>,      // 10 x [num_blocks, 4096, 256] u8 (FP8 E4M3)
    pub qsa_v_caches: Vec<DeviceBuf>,      // 10 x [num_blocks, 4096, 256] u8 (FP8 E4M3)
    pub qsa_raw_k_rings: Vec<DeviceBuf>,   // 10 x [MAX_SEQS, 4, 128] f16
    pub qsa_comp_k_caches: Vec<DeviceBuf>, // 10 x [num_blocks, 1024, 128] f16

    // MoE scratch
    pub moe_logits: DeviceBuf,    // [MAX_T, 256] f16
    pub moe_topk_ids: DeviceBuf,  // [MAX_T, 8] i32
    pub moe_topk_w: DeviceBuf,    // [MAX_T, 8] f32
    pub moe_act_e: DeviceBuf,     // [64] i32
    pub moe_act_c: DeviceBuf,     // [64] i32
    pub moe_act_s: DeviceBuf,     // [64, 8] i32
    pub moe_n_act: DeviceBuf,     // [1] i32
    pub moe_inter: DeviceBuf,     // [8 * 8, 256] f16
    pub moe_sh_inter: DeviceBuf,  // [8, 256] f16
    pub moe_sh_sig: DeviceBuf,    // [8] f32
    pub moe_w2_gy: DeviceBuf,     // [128, 64, 16] f16
    pub moe_w2_gsh: DeviceBuf,    // [128, 8, 16] f16
    pub moe_w2_gdone: DeviceBuf,  // [128] u32 (self-resetting)
    // Prefill MoE scratch (MAX_T = 512)
    pub moe_rsh_raw: DeviceBuf,     // [MAX_T, 776] f16
    pub moe_sh_inter_pre: DeviceBuf,// [MAX_T, I_LOCAL] f16
    pub moe_sh_sig_pre: DeviceBuf,  // [MAX_T] f32
    pub moe_sh_out_pre: DeviceBuf,  // [MAX_T, H_DIM] f16
    pub moe_inter_pre: DeviceBuf,   // [MAX_T * 8, I_LOCAL] f16
    pub moe_pre_offs: DeviceBuf,    // [257] i32
    pub moe_pre_perm: DeviceBuf,    // [MAX_T * 8] i32
    pub moe_pre_act_e: DeviceBuf,   // [256] i32
    pub moe_pre_n_act: DeviceBuf,   // [1] i32
    pub moe_tile_exp: DeviceBuf,    // [MAX_TILES] i32
    pub moe_tile_start: DeviceBuf,  // [MAX_TILES] i32
    pub moe_tile_count: DeviceBuf,  // [MAX_TILES] i32
    pub moe_num_tiles: DeviceBuf,   // [1] i32
    pub moe_sorted_tok: DeviceBuf,  // [MAX_T * 8] i32
    pub moe_w2_tmp: DeviceBuf,      // [MAX_T * 8, H_DIM] f16
    pub gemm_splitk_buf: DeviceBuf, // [8, MAX_T, 260] f32 for split-K skinny GEMMs

    // LM head argmax
    pub lm_blk_vals: DeviceBuf,   // [8, LM_HEAD_BLOCKS] f32
    pub lm_blk_ids: DeviceBuf,    // [8, LM_HEAD_BLOCKS] i32
    pub lm_loc_val: DeviceBuf,    // [8] f32
    pub lm_loc_id: DeviceBuf,     // [8] i32
    pub out_tok_ids: DeviceBuf,   // [8] i32
    pub seq_slots: DeviceBuf,     // [8] i32 (batch slot -> persistent state slot)
    pub lm_logits_f16: DeviceBuf, // [8, VOCAB_LOCAL] f16 (exact logits for sampling/logprobs)
    pub lm_row_inv_temp: DeviceBuf, // [8] f32
    pub lm_row_delta: DeviceBuf,    // [8] f32
    pub lm_gmax: DeviceBuf,         // [8] f32
    pub lm_loc_sumexp: DeviceBuf,   // [8] f32
    pub lm_cand_counts: DeviceBuf,  // [8] u32
    pub lm_cand_ids: DeviceBuf,     // [8, LM_FILTER_MAX_CANDS] i32
    pub lm_cand_vals: DeviceBuf,    // [8, LM_FILTER_MAX_CANDS] f32

    // Speculative decode state rollback snapshots (M <= 8)
    pub ple_conv_snap: DeviceBuf,        // [8, 8192, 9] f16
    pub gdn_conv_snaps: Vec<DeviceBuf>,  // 30 x [8, 4096, 3] f16
    pub gdn_ssm_snaps: Vec<DeviceBuf>,   // 30 x [8, 16, 128, 128] f32
    pub qsa_raw_k_snaps: Vec<DeviceBuf>, // 10 x [8, 4, 128] f16
    pub gdn_ssm_dst_ptrs: DeviceBuf,     // [30] u64
    pub gdn_ssm_src_ptrs: DeviceBuf,     // [30] u64
    pub gdn_conv_dst_ptrs: DeviceBuf,    // [30] u64
    pub gdn_conv_src_ptrs: DeviceBuf,    // [30] u64
    pub qsa_rawk_dst_ptrs: DeviceBuf,    // [10] u64
    pub qsa_rawk_src_ptrs: DeviceBuf,    // [10] u64
}

impl RankScratch {
    pub fn alloc(ctx: &CudaContext, stream: &CudaStream, num_kv_blocks: usize) -> Result<Self, String> {
        ctx.bind()?;
        let a = |bytes: usize| DeviceBuf::alloc_zeroed(bytes, stream);
        let mut gdn_conv_states = Vec::with_capacity(30);
        let mut gdn_ssm_states = Vec::with_capacity(30);
        let mut gdn_conv_snaps = Vec::with_capacity(30);
        let mut gdn_ssm_snaps = Vec::with_capacity(30);
        for _ in 0..30 {
            gdn_conv_states.push(a(MAX_SEQS * GDN_QKV_LOCAL * 3 * 2)?);
            gdn_ssm_states.push(a(MAX_SEQS * GDN_HV_LOCAL * GDN_D * GDN_D * 4)?);
            gdn_conv_snaps.push(a(8 * GDN_QKV_LOCAL * 3 * 2)?);
            gdn_ssm_snaps.push(a(8 * GDN_HV_LOCAL * GDN_D * GDN_D * 4)?);
        }
        let gdn_ssm_dst_ptrs = { let v: Vec<u64> = gdn_ssm_states.iter().map(|b| b.ptr).collect(); let buf = DeviceBuf::alloc(30 * 8)?; buf.copy_from_host(&v)?; buf };
        let gdn_ssm_src_ptrs = { let v: Vec<u64> = gdn_ssm_snaps.iter().map(|b| b.ptr).collect(); let buf = DeviceBuf::alloc(30 * 8)?; buf.copy_from_host(&v)?; buf };
        let gdn_conv_dst_ptrs = { let v: Vec<u64> = gdn_conv_states.iter().map(|b| b.ptr).collect(); let buf = DeviceBuf::alloc(30 * 8)?; buf.copy_from_host(&v)?; buf };
        let gdn_conv_src_ptrs = { let v: Vec<u64> = gdn_conv_snaps.iter().map(|b| b.ptr).collect(); let buf = DeviceBuf::alloc(30 * 8)?; buf.copy_from_host(&v)?; buf };
        let mut qsa_k_caches = Vec::with_capacity(10);
        let mut qsa_v_caches = Vec::with_capacity(10);
        let mut qsa_raw_k_rings = Vec::with_capacity(10);
        let mut qsa_raw_k_snaps = Vec::with_capacity(10);
        let mut qsa_comp_k_caches = Vec::with_capacity(10);
        for _ in 0..10 {
            qsa_k_caches.push(a(num_kv_blocks * QSA_BLOCK_SIZE * QSA_D)?);
            qsa_v_caches.push(a(num_kv_blocks * QSA_BLOCK_SIZE * QSA_D)?);
            qsa_raw_k_rings.push(a(MAX_SEQS * 4 * 128 * 2)?);
            qsa_raw_k_snaps.push(a(8 * 4 * 128 * 2)?);
            qsa_comp_k_caches.push(a(num_kv_blocks * (QSA_BLOCK_SIZE / 4) * 128 * 2)?);
        }
        let qsa_rawk_dst_ptrs = { let v: Vec<u64> = qsa_raw_k_rings.iter().map(|b| b.ptr).collect(); let buf = DeviceBuf::alloc(10 * 8)?; buf.copy_from_host(&v)?; buf };
        let qsa_rawk_src_ptrs = { let v: Vec<u64> = qsa_raw_k_snaps.iter().map(|b| b.ptr).collect(); let buf = DeviceBuf::alloc(10 * 8)?; buf.copy_from_host(&v)?; buf };
        Ok(Self {
            h_buf: a(MAX_BATCH_TOKENS * HC_DIM * 2)?,
            xn_buf: a(MAX_BATCH_TOKENS * HC_DIM * 2)?,
            hc_down: a(MAX_BATCH_TOKENS * 260 * 2)?,
            hc_down_raw: a(MAX_BATCH_TOKENS * 260 * 2)?,
            inj_buf: a(MAX_BATCH_TOKENS * 4 * 2)?,
            inj_part_f32: a(MAX_BATCH_TOKENS * 16 * 4)?,
            blk_in: a(MAX_BATCH_TOKENS * H_DIM * 2)?,
            blk_out: a(MAX_BATCH_TOKENS * H_DIM * 2)?,
            peer_recv_blk: a(4 * MAX_BATCH_TOKENS * H_DIM * 2)?,
            peer_flag: a(4)?,
            p2p_seq_table: {
                let v: Vec<u32> = (0..65536u32).collect();
                let b = DeviceBuf::alloc(65536 * 4)?;
                b.copy_from_host(&v)?;
                b
            },
            hc_down_part: a(4 * 33 * 8 * 8 * 4)?,
            hc_down_cnt: a(33 * 4)?,
            peer_arg_val: a(8 * 4)?,
            peer_arg_id: a(8 * 4)?,
            tok_ids: a(MAX_BATCH_TOKENS * 4)?,
            positions: a(MAX_BATCH_TOKENS * 4)?,
            q_to_seq: a(MAX_BATCH_TOKENS * 4)?,
            qsl: a((MAX_SEQS + 1) * 4)?,
            ngram_ctx: a(MAX_SEQS * 2 * 4)?,
            slot_map: a(MAX_BATCH_TOKENS * 8)?,
            comp_slot_map: a(MAX_BATCH_TOKENS * 8)?,
            ple_ids: a(MAX_BATCH_TOKENS * 16 * 8)?,
            ple_emb: a(MAX_BATCH_TOKENS * H_DIM * 2)?,
            ple_k: a(MAX_BATCH_TOKENS * HC_DIM * 2)?,
            ple_v: a(MAX_BATCH_TOKENS * H_DIM * 2)?,
            ple_gv: a(MAX_BATCH_TOKENS * HC_DIM * 2)?,
            ple_ci: a(MAX_BATCH_TOKENS * HC_DIM * 2)?,
            ple_conv_state: a(MAX_SEQS * HC_DIM * 9 * 2)?,
            splitk_f32: a(8 * 16 * 2048 * 4)?,
            gdn_qkvzab: a(MAX_BATCH_TOKENS * 6176 * 2)?,
            qsa_qkv: a(MAX_BATCH_TOKENS * 4608 * 2)?,
            gdn_qkv_c: a(MAX_BATCH_TOKENS * GDN_QKV_LOCAL * 2)?,
            gdn_y: a(MAX_BATCH_TOKENS * GDN_Z_LOCAL * 2)?,
            gdn_q_norm: a(GDN_HK_LOCAL * MAX_BATCH_TOKENS * GDN_D * 2)?,
            gdn_k_norm: a(GDN_HK_LOCAL * MAX_BATCH_TOKENS * GDN_D * 2)?,
            gdn_v_buf: a(GDN_HV_LOCAL * MAX_BATCH_TOKENS * GDN_D * 2)?,
            gdn_g_buf: a(GDN_HV_LOCAL * MAX_BATCH_TOKENS * 4)?,
            gdn_b_buf: a(GDN_HV_LOCAL * MAX_BATCH_TOKENS * 4)?,
            gdn_a_bar: a(GDN_HV_LOCAL * MAX_BATCH_TOKENS * 64 * 2)?,
            gdn_p_out: a(GDN_HV_LOCAL * MAX_BATCH_TOKENS * 64 * 2)?,
            gdn_o_f32: a(GDN_HV_LOCAL * MAX_BATCH_TOKENS * GDN_D * 4)?,
            gdn_conv_states,
            gdn_ssm_states,
            qsa_q: a(MAX_BATCH_TOKENS * 8 * 256 * 2)?,
            qsa_gate: a(MAX_BATCH_TOKENS * 8 * 256 * 2)?,
            qsa_ao: a(MAX_BATCH_TOKENS * 8 * 256 * 2)?,
            qsa_idx_qk: a(MAX_BATCH_TOKENS * 640 * 2)?,
            qsa_iq: a(MAX_BATCH_TOKENS * 4 * 128 * 2)?,
            qsa_scores: a(512 * 32768 * 4)?,
            qsa_topk: a(MAX_BATCH_TOKENS * 2051 * 4)?,
            qsa_num_groups: a(MAX_BATCH_TOKENS * 4)?,
            qsa_block_table: a(MAX_SEQS * 32 * 4)?,
            qsa_split_o: a(8 * 32 * 8 * 256 * 4)?,
            qsa_split_ml: a(8 * 32 * 8 * 2 * 4)?,
            qsa_k_caches,
            qsa_v_caches,
            qsa_raw_k_rings,
            qsa_comp_k_caches,
            moe_logits: a(MAX_BATCH_TOKENS * 256 * 2)?,
            moe_topk_ids: a(MAX_BATCH_TOKENS * 8 * 4)?,
            moe_topk_w: a(MAX_BATCH_TOKENS * 8 * 4)?,
            moe_act_e: a(64 * 4)?,
            moe_act_c: a(64 * 4)?,
            moe_act_s: a(64 * 8 * 4)?,
            moe_n_act: a(4)?,
            moe_inter: a(64 * I_LOCAL * 2)?,
            moe_sh_inter: a(8 * I_LOCAL * 2)?,
            moe_sh_sig: a(8 * 4)?,
            moe_w2_gy: a(128 * 64 * 16 * 2)?,
            moe_w2_gsh: a(128 * 8 * 16 * 2)?,
            moe_w2_gdone: a(128 * 4)?,
            moe_rsh_raw: a(MAX_BATCH_TOKENS * 776 * 2)?,
            moe_sh_inter_pre: a(MAX_BATCH_TOKENS * I_LOCAL * 2)?,
            moe_sh_sig_pre: a(MAX_BATCH_TOKENS * 4)?,
            moe_sh_out_pre: a(MAX_BATCH_TOKENS * H_DIM * 2)?,
            moe_inter_pre: a(MAX_BATCH_TOKENS * 8 * I_LOCAL * 2)?,
            moe_pre_offs: a(257 * 4)?,
            moe_pre_perm: a(MAX_BATCH_TOKENS * 8 * 4)?,
            moe_pre_act_e: a(256 * 4)?,
            moe_pre_n_act: a(4)?,
            moe_tile_exp: a((256 + (MAX_BATCH_TOKENS * 8 + 15) / 16) * 4)?,
            moe_tile_start: a((256 + (MAX_BATCH_TOKENS * 8 + 15) / 16) * 4)?,
            moe_tile_count: a((256 + (MAX_BATCH_TOKENS * 8 + 15) / 16) * 4)?,
            moe_num_tiles: a(4)?,
            moe_sorted_tok: a(MAX_BATCH_TOKENS * 8 * 4)?,
            moe_w2_tmp: a(MAX_BATCH_TOKENS * 8 * H_DIM * 2)?,
            gemm_splitk_buf: a(8 * MAX_BATCH_TOKENS * 260 * 4)?,
            lm_blk_vals: a(8 * LM_HEAD_BLOCKS * 4)?,
            lm_blk_ids: a(8 * LM_HEAD_BLOCKS * 4)?,
            lm_loc_val: a(8 * 4)?,
            lm_loc_id: a(8 * 4)?,
            out_tok_ids: a(8 * 4)?,
            seq_slots: a(8 * 4)?,
            lm_logits_f16: a(8 * VOCAB_LOCAL * 2)?,
            lm_row_inv_temp: { let b = a(8 * 4)?; b.copy_from_host(&[1.0f32; 8])?; b },
            lm_row_delta: { let b = a(8 * 4)?; b.copy_from_host(&[12.0f32; 8])?; b },
            lm_gmax: a(8 * 4)?,
            lm_loc_sumexp: a(8 * 4)?,
            lm_cand_counts: a(8 * 4)?,
            lm_cand_ids: a(8 * LM_FILTER_MAX_CANDS * 4)?,
            lm_cand_vals: a(8 * LM_FILTER_MAX_CANDS * 4)?,
            ple_conv_snap: a(8 * HC_DIM * 9 * 2)?,
            gdn_ssm_dst_ptrs,
            gdn_ssm_src_ptrs,
            gdn_conv_dst_ptrs,
            gdn_conv_src_ptrs,
            qsa_rawk_dst_ptrs,
            qsa_rawk_src_ptrs,
            gdn_conv_snaps,
            gdn_ssm_snaps,
            qsa_raw_k_snaps,
        })
    }

    pub fn reset_states(&self, stream: &CudaStream) -> Result<(), String> {
        self.ple_conv_state.zero_async(stream)?;
        for s in &self.gdn_conv_states { s.zero_async(stream)?; }
        for s in &self.gdn_ssm_states { s.zero_async(stream)?; }
        for s in &self.qsa_raw_k_rings { s.zero_async(stream)?; }
        Ok(())
    }
}

pub struct RankState {
    pub rank: usize,
    pub stream: CudaStream,
    pub p2p_stream: CudaStream,
    pub p2p_ev: [CudaEvent; 4],
    pub p2p_done_ev: CudaEvent,
    pub kernels: Sm70Kernels,
    pub weights: RankWeights,
    pub scratch: RankScratch,
    pub peer_recv_blk_ptr: CUdeviceptr,
    pub peer_flag_ptr: CUdeviceptr,
    pub peer_arg_val_ptr: CUdeviceptr,
    pub peer_arg_id_ptr: CUdeviceptr,
    pub seq_counter: u32,
    pub dflash: Option<crate::dflash::DFlashRankState>,
    pub state_pool: Option<crate::prefix_cache::RankStatePool>,
    pub lm_logits_host: PinnedBuf<u16>,
    pub lm_gmax_host: PinnedBuf<f32>,
    pub lm_se_host: PinnedBuf<f32>,
    pub lm_cnt_host: PinnedBuf<u32>,
    pub lm_cids_host: PinnedBuf<i32>,
    pub lm_cvals_host: PinnedBuf<f32>,
    pub out_tok_host: PinnedBuf<i32>,
    pub batch_graphs: HashMap<(usize, bool, bool), CudaGraphExec>,
    pub prefill_m8_graphs: HashMap<(i32, bool, bool, bool), CudaGraphExec>,
    // Keep ctx LAST so stream/kernels/weights/scratch drop while context is still alive!
    pub ctx: CudaContext,
}

impl Drop for RankState {
    fn drop(&mut self) {
        let _ = self.ctx.bind();
        let _ = self.ctx.sync();
    }
}

impl RankState {
    #[inline]
    fn blk_slot_off(seq: u32) -> usize {
        ((seq as usize) & 3) * MAX_BATCH_TOKENS * H_DIM * 2
    }

    /// Speculatively enqueue async DtoH for filtered-logit metadata PLUS the first `LM_SPEC_CANDS` (256)
    /// candidate IDs & values per row so 99.9% of sampled steps complete in ONE single `stream.sync()`!
    #[inline]
    pub fn enqueue_spec_filter_dtoh(&self, n: usize, include_gmax: bool) -> Result<(), String> {
        let d = catrt_cuda::driver()?;
        let spec_bytes = LM_SPEC_CANDS * 4;
        unsafe {
            if include_gmax {
                catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(self.lm_gmax_host.host_ptr as *mut c_void, self.scratch.lm_gmax.ptr, n * 4, self.stream.raw), "spec gm")?;
            }
            catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(self.lm_se_host.host_ptr as *mut c_void, self.scratch.lm_loc_sumexp.ptr, n * 4, self.stream.raw), "spec se")?;
            catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(self.lm_cnt_host.host_ptr as *mut c_void, self.scratch.lm_cand_counts.ptr, n * 4, self.stream.raw), "spec cnt")?;
            for row in 0..n {
                let off = (row * LM_FILTER_MAX_CANDS * 4) as u64;
                let h_off = row * LM_FILTER_MAX_CANDS;
                catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(self.lm_cids_host.host_ptr.add(h_off) as *mut c_void, self.scratch.lm_cand_ids.ptr + off, spec_bytes, self.stream.raw), "spec cids")?;
                catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(self.lm_cvals_host.host_ptr.add(h_off) as *mut c_void, self.scratch.lm_cand_vals.ptr + off, spec_bytes, self.stream.raw), "spec cvals")?;
            }
        }
        Ok(())
    }

    /// Finish reading filtered candidates right after `self.stream.sync()`.
    /// Zero extra CUDA calls when all rows have `cnt <= LM_SPEC_CANDS` (exact tail DtoH fallback otherwise!).
    #[inline]
    pub fn finish_spec_filter_rows(&self, n: usize, include_gmax: bool) -> Result<([f32; 8], [f32; 8], [u32; 8], Vec<Vec<(i32, f32)>>), String> {
        let mut gm = [0.0f32; 8];
        let mut se = [0.0f32; 8];
        let mut cnt = [0u32; 8];
        if include_gmax {
            gm[..n].copy_from_slice(&self.lm_gmax_host.as_slice()[..n]);
        }
        se[..n].copy_from_slice(&self.lm_se_host.as_slice()[..n]);
        cnt[..n].copy_from_slice(&self.lm_cnt_host.as_slice()[..n]);
        let mut need_tail = false;
        for row in 0..n {
            let c = cnt[row] as usize;
            if c > LM_SPEC_CANDS && c <= LM_FILTER_MAX_CANDS {
                if !need_tail { need_tail = true; }
                let d = catrt_cuda::driver()?;
                let h_off = row * LM_FILTER_MAX_CANDS + LM_SPEC_CANDS;
                let d_off = (h_off * 4) as u64;
                let tail_bytes = (c - LM_SPEC_CANDS) * 4;
                unsafe {
                    catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(self.lm_cids_host.host_ptr.add(h_off) as *mut c_void, self.scratch.lm_cand_ids.ptr + d_off, tail_bytes, self.stream.raw), "tail cids")?;
                    catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(self.lm_cvals_host.host_ptr.add(h_off) as *mut c_void, self.scratch.lm_cand_vals.ptr + d_off, tail_bytes, self.stream.raw), "tail cvals")?;
                }
            }
        }
        if need_tail {
            self.stream.sync()?;
        }
        let ci = self.lm_cids_host.as_slice();
        let cv = self.lm_cvals_host.as_slice();
        let mut rows = Vec::with_capacity(n);
        for row in 0..n {
            let c = cnt[row] as usize;
            if c > 0 && c <= LM_FILTER_MAX_CANDS {
                let base = row * LM_FILTER_MAX_CANDS;
                let mut v = Vec::with_capacity(c);
                for j in 0..c { v.push((ci[base + j], cv[base + j])); }
                rows.push(v);
            } else {
                rows.push(Vec::new());
            }
        }
        Ok((gm, se, cnt, rows))
    }

    /// 1-launch GPU zero of hybrid recurrent/conv state for `slot` (replaces 71 sequential `cuMemsetD8Async` calls!).
    pub fn reset_slot(&self, slot: usize, stream: &CudaStream) -> Result<(), String> {
        let mut ssm_sc = self.scratch.gdn_ssm_dst_ptrs.ptr;
        let mut ssm_pl: CUdeviceptr = 0;
        let mut cnv_sc = self.scratch.gdn_conv_dst_ptrs.ptr;
        let mut cnv_pl: CUdeviceptr = 0;
        let mut rwk_sc = self.scratch.qsa_rawk_dst_ptrs.ptr;
        let mut rwk_pl: CUdeviceptr = 0;
        let mut ple_sc = self.scratch.ple_conv_state.ptr;
        let mut ple_pl: CUdeviceptr = 0;
        let mut s_slot = slot as i32;
        let mut p_idx = 0i32;
        let mut mode = 2i32;
        let mut params = [
            &mut ssm_sc as *mut _ as *mut c_void,
            &mut ssm_pl as *mut _ as *mut c_void,
            &mut cnv_sc as *mut _ as *mut c_void,
            &mut cnv_pl as *mut _ as *mut c_void,
            &mut rwk_sc as *mut _ as *mut c_void,
            &mut rwk_pl as *mut _ as *mut c_void,
            &mut ple_sc as *mut _ as *mut c_void,
            &mut ple_pl as *mut _ as *mut c_void,
            &mut s_slot as *mut _ as *mut c_void,
            &mut p_idx as *mut _ as *mut c_void,
            &mut mode as *mut _ as *mut c_void,
        ];
        unsafe { self.kernels.prefix_state_copy_kernel.launch((528, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    pub fn enqueue_forward_m8(
        &mut self,
        ple_uva_ptr: CUdeviceptr,
        m: i32,
    ) -> Result<(), String> {
        self.enqueue_forward_m8_inner(ple_uva_ptr, m, false, false, false)
    }

    pub fn enqueue_forward_m8_inner(
        &mut self,
        ple_uva_ptr: CUdeviceptr,
        m: i32,
        trace: bool,
        save_snaps: bool,
        capture_aux: bool,
    ) -> Result<(), String> {
        self.enqueue_forward_m8_batch(ple_uva_ptr, 1, m, trace, save_snaps, capture_aux, false, false, false)
    }

    pub fn enqueue_forward_m8_batch(
        &mut self,
        ple_uva_ptr: CUdeviceptr,
        num_seqs: i32,
        t_per_seq: i32,
        trace: bool,
        save_snaps: bool,
        capture_aux: bool,
        use_seq_slots: bool,
        use_sparse: bool,
        compute_logits: bool,
    ) -> Result<(), String> {
        let m = num_seqs * t_per_seq;
        let seq_slots_ptr: CUdeviceptr = if use_seq_slots { self.scratch.seq_slots.ptr } else { 0 };
        let dump_stat = |label: &str, buf: &DeviceBuf, elems: usize, rank: usize, st: &CudaStream| -> Result<(), String> {
            if !trace || rank != 0 { return Ok(()); }
            st.sync()?;
            let mut host = vec![0u16; elems];
            buf.copy_to_host(&mut host)?;
            let mut sum_sq = 0.0f64;
            let mut max_abs = 0.0f32;
            let mut nans = 0usize;
            let mut f4 = [0.0f32; 4];
            for (i, &h) in host.iter().enumerate() {
                let v = catrt_loader::f16_to_f32(h);
                if !v.is_finite() { nans += 1; continue; }
                let av = v.abs();
                if av > max_abs { max_abs = av; }
                sum_sq += (v as f64) * (v as f64);
                if i < 4 { f4[i] = v; }
            }
            println!(
                "RS  {label:22}: norm={:.4} max={:.4} nans={nans} first4=[{:.5}, {:.5}, {:.5}, {:.5}]",
                sum_sq.sqrt(), max_abs, f4[0], f4[1], f4[2], f4[3]
            );
            Ok(())
        };
        let k = &self.kernels;
        let s = &self.stream;
        let w = &self.weights;
        let sc = &self.scratch;
        let mut seq = self.seq_counter;
        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;

        // 1. Embed Init + 4x-smaller [M, 2048] TP=2 P2P AllReduce + Broadcast into h_buf!
        seq = seq.wrapping_add(1);
        let blk_off = Self::blk_slot_off(seq);
        {
            let mut tbl = w.embed_w.ptr;
            let mut tids = sc.tok_ids.ptr;
            let mut lout = sc.blk_out.ptr;
            let mut pout = self.peer_recv_blk_ptr + blk_off as u64;
            let mut mm = m;
            let mut vs = w.vocab_start as i32;
            let mut vl = VOCAB_LOCAL as i32;
            let mut params = [
                &mut tbl as *mut _ as *mut c_void, &mut tids as *mut _ as *mut c_void,
                &mut lout as *mut _ as *mut c_void, &mut pout as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
                &mut vl as *mut _ as *mut c_void,
            ];
            unsafe { k.hc_embed_local_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
        }
        k.p2p_signal(s, self.peer_flag_ptr, seq)?;
        {
            let mut lin = sc.blk_out.ptr;
            let mut pin = sc.peer_recv_blk.ptr + blk_off as u64;
            let mut hout = sc.h_buf.ptr;
            let mut pf = sc.peer_flag.ptr;
            let mut es = seq;
            let mut mm = m;
            let mut params = [
                &mut lin as *mut _ as *mut c_void, &mut pin as *mut _ as *mut c_void,
                &mut hout as *mut _ as *mut c_void, &mut pf as *mut _ as *mut c_void,
                &mut es as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
            ];
            unsafe { k.hc_embed_add_broadcast_p2p_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
        }
        dump_stat("embed_h", &sc.h_buf, (m as usize) * HC_DIM, self.rank, s)?;

        let mut has_pending = false;
        let eps = EPS;

        // 2. All 40 Qwen4 layers
        for l in 0..NUM_LAYERS {
            let lw = &w.layers[l];

            // PLE at layer 1 (terminates pending combine before adding PLE output to H!)
            if let Some(ple) = &lw.ple {
                if has_pending {
                    let mut hio = sc.h_buf.ptr;
                    let mut xn_null: CUdeviceptr = 0;
                    let mut lb = sc.blk_out.ptr;
                    let mut pb = sc.peer_recv_blk.ptr + Self::blk_slot_off(seq) as u64;
                    let mut inj = sc.inj_buf.ptr;
                    let mut nw_null: CUdeviceptr = 0;
                    let mut pf = sc.peer_flag.ptr;
                    let mut es = seq;
                    let mut mm = m;
                    let mut e = eps;
                    let mut params = [
                        &mut hio as *mut _ as *mut c_void, &mut xn_null as *mut _ as *mut c_void,
                        &mut lb as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void,
                        &mut inj as *mut _ as *mut c_void, &mut nw_null as *mut _ as *mut c_void,
                        &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
                        &mut mm as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                    ];
                    unsafe { k.hc_combine_rms_norm_p2p_f16.launch((m as u32, 4, 1), (256, 1, 1), 0, s, &mut params)?; }
                    has_pending = false;
                }
                // Hash + UVA gather + key/value proj + gate/norm + dilated conv add
                {
                    let mut ii = sc.tok_ids.ptr;
                    let mut nc = sc.ngram_ctx.ptr;
                    let mut qsl = sc.qsl.ptr;
                    let mut mult = ple.multipliers.ptr;
                    let mut vs = ple.vocab_sizes.ptr;
                    let mut off = ple.offsets.ptr;
                    let mut oid = sc.ple_ids.ptr;
                    let mut nt = m;
                    let mut ns = num_seqs;
                    let mut eos = EOS_TOKEN_ID;
                    let mut params = [
                        &mut ii as *mut _ as *mut c_void, &mut nc as *mut _ as *mut c_void,
                        &mut qsl as *mut _ as *mut c_void, &mut mult as *mut _ as *mut c_void,
                        &mut vs as *mut _ as *mut c_void, &mut off as *mut _ as *mut c_void,
                        &mut oid as *mut _ as *mut c_void, &mut nt as *mut _ as *mut c_void,
                        &mut ns as *mut _ as *mut c_void, &mut eos as *mut _ as *mut c_void,
                    ];
                    unsafe { k.ple_ngram_hash_i64.launch((1, 1, 1), (128, 1, 1), 0, s, &mut params)?; }
                }
                {
                    let mut uva = ple_uva_ptr;
                    let mut ids = sc.ple_ids.ptr;
                    let mut emb = sc.ple_emb.ptr;
                    let mut nt = m;
                    let mut params = [
                        &mut uva as *mut _ as *mut c_void, &mut ids as *mut _ as *mut c_void,
                        &mut emb as *mut _ as *mut c_void, &mut nt as *mut _ as *mut c_void,
                    ];
                    unsafe { k.ple_gather_uva_bf16_to_f16.launch((m as u32, 16, 1), (128, 1, 1), 0, s, &mut params)?; }
                }
                k.linear_f16_m16(s, sc.ple_emb.ptr, ple.key_proj_w.ptr, sc.ple_k.ptr, 0, m, HC_DIM as i32, H_DIM as i32, sc.splitk_f32.ptr, 1)?;
                k.linear_f16_m16(s, sc.ple_emb.ptr, ple.value_proj_w.ptr, sc.ple_v.ptr, 0, m, H_DIM as i32, H_DIM as i32, sc.splitk_f32.ptr, 2)?;
                {
                    let mut kp = sc.ple_k.ptr; let mut vp = sc.ple_v.ptr; let mut hp = sc.h_buf.ptr;
                    let mut nkw = ple.norm_key_w.ptr; let mut nqw = ple.norm_query_w.ptr; let mut ncw = ple.norm_conv_w.ptr;
                    let mut gv = sc.ple_gv.ptr; let mut ci = sc.ple_ci.ptr; let mut mm = m; let mut e = eps;
                    let mut params = [
                        &mut kp as *mut _ as *mut c_void, &mut vp as *mut _ as *mut c_void,
                        &mut hp as *mut _ as *mut c_void, &mut nkw as *mut _ as *mut c_void,
                        &mut nqw as *mut _ as *mut c_void, &mut ncw as *mut _ as *mut c_void,
                        &mut gv as *mut _ as *mut c_void, &mut ci as *mut _ as *mut c_void,
                        &mut mm as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                    ];
                    unsafe { k.ple_gate_norm_f16.launch((m as u32, 4, 1), (256, 1, 1), 128, s, &mut params)?; }
                }
                {
                    let mut ci = sc.ple_ci.ptr; let mut gv = sc.ple_gv.ptr; let mut cw = ple.conv1d_w.ptr;
                    let mut st = sc.ple_conv_state.ptr;
                    let mut psnap: CUdeviceptr = if save_snaps { sc.ple_conv_snap.ptr } else { 0 };
                    let mut hp = sc.h_buf.ptr;
                    let mut tl = t_per_seq; let mut upd = if save_snaps { 0i32 } else { 1i32 };
                    let mut sslots = seq_slots_ptr;
                    let mut params = [
                        &mut ci as *mut _ as *mut c_void, &mut gv as *mut _ as *mut c_void,
                        &mut cw as *mut _ as *mut c_void, &mut st as *mut _ as *mut c_void,
                        &mut psnap as *mut _ as *mut c_void,
                        &mut hp as *mut _ as *mut c_void, &mut tl as *mut _ as *mut c_void,
                        &mut upd as *mut _ as *mut c_void, &mut sslots as *mut _ as *mut c_void,
                    ];
                    unsafe { k.ple_dilated_conv_add_f16.launch((32, num_seqs as u32, 1), (256, 1, 1), 0, s, &mut params)?; }
                }
            }

            // attn_hc: combine pending (if any) + norm -> down_silu_inj -> up_mix
            Self::run_hc(k, s, &lw.attn_hc, sc, sc.peer_recv_blk.ptr + Self::blk_slot_off(seq) as u64, seq, has_pending, m, eps)?;
            if capture_aux {
                if let Some(df) = &self.dflash {
                    let tap_opt = match l {
                        20 => Some(0i32), 24 => Some(1i32), 28 => Some(2i32), 32 => Some(3i32), 36 => Some(4i32),
                        _ => None,
                    };
                    if let Some(mut tap_i) = tap_opt {
                        let mut src = sc.blk_in.ptr;
                        let mut dst = df.scratch.aux_tap_buf.ptr;
                        let mut mm = m;
                        let mut params = [
                            &mut src as *mut _ as *mut c_void, &mut dst as *mut _ as *mut c_void,
                            &mut mm as *mut _ as *mut c_void, &mut tap_i as *mut _ as *mut c_void,
                        ];
                        unsafe { k.copy_aux_tap_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
                    }
                }
            }
            if l == 0 {
                dump_stat("L0_attn_xn", &sc.xn_buf, (m as usize) * HC_DIM, self.rank, s)?;
                dump_stat("L0_attn_bi", &sc.blk_in, (m as usize) * H_DIM, self.rank, s)?;
                dump_stat("L0_attn_inj", &sc.inj_buf, (m as usize) * 4, self.rank, s)?;
            } else if l == 1 {
                dump_stat("L1_after_ple_h", &sc.h_buf, (m as usize) * HC_DIM, self.rank, s)?;
            }

            // Attention (GDN or QSA) -> writes blk_out + pushes peer_recv_blk[slot] + signals seq+1
            seq = seq.wrapping_add(1);
            let attn_peer_dst = self.peer_recv_blk_ptr + Self::blk_slot_off(seq) as u64;
            match &lw.attn {
                LayerAttn::Gdn(gw) => {
                    k.linear_f16_k2048_m8_packed(s, sc.blk_in.ptr, gw.in_qkvzab_packed.ptr, sc.gdn_qkvzab.ptr, 0, m, 6176)?;
                    {
                        let mut qi = sc.gdn_qkvzab.ptr; let mut cw = gw.conv1d_w.ptr;
                        let mut cs = sc.gdn_conv_states[gdn_idx].ptr;
                        let mut snap: CUdeviceptr = if save_snaps { sc.gdn_conv_snaps[gdn_idx].ptr } else { 0 };
                        let mut qo = sc.gdn_qkv_c.ptr; let mut tl = t_per_seq; let mut ch = GDN_QKV_LOCAL as i32;
                        let mut ist = 6176i32; let mut upd = if save_snaps { 0i32 } else { 1i32 };
                        let mut sslots = seq_slots_ptr;
                        let mut params = [
                            &mut qi as *mut _ as *mut c_void, &mut cw as *mut _ as *mut c_void,
                            &mut cs as *mut _ as *mut c_void, &mut snap as *mut _ as *mut c_void,
                            &mut qo as *mut _ as *mut c_void, &mut tl as *mut _ as *mut c_void,
                            &mut ch as *mut _ as *mut c_void, &mut ist as *mut _ as *mut c_void,
                            &mut upd as *mut _ as *mut c_void, &mut sslots as *mut _ as *mut c_void,
                        ];
                        unsafe { k.gdn_conv1d_silu_f16.launch(((GDN_QKV_LOCAL as u32 + 255) / 256, num_seqs as u32, 1), (256, 1, 1), 0, s, &mut params)?; }
                    }
                    {
                        let mut qo = sc.gdn_qkv_c.ptr; let mut z = sc.gdn_qkvzab.ptr + 4096 * 2;
                        let mut a = sc.gdn_qkvzab.ptr + 6144 * 2; let mut b = sc.gdn_qkvzab.ptr + 6160 * 2;
                        let mut al = gw.a_log.ptr; let mut dt = gw.dt_bias.ptr; let mut nw = gw.norm_w.ptr;
                        let mut ssm = sc.gdn_ssm_states[gdn_idx].ptr;
                        let mut snap: CUdeviceptr = if save_snaps { sc.gdn_ssm_snaps[gdn_idx].ptr } else { 0 };
                        let mut out = sc.gdn_y.ptr; let mut tl = t_per_seq;
                        let mut hk = GDN_HK_LOCAL as i32; let mut hv = GDN_HV_LOCAL as i32;
                        let mut abst = 6176i32; let mut upd = if save_snaps { 0i32 } else { 1i32 }; let mut e = eps;
                        let mut sslots = seq_slots_ptr;
                        let mut params = [
                            &mut qo as *mut _ as *mut c_void, &mut z as *mut _ as *mut c_void,
                            &mut a as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void,
                            &mut al as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void,
                            &mut nw as *mut _ as *mut c_void, &mut ssm as *mut _ as *mut c_void,
                            &mut snap as *mut _ as *mut c_void, &mut out as *mut _ as *mut c_void,
                            &mut tl as *mut _ as *mut c_void, &mut hk as *mut _ as *mut c_void,
                            &mut hv as *mut _ as *mut c_void, &mut abst as *mut _ as *mut c_void,
                            &mut upd as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                            &mut sslots as *mut _ as *mut c_void,
                        ];
                        unsafe { k.gdn_delta_rule_gated_norm_f16.launch(((GDN_HV_LOCAL * 16) as u32, num_seqs as u32, 1), (128, 1, 1), 2048, s, &mut params)?; }
                    }
                    {
                        let mut y = sc.gdn_y.ptr; let mut z = sc.gdn_qkvzab.ptr + 4096 * 2; let mut nw = gw.norm_w.ptr;
                        let mut hv = GDN_HV_LOCAL as i32; let mut zst = 6176i32; let mut e = eps;
                        let mut params = [
                            &mut y as *mut _ as *mut c_void, &mut z as *mut _ as *mut c_void,
                            &mut nw as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void,
                            &mut zst as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                        ];
                        unsafe { k.gdn_rmsnorm_gated_inplace_f16.launch((GDN_HV_LOCAL as u32, m as u32, 1), (128, 1, 1), 32, s, &mut params)?; }
                    }
                    k.linear_f16_k2048_m8_packed(s, sc.gdn_y.ptr, gw.out_proj_packed.ptr, sc.blk_out.ptr, attn_peer_dst, m, H_DIM as i32)?;
                    gdn_idx += 1;
                }
                LayerAttn::Qsa(qw) => {
                    k.linear_f16_k2048_m8_packed(s, sc.blk_in.ptr, qw.qkv_packed.ptr, sc.qsa_qkv.ptr, 0, m, 4608)?;
                    {
                        let mut qg = sc.qsa_qkv.ptr; let mut ki = sc.qsa_qkv.ptr + 4096 * 2; let mut vi = sc.qsa_qkv.ptr + 4352 * 2;
                        let mut qnw = qw.q_norm_w.ptr; let mut knw = qw.k_norm_w.ptr;
                        let mut pos = sc.positions.ptr; let mut qo = sc.qsa_q.ptr; let mut go = sc.qsa_gate.ptr;
                        let mut kc = sc.qsa_k_caches[qsa_idx].ptr; let mut vc = sc.qsa_v_caches[qsa_idx].ptr;
                        let mut sm = sc.slot_map.ptr; let mut nt = m; let mut hq = QSA_HQ_LOCAL as i32;
                        let mut qst = 4608i32;
                        let mut iks = 1.0f32 / qw.k_scale; let mut ivs = 1.0f32 / qw.v_scale;
                        let mut th = ROPE_THETA; let mut e = eps;
                        let mut params = [
                            &mut qg as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void, &mut vi as *mut _ as *mut c_void,
                            &mut qnw as *mut _ as *mut c_void, &mut knw as *mut _ as *mut c_void, &mut pos as *mut _ as *mut c_void,
                            &mut qo as *mut _ as *mut c_void, &mut go as *mut _ as *mut c_void,
                            &mut kc as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void,
                            &mut nt as *mut _ as *mut c_void, &mut hq as *mut _ as *mut c_void,
                            &mut qst as *mut _ as *mut c_void,
                            &mut iks as *mut _ as *mut c_void, &mut ivs as *mut _ as *mut c_void,
                            &mut th as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                        ];
                        unsafe { k.qsa_prep_qk_rope_fp8_write.launch((m as u32, (QSA_HQ_LOCAL + 1) as u32, 1), (256, 1, 1), 1056, s, &mut params)?; }
                    }
                    // Unconditionally populate QSA compressed K cache & rollback-safe raw K ring!
                    k.linear_f16_k2048_m8_packed(s, sc.blk_in.ptr, qw.idx_qk_packed.ptr, sc.qsa_idx_qk.ptr, 0, m, 640)?;
                    {
                        let mut iq_in = sc.qsa_idx_qk.ptr; let mut ik_in = sc.qsa_idx_qk.ptr + 512 * 2;
                        let mut qnw = qw.idx_q_norm_w.ptr; let mut knw = qw.idx_k_norm_w.ptr;
                        let mut pos = sc.positions.ptr; let mut rkc = sc.qsa_raw_k_rings[qsa_idx].ptr;
                        let mut ckc = sc.qsa_comp_k_caches[qsa_idx].ptr; let mut q2s = sc.q_to_seq.ptr;
                        let mut csm = sc.comp_slot_map.ptr; let mut iqo = sc.qsa_iq.ptr;
                        let mut nt = m; let mut th = ROPE_THETA; let mut e = eps; let mut qks = 640i32;
                        let mut params = [
                            &mut iq_in as *mut _ as *mut c_void, &mut ik_in as *mut _ as *mut c_void,
                            &mut qnw as *mut _ as *mut c_void, &mut knw as *mut _ as *mut c_void,
                            &mut pos as *mut _ as *mut c_void, &mut rkc as *mut _ as *mut c_void,
                            &mut ckc as *mut _ as *mut c_void, &mut q2s as *mut _ as *mut c_void,
                            &mut csm as *mut _ as *mut c_void, &mut iqo as *mut _ as *mut c_void,
                            &mut nt as *mut _ as *mut c_void, &mut th as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                            &mut qks as *mut _ as *mut c_void,
                        ];
                        unsafe { k.qsa_indexer_prep_f16.launch((m as u32, 5, 1), (128, 1, 1), 528, s, &mut params)?; }
                        let mut rksnap: CUdeviceptr = if save_snaps { sc.qsa_raw_k_snaps[qsa_idx].ptr } else { 0 };
                        let mut sslots = seq_slots_ptr;
                        let mut tps = t_per_seq;
                        let mut upd = if save_snaps { 0i32 } else { 1i32 };
                        let mut rp = [
                            &mut ik_in as *mut _ as *mut c_void, &mut pos as *mut _ as *mut c_void,
                            &mut rkc as *mut _ as *mut c_void, &mut rksnap as *mut _ as *mut c_void,
                            &mut q2s as *mut _ as *mut c_void, &mut sslots as *mut _ as *mut c_void,
                            &mut nt as *mut _ as *mut c_void, &mut qks as *mut _ as *mut c_void,
                            &mut tps as *mut _ as *mut c_void, &mut upd as *mut _ as *mut c_void,
                        ];
                        unsafe { k.qsa_update_raw_k_ring_f16.launch((num_seqs as u32, 1, 1), (128, 1, 1), 0, s, &mut rp)?; }
                    }
                    if use_sparse {
                        let num_splits: i32 = if m <= 2 { 32 } else { 16 };
                        {
                            let mut iq = sc.qsa_iq.ptr; let mut ckc = sc.qsa_comp_k_caches[qsa_idx].ptr;
                            let mut bt = sc.qsa_block_table.ptr; let mut q2s = sc.q_to_seq.ptr;
                            let mut qng = sc.qsa_num_groups.ptr; let mut sco = sc.qsa_scores.ptr;
                            let mut nq = m; let mut cbs = (QSA_BLOCK_SIZE / 4) as i32; let mut mb = 32i32; let mut mg = 32768i32;
                            let mut params = [
                                &mut iq as *mut _ as *mut c_void, &mut ckc as *mut _ as *mut c_void,
                                &mut bt as *mut _ as *mut c_void, &mut q2s as *mut _ as *mut c_void,
                                &mut qng as *mut _ as *mut c_void, &mut sco as *mut _ as *mut c_void,
                                &mut nq as *mut _ as *mut c_void, &mut cbs as *mut _ as *mut c_void,
                                &mut mb as *mut _ as *mut c_void, &mut mg as *mut _ as *mut c_void,
                            ];
                            unsafe { k.qsa_indexer_score_m8_f16.launch((160, 1, 1), (128, 1, 1), 8192, s, &mut params)?; }
                        }
                        {
                            let mut sco = sc.qsa_scores.ptr; let mut qp = sc.positions.ptr;
                            let mut qng = sc.qsa_num_groups.ptr; let mut oi = sc.qsa_topk.ptr;
                            let mut nq = m; let mut mg = 32768i32; let mut bg = 512i32; let mut ow = 2051i32;
                            let mut params = [
                                &mut sco as *mut _ as *mut c_void, &mut qp as *mut _ as *mut c_void,
                                &mut qng as *mut _ as *mut c_void, &mut oi as *mut _ as *mut c_void,
                                &mut nq as *mut _ as *mut c_void, &mut mg as *mut _ as *mut c_void,
                                &mut bg as *mut _ as *mut c_void, &mut ow as *mut _ as *mut c_void,
                            ];
                            unsafe { k.qsa_topk_groups_expand_v2_i32.launch((m as u32, 1, 1), (256, 1, 1), 1120, s, &mut params)?; }
                        }
                        {
                            let mut qo = sc.qsa_q.ptr;
                            let mut kc = sc.qsa_k_caches[qsa_idx].ptr; let mut vc = sc.qsa_v_caches[qsa_idx].ptr;
                            let mut bt = sc.qsa_block_table.ptr; let mut tk = sc.qsa_topk.ptr;
                            let mut q2s = sc.q_to_seq.ptr; let mut qp = sc.positions.ptr;
                            let mut po = sc.qsa_split_o.ptr; let mut pml = sc.qsa_split_ml.ptr;
                            let mut nq = m; let mut hq = QSA_HQ_LOCAL as i32;
                            let mut bs = QSA_BLOCK_SIZE as i32; let mut mb = 32i32; let mut tw = 2051i32;
                            let mut ns = num_splits; let mut ks = qw.k_scale; let mut asc = 1.0f32 / 16.0f32;
                            let mut params = [
                                &mut qo as *mut _ as *mut c_void,
                                &mut kc as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void,
                                &mut bt as *mut _ as *mut c_void, &mut tk as *mut _ as *mut c_void,
                                &mut q2s as *mut _ as *mut c_void, &mut qp as *mut _ as *mut c_void,
                                &mut po as *mut _ as *mut c_void, &mut pml as *mut _ as *mut c_void,
                                &mut nq as *mut _ as *mut c_void, &mut hq as *mut _ as *mut c_void,
                                &mut bs as *mut _ as *mut c_void, &mut mb as *mut _ as *mut c_void,
                                &mut tw as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
                                &mut ks as *mut _ as *mut c_void, &mut asc as *mut _ as *mut c_void,
                            ];
                            unsafe { k.qsa_fp8_sparse_attn_splitkv_hmma_f16.launch((num_splits as u32, m as u32, 1), (256, 1, 1), 29568, s, &mut params)?; }
                        }
                        {
                            let mut po = sc.qsa_split_o.ptr; let mut pml = sc.qsa_split_ml.ptr;
                            let mut go = sc.qsa_gate.ptr; let mut qpos_null: CUdeviceptr = 0; let mut ao = sc.qsa_ao.ptr;
                            let mut nq = m; let mut hq = QSA_HQ_LOCAL as i32;
                            let mut ns = num_splits; let mut vs = qw.v_scale;
                            let mut params = [
                                &mut po as *mut _ as *mut c_void, &mut pml as *mut _ as *mut c_void,
                                &mut go as *mut _ as *mut c_void, &mut qpos_null as *mut _ as *mut c_void, &mut ao as *mut _ as *mut c_void,
                                &mut nq as *mut _ as *mut c_void, &mut hq as *mut _ as *mut c_void,
                                &mut ns as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
                            ];
                            unsafe { k.qsa_fp8_flash_decode_reduce_f16.launch((m as u32, QSA_HQ_LOCAL as u32, 1), (256, 1, 1), 0, s, &mut params)?; }
                        }
                    } else {
                        let num_splits: i32 = if m <= 2 { 32 } else { 16 };
                        {
                            let mut qo = sc.qsa_q.ptr; let mut go = sc.qsa_gate.ptr;
                            let mut kc = sc.qsa_k_caches[qsa_idx].ptr; let mut vc = sc.qsa_v_caches[qsa_idx].ptr;
                            let mut bt = sc.qsa_block_table.ptr; let mut q2s = sc.q_to_seq.ptr; let mut pos = sc.positions.ptr;
                            let mut po = sc.qsa_split_o.ptr; let mut pml = sc.qsa_split_ml.ptr; let mut ao = sc.qsa_ao.ptr;
                            let mut nq = m; let mut hq = QSA_HQ_LOCAL as i32;
                            let mut bs = QSA_BLOCK_SIZE as i32; let mut mb = 32i32; let mut ns = num_splits;
                            let mut ks = qw.k_scale; let mut vs = qw.v_scale; let mut asc = 1.0f32 / 16.0f32;
                            let mut params = [
                                &mut qo as *mut _ as *mut c_void, &mut go as *mut _ as *mut c_void,
                                &mut kc as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void,
                                &mut bt as *mut _ as *mut c_void, &mut q2s as *mut _ as *mut c_void, &mut pos as *mut _ as *mut c_void,
                                &mut po as *mut _ as *mut c_void, &mut pml as *mut _ as *mut c_void, &mut ao as *mut _ as *mut c_void,
                                &mut nq as *mut _ as *mut c_void, &mut hq as *mut _ as *mut c_void,
                                &mut bs as *mut _ as *mut c_void, &mut mb as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
                                &mut ks as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void, &mut asc as *mut _ as *mut c_void,
                            ];
                            unsafe { k.qsa_fp8_causal_flash_decode_splitkv_f16.launch((num_splits as u32, m as u32, 1), (256, 1, 1), 29568, s, &mut params)?; }
                        }
                        {
                            let mut po = sc.qsa_split_o.ptr; let mut pml = sc.qsa_split_ml.ptr;
                            let mut go = sc.qsa_gate.ptr; let mut pos = sc.positions.ptr; let mut ao = sc.qsa_ao.ptr;
                            let mut nq = m; let mut hq = QSA_HQ_LOCAL as i32;
                            let mut ns = num_splits; let mut vs = qw.v_scale;
                            let mut params = [
                                &mut po as *mut _ as *mut c_void, &mut pml as *mut _ as *mut c_void,
                                &mut go as *mut _ as *mut c_void, &mut pos as *mut _ as *mut c_void, &mut ao as *mut _ as *mut c_void,
                                &mut nq as *mut _ as *mut c_void, &mut hq as *mut _ as *mut c_void,
                                &mut ns as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
                            ];
                            unsafe { k.qsa_fp8_flash_decode_reduce_f16.launch((m as u32, QSA_HQ_LOCAL as u32, 1), (256, 1, 1), 0, s, &mut params)?; }
                        }
                    }
                    k.linear_f16_k2048_m8_packed(s, sc.qsa_ao.ptr, qw.o_proj_packed.ptr, sc.blk_out.ptr, attn_peer_dst, m, H_DIM as i32)?;
                    qsa_idx += 1;
                }
            }
            k.p2p_signal(s, self.peer_flag_ptr, seq)?;
            has_pending = true;
            if l == 0 {
                dump_stat("L0_gdn_qkv_c", &sc.gdn_qkv_c, (m as usize) * GDN_QKV_LOCAL, self.rank, s)?;
                dump_stat("L0_gdn_out_local", &sc.blk_out, (m as usize) * H_DIM, self.rank, s)?;
            } else if l == 3 {
                dump_stat("L3_qsa_out_local", &sc.blk_out, (m as usize) * H_DIM, self.rank, s)?;
            }

            // mlp_hc: combine pending attn + norm -> down_silu_inj -> up_mix
            Self::run_hc(k, s, &lw.mlp_hc, sc, sc.peer_recv_blk.ptr + Self::blk_slot_off(seq) as u64, seq, has_pending, m, eps)?;
            if l == 0 {
                dump_stat("L0_h_after_attn", &sc.h_buf, (m as usize) * HC_DIM, self.rank, s)?;
                dump_stat("L0_mlp_xn", &sc.xn_buf, (m as usize) * HC_DIM, self.rank, s)?;
            }

            // MoE NVFP4 + Shared Expert + Fused P2P Push!
            seq = seq.wrapping_add(1);
            let moe_peer_dst = self.peer_recv_blk_ptr + Self::blk_slot_off(seq) as u64;
            let mw = &lw.moe;
            {
                let mut x = sc.blk_in.ptr; let mut rw = mw.router_sh_gu_w.ptr;
                let mut lg = sc.moe_logits.ptr; let mut si = sc.moe_sh_inter.ptr;
                let mut ss = sc.moe_sh_sig.ptr; let mut mm = m;
                let mut params = [
                    &mut x as *mut _ as *mut c_void, &mut rw as *mut _ as *mut c_void,
                    &mut lg as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void,
                    &mut ss as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                ];
                unsafe { k.moe_router_shared_gu_v2_m8.launch((256, 1, 1), (128, 1, 1), 384, s, &mut params)?; }
            }
            {
                let mut lg = sc.moe_logits.ptr; let mut ti = sc.moe_topk_ids.ptr; let mut tw = sc.moe_topk_w.ptr;
                let mut ae = sc.moe_act_e.ptr; let mut ac = sc.moe_act_c.ptr;
                let mut asl = sc.moe_act_s.ptr; let mut na = sc.moe_n_act.ptr; let mut mm = m;
                let mut params = [
                    &mut lg as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
                    &mut ae as *mut _ as *mut c_void, &mut ac as *mut _ as *mut c_void,
                    &mut asl as *mut _ as *mut c_void, &mut na as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                ];
                unsafe { k.moe_softmax_topk8_plan_fast_m8.launch((1, 1, 1), (256, 1, 1), 1024, s, &mut params)?; }
            }
            {
                let mut x = sc.blk_in.ptr; let mut gc = mw.gate_codes.ptr; let mut gs = mw.gate_scales.ptr;
                let mut uc = mw.up_codes.ptr; let mut us = mw.up_scales.ptr;
                let mut ae = sc.moe_act_e.ptr; let mut ac = sc.moe_act_c.ptr; let mut asl = sc.moe_act_s.ptr;
                let mut na = sc.moe_n_act.ptr; let mut io = sc.moe_inter.ptr; let mut il = I_LOCAL as i32;
                let mut params = [
                    &mut x as *mut _ as *mut c_void, &mut gc as *mut _ as *mut c_void, &mut gs as *mut _ as *mut c_void,
                    &mut uc as *mut _ as *mut c_void, &mut us as *mut _ as *mut c_void,
                    &mut ae as *mut _ as *mut c_void, &mut ac as *mut _ as *mut c_void, &mut asl as *mut _ as *mut c_void,
                    &mut na as *mut _ as *mut c_void, &mut io as *mut _ as *mut c_void, &mut il as *mut _ as *mut c_void,
                ];
                unsafe { k.moe_nvfp4_w13_swiglu_v3_m8.launch(((I_LOCAL / 16) as u32, (m * 8) as u32, 1), (128, 1, 1), 2048, s, &mut params)?; }
            }
            {
                let mut ii = sc.moe_inter.ptr; let mut dc = mw.down_codes.ptr; let mut ds = mw.down_scales.ptr;
                let mut ae = sc.moe_act_e.ptr; let mut ac = sc.moe_act_c.ptr; let mut asl = sc.moe_act_s.ptr;
                let mut na = sc.moe_n_act.ptr; let mut tw = sc.moe_topk_w.ptr;
                let mut si = sc.moe_sh_inter.ptr; let mut wd = mw.sh_down_packed.ptr; let mut ss = sc.moe_sh_sig.ptr;
                let mut gy = sc.moe_w2_gy.ptr; let mut gsh = sc.moe_w2_gsh.ptr; let mut gd = sc.moe_w2_gdone.ptr;
                let mut lo = sc.blk_out.ptr; let mut po = moe_peer_dst;
                let mut mm = m; let mut hd = H_DIM as i32; let mut il = I_LOCAL as i32;
                let mut n_rc: i32 = 4;
                let mut params = [
                    &mut ii as *mut _ as *mut c_void, &mut dc as *mut _ as *mut c_void, &mut ds as *mut _ as *mut c_void,
                    &mut ae as *mut _ as *mut c_void, &mut ac as *mut _ as *mut c_void, &mut asl as *mut _ as *mut c_void,
                    &mut na as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
                    &mut si as *mut _ as *mut c_void, &mut wd as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void,
                    &mut gy as *mut _ as *mut c_void, &mut gsh as *mut _ as *mut c_void, &mut gd as *mut _ as *mut c_void,
                    &mut lo as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void, &mut hd as *mut _ as *mut c_void, &mut il as *mut _ as *mut c_void,
                    &mut n_rc as *mut _ as *mut c_void,
                ];
                unsafe { k.moe_nvfp4_w2_shared_grouped_p2p_m8.launch(((H_DIM / 16) as u32, (1 + n_rc) as u32, 1), (128, 1, 1), 5120, s, &mut params)?; }
            }
            k.p2p_signal(s, self.peer_flag_ptr, seq)?;
            has_pending = true;
            if l == 0 {
                dump_stat("L0_moe_out_tok0_loc", &sc.blk_out, H_DIM, self.rank, s)?;
            } else if l == 3 || l == 7 || l == 11 || l == 19 || l == 27 || l == 35 {
                let lbl = format!("L{l}_moe_out_loc");
                dump_stat(&lbl, &sc.blk_out, H_DIM, self.rank, s)?;
            }
        }

        // 3. Final hyper_connection_mixer
        Self::run_hc(k, s, &w.final_hc, sc, sc.peer_recv_blk.ptr + Self::blk_slot_off(seq) as u64, seq, has_pending, m, eps)?;
        dump_stat("L39_final_h", &sc.blk_in, (m as usize) * H_DIM, self.rank, s)?;

        // 4. Persistent TP=2 LM Head (exact FP16 logits for sampling/logprobs, or fast argmax!)
        if compute_logits {
            k.linear_f16_m16(s, sc.blk_in.ptr, w.lm_head_w.ptr, sc.lm_logits_f16.ptr, 0, m, VOCAB_LOCAL as i32, H_DIM as i32, sc.splitk_f32.ptr, 1)?;
            // 16-CTA parallel GPU-side TP=2 max + sumexp + candidate filter (~0.08 ms, <4 KB pinned DMA!)
            {
                let mut lg = sc.lm_logits_f16.ptr; let mut bmx = sc.lm_blk_vals.ptr;
                let mut mm = m; let mut vl = VOCAB_LOCAL as i32;
                let mut params = [
                    &mut lg as *mut _ as *mut c_void, &mut bmx as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void, &mut vl as *mut _ as *mut c_void,
                ];
                unsafe { k.lm_logits_row_max_f16.launch((m as u32, 16, 1), (256, 1, 1), 32, s, &mut params)?; }
            }
            {
                let mut bmx = sc.lm_blk_vals.ptr; let mut lmx = sc.lm_loc_val.ptr;
                let mut ose = sc.lm_loc_sumexp.ptr; let mut cnt = sc.lm_cand_counts.ptr;
                let mut mm = m;
                let mut params = [
                    &mut bmx as *mut _ as *mut c_void, &mut lmx as *mut _ as *mut c_void,
                    &mut ose as *mut _ as *mut c_void, &mut cnt as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void,
                ];
                unsafe { k.lm_logits_reduce_max_zero_f32.launch((m as u32, 1, 1), (32, 1, 1), 0, s, &mut params)?; }
            }
            let d = catrt_cuda::driver()?;
            unsafe {
                catrt_cuda::check((d.cuMemcpyDtoDAsync_v2)(self.peer_arg_val_ptr, sc.lm_loc_val.ptr, (m as usize) * 4, s.raw), "push logit max")?;
            }
            seq = seq.wrapping_add(1);
            k.p2p_signal(s, self.peer_flag_ptr, seq)?;
            {
                let mut lg = sc.lm_logits_f16.ptr;
                let mut lmx = sc.lm_loc_val.ptr;
                let mut pmx = sc.peer_arg_val.ptr;
                let mut pf = sc.peer_flag.ptr;
                let mut es = seq;
                let mut rit = sc.lm_row_inv_temp.ptr;
                let mut rd = sc.lm_row_delta.ptr;
                let mut ogm = sc.lm_gmax.ptr;
                let mut ose = sc.lm_loc_sumexp.ptr;
                let mut cnt = sc.lm_cand_counts.ptr;
                let mut cids = sc.lm_cand_ids.ptr;
                let mut cvals = sc.lm_cand_vals.ptr;
                let mut vs = w.vocab_start as i32;
                let mut vl = VOCAB_LOCAL as i32;
                let mut mc = LM_FILTER_MAX_CANDS as i32;
                let mut params = [
                    &mut lg as *mut _ as *mut c_void, &mut lmx as *mut _ as *mut c_void,
                    &mut pmx as *mut _ as *mut c_void, &mut pf as *mut _ as *mut c_void,
                    &mut es as *mut _ as *mut c_void, &mut rit as *mut _ as *mut c_void,
                    &mut rd as *mut _ as *mut c_void, &mut ogm as *mut _ as *mut c_void,
                    &mut ose as *mut _ as *mut c_void, &mut cnt as *mut _ as *mut c_void,
                    &mut cids as *mut _ as *mut c_void, &mut cvals as *mut _ as *mut c_void,
                    &mut vs as *mut _ as *mut c_void, &mut vl as *mut _ as *mut c_void,
                    &mut mc as *mut _ as *mut c_void,
                ];
                unsafe { k.lm_logits_filter_sumexp_p2p_f16.launch((m as u32, 16, 1), (256, 1, 1), 32, s, &mut params)?; }
            }
        } else {
            {
                let mut x = sc.blk_in.ptr; let mut lmw = w.lm_head_w.ptr;
                let mut bv = sc.lm_blk_vals.ptr; let mut bi = sc.lm_blk_ids.ptr;
                let mut mm = m; let mut vl = VOCAB_LOCAL as i32; let mut vo = w.vocab_start as i32;
                let mut params = [
                    &mut x as *mut _ as *mut c_void, &mut lmw as *mut _ as *mut c_void,
                    &mut bv as *mut _ as *mut c_void, &mut bi as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void, &mut vl as *mut _ as *mut c_void, &mut vo as *mut _ as *mut c_void,
                ];
                unsafe { k.lm_head_block_argmax_m8_f16.launch((LM_HEAD_BLOCKS as u32, 1, 1), (128, 1, 1), 256, s, &mut params)?; }
            }
            {
                let mut bv = sc.lm_blk_vals.ptr; let mut bi = sc.lm_blk_ids.ptr;
                let mut ov = sc.lm_loc_val.ptr; let mut oi = sc.lm_loc_id.ptr;
                let mut nb = LM_HEAD_BLOCKS as i32;
                let mut params = [
                    &mut bv as *mut _ as *mut c_void, &mut bi as *mut _ as *mut c_void,
                    &mut ov as *mut _ as *mut c_void, &mut oi as *mut _ as *mut c_void,
                    &mut nb as *mut _ as *mut c_void,
                ];
                unsafe { k.lm_head_reduce_argmax_f32.launch((m as u32, 1, 1), (128, 1, 1), 64, s, &mut params)?; }
            }
            let d = catrt_cuda::driver()?;
            unsafe {
                catrt_cuda::check((d.cuMemcpyDtoDAsync_v2)(self.peer_arg_val_ptr, sc.lm_loc_val.ptr, (m as usize) * 4, s.raw), "push arg val")?;
                catrt_cuda::check((d.cuMemcpyDtoDAsync_v2)(self.peer_arg_id_ptr, sc.lm_loc_id.ptr, (m as usize) * 4, s.raw), "push arg id")?;
            }
            seq = seq.wrapping_add(1);
            k.p2p_signal(s, self.peer_flag_ptr, seq)?;
            {
                let mut lv = sc.lm_loc_val.ptr; let mut li = sc.lm_loc_id.ptr;
                let mut pv = sc.peer_arg_val.ptr; let mut pi = sc.peer_arg_id.ptr;
                let mut oi = sc.out_tok_ids.ptr; let mut pf = sc.peer_flag.ptr;
                let mut es = seq; let mut mm = m;
                let mut params = [
                    &mut lv as *mut _ as *mut c_void, &mut li as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void, &mut pi as *mut _ as *mut c_void,
                    &mut oi as *mut _ as *mut c_void, &mut pf as *mut _ as *mut c_void,
                    &mut es as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                ];
                unsafe { k.tp2_merge_argmax_i32.launch((1, 1, 1), (32, 1, 1), 0, s, &mut params)?; }
            }
        }

        self.seq_counter = seq;
        Ok(())
    }



    /// Chunked prefill forward pass for `m = 1..=512` (uses HMMA.884 128x128 GEMMs,
    /// Flash FP8 causal QSA <= 4096, sparse indexer QSA > 4096, and 4-token batched NVFP4 MoE).
    pub fn enqueue_forward_prefill(
        &mut self,
        ple_uva_ptr: CUdeviceptr,
        m: i32,
        max_kv_pos: i32,
        compute_last_logits: bool,
    ) -> Result<(), String> {
        self.enqueue_forward_prefill_ev(ple_uva_ptr, m, max_kv_pos, compute_last_logits, None)
    }

    pub fn enqueue_forward_prefill_ev(
        &mut self,
        ple_uva_ptr: CUdeviceptr,
        m: i32,
        max_kv_pos: i32,
        compute_last_logits: bool,
        ev: Option<&mut Vec<(usize, CudaEvent, CudaEvent)>>,
    ) -> Result<(), String> {
        self.enqueue_forward_prefill_slot_ev(ple_uva_ptr, 0, m, max_kv_pos, compute_last_logits, false, false, ev)
    }

    pub fn enqueue_forward_prefill_slot_ev(
        &mut self,
        ple_uva_ptr: CUdeviceptr,
        seq_slot: usize,
        m: i32,
        max_kv_pos: i32,
        compute_last_logits: bool,
        compute_last_logits_f16: bool,
        capture_aux: bool,
        mut ev: Option<&mut Vec<(usize, CudaEvent, CudaEvent)>>,
    ) -> Result<(), String> {
        assert!(m >= 1 && m <= MAX_BATCH_TOKENS as i32);
        let ev_s = |ev: &Option<&mut Vec<(usize, CudaEvent, CudaEvent)>>, st: &CudaStream| -> Result<Option<CudaEvent>, String> {
            if ev.is_some() { let e = CudaEvent::new(true)?; e.record(st)?; Ok(Some(e)) } else { Ok(None) }
        };
        let ev_e = |ev: &mut Option<&mut Vec<(usize, CudaEvent, CudaEvent)>>, b: usize, es: Option<CudaEvent>, st: &CudaStream| -> Result<(), String> {
            if let (Some(v), Some(es)) = (ev.as_deref_mut(), es) {
                let ee = CudaEvent::new(true)?; ee.record(st)?; v.push((b, es, ee));
            }
            Ok(())
        };
        let k = &self.kernels;
        let s = &self.stream;
        let p2p_s = &self.p2p_stream;
        let p2p_ev = &self.p2p_ev;
        let p2p_done_ev = &self.p2p_done_ev;
        let w = &self.weights;
        let sc = &self.scratch;
        let eps = EPS;
        let mut seq = self.seq_counter;
        let mut blk_slot = seq;
        let mut has_pending = false;
        let mut pending_slices: usize = 0;
        let mut pending_slice_sizes: [usize; 4] = [0; 4];
        let mut pending_base_seq: u32 = 0;
        let mut pending_blk_slot: u32 = 0;
        let mut p2p_inflight = false;

        // 1. Sharded Embedding + 4x-smaller [M, 2048] TP=2 P2P AllReduce + Broadcast to 4 HC streams!
        let _t_emb = ev_s(&ev, s)?;
        seq = seq.wrapping_add(1);
        blk_slot = blk_slot.wrapping_add(1);
        let emb_blk_off = Self::blk_slot_off(blk_slot);
        let emb_peer_dst = self.peer_recv_blk_ptr + emb_blk_off as u64;
        {
            let mut et = w.embed_w.ptr; let mut ti = sc.tok_ids.ptr;
            let mut lout = sc.blk_out.ptr; let mut pout = if m > 16 { 0u64 } else { emb_peer_dst };
            let mut mm = m; let mut vs = w.vocab_start as i32; let mut vl = VOCAB_LOCAL as i32;
            let mut params = [
                &mut et as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void,
                &mut lout as *mut _ as *mut c_void, &mut pout as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void, &mut vl as *mut _ as *mut c_void,
            ];
            unsafe { k.hc_embed_local_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
        }
        if m > 16 {
            DeviceBuf::copy_dtod_async(emb_peer_dst, sc.blk_out.ptr, (m as usize) * H_DIM * 2, s)?;
        }
        k.p2p_signal(s, self.peer_flag_ptr, seq)?;
        {
            let mut lin = sc.blk_out.ptr; let mut pin = sc.peer_recv_blk.ptr + emb_blk_off as u64;
            let mut hout = sc.h_buf.ptr; let mut pf = sc.peer_flag.ptr; let mut es = seq; let mut mm = m;
            let mut params = [
                &mut lin as *mut _ as *mut c_void, &mut pin as *mut _ as *mut c_void,
                &mut hout as *mut _ as *mut c_void, &mut pf as *mut _ as *mut c_void,
                &mut es as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
            ];
            unsafe { k.hc_embed_add_broadcast_p2p_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
        }

        ev_e(&mut ev, 0, _t_emb, s)?;
        let run_hc_pre_slice = |hc: &HcWeights, peer_blk_base: CUdeviceptr, r_off: usize, rm: i32, seq_w: u32, has_pending: bool, ev: &mut Option<&mut Vec<(usize, CudaEvent, CudaEvent)>>| -> Result<(), String> {
            let _t_hc = ev_s(ev, s)?;
            let h_off_b = (r_off * HC_DIM * 2) as u64;
            let blk_off_b = (r_off * H_DIM * 2) as u64;
            let dn_off_b = (r_off * 256 * 2) as u64;
            let inj_off_b = (r_off * 4 * 2) as u64;
            let ip_off_b = (r_off * 16 * 4) as u64;
            let (w_inj_ptr, inj_part_ptr, io_ptr) = if hc.has_inj {
                (hc.down_inj_w.ptr + (256 * HC_DIM * 2) as u64, sc.inj_part_f32.ptr + ip_off_b, sc.inj_buf.ptr + inj_off_b)
            } else {
                (0u64, 0u64, 0u64)
            };
            if has_pending {
                let mut hio = sc.h_buf.ptr + h_off_b; let mut xn = sc.xn_buf.ptr + h_off_b;
                let mut lb = sc.blk_out.ptr + blk_off_b; let mut pb = peer_blk_base + blk_off_b;
                let mut inj = sc.inj_buf.ptr + inj_off_b; let mut nw = hc.norm_w.ptr;
                let mut wi = w_inj_ptr; let mut ip = inj_part_ptr;
                let mut pf = sc.peer_flag.ptr; let mut es = seq_w; let mut mm = rm; let mut e = eps;
                let mut params = [
                    &mut hio as *mut _ as *mut c_void, &mut xn as *mut _ as *mut c_void,
                    &mut lb as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void,
                    &mut inj as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                    &mut wi as *mut _ as *mut c_void, &mut ip as *mut _ as *mut c_void,
                    &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                ];
                unsafe { k.hc_combine_rms_norm_inj_p2p_f16.launch((rm as u32, 4, 1), (256, 1, 1), 128, s, &mut params)?; }
            } else {
                let mut x = sc.h_buf.ptr + h_off_b; let mut nw = hc.norm_w.ptr; let mut out = sc.xn_buf.ptr + h_off_b;
                let mut wi = w_inj_ptr; let mut ip = inj_part_ptr;
                let mut mm = rm; let mut e = eps;
                let mut params = [
                    &mut x as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void, &mut wi as *mut _ as *mut c_void,
                    &mut ip as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                    &mut e as *mut _ as *mut c_void,
                ];
                unsafe { k.hc_rms_norm_inj_f16.launch((rm as u32, 4, 1), (256, 1, 1), 128, s, &mut params)?; }
            }
            {
                let hc_ks = if rm <= 16 { 8 } else if rm <= 128 { 16 } else if rm <= 256 { 8 } else if rm <= 768 { 4 } else { 2 };
                {
                    let mut a = sc.xn_buf.ptr + h_off_b; let mut b = hc.down_inj_w.ptr; let mut p = sc.gemm_splitk_buf.ptr;
                    let mut mm = rm; let mut n256 = 256i32; let mut kk = HC_DIM as i32; let mut ks = hc_ks;
                    let mut params = [
                        &mut a as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void, &mut p as *mut _ as *mut c_void,
                        &mut mm as *mut _ as *mut c_void, &mut n256 as *mut _ as *mut c_void,
                        &mut kk as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
                    ];
                    if rm <= 16 {
                        unsafe { k.gemm_fp16_hmma_m16_splitk.launch((8, hc_ks as u32, 1), (128, 1, 1), 13824, s, &mut params)?; }
                    } else {
                        let gy = ((rm + 63) / 64) as u32;
                        unsafe { k.gemm_fp16_hmma_64x64_splitk_v2.launch((4, gy, hc_ks as u32), (128, 1, 1), 16384, s, &mut params)?; }
                    }
                }
                {
                    let mut sp = sc.gemm_splitk_buf.ptr; let mut dn = sc.hc_down.ptr + dn_off_b;
                    let mut ip = inj_part_ptr; let mut io = io_ptr; let mut mm = rm; let mut ks = hc_ks;
                    let mut params = [
                        &mut sp as *mut _ as *mut c_void, &mut dn as *mut _ as *mut c_void,
                        &mut ip as *mut _ as *mut c_void, &mut io as *mut _ as *mut c_void,
                        &mut mm as *mut _ as *mut c_void, &mut ks as *mut _ as *mut c_void,
                    ];
                    unsafe { k.hc_down_reduce_silu_inj_part_f16.launch((rm as u32, 1, 1), (288, 1, 1), 0, s, &mut params)?; }
                }
            }
            {
                let mut dn = sc.hc_down.ptr + dn_off_b; let mut uw = hc.up_w.ptr;
                let mut xn = sc.xn_buf.ptr + h_off_b; let mut bo = sc.blk_in.ptr + blk_off_b; let mut mm = rm;
                let mut params = [
                    &mut dn as *mut _ as *mut c_void, &mut uw as *mut _ as *mut c_void,
                    &mut xn as *mut _ as *mut c_void, &mut bo as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void,
                ];
                if rm <= 128 {
                    unsafe { k.hc_up_mix_hmma_32x32_v2.launch((((rm + 31) / 32) as u32, 64, 1), (128, 1, 1), 20480, s, &mut params)?; }
                } else {
                    unsafe { k.hc_up_mix_hmma_64x64_v2.launch((((rm + 63) / 64) as u32, 32, 1), (128, 1, 1), 40960, s, &mut params)?; }
                }
            }
            ev_e(ev, 1, _t_hc, s)?;
            Ok(())
        };

        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        let m_u = m as usize;
        let fuse_proj_in_p2p = m_u >= 1536;
        let (pipe_slices, pipe_slice_sizes): (usize, [usize; 4]) = if m_u >= 1536 {
            // Asymmetric 4-slice schedule (e.g. M=2048 -> [256, 512, 640, 640]):
            // small slice 0 minimizes initial P2P wait, while consumer overlaps HC + next GEMM
            // on slices 0..1 with slices 1..3 P2P DMA!
            let s0 = 256usize;
            let rem1 = m_u - s0;
            let s1 = (((rem1 / 3) + 63) & !63).min(512).max(64).min(rem1);
            let rem2 = m_u - s0 - s1;
            let s2 = (((rem2 / 2) + 63) & !63).min(rem2);
            let s3 = m_u - s0 - s1 - s2;
            if s3 > 0 { (4, [s0, s1, s2, s3]) } else if s2 > 0 { (3, [s0, s1, s2, 0]) } else { (2, [s0, s1, 0, 0]) }
        } else if m_u >= 1024 {
            // Symmetric 4-slice schedule for mid-M (HC-only overlap, full unfragmented GEMMs!)
            let q = ((m_u / 4) + 63) & !63;
            let s0 = q.min(m_u);
            let s1 = q.min(m_u - s0);
            let s2 = q.min(m_u - s0 - s1);
            let s3 = m_u - s0 - s1 - s2;
            if s3 > 0 { (4, [s0, s1, s2, s3]) } else if s2 > 0 { (3, [s0, s1, s2, 0]) } else { (2, [s0, s1, 0, 0]) }
        } else if m_u >= 256 {
            // Symmetric 2-slice schedule for N=256..1023 (HC-only overlap, zero GEMM fragmentation!)
            let s0 = ((m_u / 2) + 63) & !63;
            (2, [s0, m_u - s0, 0, 0])
        } else {
            (1, [m_u, 0, 0, 0])
        };
        let mut l39_finished_final = false;

        for l in 0..NUM_LAYERS {
            let lw = &w.layers[l];
            let mut attn_hc_done = false;
            if let Some(ple) = &lw.ple {
                let _t_ple = ev_s(&ev, s)?;
                // Hoist h_buf-independent PLE work BEFORE hc_combine so it overlaps 100% with MoE P2P DMA!
                {
                    let mut ii = sc.tok_ids.ptr; let mut nc = sc.ngram_ctx.ptr; let mut qsl = sc.qsl.ptr;
                    let mut mult = ple.multipliers.ptr; let mut vs = ple.vocab_sizes.ptr; let mut off = ple.offsets.ptr;
                    let mut oid = sc.ple_ids.ptr; let mut nt = m; let mut ns = 1i32; let mut eos = EOS_TOKEN_ID;
                    let mut params = [
                        &mut ii as *mut _ as *mut c_void, &mut nc as *mut _ as *mut c_void, &mut qsl as *mut _ as *mut c_void,
                        &mut mult as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void, &mut off as *mut _ as *mut c_void,
                        &mut oid as *mut _ as *mut c_void, &mut nt as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
                        &mut eos as *mut _ as *mut c_void,
                    ];
                    unsafe { k.ple_ngram_hash_i64.launch((((m + 127) / 128) as u32, 1, 1), (128, 1, 1), 0, s, &mut params)?; }
                }
                {
                    let mut uva = ple_uva_ptr; let mut ids = sc.ple_ids.ptr; let mut emb = sc.ple_emb.ptr; let mut nt = m;
                    let mut params = [&mut uva as *mut _ as *mut c_void, &mut ids as *mut _ as *mut c_void, &mut emb as *mut _ as *mut c_void, &mut nt as *mut _ as *mut c_void];
                    unsafe { k.ple_gather_uva_bf16_to_f16.launch((m as u32, 16, 1), (128, 1, 1), 0, s, &mut params)?; }
                }
                k.linear_f16(s, sc.ple_emb.ptr, ple.key_proj_w.ptr, sc.ple_k.ptr, 0, m, HC_DIM as i32, H_DIM as i32)?;
                k.linear_f16(s, sc.ple_emb.ptr, ple.value_proj_w.ptr, sc.ple_v.ptr, 0, m, H_DIM as i32, H_DIM as i32)?;
                if has_pending && pending_slices > 1 {
                    let peer_base = sc.peer_recv_blk.ptr + Self::blk_slot_off(pending_blk_slot) as u64;
                    let mut r_off = 0usize;
                    for c_idx in 0..pending_slices {
                        let rm = pending_slice_sizes[c_idx];
                        let seq_c = pending_base_seq.wrapping_add((c_idx + 1) as u32);
                        let h_off_b = (r_off * HC_DIM * 2) as u64;
                        let blk_off_b = (r_off * H_DIM * 2) as u64;
                        let inj_off_b = (r_off * 4 * 2) as u64;
                        {
                            let mut hio = sc.h_buf.ptr + h_off_b; let mut xn: CUdeviceptr = 0;
                            let mut lb = sc.blk_out.ptr + blk_off_b; let mut pb = peer_base + blk_off_b;
                            let mut inj = sc.inj_buf.ptr + inj_off_b; let mut nw = lw.attn_hc.norm_w.ptr;
                            let mut pf = sc.peer_flag.ptr; let mut es = seq_c; let mut mm = rm as i32; let mut e = eps;
                            let mut params = [
                                &mut hio as *mut _ as *mut c_void, &mut xn as *mut _ as *mut c_void,
                                &mut lb as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void,
                                &mut inj as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                                &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
                                &mut mm as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                            ];
                            unsafe { k.hc_combine_rms_norm_p2p_f16.launch((rm as u32, 4, 1), (256, 1, 1), 0, s, &mut params)?; }
                        }
                        {
                            let mut kp = sc.ple_k.ptr + h_off_b; let mut vp = sc.ple_v.ptr + blk_off_b; let mut hp = sc.h_buf.ptr + h_off_b;
                            let mut nkw = ple.norm_key_w.ptr; let mut nqw = ple.norm_query_w.ptr; let mut ncw = ple.norm_conv_w.ptr;
                            let mut gv = sc.ple_gv.ptr + h_off_b; let mut ci = sc.ple_ci.ptr + h_off_b; let mut mm = rm as i32; let mut e = eps;
                            let mut params = [
                                &mut kp as *mut _ as *mut c_void, &mut vp as *mut _ as *mut c_void, &mut hp as *mut _ as *mut c_void,
                                &mut nkw as *mut _ as *mut c_void, &mut nqw as *mut _ as *mut c_void, &mut ncw as *mut _ as *mut c_void,
                                &mut gv as *mut _ as *mut c_void, &mut ci as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                            ];
                            unsafe { k.ple_gate_norm_f16.launch((rm as u32, 4, 1), (256, 1, 1), 128, s, &mut params)?; }
                        }
                        {
                            let mut ci = sc.ple_ci.ptr; let mut gv = sc.ple_gv.ptr; let mut cw = ple.conv1d_w.ptr;
                            let mut cs = sc.ple_conv_state.ptr + (seq_slot * HC_DIM * 9 * 2) as u64;
                            let mut hio = sc.h_buf.ptr; let mut tl = rm as i32; let mut ro = r_off as i32;
                            let mut params = [
                                &mut ci as *mut _ as *mut c_void, &mut gv as *mut _ as *mut c_void, &mut cw as *mut _ as *mut c_void,
                                &mut cs as *mut _ as *mut c_void, &mut hio as *mut _ as *mut c_void,
                                &mut tl as *mut _ as *mut c_void, &mut ro as *mut _ as *mut c_void,
                            ];
                            unsafe { k.ple_dilated_conv_add_prefill_f16.launch((rm as u32, 4, 1), (256, 1, 1), 0, s, &mut params)?; }
                        }
                        run_hc_pre_slice(&lw.attn_hc, 0, r_off, rm as i32, 0, false, &mut ev)?;
                        r_off += rm;
                    }
                    {
                        let mut ci = sc.ple_ci.ptr; let mut cs = sc.ple_conv_state.ptr + (seq_slot * HC_DIM * 9 * 2) as u64; let mut tl = m;
                        let mut up = [
                            &mut ci as *mut _ as *mut c_void, &mut cs as *mut _ as *mut c_void, &mut tl as *mut _ as *mut c_void,
                        ];
                        unsafe { k.ple_update_conv_state_f16.launch(((HC_DIM as u32) / 256, 1, 1), (256, 1, 1), 0, s, &mut up)?; }
                    }
                    has_pending = false;
                    pending_slices = 0;
                    attn_hc_done = true;
                } else {
                    if has_pending {
                        let mut hio = sc.h_buf.ptr; let mut xn: CUdeviceptr = 0;
                        let mut lb = sc.blk_out.ptr; let mut pb = sc.peer_recv_blk.ptr + Self::blk_slot_off(pending_blk_slot) as u64;
                        let mut inj = sc.inj_buf.ptr; let mut nw = lw.attn_hc.norm_w.ptr;
                        let mut pf = sc.peer_flag.ptr; let mut es = seq; let mut mm = m; let mut e = eps;
                        let mut params = [
                            &mut hio as *mut _ as *mut c_void, &mut xn as *mut _ as *mut c_void,
                            &mut lb as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void,
                            &mut inj as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                            &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
                            &mut mm as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                        ];
                        unsafe { k.hc_combine_rms_norm_p2p_f16.launch((m as u32, 4, 1), (256, 1, 1), 0, s, &mut params)?; }
                        has_pending = false;
                        pending_slices = 0;
                    }
                    {
                        let mut kp = sc.ple_k.ptr; let mut vp = sc.ple_v.ptr; let mut hp = sc.h_buf.ptr;
                        let mut nkw = ple.norm_key_w.ptr; let mut nqw = ple.norm_query_w.ptr; let mut ncw = ple.norm_conv_w.ptr;
                        let mut gv = sc.ple_gv.ptr; let mut ci = sc.ple_ci.ptr; let mut mm = m; let mut e = eps;
                        let mut params = [
                            &mut kp as *mut _ as *mut c_void, &mut vp as *mut _ as *mut c_void, &mut hp as *mut _ as *mut c_void,
                            &mut nkw as *mut _ as *mut c_void, &mut nqw as *mut _ as *mut c_void, &mut ncw as *mut _ as *mut c_void,
                            &mut gv as *mut _ as *mut c_void, &mut ci as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                        ];
                        unsafe { k.ple_gate_norm_f16.launch((m as u32, 4, 1), (256, 1, 1), 128, s, &mut params)?; }
                    }
                    {
                        let mut ci = sc.ple_ci.ptr; let mut gv = sc.ple_gv.ptr; let mut cw = ple.conv1d_w.ptr;
                        let mut cs = sc.ple_conv_state.ptr + (seq_slot * HC_DIM * 9 * 2) as u64;
                        let mut hio = sc.h_buf.ptr; let mut tl = m; let mut ro = 0i32;
                        let mut params = [
                            &mut ci as *mut _ as *mut c_void, &mut gv as *mut _ as *mut c_void, &mut cw as *mut _ as *mut c_void,
                            &mut cs as *mut _ as *mut c_void, &mut hio as *mut _ as *mut c_void,
                            &mut tl as *mut _ as *mut c_void, &mut ro as *mut _ as *mut c_void,
                        ];
                        unsafe { k.ple_dilated_conv_add_prefill_f16.launch((m as u32, 4, 1), (256, 1, 1), 0, s, &mut params)?; }
                        let mut up = [
                            &mut ci as *mut _ as *mut c_void, &mut cs as *mut _ as *mut c_void, &mut tl as *mut _ as *mut c_void,
                        ];
                        unsafe { k.ple_update_conv_state_f16.launch(((HC_DIM as u32) / 256, 1, 1), (256, 1, 1), 0, s, &mut up)?; }
                    }
                }
                ev_e(&mut ev, 11, _t_ple, s)?;
            }

            let mut attn_proj_done_rows: usize = 0;
            let mut idx_proj_done_rows: usize = 0;
            if !attn_hc_done {
                if has_pending && pending_slices > 1 {
                    let peer_base = sc.peer_recv_blk.ptr + Self::blk_slot_off(pending_blk_slot) as u64;
                    let overlap_slices = pending_slices / 2; // 1 for 2-slice, 2 for 4-slice
                    let mut r_off = 0usize;
                    for c_idx in 0..pending_slices {
                        let rm = pending_slice_sizes[c_idx];
                        let seq_c = pending_base_seq.wrapping_add((c_idx + 1) as u32);
                        run_hc_pre_slice(&lw.attn_hc, peer_base, r_off, rm as i32, seq_c, true, &mut ev)?;
                        if fuse_proj_in_p2p && c_idx < overlap_slices {
                            let in_ptr = sc.blk_in.ptr + (r_off * H_DIM * 2) as u64;
                            match &lw.attn {
                                LayerAttn::Gdn(gw) => {
                                    let _t_gp = ev_s(&ev, s)?;
                                    k.linear_f16(s, in_ptr, gw.in_qkvzab_w.ptr, sc.gdn_qkvzab.ptr + (r_off * 6176 * 2) as u64, 0, rm as i32, 6176, H_DIM as i32)?;
                                    ev_e(&mut ev, 2, _t_gp, s)?;
                                    attn_proj_done_rows = r_off + rm;
                                }
                                LayerAttn::Qsa(qw) => {
                                    let _t_qp = ev_s(&ev, s)?;
                                    k.linear_f16(s, in_ptr, qw.qkv_w.ptr, sc.qsa_qkv.ptr + (r_off * 4608 * 2) as u64, 0, rm as i32, 4608, H_DIM as i32)?;
                                    ev_e(&mut ev, 5, _t_qp, s)?;
                                    let _t_ip = ev_s(&ev, s)?;
                                    k.linear_f16(s, in_ptr, qw.idx_qk_w.ptr, sc.qsa_idx_qk.ptr + (r_off * 640 * 2) as u64, 0, rm as i32, 640, H_DIM as i32)?;
                                    ev_e(&mut ev, 6, _t_ip, s)?;
                                    attn_proj_done_rows = r_off + rm;
                                    idx_proj_done_rows = r_off + rm;
                                }
                            }
                        } else if fuse_proj_in_p2p && c_idx + 1 < pending_slices {
                            if let LayerAttn::Qsa(qw) = &lw.attn {
                                let _t_ip = ev_s(&ev, s)?;
                                k.linear_f16(s, sc.blk_in.ptr + (r_off * H_DIM * 2) as u64, qw.idx_qk_w.ptr, sc.qsa_idx_qk.ptr + (r_off * 640 * 2) as u64, 0, rm as i32, 640, H_DIM as i32)?;
                                ev_e(&mut ev, 6, _t_ip, s)?;
                                idx_proj_done_rows = r_off + rm;
                            }
                        }
                        r_off += rm;
                    }
                } else {
                    let peer_base = sc.peer_recv_blk.ptr + Self::blk_slot_off(pending_blk_slot) as u64;
                    run_hc_pre_slice(&lw.attn_hc, peer_base, 0, m, seq, has_pending, &mut ev)?;
                }
                has_pending = false;
            }
            if capture_aux {
                if let Some(df) = &self.dflash {
                    let tap_opt = match l {
                        20 => Some(0i32), 24 => Some(1i32), 28 => Some(2i32), 32 => Some(3i32), 36 => Some(4i32),
                        _ => None,
                    };
                    if let Some(mut tap_i) = tap_opt {
                        let mut src = sc.blk_in.ptr;
                        let mut dst = df.scratch.aux_prefill_buf.ptr;
                        let mut mm = m;
                        let mut params = [
                            &mut src as *mut _ as *mut c_void, &mut dst as *mut _ as *mut c_void,
                            &mut mm as *mut _ as *mut c_void, &mut tap_i as *mut _ as *mut c_void,
                        ];
                        unsafe { k.copy_aux_tap_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
                    }
                }
            }
            blk_slot = blk_slot.wrapping_add(1);
            let attn_blk_slot = blk_slot;
            let attn_peer_dst = self.peer_recv_blk_ptr + Self::blk_slot_off(attn_blk_slot) as u64;
            let attn_local_src = sc.peer_recv_blk.ptr + Self::blk_slot_off(attn_blk_slot) as u64;
            let mut attn_slices: usize = 1;
            let mut attn_base_seq: u32 = seq;
            match &lw.attn {
                LayerAttn::Gdn(gw) => {
                    if attn_proj_done_rows < m_u {
                        let _t_gp = ev_s(&ev, s)?;
                        k.linear_f16(
                            s,
                            sc.blk_in.ptr + (attn_proj_done_rows * H_DIM * 2) as u64,
                            gw.in_qkvzab_w.ptr,
                            sc.gdn_qkvzab.ptr + (attn_proj_done_rows * 6176 * 2) as u64,
                            0,
                            (m_u - attn_proj_done_rows) as i32,
                            6176,
                            H_DIM as i32,
                        )?;
                        ev_e(&mut ev, 2, _t_gp, s)?;
                    }
                    if m <= 16 {
                        let _t_gc = ev_s(&ev, s)?;
                        {
                            let mut qi = sc.gdn_qkvzab.ptr; let mut cw = gw.conv1d_w.ptr;
                            let mut cs = sc.gdn_conv_states[gdn_idx].ptr + (seq_slot * GDN_QKV_LOCAL * 3 * 2) as u64;
                            let mut snap: CUdeviceptr = 0;
                            let mut qo = sc.gdn_qkv_c.ptr; let mut tl = m; let mut ch = GDN_QKV_LOCAL as i32;
                            let mut ist = 6176i32; let mut upd = 1i32; let mut sslots: CUdeviceptr = 0;
                            let mut params = [
                                &mut qi as *mut _ as *mut c_void, &mut cw as *mut _ as *mut c_void,
                                &mut cs as *mut _ as *mut c_void, &mut snap as *mut _ as *mut c_void,
                                &mut qo as *mut _ as *mut c_void, &mut tl as *mut _ as *mut c_void,
                                &mut ch as *mut _ as *mut c_void, &mut ist as *mut _ as *mut c_void,
                                &mut upd as *mut _ as *mut c_void, &mut sslots as *mut _ as *mut c_void,
                            ];
                            unsafe { k.gdn_conv1d_silu_f16.launch(((GDN_QKV_LOCAL as u32 + 255) / 256, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
                        }
                        ev_e(&mut ev, 3, _t_gc, s)?;
                        let _t_gcore = ev_s(&ev, s)?;
                        {
                            let mut qo = sc.gdn_qkv_c.ptr; let mut z = sc.gdn_qkvzab.ptr + 4096 * 2;
                            let mut a = sc.gdn_qkvzab.ptr + 6144 * 2; let mut b = sc.gdn_qkvzab.ptr + 6160 * 2;
                            let mut al = gw.a_log.ptr; let mut dt = gw.dt_bias.ptr; let mut nw = gw.norm_w.ptr;
                            let mut ssm = sc.gdn_ssm_states[gdn_idx].ptr + (seq_slot * GDN_HV_LOCAL * GDN_D * GDN_D * 4) as u64;
                            let mut snap: CUdeviceptr = 0;
                            let mut out = sc.gdn_y.ptr; let mut tl = m;
                            let mut hk = GDN_HK_LOCAL as i32; let mut hv = GDN_HV_LOCAL as i32;
                            let mut abst = 6176i32; let mut upd = 1i32; let mut e = eps; let mut sslots: CUdeviceptr = 0;
                            let mut params = [
                                &mut qo as *mut _ as *mut c_void, &mut z as *mut _ as *mut c_void,
                                &mut a as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void,
                                &mut al as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void,
                                &mut nw as *mut _ as *mut c_void, &mut ssm as *mut _ as *mut c_void,
                                &mut snap as *mut _ as *mut c_void, &mut out as *mut _ as *mut c_void,
                                &mut tl as *mut _ as *mut c_void, &mut hk as *mut _ as *mut c_void,
                                &mut hv as *mut _ as *mut c_void, &mut abst as *mut _ as *mut c_void,
                                &mut upd as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                                &mut sslots as *mut _ as *mut c_void,
                            ];
                            unsafe { k.gdn_delta_rule_gated_norm_f16.launch(((GDN_HV_LOCAL * 16) as u32, 1, 1), (128, 1, 1), 2048, s, &mut params)?; }
                        }
                        {
                            let mut y = sc.gdn_y.ptr; let mut z = sc.gdn_qkvzab.ptr + 4096 * 2; let mut nw = gw.norm_w.ptr;
                            let mut hv = GDN_HV_LOCAL as i32; let mut zst = 6176i32; let mut e = eps;
                            let mut params = [
                                &mut y as *mut _ as *mut c_void, &mut z as *mut _ as *mut c_void,
                                &mut nw as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void,
                                &mut zst as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                            ];
                            unsafe { k.gdn_rmsnorm_gated_inplace_f16.launch((GDN_HV_LOCAL as u32, m as u32, 1), (128, 1, 1), 32, s, &mut params)?; }
                        }
                        ev_e(&mut ev, 4, _t_gcore, s)?;
                    } else {
                        let _t_gc = ev_s(&ev, s)?;
                        {
                            let mut qi = sc.gdn_qkvzab.ptr; let mut cw = gw.conv1d_w.ptr;
                            let mut cs = sc.gdn_conv_states[gdn_idx].ptr + (seq_slot * GDN_QKV_LOCAL * 3 * 2) as u64;
                            let mut al = gw.a_log.ptr; let mut dt = gw.dt_bias.ptr;
                            let mut qn = sc.gdn_q_norm.ptr; let mut kn = sc.gdn_k_norm.ptr;
                            let mut vb = sc.gdn_v_buf.ptr; let mut gb = sc.gdn_g_buf.ptr; let mut bb = sc.gdn_b_buf.ptr;
                            let mut tl = m; let mut hk = GDN_HK_LOCAL as i32; let mut hv = GDN_HV_LOCAL as i32;
                            let mut ist = 6176i32; let mut ao = 6144i32; let mut bo = 6160i32; let mut e = eps;
                            let mut params = [
                                &mut qi as *mut _ as *mut c_void, &mut cw as *mut _ as *mut c_void,
                                &mut cs as *mut _ as *mut c_void, &mut al as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void,
                                &mut qn as *mut _ as *mut c_void, &mut kn as *mut _ as *mut c_void,
                                &mut vb as *mut _ as *mut c_void, &mut gb as *mut _ as *mut c_void, &mut bb as *mut _ as *mut c_void,
                                &mut tl as *mut _ as *mut c_void, &mut hk as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void,
                                &mut ist as *mut _ as *mut c_void, &mut ao as *mut _ as *mut c_void, &mut bo as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                            ];
                            unsafe { k.gdn_chunk_prep_qkv_gate_v2_f16.launch((((m + 31) / 32) as u32, (2 * GDN_HK_LOCAL + GDN_HV_LOCAL) as u32, 1), (128, 1, 1), 0, s, &mut params)?; }
                        }
                        {
                            let mut qi = sc.gdn_qkvzab.ptr; let mut cs = sc.gdn_conv_states[gdn_idx].ptr + (seq_slot * GDN_QKV_LOCAL * 3 * 2) as u64;
                            let mut tl = m; let mut ch = GDN_QKV_LOCAL as i32; let mut ist = 6176i32;
                            let mut params = [
                                &mut qi as *mut _ as *mut c_void, &mut cs as *mut _ as *mut c_void,
                                &mut tl as *mut _ as *mut c_void, &mut ch as *mut _ as *mut c_void, &mut ist as *mut _ as *mut c_void,
                            ];
                            unsafe { k.gdn_update_conv_state_f16.launch((((GDN_QKV_LOCAL + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
                        }
                        ev_e(&mut ev, 3, _t_gc, s)?;
                        let _t_gcore = ev_s(&ev, s)?;
                        {
                            let mut qn = sc.gdn_q_norm.ptr; let mut kn = sc.gdn_k_norm.ptr;
                            let mut gb = sc.gdn_g_buf.ptr; let mut bb = sc.gdn_b_buf.ptr;
                            let mut ab = sc.gdn_a_bar.ptr; let mut po = sc.gdn_p_out.ptr;
                            let mut tl = m; let mut hk = GDN_HK_LOCAL as i32; let mut hv = GDN_HV_LOCAL as i32;
                            let mut params = [
                                &mut qn as *mut _ as *mut c_void, &mut kn as *mut _ as *mut c_void,
                                &mut gb as *mut _ as *mut c_void, &mut bb as *mut _ as *mut c_void,
                                &mut ab as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
                                &mut tl as *mut _ as *mut c_void, &mut hk as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void,
                            ];
                            unsafe { k.gdn_chunk_prep_ap_sm70_v2_f16.launch((((m + 63) / 64) as u32, GDN_HK_LOCAL as u32, 1), (256, 1, 1), 33280, s, &mut params)?; }
                        }
                        {
                            let mut qn = sc.gdn_q_norm.ptr; let mut kn = sc.gdn_k_norm.ptr;
                            let mut vb = sc.gdn_v_buf.ptr; let mut ab = sc.gdn_a_bar.ptr;
                            let mut po = sc.gdn_p_out.ptr; let mut gb = sc.gdn_g_buf.ptr;
                            let mut ssm = sc.gdn_ssm_states[gdn_idx].ptr + (seq_slot * GDN_HV_LOCAL * GDN_D * GDN_D * 4) as u64; let mut of = sc.gdn_o_f32.ptr;
                            let mut tl = m; let mut hk = GDN_HK_LOCAL as i32; let mut hv = GDN_HV_LOCAL as i32;
                            let mut params = [
                                &mut qn as *mut _ as *mut c_void, &mut kn as *mut _ as *mut c_void,
                                &mut vb as *mut _ as *mut c_void, &mut ab as *mut _ as *mut c_void,
                                &mut po as *mut _ as *mut c_void, &mut gb as *mut _ as *mut c_void,
                                &mut ssm as *mut _ as *mut c_void, &mut of as *mut _ as *mut c_void,
                                &mut tl as *mut _ as *mut c_void, &mut hk as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void,
                            ];
                            unsafe { k.gdn_chunk_recurrent_sm70_v2_f32.launch(((GDN_HV_LOCAL * 4) as u32, 1, 1), (256, 1, 1), 61056, s, &mut params)?; }
                        }
                        {
                            let mut of = sc.gdn_o_f32.ptr; let mut z = sc.gdn_qkvzab.ptr + 4096 * 2;
                            let mut nw = gw.norm_w.ptr; let mut yo = sc.gdn_y.ptr;
                            let mut tl = m; let mut hv = GDN_HV_LOCAL as i32; let mut zst = 6176i32; let mut e = eps;
                            let mut params = [
                                &mut of as *mut _ as *mut c_void, &mut z as *mut _ as *mut c_void,
                                &mut nw as *mut _ as *mut c_void, &mut yo as *mut _ as *mut c_void,
                                &mut tl as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void,
                                &mut zst as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                            ];
                            unsafe { k.gdn_chunk_gated_rmsnorm_v2_f16.launch((GDN_HV_LOCAL as u32, ((m + 3) / 4) as u32, 1), (128, 1, 1), 0, s, &mut params)?; }
                        }
                        ev_e(&mut ev, 4, _t_gcore, s)?;
                    }
                    let _t_go = ev_s(&ev, s)?;
                    if p2p_inflight { s.wait_event(p2p_done_ev)?; p2p_inflight = false; }
                    if pipe_slices > 1 {
                        attn_slices = pipe_slices;
                        attn_base_seq = seq;
                        let mut r_off = 0usize;
                        for c_idx in 0..pipe_slices {
                            let rm = pipe_slice_sizes[c_idx];
                            let byte_off = (r_off * H_DIM * 2) as u64;
                            let bytes = rm * H_DIM * 2;
                            seq = seq.wrapping_add(1);
                            k.linear_f16(s, sc.gdn_y.ptr + byte_off, gw.out_proj_w.ptr, sc.blk_out.ptr + byte_off, 0, rm as i32, H_DIM as i32, GDN_Z_LOCAL as i32)?;
                            p2p_ev[c_idx].record(s)?;
                            p2p_s.wait_event(&p2p_ev[c_idx])?;
                            DeviceBuf::copy_dtod_async(attn_peer_dst + byte_off, sc.blk_out.ptr + byte_off, bytes, p2p_s)?;
                            DeviceBuf::copy_dtod_async(self.peer_flag_ptr, sc.p2p_seq_table.ptr + ((seq & 0xFFFF) as u64) * 4, 4, p2p_s)?;
                            r_off += rm;
                        }
                        p2p_done_ev.record(p2p_s)?;
                        p2p_inflight = true;
                    } else if m > 16 {
                        seq = seq.wrapping_add(1);
                        k.linear_f16(s, sc.gdn_y.ptr, gw.out_proj_w.ptr, sc.blk_out.ptr, 0, m, H_DIM as i32, GDN_Z_LOCAL as i32)?;
                        DeviceBuf::copy_dtod_async(attn_peer_dst, sc.blk_out.ptr, m_u * H_DIM * 2, s)?;
                        k.p2p_signal(s, self.peer_flag_ptr, seq)?;
                    } else {
                        seq = seq.wrapping_add(1);
                        k.linear_f16(s, sc.gdn_y.ptr, gw.out_proj_w.ptr, sc.blk_out.ptr, attn_peer_dst, m, H_DIM as i32, GDN_Z_LOCAL as i32)?;
                        k.p2p_signal(s, self.peer_flag_ptr, seq)?;
                    }
                    ev_e(&mut ev, 2, _t_go, s)?;
                    gdn_idx += 1;
                }
                LayerAttn::Qsa(qw) => {
                    if attn_proj_done_rows < m_u {
                        let _t_qp = ev_s(&ev, s)?;
                        k.linear_f16(
                            s,
                            sc.blk_in.ptr + (attn_proj_done_rows * H_DIM * 2) as u64,
                            qw.qkv_w.ptr,
                            sc.qsa_qkv.ptr + (attn_proj_done_rows * 4608 * 2) as u64,
                            0,
                            (m_u - attn_proj_done_rows) as i32,
                            4608,
                            H_DIM as i32,
                        )?;
                        ev_e(&mut ev, 5, _t_qp, s)?;
                    }
                    let _t_qpr = ev_s(&ev, s)?;
                    {
                        let mut qg = sc.qsa_qkv.ptr; let mut ki = sc.qsa_qkv.ptr + 4096 * 2; let mut vi = sc.qsa_qkv.ptr + 4352 * 2;
                        let mut qnw = qw.q_norm_w.ptr; let mut knw = qw.k_norm_w.ptr;
                        let mut pos = sc.positions.ptr; let mut qo = sc.qsa_q.ptr; let mut go = sc.qsa_gate.ptr;
                        let mut kc = sc.qsa_k_caches[qsa_idx].ptr; let mut vc = sc.qsa_v_caches[qsa_idx].ptr;
                        let mut sm = sc.slot_map.ptr; let mut nt = m; let mut hq = QSA_HQ_LOCAL as i32;
                        let mut qst = 4608i32; let mut iks = 1.0f32 / qw.k_scale; let mut ivs = 1.0f32 / qw.v_scale;
                        let mut th = ROPE_THETA; let mut e = eps;
                        let mut params = [
                            &mut qg as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void, &mut vi as *mut _ as *mut c_void,
                            &mut qnw as *mut _ as *mut c_void, &mut knw as *mut _ as *mut c_void, &mut pos as *mut _ as *mut c_void,
                            &mut qo as *mut _ as *mut c_void, &mut go as *mut _ as *mut c_void,
                            &mut kc as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void,
                            &mut nt as *mut _ as *mut c_void, &mut hq as *mut _ as *mut c_void, &mut qst as *mut _ as *mut c_void,
                            &mut iks as *mut _ as *mut c_void, &mut ivs as *mut _ as *mut c_void, &mut th as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                        ];
                        unsafe { k.qsa_prep_qk_rope_fp8_write.launch((m as u32, (QSA_HQ_LOCAL + 1) as u32, 1), (256, 1, 1), 1056, s, &mut params)?; }
                    }
                    // Always keep indexer compressed K caches populated in prefill!
                    if idx_proj_done_rows < m_u {
                        k.linear_f16(
                            s,
                            sc.blk_in.ptr + (idx_proj_done_rows * H_DIM * 2) as u64,
                            qw.idx_qk_w.ptr,
                            sc.qsa_idx_qk.ptr + (idx_proj_done_rows * 640 * 2) as u64,
                            0,
                            (m_u - idx_proj_done_rows) as i32,
                            640,
                            H_DIM as i32,
                        )?;
                    }
                    {
                        let mut iq_in = sc.qsa_idx_qk.ptr; let mut ik_in = sc.qsa_idx_qk.ptr + 512 * 2;
                        let mut qnw = qw.idx_q_norm_w.ptr; let mut knw = qw.idx_k_norm_w.ptr;
                        let mut pos = sc.positions.ptr; let mut rkc = sc.qsa_raw_k_rings[qsa_idx].ptr;
                        let mut ckc = sc.qsa_comp_k_caches[qsa_idx].ptr; let mut q2s = sc.q_to_seq.ptr;
                        let mut csm = sc.comp_slot_map.ptr; let mut iqo = sc.qsa_iq.ptr;
                        let mut nt = m; let mut th = ROPE_THETA; let mut e = eps; let mut qks = 640i32;
                        let mut params = [
                            &mut iq_in as *mut _ as *mut c_void, &mut ik_in as *mut _ as *mut c_void,
                            &mut qnw as *mut _ as *mut c_void, &mut knw as *mut _ as *mut c_void,
                            &mut pos as *mut _ as *mut c_void, &mut rkc as *mut _ as *mut c_void,
                            &mut ckc as *mut _ as *mut c_void, &mut q2s as *mut _ as *mut c_void,
                            &mut csm as *mut _ as *mut c_void, &mut iqo as *mut _ as *mut c_void,
                            &mut nt as *mut _ as *mut c_void, &mut th as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                            &mut qks as *mut _ as *mut c_void,
                        ];
                        unsafe { k.qsa_indexer_prep_f16.launch((m as u32, 5, 1), (128, 1, 1), 528, s, &mut params)?; }
                        let mut rksnap: CUdeviceptr = 0;
                        let mut sslots: CUdeviceptr = 0;
                        let mut tps = 0i32;
                        let mut upd = 1i32;
                        let mut rp = [
                            &mut ik_in as *mut _ as *mut c_void, &mut pos as *mut _ as *mut c_void,
                            &mut rkc as *mut _ as *mut c_void, &mut rksnap as *mut _ as *mut c_void,
                            &mut q2s as *mut _ as *mut c_void, &mut sslots as *mut _ as *mut c_void,
                            &mut nt as *mut _ as *mut c_void, &mut qks as *mut _ as *mut c_void,
                            &mut tps as *mut _ as *mut c_void, &mut upd as *mut _ as *mut c_void,
                        ];
                        unsafe { k.qsa_update_raw_k_ring_f16.launch((1, 1, 1), (128, 1, 1), 0, s, &mut rp)?; }
                    }
                    ev_e(&mut ev, 6, _t_qpr, s)?;
                    let _t_qa = ev_s(&ev, s)?;
                    if l == NUM_LAYERS - 1 && !compute_last_logits && !compute_last_logits_f16 {
                        // Non-final chunk on final layer: QSA KV/indexer caches are now fully populated!
                        // Zero persistent state depends on L39 QSA attention output, o_proj, mlp_hc, or MoE!
                        ev_e(&mut ev, 7, _t_qa, s)?;
                        l39_finished_final = true;
                        break;
                    }
                    let q_start = if l == NUM_LAYERS - 1 { m_u - 1 } else { 0 };
                    let q_cnt = if l == NUM_LAYERS - 1 { 1i32 } else { m };
                    if max_kv_pos < 4096 {
                        if l == NUM_LAYERS - 1 {
                            let mut qo = sc.qsa_q.ptr + (q_start * 8 * 256 * 2) as u64;
                            let mut go = sc.qsa_gate.ptr + (q_start * 8 * 256 * 2) as u64;
                            let mut kc = sc.qsa_k_caches[qsa_idx].ptr; let mut vc = sc.qsa_v_caches[qsa_idx].ptr;
                            let mut bt = sc.qsa_block_table.ptr;
                            let mut q2s = sc.q_to_seq.ptr + (q_start * 4) as u64;
                            let mut pos = sc.positions.ptr + (q_start * 4) as u64;
                            let mut po = sc.qsa_split_o.ptr; let mut pml = sc.qsa_split_ml.ptr;
                            let mut ao = sc.qsa_ao.ptr + (q_start * 8 * 256 * 2) as u64;
                            let mut nq = 1i32; let mut hq = QSA_HQ_LOCAL as i32;
                            let mut bs = QSA_BLOCK_SIZE as i32; let mut mb = 32i32; let mut ns = 32i32;
                            let mut ks = qw.k_scale; let mut vs = qw.v_scale; let mut asc = 1.0f32 / 16.0f32;
                            let mut params = [
                                &mut qo as *mut _ as *mut c_void, &mut go as *mut _ as *mut c_void,
                                &mut kc as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void,
                                &mut bt as *mut _ as *mut c_void, &mut q2s as *mut _ as *mut c_void, &mut pos as *mut _ as *mut c_void,
                                &mut po as *mut _ as *mut c_void, &mut pml as *mut _ as *mut c_void, &mut ao as *mut _ as *mut c_void,
                                &mut nq as *mut _ as *mut c_void, &mut hq as *mut _ as *mut c_void,
                                &mut bs as *mut _ as *mut c_void, &mut mb as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
                                &mut ks as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void, &mut asc as *mut _ as *mut c_void,
                            ];
                            unsafe { k.qsa_fp8_causal_flash_decode_splitkv_f16.launch((32, 1, 1), (256, 1, 1), 29568, s, &mut params)?; }
                            let mut rparams = [
                                &mut po as *mut _ as *mut c_void, &mut pml as *mut _ as *mut c_void,
                                &mut go as *mut _ as *mut c_void, &mut pos as *mut _ as *mut c_void, &mut ao as *mut _ as *mut c_void,
                                &mut nq as *mut _ as *mut c_void, &mut hq as *mut _ as *mut c_void,
                                &mut ns as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
                            ];
                            unsafe { k.qsa_fp8_flash_decode_reduce_f16.launch((1, QSA_HQ_LOCAL as u32, 1), (256, 1, 1), 0, s, &mut rparams)?; }
                        } else {
                            let mut qo = sc.qsa_q.ptr; let mut go = sc.qsa_gate.ptr;
                            let mut kc = sc.qsa_k_caches[qsa_idx].ptr; let mut vc = sc.qsa_v_caches[qsa_idx].ptr;
                            let mut bt = sc.qsa_block_table.ptr; let mut pos = sc.positions.ptr; let mut q2s = sc.q_to_seq.ptr;
                            let mut ao = sc.qsa_ao.ptr; let mut nq = m; let mut hq = QSA_HQ_LOCAL as i32;
                            let mut bs = QSA_BLOCK_SIZE as i32; let mut mb = 32i32;
                            let mut ks = qw.k_scale; let mut vs = qw.v_scale; let mut asc = 1.0f32 / 16.0f32;
                            let mut params = [
                                &mut qo as *mut _ as *mut c_void, &mut go as *mut _ as *mut c_void,
                                &mut kc as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void,
                                &mut bt as *mut _ as *mut c_void, &mut pos as *mut _ as *mut c_void, &mut q2s as *mut _ as *mut c_void,
                                &mut ao as *mut _ as *mut c_void, &mut nq as *mut _ as *mut c_void, &mut hq as *mut _ as *mut c_void,
                                &mut bs as *mut _ as *mut c_void, &mut mb as *mut _ as *mut c_void,
                                &mut ks as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void, &mut asc as *mut _ as *mut c_void,
                            ];
                            unsafe { k.qsa_fp8_causal_flash_hmma_f16.launch((((m + 15) / 16) as u32, ((QSA_HQ_LOCAL + 1) / 2) as u32, 1), (256, 1, 1), 45120, s, &mut params)?; }
                        }
                    } else {
                        let max_g = ((max_kv_pos + 1) >> 2).clamp(1, 32768);
                        let gx = ((max_g + 3) / 4) as u32;
                        let mut q_off = q_start;
                        while q_off < m_u {
                            let sub_m = (m_u - q_off).min(512) as i32;
                            {
                                let mut iq = sc.qsa_iq.ptr + (q_off * 4 * 128 * 2) as u64;
                                let mut ckc = sc.qsa_comp_k_caches[qsa_idx].ptr;
                                let mut bt = sc.qsa_block_table.ptr;
                                let mut q2s = sc.q_to_seq.ptr + (q_off * 4) as u64;
                                let mut qng = sc.qsa_num_groups.ptr + (q_off * 4) as u64;
                                let mut sco = sc.qsa_scores.ptr;
                                let mut nq = sub_m; let mut cbs = (QSA_BLOCK_SIZE / 4) as i32; let mut mb = 32i32; let mut mg = 32768i32;
                                let mut amg = max_g;
                                let _ti1 = ev_s(&ev, s)?;
                                if sub_m >= 16 {
                                    let mut params = [
                                        &mut iq as *mut _ as *mut c_void, &mut ckc as *mut _ as *mut c_void,
                                        &mut bt as *mut _ as *mut c_void, &mut q2s as *mut _ as *mut c_void,
                                        &mut qng as *mut _ as *mut c_void, &mut sco as *mut _ as *mut c_void,
                                        &mut nq as *mut _ as *mut c_void, &mut cbs as *mut _ as *mut c_void,
                                        &mut mb as *mut _ as *mut c_void, &mut mg as *mut _ as *mut c_void,
                                        &mut amg as *mut _ as *mut c_void,
                                    ];
                                    unsafe { k.qsa_indexer_score_hmma_v2_f16.launch((((max_g + 63) / 64) as u32, ((sub_m + 15) / 16) as u32, 1), (128, 1, 1), 20480, s, &mut params)?; }
                                } else {
                                    let mut params = [
                                        &mut iq as *mut _ as *mut c_void, &mut ckc as *mut _ as *mut c_void,
                                        &mut bt as *mut _ as *mut c_void, &mut q2s as *mut _ as *mut c_void,
                                        &mut qng as *mut _ as *mut c_void, &mut sco as *mut _ as *mut c_void,
                                        &mut nq as *mut _ as *mut c_void, &mut cbs as *mut _ as *mut c_void,
                                        &mut mb as *mut _ as *mut c_void, &mut mg as *mut _ as *mut c_void,
                                    ];
                                    unsafe { k.qsa_indexer_score_f16.launch((gx, sub_m as u32, 1), (128, 1, 1), 0, s, &mut params)?; }
                                }
                                ev_e(&mut ev, 13, _ti1, s)?;
                            }
                            {
                                let mut sco = sc.qsa_scores.ptr;
                                let mut qp = sc.positions.ptr + (q_off * 4) as u64;
                                let mut qng = sc.qsa_num_groups.ptr + (q_off * 4) as u64;
                                let mut oi = sc.qsa_topk.ptr + (q_off * 2051 * 4) as u64;
                                let mut nq = sub_m; let mut mg = 32768i32; let mut bg = 512i32; let mut ow = 2051i32;
                                let mut params = [
                                    &mut sco as *mut _ as *mut c_void, &mut qp as *mut _ as *mut c_void,
                                    &mut qng as *mut _ as *mut c_void, &mut oi as *mut _ as *mut c_void,
                                    &mut nq as *mut _ as *mut c_void, &mut mg as *mut _ as *mut c_void,
                                    &mut bg as *mut _ as *mut c_void, &mut ow as *mut _ as *mut c_void,
                                ];
                                let _ti2 = ev_s(&ev, s)?; unsafe { k.qsa_topk_groups_expand_v2_i32.launch((sub_m as u32, 1, 1), (256, 1, 1), 1120, s, &mut params)?; } ev_e(&mut ev, 14, _ti2, s)?;
                            }
                            q_off += sub_m as usize;
                        }
                        {
                            let mut qo = sc.qsa_q.ptr + (q_start * 8 * 256 * 2) as u64;
                            let mut go = sc.qsa_gate.ptr + (q_start * 8 * 256 * 2) as u64;
                            let mut kc = sc.qsa_k_caches[qsa_idx].ptr; let mut vc = sc.qsa_v_caches[qsa_idx].ptr;
                            let mut bt = sc.qsa_block_table.ptr;
                            let mut tk = sc.qsa_topk.ptr + (q_start * 2051 * 4) as u64;
                            let mut q2s = sc.q_to_seq.ptr + (q_start * 4) as u64;
                            let mut qp = sc.positions.ptr + (q_start * 4) as u64;
                            let mut ao = sc.qsa_ao.ptr + (q_start * 8 * 256 * 2) as u64;
                            let mut nq = q_cnt; let mut hq = QSA_HQ_LOCAL as i32;
                            let mut bs = QSA_BLOCK_SIZE as i32; let mut mb = 32i32; let mut tw = 2051i32;
                            let mut ks = qw.k_scale; let mut vs = qw.v_scale; let mut asc = 1.0f32 / 16.0f32;
                            let mut params = [
                                &mut qo as *mut _ as *mut c_void, &mut go as *mut _ as *mut c_void,
                                &mut kc as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void,
                                &mut bt as *mut _ as *mut c_void, &mut tk as *mut _ as *mut c_void,
                                &mut q2s as *mut _ as *mut c_void, &mut qp as *mut _ as *mut c_void,
                                &mut ao as *mut _ as *mut c_void, &mut nq as *mut _ as *mut c_void, &mut hq as *mut _ as *mut c_void,
                                &mut bs as *mut _ as *mut c_void, &mut mb as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
                                &mut ks as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void, &mut asc as *mut _ as *mut c_void,
                            ];
                            let _ti3 = ev_s(&ev, s)?; unsafe { k.qsa_fp8_sparse_attn_hmma_v2_f16.launch((q_cnt as u32, 1, 1), (256, 1, 1), 29568, s, &mut params)?; } ev_e(&mut ev, 15, _ti3, s)?;
                        }
                    }
                    ev_e(&mut ev, 7, _t_qa, s)?;
                    if l == NUM_LAYERS - 1 {
                        // Final chunk on Layer 39: ONLY the single last row `m - 1` is needed for lm_head!
                        // Run L39 o_proj + L39 mlp_hc + L39 MoE + final_hc at M=1 using fast packed decode kernels (~0.19 ms vs 6.8 ms)!
                        if p2p_inflight { s.wait_event(p2p_done_ev)?; p2p_inflight = false; }
                        let last_r = m_u - 1;
                        let h_last = sc.h_buf.ptr + (last_r * HC_DIM * 2) as u64;
                        let inj_last = sc.inj_buf.ptr + (last_r * 4 * 2) as u64;
                        let _t_qo = ev_s(&ev, s)?;
                        seq = seq.wrapping_add(1);
                        k.linear_f16_k2048_m8_packed(s, sc.qsa_ao.ptr + (last_r * H_DIM * 2) as u64, qw.o_proj_packed.ptr, sc.blk_out.ptr, attn_peer_dst, 1, H_DIM as i32)?;
                        k.p2p_signal(s, self.peer_flag_ptr, seq)?;
                        ev_e(&mut ev, 5, _t_qo, s)?;
                        // L39 mlp_hc (m=1)
                        let _t_hc1 = ev_s(&ev, s)?;
                        {
                            let mut hio = h_last; let mut xn = sc.xn_buf.ptr;
                            let mut lb = sc.blk_out.ptr; let mut pb = attn_local_src;
                            let mut inj = inj_last; let mut nw = lw.mlp_hc.norm_w.ptr;
                            let mut pf = sc.peer_flag.ptr; let mut es = seq; let mut mm = 1i32; let mut e = eps;
                            let mut params = [
                                &mut hio as *mut _ as *mut c_void, &mut xn as *mut _ as *mut c_void,
                                &mut lb as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void,
                                &mut inj as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                                &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
                                &mut mm as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                            ];
                            unsafe { k.hc_combine_rms_norm_p2p_f16.launch((1, 4, 1), (256, 1, 1), 32, s, &mut params)?; }
                            let mut wd = lw.mlp_hc.down_inj_w.ptr; let mut dn = sc.hc_down.ptr;
                            let mut io = sc.inj_buf.ptr;
                            let mut pd = [
                                &mut xn as *mut _ as *mut c_void, &mut wd as *mut _ as *mut c_void,
                                &mut dn as *mut _ as *mut c_void, &mut io as *mut _ as *mut c_void,
                                &mut mm as *mut _ as *mut c_void,
                            ];
                            unsafe { k.hc_down_silu_inj_fast_m8.launch((260, 1, 1), (256, 1, 1), 256, s, &mut pd)?; }
                            let mut wu = lw.mlp_hc.up_packed.ptr; let mut bo = sc.blk_in.ptr;
                            let mut pu = [
                                &mut dn as *mut _ as *mut c_void, &mut wu as *mut _ as *mut c_void,
                                &mut xn as *mut _ as *mut c_void, &mut bo as *mut _ as *mut c_void,
                                &mut mm as *mut _ as *mut c_void,
                            ];
                            unsafe { k.hc_up_mix_m8_packed_bn8.launch((256, 1, 1), (128, 1, 1), 4736, s, &mut pu)?; }
                        }
                        ev_e(&mut ev, 1, _t_hc1, s)?;
                        // L39 MoE (m=1)
                        blk_slot = blk_slot.wrapping_add(1);
                        seq = seq.wrapping_add(1);
                        let moe_peer_dst = self.peer_recv_blk_ptr + Self::blk_slot_off(blk_slot) as u64;
                        let moe_local_src = sc.peer_recv_blk.ptr + Self::blk_slot_off(blk_slot) as u64;
                        let mw = &lw.moe;
                        let _t_m1 = ev_s(&ev, s)?;
                        {
                            let mut x = sc.blk_in.ptr; let mut rw = mw.router_sh_gu_w.ptr;
                            let mut lg = sc.moe_logits.ptr; let mut si = sc.moe_sh_inter.ptr;
                            let mut ss = sc.moe_sh_sig.ptr; let mut mm = 1i32;
                            let mut p1 = [
                                &mut x as *mut _ as *mut c_void, &mut rw as *mut _ as *mut c_void,
                                &mut lg as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void,
                                &mut ss as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                            ];
                            unsafe { k.moe_router_shared_gu_v2_m8.launch((256, 1, 1), (128, 1, 1), 384, s, &mut p1)?; }
                            let mut ti = sc.moe_topk_ids.ptr; let mut tw = sc.moe_topk_w.ptr;
                            let mut ae = sc.moe_act_e.ptr; let mut ac = sc.moe_act_c.ptr;
                            let mut asl = sc.moe_act_s.ptr; let mut na = sc.moe_n_act.ptr;
                            let mut p2 = [
                                &mut lg as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
                                &mut ae as *mut _ as *mut c_void, &mut ac as *mut _ as *mut c_void,
                                &mut asl as *mut _ as *mut c_void, &mut na as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                            ];
                            unsafe { k.moe_softmax_topk8_plan_fast_m8.launch((1, 1, 1), (256, 1, 1), 1024, s, &mut p2)?; }
                            let mut gc = mw.gate_codes.ptr; let mut gs = mw.gate_scales.ptr;
                            let mut uc = mw.up_codes.ptr; let mut us = mw.up_scales.ptr;
                            let mut io = sc.moe_inter.ptr; let mut il = I_LOCAL as i32;
                            let mut p3 = [
                                &mut x as *mut _ as *mut c_void, &mut gc as *mut _ as *mut c_void, &mut gs as *mut _ as *mut c_void,
                                &mut uc as *mut _ as *mut c_void, &mut us as *mut _ as *mut c_void,
                                &mut ae as *mut _ as *mut c_void, &mut ac as *mut _ as *mut c_void, &mut asl as *mut _ as *mut c_void,
                                &mut na as *mut _ as *mut c_void, &mut io as *mut _ as *mut c_void, &mut il as *mut _ as *mut c_void,
                            ];
                            unsafe { k.moe_nvfp4_w13_swiglu_v3_m8.launch(((I_LOCAL / 16) as u32, 8, 1), (128, 1, 1), 2048, s, &mut p3)?; }
                            let mut dc = mw.down_codes.ptr; let mut ds = mw.down_scales.ptr;
                            let mut wd = mw.sh_down_packed.ptr;
                            let mut gy = sc.moe_w2_gy.ptr; let mut gsh = sc.moe_w2_gsh.ptr; let mut gd = sc.moe_w2_gdone.ptr;
                            let mut lo = sc.blk_out.ptr; let mut po = moe_peer_dst;
                            let mut hd = H_DIM as i32; let mut n_rc: i32 = 4;
                            let mut p4 = [
                                &mut io as *mut _ as *mut c_void, &mut dc as *mut _ as *mut c_void, &mut ds as *mut _ as *mut c_void,
                                &mut ae as *mut _ as *mut c_void, &mut ac as *mut _ as *mut c_void, &mut asl as *mut _ as *mut c_void,
                                &mut na as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
                                &mut si as *mut _ as *mut c_void, &mut wd as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void,
                                &mut gy as *mut _ as *mut c_void, &mut gsh as *mut _ as *mut c_void, &mut gd as *mut _ as *mut c_void,
                                &mut lo as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
                                &mut mm as *mut _ as *mut c_void, &mut hd as *mut _ as *mut c_void, &mut il as *mut _ as *mut c_void,
                                &mut n_rc as *mut _ as *mut c_void,
                            ];
                            unsafe { k.moe_nvfp4_w2_shared_grouped_p2p_m8.launch(((H_DIM / 16) as u32, (1 + n_rc) as u32, 1), (128, 1, 1), 5120, s, &mut p4)?; }
                            k.p2p_signal(s, self.peer_flag_ptr, seq)?;
                        }
                        ev_e(&mut ev, 10, _t_m1, s)?;
                        // final_hc (m=1) -> writes last token hidden state to sc.blk_in.ptr[0..H_DIM]!
                        let _t_hc2 = ev_s(&ev, s)?;
                        {
                            let mut hio = h_last; let mut xn = sc.xn_buf.ptr;
                            let mut lb = sc.blk_out.ptr; let mut pb = moe_local_src;
                            let mut inj = sc.inj_buf.ptr; let mut nw = w.final_hc.norm_w.ptr;
                            let mut pf = sc.peer_flag.ptr; let mut es = seq; let mut mm = 1i32; let mut e = eps;
                            let mut params = [
                                &mut hio as *mut _ as *mut c_void, &mut xn as *mut _ as *mut c_void,
                                &mut lb as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void,
                                &mut inj as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                                &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
                                &mut mm as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                            ];
                            unsafe { k.hc_combine_rms_norm_p2p_f16.launch((1, 4, 1), (256, 1, 1), 32, s, &mut params)?; }
                            let mut wd = w.final_hc.down_inj_w.ptr; let mut dn = sc.hc_down.ptr;
                            let mut io: CUdeviceptr = 0;
                            let mut pd = [
                                &mut xn as *mut _ as *mut c_void, &mut wd as *mut _ as *mut c_void,
                                &mut dn as *mut _ as *mut c_void, &mut io as *mut _ as *mut c_void,
                                &mut mm as *mut _ as *mut c_void,
                            ];
                            unsafe { k.hc_down_silu_inj_fast_m8.launch((256, 1, 1), (256, 1, 1), 256, s, &mut pd)?; }
                            let mut wu = w.final_hc.up_packed.ptr; let mut bo = sc.blk_in.ptr;
                            let mut pu = [
                                &mut dn as *mut _ as *mut c_void, &mut wu as *mut _ as *mut c_void,
                                &mut xn as *mut _ as *mut c_void, &mut bo as *mut _ as *mut c_void,
                                &mut mm as *mut _ as *mut c_void,
                            ];
                            unsafe { k.hc_up_mix_m8_packed_bn8.launch((256, 1, 1), (128, 1, 1), 4736, s, &mut pu)?; }
                        }
                        ev_e(&mut ev, 1, _t_hc2, s)?;
                        l39_finished_final = true;
                        break;
                    }
                    let _t_qo = ev_s(&ev, s)?;
                    if p2p_inflight { s.wait_event(p2p_done_ev)?; p2p_inflight = false; }
                    if pipe_slices > 1 {
                        attn_slices = pipe_slices;
                        attn_base_seq = seq;
                        let mut r_off = 0usize;
                        for c_idx in 0..pipe_slices {
                            let rm = pipe_slice_sizes[c_idx];
                            let byte_off = (r_off * H_DIM * 2) as u64;
                            let bytes = rm * H_DIM * 2;
                            seq = seq.wrapping_add(1);
                            k.linear_f16(s, sc.qsa_ao.ptr + byte_off, qw.o_proj_w.ptr, sc.blk_out.ptr + byte_off, 0, rm as i32, H_DIM as i32, 2048)?;
                            p2p_ev[c_idx].record(s)?;
                            p2p_s.wait_event(&p2p_ev[c_idx])?;
                            DeviceBuf::copy_dtod_async(attn_peer_dst + byte_off, sc.blk_out.ptr + byte_off, bytes, p2p_s)?;
                            DeviceBuf::copy_dtod_async(self.peer_flag_ptr, sc.p2p_seq_table.ptr + ((seq & 0xFFFF) as u64) * 4, 4, p2p_s)?;
                            r_off += rm;
                        }
                        p2p_done_ev.record(p2p_s)?;
                        p2p_inflight = true;
                    } else if m > 16 {
                        seq = seq.wrapping_add(1);
                        k.linear_f16(s, sc.qsa_ao.ptr, qw.o_proj_w.ptr, sc.blk_out.ptr, 0, m, H_DIM as i32, 2048)?;
                        DeviceBuf::copy_dtod_async(attn_peer_dst, sc.blk_out.ptr, m_u * H_DIM * 2, s)?;
                        k.p2p_signal(s, self.peer_flag_ptr, seq)?;
                    } else {
                        seq = seq.wrapping_add(1);
                        k.linear_f16(s, sc.qsa_ao.ptr, qw.o_proj_w.ptr, sc.blk_out.ptr, attn_peer_dst, m, H_DIM as i32, 2048)?;
                        k.p2p_signal(s, self.peer_flag_ptr, seq)?;
                    }
                    ev_e(&mut ev, 5, _t_qo, s)?;
                    qsa_idx += 1;
                }
            }

            let mw = &lw.moe;
            let mut moe_prep_done = false;
            if attn_slices > 1 {
                let mut r_off = 0usize;
                for c_idx in 0..attn_slices {
                    let rm = pipe_slice_sizes[c_idx];
                    let seq_c = attn_base_seq.wrapping_add((c_idx + 1) as u32);
                    run_hc_pre_slice(&lw.mlp_hc, attn_local_src, r_off, rm as i32, seq_c, true, &mut ev)?;
                    if fuse_proj_in_p2p {
                        // Overlap MoE router + shared gate/up SwiGLU + topk8 + shared down_proj with remaining attn P2P DMA!
                        let _t_mr = ev_s(&ev, s)?;
                        k.linear_f16(
                            s,
                            sc.blk_in.ptr + (r_off * H_DIM * 2) as u64,
                            mw.router_sh_gu_w.ptr,
                            sc.moe_rsh_raw.ptr + (r_off * 776 * 2) as u64,
                            0,
                            rm as i32,
                            776,
                            H_DIM as i32,
                        )?;
                        {
                            let mut raw = sc.moe_rsh_raw.ptr + (r_off * 776 * 2) as u64;
                            let mut lg = sc.moe_logits.ptr + (r_off * 256 * 2) as u64;
                            let mut si = sc.moe_sh_inter_pre.ptr + (r_off * I_LOCAL * 2) as u64;
                            let mut ss = sc.moe_sh_sig_pre.ptr + (r_off * 4) as u64;
                            let mut mm = rm as i32;
                            let mut params = [
                                &mut raw as *mut _ as *mut c_void, &mut lg as *mut _ as *mut c_void,
                                &mut si as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                            ];
                            unsafe { k.moe_split_router_shared_swiglu_f16.launch((rm as u32, 1, 1), (32, 1, 1), 0, s, &mut params)?; }
                        }
                        {
                            let mut lg = sc.moe_logits.ptr + (r_off * 256 * 2) as u64;
                            let mut ti = sc.moe_topk_ids.ptr + (r_off * 8 * 4) as u64;
                            let mut tw = sc.moe_topk_w.ptr + (r_off * 8 * 4) as u64;
                            let mut mm = rm as i32;
                            let mut params = [
                                &mut lg as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void,
                                &mut tw as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                            ];
                            unsafe { k.moe_softmax_topk8_f16.launch((rm as u32, 1, 1), (256, 1, 1), 2048, s, &mut params)?; }
                        }
                        k.linear_f16(
                            s,
                            sc.moe_sh_inter_pre.ptr + (r_off * I_LOCAL * 2) as u64,
                            mw.sh_down_w.ptr,
                            sc.moe_sh_out_pre.ptr + (r_off * H_DIM * 2) as u64,
                            0,
                            rm as i32,
                            H_DIM as i32,
                            I_LOCAL as i32,
                        )?;
                        ev_e(&mut ev, 8, _t_mr, s)?;
                    }
                    r_off += rm;
                }
                moe_prep_done = fuse_proj_in_p2p;
            } else {
                run_hc_pre_slice(&lw.mlp_hc, attn_local_src, 0, m, seq, true, &mut ev)?;
            }
            blk_slot = blk_slot.wrapping_add(1);
            let moe_blk_slot = blk_slot;
            let moe_peer_dst = self.peer_recv_blk_ptr + Self::blk_slot_off(moe_blk_slot) as u64;
            let _t_mr = ev_s(&ev, s)?;
            if !moe_prep_done {
                k.linear_f16(s, sc.blk_in.ptr, mw.router_sh_gu_w.ptr, sc.moe_rsh_raw.ptr, 0, m, 776, H_DIM as i32)?;
                {
                    let mut raw = sc.moe_rsh_raw.ptr; let mut lg = sc.moe_logits.ptr;
                    let mut si = sc.moe_sh_inter_pre.ptr; let mut ss = sc.moe_sh_sig_pre.ptr; let mut mm = m;
                    let mut params = [
                        &mut raw as *mut _ as *mut c_void, &mut lg as *mut _ as *mut c_void,
                        &mut si as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                    ];
                    unsafe { k.moe_split_router_shared_swiglu_f16.launch((m as u32, 1, 1), (32, 1, 1), 0, s, &mut params)?; }
                }
                {
                    let mut lg = sc.moe_logits.ptr; let mut ti = sc.moe_topk_ids.ptr; let mut tw = sc.moe_topk_w.ptr; let mut mm = m;
                    let mut params = [
                        &mut lg as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void,
                        &mut tw as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                    ];
                    unsafe { k.moe_softmax_topk8_f16.launch((m as u32, 1, 1), (256, 1, 1), 2048, s, &mut params)?; }
                }
            }
            {
                let mut ti = sc.moe_topk_ids.ptr; let mut offs = sc.moe_pre_offs.ptr;
                let mut perm = sc.moe_pre_perm.ptr; let mut ae = sc.moe_pre_act_e.ptr;
                let mut na = sc.moe_pre_n_act.ptr; let mut ts = m * 8;
                let mut params = [
                    &mut ti as *mut _ as *mut c_void, &mut offs as *mut _ as *mut c_void,
                    &mut perm as *mut _ as *mut c_void, &mut ae as *mut _ as *mut c_void,
                    &mut na as *mut _ as *mut c_void, &mut ts as *mut _ as *mut c_void,
                ];
                unsafe { k.moe_plan_routes_prefill.launch((1, 1, 1), (256, 1, 1), 3072, s, &mut params)?; }
            }
            ev_e(&mut ev, 8, _t_mr, s)?;
            let _t_mw13 = ev_s(&ev, s)?;
            let use_bm16 = m <= 260;
            let use_bm32 = !use_bm16 && m <= 768;
            let max_tiles = if use_bm16 {
                (m * 8).min(256 + (m * 8 + 15) / 16) as u32
            } else if use_bm32 {
                (m * 8).min(256 + (m * 8 + 31) / 32) as u32
            } else {
                (m * 8).min(256 + (m * 8 + 63) / 64) as u32
            };
            {
                let mut offs = sc.moe_pre_offs.ptr; let mut perm = sc.moe_pre_perm.ptr;
                let mut te = sc.moe_tile_exp.ptr; let mut ts = sc.moe_tile_start.ptr;
                let mut tc = sc.moe_tile_count.ptr; let mut nt = sc.moe_num_tiles.ptr;
                let mut stk = sc.moe_sorted_tok.ptr; let mut tot = m * 8;
                let mut params = [
                    &mut offs as *mut _ as *mut c_void, &mut perm as *mut _ as *mut c_void,
                    &mut te as *mut _ as *mut c_void, &mut ts as *mut _ as *mut c_void,
                    &mut tc as *mut _ as *mut c_void, &mut nt as *mut _ as *mut c_void,
                    &mut stk as *mut _ as *mut c_void, &mut tot as *mut _ as *mut c_void,
                ];
                let f_pt = if use_bm16 {
                    &k.moe_plan_tiles_prefill_bm16
                } else if use_bm32 {
                    &k.moe_plan_tiles_prefill_bm32
                } else {
                    &k.moe_plan_tiles_prefill
                };
                unsafe { f_pt.launch((1, 1, 1), (256, 1, 1), 64, s, &mut params)?; }
            }
            {
                let mut x = sc.blk_in.ptr; let mut gc = mw.gate_codes.ptr; let mut gs = mw.gate_scales.ptr;
                let mut uc = mw.up_codes.ptr; let mut us = mw.up_scales.ptr;
                let mut te = sc.moe_tile_exp.ptr; let mut ts = sc.moe_tile_start.ptr;
                let mut tc = sc.moe_tile_count.ptr; let mut nt = sc.moe_num_tiles.ptr;
                let mut stk = sc.moe_sorted_tok.ptr; let mut act = sc.moe_inter_pre.ptr;
                let mut il = I_LOCAL as i32;
                let mut params = [
                    &mut x as *mut _ as *mut c_void, &mut gc as *mut _ as *mut c_void, &mut gs as *mut _ as *mut c_void,
                    &mut uc as *mut _ as *mut c_void, &mut us as *mut _ as *mut c_void,
                    &mut te as *mut _ as *mut c_void, &mut ts as *mut _ as *mut c_void,
                    &mut tc as *mut _ as *mut c_void, &mut nt as *mut _ as *mut c_void,
                    &mut stk as *mut _ as *mut c_void, &mut act as *mut _ as *mut c_void,
                    &mut il as *mut _ as *mut c_void,
                ];
                if use_bm16 {
                    unsafe { k.moe_nvfp4_w13_swiglu_hmma_prefill_bm16_v2.launch((max_tiles, (I_LOCAL / 64) as u32, 1), (128, 1, 1), 18432, s, &mut params)?; }
                } else if use_bm32 {
                    unsafe { k.moe_nvfp4_w13_swiglu_hmma_prefill_bm32_v2.launch((max_tiles, (I_LOCAL / 64) as u32, 1), (256, 1, 1), 20480, s, &mut params)?; }
                } else {
                    unsafe { k.moe_nvfp4_w13_swiglu_hmma_prefill_v2.launch((max_tiles, (I_LOCAL / 64) as u32, 1), (256, 1, 1), 24576, s, &mut params)?; }
                }
            }
            ev_e(&mut ev, 9, _t_mw13, s)?;
            let _t_mw2 = ev_s(&ev, s)?;
            {
                let mut act = sc.moe_inter_pre.ptr; let mut dc = mw.down_codes.ptr; let mut ds = mw.down_scales.ptr;
                let mut te = sc.moe_tile_exp.ptr; let mut ts = sc.moe_tile_start.ptr;
                let mut tc = sc.moe_tile_count.ptr; let mut nt = sc.moe_num_tiles.ptr;
                let mut senc = sc.moe_pre_perm.ptr;
                let mut wt = sc.moe_w2_tmp.ptr; let mut hd = H_DIM as i32; let mut il = I_LOCAL as i32;
                let mut params = [
                    &mut act as *mut _ as *mut c_void, &mut dc as *mut _ as *mut c_void, &mut ds as *mut _ as *mut c_void,
                    &mut te as *mut _ as *mut c_void, &mut ts as *mut _ as *mut c_void,
                    &mut tc as *mut _ as *mut c_void, &mut nt as *mut _ as *mut c_void,
                    &mut senc as *mut _ as *mut c_void,
                    &mut wt as *mut _ as *mut c_void, &mut hd as *mut _ as *mut c_void, &mut il as *mut _ as *mut c_void,
                ];
                if use_bm16 {
                    unsafe { k.moe_nvfp4_w2_hmma_prefill_bm16_v2_f16.launch((max_tiles, (H_DIM / 128) as u32, 1), (128, 1, 1), 18432, s, &mut params)?; }
                } else if use_bm32 {
                    unsafe { k.moe_nvfp4_w2_hmma_prefill_bm32_v2_f16.launch((max_tiles, (H_DIM / 128) as u32, 1), (256, 1, 1), 20480, s, &mut params)?; }
                } else {
                    unsafe { k.moe_nvfp4_w2_hmma_prefill_v2_f16.launch((max_tiles, (H_DIM / 128) as u32, 1), (256, 1, 1), 24576, s, &mut params)?; }
                }
            }
            if !moe_prep_done {
                k.linear_f16(s, sc.moe_sh_inter_pre.ptr, mw.sh_down_w.ptr, sc.moe_sh_out_pre.ptr, 0, m, H_DIM as i32, I_LOCAL as i32)?;
            }
            if p2p_inflight { s.wait_event(p2p_done_ev)?; p2p_inflight = false; }
            if pipe_slices > 1 {
                pending_slices = pipe_slices;
                pending_slice_sizes = pipe_slice_sizes;
                pending_base_seq = seq;
                pending_blk_slot = moe_blk_slot;
                let mut r_off = 0usize;
                for c_idx in 0..pipe_slices {
                    let rm = pipe_slice_sizes[c_idx];
                    let byte_off = (r_off * H_DIM * 2) as u64;
                    let bytes = rm * H_DIM * 2;
                    seq = seq.wrapping_add(1);
                    {
                        let mut wt = sc.moe_w2_tmp.ptr + (r_off * 8 * H_DIM * 2) as u64;
                        let mut tw = sc.moe_topk_w.ptr + (r_off * 8 * 4) as u64;
                        let mut so = sc.moe_sh_out_pre.ptr + byte_off;
                        let mut ss = sc.moe_sh_sig_pre.ptr + (r_off * 4) as u64;
                        let mut lo = sc.blk_out.ptr + byte_off;
                        let mut po = 0u64; let mut mm = rm as i32; let mut hd = H_DIM as i32;
                        let mut params = [
                            &mut wt as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
                            &mut so as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void,
                            &mut lo as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
                            &mut mm as *mut _ as *mut c_void, &mut hd as *mut _ as *mut c_void,
                        ];
                        unsafe { k.moe_reduce_8_shared_p2p_f16.launch((rm as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
                    }
                    p2p_ev[c_idx].record(s)?;
                    p2p_s.wait_event(&p2p_ev[c_idx])?;
                    DeviceBuf::copy_dtod_async(moe_peer_dst + byte_off, sc.blk_out.ptr + byte_off, bytes, p2p_s)?;
                    DeviceBuf::copy_dtod_async(self.peer_flag_ptr, sc.p2p_seq_table.ptr + ((seq & 0xFFFF) as u64) * 4, 4, p2p_s)?;
                    r_off += rm;
                }
                p2p_done_ev.record(p2p_s)?;
                p2p_inflight = true;
            } else {
                pending_slices = 1;
                pending_blk_slot = moe_blk_slot;
                seq = seq.wrapping_add(1);
                {
                    let mut wt = sc.moe_w2_tmp.ptr;
                    let mut tw = sc.moe_topk_w.ptr; let mut so = sc.moe_sh_out_pre.ptr;
                    let mut ss = sc.moe_sh_sig_pre.ptr; let mut lo = sc.blk_out.ptr;
                    let mut po = if m > 16 { 0u64 } else { moe_peer_dst }; let mut mm = m; let mut hd = H_DIM as i32;
                    let mut params = [
                        &mut wt as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
                        &mut so as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void,
                        &mut lo as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
                        &mut mm as *mut _ as *mut c_void, &mut hd as *mut _ as *mut c_void,
                    ];
                    unsafe { k.moe_reduce_8_shared_p2p_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
                }
                if m > 16 {
                    p2p_ev[0].record(s)?;
                    p2p_s.wait_event(&p2p_ev[0])?;
                    DeviceBuf::copy_dtod_async(moe_peer_dst, sc.blk_out.ptr, m_u * H_DIM * 2, p2p_s)?;
                    DeviceBuf::copy_dtod_async(self.peer_flag_ptr, sc.p2p_seq_table.ptr + ((seq & 0xFFFF) as u64) * 4, 4, p2p_s)?;
                    p2p_done_ev.record(p2p_s)?;
                    p2p_inflight = true;
                } else {
                    k.p2p_signal(s, self.peer_flag_ptr, seq)?;
                }
            }
            ev_e(&mut ev, 10, _t_mw2, s)?;
            has_pending = true;
        }

        let mut _t_lm: Option<CudaEvent> = None;
        if compute_last_logits || compute_last_logits_f16 {
            let last_x = if l39_finished_final {
                _t_lm = ev_s(&ev, s)?;
                sc.blk_in.ptr
            } else {
                let peer_base = sc.peer_recv_blk.ptr + Self::blk_slot_off(pending_blk_slot) as u64;
                run_hc_pre_slice(&w.final_hc, peer_base, 0, m, seq, has_pending, &mut ev)?;
                _t_lm = ev_s(&ev, s)?;
                sc.blk_in.ptr + ((m - 1) as u64) * (H_DIM as u64) * 2
            };
            if compute_last_logits_f16 {
                k.linear_f16_m16(s, last_x, w.lm_head_w.ptr, sc.lm_logits_f16.ptr, 0, 1, VOCAB_LOCAL as i32, H_DIM as i32, sc.splitk_f32.ptr, 1)?;
            }
            if compute_last_logits { {
                let mut x = last_x; let mut lmw = w.lm_head_w.ptr;
                let mut bv = sc.lm_blk_vals.ptr; let mut bi = sc.lm_blk_ids.ptr;
                let mut mm = 1i32; let mut vl = VOCAB_LOCAL as i32; let mut vo = w.vocab_start as i32;
                let mut params = [
                    &mut x as *mut _ as *mut c_void, &mut lmw as *mut _ as *mut c_void,
                    &mut bv as *mut _ as *mut c_void, &mut bi as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void, &mut vl as *mut _ as *mut c_void, &mut vo as *mut _ as *mut c_void,
                ];
                unsafe { k.lm_head_block_argmax_m8_f16.launch((LM_HEAD_BLOCKS as u32, 1, 1), (128, 1, 1), 256, s, &mut params)?; }
            }
            {
                let mut bv = sc.lm_blk_vals.ptr; let mut bi = sc.lm_blk_ids.ptr;
                let mut ov = sc.lm_loc_val.ptr; let mut oi = sc.lm_loc_id.ptr;
                let mut nb = LM_HEAD_BLOCKS as i32;
                let mut params = [
                    &mut bv as *mut _ as *mut c_void, &mut bi as *mut _ as *mut c_void,
                    &mut ov as *mut _ as *mut c_void, &mut oi as *mut _ as *mut c_void, &mut nb as *mut _ as *mut c_void,
                ];
                unsafe { k.lm_head_reduce_argmax_f32.launch((1, 1, 1), (128, 1, 1), 64, s, &mut params)?; }
            }
            let d = catrt_cuda::driver()?;
            unsafe {
                catrt_cuda::check((d.cuMemcpyDtoDAsync_v2)(self.peer_arg_val_ptr, sc.lm_loc_val.ptr, 4, s.raw), "push arg val")?;
                catrt_cuda::check((d.cuMemcpyDtoDAsync_v2)(self.peer_arg_id_ptr, sc.lm_loc_id.ptr, 4, s.raw), "push arg id")?;
            }
            seq = seq.wrapping_add(1);
            k.p2p_signal(s, self.peer_flag_ptr, seq)?;
            {
                let mut lv = sc.lm_loc_val.ptr; let mut li = sc.lm_loc_id.ptr;
                let mut pv = sc.peer_arg_val.ptr; let mut pi = sc.peer_arg_id.ptr;
                let mut oi = sc.out_tok_ids.ptr; let mut pf = sc.peer_flag.ptr;
                let mut es = seq; let mut mm = 1i32;
                let mut params = [
                    &mut lv as *mut _ as *mut c_void, &mut li as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void, &mut pi as *mut _ as *mut c_void,
                    &mut oi as *mut _ as *mut c_void, &mut pf as *mut _ as *mut c_void,
                    &mut es as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                ];
                unsafe { k.tp2_merge_argmax_i32.launch((1, 1, 1), (32, 1, 1), 0, s, &mut params)?; }
            } }
        } else {
            // Still combine pending MLP output into h_buf? No — next chunk starts fresh from token embeddings!
            let _ = has_pending;
        }
        if compute_last_logits || compute_last_logits_f16 { ev_e(&mut ev, 12, _t_lm, s)?; }
        if p2p_inflight { s.wait_event(p2p_done_ev)?; }
        self.seq_counter = seq;
        Ok(())
    }

    pub fn enqueue_forward_m8_prof(
        &mut self,
        ple_uva_ptr: CUdeviceptr,
        m: i32,
        ev: &mut Vec<(usize, CudaEvent, CudaEvent)>,
    ) -> Result<(), String> {
        let k = &self.kernels;
        let s = &self.stream;
        let w = &self.weights;
        let sc = &self.scratch;
        let mut seq = self.seq_counter;
        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        let eps = EPS;

        let ev_s = |st: &CudaStream| -> Result<CudaEvent, String> {
            let e = CudaEvent::new(true)?; e.record(st)?; Ok(e)
        };
        let ev_e = |ev: &mut Vec<(usize, CudaEvent, CudaEvent)>, b: usize, es: CudaEvent, st: &CudaStream| -> Result<(), String> {
            let e = CudaEvent::new(true)?; e.record(st)?; ev.push((b, es, e)); Ok(())
        };

        let run_hc_prof = |hc: &HcWeights, peer_blk: CUdeviceptr, seq: u32, has_pending: bool,
                           ev: &mut Vec<(usize, CudaEvent, CudaEvent)>| -> Result<(), String> {
            let e0 = ev_s(s)?;
            if has_pending {
                let mut hio = sc.h_buf.ptr; let mut xn = sc.xn_buf.ptr;
                let mut lb = sc.blk_out.ptr; let mut pb = peer_blk;
                let mut inj = sc.inj_buf.ptr; let mut nw = hc.norm_w.ptr;
                let mut pf = sc.peer_flag.ptr; let mut es = seq; let mut mm = m; let mut e = eps;
                let mut params = [
                    &mut hio as *mut _ as *mut c_void, &mut xn as *mut _ as *mut c_void,
                    &mut lb as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void,
                    &mut inj as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                    &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                ];
                unsafe { k.hc_combine_rms_norm_p2p_f16.launch((m as u32, 4, 1), (256, 1, 1), 32, s, &mut params)?; }
            } else {
                let mut x = sc.h_buf.ptr; let mut nw = hc.norm_w.ptr; let mut out = sc.xn_buf.ptr;
                let mut mm = m; let mut e = eps;
                let mut params = [
                    &mut x as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                    &mut e as *mut _ as *mut c_void,
                ];
                unsafe { k.hc_rms_norm_f16.launch((m as u32, 4, 1), (256, 1, 1), 32, s, &mut params)?; }
            }
            ev_e(ev, 2, e0, s)?;
            let (n_tiles, io_ptr) = if hc.has_inj { (33u32, sc.inj_buf.ptr) } else { (32u32, 0u64) };
            let e1 = ev_s(s)?;
            if m == 1 {
                let mut xn = sc.xn_buf.ptr; let mut wd = hc.down_inj_w.ptr;
                let mut dn = sc.hc_down.ptr; let mut io = io_ptr; let mut mm = m;
                let n_out = if hc.has_inj { 260u32 } else { 256u32 };
                let mut params = [
                    &mut xn as *mut _ as *mut c_void, &mut wd as *mut _ as *mut c_void,
                    &mut dn as *mut _ as *mut c_void, &mut io as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void,
                ];
                unsafe { k.hc_down_silu_inj_fast_m8.launch((n_out, 1, 1), (256, 1, 1), 256, s, &mut params)?; }
            } else {
                let mut xn = sc.xn_buf.ptr; let mut wp = hc.down_inj_packed.ptr;
                let mut dn = sc.hc_down.ptr; let mut io = io_ptr;
                let mut gp = sc.hc_down_part.ptr; let mut gc = sc.hc_down_cnt.ptr;
                let mut mm = m;
                let mut params = [
                    &mut xn as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
                    &mut dn as *mut _ as *mut c_void, &mut io as *mut _ as *mut c_void,
                    &mut gp as *mut _ as *mut c_void, &mut gc as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void,
                ];
                unsafe { k.hc_down_silu_inj_m8_packed.launch((n_tiles, 2, 1), (256, 1, 1), 9232, s, &mut params)?; }
            }
            ev_e(ev, 3, e1, s)?;
            let e2 = ev_s(s)?;
            {
                let mut dn = sc.hc_down.ptr; let mut wp = hc.up_packed.ptr;
                let mut xn = sc.xn_buf.ptr; let mut bo = sc.blk_in.ptr; let mut mm = m;
                let mut params = [
                    &mut dn as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
                    &mut xn as *mut _ as *mut c_void, &mut bo as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void,
                ];
                unsafe { k.hc_up_mix_m8_packed_bn8.launch((256, 1, 1), (128, 1, 1), 4736, s, &mut params)?; }
            }
            ev_e(ev, 4, e2, s)?;
            Ok(())
        };

        let e_emb = ev_s(s)?;
        seq = seq.wrapping_add(1);
        let blk_off = Self::blk_slot_off(seq);
        {
            let mut tbl = w.embed_w.ptr; let mut tids = sc.tok_ids.ptr;
            let mut lout = sc.blk_out.ptr; let mut pout = self.peer_recv_blk_ptr + blk_off as u64;
            let mut mm = m; let mut vs = w.vocab_start as i32; let mut vl = VOCAB_LOCAL as i32;
            let mut params = [
                &mut tbl as *mut _ as *mut c_void, &mut tids as *mut _ as *mut c_void,
                &mut lout as *mut _ as *mut c_void, &mut pout as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
                &mut vl as *mut _ as *mut c_void,
            ];
            unsafe { k.hc_embed_local_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
        }
        k.p2p_signal(s, self.peer_flag_ptr, seq)?;
        {
            let mut lin = sc.blk_out.ptr; let mut pin = sc.peer_recv_blk.ptr + blk_off as u64;
            let mut hout = sc.h_buf.ptr; let mut pf = sc.peer_flag.ptr; let mut es = seq; let mut mm = m;
            let mut params = [
                &mut lin as *mut _ as *mut c_void, &mut pin as *mut _ as *mut c_void,
                &mut hout as *mut _ as *mut c_void, &mut pf as *mut _ as *mut c_void,
                &mut es as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
            ];
            unsafe { k.hc_embed_add_broadcast_p2p_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
        }
        ev_e(ev, 0, e_emb, s)?;

        let mut has_pending = false;
        for l in 0..NUM_LAYERS {
            let lw = &w.layers[l];
            if let Some(ple) = &lw.ple {
                if has_pending {
                    let e_c = ev_s(s)?;
                    let mut hio = sc.h_buf.ptr; let mut xn_null: CUdeviceptr = 0;
                    let mut lb = sc.blk_out.ptr; let mut pb = sc.peer_recv_blk.ptr + Self::blk_slot_off(seq) as u64;
                    let mut inj = sc.inj_buf.ptr; let mut nw_null: CUdeviceptr = 0;
                    let mut pf = sc.peer_flag.ptr; let mut es = seq; let mut mm = m; let mut e = eps;
                    let mut params = [
                        &mut hio as *mut _ as *mut c_void, &mut xn_null as *mut _ as *mut c_void,
                        &mut lb as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void,
                        &mut inj as *mut _ as *mut c_void, &mut nw_null as *mut _ as *mut c_void,
                        &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
                        &mut mm as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                    ];
                    unsafe { k.hc_combine_rms_norm_p2p_f16.launch((m as u32, 4, 1), (256, 1, 1), 0, s, &mut params)?; }
                    ev_e(ev, 2, e_c, s)?;
                    has_pending = false;
                }
                let e_ple = ev_s(s)?;
                {
                    let mut ii = sc.tok_ids.ptr; let mut nc = sc.ngram_ctx.ptr; let mut qsl = sc.qsl.ptr;
                    let mut mult = ple.multipliers.ptr; let mut vs = ple.vocab_sizes.ptr; let mut off = ple.offsets.ptr;
                    let mut oid = sc.ple_ids.ptr; let mut nt = m; let mut ns = 1i32; let mut eos = EOS_TOKEN_ID;
                    let mut params = [
                        &mut ii as *mut _ as *mut c_void, &mut nc as *mut _ as *mut c_void,
                        &mut qsl as *mut _ as *mut c_void, &mut mult as *mut _ as *mut c_void,
                        &mut vs as *mut _ as *mut c_void, &mut off as *mut _ as *mut c_void,
                        &mut oid as *mut _ as *mut c_void, &mut nt as *mut _ as *mut c_void,
                        &mut ns as *mut _ as *mut c_void, &mut eos as *mut _ as *mut c_void,
                    ];
                    unsafe { k.ple_ngram_hash_i64.launch((1, 1, 1), (128, 1, 1), 0, s, &mut params)?; }
                }
                {
                    let mut uva = ple_uva_ptr; let mut ids = sc.ple_ids.ptr; let mut emb = sc.ple_emb.ptr; let mut nt = m;
                    let mut params = [&mut uva as *mut _ as *mut c_void, &mut ids as *mut _ as *mut c_void, &mut emb as *mut _ as *mut c_void, &mut nt as *mut _ as *mut c_void];
                    unsafe { k.ple_gather_uva_bf16_to_f16.launch((m as u32, 16, 1), (128, 1, 1), 0, s, &mut params)?; }
                }
                k.linear_f16_m16(s, sc.ple_emb.ptr, ple.key_proj_w.ptr, sc.ple_k.ptr, 0, m, HC_DIM as i32, H_DIM as i32, sc.splitk_f32.ptr, 1)?;
                k.linear_f16_m16(s, sc.ple_emb.ptr, ple.value_proj_w.ptr, sc.ple_v.ptr, 0, m, H_DIM as i32, H_DIM as i32, sc.splitk_f32.ptr, 2)?;
                {
                    let mut kp = sc.ple_k.ptr; let mut vp = sc.ple_v.ptr; let mut hp = sc.h_buf.ptr;
                    let mut nkw = ple.norm_key_w.ptr; let mut nqw = ple.norm_query_w.ptr; let mut ncw = ple.norm_conv_w.ptr;
                    let mut gv = sc.ple_gv.ptr; let mut ci = sc.ple_ci.ptr; let mut mm = m; let mut e = eps;
                    let mut params = [
                        &mut kp as *mut _ as *mut c_void, &mut vp as *mut _ as *mut c_void,
                        &mut hp as *mut _ as *mut c_void, &mut nkw as *mut _ as *mut c_void,
                        &mut nqw as *mut _ as *mut c_void, &mut ncw as *mut _ as *mut c_void,
                        &mut gv as *mut _ as *mut c_void, &mut ci as *mut _ as *mut c_void,
                        &mut mm as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                    ];
                    unsafe { k.ple_gate_norm_f16.launch((m as u32, 4, 1), (256, 1, 1), 128, s, &mut params)?; }
                }
                {
                    let mut ci = sc.ple_ci.ptr; let mut gv = sc.ple_gv.ptr; let mut cw = ple.conv1d_w.ptr;
                    let mut st = sc.ple_conv_state.ptr; let mut psnap: CUdeviceptr = 0; let mut hp = sc.h_buf.ptr; let mut tl = m; let mut upd = 1i32; let mut sslots: CUdeviceptr = 0;
                    let mut params = [
                        &mut ci as *mut _ as *mut c_void, &mut gv as *mut _ as *mut c_void,
                        &mut cw as *mut _ as *mut c_void, &mut st as *mut _ as *mut c_void,
                        &mut psnap as *mut _ as *mut c_void,
                        &mut hp as *mut _ as *mut c_void, &mut tl as *mut _ as *mut c_void,
                        &mut upd as *mut _ as *mut c_void, &mut sslots as *mut _ as *mut c_void,
                    ];
                    unsafe { k.ple_dilated_conv_add_f16.launch((32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
                }
                ev_e(ev, 1, e_ple, s)?;
            }

            run_hc_prof(&lw.attn_hc, sc.peer_recv_blk.ptr + Self::blk_slot_off(seq) as u64, seq, has_pending, ev)?;

            seq = seq.wrapping_add(1);
            let attn_peer_dst = self.peer_recv_blk_ptr + Self::blk_slot_off(seq) as u64;
            match &lw.attn {
                LayerAttn::Gdn(gw) => {
                    let e_gp = ev_s(s)?;
                    k.linear_f16_k2048_m8_packed(s, sc.blk_in.ptr, gw.in_qkvzab_packed.ptr, sc.gdn_qkvzab.ptr, 0, m, 6176)?;
                    ev_e(ev, 5, e_gp, s)?;

                    let e_gc = ev_s(s)?;
                    {
                        let mut qi = sc.gdn_qkvzab.ptr; let mut cw = gw.conv1d_w.ptr;
                        let mut cs = sc.gdn_conv_states[gdn_idx].ptr; let mut snap: CUdeviceptr = 0;
                        let mut qo = sc.gdn_qkv_c.ptr; let mut tl = m; let mut ch = GDN_QKV_LOCAL as i32;
                        let mut ist = 6176i32; let mut upd = 1i32; let mut sslots: CUdeviceptr = 0;
                        let mut params = [
                            &mut qi as *mut _ as *mut c_void, &mut cw as *mut _ as *mut c_void,
                            &mut cs as *mut _ as *mut c_void, &mut snap as *mut _ as *mut c_void,
                            &mut qo as *mut _ as *mut c_void, &mut tl as *mut _ as *mut c_void,
                            &mut ch as *mut _ as *mut c_void, &mut ist as *mut _ as *mut c_void,
                            &mut upd as *mut _ as *mut c_void, &mut sslots as *mut _ as *mut c_void,
                        ];
                        unsafe { k.gdn_conv1d_silu_f16.launch(((GDN_QKV_LOCAL as u32 + 255) / 256, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
                    }
                    {
                        let mut qo = sc.gdn_qkv_c.ptr; let mut z = sc.gdn_qkvzab.ptr + 4096 * 2;
                        let mut a = sc.gdn_qkvzab.ptr + 6144 * 2; let mut b = sc.gdn_qkvzab.ptr + 6160 * 2;
                        let mut al = gw.a_log.ptr; let mut dt = gw.dt_bias.ptr; let mut nw = gw.norm_w.ptr;
                        let mut ssm = sc.gdn_ssm_states[gdn_idx].ptr; let mut snap: CUdeviceptr = 0;
                        let mut out = sc.gdn_y.ptr; let mut tl = m;
                        let mut hk = GDN_HK_LOCAL as i32; let mut hv = GDN_HV_LOCAL as i32;
                        let mut abst = 6176i32; let mut upd = 1i32; let mut e = eps; let mut sslots: CUdeviceptr = 0;
                        let mut params = [
                            &mut qo as *mut _ as *mut c_void, &mut z as *mut _ as *mut c_void,
                            &mut a as *mut _ as *mut c_void, &mut b as *mut _ as *mut c_void,
                            &mut al as *mut _ as *mut c_void, &mut dt as *mut _ as *mut c_void,
                            &mut nw as *mut _ as *mut c_void, &mut ssm as *mut _ as *mut c_void,
                            &mut snap as *mut _ as *mut c_void, &mut out as *mut _ as *mut c_void,
                            &mut tl as *mut _ as *mut c_void, &mut hk as *mut _ as *mut c_void,
                            &mut hv as *mut _ as *mut c_void, &mut abst as *mut _ as *mut c_void,
                            &mut upd as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                            &mut sslots as *mut _ as *mut c_void,
                        ];
                        unsafe { k.gdn_delta_rule_gated_norm_f16.launch(((GDN_HV_LOCAL * 16) as u32, 1, 1), (128, 1, 1), 2048, s, &mut params)?; }
                    }
                    {
                        let mut y = sc.gdn_y.ptr; let mut z = sc.gdn_qkvzab.ptr + 4096 * 2; let mut nw = gw.norm_w.ptr;
                        let mut hv = GDN_HV_LOCAL as i32; let mut zst = 6176i32; let mut e = eps;
                        let mut params = [
                            &mut y as *mut _ as *mut c_void, &mut z as *mut _ as *mut c_void,
                            &mut nw as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void,
                            &mut zst as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                        ];
                        unsafe { k.gdn_rmsnorm_gated_inplace_f16.launch((GDN_HV_LOCAL as u32, m as u32, 1), (128, 1, 1), 32, s, &mut params)?; }
                    }
                    ev_e(ev, 6, e_gc, s)?;

                    let e_go = ev_s(s)?;
                    k.linear_f16_k2048_m8_packed(s, sc.gdn_y.ptr, gw.out_proj_packed.ptr, sc.blk_out.ptr, attn_peer_dst, m, H_DIM as i32)?;
                    k.p2p_signal(s, self.peer_flag_ptr, seq)?;
                    ev_e(ev, 5, e_go, s)?;
                    gdn_idx += 1;
                }
                LayerAttn::Qsa(qw) => {
                    let e_qp = ev_s(s)?;
                    k.linear_f16_k2048_m8_packed(s, sc.blk_in.ptr, qw.qkv_packed.ptr, sc.qsa_qkv.ptr, 0, m, 4608)?;
                    ev_e(ev, 7, e_qp, s)?;

                    let e_qc = ev_s(s)?;
                    {
                        let mut qg = sc.qsa_qkv.ptr; let mut ki = sc.qsa_qkv.ptr + 4096 * 2; let mut vi = sc.qsa_qkv.ptr + 4352 * 2;
                        let mut qnw = qw.q_norm_w.ptr; let mut knw = qw.k_norm_w.ptr;
                        let mut pos = sc.positions.ptr; let mut qo = sc.qsa_q.ptr; let mut go = sc.qsa_gate.ptr;
                        let mut kc = sc.qsa_k_caches[qsa_idx].ptr; let mut vc = sc.qsa_v_caches[qsa_idx].ptr;
                        let mut sm = sc.slot_map.ptr; let mut nt = m; let mut hq = QSA_HQ_LOCAL as i32;
                        let mut qst = 4608i32;
                        let mut iks = 1.0f32 / qw.k_scale; let mut ivs = 1.0f32 / qw.v_scale;
                        let mut th = ROPE_THETA; let mut e = eps;
                        let mut params = [
                            &mut qg as *mut _ as *mut c_void, &mut ki as *mut _ as *mut c_void, &mut vi as *mut _ as *mut c_void,
                            &mut qnw as *mut _ as *mut c_void, &mut knw as *mut _ as *mut c_void, &mut pos as *mut _ as *mut c_void,
                            &mut qo as *mut _ as *mut c_void, &mut go as *mut _ as *mut c_void,
                            &mut kc as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void, &mut sm as *mut _ as *mut c_void,
                            &mut nt as *mut _ as *mut c_void, &mut hq as *mut _ as *mut c_void,
                            &mut qst as *mut _ as *mut c_void,
                            &mut iks as *mut _ as *mut c_void, &mut ivs as *mut _ as *mut c_void,
                            &mut th as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
                        ];
                        unsafe { k.qsa_prep_qk_rope_fp8_write.launch((m as u32, (QSA_HQ_LOCAL + 1) as u32, 1), (256, 1, 1), 1056, s, &mut params)?; }
                    }
                    {
                        let mut qo = sc.qsa_q.ptr; let mut go = sc.qsa_gate.ptr;
                        let mut kc = sc.qsa_k_caches[qsa_idx].ptr; let mut vc = sc.qsa_v_caches[qsa_idx].ptr;
                        let mut bt = sc.qsa_block_table.ptr; let mut q2s = sc.q_to_seq.ptr; let mut pos = sc.positions.ptr;
                        let mut ao = sc.qsa_ao.ptr; let mut nq = m; let mut hq = QSA_HQ_LOCAL as i32;
                        let mut bs = QSA_BLOCK_SIZE as i32; let mut mb = 32i32;
                        let mut ks = qw.k_scale; let mut vs = qw.v_scale; let mut asc = 1.0f32 / 16.0f32;
                        let mut params = [
                            &mut qo as *mut _ as *mut c_void, &mut go as *mut _ as *mut c_void,
                            &mut kc as *mut _ as *mut c_void, &mut vc as *mut _ as *mut c_void,
                            &mut bt as *mut _ as *mut c_void, &mut q2s as *mut _ as *mut c_void, &mut pos as *mut _ as *mut c_void,
                            &mut ao as *mut _ as *mut c_void, &mut nq as *mut _ as *mut c_void, &mut hq as *mut _ as *mut c_void,
                            &mut bs as *mut _ as *mut c_void, &mut mb as *mut _ as *mut c_void,
                            &mut ks as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void, &mut asc as *mut _ as *mut c_void,
                        ];
                        unsafe { k.qsa_fp8_causal_attn_decode_f16.launch((2, m as u32, 1), (128, 1, 1), 0, s, &mut params)?; }
                    }
                    ev_e(ev, 8, e_qc, s)?;

                    let e_qo = ev_s(s)?;
                    k.linear_f16_k2048_m8_packed(s, sc.qsa_ao.ptr, qw.o_proj_packed.ptr, sc.blk_out.ptr, attn_peer_dst, m, H_DIM as i32)?;
                    k.p2p_signal(s, self.peer_flag_ptr, seq)?;
                    ev_e(ev, 7, e_qo, s)?;
                    qsa_idx += 1;
                }
            }
            has_pending = true;

            run_hc_prof(&lw.mlp_hc, sc.peer_recv_blk.ptr + Self::blk_slot_off(seq) as u64, seq, has_pending, ev)?;

            seq = seq.wrapping_add(1);
            let moe_peer_dst = self.peer_recv_blk_ptr + Self::blk_slot_off(seq) as u64;
            let mw = &lw.moe;
            let e_ms = ev_s(s)?;
            {
                let mut x = sc.blk_in.ptr; let mut rw = mw.router_sh_gu_w.ptr;
                let mut lg = sc.moe_logits.ptr; let mut si = sc.moe_sh_inter.ptr;
                let mut ss = sc.moe_sh_sig.ptr; let mut mm = m;
                let mut params = [
                    &mut x as *mut _ as *mut c_void, &mut rw as *mut _ as *mut c_void,
                    &mut lg as *mut _ as *mut c_void, &mut si as *mut _ as *mut c_void,
                    &mut ss as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                ];
                unsafe { k.moe_router_shared_gu_v2_m8.launch((256, 1, 1), (128, 1, 1), 384, s, &mut params)?; }
            }
            ev_e(ev, 10, e_ms, s)?;

            let e_mr = ev_s(s)?;
            {
                let mut lg = sc.moe_logits.ptr; let mut ti = sc.moe_topk_ids.ptr; let mut tw = sc.moe_topk_w.ptr;
                let mut ae = sc.moe_act_e.ptr; let mut ac = sc.moe_act_c.ptr;
                let mut asl = sc.moe_act_s.ptr; let mut na = sc.moe_n_act.ptr; let mut mm = m;
                let mut params = [
                    &mut lg as *mut _ as *mut c_void, &mut ti as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
                    &mut ae as *mut _ as *mut c_void, &mut ac as *mut _ as *mut c_void,
                    &mut asl as *mut _ as *mut c_void, &mut na as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                ];
                unsafe { k.moe_softmax_topk8_plan_fast_m8.launch((1, 1, 1), (256, 1, 1), 1024, s, &mut params)?; }
            }
            ev_e(ev, 9, e_mr, s)?;

            let e_mw13 = ev_s(s)?;
            {
                let mut x = sc.blk_in.ptr; let mut gc = mw.gate_codes.ptr; let mut gs = mw.gate_scales.ptr;
                let mut uc = mw.up_codes.ptr; let mut us = mw.up_scales.ptr;
                let mut ae = sc.moe_act_e.ptr; let mut ac = sc.moe_act_c.ptr; let mut asl = sc.moe_act_s.ptr;
                let mut na = sc.moe_n_act.ptr; let mut io = sc.moe_inter.ptr; let mut il = I_LOCAL as i32;
                let mut params = [
                    &mut x as *mut _ as *mut c_void, &mut gc as *mut _ as *mut c_void, &mut gs as *mut _ as *mut c_void,
                    &mut uc as *mut _ as *mut c_void, &mut us as *mut _ as *mut c_void,
                    &mut ae as *mut _ as *mut c_void, &mut ac as *mut _ as *mut c_void, &mut asl as *mut _ as *mut c_void,
                    &mut na as *mut _ as *mut c_void, &mut io as *mut _ as *mut c_void, &mut il as *mut _ as *mut c_void,
                ];
                unsafe { k.moe_nvfp4_w13_swiglu_v3_m8.launch(((I_LOCAL / 16) as u32, (m * 8) as u32, 1), (128, 1, 1), 2048, s, &mut params)?; }
            }
            ev_e(ev, 11, e_mw13, s)?;

            let e_mw2 = ev_s(s)?;
            {
                let mut ii = sc.moe_inter.ptr; let mut dc = mw.down_codes.ptr; let mut ds = mw.down_scales.ptr;
                let mut ae = sc.moe_act_e.ptr; let mut ac = sc.moe_act_c.ptr; let mut asl = sc.moe_act_s.ptr;
                let mut na = sc.moe_n_act.ptr; let mut tw = sc.moe_topk_w.ptr;
                let mut si = sc.moe_sh_inter.ptr; let mut wd = mw.sh_down_packed.ptr; let mut ss = sc.moe_sh_sig.ptr;
                let mut gy = sc.moe_w2_gy.ptr; let mut gsh = sc.moe_w2_gsh.ptr; let mut gd = sc.moe_w2_gdone.ptr;
                let mut lo = sc.blk_out.ptr; let mut po = moe_peer_dst;
                let mut mm = m; let mut hd = H_DIM as i32; let mut il = I_LOCAL as i32;
                let mut n_rc: i32 = 4;
                let mut params = [
                    &mut ii as *mut _ as *mut c_void, &mut dc as *mut _ as *mut c_void, &mut ds as *mut _ as *mut c_void,
                    &mut ae as *mut _ as *mut c_void, &mut ac as *mut _ as *mut c_void, &mut asl as *mut _ as *mut c_void,
                    &mut na as *mut _ as *mut c_void, &mut tw as *mut _ as *mut c_void,
                    &mut si as *mut _ as *mut c_void, &mut wd as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void,
                    &mut gy as *mut _ as *mut c_void, &mut gsh as *mut _ as *mut c_void, &mut gd as *mut _ as *mut c_void,
                    &mut lo as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void, &mut hd as *mut _ as *mut c_void, &mut il as *mut _ as *mut c_void,
                    &mut n_rc as *mut _ as *mut c_void,
                ];
                unsafe { k.moe_nvfp4_w2_shared_grouped_p2p_m8.launch(((H_DIM / 16) as u32, (1 + n_rc) as u32, 1), (128, 1, 1), 5120, s, &mut params)?; }
            }
            k.p2p_signal(s, self.peer_flag_ptr, seq)?;
            ev_e(ev, 12, e_mw2, s)?;
            has_pending = true;
        }

        run_hc_prof(&w.final_hc, sc.peer_recv_blk.ptr + Self::blk_slot_off(seq) as u64, seq, has_pending, ev)?;

        let e_lm = ev_s(s)?;
        {
            let mut x = sc.blk_in.ptr; let mut lmw = w.lm_head_w.ptr;
            let mut bv = sc.lm_blk_vals.ptr; let mut bi = sc.lm_blk_ids.ptr;
            let mut mm = m; let mut vl = VOCAB_LOCAL as i32; let mut vo = w.vocab_start as i32;
            let mut params = [
                &mut x as *mut _ as *mut c_void, &mut lmw as *mut _ as *mut c_void,
                &mut bv as *mut _ as *mut c_void, &mut bi as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut vl as *mut _ as *mut c_void, &mut vo as *mut _ as *mut c_void,
            ];
            unsafe { k.lm_head_block_argmax_m8_f16.launch((LM_HEAD_BLOCKS as u32, 1, 1), (128, 1, 1), 256, s, &mut params)?; }
        }
        {
            let mut bv = sc.lm_blk_vals.ptr; let mut bi = sc.lm_blk_ids.ptr;
            let mut ov = sc.lm_loc_val.ptr; let mut oi = sc.lm_loc_id.ptr; let mut nb = LM_HEAD_BLOCKS as i32;
            let mut params = [
                &mut bv as *mut _ as *mut c_void, &mut bi as *mut _ as *mut c_void,
                &mut ov as *mut _ as *mut c_void, &mut oi as *mut _ as *mut c_void, &mut nb as *mut _ as *mut c_void,
            ];
            unsafe { k.lm_head_reduce_argmax_f32.launch((m as u32, 1, 1), (128, 1, 1), 64, s, &mut params)?; }
        }
        let d = catrt_cuda::driver()?;
        unsafe {
            catrt_cuda::check((d.cuMemcpyDtoDAsync_v2)(self.peer_arg_val_ptr, sc.lm_loc_val.ptr, (m as usize) * 4, s.raw), "push arg val")?;
            catrt_cuda::check((d.cuMemcpyDtoDAsync_v2)(self.peer_arg_id_ptr, sc.lm_loc_id.ptr, (m as usize) * 4, s.raw), "push arg id")?;
        }
        seq = seq.wrapping_add(1);
        k.p2p_signal(s, self.peer_flag_ptr, seq)?;
        {
            let mut lv = sc.lm_loc_val.ptr; let mut li = sc.lm_loc_id.ptr;
            let mut pv = sc.peer_arg_val.ptr; let mut pi = sc.peer_arg_id.ptr;
            let mut oi = sc.out_tok_ids.ptr; let mut pf = sc.peer_flag.ptr;
            let mut es = seq; let mut mm = m;
            let mut params = [
                &mut lv as *mut _ as *mut c_void, &mut li as *mut _ as *mut c_void,
                &mut pv as *mut _ as *mut c_void, &mut pi as *mut _ as *mut c_void,
                &mut oi as *mut _ as *mut c_void, &mut pf as *mut _ as *mut c_void,
                &mut es as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
            ];
            unsafe { k.tp2_merge_argmax_i32.launch((1, 1, 1), (32, 1, 1), 0, s, &mut params)?; }
        }
        ev_e(ev, 13, e_lm, s)?;
        self.seq_counter = seq;
        Ok(())
    }

    fn run_hc(
        k: &Sm70Kernels,
        s: &CudaStream,
        hc: &HcWeights,
        sc: &RankScratch,
        peer_blk: CUdeviceptr,
        seq: u32,
        has_pending: bool,
        m: i32,
        eps: f32,
    ) -> Result<(), String> {
        if has_pending {
            let mut hio = sc.h_buf.ptr; let mut xn = sc.xn_buf.ptr;
            let mut lb = sc.blk_out.ptr; let mut pb = peer_blk;
            let mut inj = sc.inj_buf.ptr; let mut nw = hc.norm_w.ptr;
            let mut pf = sc.peer_flag.ptr; let mut es = seq;
            let mut mm = m; let mut e = eps;
            let mut params = [
                &mut hio as *mut _ as *mut c_void, &mut xn as *mut _ as *mut c_void,
                &mut lb as *mut _ as *mut c_void, &mut pb as *mut _ as *mut c_void,
                &mut inj as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut e as *mut _ as *mut c_void,
            ];
            unsafe { k.hc_combine_rms_norm_p2p_f16.launch((m as u32, 4, 1), (256, 1, 1), 32, s, &mut params)?; }
        } else {
            let mut x = sc.h_buf.ptr; let mut nw = hc.norm_w.ptr; let mut out = sc.xn_buf.ptr;
            let mut mm = m; let mut e = eps;
            let mut params = [
                &mut x as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                &mut e as *mut _ as *mut c_void,
            ];
            unsafe { k.hc_rms_norm_f16.launch((m as u32, 4, 1), (256, 1, 1), 32, s, &mut params)?; }
        }
        let (n_tiles, io_ptr) = if hc.has_inj { (33u32, sc.inj_buf.ptr) } else { (32u32, 0u64) };
        if m == 1 {
            let mut xn = sc.xn_buf.ptr; let mut wd = hc.down_inj_w.ptr;
            let mut dn = sc.hc_down.ptr; let mut io = io_ptr; let mut mm = m;
            let n_out = if hc.has_inj { 260u32 } else { 256u32 };
            let mut params = [
                &mut xn as *mut _ as *mut c_void, &mut wd as *mut _ as *mut c_void,
                &mut dn as *mut _ as *mut c_void, &mut io as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void,
            ];
            unsafe { k.hc_down_silu_inj_fast_m8.launch((n_out, 1, 1), (256, 1, 1), 256, s, &mut params)?; }
        } else {
            let mut xn = sc.xn_buf.ptr; let mut wp = hc.down_inj_packed.ptr;
            let mut dn = sc.hc_down.ptr; let mut io = io_ptr;
            let mut gp = sc.hc_down_part.ptr; let mut gc = sc.hc_down_cnt.ptr;
            let mut mm = m;
            let mut params = [
                &mut xn as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
                &mut dn as *mut _ as *mut c_void, &mut io as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void, &mut gc as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void,
            ];
            unsafe { k.hc_down_silu_inj_m8_packed.launch((n_tiles, 2, 1), (256, 1, 1), 9232, s, &mut params)?; }
        }
        {
            let mut dn = sc.hc_down.ptr; let mut wp = hc.up_packed.ptr;
            let mut xn = sc.xn_buf.ptr; let mut bo = sc.blk_in.ptr; let mut mm = m;
            let mut params = [
                &mut dn as *mut _ as *mut c_void, &mut wp as *mut _ as *mut c_void,
                &mut xn as *mut _ as *mut c_void, &mut bo as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void,
            ];
            unsafe { k.hc_up_mix_m8_packed_bn8.launch((256, 1, 1), (128, 1, 1), 4736, s, &mut params)?; }
        }
        Ok(())
    }

    pub fn commit_spec_state(&self, dst_slot: usize, last_valid_idx: usize) -> Result<(), String> {
        let sc = &self.scratch;
        let mut sd = sc.gdn_ssm_dst_ptrs.ptr;
        let mut ss = sc.gdn_ssm_src_ptrs.ptr;
        let mut cd = sc.gdn_conv_dst_ptrs.ptr;
        let mut cs = sc.gdn_conv_src_ptrs.ptr;
        let mut rkd = sc.qsa_rawk_dst_ptrs.ptr;
        let mut rks = sc.qsa_rawk_src_ptrs.ptr;
        let mut pd = sc.ple_conv_state.ptr;
        let mut ps = sc.ple_conv_snap.ptr;
        let mut dsl = dst_slot as i32;
        let mut lvi = last_valid_idx as i32;
        let mut params = [
            &mut sd as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void,
            &mut cd as *mut _ as *mut c_void, &mut cs as *mut _ as *mut c_void,
            &mut rkd as *mut _ as *mut c_void, &mut rks as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void,
            &mut dsl as *mut _ as *mut c_void, &mut lvi as *mut _ as *mut c_void,
        ];
        unsafe { self.kernels.commit_spec_gdn_ple_kernel.launch((528, 1, 1), (256, 1, 1), 0, &self.stream, &mut params) }
    }

    pub fn commit_spec_state_batch2(&self, slot0: usize, idx0: usize, slot1: usize, idx1: usize, t_per_seq: usize) -> Result<(), String> {
        let sc = &self.scratch;
        let mut sd = sc.gdn_ssm_dst_ptrs.ptr;
        let mut ss = sc.gdn_ssm_src_ptrs.ptr;
        let mut cd = sc.gdn_conv_dst_ptrs.ptr;
        let mut cs = sc.gdn_conv_src_ptrs.ptr;
        let mut rkd = sc.qsa_rawk_dst_ptrs.ptr;
        let mut rks = sc.qsa_rawk_src_ptrs.ptr;
        let mut pd = sc.ple_conv_state.ptr;
        let mut ps = sc.ple_conv_snap.ptr;
        let mut s0 = slot0 as i32;
        let mut i0 = idx0 as i32;
        let mut s1 = slot1 as i32;
        let mut i1 = idx1 as i32;
        let mut tp = t_per_seq as i32;
        let mut params = [
            &mut sd as *mut _ as *mut c_void, &mut ss as *mut _ as *mut c_void,
            &mut cd as *mut _ as *mut c_void, &mut cs as *mut _ as *mut c_void,
            &mut rkd as *mut _ as *mut c_void, &mut rks as *mut _ as *mut c_void,
            &mut pd as *mut _ as *mut c_void, &mut ps as *mut _ as *mut c_void,
            &mut s0 as *mut _ as *mut c_void, &mut i0 as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void, &mut i1 as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
        ];
        unsafe { self.kernels.commit_spec_gdn_ple_batch2_kernel.launch((528, 2, 1), (256, 1, 1), 0, &self.stream, &mut params) }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BatchDecodeItem {
    pub slot: usize,
    pub token: i32,
    pub pos: i32,
    pub prev_ctx: [i32; 2],
    pub block_table: [i32; 32],
}

/// Portable page-locked host staging buffers for zero-bounce async HtoD metadata uploads to BOTH GPUs!
pub struct PinnedHostMeta {
    pub tok_ids: PinnedBuf<i32>,       // [MAX_BATCH_TOKENS]
    pub positions: PinnedBuf<i32>,     // [MAX_BATCH_TOKENS]
    pub slot_map: PinnedBuf<i64>,      // [MAX_BATCH_TOKENS]
    pub comp_slot_map: PinnedBuf<i64>, // [MAX_BATCH_TOKENS]
    pub q_to_seq: PinnedBuf<i32>,      // [MAX_BATCH_TOKENS]
    pub qsa_ng: PinnedBuf<i32>,        // [MAX_BATCH_TOKENS]
    pub small_i32: PinnedBuf<i32>,     // [0..8] sslots, [8..17] qsl, [20..36] ngram_ctx, [40..296] bt (8x32)
    pub small_f32: PinnedBuf<f32>,     // [0..8] inv_temp, [8..16] delta
}

impl PinnedHostMeta {
    fn alloc() -> Result<Self, String> {
        Ok(Self {
            tok_ids: PinnedBuf::alloc(MAX_BATCH_TOKENS)?,
            positions: PinnedBuf::alloc(MAX_BATCH_TOKENS)?,
            slot_map: PinnedBuf::alloc(MAX_BATCH_TOKENS)?,
            comp_slot_map: PinnedBuf::alloc(MAX_BATCH_TOKENS)?,
            q_to_seq: PinnedBuf::alloc(MAX_BATCH_TOKENS)?,
            qsa_ng: PinnedBuf::alloc(MAX_BATCH_TOKENS)?,
            small_i32: PinnedBuf::alloc(320)?,
            small_f32: PinnedBuf::alloc(16)?,
        })
    }
}

pub struct Tp2Engine {
    pub r0: RankState,
    pub r1: RankState,
    pub ple_uva: Option<PinnedBuf<u16>>,
    pub host_meta: Option<PinnedHostMeta>,
    pub num_kv_blocks: usize,
    pub prefix_cache: Option<crate::prefix_cache::PrefixCache>,
}

impl Drop for Tp2Engine {
    fn drop(&mut self) {
        // Free pinned UVA host buffers WHILE GPU 0 context is still bound & alive!
        let _ = self.r0.ctx.bind();
        let _ = self.r0.ctx.sync();
        let _ = self.r1.ctx.bind();
        let _ = self.r1.ctx.sync();
        let _ = self.r0.ctx.bind();
        drop(self.host_meta.take());
        drop(self.ple_uva.take());
    }
}

impl Tp2Engine {
    pub fn load(model_dir: &str, cubin_path: &str, num_kv_blocks: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let c0 = CudaContext::retain_primary(0)?;
        let c1 = CudaContext::retain_primary(1)?;
        assert!(c0.enable_peer(&c1)? && c1.enable_peer(&c0)?, "P2P required between GPU 0 & 1");

        // Load PLE UVA table in background thread while GPU 0 & 1 load weights in parallel!
        let mdir_ple = model_dir.to_string();
        let mdir0 = model_dir.to_string();
        let mdir1 = model_dir.to_string();
        let cb0 = cubin_path.to_string();
        let cb1 = cubin_path.to_string();

        let (res0, res1, res_ple) = std::thread::scope(|sc| {
            let c0_ref = &c0;
            let h_ple = sc.spawn(move || {
                c0_ref.bind()?;
                load_ple_uva_table(&mdir_ple)
            });
            let h0 = sc.spawn(|| {
                let c = CudaContext::retain_primary(0)?;
                let st = CudaStream::new()?;
                let k = Sm70Kernels::load(&cb0)?;
                let w = load_qwen4_rank(&mdir0, 0, &c)?;
                let sr = RankScratch::alloc(&c, &st, num_kv_blocks)?;
                st.sync()?;
                Ok::<_, String>((c, st, k, w, sr))
            });
            let h1 = sc.spawn(|| {
                let c = CudaContext::retain_primary(1)?;
                let st = CudaStream::new()?;
                let k = Sm70Kernels::load(&cb1)?;
                let w = load_qwen4_rank(&mdir1, 1, &c)?;
                let sr = RankScratch::alloc(&c, &st, num_kv_blocks)?;
                st.sync()?;
                Ok::<_, String>((c, st, k, w, sr))
            });
            (h0.join().unwrap(), h1.join().unwrap(), h_ple.join().unwrap())
        });

        let (c0, s0, k0, w0, sr0) = res0?;
        let (c1, s1, k1, w1, sr1) = res1?;
        let ple_uva = res_ple?;

        let pack_hc = |k: &Sm70Kernels, s: &CudaStream, hc: &HcWeights| -> Result<(), String> {
            let mut wd = hc.down_inj_w.ptr;
            let mut dst_d = hc.down_inj_packed.ptr;
            let mut hi: i32 = if hc.has_inj { 1 } else { 0 };
            let mut pd = [&mut wd as *mut _ as *mut c_void, &mut dst_d as *mut _ as *mut c_void, &mut hi as *mut _ as *mut c_void];
            unsafe { k.hc_pack_m8_down_inj_f16.launch((528, 1, 1), (256, 1, 1), 0, s, &mut pd)?; }
            let mut wu = hc.up_w.ptr;
            let mut dst_u = hc.up_packed.ptr;
            let mut pu = [&mut wu as *mut _ as *mut c_void, &mut dst_u as *mut _ as *mut c_void];
            unsafe { k.hc_pack_m8_up_bn8_f16.launch((512, 1, 1), (256, 1, 1), 0, s, &mut pu)?; }
            Ok(())
        };
        let pack_k2048 = |k: &Sm70Kernels, s: &CudaStream, src: CUdeviceptr, dst: CUdeviceptr, n: i32| -> Result<(), String> {
            let mut src = src; let mut dst = dst; let mut n_i = n;
            let mut p = [&mut src as *mut _ as *mut c_void, &mut dst as *mut _ as *mut c_void, &mut n_i as *mut _ as *mut c_void];
            let gx = (((n as usize) * 128 + 255) / 256) as u32;
            unsafe { k.pack_fp16_k2048_hmma_m8.launch((gx, 1, 1), (256, 1, 1), 0, s, &mut p) }
        };
        let pack_rank = |k: &Sm70Kernels, s: &CudaStream, w: &RankWeights, sr: &RankScratch| -> Result<(), String> {
            sr.peer_flag.zero_async(s)?;
            sr.hc_down_cnt.zero_async(s)?;
            sr.moe_w2_gdone.zero_async(s)?;
            for lw in &w.layers {
                pack_hc(k, s, &lw.attn_hc)?;
                pack_hc(k, s, &lw.mlp_hc)?;
                match &lw.attn {
                    LayerAttn::Gdn(gw) => {
                        pack_k2048(k, s, gw.in_qkvzab_w.ptr, gw.in_qkvzab_packed.ptr, 6176)?;
                        pack_k2048(k, s, gw.out_proj_w.ptr, gw.out_proj_packed.ptr, H_DIM as i32)?;
                    }
                    LayerAttn::Qsa(qw) => {
                        pack_k2048(k, s, qw.qkv_w.ptr, qw.qkv_packed.ptr, 4608)?;
                        pack_k2048(k, s, qw.o_proj_w.ptr, qw.o_proj_packed.ptr, H_DIM as i32)?;
                        pack_k2048(k, s, qw.idx_qk_w.ptr, qw.idx_qk_packed.ptr, 640)?;
                    }
                }
            }
            pack_hc(k, s, &w.final_hc)?;
            s.sync()
        };
        let r0_blk = sr0.peer_recv_blk.ptr;
        let r0_flag = sr0.peer_flag.ptr;
        let r0_av = sr0.peer_arg_val.ptr;
        let r0_ai = sr0.peer_arg_id.ptr;
        c0.bind()?;
        let p2p_s0 = CudaStream::new()?;
        let p2p_ev0 = [CudaEvent::new(false)?, CudaEvent::new(false)?, CudaEvent::new(false)?, CudaEvent::new(false)?];
        let p2p_done0 = CudaEvent::new(false)?;
        let lh0 = PinnedBuf::alloc(8 * VOCAB_LOCAL)?;
        let gm0 = PinnedBuf::alloc(8)?;
        let se0 = PinnedBuf::alloc(8)?;
        let cn0 = PinnedBuf::alloc(8)?;
        let ci0 = PinnedBuf::alloc(8 * LM_FILTER_MAX_CANDS)?;
        let cv0 = PinnedBuf::alloc(8 * LM_FILTER_MAX_CANDS)?;
        let ot0 = PinnedBuf::alloc(16)?;
        c1.bind()?;
        let p2p_s1 = CudaStream::new()?;
        let p2p_ev1 = [CudaEvent::new(false)?, CudaEvent::new(false)?, CudaEvent::new(false)?, CudaEvent::new(false)?];
        let p2p_done1 = CudaEvent::new(false)?;
        let lh1 = PinnedBuf::alloc(8 * VOCAB_LOCAL)?;
        let gm1 = PinnedBuf::alloc(8)?;
        let se1 = PinnedBuf::alloc(8)?;
        let cn1 = PinnedBuf::alloc(8)?;
        let ci1 = PinnedBuf::alloc(8 * LM_FILTER_MAX_CANDS)?;
        let cv1 = PinnedBuf::alloc(8 * LM_FILTER_MAX_CANDS)?;
        let ot1 = PinnedBuf::alloc(16)?;
        let r0 = RankState {
            rank: 0, ctx: c0, stream: s0, p2p_stream: p2p_s0, p2p_ev: p2p_ev0, p2p_done_ev: p2p_done0,
            kernels: k0, weights: w0,
            peer_recv_blk_ptr: sr1.peer_recv_blk.ptr,
            peer_flag_ptr: sr1.peer_flag.ptr,
            peer_arg_val_ptr: sr1.peer_arg_val.ptr,
            peer_arg_id_ptr: sr1.peer_arg_id.ptr,
            scratch: sr0, seq_counter: 0, dflash: None,
            state_pool: None, lm_logits_host: lh0,
            lm_gmax_host: gm0, lm_se_host: se0, lm_cnt_host: cn0,
            lm_cids_host: ci0, lm_cvals_host: cv0, out_tok_host: ot0,
            batch_graphs: HashMap::new(),
            prefill_m8_graphs: HashMap::new(),
        };
        let r1 = RankState {
            rank: 1, ctx: c1, stream: s1, p2p_stream: p2p_s1, p2p_ev: p2p_ev1, p2p_done_ev: p2p_done1,
            kernels: k1, weights: w1,
            peer_recv_blk_ptr: r0_blk,
            peer_flag_ptr: r0_flag,
            peer_arg_val_ptr: r0_av,
            peer_arg_id_ptr: r0_ai,
            scratch: sr1, seq_counter: 0, dflash: None,
            state_pool: None, lm_logits_host: lh1,
            lm_gmax_host: gm1, lm_se_host: se1, lm_cnt_host: cn1,
            lm_cids_host: ci1, lm_cvals_host: cv1, out_tok_host: ot1,
            batch_graphs: HashMap::new(),
            prefill_m8_graphs: HashMap::new(),
        };
        r0.ctx.bind()?; pack_rank(&r0.kernels, &r0.stream, &r0.weights, &r0.scratch)?;
        let host_meta = PinnedHostMeta::alloc()?;
        r1.ctx.bind()?; pack_rank(&r1.kernels, &r1.stream, &r1.weights, &r1.scratch)?;
        eprintln!("[Tp2Engine] FULL Qwen4-35B-A3B TP=2 + PLE UVA ready (incl. packed HMMA HC) in {:.2}s!", t0.elapsed().as_secs_f32());
        Ok(Self { r0, r1, ple_uva: Some(ple_uva), host_meta: Some(host_meta), num_kv_blocks, prefix_cache: None })
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.r0.ctx.bind()?;
        self.r0.scratch.reset_states(&self.r0.stream)?;
        self.r0.scratch.peer_flag.zero_async(&self.r0.stream)?;
        self.r0.scratch.hc_down_cnt.zero_async(&self.r0.stream)?;
        self.r0.scratch.moe_w2_gdone.zero_async(&self.r0.stream)?;
        self.r0.seq_counter = 0;
        self.r0.stream.sync()?;

        self.r1.ctx.bind()?;
        self.r1.scratch.reset_states(&self.r1.stream)?;
        self.r1.scratch.peer_flag.zero_async(&self.r1.stream)?;
        self.r1.scratch.hc_down_cnt.zero_async(&self.r1.stream)?;
        self.r1.scratch.moe_w2_gdone.zero_async(&self.r1.stream)?;
        self.r1.seq_counter = 0;
        self.r1.stream.sync()?;
        if let Some(pc) = self.prefix_cache.as_mut() { pc.clear(); }
        Ok(())
    }

    /// Run a forward step of `tokens` (len 1..=8) starting at `start_pos`, returning argmax next tokens.
    pub fn forward_tokens(
        &mut self,
        tokens: &[i32],
        start_pos: i32,
        prev_ctx: [i32; 2],
    ) -> Result<Vec<i32>, String> {
        self.forward_tokens_trace(tokens, start_pos, prev_ctx, false)
    }

    pub fn forward_tokens_trace(
        &mut self,
        tokens: &[i32],
        start_pos: i32,
        prev_ctx: [i32; 2],
        trace: bool,
    ) -> Result<Vec<i32>, String> {
        let m = tokens.len() as i32;
        assert!(m >= 1 && m <= 8);
        let pos_vec: Vec<i32> = (0..m).map(|i| start_pos + i).collect();
        let slots: Vec<i64> = pos_vec.iter().map(|&p| p as i64).collect();
        let cslots: Vec<i64> = pos_vec.iter().map(|&p| if (p & 3) == 3 { (p >> 2) as i64 } else { -1 }).collect();
        let q2s = vec![0i32; m as usize];
        let qsl = [0i32, m];
        let bt: [i32; 32] = core::array::from_fn(|i| i as i32);
        let ng_vec: Vec<i32> = pos_vec.iter().map(|&p| (p + 1) >> 2).collect();
        let ple_ptr = self.ple_uva.as_ref().unwrap().dev_ptr;

        let upload_in = |r: &RankState| -> Result<(), String> {
            r.ctx.bind()?;
            r.scratch.tok_ids.copy_from_host_async(tokens, &r.stream)?;
            r.scratch.positions.copy_from_host_async(&pos_vec, &r.stream)?;
            r.scratch.slot_map.copy_from_host_async(&slots, &r.stream)?;
            r.scratch.comp_slot_map.copy_from_host_async(&cslots, &r.stream)?;
            r.scratch.q_to_seq.copy_from_host_async(&q2s, &r.stream)?;
            r.scratch.qsl.copy_from_host_async(&qsl, &r.stream)?;
            r.scratch.ngram_ctx.copy_from_host_async(&prev_ctx, &r.stream)?;
            r.scratch.qsa_block_table.copy_from_host_async(&bt, &r.stream)?;
            r.scratch.qsa_num_groups.copy_from_host_async(&ng_vec, &r.stream)?;
            Ok(())
        };
        upload_in(&self.r0)?;
        upload_in(&self.r1)?;

        let r0 = &mut self.r0;
        let r1 = &mut self.r1;
        let bar = Arc::new(Barrier::new(2));
        let b0 = bar.clone();
        let (e0, e1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(move || -> Result<(), String> {
                r0.ctx.bind()?;
                b0.wait();
                if start_pos + m >= 3968 { r0.enqueue_forward_prefill(ple_ptr, m, start_pos + m - 1, true)?; } else { r0.enqueue_forward_m8_inner(ple_ptr, m, trace, false, false)?; }
                r0.stream.sync()
            });
            let h1 = sc.spawn(move || -> Result<(), String> {
                r1.ctx.bind()?;
                bar.wait();
                if start_pos + m >= 3968 { r1.enqueue_forward_prefill(ple_ptr, m, start_pos + m - 1, true)?; } else { r1.enqueue_forward_m8_inner(ple_ptr, m, false, false, false)?; }
                r1.stream.sync()
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        e0?; e1?;

        let mut out = vec![0i32; m as usize];
        self.r0.ctx.bind()?;
        self.r0.scratch.out_tok_ids.copy_to_host(&mut out)?;
        Ok(out)
    }

    pub fn profile_prefill_chunk(&mut self, tokens: &[i32], start_pos: i32) -> Result<(), String> {
        let m = tokens.len() as i32;
        let ple_ptr = self.ple_uva.as_ref().unwrap().dev_ptr;
        let bt: [i32; 32] = core::array::from_fn(|i| i as i32);
        let pos_vec: Vec<i32> = (0..m).map(|j| start_pos + j).collect();
        let slots: Vec<i64> = pos_vec.iter().map(|&p| p as i64).collect();
        let cslots: Vec<i64> = pos_vec.iter().map(|&p| if (p & 3) == 3 { (p >> 2) as i64 } else { -1 }).collect();
        let q2s = vec![0i32; m as usize];
        let qsl = [0i32, m];
        let ng_vec: Vec<i32> = pos_vec.iter().map(|&p| (p + 1) >> 2).collect();
        let prev_ctx = [EOS_TOKEN_ID, EOS_TOKEN_ID];
        let max_kv_pos = start_pos + m - 1;
        for r in [&self.r0, &self.r1] {
            r.ctx.bind()?;
            r.scratch.tok_ids.copy_from_host_async(tokens, &r.stream)?;
            r.scratch.positions.copy_from_host_async(&pos_vec, &r.stream)?;
            r.scratch.slot_map.copy_from_host_async(&slots, &r.stream)?;
            r.scratch.comp_slot_map.copy_from_host_async(&cslots, &r.stream)?;
            r.scratch.q_to_seq.copy_from_host_async(&q2s, &r.stream)?;
            r.scratch.qsl.copy_from_host_async(&qsl, &r.stream)?;
            r.scratch.ngram_ctx.copy_from_host_async(&prev_ctx, &r.stream)?;
            r.scratch.qsa_block_table.copy_from_host_async(&bt, &r.stream)?;
            r.scratch.qsa_num_groups.copy_from_host_async(&ng_vec, &r.stream)?;
            r.stream.sync()?;
        }
        let mut ev_pairs: Vec<(usize, CudaEvent, CudaEvent)> = Vec::with_capacity(512);
        let r0 = &mut self.r0;
        let r1 = &mut self.r1;
        let bar = Arc::new(Barrier::new(2));
        let b0 = bar.clone();
        let (e0, e1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(move || -> Result<(), String> {
                r0.ctx.bind()?;
                let ev_tot_s = CudaEvent::new(true)?;
                let ev_tot_e = CudaEvent::new(true)?;
                b0.wait();
                ev_tot_s.record(&r0.stream)?;
                r0.enqueue_forward_prefill_ev(ple_ptr, m, max_kv_pos, true, Some(&mut ev_pairs))?;
                ev_tot_e.record(&r0.stream)?;
                r0.stream.sync()?;
                let tot = CudaEvent::elapsed_ms(&ev_tot_s, &ev_tot_e)?;
                let mut sums = [0.0f64; 16];
                for (b, es, ee) in ev_pairs.iter() {
                    sums[*b] += CudaEvent::elapsed_ms(es, ee)? as f64;
                }
                let names = [
                    "Embed+P2P", "HC (81x)", "GDN proj (30x)", "GDN conv (30x)", "GDN core (30x)",
                    "QSA proj (10x)", "QSA prep+idx (10x)", "QSA attn (10x)",
                    "MoE rsh+plan (40x)", "MoE W13 (40x)", "MoE W2+sh+P2P (40x)", "PLE (40x)", "LM head",
                    "  └ idx_score", "  └ topk_expand", "  └ sparse_attn",
                ];
                let sum_all: f64 = sums[..13].iter().sum();
                println!("\n=== Prefill Profile: M={} start_pos={} max_kv_pos={} ({}) ===", m, start_pos, max_kv_pos, if max_kv_pos < 4096 { "dense Flash QSA" } else { "sparse Indexer QSA" });
                println!("  Total GPU wall: {:.3} ms  (sum of buckets: {:.3} ms)", tot, sum_all);
                for i in 0..16 {
                    if i >= 13 && sums[i] == 0.0 { continue; }
                    println!("  {:<20} {:>8.3} ms  ({:>5.1}%)", names[i], sums[i], 100.0 * sums[i] / sum_all.max(1e-6));
                }
                Ok(())
            });
            let h1 = sc.spawn(move || -> Result<(), String> {
                r1.ctx.bind()?; bar.wait();
                r1.enqueue_forward_prefill(ple_ptr, m, max_kv_pos, true)?;
                r1.stream.sync()
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        e0?; e1?;
        Ok(())
    }

    /// Chunked prefill for prompts of any length (chunks up to `MAX_BATCH_TOKENS = 512`),
    /// returning the greedy next token predicted after the final prompt token.
    pub fn prefill_tokens(
        &mut self,
        tokens: &[i32],
        start_pos: i32,
        mut prev_ctx: [i32; 2],
    ) -> Result<i32, String> {
        assert!(!tokens.is_empty());
        self.reset_peer_flags()?;
        let ple_ptr = self.ple_uva.as_ref().unwrap().dev_ptr;
        let bt: [i32; 32] = core::array::from_fn(|i| i as i32);
        let mut pos = start_pos;
        let mut i = 0usize;
        let mut last_tok = 0i32;
        while i < tokens.len() {
            let end = (i + MAX_BATCH_TOKENS).min(tokens.len());
            let chunk = &tokens[i..end];
            let m = chunk.len() as i32;
            let is_last = end == tokens.len();
            if m <= 8 {
                let out = self.forward_tokens(chunk, pos, prev_ctx)?;
                last_tok = *out.last().unwrap();
            } else {
                let pos_vec: Vec<i32> = (0..m).map(|j| pos + j).collect();
                let slots: Vec<i64> = pos_vec.iter().map(|&p| p as i64).collect();
                let cslots: Vec<i64> = pos_vec.iter().map(|&p| if (p & 3) == 3 { (p >> 2) as i64 } else { -1 }).collect();
                let q2s = vec![0i32; m as usize];
                let qsl = [0i32, m];
                let ng_vec: Vec<i32> = pos_vec.iter().map(|&p| (p + 1) >> 2).collect();
                let max_kv_pos = pos + m - 1;
                for r in [&self.r0, &self.r1] {
                    r.ctx.bind()?;
                    r.scratch.tok_ids.copy_from_host_async(chunk, &r.stream)?;
                    r.scratch.positions.copy_from_host_async(&pos_vec, &r.stream)?;
                    r.scratch.slot_map.copy_from_host_async(&slots, &r.stream)?;
                    r.scratch.comp_slot_map.copy_from_host_async(&cslots, &r.stream)?;
                    r.scratch.q_to_seq.copy_from_host_async(&q2s, &r.stream)?;
                    r.scratch.qsl.copy_from_host_async(&qsl, &r.stream)?;
                    r.scratch.ngram_ctx.copy_from_host_async(&prev_ctx, &r.stream)?;
                    r.scratch.qsa_block_table.copy_from_host_async(&bt, &r.stream)?;
                    r.scratch.qsa_num_groups.copy_from_host_async(&ng_vec, &r.stream)?;
                    r.stream.sync()?;
                }
                let r0 = &mut self.r0;
                let r1 = &mut self.r1;
                let bar = Arc::new(Barrier::new(2));
                let b0 = bar.clone();
                let (e0, e1) = std::thread::scope(|sc| {
                    let h0 = sc.spawn(move || -> Result<(), String> {
                        r0.ctx.bind()?; b0.wait();
                        r0.enqueue_forward_prefill(ple_ptr, m, max_kv_pos, is_last)?;
                        r0.stream.sync()
                    });
                    let h1 = sc.spawn(move || -> Result<(), String> {
                        r1.ctx.bind()?; bar.wait();
                        r1.enqueue_forward_prefill(ple_ptr, m, max_kv_pos, is_last)?;
                        r1.stream.sync()
                    });
                    (h0.join().unwrap(), h1.join().unwrap())
                });
                e0?; e1?;
                if is_last {
                    let mut out = [0i32; 1];
                    self.r0.ctx.bind()?;
                    self.r0.scratch.out_tok_ids.copy_to_host(&mut out)?;
                    last_tok = out[0];
                }
            }
            let len = chunk.len();
            prev_ctx = if len >= 2 { [chunk[len - 2], chunk[len - 1]] } else { [prev_ctx[1], chunk[0]] };
            pos += m;
            i = end;
        }
        Ok(last_tok)
    }

    /// Capture and benchmark pure-GPU CUDA-Graph M-token forward pass (zero host launch overhead!).
    pub fn bench_graph_m(&mut self, m: i32, iters: usize) -> Result<f32, String> {
        let tokens = vec![100i32; m as usize];
        let _ = self.forward_tokens(&tokens, 0, [EOS_TOKEN_ID, EOS_TOKEN_ID])?;
        self.reset()?;

        let ple_ptr = self.ple_uva.as_ref().unwrap().dev_ptr;
        let r0 = &mut self.r0;
        let r1 = &mut self.r1;
        let (g0, g1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                r0.ctx.bind()?;
                r0.stream.begin_capture()?;
                r0.enqueue_forward_m8(ple_ptr, m)?;
                r0.stream.end_capture()
            });
            let h1 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                r1.ctx.bind()?;
                r1.stream.begin_capture()?;
                r1.enqueue_forward_m8(ple_ptr, m)?;
                r1.stream.end_capture()
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        let g0 = g0?; let g1 = g1?;

        // Reset peer flags to 0 before replay!
        let replay_once = |r0: &RankState, r1: &RankState, g0: &CudaGraphExec, g1: &CudaGraphExec| -> Result<(), String> {
            r0.ctx.bind()?; r0.scratch.peer_flag.zero_async(&r0.stream)?;
            r1.ctx.bind()?; r1.scratch.peer_flag.zero_async(&r1.stream)?;
            r0.ctx.bind()?; r0.stream.sync()?;
            r1.ctx.bind()?; r1.stream.sync()?;
            let bar = Arc::new(Barrier::new(2));
            let b0 = bar.clone();
            let (a, b) = std::thread::scope(|sc| {
                let h0 = sc.spawn(move || -> Result<(), String> {
                    r0.ctx.bind()?; b0.wait(); g0.launch(&r0.stream)?; r0.stream.sync()
                });
                let h1 = sc.spawn(move || -> Result<(), String> {
                    r1.ctx.bind()?; bar.wait(); g1.launch(&r1.stream)?; r1.stream.sync()
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            a?; b?;
            Ok(())
        };

        for _ in 0..5 { replay_once(&self.r0, &self.r1, &g0, &g1)?; }
        let t0 = Instant::now();
        for _ in 0..iters { replay_once(&self.r0, &self.r1, &g0, &g1)?; }
        let ms = t0.elapsed().as_secs_f32() * 1000.0 / (iters as f32);
        self.r0.ctx.bind()?;
        drop(g0);
        self.r1.ctx.bind()?;
        drop(g1);
        Ok(ms)
    }

    /// Profile a single M-token forward pass (M <= 8) with CUDA events per phase on rank 0.
    pub fn profile_phases_m(&mut self, m: i32, iters: usize) -> Result<(), String> {
        assert!(m >= 1 && m <= 8);
        let tokens = vec![100i32; m as usize];
        let _ = self.forward_tokens(&tokens, 0, [EOS_TOKEN_ID, EOS_TOKEN_ID])?;
        self.reset()?;

        const NAMES: [&str; 14] = [
            "embed + P2P",
            "PLE (hash+UVA+proj+gate+conv)",
            "HC combine+norm (81x)",
            "HC down_silu_inj (81x)",
            "HC up_mix (81x)",
            "GDN linear proj (30x)",
            "GDN core (conv+delta+norm 30x)",
            "QSA linear proj (10x)",
            "QSA core (prep+attn 10x)",
            "MoE softmax+topk+plan (40x)",
            "MoE router+shared_gu (40x)",
            "MoE W13 SwiGLU (40x)",
            "MoE W2+shared_down+P2P (40x)",
            "LM head argmax + P2P (1x)",
        ];
        let mut sums = [0.0f64; 14];
        let mut total_ms_sum = 0.0f64;
        let ple_ptr = self.ple_uva.as_ref().unwrap().dev_ptr;

        for _ in 0..iters {
            let pos_vec: Vec<i32> = (0..m).collect();
            let slots: Vec<i64> = pos_vec.iter().map(|&p| p as i64).collect();
            let cslots: Vec<i64> = pos_vec.iter().map(|&p| if (p & 3) == 3 { (p >> 2) as i64 } else { -1 }).collect();
            let q2s = vec![0i32; m as usize];
            let qsl = [0i32, m];
            let prev_ctx = [EOS_TOKEN_ID, EOS_TOKEN_ID];
            let bt: [i32; 32] = core::array::from_fn(|i| i as i32);
            for r in [&self.r0, &self.r1] {
                r.ctx.bind()?;
                r.scratch.tok_ids.copy_from_host_async(&tokens, &r.stream)?;
                r.scratch.positions.copy_from_host_async(&pos_vec, &r.stream)?;
                r.scratch.slot_map.copy_from_host_async(&slots, &r.stream)?;
                r.scratch.comp_slot_map.copy_from_host_async(&cslots, &r.stream)?;
                r.scratch.q_to_seq.copy_from_host_async(&q2s, &r.stream)?;
                r.scratch.qsl.copy_from_host_async(&qsl, &r.stream)?;
                r.scratch.ngram_ctx.copy_from_host_async(&prev_ctx, &r.stream)?;
                r.scratch.qsa_block_table.copy_from_host_async(&bt, &r.stream)?;
                r.scratch.peer_flag.zero_async(&r.stream)?;
                r.stream.sync()?;
            }
            self.r0.seq_counter = 0;
            self.r1.seq_counter = 0;

            self.r0.ctx.bind()?;
            let ev_total_s = CudaEvent::new(true)?;
            let ev_total_e = CudaEvent::new(true)?;
            let mut ev_pairs: Vec<(usize, CudaEvent, CudaEvent)> = Vec::with_capacity(560);

            let r0 = &mut self.r0;
            let r1 = &mut self.r1;
            let bar = Arc::new(Barrier::new(2));
            let b0 = bar.clone();
            let (e0, e1) = std::thread::scope(|sc| {
                let h0 = sc.spawn(|| -> Result<(), String> {
                    r0.ctx.bind()?;
                    b0.wait();
                    ev_total_s.record(&r0.stream)?;
                    r0.enqueue_forward_m8_prof(ple_ptr, m, &mut ev_pairs)?;
                    ev_total_e.record(&r0.stream)?;
                    r0.stream.sync()
                });
                let h1 = sc.spawn(|| -> Result<(), String> {
                    r1.ctx.bind()?;
                    bar.wait();
                    r1.enqueue_forward_m8_inner(ple_ptr, m, false, false, false)?;
                    r1.stream.sync()
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            e0?; e1?;

            self.r0.ctx.bind()?;
            total_ms_sum += CudaEvent::elapsed_ms(&ev_total_s, &ev_total_e)? as f64;
            for (bucket, es, ee) in ev_pairs.drain(..) {
                sums[bucket] += CudaEvent::elapsed_ms(&es, &ee)? as f64;
            }
        }
        let n = iters as f64;
        let tot = total_ms_sum / n;
        let sum_all: f64 = sums.iter().map(|v| v / n).sum();
        let hc_tot = (sums[2] + sums[3] + sums[4]) / n;
        println!("=== Per-Phase CUDA-Event Profile (M={m}, avg of {iters} iters) ===");
        for (i, name) in NAMES.iter().enumerate() {
            let ms = sums[i] / n;
            let pct = if tot > 0.0 { 100.0 * ms / tot } else { 0.0 };
            println!("  {name:32}: {:7.3} ms ({:5.1}%)", ms, pct);
        }
        println!("  --------------------------------------------------");
        println!("  {:32}: {:7.3} ms ({:5.1}%)", "HC total (81x combined)", hc_tot, if tot > 0.0 { 100.0 * hc_tot / tot } else { 0.0 });
        println!("  {:32}: {:7.3} ms", "Sum of phase events", sum_all);
        println!("  {:32}: {:7.3} ms", "Total end-to-end stream", tot);
        Ok(())
    }

}

#[derive(Debug, Clone)]
pub struct SpecStats {
    pub ttft_ms: f32,
    pub decode_ms: f32,
    pub tok_per_s: f32,
    pub rounds: usize,
    pub total_accepted: usize,
    pub mean_al: f32,
    pub avg_target_ms: f32,
    pub avg_draft_ms: f32,
    pub avg_commit_ms: f32,
}

impl Tp2Engine {
    pub fn load_dflash(&mut self, dflash_dir: &str) -> Result<(), String> {
        let pack_and_prune = |r: &RankState, rank: usize| -> Result<(crate::dflash::DFlashWeights, crate::dflash::DFlashScratch), String> {
            r.ctx.bind()?;
            let mut w = crate::dflash::load_dflash_weights(dflash_dir, rank, &r.ctx)?;
            for lw in &w.layers {
                for (src, dst, n) in [
                    (lw.qkv_w.as_ref().unwrap().ptr, lw.qkv_packed.ptr, 1280i32),
                    (lw.gate_up_w.as_ref().unwrap().ptr, lw.gate_up_packed.ptr, (2 * crate::dflash::DF_I_LOCAL) as i32),
                ] {
                    let mut ss = src; let mut dd = dst; let mut nn = n;
                    let mut pp = [&mut ss as *mut _ as *mut c_void, &mut dd as *mut _ as *mut c_void, &mut nn as *mut _ as *mut c_void];
                    let gx = (((n as usize) * 128 + 255) / 256) as u32;
                    unsafe { r.kernels.pack_fp16_k2048_hmma_m8.launch((gx, 1, 1), (256, 1, 1), 0, &r.stream, &mut pp)?; }
                }
                for (src, dst, n, k) in [
                    (lw.attn_conv_proj_w.as_ref().unwrap().ptr, lw.attn_conv_proj_packed.ptr, 512i32, H_DIM as i32),
                    (lw.mlp_conv_proj_w.as_ref().unwrap().ptr, lw.mlp_conv_proj_packed.ptr, 512i32, H_DIM as i32),
                    (lw.o_w.as_ref().unwrap().ptr, lw.o_packed.ptr, H_DIM as i32, 1024i32),
                    (lw.down_w.as_ref().unwrap().ptr, lw.down_packed.ptr, H_DIM as i32, crate::dflash::DF_I_LOCAL as i32),
                ] {
                    let mut ss = src; let mut dd = dst; let mut nn = n; let mut kk = k;
                    let mut pp = [&mut ss as *mut _ as *mut c_void, &mut dd as *mut _ as *mut c_void, &mut nn as *mut _ as *mut c_void, &mut kk as *mut _ as *mut c_void];
                    let gx = (((n as usize) * ((k as usize) >> 4) + 255) / 256) as u32;
                    unsafe { r.kernels.pack_fp16_hmma_m8.launch((gx, 1, 1), (256, 1, 1), 0, &r.stream, &mut pp)?; }
                }
            }
            {
                let mut ss = w.sel_hidden_proj_w.as_ref().unwrap().ptr;
                let mut dd = w.sel_hidden_proj_packed.ptr;
                let mut nn = crate::dflash::DF_SEL_RANK as i32;
                let mut pp = [&mut ss as *mut _ as *mut c_void, &mut dd as *mut _ as *mut c_void, &mut nn as *mut _ as *mut c_void];
                let gx = (((nn as usize) * 128 + 255) / 256) as u32;
                unsafe { r.kernels.pack_fp16_k2048_hmma_m8.launch((gx, 1, 1), (256, 1, 1), 0, &r.stream, &mut pp)?; }
            }
            r.stream.sync()?;
            // Free all 31 unpacked weight buffers now that HMMA-packed copies are committed!
            for lw in &mut w.layers {
                lw.attn_conv_proj_w = None;
                lw.qkv_w = None;
                lw.o_w = None;
                lw.mlp_conv_proj_w = None;
                lw.gate_up_w = None;
                lw.down_w = None;
            }
            w.sel_hidden_proj_w = None;
            let sr = crate::dflash::DFlashScratch::alloc(&r.ctx, &r.stream)?;
            r.stream.sync()?;
            Ok((w, sr))
        };
        let r0 = &self.r0;
        let r1 = &self.r1;
        let (res0, res1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(|| pack_and_prune(r0, 0));
            let h1 = sc.spawn(|| pack_and_prune(r1, 1));
            (h0.join().unwrap(), h1.join().unwrap())
        });
        let (w0, sr0) = res0?;
        let (w1, sr1) = res1?;
        let p0v = sr0.tk_peer_vals.ptr; let p0i = sr0.tk_peer_ids.ptr; let p0r = sr0.peer_row_scales.ptr;
        let p1v = sr1.tk_peer_vals.ptr; let p1i = sr1.tk_peer_ids.ptr; let p1r = sr1.peer_row_scales.ptr;
        self.r0.dflash = Some(crate::dflash::DFlashRankState {
            weights: w0, scratch: sr0, peer_tk_vals_ptr: p1v, peer_tk_ids_ptr: p1i, peer_row_scales_ptr: p1r,
        });
        self.r1.dflash = Some(crate::dflash::DFlashRankState {
            weights: w1, scratch: sr1, peer_tk_vals_ptr: p0v, peer_tk_ids_ptr: p0i, peer_row_scales_ptr: p0r,
        });
        Ok(())
    }

    pub fn dflash_push_context(&mut self, ctx_positions: &[i32]) -> Result<(), String> {
        let nc = ctx_positions.len() as i32;
        if nc <= 0 { return Ok(()); }
        let r0 = &self.r0;
        let r1 = &self.r1;
        let (a, b) = std::thread::scope(|sc| {
            let h0 = sc.spawn(|| -> Result<(), String> {
                r0.ctx.bind()?;
                let df = r0.dflash.as_ref().ok_or("dflash not loaded")?;
                df.scratch.ctx_pos.copy_from_host_async(ctx_positions, &r0.stream)?;
                crate::dflash::enqueue_push_context(&r0.kernels, &r0.stream, df, nc)?;
                r0.stream.sync()
            });
            let h1 = sc.spawn(|| -> Result<(), String> {
                r1.ctx.bind()?;
                let df = r1.dflash.as_ref().ok_or("dflash not loaded")?;
                df.scratch.ctx_pos.copy_from_host_async(ctx_positions, &r1.stream)?;
                crate::dflash::enqueue_push_context(&r1.kernels, &r1.stream, df, nc)?;
                r1.stream.sync()
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        a?; b?;
        Ok(())
    }

    pub fn dflash_propose(&mut self, anchor_tok: i32, q_pos0: i32, k_steps: usize, is_causal: i32) -> Result<Vec<i32>, String> {
        let m = (k_steps + 1) as i32;
        let mut q_toks = vec![crate::dflash::DF_MASK_TOKEN_ID; m as usize];
        q_toks[0] = anchor_tok;
        let anchor_arr = [anchor_tok];
        let r0 = &mut self.r0;
        let r1 = &mut self.r1;
        let q_toks_sl = q_toks.as_slice();
        let bar = Arc::new(Barrier::new(2));
        let b0 = bar.clone();
        let (a, b) = std::thread::scope(|sc| {
            let h0 = sc.spawn(move || -> Result<(), String> {
                r0.ctx.bind()?;
                let df = r0.dflash.as_ref().ok_or("dflash not loaded")?;
                df.scratch.q_tok_ids.copy_from_host_async(q_toks_sl, &r0.stream)?;
                df.scratch.anchor_id.copy_from_host_async(&anchor_arr, &r0.stream)?;
                df.scratch.q_pos0_dev.copy_from_host_async(&[q_pos0], &r0.stream)?;
                b0.wait();
                crate::dflash::enqueue_propose(
                    &r0.kernels, &r0.stream, df,
                    r0.weights.embed_w.ptr, r0.weights.lm_head_w.ptr, r0.weights.vocab_start as i32,
                    r0.scratch.peer_recv_blk.ptr, r0.peer_recv_blk_ptr,
                    r0.scratch.peer_flag.ptr, r0.peer_flag_ptr,
                    &mut r0.seq_counter, q_pos0, m, k_steps as i32, is_causal,
                )?;
                r0.stream.sync()
            });
            let h1 = sc.spawn(move || -> Result<(), String> {
                r1.ctx.bind()?;
                let df = r1.dflash.as_ref().ok_or("dflash not loaded")?;
                df.scratch.q_tok_ids.copy_from_host_async(q_toks_sl, &r1.stream)?;
                df.scratch.anchor_id.copy_from_host_async(&anchor_arr, &r1.stream)?;
                df.scratch.q_pos0_dev.copy_from_host_async(&[q_pos0], &r1.stream)?;
                bar.wait();
                crate::dflash::enqueue_propose(
                    &r1.kernels, &r1.stream, df,
                    r1.weights.embed_w.ptr, r1.weights.lm_head_w.ptr, r1.weights.vocab_start as i32,
                    r1.scratch.peer_recv_blk.ptr, r1.peer_recv_blk_ptr,
                    r1.scratch.peer_flag.ptr, r1.peer_flag_ptr,
                    &mut r1.seq_counter, q_pos0, m, k_steps as i32, is_causal,
                )?;
                r1.stream.sync()
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        a?; b?;
        let mut drafts = vec![0i32; k_steps];
        self.r0.ctx.bind()?;
        self.r0.dflash.as_ref().unwrap().scratch.draft_ids.copy_to_host(&mut drafts)?;
        Ok(drafts)
    }

    fn upload_step_inputs(
        r: &RankState,
        tokens: &[i32],
        start_pos: i32,
        prev_ctx: [i32; 2],
    ) -> Result<(), String> {
        let m = tokens.len() as i32;
        let pos_vec: Vec<i32> = (0..m).map(|i| start_pos + i).collect();
        let slots: Vec<i64> = pos_vec.iter().map(|&p| p as i64).collect();
        let cslots: Vec<i64> = pos_vec.iter().map(|&p| if (p & 3) == 3 { (p >> 2) as i64 } else { -1 }).collect();
        let q2s = vec![0i32; m as usize];
        let qsl = [0i32, m];
        let bt = [0i32; 32];
        r.scratch.tok_ids.copy_from_host_async(tokens, &r.stream)?;
        r.scratch.positions.copy_from_host_async(&pos_vec, &r.stream)?;
        r.scratch.slot_map.copy_from_host_async(&slots, &r.stream)?;
        r.scratch.comp_slot_map.copy_from_host_async(&cslots, &r.stream)?;
        r.scratch.q_to_seq.copy_from_host_async(&q2s, &r.stream)?;
        r.scratch.qsl.copy_from_host_async(&qsl, &r.stream)?;
        r.scratch.ngram_ctx.copy_from_host_async(&prev_ctx, &r.stream)?;
        r.scratch.qsa_block_table.copy_from_host_async(&bt, &r.stream)?;
        Ok(())
    }

    fn forward_tokens_mode(
        &mut self,
        tokens: &[i32],
        start_pos: i32,
        prev_ctx: [i32; 2],
        save_snaps: bool,
        capture_aux: bool,
    ) -> Result<Vec<i32>, String> {
        let m = tokens.len() as i32;
        let ple_ptr = self.ple_uva.as_ref().unwrap().dev_ptr;
        let r0 = &mut self.r0;
        let r1 = &mut self.r1;
        let bar = Arc::new(Barrier::new(2));
        let b0 = bar.clone();
        let (a, b) = std::thread::scope(|sc| {
            let h0 = sc.spawn(move || -> Result<(), String> {
                r0.ctx.bind()?;
                Self::upload_step_inputs(r0, tokens, start_pos, prev_ctx)?;
                b0.wait();
                r0.enqueue_forward_m8_inner(ple_ptr, m, false, save_snaps, capture_aux)?;
                r0.stream.sync()
            });
            let h1 = sc.spawn(move || -> Result<(), String> {
                r1.ctx.bind()?;
                Self::upload_step_inputs(r1, tokens, start_pos, prev_ctx)?;
                bar.wait();
                r1.enqueue_forward_m8_inner(ple_ptr, m, false, save_snaps, capture_aux)?;
                r1.stream.sync()
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        a?; b?;
        let mut out = vec![0i32; m as usize];
        self.r0.ctx.bind()?;
        self.r0.scratch.out_tok_ids.copy_to_host(&mut out)?;
        Ok(out)
    }

    pub fn reset_peer_flags(&mut self) -> Result<(), String> {
        self.r0.ctx.bind()?;
        self.r0.scratch.peer_flag.zero_async(&self.r0.stream)?;
        self.r0.scratch.hc_down_cnt.zero_async(&self.r0.stream)?;
        self.r0.scratch.moe_w2_gdone.zero_async(&self.r0.stream)?;
        self.r0.seq_counter = 0;
        self.r1.ctx.bind()?;
        self.r1.scratch.peer_flag.zero_async(&self.r1.stream)?;
        self.r1.scratch.hc_down_cnt.zero_async(&self.r1.stream)?;
        self.r1.scratch.moe_w2_gdone.zero_async(&self.r1.stream)?;
        self.r1.seq_counter = 0;
        self.r0.ctx.bind()?;
        self.r0.stream.sync()?;
        self.r1.ctx.bind()?;
        self.r1.stream.sync()?;
        Ok(())
    }

    pub fn generate_greedy_spec(
        &mut self,
        prompt: &[i32],
        max_new_tokens: usize,
        k_steps: usize,
        use_graph: bool,
        is_causal: i32,
    ) -> Result<(Vec<i32>, SpecStats), String> {
        self.generate_greedy_spec_trace(prompt, max_new_tokens, k_steps, use_graph, is_causal, false)
    }

    pub fn generate_greedy_spec_trace(
        &mut self,
        prompt: &[i32],
        max_new_tokens: usize,
        k_steps: usize,
        use_graph: bool,
        is_causal: i32,
        trace_draft: bool,
    ) -> Result<(Vec<i32>, SpecStats), String> {
        assert!(k_steps >= 1 && k_steps <= 7);
        self.reset()?;
        if let Some(df) = &self.r0.dflash { self.r0.ctx.bind()?; df.scratch.reset(&self.r0.stream)?; self.r0.stream.sync()?; }
        if let Some(df) = &self.r1.dflash { self.r1.ctx.bind()?; df.scratch.reset(&self.r1.stream)?; self.r1.stream.sync()?; }

        // Optional: capture CUDA graphs for target verify (M = k_steps + 1, save_snaps=true, capture_aux=true)
        let m_ver = (k_steps + 1) as i32;
        let ple_ptr = self.ple_uva.as_ref().unwrap().dev_ptr;
        let graphs = if use_graph {
            // Warmup dummy inputs (all pos=0, will reset after capture)
            let dummy = vec![100i32; m_ver as usize];
            self.r0.ctx.bind()?; Self::upload_step_inputs(&self.r0, &dummy, 0, [EOS_TOKEN_ID, EOS_TOKEN_ID])?;
            self.r1.ctx.bind()?; Self::upload_step_inputs(&self.r1, &dummy, 0, [EOS_TOKEN_ID, EOS_TOKEN_ID])?;
            self.reset_peer_flags()?;
            let r0 = &mut self.r0;
            let r1 = &mut self.r1;
            let (g0, g1) = std::thread::scope(|sc| {
                let h0 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r0.ctx.bind()?;
                    r0.stream.begin_capture()?;
                    r0.enqueue_forward_m8_inner(ple_ptr, m_ver, false, true, true)?;
                    r0.stream.end_capture()
                });
                let h1 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r1.ctx.bind()?;
                    r1.stream.begin_capture()?;
                    r1.enqueue_forward_m8_inner(ple_ptr, m_ver, false, true, true)?;
                    r1.stream.end_capture()
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            let (g0, g1) = (g0?, g1?);
            self.reset_peer_flags()?;
            let r0 = &mut self.r0;
            let r1 = &mut self.r1;
            let (dg0, dg1) = std::thread::scope(|sc| {
                let h0 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r0.ctx.bind()?;
                    let df = r0.dflash.as_ref().ok_or("dflash not loaded")?;
                    df.scratch.q_pos0_dev.copy_from_host_async(&[0i32], &r0.stream)?;
                    r0.stream.sync()?;
                    r0.stream.begin_capture()?;
                    crate::dflash::enqueue_propose(
                        &r0.kernels, &r0.stream, df,
                        r0.weights.embed_w.ptr, r0.weights.lm_head_w.ptr, r0.weights.vocab_start as i32,
                        r0.scratch.peer_recv_blk.ptr, r0.peer_recv_blk_ptr,
                        r0.scratch.peer_flag.ptr, r0.peer_flag_ptr,
                        &mut r0.seq_counter, 0, m_ver, k_steps as i32, is_causal,
                    )?;
                    r0.stream.end_capture()
                });
                let h1 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r1.ctx.bind()?;
                    let df = r1.dflash.as_ref().ok_or("dflash not loaded")?;
                    df.scratch.q_pos0_dev.copy_from_host_async(&[0i32], &r1.stream)?;
                    r1.stream.sync()?;
                    r1.stream.begin_capture()?;
                    crate::dflash::enqueue_propose(
                        &r1.kernels, &r1.stream, df,
                        r1.weights.embed_w.ptr, r1.weights.lm_head_w.ptr, r1.weights.vocab_start as i32,
                        r1.scratch.peer_recv_blk.ptr, r1.peer_recv_blk_ptr,
                        r1.scratch.peer_flag.ptr, r1.peer_flag_ptr,
                        &mut r1.seq_counter, 0, m_ver, k_steps as i32, is_causal,
                    )?;
                    r1.stream.end_capture()
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            let (dg0, dg1) = (dg0?, dg1?);
            self.reset()?;
            if let Some(df) = &self.r0.dflash { self.r0.ctx.bind()?; df.scratch.reset(&self.r0.stream)?; self.r0.stream.sync()?; }
            if let Some(df) = &self.r1.dflash { self.r1.ctx.bind()?; df.scratch.reset(&self.r1.stream)?; self.r1.stream.sync()?; }
            Some((g0, g1, dg0, dg1))
        } else {
            None
        };

        // 1. Prefill prompt in chunk-8 steps with aux_tap enabled -> push context KV!
        let t0 = Instant::now();
        let mut prev_ctx = [EOS_TOKEN_ID, EOS_TOKEN_ID];
        let mut pos = 0i32;
        let mut bonus_tok = 0i32;
        let mut i = 0usize;
        while i < prompt.len() {
            let end = (i + 8).min(prompt.len());
            let chunk = &prompt[i..end];
            let out = self.forward_tokens_mode(chunk, pos, prev_ctx, false, true)?;
            let cpos: Vec<i32> = (0..chunk.len() as i32).map(|j| pos + j).collect();
            self.dflash_push_context(&cpos)?;
            bonus_tok = *out.last().unwrap();
            let len = chunk.len();
            prev_ctx = if len >= 2 { [chunk[len - 2], chunk[len - 1]] } else { [prev_ctx[1], chunk[0]] };
            pos += len as i32;
            i = end;
        }
        let ttft_ms = t0.elapsed().as_secs_f32() * 1000.0;

        let mut generated = vec![bonus_tok];
        if max_new_tokens <= 1 {
            let st = SpecStats { ttft_ms, decode_ms: 0.0, tok_per_s: 0.0, rounds: 0, total_accepted: 0, mean_al: 0.0, avg_target_ms: 0.0, avg_draft_ms: 0.0, avg_commit_ms: 0.0 };
            if let Some((g0, g1, dg0, dg1)) = graphs { self.r0.ctx.bind()?; drop(g0); drop(dg0); self.r1.ctx.bind()?; drop(g1); drop(dg1); }
            return Ok((generated, st));
        }

        // 2. Speculative decode loop
        let td = Instant::now();
        let mut rounds = 0usize;
        let mut total_acc = 0usize;
        let mut sum_tgt_ms = 0.0f32;
        let mut sum_dft_ms = 0.0f32;
        let mut sum_cmt_ms = 0.0f32;

        if use_graph { self.reset_peer_flags()?; }
        if let Some((ref g0, ref g1, ref dg0, ref dg1)) = graphs {
            enum SpecCmd {
                Draft { bonus: i32, pos: i32 },
                Verify { toks: [i32; 8], len: usize, pos: i32, prev_ctx: [i32; 2] },
                CommitPush { matched: usize, pos: i32, n_acc: usize },
                Stop,
            }
            let cmd = std::sync::Mutex::new(SpecCmd::Stop);
            let b_start = Barrier::new(2);
            let b_p2p = Barrier::new(2);
            let b_done = Barrier::new(2);
            let r0 = &self.r0;
            let r1 = &self.r1;
            let cmd_ref = &cmd;
            let bs_ref = &b_start;
            let bp_ref = &b_p2p;
            let bd_ref = &b_done;

            let mut gen_res: Result<(), String> = Ok(());
            std::thread::scope(|sc| {
                let h1 = sc.spawn(move || -> Result<(), String> {
                    r1.ctx.bind()?;
                    let df1 = r1.dflash.as_ref().unwrap();
                    loop {
                        bs_ref.wait();
                        let action = match *cmd_ref.lock().unwrap() {
                            SpecCmd::Draft { bonus, pos } => (0u8, bonus, pos, [0i32; 8], 0usize, [0i32; 2], 0usize, 0usize),
                            SpecCmd::Verify { toks, len, pos, prev_ctx } => (1u8, 0, pos, toks, len, prev_ctx, 0usize, 0usize),
                            SpecCmd::CommitPush { matched, pos, n_acc } => (2u8, 0, pos, [0i32; 8], 0usize, [0i32; 2], matched, n_acc),
                            SpecCmd::Stop => break,
                        };
                        match action.0 {
                            0 => {
                                let mut q_toks = [crate::dflash::DF_MASK_TOKEN_ID; 8];
                                q_toks[0] = action.1;
                                df1.scratch.q_tok_ids.copy_from_host_async(&q_toks[..m_ver as usize], &r1.stream)?;
                                df1.scratch.anchor_id.copy_from_host_async(&[action.1], &r1.stream)?;
                                df1.scratch.q_pos0_dev.copy_from_host_async(&[action.2], &r1.stream)?;
                                dg1.launch(&r1.stream)?;
                                r1.stream.sync()?;
                                bd_ref.wait();
                            }
                            1 => {
                                r1.scratch.peer_flag.zero_async(&r1.stream)?;
                                Self::upload_step_inputs(r1, &action.3[..action.4], action.2, action.5)?;
                                r1.stream.sync()?;
                                bp_ref.wait();
                                g1.launch(&r1.stream)?;
                                r1.stream.sync()?;
                                bd_ref.wait();
                            }
                            _ => {
                                let cpos: [i32; 8] = [action.2, action.2 + 1, action.2 + 2, action.2 + 3, action.2 + 4, action.2 + 5, action.2 + 6, action.2 + 7];
                                r1.scratch.peer_flag.zero_async(&r1.stream)?;
                                r1.commit_spec_state(0, action.6)?;
                                df1.scratch.ctx_pos.copy_from_host_async(&cpos[..action.7], &r1.stream)?;
                                crate::dflash::enqueue_push_context(&r1.kernels, &r1.stream, df1, action.7 as i32)?;
                                r1.stream.sync()?;
                                bd_ref.wait();
                            }
                        }
                    }
                    Ok(())
                });

                gen_res = (|| -> Result<(), String> {
                    r0.ctx.bind()?;
                    let df0 = r0.dflash.as_ref().unwrap();
                    let mut drafts_buf = [0i32; 8];
                    let mut tgt_buf = [0i32; 8];
                    while generated.len() < max_new_tokens {
                        // 1. Draft
                        let t_d = Instant::now();
                        *cmd_ref.lock().unwrap() = SpecCmd::Draft { bonus: bonus_tok, pos };
                        bs_ref.wait();
                        let mut q_toks = [crate::dflash::DF_MASK_TOKEN_ID; 8];
                        q_toks[0] = bonus_tok;
                        df0.scratch.q_tok_ids.copy_from_host_async(&q_toks[..m_ver as usize], &r0.stream)?;
                        df0.scratch.anchor_id.copy_from_host_async(&[bonus_tok], &r0.stream)?;
                        df0.scratch.q_pos0_dev.copy_from_host_async(&[pos], &r0.stream)?;
                        dg0.launch(&r0.stream)?;
                        r0.stream.sync()?;
                        bd_ref.wait();
                        df0.scratch.draft_ids.copy_to_host(&mut drafts_buf[..k_steps])?;
                        sum_dft_ms += t_d.elapsed().as_secs_f32() * 1000.0;

                        // 2. Verify
                        let t_t = Instant::now();
                        let mut vtoks = [0i32; 8];
                        vtoks[0] = bonus_tok;
                        vtoks[1..1 + k_steps].copy_from_slice(&drafts_buf[..k_steps]);
                        *cmd_ref.lock().unwrap() = SpecCmd::Verify { toks: vtoks, len: k_steps + 1, pos, prev_ctx };
                        bs_ref.wait();
                        r0.scratch.peer_flag.zero_async(&r0.stream)?;
                        Self::upload_step_inputs(r0, &vtoks[..k_steps + 1], pos, prev_ctx)?;
                        r0.stream.sync()?;
                        bp_ref.wait();
                        g0.launch(&r0.stream)?;
                        r0.stream.sync()?;
                        bd_ref.wait();
                        r0.scratch.out_tok_ids.copy_to_host(&mut tgt_buf[..k_steps + 1])?;
                        sum_tgt_ms += t_t.elapsed().as_secs_f32() * 1000.0;

                        let mut matched = 0usize;
                        while matched < k_steps && tgt_buf[matched] == drafts_buf[matched] {
                            matched += 1;
                        }
                        let n_acc = matched + 1;
                        for j in 0..n_acc {
                            if generated.len() < max_new_tokens {
                                generated.push(tgt_buf[j]);
                            }
                        }
                        if trace_draft && rounds < 8 {
                            eprintln!("  [TRACE r={rounds} pos={pos}] anchor={bonus_tok} drafts={:?} target={:?} matched={matched}", &drafts_buf[..k_steps], &tgt_buf[..n_acc]);
                        }
                        rounds += 1;
                        total_acc += n_acc;

                        // 3. Commit + push_context
                        let t_c = Instant::now();
                        *cmd_ref.lock().unwrap() = SpecCmd::CommitPush { matched, pos, n_acc };
                        bs_ref.wait();
                        let cpos: [i32; 8] = [pos, pos + 1, pos + 2, pos + 3, pos + 4, pos + 5, pos + 6, pos + 7];
                        r0.scratch.peer_flag.zero_async(&r0.stream)?;
                        r0.commit_spec_state(0, matched)?;
                        df0.scratch.ctx_pos.copy_from_host_async(&cpos[..n_acc], &r0.stream)?;
                        crate::dflash::enqueue_push_context(&r0.kernels, &r0.stream, df0, n_acc as i32)?;
                        r0.stream.sync()?;
                        bd_ref.wait();
                        sum_cmt_ms += t_c.elapsed().as_secs_f32() * 1000.0;

                        prev_ctx = if n_acc >= 2 {
                            [vtoks[n_acc - 2], vtoks[n_acc - 1]]
                        } else {
                            [prev_ctx[1], vtoks[0]]
                        };
                        pos += n_acc as i32;
                        bonus_tok = tgt_buf[matched];
                    }
                    *cmd_ref.lock().unwrap() = SpecCmd::Stop;
                    bs_ref.wait();
                    Ok(())
                })();
                let r1_res = h1.join().unwrap();
                if gen_res.is_ok() { r1_res } else { Ok(()) }
            })?;
            gen_res?;
        } else {
            while generated.len() < max_new_tokens {
                let t_d = Instant::now();
                let drafts = self.dflash_propose(bonus_tok, pos, k_steps, is_causal)?;
                sum_dft_ms += t_d.elapsed().as_secs_f32() * 1000.0;

                let mut verify_toks = Vec::with_capacity(k_steps + 1);
                verify_toks.push(bonus_tok);
                verify_toks.extend_from_slice(&drafts);

                let t_t = Instant::now();
                let target_next = self.forward_tokens_mode(&verify_toks, pos, prev_ctx, true, true)?;
                sum_tgt_ms += t_t.elapsed().as_secs_f32() * 1000.0;

                let mut matched = 0usize;
                while matched < k_steps && target_next[matched] == drafts[matched] {
                    matched += 1;
                }
                let n_acc = matched + 1;
                for j in 0..n_acc {
                    if generated.len() < max_new_tokens {
                        generated.push(target_next[j]);
                    }
                }
                if trace_draft && rounds < 8 {
                    eprintln!("  [TRACE r={rounds} pos={pos}] anchor={bonus_tok} drafts={drafts:?} target={:?} matched={matched}", &target_next[..n_acc]);
                }
                rounds += 1;
                total_acc += n_acc;

                let t_c = Instant::now();
                let cpos: Vec<i32> = (0..n_acc as i32).map(|j| pos + j).collect();
                let cp_sl = cpos.as_slice();
                let nc = n_acc as i32;
                let r0 = &self.r0;
                let r1 = &self.r1;
                let (a, b) = std::thread::scope(|sc| {
                    let h0 = sc.spawn(|| -> Result<(), String> {
                        r0.ctx.bind()?; r0.commit_spec_state(0, matched)?;
                        let df = r0.dflash.as_ref().unwrap();
                        df.scratch.ctx_pos.copy_from_host_async(cp_sl, &r0.stream)?;
                        crate::dflash::enqueue_push_context(&r0.kernels, &r0.stream, df, nc)?;
                        r0.stream.sync()
                    });
                    let h1 = sc.spawn(|| -> Result<(), String> {
                        r1.ctx.bind()?; r1.commit_spec_state(0, matched)?;
                        let df = r1.dflash.as_ref().unwrap();
                        df.scratch.ctx_pos.copy_from_host_async(cp_sl, &r1.stream)?;
                        crate::dflash::enqueue_push_context(&r1.kernels, &r1.stream, df, nc)?;
                        r1.stream.sync()
                    });
                    (h0.join().unwrap(), h1.join().unwrap())
                });
                a?; b?;
                sum_cmt_ms += t_c.elapsed().as_secs_f32() * 1000.0;

                prev_ctx = if n_acc >= 2 {
                    [verify_toks[n_acc - 2], verify_toks[n_acc - 1]]
                } else {
                    [prev_ctx[1], verify_toks[0]]
                };
                pos += n_acc as i32;
                bonus_tok = target_next[matched];
            }
        }

        let decode_ms = td.elapsed().as_secs_f32() * 1000.0;
        let gen_decode = (generated.len().saturating_sub(1)) as f32;
        let r_f = rounds.max(1) as f32;
        let stats = SpecStats {
            ttft_ms,
            decode_ms,
            tok_per_s: gen_decode * 1000.0 / decode_ms.max(0.001),
            rounds,
            total_accepted: total_acc,
            mean_al: total_acc as f32 / r_f,
            avg_target_ms: sum_tgt_ms / r_f,
            avg_draft_ms: sum_dft_ms / r_f,
            avg_commit_ms: sum_cmt_ms / r_f,
        };
        if let Some((g0, g1, dg0, dg1)) = graphs {
            self.r0.ctx.bind()?; drop(g0); drop(dg0);
            self.r1.ctx.bind()?; drop(g1); drop(dg1);
        }
        Ok((generated, stats))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PendingDFlashPush {
    pub slot: usize,
    pub start_pos: i32,
    pub m: i32,
    pub from_m8: bool,
}

impl Tp2Engine {

    // ==================== PHASE 4C: Prefix Cache, Continuous Batching, Sampled DFlash2 ====================

    pub fn init_prefix_cache(&mut self, max_state_slots: usize) -> Result<(), String> {
        let with_df = self.r0.dflash.is_some() && self.r1.dflash.is_some();
        let p0 = crate::prefix_cache::RankStatePool::alloc(&self.r0.ctx, &self.r0.stream, max_state_slots, with_df)?;
        self.r0.stream.sync()?;
        let p1 = crate::prefix_cache::RankStatePool::alloc(&self.r1.ctx, &self.r1.stream, max_state_slots, with_df)?;
        self.r1.stream.sync()?;
        self.r0.state_pool = Some(p0);
        self.r1.state_pool = Some(p1);
        self.prefix_cache = Some(crate::prefix_cache::PrefixCache::new(self.num_kv_blocks, max_state_slots));
        self.r0.ctx.bind()?;
        let (f0, _) = self.r0.ctx.mem_info()?;
        self.r1.ctx.bind()?;
        let (f1, _) = self.r1.ctx.mem_info()?;
        eprintln!(
            "[PrefixCache] initialized {max_state_slots} state slots, {} KV blocks | VRAM free GPU0={:.2} GiB GPU1={:.2} GiB",
            self.num_kv_blocks, f0 as f64 / 1e9, f1 as f64 / 1e9
        );
        Ok(())
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        self.r0.ctx.bind()?;
        self.r0.reset_slot(slot, &self.r0.stream)?;
        self.r1.ctx.bind()?;
        self.r1.reset_slot(slot, &self.r1.stream)?;
        Ok(())
    }

    fn save_dflash_kv_slot(&mut self, slot: usize, pool_idx: usize) -> Result<(), String> {
        let Some(pool) = self.r0.state_pool.as_ref() else { return Ok(()); };
        let Some(df) = self.r0.dflash.as_ref() else { return Ok(()); };
        self.r0.ctx.bind()?;
        pool.save_dflash_kv(pool_idx, df.scratch.kv_ptr_for_slot(slot), &self.r0.stream)?;
        if let (Some(pool1), Some(df1)) = (self.r1.state_pool.as_ref(), self.r1.dflash.as_ref()) {
            self.r1.ctx.bind()?;
            pool1.save_dflash_kv(pool_idx, df1.scratch.kv_ptr_for_slot(slot), &self.r1.stream)?;
        }
        Ok(())
    }

    fn restore_dflash_kv_slot(&mut self, slot: usize, pool_idx: usize) -> Result<(), String> {
        let Some(pool) = self.r0.state_pool.as_ref() else { return Ok(()); };
        let Some(df) = self.r0.dflash.as_ref() else { return Ok(()); };
        self.r0.ctx.bind()?;
        pool.restore_dflash_kv(pool_idx, df.scratch.kv_ptr_for_slot(slot), &self.r0.stream)?;
        if let (Some(pool1), Some(df1)) = (self.r1.state_pool.as_ref(), self.r1.dflash.as_ref()) {
            self.r1.ctx.bind()?;
            pool1.restore_dflash_kv(pool_idx, df1.scratch.kv_ptr_for_slot(slot), &self.r1.stream)?;
        }
        Ok(())
    }

    fn save_slot_state(&mut self, slot: usize, pool_idx: usize) -> Result<(), String> {
        self.r0.ctx.bind()?;
        if let Some(pool) = &self.r0.state_pool {
            pool.save_slot_to_pool(&self.r0.kernels, &self.r0.scratch, slot, pool_idx, &self.r0.stream)?;
        }
        self.r1.ctx.bind()?;
        if let Some(pool) = &self.r1.state_pool {
            pool.save_slot_to_pool(&self.r1.kernels, &self.r1.scratch, slot, pool_idx, &self.r1.stream)?;
        }
        Ok(())
    }

    fn restore_slot_state(&mut self, pool_idx: usize, slot: usize) -> Result<(), String> {
        self.r0.ctx.bind()?;
        if let Some(pool) = &self.r0.state_pool {
            pool.restore_pool_to_slot(&self.r0.kernels, &self.r0.scratch, pool_idx, slot, &self.r0.stream)?;
        }
        self.r1.ctx.bind()?;
        if let Some(pool) = &self.r1.state_pool {
            pool.restore_pool_to_slot(&self.r1.kernels, &self.r1.scratch, pool_idx, slot, &self.r1.stream)?;
        }
        Ok(())
    }

    fn copy_partial_kv(&mut self, src_blk: i32, dst_blk: i32, tail_len: usize) -> Result<(), String> {
        self.r0.ctx.bind()?;
        crate::prefix_cache::RankStatePool::copy_partial_kv_block(&self.r0.scratch, src_blk, dst_blk, tail_len, &self.r0.stream)?;
        self.r1.ctx.bind()?;
        crate::prefix_cache::RankStatePool::copy_partial_kv_block(&self.r1.scratch, src_blk, dst_blk, tail_len, &self.r1.stream)?;
        Ok(())
    }

    pub fn release_blocks(&mut self, bt: &[i32]) {
        if let Some(pc) = self.prefix_cache.as_mut() {
            for &b in bt {
                if b >= 0 { pc.dec_ref(b); }
            }
        }
    }

    pub fn ensure_kv_block(&mut self, bt: &mut [i32; 32], pos: usize) -> Result<(), String> {
        let bidx = pos / QSA_BLOCK_SIZE;
        if bidx >= 32 {
            return Err(format!("pos {pos} exceeds max_blocks=32 (131072 tok)"));
        }
        if bt[bidx] < 0 {
            let blk = if let Some(pc) = self.prefix_cache.as_mut() {
                pc.alloc_block()?
            } else {
                bidx as i32
            };
            bt[bidx] = blk;
        }
        Ok(())
    }

    /// Slot-aware prefill for a single segment of tokens starting at `start_pos` using `block_table`.
    /// Returns greedy argmax next token after the final token when `compute_last_argmax == true`.
    pub fn prefill_tokens_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        start_pos: i32,
        prev_ctx: [i32; 2],
        bt: &[i32; 32],
        compute_last_argmax: bool,
        compute_last_logits_f16: bool,
    ) -> Result<(i32, [i32; 2]), String> {
        self.prefill_tokens_slot_ex(slot, tokens, start_pos, prev_ctx, bt, compute_last_argmax, compute_last_logits_f16, false)
    }

    pub fn prefill_tokens_slot_ex(
        &mut self,
        slot: usize,
        tokens: &[i32],
        start_pos: i32,
        prev_ctx: [i32; 2],
        bt: &[i32; 32],
        compute_last_argmax: bool,
        compute_last_logits_f16: bool,
        capture_aux: bool,
    ) -> Result<(i32, [i32; 2]), String> {
        self.prefill_tokens_slot_cancel(slot, tokens, start_pos, prev_ctx, bt, compute_last_argmax, compute_last_logits_f16, capture_aux, || false)
    }

    /// Pre-capture small-M prefill CUDA graphs (`m = 1..=8`, dense greedy + sampled) at server startup
    /// so the very first `N = 1..8` request never incurs a cold ~250ms graph capture stall.
    pub fn warmup_prefill_m8_graphs(&mut self) -> Result<(), String> {
        let ple_ptr = self.ple_uva.as_ref().unwrap().dev_ptr;
        let has_df = self.r0.dflash.is_some();
        let aux_modes: &[bool] = if has_df { &[true, false] } else { &[false] };
        for &chunk_aux in aux_modes {
            for &do_log in &[false, true] {
                for m in 1..=8i32 {
                    let key = (m, false, do_log, chunk_aux);
                    if self.r0.prefill_m8_graphs.contains_key(&key)
                        && self.r1.prefill_m8_graphs.contains_key(&key)
                    {
                        continue;
                    }
                    self.r0.seq_counter = 0;
                    self.r1.seq_counter = 0;
                    let r0 = &mut self.r0;
                    let r1 = &mut self.r1;
                    let (g0, g1) = std::thread::scope(|sc| {
                        let h0 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                            r0.ctx.bind()?;
                            r0.stream.sync()?;
                            r0.stream.begin_capture()?;
                            r0.enqueue_forward_m8_batch(ple_ptr, 1, m, false, false, chunk_aux, true, false, do_log)?;
                            r0.stream.end_capture()
                        });
                        let h1 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                            r1.ctx.bind()?;
                            r1.stream.sync()?;
                            r1.stream.begin_capture()?;
                            r1.enqueue_forward_m8_batch(ple_ptr, 1, m, false, false, chunk_aux, true, false, do_log)?;
                            r1.stream.end_capture()
                        });
                        (h0.join().unwrap(), h1.join().unwrap())
                    });
                    self.r0.prefill_m8_graphs.insert(key, g0?);
                    self.r1.prefill_m8_graphs.insert(key, g1?);
                }
            }
        }
        self.reset()
    }

    pub fn flush_pending_dflash_push(&mut self, push: Option<PendingDFlashPush>) -> Result<(), String> {
        let Some(p) = push else { return Ok(()); };
        let r0 = &self.r0;
        let r1 = &self.r1;
        let (e0, e1) = std::thread::scope(|sc| {
            let run_r = |r: &RankState| -> Result<(), String> {
                r.ctx.bind()?;
                if let Some(df) = &r.dflash {
                    if p.from_m8 {
                        crate::dflash::enqueue_push_context_from_ptr_kv(
                            &r.kernels, &r.stream, df, df.scratch.kv_ptr_for_slot(p.slot),
                            df.scratch.aux_tap_buf.ptr, 0, p.start_pos, p.m,
                        )?;
                    } else {
                        crate::dflash::enqueue_push_context_prefill_kv(
                            &r.kernels, &r.stream, df, df.scratch.kv_ptr_for_slot(p.slot), p.start_pos, p.m,
                        )?;
                    }
                    r.stream.sync()?;
                }
                Ok(())
            };
            let h0 = sc.spawn(move || run_r(r0));
            let h1 = sc.spawn(move || run_r(r1));
            (h0.join().unwrap(), h1.join().unwrap())
        });
        e0?; e1?;
        Ok(())
    }

    pub fn prefill_tokens_slot_cancel<F: Fn() -> bool>(
        &mut self,
        slot: usize,
        tokens: &[i32],
        start_pos: i32,
        prev_ctx: [i32; 2],
        bt: &[i32; 32],
        compute_last_argmax: bool,
        compute_last_logits_f16: bool,
        capture_aux: bool,
        is_cancelled: F,
    ) -> Result<(i32, [i32; 2]), String> {
        let (tok, pctx, _) = self.prefill_tokens_slot_cancel_ex(
            slot, tokens, start_pos, prev_ctx, bt, compute_last_argmax, compute_last_logits_f16, capture_aux, false, is_cancelled,
        )?;
        Ok((tok, pctx))
    }

    pub fn prefill_tokens_slot_cancel_ex<F: Fn() -> bool>(
        &mut self,
        slot: usize,
        tokens: &[i32],
        start_pos: i32,
        mut prev_ctx: [i32; 2],
        bt: &[i32; 32],
        compute_last_argmax: bool,
        compute_last_logits_f16: bool,
        capture_aux: bool,
        defer_last_dflash: bool,
        is_cancelled: F,
    ) -> Result<(i32, [i32; 2], Option<PendingDFlashPush>), String> {
        if tokens.is_empty() {
            return Err("prefill_tokens_slot_cancel: empty token slice".into());
        }
        let ple_ptr = self.ple_uva.as_ref().unwrap().dev_ptr;
        let seg_end_pos = (start_pos as usize) + tokens.len();
        let aux_keep_from = seg_end_pos.saturating_sub(crate::dflash::DF_WINDOW);
        let step_cap = if tokens.len() <= 8 { 8 } else { MAX_BATCH_TOKENS };
        let mut pos = start_pos;
        let mut i = 0usize;
        let mut last_tok = 0i32;
        let mut pending_df: Option<PendingDFlashPush> = None;
        while i < tokens.len() {
            if is_cancelled() {
                return Err("request cancelled during prefill".into());
            }
            let end = (i + step_cap).min(tokens.len());
            let chunk = &tokens[i..end];
            let m = chunk.len() as i32;
            let mu = chunk.len();
            let is_last = end == tokens.len();
            let chunk_end_pos = (pos as usize) + mu;
            let chunk_aux = capture_aux && chunk_end_pos > aux_keep_from;
            let max_kv_pos = pos + m - 1;
            let do_arg = is_last && compute_last_argmax;
            let do_log = is_last && compute_last_logits_f16;
            let use_m8_fast = m <= 8 && !(do_arg && do_log);
            let is_sparse_m8 = max_kv_pos >= 4096;
            let push_df_now = chunk_aux && !(is_last && defer_last_dflash);
            if chunk_aux && is_last && defer_last_dflash {
                pending_df = Some(PendingDFlashPush { slot, start_pos: pos, m, from_m8: use_m8_fast });
            }

            // Capture CUDA graph for small-M prefill (m = 1..=8) lazily so N=1..8 runs with ZERO CPU launch overhead!
            let m8_key = (m, is_sparse_m8, do_log, chunk_aux);
            if use_m8_fast
                && (!self.r0.prefill_m8_graphs.contains_key(&m8_key)
                    || !self.r1.prefill_m8_graphs.contains_key(&m8_key))
            {
                self.r0.seq_counter = 0;
                self.r1.seq_counter = 0;
                let r0 = &mut self.r0;
                let r1 = &mut self.r1;
                let (g0, g1) = std::thread::scope(|sc| {
                    let h1 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                        r1.ctx.bind()?;
                        r1.stream.sync()?;
                        r1.stream.begin_capture()?;
                        r1.enqueue_forward_m8_batch(ple_ptr, 1, m, false, false, chunk_aux, true, is_sparse_m8, do_log)?;
                        r1.stream.end_capture()
                    });
                    let g0 = (|| -> Result<CudaGraphExec, String> {
                        r0.ctx.bind()?;
                        r0.stream.sync()?;
                        r0.stream.begin_capture()?;
                        r0.enqueue_forward_m8_batch(ple_ptr, 1, m, false, false, chunk_aux, true, is_sparse_m8, do_log)?;
                        r0.stream.end_capture()
                    })();
                    (g0, h1.join().unwrap())
                });
                self.r0.prefill_m8_graphs.insert(m8_key, g0?);
                self.r1.prefill_m8_graphs.insert(m8_key, g1?);
            }

            // Fill portable page-locked host staging buffers (zero heap Vec allocs, zero pageable DMA bounce!)
            {
                let hm = self.host_meta.as_mut().unwrap();
                hm.tok_ids.as_mut_slice()[..mu].copy_from_slice(chunk);
                let h_pos = &mut hm.positions.as_mut_slice()[..mu];
                let h_sl = &mut hm.slot_map.as_mut_slice()[..mu];
                let h_csl = &mut hm.comp_slot_map.as_mut_slice()[..mu];
                let h_q2s = &mut hm.q_to_seq.as_mut_slice()[..mu];
                let h_ng = &mut hm.qsa_ng.as_mut_slice()[..mu];
                let slot_i32 = slot as i32;
                for j in 0..mu {
                    let p = pos + (j as i32);
                    h_pos[j] = p;
                    let pu = p as usize;
                    let bidx = pu / QSA_BLOCK_SIZE;
                    let boff = pu % QSA_BLOCK_SIZE;
                    let pb = bt[bidx] as i64;
                    h_sl[j] = pb * (QSA_BLOCK_SIZE as i64) + (boff as i64);
                    h_csl[j] = if (p & 3) == 3 { pb * ((QSA_BLOCK_SIZE / 4) as i64) + ((boff >> 2) as i64) } else { -1 };
                    h_q2s[j] = slot_i32;
                    h_ng[j] = (p + 1) >> 2;
                }
                let sm = hm.small_i32.as_mut_slice();
                sm[0] = slot_i32;
                sm[8] = 0;
                sm[9] = m;
                sm[20] = prev_ctx[0];
                sm[21] = prev_ctx[1];
                sm[40..72].copy_from_slice(bt);
            }

            // Prevent 32-bit monotonic seq_counter wraparound in long-term uptime!
            self.r0.seq_counter = 0;
            self.r1.seq_counter = 0;

            let hm_ref = self.host_meta.as_ref().unwrap();
            let r0 = &mut self.r0;
            let r1 = &mut self.r1;
            let (e0, e1) = std::thread::scope(|sc| {
                // Zero-sync async pinned HtoD -> forward -> end-of-stream peer_flag.zero_async -> single stream.sync()!
                // Safe because every prior forward pass ends with peer_flag == 0 before returning.
                let upload_r = |r: &RankState| -> Result<(), String> {
                    let d = catrt_cuda::driver()?;
                    r.ctx.bind()?;
                    let sm = hm_ref.small_i32.as_slice();
                    r.scratch.tok_ids.copy_from_host_async(&hm_ref.tok_ids.as_slice()[..mu], &r.stream)?;
                    r.scratch.positions.copy_from_host_async(&hm_ref.positions.as_slice()[..mu], &r.stream)?;
                    r.scratch.slot_map.copy_from_host_async(&hm_ref.slot_map.as_slice()[..mu], &r.stream)?;
                    r.scratch.comp_slot_map.copy_from_host_async(&hm_ref.comp_slot_map.as_slice()[..mu], &r.stream)?;
                    r.scratch.q_to_seq.copy_from_host_async(&hm_ref.q_to_seq.as_slice()[..mu], &r.stream)?;
                    r.scratch.seq_slots.copy_from_host_async(&sm[0..1], &r.stream)?;
                    r.scratch.qsl.copy_from_host_async(&sm[8..10], &r.stream)?;
                    r.scratch.ngram_ctx.copy_from_host_async(&sm[20..22], &r.stream)?;
                    unsafe {
                        catrt_cuda::check(
                            (d.cuMemcpyHtoDAsync_v2)(
                                r.scratch.qsa_block_table.ptr + (slot * 32 * 4) as u64,
                                sm[40..72].as_ptr() as *const c_void,
                                32 * 4,
                                r.stream.raw,
                            ),
                            "upload bt slot",
                        )?;
                    }
                    r.scratch.qsa_num_groups.copy_from_host_async(&hm_ref.qsa_ng.as_slice()[..mu], &r.stream)
                };
                let h1 = sc.spawn(move || -> Result<(), String> {
                    upload_r(r1)?;
                    let d = catrt_cuda::driver()?;
                    if use_m8_fast {
                        r1.prefill_m8_graphs.get(&m8_key).unwrap().launch(&r1.stream)?;
                        if push_df_now {
                            if let Some(df) = &r1.dflash {
                                crate::dflash::enqueue_push_context_from_ptr_kv(
                                    &r1.kernels, &r1.stream, df, df.scratch.kv_ptr_for_slot(slot),
                                    df.scratch.aux_tap_buf.ptr, 0, pos, m,
                                )?;
                            }
                        }
                    } else {
                        r1.enqueue_forward_prefill_slot_ev(ple_ptr, slot, m, max_kv_pos, do_arg, do_log, chunk_aux, None)?;
                        if push_df_now {
                            if let Some(df) = &r1.dflash {
                                crate::dflash::enqueue_push_context_prefill_kv(&r1.kernels, &r1.stream, df, df.scratch.kv_ptr_for_slot(slot), pos, m)?;
                            }
                        }
                    }
                    if do_log {
                        let row_off = if use_m8_fast { ((mu - 1) * VOCAB_LOCAL * 2) as u64 } else { 0 };
                        unsafe {
                            catrt_cuda::check(
                                (d.cuMemcpyDtoHAsync_v2)(
                                    r1.lm_logits_host.host_ptr as *mut c_void,
                                    r1.scratch.lm_logits_f16.ptr + row_off,
                                    VOCAB_LOCAL * 2,
                                    r1.stream.raw,
                                ),
                                "dtoh prefill logits1",
                            )?;
                        }
                    }
                    r1.scratch.peer_flag.zero_async(&r1.stream)?;
                    r1.stream.sync()
                });
                let e0 = (|| -> Result<(), String> {
                    upload_r(r0)?;
                    let d = catrt_cuda::driver()?;
                    if use_m8_fast {
                        r0.prefill_m8_graphs.get(&m8_key).unwrap().launch(&r0.stream)?;
                        if push_df_now {
                            if let Some(df) = &r0.dflash {
                                crate::dflash::enqueue_push_context_from_ptr_kv(
                                    &r0.kernels, &r0.stream, df, df.scratch.kv_ptr_for_slot(slot),
                                    df.scratch.aux_tap_buf.ptr, 0, pos, m,
                                )?;
                            }
                        }
                    } else {
                        r0.enqueue_forward_prefill_slot_ev(ple_ptr, slot, m, max_kv_pos, do_arg, do_log, chunk_aux, None)?;
                        if push_df_now {
                            if let Some(df) = &r0.dflash {
                                crate::dflash::enqueue_push_context_prefill_kv(&r0.kernels, &r0.stream, df, df.scratch.kv_ptr_for_slot(slot), pos, m)?;
                            }
                        }
                    }
                    if do_arg {
                        let n_read = if use_m8_fast { mu } else { 1 };
                        unsafe {
                            catrt_cuda::check(
                                (d.cuMemcpyDtoHAsync_v2)(
                                    r0.out_tok_host.host_ptr as *mut c_void,
                                    r0.scratch.out_tok_ids.ptr,
                                    n_read * 4,
                                    r0.stream.raw,
                                ),
                                "dtoh prefill arg0",
                            )?;
                        }
                    }
                    if do_log {
                        let row_off = if use_m8_fast { ((mu - 1) * VOCAB_LOCAL * 2) as u64 } else { 0 };
                        unsafe {
                            catrt_cuda::check(
                                (d.cuMemcpyDtoHAsync_v2)(
                                    r0.lm_logits_host.host_ptr as *mut c_void,
                                    r0.scratch.lm_logits_f16.ptr + row_off,
                                    VOCAB_LOCAL * 2,
                                    r0.stream.raw,
                                ),
                                "dtoh prefill logits0",
                            )?;
                        }
                    }
                    r0.scratch.peer_flag.zero_async(&r0.stream)?;
                    r0.stream.sync()
                })();
                (e0, h1.join().unwrap())
            });
            e0?; e1?;
            if do_arg {
                let n_read = if use_m8_fast { m as usize } else { 1 };
                last_tok = self.r0.out_tok_host.as_slice()[n_read - 1];
            }
            let len = chunk.len();
            prev_ctx = if len >= 2 { [chunk[len - 2], chunk[len - 1]] } else { [prev_ctx[1], chunk[0]] };
            pos += m;
            i = end;
        }
        Ok((last_tok, prev_ctx, pending_df))
    }

    /// Prefix-cached prefill with full `4096`-block AND COW partial-tail caching!
    /// Returns `(first_greedy_tok, block_table, cached_prefix_len, final_prev_ctx)`.
    pub fn prefill_with_cache(
        &mut self,
        slot: usize,
        tokens: &[i32],
        compute_last_argmax: bool,
        compute_last_logits_f16: bool,
    ) -> Result<(i32, [i32; 32], usize, [i32; 2]), String> {
        let (tok, bt, cl, pc, _) = self.prefill_with_cache_ex(slot, tokens, compute_last_argmax, compute_last_logits_f16, false)?;
        Ok((tok, bt, cl, pc))
    }

    pub fn prefill_with_cache_ex(
        &mut self,
        slot: usize,
        tokens: &[i32],
        compute_last_argmax: bool,
        compute_last_logits_f16: bool,
        capture_aux: bool,
    ) -> Result<(i32, [i32; 32], usize, [i32; 2], bool), String> {
        self.prefill_with_cache_hint(slot, tokens, compute_last_argmax, compute_last_logits_f16, capture_aux, None, || false)
    }

    pub fn prefill_with_cache_hint<F: Fn() -> bool>(
        &mut self,
        slot: usize,
        tokens: &[i32],
        compute_last_argmax: bool,
        compute_last_logits_f16: bool,
        capture_aux: bool,
        prefix_hint: Option<usize>,
        is_cancelled: F,
    ) -> Result<(i32, [i32; 32], usize, [i32; 2], bool), String> {
        let (tok, bt, cl, pc, df_ready, pending) = self.prefill_with_cache_deferred(
            slot, tokens, compute_last_argmax, compute_last_logits_f16, capture_aux, prefix_hint, false, is_cancelled,
        )?;
        self.flush_pending_dflash_push(pending)?;
        Ok((tok, bt, cl, pc, df_ready))
    }

    pub fn prefill_with_cache_deferred<F: Fn() -> bool>(
        &mut self,
        slot: usize,
        tokens: &[i32],
        compute_last_argmax: bool,
        compute_last_logits_f16: bool,
        capture_aux: bool,
        prefix_hint: Option<usize>,
        defer_last_dflash: bool,
        is_cancelled: F,
    ) -> Result<(i32, [i32; 32], usize, [i32; 2], bool, Option<PendingDFlashPush>), String> {
        if tokens.is_empty() {
            return Err("prefill_with_cache_hint: empty prompt".into());
        }
        let need_blocks = (tokens.len() + QSA_BLOCK_SIZE - 1) / QSA_BLOCK_SIZE;
        if need_blocks > 32 {
            return Err(format!("prompt length {} exceeds max 131072 tokens (32 blocks)", tokens.len()));
        }

        let mut bt = [-1i32; 32];
        let run_res = (|| -> Result<(i32, usize, [i32; 2], bool, Option<PendingDFlashPush>), String> {
            let mut start_pos = 0usize;
            let mut prev_ctx = [EOS_TOKEN_ID, EOS_TOKEN_ID];
            let mut cached_len = 0usize;
            let mut dflash_ready = false;

            let lcp = self.prefix_cache.as_mut().map(|pc| pc.record_and_find_lcp(tokens)).unwrap_or(0);
            let hint_cp = prefix_hint.filter(|&h| h >= 64 && h < tokens.len()).unwrap_or(0);
            let hit = self.prefix_cache.as_mut().and_then(|pc| pc.lookup_longest(tokens));
            if let Some(entry) = hit {
                // Restore hybrid state & DFlash2 KV asynchronously on r0/r1 streams (ZERO intermediate syncs!).
                self.restore_slot_state(entry.state_pool_idx, slot)?;
                let want_df = capture_aux && slot < 2 && self.r0.dflash.is_some() && self.r1.dflash.is_some();
                if want_df && entry.has_dflash_kv {
                    self.restore_dflash_kv_slot(slot, entry.state_pool_idx)?;
                    dflash_ready = true;
                }

                let n_full = entry.full_blocks.len();
                for (i, &b) in entry.full_blocks.iter().enumerate() {
                    bt[i] = b;
                    if let Some(pc) = self.prefix_cache.as_mut() { pc.inc_ref(b); }
                }
                if let Some((src_tb, tail_len)) = entry.tail_block {
                    // Pin src_tb across alloc_block() so LRU self-eviction can NEVER return dst_tb == src_tb!
                    if let Some(pc) = self.prefix_cache.as_mut() { pc.inc_ref(src_tb); }
                    let alloc_res = self.prefix_cache.as_mut().unwrap().alloc_block();
                    if let Some(pc) = self.prefix_cache.as_mut() { pc.dec_ref(src_tb); }
                    let dst_tb = alloc_res?;
                    bt[n_full] = dst_tb;
                    self.copy_partial_kv(src_tb, dst_tb, tail_len)?;
                }
                start_pos = entry.prefix_len;
                prev_ctx = entry.ngram_ctx;
                cached_len = entry.prefix_len;
            } else {
                // 1-launch GPU zero + async DFlash KV zero (pipelined directly into prefill stream!).
                self.reset_slot(slot)?;
                if capture_aux && slot < 2 && self.r0.dflash.is_some() && self.r1.dflash.is_some() {
                    if let Some(df) = &self.r0.dflash { self.r0.ctx.bind()?; df.scratch.reset_slot(slot, &self.r0.stream)?; }
                    if let Some(df) = &self.r1.dflash { self.r1.ctx.bind()?; df.scratch.reset_slot(slot, &self.r1.stream)?; }
                    dflash_ready = true;
                }
            }

            // Allocate missing KV blocks up to tokens.len()
            for bi in 0..need_blocks {
                if bt[bi] < 0 {
                    let b = if let Some(pc) = self.prefix_cache.as_mut() {
                        pc.alloc_block()?
                    } else {
                        bi as i32
                    };
                    bt[bi] = b;
                }
            }

            // Even if cached hit lacked dflash_kv, if remaining tokens >= DF_WINDOW, full ring will be populated!
            if capture_aux && !dflash_ready && slot < 2 && self.r0.dflash.is_some() && self.r1.dflash.is_some()
                && (tokens.len() - start_pos) >= crate::dflash::DF_WINDOW
            {
                dflash_ready = true;
            }
            let do_aux = capture_aux && dflash_ready;
            let is_prefix_only = !compute_last_argmax && !compute_last_logits_f16;

            let mut cur = start_pos;
            let mut last_tok = 0i32;
            let mut final_pending_df: Option<PendingDFlashPush> = None;
            while cur < tokens.len() {
                let next_boundary = ((cur / QSA_BLOCK_SIZE) + 1) * QSA_BLOCK_SIZE;
                let mut seg_end = next_boundary.min(tokens.len());
                if self.prefix_cache.is_some() {
                    if hint_cp >= 64 && hint_cp > cur && hint_cp < seg_end {
                        seg_end = hint_cp;
                    }
                    if lcp >= 64 && lcp > cur && lcp < seg_end {
                        seg_end = lcp;
                    }
                }
                let is_final = seg_end == tokens.len();
                let defer_seg = is_final && defer_last_dflash && !is_prefix_only;
                let (tok, next_ctx, seg_pending) = self.prefill_tokens_slot_cancel_ex(
                    slot,
                    &tokens[cur..seg_end],
                    cur as i32,
                    prev_ctx,
                    &bt,
                    is_final && compute_last_argmax,
                    is_final && compute_last_logits_f16,
                    do_aux,
                    defer_seg,
                    &is_cancelled,
                )?;
                last_tok = tok;
                prev_ctx = next_ctx;
                if is_final {
                    final_pending_df = seg_pending;
                }
                cur = seg_end;

                let should_cache = self.prefix_cache.is_some()
                    && ((cur % QSA_BLOCK_SIZE == 0 && cur < tokens.len())
                        || (hint_cp >= 64 && cur == hint_cp)
                        || (lcp >= 64 && cur == lcp)
                        || (is_final && is_prefix_only && tokens.len() >= 64));
                if should_cache {
                    let n_full = cur / QSA_BLOCK_SIZE;
                    let tail_rem = cur % QSA_BLOCK_SIZE;
                    let full_blks = bt[..n_full].to_vec();
                    let tail_blk = if tail_rem > 0 { Some((bt[n_full], tail_rem)) } else { None };
                    let h = crate::prefix_cache::hash_tokens(&tokens[..cur]);
                    let ins_opt = self
                        .prefix_cache
                        .as_mut()
                        .and_then(|pc| pc.insert_or_touch(cur, h, full_blks, tail_blk, prev_ctx, do_aux));
                    if let Some((pool_idx, state_already_valid)) = ins_opt {
                        if !state_already_valid {
                            self.save_slot_state(slot, pool_idx)?;
                        }
                        if do_aux {
                            self.save_dflash_kv_slot(slot, pool_idx)?;
                        }
                    }
                }
            }
            Ok((last_tok, cached_len, prev_ctx, dflash_ready, final_pending_df))
        })();

        match run_res {
            Ok((last_tok, cached_len, prev_ctx, dflash_ready, pending_df)) => {
                Ok((last_tok, bt, cached_len, prev_ctx, dflash_ready, pending_df))
            }
            Err(e) => {
                self.release_blocks(&bt);
                Err(e)
            }
        }
    }

    /// CUDA-graphed continuous multi-sequence decode step (`items.len() == 1..=8`, 1 token/seq)!
    /// Guarantees exact token output for dense (<4096), sparse (>=4096), AND mixed batches!
    pub fn forward_batch_decode(
        &mut self,
        items: &[BatchDecodeItem],
        compute_logits: bool,
    ) -> Result<Vec<i32>, String> {
        let n = items.len();
        assert!(n >= 1 && n <= MAX_SEQS);
        let any_sparse = items.iter().any(|it| it.pos >= 3968);
        let all_sparse = items.iter().all(|it| it.pos >= 3968);
        let ple_ptr = self.ple_uva.as_ref().unwrap().dev_ptr;

        // Mixed dense+sparse: split cleanly into two homogeneous calls to stay 100% lossless!
        if any_sparse && !all_sparse && n > 1 {
            let mut out = vec![0i32; n];
            let mut dense_idx = Vec::new();
            let mut sparse_idx = Vec::new();
            let mut dense_items = Vec::new();
            let mut sparse_items = Vec::new();
            for (i, &it) in items.iter().enumerate() {
                if it.pos >= 3968 { sparse_idx.push(i); sparse_items.push(it); }
                else { dense_idx.push(i); dense_items.push(it); }
            }
            let d_out = self.forward_batch_decode(&dense_items, compute_logits)?;
            let mut d_logits_0 = Vec::new();
            let mut d_logits_1 = Vec::new();
            if compute_logits {
                d_logits_0 = self.r0.lm_logits_host.as_slice()[..dense_items.len() * VOCAB_LOCAL].to_vec();
                d_logits_1 = self.r1.lm_logits_host.as_slice()[..dense_items.len() * VOCAB_LOCAL].to_vec();
            }
            let s_out = self.forward_batch_decode(&sparse_items, compute_logits)?;
            if compute_logits {
                let s0 = self.r0.lm_logits_host.as_slice()[..sparse_items.len() * VOCAB_LOCAL].to_vec();
                let s1 = self.r1.lm_logits_host.as_slice()[..sparse_items.len() * VOCAB_LOCAL].to_vec();
                let h0 = self.r0.lm_logits_host.as_mut_slice();
                let h1 = self.r1.lm_logits_host.as_mut_slice();
                for (j, &oi) in dense_idx.iter().enumerate() {
                    h0[oi * VOCAB_LOCAL..(oi + 1) * VOCAB_LOCAL].copy_from_slice(&d_logits_0[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL]);
                    h1[oi * VOCAB_LOCAL..(oi + 1) * VOCAB_LOCAL].copy_from_slice(&d_logits_1[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL]);
                }
                for (j, &oi) in sparse_idx.iter().enumerate() {
                    h0[oi * VOCAB_LOCAL..(oi + 1) * VOCAB_LOCAL].copy_from_slice(&s0[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL]);
                    h1[oi * VOCAB_LOCAL..(oi + 1) * VOCAB_LOCAL].copy_from_slice(&s1[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL]);
                }
            }
            for (j, &oi) in dense_idx.iter().enumerate() { out[oi] = d_out[j]; }
            for (j, &oi) in sparse_idx.iter().enumerate() { out[oi] = s_out[j]; }
            return Ok(out);
        }

        let is_sparse = all_sparse;
        {
            let hm = self.host_meta.as_mut().unwrap();
            let sm = hm.small_i32.as_mut_slice();
            sm[8] = 0;
            for (i, it) in items.iter().enumerate() {
                hm.tok_ids.as_mut_slice()[i] = it.token;
                hm.positions.as_mut_slice()[i] = it.pos;
                hm.q_to_seq.as_mut_slice()[i] = it.slot as i32;
                sm[i] = it.slot as i32;
                sm[8 + i + 1] = (i + 1) as i32;
                sm[20 + i * 2] = it.prev_ctx[0];
                sm[20 + i * 2 + 1] = it.prev_ctx[1];
                let bidx = (it.pos as usize) / QSA_BLOCK_SIZE;
                let boff = (it.pos as usize) % QSA_BLOCK_SIZE;
                hm.slot_map.as_mut_slice()[i] = (it.block_table[bidx] as i64) * (QSA_BLOCK_SIZE as i64) + (boff as i64);
                hm.comp_slot_map.as_mut_slice()[i] = if (it.pos & 3) == 3 {
                    (it.block_table[bidx] as i64) * ((QSA_BLOCK_SIZE / 4) as i64) + ((boff >> 2) as i64)
                } else { -1 };
                hm.qsa_ng.as_mut_slice()[i] = (it.pos + 1) >> 2;
                sm[40 + i * 32..40 + (i + 1) * 32].copy_from_slice(&it.block_table);
            }
            if compute_logits {
                let sf = hm.small_f32.as_mut_slice();
                for i in 0..n { sf[i] = 1.0f32; sf[8 + i] = 12.0f32; }
            }
        }

        let hm_ref = self.host_meta.as_ref().unwrap();
        let upload_all = |r: &RankState, with_filter_cfg: bool| -> Result<(), String> {
            let d = catrt_cuda::driver()?;
            r.ctx.bind()?;
            let sm = hm_ref.small_i32.as_slice();
            r.scratch.tok_ids.copy_from_host_async(&hm_ref.tok_ids.as_slice()[..n], &r.stream)?;
            r.scratch.positions.copy_from_host_async(&hm_ref.positions.as_slice()[..n], &r.stream)?;
            r.scratch.slot_map.copy_from_host_async(&hm_ref.slot_map.as_slice()[..n], &r.stream)?;
            r.scratch.comp_slot_map.copy_from_host_async(&hm_ref.comp_slot_map.as_slice()[..n], &r.stream)?;
            r.scratch.q_to_seq.copy_from_host_async(&hm_ref.q_to_seq.as_slice()[..n], &r.stream)?;
            r.scratch.seq_slots.copy_from_host_async(&sm[..n], &r.stream)?;
            r.scratch.qsl.copy_from_host_async(&sm[8..8 + n + 1], &r.stream)?;
            r.scratch.ngram_ctx.copy_from_host_async(&sm[20..20 + n * 2], &r.stream)?;
            r.scratch.qsa_num_groups.copy_from_host_async(&hm_ref.qsa_ng.as_slice()[..n], &r.stream)?;
            if with_filter_cfg {
                let sf = hm_ref.small_f32.as_slice();
                r.scratch.lm_row_inv_temp.copy_from_host_async(&sf[..n], &r.stream)?;
                r.scratch.lm_row_delta.copy_from_host_async(&sf[8..8 + n], &r.stream)?;
            }
            for (i, it) in items.iter().enumerate() {
                unsafe {
                    catrt_cuda::check(
                        (d.cuMemcpyHtoDAsync_v2)(
                            r.scratch.qsa_block_table.ptr + (it.slot * 32 * 4) as u64,
                            sm[40 + i * 32..40 + (i + 1) * 32].as_ptr() as *const c_void,
                            32 * 4,
                            r.stream.raw,
                        ),
                        "upload bt batch",
                    )?;
                }
            }
            Ok(())
        };

        // Capture CUDA graph on first invocation for (n, is_sparse, compute_logits)!
        let key = (n, is_sparse, compute_logits);
        let need_capture = !self.r0.batch_graphs.contains_key(&key) || !self.r1.batch_graphs.contains_key(&key);
        if need_capture {
            upload_all(&self.r0, compute_logits)?; self.r0.stream.sync()?;
            upload_all(&self.r1, compute_logits)?; self.r1.stream.sync()?;
            self.reset_peer_flags()?;
            let r0 = &mut self.r0;
            let r1 = &mut self.r1;
            let (g0, g1) = std::thread::scope(|sc| {
                let h1 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r1.ctx.bind()?;
                    r1.stream.begin_capture()?;
                    r1.enqueue_forward_m8_batch(ple_ptr, n as i32, 1, false, false, false, true, is_sparse, compute_logits)?;
                    r1.stream.end_capture()
                });
                let g0 = (|| -> Result<CudaGraphExec, String> {
                    r0.ctx.bind()?;
                    r0.stream.begin_capture()?;
                    r0.enqueue_forward_m8_batch(ple_ptr, n as i32, 1, false, false, false, true, is_sparse, compute_logits)?;
                    r0.stream.end_capture()
                })();
                (g0, h1.join().unwrap())
            });
            self.r0.batch_graphs.insert(key, g0?);
            self.r1.batch_graphs.insert(key, g1?);
            self.reset_peer_flags()?;
        }

        let r0 = &self.r0;
        let r1 = &self.r1;
        let hm_ref = self.host_meta.as_ref().unwrap();
        let upload_run = |r: &RankState| -> Result<(), String> {
            let d = catrt_cuda::driver()?;
            r.ctx.bind()?;
            let sm = hm_ref.small_i32.as_slice();
            r.scratch.tok_ids.copy_from_host_async(&hm_ref.tok_ids.as_slice()[..n], &r.stream)?;
            r.scratch.positions.copy_from_host_async(&hm_ref.positions.as_slice()[..n], &r.stream)?;
            r.scratch.slot_map.copy_from_host_async(&hm_ref.slot_map.as_slice()[..n], &r.stream)?;
            r.scratch.comp_slot_map.copy_from_host_async(&hm_ref.comp_slot_map.as_slice()[..n], &r.stream)?;
            r.scratch.q_to_seq.copy_from_host_async(&hm_ref.q_to_seq.as_slice()[..n], &r.stream)?;
            r.scratch.seq_slots.copy_from_host_async(&sm[..n], &r.stream)?;
            r.scratch.qsl.copy_from_host_async(&sm[8..8 + n + 1], &r.stream)?;
            r.scratch.ngram_ctx.copy_from_host_async(&sm[20..20 + n * 2], &r.stream)?;
            r.scratch.qsa_num_groups.copy_from_host_async(&hm_ref.qsa_ng.as_slice()[..n], &r.stream)?;
            for (i, it) in items.iter().enumerate() {
                unsafe {
                    catrt_cuda::check(
                        (d.cuMemcpyHtoDAsync_v2)(
                            r.scratch.qsa_block_table.ptr + (it.slot * 32 * 4) as u64,
                            sm[40 + i * 32..40 + (i + 1) * 32].as_ptr() as *const c_void,
                            32 * 4,
                            r.stream.raw,
                        ),
                        "upload bt batch",
                    )?;
                }
            }
            Ok(())
        };
        let (e0, e1) = std::thread::scope(|sc| {
            let h1 = sc.spawn(move || -> Result<(), String> {
                upload_run(r1)?;
                r1.batch_graphs.get(&key).unwrap().launch(&r1.stream)?;
                r1.scratch.peer_flag.zero_async(&r1.stream)?;
                r1.stream.sync()
            });
            let e0 = (|| -> Result<(), String> {
                upload_run(r0)?;
                r0.batch_graphs.get(&key).unwrap().launch(&r0.stream)?;
                if !compute_logits {
                    let d = catrt_cuda::driver()?;
                    unsafe {
                        catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(r0.out_tok_host.host_ptr as *mut c_void, r0.scratch.out_tok_ids.ptr, n * 4, r0.stream.raw), "fbd otok")?;
                    }
                }
                r0.scratch.peer_flag.zero_async(&r0.stream)?;
                r0.stream.sync()
            })();
            (e0, h1.join().unwrap())
        });
        e0?; e1?;

        if compute_logits {
            self.copy_logits_rows_parallel(n)?;
            Ok(vec![0i32; n])
        } else {
            Ok(self.r0.out_tok_host.as_slice()[..n].to_vec())
        }
    }

    pub fn copy_logits_rows_parallel(&mut self, n: usize) -> Result<(), String> {
        let nb = n * VOCAB_LOCAL;
        let r0 = &mut self.r0;
        let r1 = &mut self.r1;
        let (c0, c1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(move || -> Result<(), String> {
                r0.ctx.bind()?;
                r0.scratch.lm_logits_f16.copy_to_host(&mut r0.lm_logits_host.as_mut_slice()[..nb])
            });
            let h1 = sc.spawn(move || -> Result<(), String> {
                r1.ctx.bind()?;
                r1.scratch.lm_logits_f16.copy_to_host(&mut r1.lm_logits_host.as_mut_slice()[..nb])
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        c0?; c1?;
        Ok(())
    }

    /// Read compact GPU-filtered `(gmax, z_total, cands)` for rows `0..n` (<4 KB DtoH vs 3 MB!).
    /// Returns `None` for any row whose candidate count overflowed `LM_FILTER_MAX_CANDS`.
    pub fn read_gpu_filter_cands(&self, n: usize) -> Result<Vec<Option<(f32, f64, Vec<(i32, f32)>)>>, String> {
        let r0 = &self.r0;
        let r1 = &self.r1;
        let read_rank = |r: &RankState| -> Result<([f32; 8], [f32; 8], [u32; 8], Vec<Vec<(i32, f32)>>), String> {
            let d = catrt_cuda::driver()?;
            r.ctx.bind()?;
            let mut gm = [0.0f32; 8];
            let mut se = [0.0f32; 8];
            let mut cnt = [0u32; 8];
            unsafe {
                catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(gm.as_mut_ptr() as *mut c_void, r.scratch.lm_gmax.ptr, n * 4, r.stream.raw), "dtoha gm")?;
                catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(se.as_mut_ptr() as *mut c_void, r.scratch.lm_loc_sumexp.ptr, n * 4, r.stream.raw), "dtoha se")?;
                catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(cnt.as_mut_ptr() as *mut c_void, r.scratch.lm_cand_counts.ptr, n * 4, r.stream.raw), "dtoha cnt")?;
            }
            r.stream.sync()?;
            let mut ids_bufs: Vec<Vec<i32>> = Vec::with_capacity(n);
            let mut vals_bufs: Vec<Vec<f32>> = Vec::with_capacity(n);
            for row in 0..n {
                let c = cnt[row] as usize;
                if c > 0 && c <= LM_FILTER_MAX_CANDS {
                    let mut ids = vec![0i32; c];
                    let mut vals = vec![0.0f32; c];
                    let off = (row * LM_FILTER_MAX_CANDS * 4) as u64;
                    unsafe {
                        catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(ids.as_mut_ptr() as *mut c_void, r.scratch.lm_cand_ids.ptr + off, c * 4, r.stream.raw), "dtoha cids")?;
                        catrt_cuda::check((d.cuMemcpyDtoHAsync_v2)(vals.as_mut_ptr() as *mut c_void, r.scratch.lm_cand_vals.ptr + off, c * 4, r.stream.raw), "dtoha cvals")?;
                    }
                    ids_bufs.push(ids);
                    vals_bufs.push(vals);
                } else {
                    ids_bufs.push(Vec::new());
                    vals_bufs.push(Vec::new());
                }
            }
            r.stream.sync()?;
            let mut rows = Vec::with_capacity(n);
            for row in 0..n {
                let ids = &ids_bufs[row];
                let vals = &vals_bufs[row];
                let mut v = Vec::with_capacity(ids.len());
                for j in 0..ids.len() { v.push((ids[j], vals[j])); }
                rows.push(v);
            }
            Ok((gm, se, cnt, rows))
        };
        let (a0, a1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(move || read_rank(r0));
            let h1 = sc.spawn(move || read_rank(r1));
            (h0.join().unwrap(), h1.join().unwrap())
        });
        let (gm0, se0, cnt0, rows0) = a0?;
        let (_, se1, cnt1, rows1) = a1?;
        let mut out = Vec::with_capacity(n);
        for row in 0..n {
            if (cnt0[row] as usize) > LM_FILTER_MAX_CANDS || (cnt1[row] as usize) > LM_FILTER_MAX_CANDS {
                out.push(None);
            } else {
                let mut merged = Vec::with_capacity(rows0[row].len() + rows1[row].len());
                merged.extend_from_slice(&rows0[row]);
                merged.extend_from_slice(&rows1[row]);
                out.push(Some((gm0[row], (se0[row] as f64) + (se1[row] as f64), merged)));
            }
        }
        Ok(out)
    }

    /// Copy a single row `row` of `lm_logits_f16` from both GPUs into `lm_logits_host` (used on rare fallback!).
    pub fn copy_single_logit_row(&mut self, row: usize) -> Result<(), String> {
        let d = catrt_cuda::driver()?;
        let off_bytes = (row * VOCAB_LOCAL * 2) as u64;
        let bytes = VOCAB_LOCAL * 2;
        let s0 = row * VOCAB_LOCAL;
        let r0 = &mut self.r0;
        let r1 = &mut self.r1;
        let (c0, c1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(move || -> Result<(), String> {
                r0.ctx.bind()?;
                let dst = &mut r0.lm_logits_host.as_mut_slice()[s0..s0 + VOCAB_LOCAL];
                unsafe { catrt_cuda::check((d.cuMemcpyDtoH_v2)(dst.as_mut_ptr() as *mut c_void, r0.scratch.lm_logits_f16.ptr + off_bytes, bytes), "dtoh logit row0") }
            });
            let h1 = sc.spawn(move || -> Result<(), String> {
                r1.ctx.bind()?;
                let dst = &mut r1.lm_logits_host.as_mut_slice()[s0..s0 + VOCAB_LOCAL];
                unsafe { catrt_cuda::check((d.cuMemcpyDtoH_v2)(dst.as_mut_ptr() as *mut c_void, r1.scratch.lm_logits_f16.ptr + off_bytes, bytes), "dtoh logit row1") }
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        c0?; c1?;
        Ok(())
    }

    /// Fast GPU-filtered batched decode (`items.len() == 1..=8`, 1 token/seq)!
    pub fn forward_batch_decode_filtered(
        &mut self,
        items: &[BatchDecodeItem],
        inv_temps: &[f32],
        deltas: &[f32],
    ) -> Result<Vec<Option<(f32, f64, Vec<(i32, f32)>)>>, String> {
        let n = items.len();
        assert!(n >= 1 && n <= MAX_SEQS);
        let any_sparse = items.iter().any(|it| it.pos >= 3968);
        let all_sparse = items.iter().all(|it| it.pos >= 3968);
        if any_sparse && !all_sparse && n > 1 {
            let mut out: Vec<Option<(f32, f64, Vec<(i32, f32)>)>> = vec![None; n];
            let mut d_idx = Vec::new(); let mut s_idx = Vec::new();
            let mut d_it = Vec::new(); let mut s_it = Vec::new();
            let mut d_t = Vec::new(); let mut s_t = Vec::new();
            let mut d_d = Vec::new(); let mut s_d = Vec::new();
            for (i, &it) in items.iter().enumerate() {
                if it.pos >= 3968 {
                    s_idx.push(i); s_it.push(it); s_t.push(inv_temps[i]); s_d.push(deltas[i]);
                } else {
                    d_idx.push(i); d_it.push(it); d_t.push(inv_temps[i]); d_d.push(deltas[i]);
                }
            }
            let d_res = self.forward_batch_decode_filtered(&d_it, &d_t, &d_d)?;
            let s_res = self.forward_batch_decode_filtered(&s_it, &s_t, &s_d)?;
            for (j, &oi) in d_idx.iter().enumerate() { out[oi] = d_res[j].clone(); }
            for (j, &oi) in s_idx.iter().enumerate() { out[oi] = s_res[j].clone(); }
            return Ok(out);
        }

        let is_sparse = all_sparse;
        let ple_ptr = self.ple_uva.as_ref().unwrap().dev_ptr;
        {
            let hm = self.host_meta.as_mut().unwrap();
            let sm = hm.small_i32.as_mut_slice();
            let sf = hm.small_f32.as_mut_slice();
            sm[8] = 0;
            for (i, it) in items.iter().enumerate() {
                hm.tok_ids.as_mut_slice()[i] = it.token;
                hm.positions.as_mut_slice()[i] = it.pos;
                hm.q_to_seq.as_mut_slice()[i] = it.slot as i32;
                sm[i] = it.slot as i32;
                sm[8 + i + 1] = (i + 1) as i32;
                sm[20 + i * 2] = it.prev_ctx[0];
                sm[20 + i * 2 + 1] = it.prev_ctx[1];
                let bidx = (it.pos as usize) / QSA_BLOCK_SIZE;
                let boff = (it.pos as usize) % QSA_BLOCK_SIZE;
                hm.slot_map.as_mut_slice()[i] = (it.block_table[bidx] as i64) * (QSA_BLOCK_SIZE as i64) + (boff as i64);
                hm.comp_slot_map.as_mut_slice()[i] = if (it.pos & 3) == 3 {
                    (it.block_table[bidx] as i64) * ((QSA_BLOCK_SIZE / 4) as i64) + ((boff >> 2) as i64)
                } else { -1 };
                hm.qsa_ng.as_mut_slice()[i] = (it.pos + 1) >> 2;
                sm[40 + i * 32..40 + (i + 1) * 32].copy_from_slice(&it.block_table);
                sf[i] = inv_temps[i];
                sf[8 + i] = deltas[i];
            }
        }
        let hm_ref = self.host_meta.as_ref().unwrap();
        let upload_all = |r: &RankState| -> Result<(), String> {
            let d = catrt_cuda::driver()?;
            r.ctx.bind()?;
            let sm = hm_ref.small_i32.as_slice();
            let sf = hm_ref.small_f32.as_slice();
            r.scratch.tok_ids.copy_from_host_async(&hm_ref.tok_ids.as_slice()[..n], &r.stream)?;
            r.scratch.positions.copy_from_host_async(&hm_ref.positions.as_slice()[..n], &r.stream)?;
            r.scratch.slot_map.copy_from_host_async(&hm_ref.slot_map.as_slice()[..n], &r.stream)?;
            r.scratch.comp_slot_map.copy_from_host_async(&hm_ref.comp_slot_map.as_slice()[..n], &r.stream)?;
            r.scratch.q_to_seq.copy_from_host_async(&hm_ref.q_to_seq.as_slice()[..n], &r.stream)?;
            r.scratch.seq_slots.copy_from_host_async(&sm[..n], &r.stream)?;
            r.scratch.qsl.copy_from_host_async(&sm[8..8 + n + 1], &r.stream)?;
            r.scratch.ngram_ctx.copy_from_host_async(&sm[20..20 + n * 2], &r.stream)?;
            r.scratch.qsa_num_groups.copy_from_host_async(&hm_ref.qsa_ng.as_slice()[..n], &r.stream)?;
            r.scratch.lm_row_inv_temp.copy_from_host_async(&sf[..n], &r.stream)?;
            r.scratch.lm_row_delta.copy_from_host_async(&sf[8..8 + n], &r.stream)?;
            for (i, it) in items.iter().enumerate() {
                unsafe {
                    catrt_cuda::check(
                        (d.cuMemcpyHtoDAsync_v2)(
                            r.scratch.qsa_block_table.ptr + (it.slot * 32 * 4) as u64,
                            sm[40 + i * 32..40 + (i + 1) * 32].as_ptr() as *const c_void,
                            32 * 4,
                            r.stream.raw,
                        ),
                        "upload bt batch filt",
                    )?;
                }
            }
            Ok(())
        };

        let key = (n, is_sparse, true);
        let need_capture = !self.r0.batch_graphs.contains_key(&key) || !self.r1.batch_graphs.contains_key(&key);
        if need_capture {
            upload_all(&self.r0)?; self.r0.stream.sync()?;
            upload_all(&self.r1)?; self.r1.stream.sync()?;
            self.reset_peer_flags()?;
            let r0 = &mut self.r0;
            let r1 = &mut self.r1;
            let (g0, g1) = std::thread::scope(|sc| {
                let h1 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r1.ctx.bind()?;
                    r1.stream.begin_capture()?;
                    r1.enqueue_forward_m8_batch(ple_ptr, n as i32, 1, false, false, false, true, is_sparse, true)?;
                    r1.stream.end_capture()
                });
                let g0 = (|| -> Result<CudaGraphExec, String> {
                    r0.ctx.bind()?;
                    r0.stream.begin_capture()?;
                    r0.enqueue_forward_m8_batch(ple_ptr, n as i32, 1, false, false, false, true, is_sparse, true)?;
                    r0.stream.end_capture()
                })();
                (g0, h1.join().unwrap())
            });
            self.r0.batch_graphs.insert(key, g0?);
            self.r1.batch_graphs.insert(key, g1?);
            self.reset_peer_flags()?;
        }

        let r0 = &self.r0;
        let r1 = &self.r1;
        let hm_ref = self.host_meta.as_ref().unwrap();
        let launch_and_read = |r: &RankState, include_gmax: bool| -> Result<([f32; 8], [f32; 8], [u32; 8], Vec<Vec<(i32, f32)>>), String> {
            let d = catrt_cuda::driver()?;
            r.ctx.bind()?;
            let sm = hm_ref.small_i32.as_slice();
            let sf = hm_ref.small_f32.as_slice();
            r.scratch.tok_ids.copy_from_host_async(&hm_ref.tok_ids.as_slice()[..n], &r.stream)?;
            r.scratch.positions.copy_from_host_async(&hm_ref.positions.as_slice()[..n], &r.stream)?;
            r.scratch.slot_map.copy_from_host_async(&hm_ref.slot_map.as_slice()[..n], &r.stream)?;
            r.scratch.comp_slot_map.copy_from_host_async(&hm_ref.comp_slot_map.as_slice()[..n], &r.stream)?;
            r.scratch.q_to_seq.copy_from_host_async(&hm_ref.q_to_seq.as_slice()[..n], &r.stream)?;
            r.scratch.seq_slots.copy_from_host_async(&sm[..n], &r.stream)?;
            r.scratch.qsl.copy_from_host_async(&sm[8..8 + n + 1], &r.stream)?;
            r.scratch.ngram_ctx.copy_from_host_async(&sm[20..20 + n * 2], &r.stream)?;
            r.scratch.qsa_num_groups.copy_from_host_async(&hm_ref.qsa_ng.as_slice()[..n], &r.stream)?;
            r.scratch.lm_row_inv_temp.copy_from_host_async(&sf[..n], &r.stream)?;
            r.scratch.lm_row_delta.copy_from_host_async(&sf[8..8 + n], &r.stream)?;
            for (i, it) in items.iter().enumerate() {
                unsafe {
                    catrt_cuda::check(
                        (d.cuMemcpyHtoDAsync_v2)(
                            r.scratch.qsa_block_table.ptr + (it.slot * 32 * 4) as u64,
                            sm[40 + i * 32..40 + (i + 1) * 32].as_ptr() as *const c_void,
                            32 * 4,
                            r.stream.raw,
                        ),
                        "upload bt batch filt",
                    )?;
                }
            }
            r.batch_graphs.get(&key).unwrap().launch(&r.stream)?;
            r.enqueue_spec_filter_dtoh(n, include_gmax)?;
            r.scratch.peer_flag.zero_async(&r.stream)?;
            r.stream.sync()?;
            r.finish_spec_filter_rows(n, include_gmax)
        };
        let (a0, a1) = std::thread::scope(|sc| {
            let h1 = sc.spawn(move || launch_and_read(r1, false));
            let a0 = launch_and_read(r0, true);
            (a0, h1.join().unwrap())
        });
        let (gm0, se0, cnt0, rows0) = a0?;
        let (_, se1, cnt1, rows1) = a1?;
        let mut out = Vec::with_capacity(n);
        for row in 0..n {
            if (cnt0[row] as usize) > LM_FILTER_MAX_CANDS || (cnt1[row] as usize) > LM_FILTER_MAX_CANDS {
                out.push(None);
            } else {
                let mut merged = Vec::with_capacity(rows0[row].len() + rows1[row].len());
                merged.extend_from_slice(&rows0[row]);
                merged.extend_from_slice(&rows1[row]);
                out.push(Some((gm0[row], (se0[row] as f64) + (se1[row] as f64), merged)));
            }
        }
        Ok(out)
    }

    /// Lossless Sampled DFlash2 speculative decoding using exact FP32 rejection sampling!
    pub fn generate_sampled_spec(
        &mut self,
        prompt: &[i32],
        max_new_tokens: usize,
        k_steps: usize,
        params: &crate::sampler::SamplingParams,
    ) -> Result<(Vec<i32>, SpecStats), String> {
        let is_causal = 1i32;
        assert!(k_steps >= 1 && k_steps <= 7);
        let m_ver = (k_steps + 1) as i32;
        let ple_ptr = self.ple_uva.as_ref().unwrap().dev_ptr;
        let mut rng = crate::sampler::FastRng::from_opt(params.seed);

        self.reset()?;
        if let Some(df) = &self.r0.dflash { self.r0.ctx.bind()?; df.scratch.reset(&self.r0.stream)?; self.r0.stream.sync()?; }
        if let Some(df) = &self.r1.dflash { self.r1.ctx.bind()?; df.scratch.reset(&self.r1.stream)?; self.r1.stream.sync()?; }

        // Capture verify (with compute_logits=true) & draft CUDA graphs
        let (g0, g1, dg0, dg1) = {
            self.reset_peer_flags()?;
            let dummy = vec![prompt[0]; m_ver as usize];
            Self::upload_step_inputs(&self.r0, &dummy, 0, [EOS_TOKEN_ID, EOS_TOKEN_ID])?;
            Self::upload_step_inputs(&self.r1, &dummy, 0, [EOS_TOKEN_ID, EOS_TOKEN_ID])?;
            let r0 = &mut self.r0;
            let r1 = &mut self.r1;
            let (g0, g1) = std::thread::scope(|sc| {
                let h0 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r0.ctx.bind()?;
                    r0.stream.begin_capture()?;
                    r0.enqueue_forward_m8_batch(ple_ptr, 1, m_ver, false, true, true, false, false, true)?;
                    r0.stream.end_capture()
                });
                let h1 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r1.ctx.bind()?;
                    r1.stream.begin_capture()?;
                    r1.enqueue_forward_m8_batch(ple_ptr, 1, m_ver, false, true, true, false, false, true)?;
                    r1.stream.end_capture()
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            let (g0, g1) = (g0?, g1?);
            self.reset_peer_flags()?;
            let r0 = &mut self.r0;
            let r1 = &mut self.r1;
            let (dg0, dg1) = std::thread::scope(|sc| {
                let h0 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r0.ctx.bind()?;
                    let df = r0.dflash.as_ref().ok_or("dflash not loaded")?;
                    df.scratch.q_pos0_dev.copy_from_host_async(&[0i32], &r0.stream)?;
                    r0.stream.sync()?;
                    r0.stream.begin_capture()?;
                    crate::dflash::enqueue_propose(
                        &r0.kernels, &r0.stream, df,
                        r0.weights.embed_w.ptr, r0.weights.lm_head_w.ptr, r0.weights.vocab_start as i32,
                        r0.scratch.peer_recv_blk.ptr, r0.peer_recv_blk_ptr,
                        r0.scratch.peer_flag.ptr, r0.peer_flag_ptr,
                        &mut r0.seq_counter, 0, m_ver, k_steps as i32, is_causal,
                    )?;
                    r0.stream.end_capture()
                });
                let h1 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                    r1.ctx.bind()?;
                    let df = r1.dflash.as_ref().ok_or("dflash not loaded")?;
                    df.scratch.q_pos0_dev.copy_from_host_async(&[0i32], &r1.stream)?;
                    r1.stream.sync()?;
                    r1.stream.begin_capture()?;
                    crate::dflash::enqueue_propose(
                        &r1.kernels, &r1.stream, df,
                        r1.weights.embed_w.ptr, r1.weights.lm_head_w.ptr, r1.weights.vocab_start as i32,
                        r1.scratch.peer_recv_blk.ptr, r1.peer_recv_blk_ptr,
                        r1.scratch.peer_flag.ptr, r1.peer_flag_ptr,
                        &mut r1.seq_counter, 0, m_ver, k_steps as i32, is_causal,
                    )?;
                    r1.stream.end_capture()
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            let (dg0, dg1) = (dg0?, dg1?);
            self.reset()?;
            if let Some(df) = &self.r0.dflash { self.r0.ctx.bind()?; df.scratch.reset(&self.r0.stream)?; self.r0.stream.sync()?; }
            if let Some(df) = &self.r1.dflash { self.r1.ctx.bind()?; df.scratch.reset(&self.r1.stream)?; self.r1.stream.sync()?; }
            (g0, g1, dg0, dg1)
        };

        // 1. Prefill prompt with aux_tap enabled -> push context KV
        let t0 = Instant::now();
        let mut prev_ctx = [EOS_TOKEN_ID, EOS_TOKEN_ID];
        let mut pos = 0i32;
        let mut last_out = 0i32;
        let mut i = 0usize;
        let mut token_counts: HashMap<i32, u32> = HashMap::new();
        for &tok in prompt { *token_counts.entry(tok).or_insert(0) += 1; }
        while i < prompt.len() {
            let end = (i + 8).min(prompt.len());
            let chunk = &prompt[i..end];
            let out = self.forward_tokens_mode(chunk, pos, prev_ctx, false, true)?;
            let cpos: Vec<i32> = (0..chunk.len() as i32).map(|j| pos + j).collect();
            self.dflash_push_context(&cpos)?;
            last_out = *out.last().unwrap();
            let len = chunk.len();
            prev_ctx = if len >= 2 { [chunk[len - 2], chunk[len - 1]] } else { [prev_ctx[1], chunk[0]] };
            pos += len as i32;
            i = end;
        }
        let mut bonus_tok = last_out;
        let ttft_ms = t0.elapsed().as_secs_f32() * 1000.0;
        let mut generated = vec![bonus_tok];
        *token_counts.entry(bonus_tok).or_insert(0) += 1;

        let td = Instant::now();
        let mut rounds = 0usize;
        let mut total_acc = 0usize;
        let mut sum_tgt_ms = 0.0f32;
        let mut sum_dft_ms = 0.0f32;
        let mut sum_cmt_ms = 0.0f32;
        self.reset_peer_flags()?;

        let mut drafts = vec![0i32; k_steps];
        while generated.len() < max_new_tokens {
            // Draft k tokens via CUDA graph
            let t_d = Instant::now();
            let mut q_toks = [crate::dflash::DF_MASK_TOKEN_ID; 8];
            q_toks[0] = bonus_tok;
            let bar = Arc::new(Barrier::new(2));
            let b0 = bar.clone();
            let r0 = &self.r0; let r1 = &self.r1;
            let dg0r = &dg0; let dg1r = &dg1;
            let (e0, e1) = std::thread::scope(|sc| {
                let h0 = sc.spawn(move || -> Result<(), String> {
                    r0.ctx.bind()?;
                    let df = r0.dflash.as_ref().unwrap();
                    df.scratch.q_tok_ids.copy_from_host_async(&q_toks[..m_ver as usize], &r0.stream)?;
                    df.scratch.anchor_id.copy_from_host_async(&[bonus_tok], &r0.stream)?;
                    df.scratch.q_pos0_dev.copy_from_host_async(&[pos], &r0.stream)?;
                    b0.wait();
                    dg0r.launch(&r0.stream)?;
                    r0.stream.sync()
                });
                let h1 = sc.spawn(move || -> Result<(), String> {
                    r1.ctx.bind()?;
                    let df = r1.dflash.as_ref().unwrap();
                    df.scratch.q_tok_ids.copy_from_host_async(&q_toks[..m_ver as usize], &r1.stream)?;
                    df.scratch.anchor_id.copy_from_host_async(&[bonus_tok], &r1.stream)?;
                    df.scratch.q_pos0_dev.copy_from_host_async(&[pos], &r1.stream)?;
                    bar.wait();
                    dg1r.launch(&r1.stream)?;
                    r1.stream.sync()
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            e0?; e1?;
            self.r0.ctx.bind()?;
            self.r0.dflash.as_ref().unwrap().scratch.draft_ids.copy_to_host(&mut drafts)?;
            sum_dft_ms += t_d.elapsed().as_secs_f32() * 1000.0;

            // Verify [bonus_tok, d0, ..., d_{k-1}] with exact FP16 logits!
            let t_v = Instant::now();
            let mut vtoks = Vec::with_capacity(m_ver as usize);
            vtoks.push(bonus_tok);
            vtoks.extend_from_slice(&drafts);
            let bar = Arc::new(Barrier::new(2));
            let b0 = bar.clone();
            let r0 = &self.r0; let r1 = &self.r1;
            let g0r = &g0; let g1r = &g1; let vr = vtoks.as_slice();
            let (e0, e1) = std::thread::scope(|sc| {
                let h0 = sc.spawn(move || -> Result<(), String> {
                    r0.ctx.bind()?;
                    r0.scratch.peer_flag.zero_async(&r0.stream)?;
                    Self::upload_step_inputs(r0, vr, pos, prev_ctx)?;
                    r0.stream.sync()?;
                    b0.wait();
                    g0r.launch(&r0.stream)?;
                    r0.stream.sync()
                });
                let h1 = sc.spawn(move || -> Result<(), String> {
                    r1.ctx.bind()?;
                    r1.scratch.peer_flag.zero_async(&r1.stream)?;
                    Self::upload_step_inputs(r1, vr, pos, prev_ctx)?;
                    r1.stream.sync()?;
                    bar.wait();
                    g1r.launch(&r1.stream)?;
                    r1.stream.sync()
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            e0?; e1?;
            let nbytes_l = (m_ver as usize) * VOCAB_LOCAL;
            self.r0.ctx.bind()?;
            self.r0.scratch.lm_logits_f16.copy_to_host(&mut self.r0.lm_logits_host.as_mut_slice()[..nbytes_l])?;
            self.r1.ctx.bind()?;
            self.r1.scratch.lm_logits_f16.copy_to_host(&mut self.r1.lm_logits_host.as_mut_slice()[..nbytes_l])?;
            sum_tgt_ms += t_v.elapsed().as_secs_f32() * 1000.0;

            // Exact lossless rejection sampling!
            let s0 = self.r0.lm_logits_host.as_slice();
            let s1 = self.r1.lm_logits_host.as_slice();
            let rows0: Vec<&[u16]> = (0..m_ver as usize).map(|j| &s0[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL]).collect();
            let rows1: Vec<&[u16]> = (0..m_ver as usize).map(|j| &s1[j * VOCAB_LOCAL..(j + 1) * VOCAB_LOCAL]).collect();
            let (matched, outcomes) = crate::sampler::verify_dflash_sampled(&drafts, &rows0, &rows1, params, &token_counts, &mut rng);
            let n_acc = matched + 1;
            for oc in &outcomes {
                if generated.len() < max_new_tokens {
                    generated.push(oc.token);
                    *token_counts.entry(oc.token).or_insert(0) += 1;
                }
            }
            let next_bonus = outcomes.last().unwrap().token;

            // Commit exact state + push accepted context to DFlash2!
            let t_c = Instant::now();
            let cpos: Vec<i32> = (0..n_acc as i32).map(|j| pos + j).collect();
            for r in [&self.r0, &self.r1] {
                r.ctx.bind()?;
                r.scratch.peer_flag.zero_async(&r.stream)?;
                r.commit_spec_state(0, matched)?;
                let df = r.dflash.as_ref().unwrap();
                df.scratch.ctx_pos.copy_from_host_async(&cpos, &r.stream)?;
                crate::dflash::enqueue_push_context(&r.kernels, &r.stream, df, n_acc as i32)?;
                r.stream.sync()?;
            }
            sum_cmt_ms += t_c.elapsed().as_secs_f32() * 1000.0;

            let accepted_in: Vec<i32> = std::iter::once(bonus_tok).chain(drafts[..matched].iter().copied()).collect();
            prev_ctx = if n_acc >= 2 { [accepted_in[n_acc - 2], accepted_in[n_acc - 1]] } else { [prev_ctx[1], accepted_in[0]] };
            pos += n_acc as i32;
            bonus_tok = next_bonus;
            rounds += 1;
            total_acc += n_acc;
        }

        let decode_ms = td.elapsed().as_secs_f32() * 1000.0;
        let gen_new = generated.len().saturating_sub(1);
        let tok_per_s = if decode_ms > 0.0 { gen_new as f32 * 1000.0 / decode_ms } else { 0.0 };
        let rn = rounds.max(1) as f32;
        let st = SpecStats {
            ttft_ms, decode_ms, tok_per_s, rounds, total_accepted: total_acc,
            mean_al: total_acc as f32 / rn,
            avg_target_ms: sum_tgt_ms / rn,
            avg_draft_ms: sum_dft_ms / rn,
            avg_commit_ms: sum_cmt_ms / rn,
        };
        self.r0.ctx.bind()?; drop(g0); drop(dg0);
        self.r1.ctx.bind()?; drop(g1); drop(dg1);
        Ok((generated, st))
    }

    pub fn profile_dflash_phases(&mut self, k_steps: usize, ctx_len: usize, iters: usize) -> Result<(), String> {
        let m = (k_steps + 1) as i32;
        let prompt: Vec<i32> = (0..ctx_len).map(|i| 100 + (i as i32 % 500)).collect();
        self.reset()?;
        if let Some(df) = &self.r0.dflash { self.r0.ctx.bind()?; df.scratch.reset(&self.r0.stream)?; self.r0.stream.sync()?; }
        if let Some(df) = &self.r1.dflash { self.r1.ctx.bind()?; df.scratch.reset(&self.r1.stream)?; self.r1.stream.sync()?; }
        let mut pos = 0i32;
        let mut i = 0usize;
        while i < prompt.len() {
            let end = (i + 8).min(prompt.len());
            let chunk = &prompt[i..end];
            let _ = self.forward_tokens_mode(chunk, pos, [EOS_TOKEN_ID, EOS_TOKEN_ID], false, true)?;
            let cpos: Vec<i32> = (0..chunk.len() as i32).map(|j| pos + j).collect();
            self.dflash_push_context(&cpos)?;
            pos += chunk.len() as i32;
            i = end;
        }
        // Raw CUDA-Graph replay benchmark for DFlash2 propose
        self.reset_peer_flags()?;
        let r0 = &mut self.r0;
        let r1 = &mut self.r1;
        let (dg0, dg1) = std::thread::scope(|sc| {
            let h0 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                r0.ctx.bind()?;
                let df = r0.dflash.as_ref().unwrap();
                df.scratch.q_pos0_dev.copy_from_host_async(&[pos], &r0.stream)?;
                r0.stream.sync()?;
                r0.stream.begin_capture()?;
                crate::dflash::enqueue_propose(
                    &r0.kernels, &r0.stream, df,
                    r0.weights.embed_w.ptr, r0.weights.lm_head_w.ptr, r0.weights.vocab_start as i32,
                    r0.scratch.peer_recv_blk.ptr, r0.peer_recv_blk_ptr,
                    r0.scratch.peer_flag.ptr, r0.peer_flag_ptr,
                    &mut r0.seq_counter, pos, m, k_steps as i32, 1,
                )?;
                r0.stream.end_capture()
            });
            let h1 = sc.spawn(move || -> Result<CudaGraphExec, String> {
                r1.ctx.bind()?;
                let df = r1.dflash.as_ref().unwrap();
                df.scratch.q_pos0_dev.copy_from_host_async(&[pos], &r1.stream)?;
                r1.stream.sync()?;
                r1.stream.begin_capture()?;
                crate::dflash::enqueue_propose(
                    &r1.kernels, &r1.stream, df,
                    r1.weights.embed_w.ptr, r1.weights.lm_head_w.ptr, r1.weights.vocab_start as i32,
                    r1.scratch.peer_recv_blk.ptr, r1.peer_recv_blk_ptr,
                    r1.scratch.peer_flag.ptr, r1.peer_flag_ptr,
                    &mut r1.seq_counter, pos, m, k_steps as i32, 1,
                )?;
                r1.stream.end_capture()
            });
            (h0.join().unwrap(), h1.join().unwrap())
        });
        let (dg0, dg1) = (dg0?, dg1?);
        let run_g = |r0: &RankState, r1: &RankState, dg0: &CudaGraphExec, dg1: &CudaGraphExec| -> Result<(), String> {
            r0.ctx.bind()?; r0.scratch.peer_flag.zero_async(&r0.stream)?;
            r1.ctx.bind()?; r1.scratch.peer_flag.zero_async(&r1.stream)?;
            r0.ctx.bind()?; r0.stream.sync()?;
            r1.ctx.bind()?; r1.stream.sync()?;
            let bar = Arc::new(Barrier::new(2));
            let b0 = bar.clone();
            let (a, b) = std::thread::scope(|sc| {
                let h0 = sc.spawn(move || -> Result<(), String> { r0.ctx.bind()?; b0.wait(); dg0.launch(&r0.stream)?; r0.stream.sync() });
                let h1 = sc.spawn(move || -> Result<(), String> { r1.ctx.bind()?; bar.wait(); dg1.launch(&r1.stream)?; r1.stream.sync() });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            a?; b?;
            Ok(())
        };
        for _ in 0..5 { run_g(&self.r0, &self.r1, &dg0, &dg1)?; }
        let tg = Instant::now();
        for _ in 0..20 { run_g(&self.r0, &self.r1, &dg0, &dg1)?; }
        let raw_g_ms = tg.elapsed().as_secs_f32() * 1000.0 / 20.0;
        self.r0.ctx.bind()?; drop(dg0);
        self.r1.ctx.bind()?; drop(dg1);

        // Per-phase CUDA-event profile on Rank 0
        const DF_NAMES: [&str; 10] = [
            "embed + init_res_rmsnorm",
            "attn_conv_proj+prep (5x)",
            "qkv_proj + norm_rope (5x)",
            "sliding_attn (5x)",
            "o_proj+P2P+finish (5x)",
            "mlp_conv_proj+prep (5x)",
            "gate_up+silu_scaled (5x)",
            "down_proj+P2P+finish (5x)",
            "lm_head topk16 (1+2+3)",
            "selector (proj+edge+walk)",
        ];
        let mut acc = [0.0f32; 10];
        let mut total_e2e = 0.0f32;
        for it in 0..(iters + 3) {
            self.reset_peer_flags()?;
            let r0 = &mut self.r0;
            let r1 = &mut self.r1;
            let bar = Arc::new(Barrier::new(2));
            let b0 = bar.clone();
            let t0 = Instant::now();
            let (a, b) = std::thread::scope(|sc| {
                let h0 = sc.spawn(move || -> Result<[f32; 10], String> {
                    let mut local_acc = [0.0f32; 10];
                    r0.ctx.bind()?;
                    let df = r0.dflash.as_ref().unwrap();
                    b0.wait();
                    crate::dflash::enqueue_propose_prof(
                        &r0.kernels, &r0.stream, df,
                        r0.weights.embed_w.ptr, r0.weights.lm_head_w.ptr, r0.weights.vocab_start as i32,
                        r0.scratch.peer_recv_blk.ptr, r0.peer_recv_blk_ptr,
                        r0.scratch.peer_flag.ptr, r0.peer_flag_ptr,
                        &mut r0.seq_counter, m, k_steps as i32, 1,
                        if it >= 3 { Some(&mut local_acc) } else { None },
                    )?;
                    r0.stream.sync()?;
                    Ok(local_acc)
                });
                let h1 = sc.spawn(move || -> Result<(), String> {
                    r1.ctx.bind()?;
                    let df = r1.dflash.as_ref().unwrap();
                    bar.wait();
                    crate::dflash::enqueue_propose_prof(
                        &r1.kernels, &r1.stream, df,
                        r1.weights.embed_w.ptr, r1.weights.lm_head_w.ptr, r1.weights.vocab_start as i32,
                        r1.scratch.peer_recv_blk.ptr, r1.peer_recv_blk_ptr,
                        r1.scratch.peer_flag.ptr, r1.peer_flag_ptr,
                        &mut r1.seq_counter, m, k_steps as i32, 1,
                        None,
                    )?;
                    r1.stream.sync()
                });
                (h0.join().unwrap(), h1.join().unwrap())
            });
            let it_acc = a?; b?;
            if it >= 3 {
                total_e2e += t0.elapsed().as_secs_f32() * 1000.0;
                for j in 0..10 { acc[j] += it_acc[j]; }
            }
        }
        // Time commit_spec_state & push_context standalone
        let mut cmt_ms = 0.0f32;
        let mut psh_ms = 0.0f32;
        for _ in 0..iters {
            self.r0.ctx.bind()?;
            let e0 = CudaEvent::new(true)?; let e1 = CudaEvent::new(true)?; let e2 = CudaEvent::new(true)?;
            e0.record(&self.r0.stream)?;
            self.r0.commit_spec_state(0, 2)?;
            e1.record(&self.r0.stream)?;
            let df = self.r0.dflash.as_ref().unwrap();
            crate::dflash::enqueue_push_context(&self.r0.kernels, &self.r0.stream, df, 3)?;
            e2.record(&self.r0.stream)?;
            self.r0.stream.sync()?;
            cmt_ms += CudaEvent::elapsed_ms(&e0, &e1)?;
            psh_ms += CudaEvent::elapsed_ms(&e1, &e2)?;
        }
        let inv = 1.0 / (iters as f32);
        let sum_p: f32 = acc.iter().sum::<f32>() * inv;
        println!("=== DFlash2 CUDA-Event Profile (k={k_steps}, ctx_len={ctx_len}, raw_graph={raw_g_ms:.3} ms) ===");
        for j in 0..10 {
            let v = acc[j] * inv;
            println!("  {:<28}: {:7.3} ms ({:5.1}%)", DF_NAMES[j], v, v * 100.0 / sum_p.max(0.001));
        }
        println!("  Sum of draft events         : {:7.3} ms", sum_p);
        println!("  Eager e2e draft wall        : {:7.3} ms", total_e2e * inv);
        println!("  commit_spec_state (1 launch): {:7.3} ms", cmt_ms * inv);
        println!("  push_context (3 tok)        : {:7.3} ms", psh_ms * inv);
        Ok(())
    }
}
