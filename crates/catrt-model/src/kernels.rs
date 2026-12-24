//! Typed Rust wrappers over the pure-Rust SM70 CUBIN (`catrt_kernels_sm70.cubin`).

use catrt_cuda::{CUdeviceptr, CudaFunc, CudaModule, CudaStream};
use std::ffi::c_void;

pub struct Sm70Kernels {
    pub _module: CudaModule,
    // HC
    pub hc_embed_init_f16: CudaFunc,
    pub hc_embed_local_f16: CudaFunc,
    pub hc_embed_add_broadcast_p2p_f16: CudaFunc,
    pub hc_rms_norm_f16: CudaFunc,
    pub hc_rms_norm_inj_f16: CudaFunc,
    pub hc_combine_rms_norm_p2p_f16: CudaFunc,
    pub hc_combine_rms_norm_inj_p2p_f16: CudaFunc,
    pub hc_split_silu_inj_f16: CudaFunc,
    pub hc_up_mix_hmma_prefill: CudaFunc,
    pub hc_up_mix_hmma_64x64_v2: CudaFunc,
    pub hc_up_mix_hmma_32x32_v2: CudaFunc,
    pub hc_down_silu_hmma_64x128: CudaFunc,
    pub hc_down_reduce_silu_inj_f16: CudaFunc,
    pub hc_down_reduce_silu_inj_part_f16: CudaFunc,
    pub hc_pack_m8_down_inj_f16: CudaFunc,
    pub hc_pack_m8_up_f16: CudaFunc,
    pub hc_pack_m8_up_bn8_f16: CudaFunc,
    pub hc_down_silu_inj_m8_packed: CudaFunc,
    pub hc_down_silu_inj_fast_m8: CudaFunc,
    pub hc_up_mix_m8_packed: CudaFunc,
    pub hc_up_mix_m8_packed_bn8: CudaFunc,
    // GEMM / P2P / LM head
    pub gemv_fp16_m8: CudaFunc,
    pub gemm_fp16_hmma_128x128_v2: CudaFunc,
    pub gemm_fp16_hmma_128x128_v3: CudaFunc,
    pub gemm_fp16_hmma_128x128_w64x64: CudaFunc,
    pub gemm_fp16_hmma_64x64: CudaFunc,
    pub gemm_fp16_hmma_64x64_v2: CudaFunc,
    pub gemm_fp16_hmma_32x32: CudaFunc,
    pub gemm_fp16_hmma_64x64_splitk: CudaFunc,
    pub gemm_fp16_hmma_64x64_splitk_v2: CudaFunc,
    pub gemm_fp16_hmma_m16_bn16: CudaFunc,
    pub gemm_fp16_hmma_m16_splitk: CudaFunc,
    pub splitk_reduce_f32_to_f16: CudaFunc,
    pub gemv_fp16_k2048_fast_m8: CudaFunc,
    pub gemv_fp16_k2048_persist_m8: CudaFunc,
    pub pack_fp16_k2048_hmma_m8: CudaFunc,
    pub gemm_fp16_k2048_m8_packed: CudaFunc,
    pub pack_fp16_hmma_m8: CudaFunc,
    pub gemm_fp16_m8_packed: CudaFunc,
    pub p2p_signal_seq: CudaFunc,
    pub p2p_wait_and_add_f16: CudaFunc,
    pub lm_head_block_argmax_m8_f16: CudaFunc,
    pub lm_head_reduce_argmax_f32: CudaFunc,
    pub tp2_merge_argmax_i32: CudaFunc,
    pub lm_logits_row_max_f16: CudaFunc,
    pub lm_logits_reduce_max_zero_f32: CudaFunc,
    pub lm_logits_filter_sumexp_p2p_f16: CudaFunc,
    // MoE NVFP4
    pub moe_softmax_topk8_f16: CudaFunc,
    pub moe_nvfp4_w13_swiglu_v2_m8: CudaFunc,
    pub moe_nvfp4_w13_swiglu_v3_m8: CudaFunc,
    pub moe_nvfp4_w2_shared_grouped_p2p_m8: CudaFunc,
    pub moe_softmax_topk8_plan_fast_m8: CudaFunc,
    pub moe_router_shared_gu_fast_m8: CudaFunc,
    pub moe_router_shared_gu_v2_m8: CudaFunc,
    pub moe_split_router_shared_swiglu_f16: CudaFunc,
    pub moe_plan_routes_prefill: CudaFunc,
    pub moe_plan_tiles_prefill: CudaFunc,
    pub moe_plan_tiles_prefill_bm32: CudaFunc,
    pub moe_plan_tiles_prefill_bm16: CudaFunc,
    pub moe_nvfp4_w13_swiglu_hmma_prefill_bm16: CudaFunc,
    pub moe_nvfp4_w2_hmma_prefill_bm16_f16: CudaFunc,
    pub moe_nvfp4_w13_swiglu_hmma_prefill_bm16_v2: CudaFunc,
    pub moe_nvfp4_w2_hmma_prefill_bm16_v2_f16: CudaFunc,
    pub moe_nvfp4_w13_swiglu_hmma_prefill_bm32: CudaFunc,
    pub moe_nvfp4_w2_hmma_prefill_bm32_f16: CudaFunc,
    pub moe_nvfp4_w13_swiglu_hmma_prefill_bm32_v2: CudaFunc,
    pub moe_nvfp4_w2_hmma_prefill_bm32_v2_f16: CudaFunc,
    pub moe_nvfp4_w13_swiglu_hmma_prefill: CudaFunc,
    pub moe_nvfp4_w2_hmma_prefill_f16: CudaFunc,
    pub moe_nvfp4_w13_swiglu_hmma_prefill_v2: CudaFunc,
    pub moe_nvfp4_w2_hmma_prefill_v2_f16: CudaFunc,
    pub moe_reduce_8_shared_p2p_f16: CudaFunc,
    // GDN
    pub gdn_conv1d_silu_f16: CudaFunc,
    pub gdn_delta_rule_gated_norm_f16: CudaFunc,
    pub gdn_rmsnorm_gated_inplace_f16: CudaFunc,
    pub gdn_chunk_prep_qkv_gate_f16: CudaFunc,
    pub gdn_chunk_prep_qkv_gate_v2_f16: CudaFunc,
    pub gdn_update_conv_state_f16: CudaFunc,
    pub gdn_chunk_prep_ap_sm70_f16: CudaFunc,
    pub gdn_chunk_prep_ap_sm70_v2_f16: CudaFunc,
    pub gdn_chunk_recurrent_sm70_f32: CudaFunc,
    pub gdn_chunk_recurrent_sm70_v2_f32: CudaFunc,
    pub gdn_chunk_gated_rmsnorm_f16: CudaFunc,
    pub gdn_chunk_gated_rmsnorm_v2_f16: CudaFunc,
    // PLE
    pub ple_ngram_hash_i64: CudaFunc,
    pub ple_gather_uva_bf16_to_f16: CudaFunc,
    pub ple_gate_norm_f16: CudaFunc,
    pub ple_dilated_conv_add_f16: CudaFunc,
    pub ple_dilated_conv_add_prefill_f16: CudaFunc,
    pub ple_update_conv_state_f16: CudaFunc,
    // QSA
    pub qsa_prep_qk_rope_fp8_write: CudaFunc,
    pub qsa_fp8_causal_attn_decode_f16: CudaFunc,
    pub qsa_indexer_prep_f16: CudaFunc,
    pub qsa_update_raw_k_ring_f16: CudaFunc,
    pub qsa_indexer_score_f16: CudaFunc,
    pub qsa_indexer_score_m8_f16: CudaFunc,
    pub qsa_indexer_score_hmma_f16: CudaFunc,
    pub qsa_indexer_score_hmma_v2_f16: CudaFunc,
    pub qsa_topk_groups_expand_i32: CudaFunc,
    pub qsa_topk_groups_expand_v2_i32: CudaFunc,
    pub qsa_fp8_causal_flash_hmma_f16: CudaFunc,
    pub qsa_fp8_sparse_attn_hmma_f16: CudaFunc,
    pub qsa_fp8_sparse_attn_hmma_v2_f16: CudaFunc,
    pub qsa_fp8_causal_flash_decode_splitkv_f16: CudaFunc,
    pub qsa_fp8_sparse_attn_splitkv_hmma_f16: CudaFunc,
    pub qsa_fp8_flash_decode_reduce_f16: CudaFunc,
    // DFlash2, Prefix State & Glue
    pub rms_norm_f16: CudaFunc,
    pub dflash_score_edges_f16: CudaFunc,
    pub copy_aux_tap_f16: CudaFunc,
    pub dflash_embed_lookup_p2p_f16: CudaFunc,
    pub dflash_p2p_init_res_rmsnorm_f16: CudaFunc,
    pub dflash_grouped_conv_prepare_f16: CudaFunc,
    pub dflash_ctx_kv_norm_rope_store_f16: CudaFunc,
    pub dflash_qkv_norm_rope_f16: CudaFunc,
    pub dflash_sliding_attn_m8_f16: CudaFunc,
    pub dflash_sliding_attn_splitkv_hmma_f16: CudaFunc,
    pub dflash_sliding_attn_reduce_f16: CudaFunc,
    pub dflash_silu_mul_scaled_f16: CudaFunc,
    pub dflash_p2p_finish_res_rmsnorm_f16: CudaFunc,
    pub lm_head_block_topk16_m8_f16: CudaFunc,
    pub lm_head_merge_topk16_p2p_f16: CudaFunc,
    pub tp2_merge_topk16_f16: CudaFunc,
    pub dflash_selector_greedy_walk_i32: CudaFunc,
    pub dflash_draft_to_verify_toks_i32: CudaFunc,
    pub commit_spec_gdn_ple_kernel: CudaFunc,
    pub commit_spec_gdn_ple_batch2_kernel: CudaFunc,
    pub prefix_state_copy_kernel: CudaFunc,
}

impl Sm70Kernels {
    pub fn load(cubin_path: &str) -> Result<Self, String> {
        let m = CudaModule::load_file(cubin_path)?;
        let g = |n: &str| m.get_function(n);
        let g_carve100 = |n: &str| -> Result<CudaFunc, String> {
            let f = m.get_function(n)?;
            f.set_preferred_smem_carveout(100)?;
            Ok(f)
        };
        Ok(Self {
            hc_embed_init_f16: g("hc_embed_init_f16")?,
            hc_embed_local_f16: g("hc_embed_local_f16")?,
            hc_embed_add_broadcast_p2p_f16: g("hc_embed_add_broadcast_p2p_f16")?,
            hc_rms_norm_f16: g("hc_rms_norm_f16")?,
            hc_rms_norm_inj_f16: g("hc_rms_norm_inj_f16")?,
            hc_combine_rms_norm_p2p_f16: g("hc_combine_rms_norm_p2p_f16")?,
            hc_combine_rms_norm_inj_p2p_f16: g("hc_combine_rms_norm_inj_p2p_f16")?,
            hc_split_silu_inj_f16: g("hc_split_silu_inj_f16")?,
            hc_up_mix_hmma_prefill: g("hc_up_mix_hmma_prefill")?,
            hc_up_mix_hmma_64x64_v2: g_carve100("hc_up_mix_hmma_64x64_v2")?,
            hc_up_mix_hmma_32x32_v2: g_carve100("hc_up_mix_hmma_32x32_v2")?,
            hc_down_silu_hmma_64x128: g("hc_down_silu_hmma_64x128")?,
            hc_down_reduce_silu_inj_f16: g("hc_down_reduce_silu_inj_f16")?,
            hc_down_reduce_silu_inj_part_f16: g("hc_down_reduce_silu_inj_part_f16")?,
            hc_pack_m8_down_inj_f16: g("hc_pack_m8_down_inj_f16")?,
            hc_pack_m8_up_f16: g("hc_pack_m8_up_f16")?,
            hc_pack_m8_up_bn8_f16: g("hc_pack_m8_up_bn8_f16")?,
            hc_down_silu_inj_m8_packed: g("hc_down_silu_inj_m8_packed")?,
            hc_down_silu_inj_fast_m8: g("hc_down_silu_inj_fast_m8")?,
            hc_up_mix_m8_packed: g("hc_up_mix_m8_packed")?,
            hc_up_mix_m8_packed_bn8: g("hc_up_mix_m8_packed_bn8")?,
            gemv_fp16_m8: g("gemv_fp16_m8")?,
            gemm_fp16_hmma_128x128_v2: g("gemm_fp16_hmma_128x128_v2")?,
            gemm_fp16_hmma_128x128_v3: g("gemm_fp16_hmma_128x128_v3")?,
            gemm_fp16_hmma_128x128_w64x64: g_carve100("gemm_fp16_hmma_128x128_w64x64")?,
            gemm_fp16_hmma_64x64: g("gemm_fp16_hmma_64x64")?,
            gemm_fp16_hmma_64x64_v2: g_carve100("gemm_fp16_hmma_64x64_v2")?,
            gemm_fp16_hmma_32x32: g("gemm_fp16_hmma_32x32")?,
            gemm_fp16_hmma_64x64_splitk: g("gemm_fp16_hmma_64x64_splitk")?,
            gemm_fp16_hmma_64x64_splitk_v2: g_carve100("gemm_fp16_hmma_64x64_splitk_v2")?,
            gemm_fp16_hmma_m16_bn16: g("gemm_fp16_hmma_m16_bn16")?,
            gemm_fp16_hmma_m16_splitk: g("gemm_fp16_hmma_m16_splitk")?,
            splitk_reduce_f32_to_f16: g("splitk_reduce_f32_to_f16")?,
            gemv_fp16_k2048_fast_m8: g("gemv_fp16_k2048_fast_m8")?,
            gemv_fp16_k2048_persist_m8: g("gemv_fp16_k2048_persist_m8")?,
            pack_fp16_k2048_hmma_m8: g("pack_fp16_k2048_hmma_m8")?,
            gemm_fp16_k2048_m8_packed: g("gemm_fp16_k2048_m8_packed")?,
            pack_fp16_hmma_m8: g("pack_fp16_hmma_m8")?,
            gemm_fp16_m8_packed: g("gemm_fp16_m8_packed")?,
            p2p_signal_seq: g("p2p_signal_seq")?,
            p2p_wait_and_add_f16: g("p2p_wait_and_add_f16")?,
            lm_head_block_argmax_m8_f16: g("lm_head_block_argmax_m8_f16")?,
            lm_head_reduce_argmax_f32: g("lm_head_reduce_argmax_f32")?,
            tp2_merge_argmax_i32: g("tp2_merge_argmax_i32")?,
            lm_logits_row_max_f16: g("lm_logits_row_max_f16")?,
            lm_logits_reduce_max_zero_f32: g("lm_logits_reduce_max_zero_f32")?,
            lm_logits_filter_sumexp_p2p_f16: g("lm_logits_filter_sumexp_p2p_f16")?,
            moe_softmax_topk8_f16: g("moe_softmax_topk8_f16")?,
            moe_nvfp4_w13_swiglu_v2_m8: g("moe_nvfp4_w13_swiglu_v2_m8")?,
            moe_nvfp4_w13_swiglu_v3_m8: g("moe_nvfp4_w13_swiglu_v3_m8")?,
            moe_nvfp4_w2_shared_grouped_p2p_m8: g("moe_nvfp4_w2_shared_grouped_p2p_m8")?,
            moe_softmax_topk8_plan_fast_m8: g("moe_softmax_topk8_plan_fast_m8")?,
            moe_router_shared_gu_fast_m8: g("moe_router_shared_gu_fast_m8")?,
            moe_router_shared_gu_v2_m8: g("moe_router_shared_gu_v2_m8")?,
            moe_split_router_shared_swiglu_f16: g("moe_split_router_shared_swiglu_f16")?,
            moe_plan_routes_prefill: g("moe_plan_routes_prefill")?,
            moe_plan_tiles_prefill: g("moe_plan_tiles_prefill")?,
            moe_plan_tiles_prefill_bm32: g("moe_plan_tiles_prefill_bm32")?,
            moe_plan_tiles_prefill_bm16: g("moe_plan_tiles_prefill_bm16")?,
            moe_nvfp4_w13_swiglu_hmma_prefill_bm16: g_carve100("moe_nvfp4_w13_swiglu_hmma_prefill_bm16")?,
            moe_nvfp4_w2_hmma_prefill_bm16_f16: g_carve100("moe_nvfp4_w2_hmma_prefill_bm16_f16")?,
            moe_nvfp4_w13_swiglu_hmma_prefill_bm16_v2: g_carve100("moe_nvfp4_w13_swiglu_hmma_prefill_bm16_v2")?,
            moe_nvfp4_w2_hmma_prefill_bm16_v2_f16: g_carve100("moe_nvfp4_w2_hmma_prefill_bm16_v2_f16")?,
            moe_nvfp4_w13_swiglu_hmma_prefill_bm32: g("moe_nvfp4_w13_swiglu_hmma_prefill_bm32")?,
            moe_nvfp4_w2_hmma_prefill_bm32_f16: g("moe_nvfp4_w2_hmma_prefill_bm32_f16")?,
            moe_nvfp4_w13_swiglu_hmma_prefill_bm32_v2: g_carve100("moe_nvfp4_w13_swiglu_hmma_prefill_bm32_v2")?,
            moe_nvfp4_w2_hmma_prefill_bm32_v2_f16: g_carve100("moe_nvfp4_w2_hmma_prefill_bm32_v2_f16")?,
            moe_nvfp4_w13_swiglu_hmma_prefill: g("moe_nvfp4_w13_swiglu_hmma_prefill")?,
            moe_nvfp4_w2_hmma_prefill_f16: g("moe_nvfp4_w2_hmma_prefill_f16")?,
            moe_nvfp4_w13_swiglu_hmma_prefill_v2: g_carve100("moe_nvfp4_w13_swiglu_hmma_prefill_v2")?,
            moe_nvfp4_w2_hmma_prefill_v2_f16: g_carve100("moe_nvfp4_w2_hmma_prefill_v2_f16")?,
            moe_reduce_8_shared_p2p_f16: g("moe_reduce_8_shared_p2p_f16")?,
            gdn_conv1d_silu_f16: g("gdn_conv1d_silu_f16")?,
            gdn_delta_rule_gated_norm_f16: g("gdn_delta_rule_gated_norm_f16")?,
            gdn_rmsnorm_gated_inplace_f16: g("gdn_rmsnorm_gated_inplace_f16")?,
            gdn_chunk_prep_qkv_gate_f16: g("gdn_chunk_prep_qkv_gate_f16")?,
            gdn_chunk_prep_qkv_gate_v2_f16: g("gdn_chunk_prep_qkv_gate_v2_f16")?,
            gdn_update_conv_state_f16: g("gdn_update_conv_state_f16")?,
            gdn_chunk_prep_ap_sm70_f16: g("gdn_chunk_prep_ap_sm70_f16")?,
            gdn_chunk_prep_ap_sm70_v2_f16: g_carve100("gdn_chunk_prep_ap_sm70_v2_f16")?,
            gdn_chunk_recurrent_sm70_f32: {
                let f = g("gdn_chunk_recurrent_sm70_f32")?;
                f.set_max_dynamic_smem(65152)?;
                f
            },
            gdn_chunk_recurrent_sm70_v2_f32: {
                let f = g("gdn_chunk_recurrent_sm70_v2_f32")?;
                f.set_max_dynamic_smem(61056)?;
                f
            },
            gdn_chunk_gated_rmsnorm_f16: g("gdn_chunk_gated_rmsnorm_f16")?,
            gdn_chunk_gated_rmsnorm_v2_f16: g("gdn_chunk_gated_rmsnorm_v2_f16")?,
            ple_ngram_hash_i64: g("ple_ngram_hash_i64")?,
            ple_gather_uva_bf16_to_f16: g("ple_gather_uva_bf16_to_f16")?,
            ple_gate_norm_f16: g("ple_gate_norm_f16")?,
            ple_dilated_conv_add_f16: g("ple_dilated_conv_add_f16")?,
            ple_dilated_conv_add_prefill_f16: g("ple_dilated_conv_add_prefill_f16")?,
            ple_update_conv_state_f16: g("ple_update_conv_state_f16")?,
            qsa_prep_qk_rope_fp8_write: g("qsa_prep_qk_rope_fp8_write")?,
            qsa_fp8_causal_attn_decode_f16: g("qsa_fp8_causal_attn_decode_f16")?,
            qsa_indexer_prep_f16: g("qsa_indexer_prep_f16")?,
            qsa_update_raw_k_ring_f16: g("qsa_update_raw_k_ring_f16")?,
            qsa_indexer_score_f16: g("qsa_indexer_score_f16")?,
            qsa_indexer_score_m8_f16: g("qsa_indexer_score_m8_f16")?,
            qsa_indexer_score_hmma_f16: g("qsa_indexer_score_hmma_f16")?,
            qsa_indexer_score_hmma_v2_f16: g_carve100("qsa_indexer_score_hmma_v2_f16")?,
            qsa_topk_groups_expand_i32: g("qsa_topk_groups_expand_i32")?,
            qsa_topk_groups_expand_v2_i32: g("qsa_topk_groups_expand_v2_i32")?,
            qsa_fp8_causal_flash_hmma_f16: g_carve100("qsa_fp8_causal_flash_hmma_f16")?,
            qsa_fp8_sparse_attn_hmma_f16: g_carve100("qsa_fp8_sparse_attn_hmma_f16")?,
            qsa_fp8_sparse_attn_hmma_v2_f16: g_carve100("qsa_fp8_sparse_attn_hmma_v2_f16")?,
            qsa_fp8_causal_flash_decode_splitkv_f16: g_carve100("qsa_fp8_causal_flash_decode_splitkv_f16")?,
            qsa_fp8_sparse_attn_splitkv_hmma_f16: g_carve100("qsa_fp8_sparse_attn_splitkv_hmma_f16")?,
            qsa_fp8_flash_decode_reduce_f16: g("qsa_fp8_flash_decode_reduce_f16")?,
            rms_norm_f16: g("rms_norm_f16")?,
            dflash_score_edges_f16: g("dflash_score_edges_f16")?,
            copy_aux_tap_f16: g("copy_aux_tap_f16")?,
            dflash_embed_lookup_p2p_f16: g("dflash_embed_lookup_p2p_f16")?,
            dflash_p2p_init_res_rmsnorm_f16: g("dflash_p2p_init_res_rmsnorm_f16")?,
            dflash_grouped_conv_prepare_f16: g("dflash_grouped_conv_prepare_f16")?,
            dflash_ctx_kv_norm_rope_store_f16: g("dflash_ctx_kv_norm_rope_store_f16")?,
            dflash_qkv_norm_rope_f16: g("dflash_qkv_norm_rope_f16")?,
            dflash_sliding_attn_m8_f16: g("dflash_sliding_attn_m8_f16")?,
            dflash_sliding_attn_splitkv_hmma_f16: g_carve100("dflash_sliding_attn_splitkv_hmma_f16")?,
            dflash_sliding_attn_reduce_f16: g("dflash_sliding_attn_reduce_f16")?,
            dflash_silu_mul_scaled_f16: g("dflash_silu_mul_scaled_f16")?,
            dflash_p2p_finish_res_rmsnorm_f16: g("dflash_p2p_finish_res_rmsnorm_f16")?,
            lm_head_block_topk16_m8_f16: g("lm_head_block_topk16_m8_f16")?,
            lm_head_merge_topk16_p2p_f16: g("lm_head_merge_topk16_p2p_f16")?,
            tp2_merge_topk16_f16: g("tp2_merge_topk16_f16")?,
            dflash_selector_greedy_walk_i32: g("dflash_selector_greedy_walk_i32")?,
            dflash_draft_to_verify_toks_i32: g("dflash_draft_to_verify_toks_i32")?,
            commit_spec_gdn_ple_kernel: g("commit_spec_gdn_ple_kernel")?,
            commit_spec_gdn_ple_batch2_kernel: g("commit_spec_gdn_ple_batch2_kernel")?,
            prefix_state_copy_kernel: g("prefix_state_copy_kernel")?,
            _module: m,
        })
    }

    #[inline]
    pub fn linear_f16(
        &self,
        stream: &CudaStream,
        a: CUdeviceptr,
        b: CUdeviceptr,
        c: CUdeviceptr,
        peer_c: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
    ) -> Result<(), String> {
        let mut a = a; let mut b = b; let mut c = c; let mut peer_c = peer_c;
        let mut m = m; let mut n = n; let mut k = k;
        let mut params = [
            &mut a as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut peer_c as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
        ];
        if m <= 8 {
            let gx = ((n + 3) / 4) as u32;
            unsafe { self.gemv_fp16_m8.launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut params) }
        } else if m <= 16 && (k & 63) == 0 && n >= 512 {
            let gx = ((n + 15) / 16) as u32;
            unsafe { self.gemm_fp16_hmma_m16_bn16.launch((gx, 1, 1), (128, 1, 1), 9216, stream, &mut params) }
        } else if m <= 32 || (m <= 64 && n <= 2048) {
            let gx = ((n + 31) / 32) as u32;
            let gy = ((m + 31) / 32) as u32;
            unsafe { self.gemm_fp16_hmma_32x32.launch((gx, gy, 1), (128, 1, 1), 10240, stream, &mut params) }
        } else if (k & 31) == 0 && ((m >= 256 && n >= 4096) || (m >= 512 && n >= 1536) || (m >= 1024 && n >= 768)) {
            let gx = ((n + 127) / 128) as u32;
            let gy = ((m + 127) / 128) as u32;
            unsafe { self.gemm_fp16_hmma_128x128_w64x64.launch((gx, gy, 1), (128, 1, 1), 32768, stream, &mut params) }
        } else if (k & 31) == 0 {
            let gx = ((n + 63) / 64) as u32;
            let gy = ((m + 63) / 64) as u32;
            unsafe { self.gemm_fp16_hmma_64x64_v2.launch((gx, gy, 1), (128, 1, 1), 16384, stream, &mut params) }
        } else {
            let gx = ((n + 63) / 64) as u32;
            let gy = ((m + 63) / 64) as u32;
            unsafe { self.gemm_fp16_hmma_64x64.launch((gx, gy, 1), (128, 1, 1), 20480, stream, &mut params) }
        }
    }

    #[inline]
    pub fn linear_f16_splitk(
        &self,
        stream: &CudaStream,
        a: CUdeviceptr,
        b: CUdeviceptr,
        c: CUdeviceptr,
        partial_f32: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        k_splits: i32,
    ) -> Result<(), String> {
        {
            let mut a = a; let mut b = b; let mut p = partial_f32;
            let mut m = m; let mut n = n; let mut k = k; let mut ks = k_splits;
            let mut params = [
                &mut a as *mut _ as *mut c_void,
                &mut b as *mut _ as *mut c_void,
                &mut p as *mut _ as *mut c_void,
                &mut m as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut k as *mut _ as *mut c_void,
                &mut ks as *mut _ as *mut c_void,
            ];
            let gx = ((n + 63) / 64) as u32;
            let gy = ((m + 63) / 64) as u32;
            if (k & 31) == 0 {
                unsafe { self.gemm_fp16_hmma_64x64_splitk_v2.launch((gx, gy, k_splits as u32), (128, 1, 1), 16384, stream, &mut params)?; }
            } else {
                unsafe { self.gemm_fp16_hmma_64x64_splitk.launch((gx, gy, k_splits as u32), (128, 1, 1), 20480, stream, &mut params)?; }
            }
        }
        {
            let mut p = partial_f32; let mut out = c; let mut peer: CUdeviceptr = 0;
            let mut m = m; let mut n = n; let mut ks = k_splits;
            let mut params = [
                &mut p as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut peer as *mut _ as *mut c_void,
                &mut m as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
                &mut ks as *mut _ as *mut c_void,
            ];
            let gx = (((m as usize * n as usize) + 255) / 256) as u32;
            unsafe { self.splitk_reduce_f32_to_f16.launch((gx, 1, 1), (256, 1, 1), 0, stream, &mut params) }
        }
    }

    #[inline]
    pub fn linear_f16_k2048_m8_packed(
        &self,
        stream: &CudaStream,
        a: CUdeviceptr,
        w_packed: CUdeviceptr,
        c: CUdeviceptr,
        peer_c: CUdeviceptr,
        m: i32,
        n: i32,
    ) -> Result<(), String> {
        let mut a = a; let mut wp = w_packed; let mut c = c; let mut peer_c = peer_c;
        let mut m = m; let mut n = n;
        let mut params = [
            &mut a as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut peer_c as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        let gx = (n / 16) as u32;
        unsafe { self.gemm_fp16_k2048_m8_packed.launch((gx, 1, 1), (256, 1, 1), 9472, stream, &mut params) }
    }

    #[inline]
    pub fn linear_f16_m8_packed(
        &self,
        stream: &CudaStream,
        a: CUdeviceptr,
        w_packed: CUdeviceptr,
        c: CUdeviceptr,
        peer_c: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
    ) -> Result<(), String> {
        let mut a = a; let mut wp = w_packed; let mut c = c; let mut peer_c = peer_c;
        let mut m = m; let mut n = n; let mut k = k;
        let mut params = [
            &mut a as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut peer_c as *mut _ as *mut c_void,
            &mut m as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
            &mut k as *mut _ as *mut c_void,
        ];
        let gx = (n / 16) as u32;
        unsafe { self.gemm_fp16_m8_packed.launch((gx, 1, 1), (256, 1, 1), 9472, stream, &mut params) }
    }

    pub fn linear_f16_m16(
        &self,
        stream: &CudaStream,
        a: CUdeviceptr,
        b: CUdeviceptr,
        c: CUdeviceptr,
        peer_c: CUdeviceptr,
        m: i32,
        n: i32,
        k: i32,
        splitk_buf: CUdeviceptr,
        k_splits: i32,
    ) -> Result<(), String> {
        if m <= 8 && k == 2048 && (n & 7) == 0 && n >= 1024 {
            let mut a = a; let mut b = b; let mut c = c; let mut peer_c = peer_c;
            let mut m = m; let mut n = n;
            let mut params = [
                &mut a as *mut _ as *mut c_void,
                &mut b as *mut _ as *mut c_void,
                &mut c as *mut _ as *mut c_void,
                &mut peer_c as *mut _ as *mut c_void,
                &mut m as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            let gx = (((n + 7) / 8) as u32).min(320);
            unsafe { self.gemv_fp16_k2048_persist_m8.launch((gx, 1, 1), (256, 1, 1), 128, stream, &mut params) }
        } else if m == 1 && k == 2048 {
            let mut a = a; let mut b = b; let mut c = c; let mut peer_c = peer_c;
            let mut m = m; let mut n = n;
            let mut params = [
                &mut a as *mut _ as *mut c_void,
                &mut b as *mut _ as *mut c_void,
                &mut c as *mut _ as *mut c_void,
                &mut peer_c as *mut _ as *mut c_void,
                &mut m as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            let gx = ((n + 3) / 4) as u32;
            unsafe { self.gemv_fp16_k2048_fast_m8.launch((gx, 1, 1), (128, 1, 1), 0, stream, &mut params) }
        } else if m <= 16 && (k & 63) == 0 {
            if n >= 1024 || k_splits <= 1 || splitk_buf == 0 {
                let gx = ((n + 15) / 16) as u32;
                let mut a = a; let mut b = b; let mut c = c; let mut peer_c = peer_c;
                let mut m = m; let mut n = n; let mut k = k;
                let mut params = [
                    &mut a as *mut _ as *mut c_void,
                    &mut b as *mut _ as *mut c_void,
                    &mut c as *mut _ as *mut c_void,
                    &mut peer_c as *mut _ as *mut c_void,
                    &mut m as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                    &mut k as *mut _ as *mut c_void,
                ];
                unsafe { self.gemm_fp16_hmma_m16_bn16.launch((gx, 1, 1), (128, 1, 1), 9216, stream, &mut params) }
            } else {
                let gx = ((n + 31) / 32) as u32;
                let mut a = a; let mut b = b; let mut so = splitk_buf;
                let mut m = m; let mut n = n; let mut k = k; let mut ks = k_splits;
                let mut params = [
                    &mut a as *mut _ as *mut c_void,
                    &mut b as *mut _ as *mut c_void,
                    &mut so as *mut _ as *mut c_void,
                    &mut m as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                    &mut k as *mut _ as *mut c_void,
                    &mut ks as *mut _ as *mut c_void,
                ];
                unsafe { self.gemm_fp16_hmma_m16_splitk.launch((gx, k_splits as u32, 1), (128, 1, 1), 13824, stream, &mut params)?; }
                let mut si = splitk_buf; let mut out = c; let mut po = peer_c;
                let mut mm = m; let mut nn = n; let mut ks2 = k_splits;
                let mut p2 = [
                    &mut si as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut po as *mut _ as *mut c_void,
                    &mut mm as *mut _ as *mut c_void,
                    &mut nn as *mut _ as *mut c_void,
                    &mut ks2 as *mut _ as *mut c_void,
                ];
                let rgx = ((m * n + 255) / 256) as u32;
                unsafe { self.splitk_reduce_f32_to_f16.launch((rgx, 1, 1), (256, 1, 1), 0, stream, &mut p2) }
            }
        } else {
            self.linear_f16(stream, a, b, c, peer_c, m, n, k)
        }
    }

    #[inline]
    pub fn p2p_signal(&self, stream: &CudaStream, peer_flag: CUdeviceptr, seq: u32) -> Result<(), String> {
        let mut pf = peer_flag;
        let mut sq = seq;
        let mut params = [
            &mut pf as *mut _ as *mut c_void,
            &mut sq as *mut _ as *mut c_void,
        ];
        unsafe { self.p2p_signal_seq.launch((1, 1, 1), (1, 1, 1), 0, stream, &mut params) }
    }
}
