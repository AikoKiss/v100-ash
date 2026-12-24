//! Pure-Rust DFlash2 Draft Model Loader & TP=2 Runner for Qwen4-35B-A3B on 2x V100 SM70.
//! Exact parity with `vllm/model_executor/models/{qwen3_dflash2.py, dflash_sm70.py}`:
//!   - 5 sliding_attention layers (`window = 2048`, `is_causal = true`, `Hq = 16`, `Hkv = 2`, `D = 128`, `I = 6144`)
//!   - ALL norms are Standard RMSNorm (`use_gemma_norm = false`, `eps = 1e-6`)
//!   - NeoX RoPE (`rotary_dim = 128`, `theta = 1e7`)
//!   - Target aux taps: `blk_in` (post-attn_hc) at 0-based layers `[19, 23, 27, 31, 35]`
//!   - SM70 range-preserving BF16 emulation: FP32 residual, `o_proj` input `/ 256.0` (restored `* 256.0`),
//!     `mlp_conv` output `/ 32.0`, SwiGLU `* 32.0` + power-of-2 `row_scale`, `down_proj` restored `* row_scale`.
//!   - Shares target `embed_tokens` and `lm_head` (Top-16 + TP=2 merge + CandidateSelector greedy chain walk).

use crate::kernels::Sm70Kernels;
use crate::weights::{H_DIM, VOCAB_LOCAL, VOCAB_SIZE};
use catrt_cuda::{CUdeviceptr, CudaContext, CudaStream, DeviceBuf};
use catrt_loader::{bf16_bytes_to_f16_vec, SafetensorFile};
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

pub const DF_NUM_LAYERS: usize = 5;
pub const DF_WINDOW: usize = 2048;
pub const DF_HQ_LOCAL: usize = 8;
pub const DF_HKV_LOCAL: usize = 1;
pub const DF_D: usize = 128;
pub const DF_I_LOCAL: usize = 3072; // 6144 / 2
pub const DF_BLOCK_SIZE: usize = 8;
pub const DF_MASK_TOKEN_ID: i32 = 248077;
pub const DF_SEL_RANK: usize = 256;
pub const DF_SEL_TOPK: usize = 16;
pub const DF_LM_TOPK_BLOCKS: usize = 320;
pub const DF_EPS: f32 = 1e-6;
pub const DF_ROPE_THETA: f64 = 1.0e7;
pub const DF_AUX_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];

pub struct DFlashLayerWeights {
    pub input_ln: DeviceBuf,                  // [2048] f16
    pub post_attn_ln: DeviceBuf,              // [2048] f16
    pub attn_base_s0: DeviceBuf,              // [2, 2048] f16
    pub attn_base_s1: DeviceBuf,              // [2, 2048] f16
    pub attn_conv_proj_w: Option<DeviceBuf>,  // [512, 2048] f16 (freed after packing)
    pub attn_conv_proj_packed: DeviceBuf,
    pub qkv_w: Option<DeviceBuf>,             // [1280, 2048] f16 (freed after packing)
    pub qkv_packed: DeviceBuf,                // [80, 128, 16, 16] f16
    pub q_norm: DeviceBuf,                    // [128] f16
    pub k_norm: DeviceBuf,                    // [128] f16
    pub o_w: Option<DeviceBuf>,               // [2048, 1024] f16 (freed after packing)
    pub o_packed: DeviceBuf,
    pub mlp_base_s0: DeviceBuf,               // [2, 2048] f16
    pub mlp_base_s1: DeviceBuf,               // [2, 2048] f16
    pub mlp_conv_proj_w: Option<DeviceBuf>,   // [512, 2048] f16 (freed after packing)
    pub mlp_conv_proj_packed: DeviceBuf,
    pub gate_up_w: Option<DeviceBuf>,         // [6144, 2048] f16 (freed after packing)
    pub gate_up_packed: DeviceBuf,            // [384, 128, 16, 16] f16
    pub down_w: Option<DeviceBuf>,            // [2048, 3072] f16 (freed after packing)
    pub down_packed: DeviceBuf,
}

pub struct DFlashWeights {
    pub fc_w: DeviceBuf,                      // [2048, 10240] f16
    pub hidden_norm_w: DeviceBuf,             // [2048] f16
    pub norm_w: DeviceBuf,                    // [2048] f16
    pub fused_ctx_kv_w: DeviceBuf,            // [1280, 2048] f16 (5 * [K(128), V(128)])
    pub k_norm_w_5l: DeviceBuf,               // [5, 128] f16
    pub layers: Vec<DFlashLayerWeights>,
    pub sel_hidden_proj_w: Option<DeviceBuf>, // [256, 2048] f16 (freed after packing)
    pub sel_hidden_proj_packed: DeviceBuf,    // [16, 128, 16, 16] f16
    pub sel_pred_cb: DeviceBuf,               // [248320, 256] f16
    pub sel_succ_cb: DeviceBuf,               // [248320, 256] f16
    pub inv_freqs: DeviceBuf,                 // [64] f32
}

pub struct DFlashScratch {
    pub aux_tap_buf: DeviceBuf,     // [8, 10240] f16
    pub aux_prefill_buf: DeviceBuf, // [MAX_BATCH_TOKENS, 10240] f16
    pub ctx_pos: DeviceBuf,         // [8] i32
    pub ctx_h: DeviceBuf,           // [DF_WINDOW, 2048] f16 (batched prefill + decode context push!)
    pub ctx_norm: DeviceBuf,        // [DF_WINDOW, 2048] f16
    pub ctx_kv_flat: DeviceBuf,     // [DF_WINDOW, 1280] f16
    pub kv_cache_5l: DeviceBuf,     // [5, 2, 2048, 128] f16 (slot 0: 5.24 MB)
    pub kv_cache_5l_b2: DeviceBuf,  // [5, 2, 2048, 128] f16 (slot 1: 5.24 MB)

    pub q_tok_ids: DeviceBuf,       // [8] i32
    pub anchor_id: DeviceBuf,       // [1] i32
    pub q_pos0_dev: DeviceBuf,      // [1] i32
    pub res_f32: DeviceBuf,         // [8, 2048] f32
    pub h_local: DeviceBuf,         // [8, 2048] f16
    pub h_norm: DeviceBuf,          // [8, 2048] f16
    pub conv_coeffs: DeviceBuf,     // [8, 512] f16
    pub conv_out: DeviceBuf,        // [8, 2048] f16
    pub qkv_buf: DeviceBuf,         // [8, 1280] f16
    pub q_rot: DeviceBuf,           // [8, 8, 128] f16
    pub k_rot: DeviceBuf,           // [8, 128] f16
    pub v_buf: DeviceBuf,           // [8, 128] f16
    pub attn_out: DeviceBuf,        // [8, 1024] f16
    pub attn_split_o: DeviceBuf,    // [64, 32, 128] f32 (1 MiB Split-KV HMMA scratch)
    pub attn_split_ml: DeviceBuf,   // [64, 32, 2] f32 (16 KiB)
    pub gate_up: DeviceBuf,         // [8, 6144] f16
    pub mlp_inter: DeviceBuf,       // [8, 3072] f16
    pub row_scales: DeviceBuf,      // [8] f32
    pub peer_row_scales: DeviceBuf, // [8] f32

    // Top-16 LM head + CandidateSelector
    pub tk_blk_vals: DeviceBuf,     // [8, 256 * 16] f32
    pub tk_blk_ids: DeviceBuf,      // [8, 256 * 16] i32
    pub tk_loc_vals: DeviceBuf,     // [8, 16] f32
    pub tk_loc_ids: DeviceBuf,      // [8, 16] i32
    pub tk_peer_vals: DeviceBuf,    // [8, 16] f32
    pub tk_peer_ids: DeviceBuf,     // [8, 16] i32
    pub cand_vals: DeviceBuf,       // [8, 16] f32
    pub cand_ids: DeviceBuf,        // [8, 16] i32
    pub sel_h: DeviceBuf,           // [8, 256] f16
    pub edge_scores: DeviceBuf,     // [8, 16, 16] f32
    pub draft_ids: DeviceBuf,       // [8] i32
}

pub struct DFlashRankState {
    pub weights: DFlashWeights,
    pub scratch: DFlashScratch,
    pub peer_tk_vals_ptr: CUdeviceptr,
    pub peer_tk_ids_ptr: CUdeviceptr,
    pub peer_row_scales_ptr: CUdeviceptr,
}

fn upload<T>(data: &[T]) -> Result<DeviceBuf, String> {
    let bytes = std::mem::size_of_val(data);
    let buf = DeviceBuf::alloc(bytes)?;
    buf.copy_from_host(data)?;
    Ok(buf)
}

fn load_bf16_f16(sf: &SafetensorFile, name: &str) -> Result<(Vec<usize>, Vec<u16>), String> {
    let (meta, raw) = sf.bytes(name)?;
    let v = bf16_bytes_to_f16_vec(raw);
    Ok((meta.shape.clone(), v))
}

fn slice_rows_f16(src: &[u16], cols: usize, r0: usize, r1: usize) -> Vec<u16> {
    src[r0 * cols..r1 * cols].to_vec()
}

fn slice_cols_f16(src: &[u16], rows: usize, cols: usize, c0: usize, c1: usize) -> Vec<u16> {
    let out_c = c1 - c0;
    let mut out = Vec::with_capacity(rows * out_c);
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        out.extend_from_slice(&row[c0..c1]);
    }
    out
}

pub fn load_dflash_weights(
    dflash_dir: &str,
    rank: usize,
    ctx: &CudaContext,
) -> Result<DFlashWeights, String> {
    let t0 = Instant::now();
    ctx.bind()?;
    let path = Path::new(dflash_dir).join("model.safetensors");
    let sf = SafetensorFile::open(&path)?;

    let (_, fc_v) = load_bf16_f16(&sf, "fc.weight")?;
    let fc_w = upload(&fc_v)?;
    let (_, hn_v) = load_bf16_f16(&sf, "hidden_norm.weight")?;
    let hidden_norm_w = upload(&hn_v)?;
    let (_, nm_v) = load_bf16_f16(&sf, "norm.weight")?;
    let norm_w = upload(&nm_v)?;

    let mut layers = Vec::with_capacity(DF_NUM_LAYERS);
    let mut fused_ctx_kv = Vec::with_capacity(DF_NUM_LAYERS * 2 * DF_D * H_DIM);
    let mut k_norm_5l = Vec::with_capacity(DF_NUM_LAYERS * DF_D);

    for l in 0..DF_NUM_LAYERS {
        let p = format!("layers.{l}");
        let (_, iln) = load_bf16_f16(&sf, &format!("{p}.input_layernorm.weight"))?;
        let (_, pln) = load_bf16_f16(&sf, &format!("{p}.post_attention_layernorm.weight"))?;

        let (_, ab) = load_bf16_f16(&sf, &format!("{p}.attention_conv.base_kernel"))?;
        // shape [2, 2, 2048]
        let ab_s0 = upload(&ab[0..2 * H_DIM])?;
        let ab_s1 = upload(&ab[2 * H_DIM..4 * H_DIM])?;
        let (_, ap) = load_bf16_f16(&sf, &format!("{p}.attention_conv.kernel_projection.weight"))?;

        let (_, qw) = load_bf16_f16(&sf, &format!("{p}.self_attn.q_proj.weight"))?;
        let (_, kw) = load_bf16_f16(&sf, &format!("{p}.self_attn.k_proj.weight"))?;
        let (_, vw) = load_bf16_f16(&sf, &format!("{p}.self_attn.v_proj.weight"))?;
        let (_, ow) = load_bf16_f16(&sf, &format!("{p}.self_attn.o_proj.weight"))?;
        let (_, qn) = load_bf16_f16(&sf, &format!("{p}.self_attn.q_norm.weight"))?;
        let (_, kn) = load_bf16_f16(&sf, &format!("{p}.self_attn.k_norm.weight"))?;

        let q_loc = slice_rows_f16(&qw, H_DIM, rank * 1024, (rank + 1) * 1024);
        let k_loc = slice_rows_f16(&kw, H_DIM, rank * 128, (rank + 1) * 128);
        let v_loc = slice_rows_f16(&vw, H_DIM, rank * 128, (rank + 1) * 128);
        let mut qkv = Vec::with_capacity(1280 * H_DIM);
        qkv.extend_from_slice(&q_loc);
        qkv.extend_from_slice(&k_loc);
        qkv.extend_from_slice(&v_loc);
        fused_ctx_kv.extend_from_slice(&k_loc);
        fused_ctx_kv.extend_from_slice(&v_loc);
        k_norm_5l.extend_from_slice(&kn);

        let o_loc = slice_cols_f16(&ow, H_DIM, H_DIM, rank * 1024, (rank + 1) * 1024);

        let (_, mb) = load_bf16_f16(&sf, &format!("{p}.mlp_conv.base_kernel"))?;
        let mb_s0 = upload(&mb[0..2 * H_DIM])?;
        let mb_s1 = upload(&mb[2 * H_DIM..4 * H_DIM])?;
        let (_, mp) = load_bf16_f16(&sf, &format!("{p}.mlp_conv.kernel_projection.weight"))?;

        let (_, gw) = load_bf16_f16(&sf, &format!("{p}.mlp.gate_proj.weight"))?;
        let (_, uw) = load_bf16_f16(&sf, &format!("{p}.mlp.up_proj.weight"))?;
        let (_, dw) = load_bf16_f16(&sf, &format!("{p}.mlp.down_proj.weight"))?;
        let g_loc = slice_rows_f16(&gw, H_DIM, rank * DF_I_LOCAL, (rank + 1) * DF_I_LOCAL);
        let u_loc = slice_rows_f16(&uw, H_DIM, rank * DF_I_LOCAL, (rank + 1) * DF_I_LOCAL);
        let mut gu = Vec::with_capacity(2 * DF_I_LOCAL * H_DIM);
        gu.extend_from_slice(&g_loc);
        gu.extend_from_slice(&u_loc);
        let d_loc = slice_cols_f16(&dw, H_DIM, 2 * DF_I_LOCAL, rank * DF_I_LOCAL, (rank + 1) * DF_I_LOCAL);

        layers.push(DFlashLayerWeights {
            input_ln: upload(&iln)?,
            post_attn_ln: upload(&pln)?,
            attn_base_s0: ab_s0,
            attn_base_s1: ab_s1,
            attn_conv_proj_w: Some(upload(&ap)?),
            attn_conv_proj_packed: DeviceBuf::alloc(512 * H_DIM * 2)?,
            qkv_w: Some(upload(&qkv)?),
            qkv_packed: DeviceBuf::alloc(1280 * H_DIM * 2)?,
            q_norm: upload(&qn)?,
            k_norm: upload(&kn)?,
            o_w: Some(upload(&o_loc)?),
            o_packed: DeviceBuf::alloc(H_DIM * 1024 * 2)?,
            mlp_base_s0: mb_s0,
            mlp_base_s1: mb_s1,
            mlp_conv_proj_w: Some(upload(&mp)?),
            mlp_conv_proj_packed: DeviceBuf::alloc(512 * H_DIM * 2)?,
            gate_up_w: Some(upload(&gu)?),
            gate_up_packed: DeviceBuf::alloc(2 * DF_I_LOCAL * H_DIM * 2)?,
            down_w: Some(upload(&d_loc)?),
            down_packed: DeviceBuf::alloc(H_DIM * DF_I_LOCAL * 2)?,
        });
    }

    let (_, shp) = load_bf16_f16(&sf, "candidate_selector.hidden_projection.weight")?;
    let (_, spred) = load_bf16_f16(&sf, "candidate_selector.predecessor_codebook")?;
    let (_, ssucc) = load_bf16_f16(&sf, "candidate_selector.successor_codebook")?;

    let mut inv_freqs_host = [0.0f32; 64];
    for d in 0..64 {
        let exp = (2 * d) as f64 / 128.0f64;
        inv_freqs_host[d] = (1.0f64 / DF_ROPE_THETA.powf(exp)) as f32;
    }

    eprintln!("[rank {rank}] DFlash2 loaded (5L, TP=2) in {:.2}s", t0.elapsed().as_secs_f32());
    Ok(DFlashWeights {
        fc_w,
        hidden_norm_w,
        norm_w,
        fused_ctx_kv_w: upload(&fused_ctx_kv)?,
        k_norm_w_5l: upload(&k_norm_5l)?,
        layers,
        sel_hidden_proj_w: Some(upload(&shp)?),
        sel_hidden_proj_packed: DeviceBuf::alloc(DF_SEL_RANK * H_DIM * 2)?,
        sel_pred_cb: upload(&spred)?,
        sel_succ_cb: upload(&ssucc)?,
        inv_freqs: upload(&inv_freqs_host)?,
    })
}

impl DFlashScratch {
    pub fn alloc(ctx: &CudaContext, stream: &CudaStream) -> Result<Self, String> {
        ctx.bind()?;
        let a = |bytes: usize| DeviceBuf::alloc_zeroed(bytes, stream);
        Ok(Self {
            aux_tap_buf: a(DF_BLOCK_SIZE * 5 * H_DIM * 2)?,
            aux_prefill_buf: a(crate::engine::MAX_BATCH_TOKENS * 5 * H_DIM * 2)?,
            ctx_pos: a(DF_BLOCK_SIZE * 4)?,
            ctx_h: a(DF_WINDOW * H_DIM * 2)?,
            ctx_norm: a(DF_WINDOW * H_DIM * 2)?,
            ctx_kv_flat: a(DF_WINDOW * 1280 * 2)?,
            kv_cache_5l: a(DF_NUM_LAYERS * 2 * DF_WINDOW * DF_D * 2)?,
            kv_cache_5l_b2: a(DF_NUM_LAYERS * 2 * DF_WINDOW * DF_D * 2)?,
            q_tok_ids: a(DF_BLOCK_SIZE * 4)?,
            anchor_id: a(4)?,
            q_pos0_dev: a(4)?,
            res_f32: a(DF_BLOCK_SIZE * H_DIM * 4)?,
            h_local: a(DF_BLOCK_SIZE * H_DIM * 2)?,
            h_norm: a(DF_BLOCK_SIZE * H_DIM * 2)?,
            conv_coeffs: a(DF_BLOCK_SIZE * 512 * 2)?,
            conv_out: a(DF_BLOCK_SIZE * H_DIM * 2)?,
            qkv_buf: a(DF_BLOCK_SIZE * 1280 * 2)?,
            q_rot: a(DF_BLOCK_SIZE * DF_HQ_LOCAL * DF_D * 2)?,
            k_rot: a(DF_BLOCK_SIZE * DF_D * 2)?,
            v_buf: a(DF_BLOCK_SIZE * DF_D * 2)?,
            attn_out: a(DF_BLOCK_SIZE * DF_HQ_LOCAL * DF_D * 2)?,
            attn_split_o: a(DF_BLOCK_SIZE * DF_HQ_LOCAL * 32 * DF_D * 4)?,
            attn_split_ml: a(DF_BLOCK_SIZE * DF_HQ_LOCAL * 32 * 2 * 4)?,
            gate_up: a(DF_BLOCK_SIZE * 2 * DF_I_LOCAL * 2)?,
            mlp_inter: a(DF_BLOCK_SIZE * DF_I_LOCAL * 2)?,
            row_scales: a(DF_BLOCK_SIZE * 4)?,
            peer_row_scales: a(DF_BLOCK_SIZE * 4)?,
            tk_blk_vals: a(DF_BLOCK_SIZE * DF_LM_TOPK_BLOCKS * DF_SEL_TOPK * 4)?,
            tk_blk_ids: a(DF_BLOCK_SIZE * DF_LM_TOPK_BLOCKS * DF_SEL_TOPK * 4)?,
            tk_loc_vals: a(DF_BLOCK_SIZE * DF_SEL_TOPK * 4)?,
            tk_loc_ids: a(DF_BLOCK_SIZE * DF_SEL_TOPK * 4)?,
            tk_peer_vals: a(DF_BLOCK_SIZE * DF_SEL_TOPK * 4)?,
            tk_peer_ids: a(DF_BLOCK_SIZE * DF_SEL_TOPK * 4)?,
            cand_vals: a(DF_BLOCK_SIZE * DF_SEL_TOPK * 4)?,
            cand_ids: a(DF_BLOCK_SIZE * DF_SEL_TOPK * 4)?,
            sel_h: a(DF_BLOCK_SIZE * DF_SEL_RANK * 2)?,
            edge_scores: a(DF_BLOCK_SIZE * DF_SEL_TOPK * DF_SEL_TOPK * 4)?,
            draft_ids: a(DF_BLOCK_SIZE * 4)?,
        })
    }

    pub fn reset(&self, stream: &CudaStream) -> Result<(), String> {
        self.kv_cache_5l.zero_async(stream)?;
        Ok(())
    }

    pub fn reset_slot(&self, slot: usize, stream: &CudaStream) -> Result<(), String> {
        assert!(slot < 2, "DFlash2 KV cache only allocated for slots 0..2 (got {slot})");
        if slot == 0 {
            self.kv_cache_5l.zero_async(stream)
        } else {
            self.kv_cache_5l_b2.zero_async(stream)
        }
    }

    pub fn kv_ptr_for_slot(&self, slot: usize) -> CUdeviceptr {
        assert!(slot < 2, "DFlash2 KV cache only allocated for slots 0..2 (got {slot})");
        if slot == 0 { self.kv_cache_5l.ptr } else { self.kv_cache_5l_b2.ptr }
    }
}

fn enqueue_push_context_from_ptr(
    k: &Sm70Kernels,
    s: &CudaStream,
    df: &DFlashRankState,
    src_ptr: CUdeviceptr,
    ctx_pos_ptr: CUdeviceptr,
    num_ctx: i32,
) -> Result<(), String> {
    enqueue_push_context_from_ptr_kv(k, s, df, df.scratch.kv_cache_5l.ptr, src_ptr, ctx_pos_ptr, 0, num_ctx)
}

pub fn enqueue_push_context_from_ptr_kv(
    k: &Sm70Kernels,
    s: &CudaStream,
    df: &DFlashRankState,
    kv_ptr: CUdeviceptr,
    src_ptr: CUdeviceptr,
    ctx_pos_ptr: CUdeviceptr,
    start_pos: i32,
    num_ctx: i32,
) -> Result<(), String> {
    if num_ctx <= 0 {
        return Ok(());
    }
    let w = &df.weights;
    let sc = &df.scratch;
    // 1. fc: [num_ctx, 10240] -> [num_ctx, 2048]
    // For num_ctx <= 8, gemv_fp16_m8 hits 850 GB/s (0.049 ms vs 0.108 ms for m16_bn16!)
    if num_ctx <= 8 {
        k.linear_f16(
            s, src_ptr, w.fc_w.ptr, sc.ctx_h.ptr, 0,
            num_ctx, H_DIM as i32, (5 * H_DIM) as i32,
        )?;
    } else if num_ctx <= 16 {
        k.linear_f16_m16(
            s, src_ptr, w.fc_w.ptr, sc.ctx_h.ptr, 0,
            num_ctx, H_DIM as i32, (5 * H_DIM) as i32, 0, 1,
        )?;
    } else {
        k.linear_f16(
            s, src_ptr, w.fc_w.ptr, sc.ctx_h.ptr, 0,
            num_ctx, H_DIM as i32, (5 * H_DIM) as i32,
        )?;
    }
    // 2. hidden_norm: Standard RMSNorm
    {
        let mut x = sc.ctx_h.ptr; let mut nw = w.hidden_norm_w.ptr; let mut out = sc.ctx_norm.ptr;
        let mut m = num_ctx; let mut h = H_DIM as i32; let mut eps = DF_EPS;
        let mut params = [
            &mut x as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void, &mut m as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { k.rms_norm_f16.launch((num_ctx as u32, 1, 1), (256, 1, 1), 32, s, &mut params)?; }
    }
    // 3. fused_ctx_kv_w: [num_ctx, 2048] -> [num_ctx, 1280]
    if num_ctx <= 16 {
        k.linear_f16_m16(
            s, sc.ctx_norm.ptr, w.fused_ctx_kv_w.ptr, sc.ctx_kv_flat.ptr, 0,
            num_ctx, 1280, H_DIM as i32, 0, 1,
        )?;
    } else {
        k.linear_f16(
            s, sc.ctx_norm.ptr, w.fused_ctx_kv_w.ptr, sc.ctx_kv_flat.ptr, 0,
            num_ctx, 1280, H_DIM as i32,
        )?;
    }
    // 4. k_norm + NeoX RoPE + store into kv_cache_5l ring
    {
        let mut kvf = sc.ctx_kv_flat.ptr; let mut knw = w.k_norm_w_5l.ptr;
        let mut cpos = ctx_pos_ptr; let mut inf = w.inv_freqs.ptr;
        let mut kvc = kv_ptr; let mut nc = num_ctx;
        let mut wmask = (DF_WINDOW - 1) as i32; let mut eps = DF_EPS;
        let mut sp = start_pos;
        let mut params = [
            &mut kvf as *mut _ as *mut c_void, &mut knw as *mut _ as *mut c_void,
            &mut cpos as *mut _ as *mut c_void, &mut inf as *mut _ as *mut c_void,
            &mut kvc as *mut _ as *mut c_void, &mut nc as *mut _ as *mut c_void,
            &mut wmask as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
        ];
        unsafe { k.dflash_ctx_kv_norm_rope_store_f16.launch((num_ctx as u32, DF_NUM_LAYERS as u32, 1), (128, 1, 1), 544, s, &mut params)?; }
    }
    Ok(())
}

/// Push `num_ctx` (1..=8) rows from `df.scratch.aux_tap_buf` at `df.scratch.ctx_pos` into DFlash2 KV cache.
pub fn enqueue_push_context(
    k: &Sm70Kernels,
    s: &CudaStream,
    df: &DFlashRankState,
    num_ctx: i32,
) -> Result<(), String> {
    enqueue_push_context_from_ptr(k, s, df, df.scratch.aux_tap_buf.ptr, df.scratch.ctx_pos.ptr, num_ctx)
}

pub fn enqueue_push_context_kv(
    k: &Sm70Kernels,
    s: &CudaStream,
    df: &DFlashRankState,
    kv_ptr: CUdeviceptr,
    aux_row_off: usize,
    pos_off: usize,
    num_ctx: i32,
) -> Result<(), String> {
    let src = df.scratch.aux_tap_buf.ptr + (aux_row_off * 5 * H_DIM * 2) as u64;
    let cpos = df.scratch.ctx_pos.ptr + (pos_off * 4) as u64;
    enqueue_push_context_from_ptr_kv(k, s, df, kv_ptr, src, cpos, 0, num_ctx)
}

/// Push `num_ctx` rows captured in `df.scratch.aux_prefill_buf` starting at `start_pos` into DFlash2 KV cache
/// in ONE batched 4-launch Tensor Core pass (vs 1,024 chunk-8 launches before!).
/// If `num_ctx > DF_WINDOW`, skips older rows that would immediately be overwritten by the ring buffer.
pub fn enqueue_push_context_prefill(
    k: &Sm70Kernels,
    s: &CudaStream,
    df: &DFlashRankState,
    start_pos: i32,
    num_ctx: i32,
) -> Result<(), String> {
    enqueue_push_context_prefill_kv(k, s, df, df.scratch.kv_cache_5l.ptr, start_pos, num_ctx)
}

pub fn enqueue_push_context_prefill_kv(
    k: &Sm70Kernels,
    s: &CudaStream,
    df: &DFlashRankState,
    kv_ptr: CUdeviceptr,
    start_pos: i32,
    num_ctx: i32,
) -> Result<(), String> {
    if num_ctx <= 0 {
        return Ok(());
    }
    let skip = (num_ctx - DF_WINDOW as i32).max(0);
    let rem = num_ctx - skip;
    let row_bytes = (5 * H_DIM * 2) as u64;
    let src_ptr = df.scratch.aux_prefill_buf.ptr + (skip as u64) * row_bytes;
    enqueue_push_context_from_ptr_kv(k, s, df, kv_ptr, src_ptr, 0, start_pos + skip, rem)
}

/// Run full 5-layer DFlash2 forward + target LM-head Top-16 + CandidateSelector greedy walk!
/// Produces `k_steps` draft tokens in `df.scratch.draft_ids[0..k_steps]`.
#[allow(clippy::too_many_arguments)]
pub fn enqueue_propose(
    k: &Sm70Kernels,
    s: &CudaStream,
    df: &DFlashRankState,
    embed_w_ptr: CUdeviceptr,
    lm_head_w_ptr: CUdeviceptr,
    vocab_start: i32,
    peer_recv_blk_local: CUdeviceptr,
    peer_recv_blk_remote: CUdeviceptr,
    peer_flag_local: CUdeviceptr,
    peer_flag_remote: CUdeviceptr,
    seq_counter: &mut u32,
    q_pos0: i32,
    m: i32,
    k_steps: i32,
    is_causal: i32,
) -> Result<(), String> {
    enqueue_propose_kv(
        k, s, df, df.scratch.kv_cache_5l.ptr,
        embed_w_ptr, lm_head_w_ptr, vocab_start,
        peer_recv_blk_local, peer_recv_blk_remote,
        peer_flag_local, peer_flag_remote,
        seq_counter, q_pos0, m, k_steps, is_causal,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn enqueue_propose_kv(
    k: &Sm70Kernels,
    s: &CudaStream,
    df: &DFlashRankState,
    kv_ptr: CUdeviceptr,
    embed_w_ptr: CUdeviceptr,
    lm_head_w_ptr: CUdeviceptr,
    vocab_start: i32,
    peer_recv_blk_local: CUdeviceptr,
    peer_recv_blk_remote: CUdeviceptr,
    peer_flag_local: CUdeviceptr,
    peer_flag_remote: CUdeviceptr,
    seq_counter: &mut u32,
    _q_pos0: i32,
    m: i32,
    k_steps: i32,
    is_causal: i32,
) -> Result<(), String> {
    let w = &df.weights;
    let sc = &df.scratch;
    let mut seq = *seq_counter;
    let blk_off = |sq: u32| ((sq as usize) & 3) * 8 * H_DIM * 2;

    // 1. Embedding lookup (shared target embed_w) + P2P init residual & layer 0 input_layernorm
    seq = seq.wrapping_add(1);
    let o0 = blk_off(seq) as u64;
    {
        let mut ew = embed_w_ptr; let mut tids = sc.q_tok_ids.ptr;
        let mut lo = sc.h_local.ptr; let mut po = peer_recv_blk_remote + o0;
        let mut mm = m; let mut vs = vocab_start; let mut vl = VOCAB_LOCAL as i32;
        let mut params = [
            &mut ew as *mut _ as *mut c_void, &mut tids as *mut _ as *mut c_void,
            &mut lo as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
            &mut vl as *mut _ as *mut c_void,
        ];
        unsafe { k.dflash_embed_lookup_p2p_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
    }
    k.p2p_signal(s, peer_flag_remote, seq)?;
    {
        let mut lx = sc.h_local.ptr; let mut px = peer_recv_blk_local + o0;
        let mut pf = peer_flag_local; let mut es = seq;
        let mut rf = sc.res_f32.ptr; let mut nw = w.layers[0].input_ln.ptr;
        let mut no = sc.h_norm.ptr; let mut mm = m; let mut eps = DF_EPS;
        let mut params = [
            &mut lx as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void,
            &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
            &mut rf as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
            &mut no as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { k.dflash_p2p_init_res_rmsnorm_f16.launch((m as u32, 1, 1), (256, 1, 1), 32, s, &mut params)?; }
    }

    // 2. Five DFlash2 decoder layers
    for l in 0..DF_NUM_LAYERS {
        let lw = &w.layers[l];
        // attention_conv.prepare (scale = 1.0)
        k.linear_f16_m8_packed(s, sc.h_norm.ptr, lw.attn_conv_proj_packed.ptr, sc.conv_coeffs.ptr, 0, m, 512, H_DIM as i32)?;
        {
            let mut x = sc.h_norm.ptr; let mut cf = sc.conv_coeffs.ptr; let mut bs = lw.attn_base_s0.ptr;
            let mut oc = sc.conv_out.ptr; let mut mm = m; let mut osc = 1.0f32;
            let mut params = [
                &mut x as *mut _ as *mut c_void, &mut cf as *mut _ as *mut c_void,
                &mut bs as *mut _ as *mut c_void, &mut oc as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut osc as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_grouped_conv_prepare_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
        }
        // qkv_proj: [m, 2048] -> [m, 1280]
        k.linear_f16_k2048_m8_packed(s, sc.conv_out.ptr, lw.qkv_packed.ptr, sc.qkv_buf.ptr, 0, m, 1280)?;
        // qkv_norm + NeoX RoPE
        {
            let mut qkv = sc.qkv_buf.ptr; let mut qnw = lw.q_norm.ptr; let mut knw = lw.k_norm.ptr;
            let mut inf = w.inv_freqs.ptr; let mut qo = sc.q_rot.ptr; let mut ko = sc.k_rot.ptr;
            let mut vo = sc.v_buf.ptr; let mut p0 = sc.q_pos0_dev.ptr; let mut mm = m; let mut eps = DF_EPS;
            let mut params = [
                &mut qkv as *mut _ as *mut c_void, &mut qnw as *mut _ as *mut c_void,
                &mut knw as *mut _ as *mut c_void, &mut inf as *mut _ as *mut c_void,
                &mut qo as *mut _ as *mut c_void, &mut ko as *mut _ as *mut c_void,
                &mut vo as *mut _ as *mut c_void, &mut p0 as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_qkv_norm_rope_f16.launch((m as u32, 9, 1), (128, 1, 1), 544, s, &mut params)?; }
        }
        // sliding-window GQA attention (Wave 6 Split-KV HMMA.884, out_inv_scale = 1/256 for SM70 o_proj safety!)
        {
            let layer_kv_ptr = kv_ptr + (l * 2 * DF_WINDOW * DF_D * 2) as u64;
            let num_splits: i32 = if m <= 4 { 32 } else if m <= 6 { 24 } else { 16 };
            let m_tiles = ((m * (DF_HQ_LOCAL as i32) + 15) / 16) as u32;
            let mut qi = sc.q_rot.ptr; let mut qk = sc.k_rot.ptr; let mut qv = sc.v_buf.ptr;
            let mut kvl = layer_kv_ptr;
            let mut po = sc.attn_split_o.ptr; let mut pml = sc.attn_split_ml.ptr;
            let mut ao = sc.attn_out.ptr;
            let mut p0 = sc.q_pos0_dev.ptr; let mut mm = m; let mut win = DF_WINDOW as i32;
            let mut cs = is_causal; let mut ns = num_splits; let mut inv_s = 1.0f32 / 256.0f32;
            let mut params = [
                &mut qi as *mut _ as *mut c_void, &mut qk as *mut _ as *mut c_void,
                &mut qv as *mut _ as *mut c_void, &mut kvl as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut pml as *mut _ as *mut c_void,
                &mut ao as *mut _ as *mut c_void, &mut p0 as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut win as *mut _ as *mut c_void,
                &mut cs as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
                &mut inv_s as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_sliding_attn_splitkv_hmma_f16.launch((num_splits as u32, m_tiles, 1), (128, 1, 1), 16576, s, &mut params)?; }
            let mut rparams = [
                &mut po as *mut _ as *mut c_void, &mut pml as *mut _ as *mut c_void,
                &mut ao as *mut _ as *mut c_void, &mut p0 as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut win as *mut _ as *mut c_void,
                &mut ns as *mut _ as *mut c_void, &mut inv_s as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_sliding_attn_reduce_f16.launch((m as u32, DF_HQ_LOCAL as u32, 1), (128, 1, 1), 0, s, &mut rparams)?; }
        }
        // o_proj: [m, 1024] -> [m, 2048] + P2P mirror
        seq = seq.wrapping_add(1);
        let oa = blk_off(seq) as u64;
        k.linear_f16_m8_packed(s, sc.attn_out.ptr, lw.o_packed.ptr, sc.h_local.ptr, peer_recv_blk_remote + oa, m, H_DIM as i32, 1024)?;
        k.p2p_signal(s, peer_flag_remote, seq)?;
        // P2P finish (scale=256.0) + FP32 residual + post_attention_layernorm
        {
            let mut lx = sc.h_local.ptr; let mut px = peer_recv_blk_local + oa;
            let mut pf = peer_flag_local; let mut es = seq;
            let mut rs_null = 0u64; let mut prs_null = 0u64; let mut fs = 256.0f32;
            let mut cf = sc.conv_coeffs.ptr; let mut bs = lw.attn_base_s1.ptr;
            let mut rf = sc.res_f32.ptr; let mut nw = lw.post_attn_ln.ptr;
            let mut no = sc.h_norm.ptr; let mut mm = m; let mut eps = DF_EPS;
            let mut params = [
                &mut lx as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void,
                &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
                &mut rs_null as *mut _ as *mut c_void, &mut prs_null as *mut _ as *mut c_void, &mut fs as *mut _ as *mut c_void,
                &mut cf as *mut _ as *mut c_void, &mut bs as *mut _ as *mut c_void,
                &mut rf as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                &mut no as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_p2p_finish_res_rmsnorm_f16.launch((m as u32, 1, 1), (256, 1, 1), 32, s, &mut params)?; }
        }

        // mlp_conv.prepare (scale = 1/32.0)
        k.linear_f16_m8_packed(s, sc.h_norm.ptr, lw.mlp_conv_proj_packed.ptr, sc.conv_coeffs.ptr, 0, m, 512, H_DIM as i32)?;
        {
            let mut x = sc.h_norm.ptr; let mut cf = sc.conv_coeffs.ptr; let mut bs = lw.mlp_base_s0.ptr;
            let mut oc = sc.conv_out.ptr; let mut mm = m; let mut osc = 1.0f32 / 32.0f32;
            let mut params = [
                &mut x as *mut _ as *mut c_void, &mut cf as *mut _ as *mut c_void,
                &mut bs as *mut _ as *mut c_void, &mut oc as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut osc as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_grouped_conv_prepare_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
        }
        // gate_up_proj: [m, 2048] -> [m, 6144]
        k.linear_f16_k2048_m8_packed(s, sc.conv_out.ptr, lw.gate_up_packed.ptr, sc.gate_up.ptr, 0, m, (2 * DF_I_LOCAL) as i32)?;
        // scaled SwiGLU (*32.0, pow2 row_scale)
        {
            let mut gu = sc.gate_up.ptr; let mut io = sc.mlp_inter.ptr;
            let mut rso = sc.row_scales.ptr; let mut prso = df.peer_row_scales_ptr; let mut mm = m; let mut il = DF_I_LOCAL as i32;
            let mut params = [
                &mut gu as *mut _ as *mut c_void, &mut io as *mut _ as *mut c_void,
                &mut rso as *mut _ as *mut c_void, &mut prso as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                &mut il as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_silu_mul_scaled_f16.launch((m as u32, 1, 1), (256, 1, 1), 32, s, &mut params)?; }
        }
        // down_proj: [m, 3072] -> [m, 2048] + P2P mirror
        seq = seq.wrapping_add(1);
        let om = blk_off(seq) as u64;
        k.linear_f16_m8_packed(s, sc.mlp_inter.ptr, lw.down_packed.ptr, sc.h_local.ptr, peer_recv_blk_remote + om, m, H_DIM as i32, DF_I_LOCAL as i32)?;
        k.p2p_signal(s, peer_flag_remote, seq)?;
        // P2P finish (row_scales) + FP32 residual + next norm (next layer input_ln or final norm_w)
        let next_nw = if l + 1 < DF_NUM_LAYERS { w.layers[l + 1].input_ln.ptr } else { w.norm_w.ptr };
        {
            let mut lx = sc.h_local.ptr; let mut px = peer_recv_blk_local + om;
            let mut pf = peer_flag_local; let mut es = seq;
            let mut rs_ptr = sc.row_scales.ptr; let mut prs_ptr = sc.peer_row_scales.ptr; let mut fs = 1.0f32;
            let mut cf = sc.conv_coeffs.ptr; let mut bs = lw.mlp_base_s1.ptr;
            let mut rf = sc.res_f32.ptr; let mut nw = next_nw;
            let mut no = sc.h_norm.ptr; let mut mm = m; let mut eps = DF_EPS;
            let mut params = [
                &mut lx as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void,
                &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
                &mut rs_ptr as *mut _ as *mut c_void, &mut prs_ptr as *mut _ as *mut c_void, &mut fs as *mut _ as *mut c_void,
                &mut cf as *mut _ as *mut c_void, &mut bs as *mut _ as *mut c_void,
                &mut rf as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                &mut no as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_p2p_finish_res_rmsnorm_f16.launch((m as u32, 1, 1), (256, 1, 1), 32, s, &mut params)?; }
        }
    }

    // 3. Slice rows [1 .. 1 + k_steps] of h_norm -> target LM head Top-16 + TP=2 merge
    let h_slice_ptr = sc.h_norm.ptr + (H_DIM * 2) as u64;
    {
        let mut x = h_slice_ptr; let mut lmw = lm_head_w_ptr;
        let mut bv = sc.tk_blk_vals.ptr; let mut bi = sc.tk_blk_ids.ptr;
        let mut kk = k_steps; let mut vl = VOCAB_LOCAL as i32; let mut vo = vocab_start;
        let mut params = [
            &mut x as *mut _ as *mut c_void, &mut lmw as *mut _ as *mut c_void,
            &mut bv as *mut _ as *mut c_void, &mut bi as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void, &mut vl as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe { k.lm_head_block_topk16_m8_f16.launch((DF_LM_TOPK_BLOCKS as u32, 1, 1), (128, 1, 1), 4096, s, &mut params)?; }
    }
    {
        let mut bv = sc.tk_blk_vals.ptr; let mut bi = sc.tk_blk_ids.ptr;
        let mut lv = sc.tk_loc_vals.ptr; let mut li = sc.tk_loc_ids.ptr;
        let mut pv = df.peer_tk_vals_ptr; let mut pi = df.peer_tk_ids_ptr;
        let mut kk = k_steps; let mut nb = DF_LM_TOPK_BLOCKS as i32;
        let mut params = [
            &mut bv as *mut _ as *mut c_void, &mut bi as *mut _ as *mut c_void,
            &mut lv as *mut _ as *mut c_void, &mut li as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void, &mut pi as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void, &mut nb as *mut _ as *mut c_void,
        ];
        unsafe { k.lm_head_merge_topk16_p2p_f16.launch((k_steps as u32, 1, 1), (256, 1, 1), 128, s, &mut params)?; }
    }
    seq = seq.wrapping_add(1);
    k.p2p_signal(s, peer_flag_remote, seq)?;
    {
        let mut lv = sc.tk_loc_vals.ptr; let mut li = sc.tk_loc_ids.ptr;
        let mut pv = sc.tk_peer_vals.ptr; let mut pi = sc.tk_peer_ids.ptr;
        let mut pf = peer_flag_local; let mut es = seq;
        let mut ov = sc.cand_vals.ptr; let mut oi = sc.cand_ids.ptr;
        let mut kk = k_steps; let mut omul = 1.0f32;
        let mut params = [
            &mut lv as *mut _ as *mut c_void, &mut li as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void, &mut pi as *mut _ as *mut c_void,
            &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
            &mut ov as *mut _ as *mut c_void, &mut oi as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void, &mut omul as *mut _ as *mut c_void,
        ];
        unsafe { k.tp2_merge_topk16_f16.launch((k_steps as u32, 1, 1), (32, 1, 1), 0, s, &mut params)?; }
    }

    // 4. CandidateSelector hidden projection (1-launch packed M8!) + SMEM-staged edge scoring + greedy chain walk
    k.linear_f16_k2048_m8_packed(
        s, h_slice_ptr, w.sel_hidden_proj_packed.ptr, sc.sel_h.ptr, 0,
        k_steps, DF_SEL_RANK as i32,
    )?;
    {
        let mut hp = sc.sel_h.ptr; let mut ul = sc.cand_vals.ptr;
        let mut pc = w.sel_pred_cb.ptr; let mut scb = w.sel_succ_cb.ptr;
        let mut ci = sc.cand_ids.ptr; let mut ai = sc.anchor_id.ptr;
        let mut eo = sc.edge_scores.ptr; let mut bs = 1i32;
        let mut st = k_steps; let mut vs = VOCAB_SIZE as i32;
        let mut params = [
            &mut hp as *mut _ as *mut c_void, &mut ul as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void, &mut scb as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void, &mut ai as *mut _ as *mut c_void,
            &mut eo as *mut _ as *mut c_void, &mut bs as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
        ];
        unsafe { k.dflash_score_edges_f16.launch((k_steps as u32, 1, 1), (256, 1, 1), 24576, s, &mut params)?; }
    }
    {
        let mut eo = sc.edge_scores.ptr; let mut ci = sc.cand_ids.ptr;
        let mut di = sc.draft_ids.ptr; let mut st = k_steps;
        let mut params = [
            &mut eo as *mut _ as *mut c_void, &mut ci as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void, &mut st as *mut _ as *mut c_void,
        ];
        unsafe { k.dflash_selector_greedy_walk_i32.launch((1, 1, 1), (32, 1, 1), 0, s, &mut params)?; }
    }

    *seq_counter = seq;
    Ok(())
}

/// Profile DFlash2 propose with per-phase CUDA events on Rank 0 (returns 10 bucket ms).
#[allow(clippy::too_many_arguments)]
pub fn enqueue_propose_prof(
    k: &Sm70Kernels,
    s: &CudaStream,
    df: &DFlashRankState,
    embed_w_ptr: CUdeviceptr,
    lm_head_w_ptr: CUdeviceptr,
    vocab_start: i32,
    peer_recv_blk_local: CUdeviceptr,
    peer_recv_blk_remote: CUdeviceptr,
    peer_flag_local: CUdeviceptr,
    peer_flag_remote: CUdeviceptr,
    seq_counter: &mut u32,
    m: i32,
    k_steps: i32,
    is_causal: i32,
    ev_out: Option<&mut [f32; 10]>,
) -> Result<(), String> {
    if ev_out.is_none() {
        return enqueue_propose_kv(
            k, s, df, df.scratch.kv_cache_5l.ptr,
            embed_w_ptr, lm_head_w_ptr, vocab_start,
            peer_recv_blk_local, peer_recv_blk_remote,
            peer_flag_local, peer_flag_remote,
            seq_counter, 0, m, k_steps, is_causal,
        );
    }
    use catrt_cuda::CudaEvent;
    let do_ev = ev_out.is_some();
    let rec_s = |s: &CudaStream| -> Result<Option<CudaEvent>, String> {
        if do_ev { let e = CudaEvent::new(true)?; e.record(s)?; Ok(Some(e)) } else { Ok(None) }
    };
    let mut pairs: Vec<(usize, CudaEvent, CudaEvent)> = Vec::new();
    let mut rec_e = |idx: usize, start: Option<CudaEvent>, s: &CudaStream| -> Result<(), String> {
        if let Some(st) = start {
            let en = CudaEvent::new(true)?; en.record(s)?;
            pairs.push((idx, st, en));
        }
        Ok(())
    };

    let w = &df.weights;
    let sc = &df.scratch;
    let mut seq = *seq_counter;
    let blk_off = |sq: u32| ((sq as usize) & 3) * 8 * H_DIM * 2;

    // 0: embed + init_res_rmsnorm
    let e0 = rec_s(s)?;
    seq = seq.wrapping_add(1);
    let o0 = blk_off(seq) as u64;
    {
        let mut ew = embed_w_ptr; let mut tids = sc.q_tok_ids.ptr;
        let mut lo = sc.h_local.ptr; let mut po = peer_recv_blk_remote + o0;
        let mut mm = m; let mut vs = vocab_start; let mut vl = VOCAB_LOCAL as i32;
        let mut params = [
            &mut ew as *mut _ as *mut c_void, &mut tids as *mut _ as *mut c_void,
            &mut lo as *mut _ as *mut c_void, &mut po as *mut _ as *mut c_void,
            &mut mm as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
            &mut vl as *mut _ as *mut c_void,
        ];
        unsafe { k.dflash_embed_lookup_p2p_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
    }
    k.p2p_signal(s, peer_flag_remote, seq)?;
    {
        let mut lx = sc.h_local.ptr; let mut px = peer_recv_blk_local + o0;
        let mut pf = peer_flag_local; let mut es = seq;
        let mut rf = sc.res_f32.ptr; let mut nw = w.layers[0].input_ln.ptr;
        let mut no = sc.h_norm.ptr; let mut mm = m; let mut eps = DF_EPS;
        let mut params = [
            &mut lx as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void,
            &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
            &mut rf as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
            &mut no as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        unsafe { k.dflash_p2p_init_res_rmsnorm_f16.launch((m as u32, 1, 1), (256, 1, 1), 32, s, &mut params)?; }
    }
    rec_e(0, e0, s)?;

    for l in 0..DF_NUM_LAYERS {
        let lw = &w.layers[l];
        // 1: attn_conv_proj + prepare
        let e1 = rec_s(s)?;
        k.linear_f16_m8_packed(s, sc.h_norm.ptr, lw.attn_conv_proj_packed.ptr, sc.conv_coeffs.ptr, 0, m, 512, H_DIM as i32)?;
        {
            let mut x = sc.h_norm.ptr; let mut cf = sc.conv_coeffs.ptr; let mut bs = lw.attn_base_s0.ptr;
            let mut oc = sc.conv_out.ptr; let mut mm = m; let mut osc = 1.0f32;
            let mut params = [
                &mut x as *mut _ as *mut c_void, &mut cf as *mut _ as *mut c_void,
                &mut bs as *mut _ as *mut c_void, &mut oc as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut osc as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_grouped_conv_prepare_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
        }
        rec_e(1, e1, s)?;

        // 2: qkv_proj + norm_rope
        let e2 = rec_s(s)?;
        k.linear_f16_k2048_m8_packed(s, sc.conv_out.ptr, lw.qkv_packed.ptr, sc.qkv_buf.ptr, 0, m, 1280)?;
        {
            let mut qkv = sc.qkv_buf.ptr; let mut qnw = lw.q_norm.ptr; let mut knw = lw.k_norm.ptr;
            let mut inf = w.inv_freqs.ptr; let mut qo = sc.q_rot.ptr; let mut ko = sc.k_rot.ptr;
            let mut vo = sc.v_buf.ptr; let mut p0 = sc.q_pos0_dev.ptr; let mut mm = m; let mut eps = DF_EPS;
            let mut params = [
                &mut qkv as *mut _ as *mut c_void, &mut qnw as *mut _ as *mut c_void,
                &mut knw as *mut _ as *mut c_void, &mut inf as *mut _ as *mut c_void,
                &mut qo as *mut _ as *mut c_void, &mut ko as *mut _ as *mut c_void,
                &mut vo as *mut _ as *mut c_void, &mut p0 as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut eps as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_qkv_norm_rope_f16.launch((m as u32, 9, 1), (128, 1, 1), 544, s, &mut params)?; }
        }
        rec_e(2, e2, s)?;

        // 3: sliding_attn (Wave 6 Split-KV HMMA.884)
        let e3 = rec_s(s)?;
        {
            let layer_kv_ptr = sc.kv_cache_5l.ptr + (l * 2 * DF_WINDOW * DF_D * 2) as u64;
            let num_splits: i32 = if m <= 4 { 32 } else if m <= 6 { 24 } else { 16 };
            let m_tiles = ((m * (DF_HQ_LOCAL as i32) + 15) / 16) as u32;
            let mut qi = sc.q_rot.ptr; let mut qk = sc.k_rot.ptr; let mut qv = sc.v_buf.ptr;
            let mut kvl = layer_kv_ptr;
            let mut po = sc.attn_split_o.ptr; let mut pml = sc.attn_split_ml.ptr;
            let mut ao = sc.attn_out.ptr;
            let mut p0 = sc.q_pos0_dev.ptr; let mut mm = m; let mut win = DF_WINDOW as i32;
            let mut cs = is_causal; let mut ns = num_splits; let mut inv_s = 1.0f32 / 256.0f32;
            let mut params = [
                &mut qi as *mut _ as *mut c_void, &mut qk as *mut _ as *mut c_void,
                &mut qv as *mut _ as *mut c_void, &mut kvl as *mut _ as *mut c_void,
                &mut po as *mut _ as *mut c_void, &mut pml as *mut _ as *mut c_void,
                &mut ao as *mut _ as *mut c_void, &mut p0 as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut win as *mut _ as *mut c_void,
                &mut cs as *mut _ as *mut c_void, &mut ns as *mut _ as *mut c_void,
                &mut inv_s as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_sliding_attn_splitkv_hmma_f16.launch((num_splits as u32, m_tiles, 1), (128, 1, 1), 16576, s, &mut params)?; }
            let mut rparams = [
                &mut po as *mut _ as *mut c_void, &mut pml as *mut _ as *mut c_void,
                &mut ao as *mut _ as *mut c_void, &mut p0 as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut win as *mut _ as *mut c_void,
                &mut ns as *mut _ as *mut c_void, &mut inv_s as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_sliding_attn_reduce_f16.launch((m as u32, DF_HQ_LOCAL as u32, 1), (128, 1, 1), 0, s, &mut rparams)?; }
        }
        rec_e(3, e3, s)?;

        // 4: o_proj + P2P + finish_rmsnorm
        let e4 = rec_s(s)?;
        seq = seq.wrapping_add(1);
        let oa = blk_off(seq) as u64;
        k.linear_f16_m8_packed(s, sc.attn_out.ptr, lw.o_packed.ptr, sc.h_local.ptr, peer_recv_blk_remote + oa, m, H_DIM as i32, 1024)?;
        k.p2p_signal(s, peer_flag_remote, seq)?;
        {
            let mut lx = sc.h_local.ptr; let mut px = peer_recv_blk_local + oa;
            let mut pf = peer_flag_local; let mut es = seq;
            let mut rs_null = 0u64; let mut prs_null = 0u64; let mut fs = 256.0f32;
            let mut cf = sc.conv_coeffs.ptr; let mut bs = lw.attn_base_s1.ptr;
            let mut rf = sc.res_f32.ptr; let mut nw = lw.post_attn_ln.ptr;
            let mut no = sc.h_norm.ptr; let mut mm = m; let mut eps = DF_EPS;
            let mut params = [
                &mut lx as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void,
                &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
                &mut rs_null as *mut _ as *mut c_void, &mut prs_null as *mut _ as *mut c_void, &mut fs as *mut _ as *mut c_void,
                &mut cf as *mut _ as *mut c_void, &mut bs as *mut _ as *mut c_void,
                &mut rf as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                &mut no as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_p2p_finish_res_rmsnorm_f16.launch((m as u32, 1, 1), (256, 1, 1), 32, s, &mut params)?; }
        }
        rec_e(4, e4, s)?;

        // 5: mlp_conv_proj + prepare
        let e5 = rec_s(s)?;
        k.linear_f16_m8_packed(s, sc.h_norm.ptr, lw.mlp_conv_proj_packed.ptr, sc.conv_coeffs.ptr, 0, m, 512, H_DIM as i32)?;
        {
            let mut x = sc.h_norm.ptr; let mut cf = sc.conv_coeffs.ptr; let mut bs = lw.mlp_base_s0.ptr;
            let mut oc = sc.conv_out.ptr; let mut mm = m; let mut osc = 1.0f32 / 32.0f32;
            let mut params = [
                &mut x as *mut _ as *mut c_void, &mut cf as *mut _ as *mut c_void,
                &mut bs as *mut _ as *mut c_void, &mut oc as *mut _ as *mut c_void,
                &mut mm as *mut _ as *mut c_void, &mut osc as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_grouped_conv_prepare_f16.launch((m as u32, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
        }
        rec_e(5, e5, s)?;

        // 6: gate_up + silu_scaled
        let e6 = rec_s(s)?;
        k.linear_f16_k2048_m8_packed(s, sc.conv_out.ptr, lw.gate_up_packed.ptr, sc.gate_up.ptr, 0, m, (2 * DF_I_LOCAL) as i32)?;
        {
            let mut gu = sc.gate_up.ptr; let mut io = sc.mlp_inter.ptr;
            let mut rso = sc.row_scales.ptr; let mut prso = df.peer_row_scales_ptr; let mut mm = m; let mut il = DF_I_LOCAL as i32;
            let mut params = [
                &mut gu as *mut _ as *mut c_void, &mut io as *mut _ as *mut c_void,
                &mut rso as *mut _ as *mut c_void, &mut prso as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                &mut il as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_silu_mul_scaled_f16.launch((m as u32, 1, 1), (256, 1, 1), 32, s, &mut params)?; }
        }
        rec_e(6, e6, s)?;

        // 7: down_proj + P2P + finish_rmsnorm
        let e7 = rec_s(s)?;
        seq = seq.wrapping_add(1);
        let om = blk_off(seq) as u64;
        k.linear_f16_m8_packed(s, sc.mlp_inter.ptr, lw.down_packed.ptr, sc.h_local.ptr, peer_recv_blk_remote + om, m, H_DIM as i32, DF_I_LOCAL as i32)?;
        k.p2p_signal(s, peer_flag_remote, seq)?;
        let next_nw = if l + 1 < DF_NUM_LAYERS { w.layers[l + 1].input_ln.ptr } else { w.norm_w.ptr };
        {
            let mut lx = sc.h_local.ptr; let mut px = peer_recv_blk_local + om;
            let mut pf = peer_flag_local; let mut es = seq;
            let mut rs_ptr = sc.row_scales.ptr; let mut prs_ptr = sc.peer_row_scales.ptr; let mut fs = 1.0f32;
            let mut cf = sc.conv_coeffs.ptr; let mut bs = lw.mlp_base_s1.ptr;
            let mut rf = sc.res_f32.ptr; let mut nw = next_nw;
            let mut no = sc.h_norm.ptr; let mut mm = m; let mut eps = DF_EPS;
            let mut params = [
                &mut lx as *mut _ as *mut c_void, &mut px as *mut _ as *mut c_void,
                &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
                &mut rs_ptr as *mut _ as *mut c_void, &mut prs_ptr as *mut _ as *mut c_void, &mut fs as *mut _ as *mut c_void,
                &mut cf as *mut _ as *mut c_void, &mut bs as *mut _ as *mut c_void,
                &mut rf as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                &mut no as *mut _ as *mut c_void, &mut mm as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            unsafe { k.dflash_p2p_finish_res_rmsnorm_f16.launch((m as u32, 1, 1), (256, 1, 1), 32, s, &mut params)?; }
        }
        rec_e(7, e7, s)?;
    }

    // 8: lm_head topk16 (stage 1+2+3)
    let e8 = rec_s(s)?;
    let h_slice_ptr = sc.h_norm.ptr + (H_DIM * 2) as u64;
    {
        let mut x = h_slice_ptr; let mut lmw = lm_head_w_ptr;
        let mut bv = sc.tk_blk_vals.ptr; let mut bi = sc.tk_blk_ids.ptr;
        let mut kk = k_steps; let mut vl = VOCAB_LOCAL as i32; let mut vo = vocab_start;
        let mut params = [
            &mut x as *mut _ as *mut c_void, &mut lmw as *mut _ as *mut c_void,
            &mut bv as *mut _ as *mut c_void, &mut bi as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void, &mut vl as *mut _ as *mut c_void,
            &mut vo as *mut _ as *mut c_void,
        ];
        unsafe { k.lm_head_block_topk16_m8_f16.launch((DF_LM_TOPK_BLOCKS as u32, 1, 1), (128, 1, 1), 4096, s, &mut params)?; }
    }
    {
        let mut bv = sc.tk_blk_vals.ptr; let mut bi = sc.tk_blk_ids.ptr;
        let mut lv = sc.tk_loc_vals.ptr; let mut li = sc.tk_loc_ids.ptr;
        let mut pv = df.peer_tk_vals_ptr; let mut pi = df.peer_tk_ids_ptr;
        let mut kk = k_steps; let mut nb = DF_LM_TOPK_BLOCKS as i32;
        let mut params = [
            &mut bv as *mut _ as *mut c_void, &mut bi as *mut _ as *mut c_void,
            &mut lv as *mut _ as *mut c_void, &mut li as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void, &mut pi as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void, &mut nb as *mut _ as *mut c_void,
        ];
        unsafe { k.lm_head_merge_topk16_p2p_f16.launch((k_steps as u32, 1, 1), (256, 1, 1), 128, s, &mut params)?; }
    }
    seq = seq.wrapping_add(1);
    k.p2p_signal(s, peer_flag_remote, seq)?;
    {
        let mut lv = sc.tk_loc_vals.ptr; let mut li = sc.tk_loc_ids.ptr;
        let mut pv = sc.tk_peer_vals.ptr; let mut pi = sc.tk_peer_ids.ptr;
        let mut pf = peer_flag_local; let mut es = seq;
        let mut ov = sc.cand_vals.ptr; let mut oi = sc.cand_ids.ptr;
        let mut kk = k_steps; let mut omul = 1.0f32;
        let mut params = [
            &mut lv as *mut _ as *mut c_void, &mut li as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void, &mut pi as *mut _ as *mut c_void,
            &mut pf as *mut _ as *mut c_void, &mut es as *mut _ as *mut c_void,
            &mut ov as *mut _ as *mut c_void, &mut oi as *mut _ as *mut c_void,
            &mut kk as *mut _ as *mut c_void, &mut omul as *mut _ as *mut c_void,
        ];
        unsafe { k.tp2_merge_topk16_f16.launch((k_steps as u32, 1, 1), (32, 1, 1), 0, s, &mut params)?; }
    }
    rec_e(8, e8, s)?;

    // 9: selector (proj + score_edges + greedy_walk)
    let e9 = rec_s(s)?;
    k.linear_f16_k2048_m8_packed(s, h_slice_ptr, w.sel_hidden_proj_packed.ptr, sc.sel_h.ptr, 0, k_steps, DF_SEL_RANK as i32)?;
    {
        let mut hp = sc.sel_h.ptr; let mut ul = sc.cand_vals.ptr;
        let mut pc = w.sel_pred_cb.ptr; let mut scb = w.sel_succ_cb.ptr;
        let mut ci = sc.cand_ids.ptr; let mut ai = sc.anchor_id.ptr;
        let mut eo = sc.edge_scores.ptr; let mut bs = 1i32;
        let mut st = k_steps; let mut vs = VOCAB_SIZE as i32;
        let mut params = [
            &mut hp as *mut _ as *mut c_void, &mut ul as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void, &mut scb as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void, &mut ai as *mut _ as *mut c_void,
            &mut eo as *mut _ as *mut c_void, &mut bs as *mut _ as *mut c_void,
            &mut st as *mut _ as *mut c_void, &mut vs as *mut _ as *mut c_void,
        ];
        unsafe { k.dflash_score_edges_f16.launch((k_steps as u32, 1, 1), (256, 1, 1), 24576, s, &mut params)?; }
    }
    {
        let mut eo = sc.edge_scores.ptr; let mut ci = sc.cand_ids.ptr;
        let mut di = sc.draft_ids.ptr; let mut st = k_steps;
        let mut params = [
            &mut eo as *mut _ as *mut c_void, &mut ci as *mut _ as *mut c_void,
            &mut di as *mut _ as *mut c_void, &mut st as *mut _ as *mut c_void,
        ];
        unsafe { k.dflash_selector_greedy_walk_i32.launch((1, 1, 1), (32, 1, 1), 0, s, &mut params)?; }
    }
    rec_e(9, e9, s)?;

    if let Some(acc) = ev_out {
        s.sync()?;
        for (idx, st, en) in pairs {
            acc[idx] += CudaEvent::elapsed_ms(&st, &en)?;
        }
    }
    *seq_counter = seq;
    Ok(())
}
