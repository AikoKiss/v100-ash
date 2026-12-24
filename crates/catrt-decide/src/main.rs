//! Pure-Rust Volta SM70 `hs-decide-1-flash` (`Qwen3.5-0.8B`) Single-Pass Slot Classifier Server.
//! Zero Python, zero PyTorch, zero C/C++ kernels — 100% pure Rust + SM70 CUBIN!

mod ordered_json;
mod render;

use axum::{
    body::Bytes,
    extract::State,
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use catrt_cuda::{CudaContext, CudaFunc, CudaModule, CudaStream, DeviceBuf, PinnedBuf};
use catrt_loader::{bf16_bytes_to_f16_vec, SafetensorFile};
use render::{build_response, DecideTokenizer, RenderError};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const H: usize = 1024;
const I: usize = 3584;
const GDN_HK: usize = 16;
const GDN_HV: usize = 16;
const GDN_D: usize = 128;
const GDN_QKV_CH: usize = (GDN_HK * 2 + GDN_HV) * GDN_D; // 6144
const GDN_Z_CH: usize = GDN_HV * GDN_D; // 2048
const GDN_IN_STRIDE: usize = GDN_QKV_CH + GDN_Z_CH + GDN_HV * 2; // 8224
const ATTN_Q_HEADS: usize = 8;
const ATTN_KV_HEADS: usize = 2;
const ATTN_D: usize = 256;
const ATTN_QKV_OUT: usize = ATTN_Q_HEADS * 2 * ATTN_D + ATTN_KV_HEADS * 2 * ATTN_D; // 5120
const MAX_CHUNK: usize = 2048;
const DEFAULT_MAX_KV: usize = 32768;
const MAX_Q_SLOTS: usize = 2048;

struct DecideKernels {
    _module: CudaModule,
    embed_lookup: CudaFunc,
    res_gemma_norm: CudaFunc,
    gdn_prep_qkv: CudaFunc,
    gdn_upd_conv: CudaFunc,
    gdn_prep_ap: CudaFunc,
    gdn_recurrent: CudaFunc,
    gdn_silu_norm: CudaFunc,
    qk_norm_rope: CudaFunc,
    causal_attn_gated: CudaFunc,
    causal_attn_gated_hmma: CudaFunc,
    swiglu: CudaFunc,
    gather_norm: CudaFunc,
    classify: CudaFunc,
    gemv_m8: CudaFunc,
    gemm_m16: CudaFunc,
    gemm_32x32: CudaFunc,
    gemm_64x64: CudaFunc,
    gemm_64x64_splitk: CudaFunc,
    splitk_reduce: CudaFunc,
    gemm_128x128: CudaFunc,
}

impl DecideKernels {
    fn load(cubin_path: &str) -> Result<Self, String> {
        let m = CudaModule::load_file(cubin_path)?;
        let f = |n: &str| m.get_function(n);
        let gdn_prep_ap = f("gdn_chunk_prep_ap_sm70_v2_f16")?;
        gdn_prep_ap.set_preferred_smem_carveout(100)?;
        let gdn_recurrent = f("gdn_chunk_recurrent_sm70_v2_f32")?;
        gdn_recurrent.set_max_dynamic_smem(61056)?;
        let gemv_m8 = f("gemv_fp16_m8")?;
        let gemm_m16 = f("gemm_fp16_hmma_m16_bn16")?;
        let gemm_32x32 = f("gemm_fp16_hmma_32x32")?;
        let gemm_64x64 = f("gemm_fp16_hmma_64x64_v2")?;
        gemm_64x64.set_preferred_smem_carveout(100)?;
        let gemm_64x64_splitk = f("gemm_fp16_hmma_64x64_splitk_v2")?;
        gemm_64x64_splitk.set_preferred_smem_carveout(100)?;
        let splitk_reduce = f("splitk_reduce_f32_to_f16")?;
        let gemm_128x128 = f("gemm_fp16_hmma_128x128_w64x64")?;
        gemm_128x128.set_preferred_smem_carveout(100)?;
        let embed_lookup = f("q35_embed_lookup_f16")?;
        let res_gemma_norm = f("q35_residual_gemma_rmsnorm_f16")?;
        let gdn_prep_qkv = f("gdn_chunk_prep_qkv_gate_v2_f16")?;
        let gdn_upd_conv = f("gdn_update_conv_state_f16")?;
        let gdn_silu_norm = f("q35_gdn_chunk_silu_rmsnorm_v2_f16")?;
        let qk_norm_rope = f("q35_qk_norm_partial_rope_f16")?;
        let causal_attn_gated = f("q35_causal_flash_attn_gated_f16")?;
        let causal_attn_gated_hmma = f("q35_causal_flash_attn_gated_hmma_f16")?;
        causal_attn_gated_hmma.set_preferred_smem_carveout(100)?;
        let swiglu = f("q35_swiglu_f16")?;
        let gather_norm = f("q35_gather_gemma_rmsnorm_f16")?;
        let classify = f("q35_classify_f32")?;
        Ok(Self {
            _module: m,
            embed_lookup,
            res_gemma_norm,
            gdn_prep_qkv,
            gdn_upd_conv,
            gdn_prep_ap,
            gdn_recurrent,
            gdn_silu_norm,
            qk_norm_rope,
            causal_attn_gated,
            causal_attn_gated_hmma,
            swiglu,
            gather_norm,
            classify,
            gemv_m8,
            gemm_m16,
            gemm_32x32,
            gemm_64x64,
            gemm_64x64_splitk,
            splitk_reduce,
            gemm_128x128,
        })
    }

    fn linear(
        &self,
        s: &CudaStream,
        a: u64,
        b: u64,
        c: u64,
        splitk_buf: u64,
        m: i32,
        n: i32,
        k: i32,
    ) -> Result<(), String> {
        let mut pa = a;
        let mut pb = b;
        let mut pc = c;
        let mut ppeer: u64 = 0;
        let mut pm = m;
        let mut pn = n;
        let mut pk = k;
        if m <= 8 {
            let mut params = [
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut ppeer as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
            ];
            let gx = ((n as u32) + 3) / 4;
            return unsafe { self.gemv_m8.launch((gx, 1, 1), (128, 1, 1), 0, s, &mut params) };
        }
        if m <= 16 && (k & 63) == 0 {
            let mut params = [
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut ppeer as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
            ];
            let gx = ((n as u32) + 15) / 16;
            return unsafe { self.gemm_m16.launch((gx, 1, 1), (128, 1, 1), 9216, s, &mut params) };
        }
        if m <= 32 {
            let mut params = [
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut ppeer as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
            ];
            let gx = ((n as u32) + 31) / 32;
            let gy = ((m as u32) + 31) / 32;
            return unsafe { self.gemm_32x32.launch((gx, gy, 1), (128, 1, 1), 10240, s, &mut params) };
        }
        let gx64 = ((n as u32) + 63) / 64;
        let gy64 = ((m as u32) + 63) / 64;
        if m <= 64 && splitk_buf != 0 && (k & 127) == 0 && gx64 * gy64 < 40 {
            let mut ppart = splitk_buf;
            let mut ks = 4i32;
            let mut p1 = [
                &mut pa as *mut _ as *mut c_void,
                &mut pb as *mut _ as *mut c_void,
                &mut ppart as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void,
                &mut pk as *mut _ as *mut c_void,
                &mut ks as *mut _ as *mut c_void,
            ];
            unsafe { self.gemm_64x64_splitk.launch((gx64, gy64, 4), (128, 1, 1), 16384, s, &mut p1)?; }
            let mut ppart2 = splitk_buf;
            let mut p2 = [
                &mut ppart2 as *mut _ as *mut c_void,
                &mut pc as *mut _ as *mut c_void,
                &mut ppeer as *mut _ as *mut c_void,
                &mut pm as *mut _ as *mut c_void,
                &mut pn as *mut _ as *mut c_void,
                &mut ks as *mut _ as *mut c_void,
            ];
            let rgx = (((m as usize) * (n as usize) + 255) / 256) as u32;
            return unsafe { self.splitk_reduce.launch((rgx, 1, 1), (256, 1, 1), 0, s, &mut p2) };
        }
        let mut params = [
            &mut pa as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut ppeer as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pn as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
        ];
        if (m >= 256 && n >= 2048) || (m >= 512 && n >= 1024) {
            let gx = ((n as u32) + 127) / 128;
            let gy = ((m as u32) + 127) / 128;
            unsafe { self.gemm_128x128.launch((gx, gy, 1), (128, 1, 1), 32768, s, &mut params) }
        } else {
            unsafe { self.gemm_64x64.launch((gx64, gy64, 1), (128, 1, 1), 16384, s, &mut params) }
        }
    }
}

enum LayerAttn {
    Gdn {
        in_proj_w: DeviceBuf, // [8224, 1024] f16
        conv_w: DeviceBuf,    // [6144, 4] f16
        a_log: DeviceBuf,     // [16] f32
        dt_bias: DeviceBuf,   // [16] f32
        norm_w: DeviceBuf,    // [128] f16 (standard, NOT +1)
        out_proj_w: DeviceBuf,// [1024, 2048] f16
        gdn_idx: usize,
    },
    Full {
        qkv_proj_w: DeviceBuf, // [5120, 1024] f16
        q_norm_w: DeviceBuf,   // [256] f16 (Gemma +1)
        k_norm_w: DeviceBuf,   // [256] f16 (Gemma +1)
        o_proj_w: DeviceBuf,   // [1024, 2048] f16
        attn_idx: usize,
    },
}

struct LayerWeights {
    input_ln: DeviceBuf,
    post_ln: DeviceBuf,
    attn: LayerAttn,
    gate_up_w: DeviceBuf, // [7168, 1024] f16
    down_w: DeviceBuf,    // [1024, 3584] f16
}

struct DecideEngine {
    stream: CudaStream,
    kernels: DecideKernels,
    eps: f32,
    vocab_size: i32,
    num_cls: usize,
    tok_emb: DeviceBuf,    // [248320, 1024] f16
    cls_w: DeviceBuf,      // [num_cls, 1024] f16
    final_norm_w: DeviceBuf,
    inv_freqs: DeviceBuf,  // [32] f32
    layers: Vec<LayerWeights>,
    // Per-request state (contiguous slabs: 2 memsets instead of 36 per request!)
    gdn_conv_states_slab: DeviceBuf, // gdn_count x [6144, 3] f16
    gdn_ssm_states_slab: DeviceBuf,  // gdn_count x [16, 128, 128] f32
    kv_cap: usize,
    k_caches: Vec<DeviceBuf>, // 6 x [kv_cap, 512] f16
    v_caches: Vec<DeviceBuf>, // 6 x [kv_cap, 512] f16
    // Page-locked host staging (zero pageable DMA bounce!)
    h_tok_ids: PinnedBuf<i32>,
    h_slot_pos: PinnedBuf<i32>,
    h_logits: PinnedBuf<f32>,
    // Chunk scratch
    d_tok_ids: DeviceBuf,
    d_h: DeviceBuf,
    d_norm: DeviceBuf,
    d_delta: DeviceBuf,
    d_splitk: DeviceBuf,   // [4, 64, 8224] f32
    d_gdn_in: DeviceBuf,   // [MAX_CHUNK, 8224] f16
    d_q_norm: DeviceBuf,   // [16, MAX_CHUNK, 128] f16
    d_k_norm: DeviceBuf,   // [16, MAX_CHUNK, 128] f16
    d_v_buf: DeviceBuf,    // [16, MAX_CHUNK, 128] f16
    d_g_buf: DeviceBuf,    // [16, MAX_CHUNK] f32
    d_beta_buf: DeviceBuf, // [16, MAX_CHUNK] f32
    d_a_bar: DeviceBuf,    // [16, MAX_CHUNK, 64] f16
    d_p_mat: DeviceBuf,    // [16, MAX_CHUNK, 64] f16
    d_o_f32: DeviceBuf,    // [16, MAX_CHUNK, 128] f32
    d_gdn_y: DeviceBuf,    // [MAX_CHUNK, 2048] f16
    d_qkv: DeviceBuf,      // [MAX_CHUNK, 5120] f16
    d_q_buf: DeviceBuf,    // [MAX_CHUNK, 2048] f16
    d_gate_buf: DeviceBuf, // [MAX_CHUNK, 2048] f16
    d_attn_out: DeviceBuf, // [MAX_CHUNK, 2048] f16
    d_gu: DeviceBuf,       // [MAX_CHUNK, 7168] f16
    d_act: DeviceBuf,      // [MAX_CHUNK, 3584] f16
    d_slot_pos: DeviceBuf, // [MAX_Q_SLOTS] i32
    d_slot_h: DeviceBuf,   // [MAX_Q_SLOTS, 1024] f16
    d_logits: DeviceBuf,   // [MAX_Q_SLOTS, num_cls] f32
    ctx: CudaContext,
}

fn load_bf16_as_f16(sf: &SafetensorFile, name: &str) -> Result<Vec<u16>, String> {
    let (_m, bytes) = sf.bytes(name)?;
    Ok(bf16_bytes_to_f16_vec(bytes))
}

fn load_bf16_as_f32(sf: &SafetensorFile, name: &str) -> Result<Vec<f32>, String> {
    let (_m, bytes) = sf.bytes(name)?;
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for ch in bytes.chunks_exact(2) {
        let bits = (u16::from_le_bytes([ch[0], ch[1]]) as u32) << 16;
        out.push(f32::from_bits(bits));
    }
    Ok(out)
}

fn upload_u16(v: &[u16]) -> Result<DeviceBuf, String> {
    let b = DeviceBuf::alloc(v.len() * 2)?;
    b.copy_from_host(v)?;
    Ok(b)
}

fn upload_f32(v: &[f32]) -> Result<DeviceBuf, String> {
    let b = DeviceBuf::alloc(v.len() * 4)?;
    b.copy_from_host(v)?;
    Ok(b)
}

impl DecideEngine {
    fn load(
        model_dir: &str,
        cubin_path: &str,
        gpu: i32,
        classifier_ids: &[u32],
        kv_cap: usize,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let cfg_text = std::fs::read_to_string(Path::new(model_dir).join("config.json"))
            .map_err(|e| format!("read config: {e}"))?;
        let cfg: Value = serde_json::from_str(&cfg_text).map_err(|e| format!("parse config: {e}"))?;
        let tc = &cfg["text_config"];
        let num_layers = tc["num_hidden_layers"].as_u64().unwrap_or(24) as usize;
        let eps = tc["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
        let rope_theta = tc["rope_parameters"]["rope_theta"].as_f64().unwrap_or(1e7);
        let layer_types: Vec<&str> = tc["layer_types"]
            .as_array()
            .ok_or("layer_types")?
            .iter()
            .map(|v| v.as_str().unwrap_or("linear_attention"))
            .collect();

        let ctx = CudaContext::retain_primary(gpu)?;
        ctx.bind()?;
        let stream = CudaStream::new()?;
        let kernels = DecideKernels::load(cubin_path)?;

        let sf = SafetensorFile::open(Path::new(model_dir).join("model.safetensors"))?;
        let emb_f16 = load_bf16_as_f16(&sf, "model.language_model.embed_tokens.weight")?;
        let vocab_size = (emb_f16.len() / H) as i32;
        let num_cls = classifier_ids.len();
        let mut cls_host = Vec::with_capacity(num_cls * H);
        for &tid in classifier_ids {
            let off = (tid as usize) * H;
            cls_host.extend_from_slice(&emb_f16[off..off + H]);
        }
        let tok_emb = upload_u16(&emb_f16)?;
        let cls_w = upload_u16(&cls_host)?;
        drop(emb_f16);
        let final_norm_w = upload_u16(&load_bf16_as_f16(&sf, "model.language_model.norm.weight")?)?;

        let mut inv_freqs_host = [0.0f32; 32];
        for d in 0..32 {
            let exp = (2 * d) as f64 / 64.0f64;
            inv_freqs_host[d] = (1.0f64 / rope_theta.powf(exp)) as f32;
        }
        let inv_freqs = upload_f32(&inv_freqs_host)?;

        let mut layers = Vec::with_capacity(num_layers);
        let mut gdn_count = 0usize;
        let mut attn_count = 0usize;
        for l in 0..num_layers {
            let lp = format!("model.language_model.layers.{l}");
            let input_ln = upload_u16(&load_bf16_as_f16(&sf, &format!("{lp}.input_layernorm.weight"))?)?;
            let post_ln = upload_u16(&load_bf16_as_f16(&sf, &format!("{lp}.post_attention_layernorm.weight"))?)?;

            let attn = if layer_types[l] == "linear_attention" {
                let mut in_proj = Vec::with_capacity(GDN_IN_STRIDE * H);
                in_proj.extend_from_slice(&load_bf16_as_f16(&sf, &format!("{lp}.linear_attn.in_proj_qkv.weight"))?);
                in_proj.extend_from_slice(&load_bf16_as_f16(&sf, &format!("{lp}.linear_attn.in_proj_z.weight"))?);
                in_proj.extend_from_slice(&load_bf16_as_f16(&sf, &format!("{lp}.linear_attn.in_proj_a.weight"))?);
                in_proj.extend_from_slice(&load_bf16_as_f16(&sf, &format!("{lp}.linear_attn.in_proj_b.weight"))?);
                let conv_w = upload_u16(&load_bf16_as_f16(&sf, &format!("{lp}.linear_attn.conv1d.weight"))?)?;
                let a_log = upload_f32(&load_bf16_as_f32(&sf, &format!("{lp}.linear_attn.A_log"))?)?;
                let dt_bias = upload_f32(&load_bf16_as_f32(&sf, &format!("{lp}.linear_attn.dt_bias"))?)?;
                let norm_w = upload_u16(&load_bf16_as_f16(&sf, &format!("{lp}.linear_attn.norm.weight"))?)?;
                let out_proj_w = upload_u16(&load_bf16_as_f16(&sf, &format!("{lp}.linear_attn.out_proj.weight"))?)?;
                let idx = gdn_count;
                gdn_count += 1;
                LayerAttn::Gdn {
                    in_proj_w: upload_u16(&in_proj)?,
                    conv_w,
                    a_log,
                    dt_bias,
                    norm_w,
                    out_proj_w,
                    gdn_idx: idx,
                }
            } else {
                let mut qkv = Vec::with_capacity(ATTN_QKV_OUT * H);
                qkv.extend_from_slice(&load_bf16_as_f16(&sf, &format!("{lp}.self_attn.q_proj.weight"))?);
                qkv.extend_from_slice(&load_bf16_as_f16(&sf, &format!("{lp}.self_attn.k_proj.weight"))?);
                qkv.extend_from_slice(&load_bf16_as_f16(&sf, &format!("{lp}.self_attn.v_proj.weight"))?);
                let q_norm_w = upload_u16(&load_bf16_as_f16(&sf, &format!("{lp}.self_attn.q_norm.weight"))?)?;
                let k_norm_w = upload_u16(&load_bf16_as_f16(&sf, &format!("{lp}.self_attn.k_norm.weight"))?)?;
                let o_proj_w = upload_u16(&load_bf16_as_f16(&sf, &format!("{lp}.self_attn.o_proj.weight"))?)?;
                let idx = attn_count;
                attn_count += 1;
                LayerAttn::Full {
                    qkv_proj_w: upload_u16(&qkv)?,
                    q_norm_w,
                    k_norm_w,
                    o_proj_w,
                    attn_idx: idx,
                }
            };

            let mut gu = Vec::with_capacity(2 * I * H);
            gu.extend_from_slice(&load_bf16_as_f16(&sf, &format!("{lp}.mlp.gate_proj.weight"))?);
            gu.extend_from_slice(&load_bf16_as_f16(&sf, &format!("{lp}.mlp.up_proj.weight"))?);
            let down_w = upload_u16(&load_bf16_as_f16(&sf, &format!("{lp}.mlp.down_proj.weight"))?)?;

            layers.push(LayerWeights {
                input_ln,
                post_ln,
                attn,
                gate_up_w: upload_u16(&gu)?,
                down_w,
            });
        }

        let a = |bytes: usize| DeviceBuf::alloc(bytes);
        let gdn_conv_states_slab = DeviceBuf::alloc_zeroed(gdn_count * GDN_QKV_CH * 3 * 2, &stream)?;
        let gdn_ssm_states_slab = DeviceBuf::alloc_zeroed(gdn_count * GDN_HV * GDN_D * GDN_D * 4, &stream)?;
        let mut k_caches = Vec::with_capacity(attn_count);
        let mut v_caches = Vec::with_capacity(attn_count);
        for _ in 0..attn_count {
            k_caches.push(a(kv_cap * ATTN_KV_HEADS * ATTN_D * 2)?);
            v_caches.push(a(kv_cap * ATTN_KV_HEADS * ATTN_D * 2)?);
        }
        stream.sync()?;

        let eng = Self {
            stream,
            kernels,
            eps,
            vocab_size,
            num_cls,
            tok_emb,
            cls_w,
            final_norm_w,
            inv_freqs,
            layers,
            gdn_conv_states_slab,
            gdn_ssm_states_slab,
            kv_cap,
            k_caches,
            v_caches,
            h_tok_ids: PinnedBuf::alloc(MAX_CHUNK)?,
            h_slot_pos: PinnedBuf::alloc(MAX_Q_SLOTS)?,
            h_logits: PinnedBuf::alloc(MAX_Q_SLOTS * num_cls)?,
            d_tok_ids: a(MAX_CHUNK * 4)?,
            d_h: a(MAX_CHUNK * H * 2)?,
            d_norm: a(MAX_CHUNK * H * 2)?,
            d_delta: a(MAX_CHUNK * H * 2)?,
            d_splitk: a(4 * 64 * GDN_IN_STRIDE * 4)?,
            d_gdn_in: a(MAX_CHUNK * GDN_IN_STRIDE * 2)?,
            d_q_norm: a(GDN_HK * MAX_CHUNK * GDN_D * 2)?,
            d_k_norm: a(GDN_HK * MAX_CHUNK * GDN_D * 2)?,
            d_v_buf: a(GDN_HV * MAX_CHUNK * GDN_D * 2)?,
            d_g_buf: a(GDN_HV * MAX_CHUNK * 4)?,
            d_beta_buf: a(GDN_HV * MAX_CHUNK * 4)?,
            d_a_bar: a(GDN_HV * MAX_CHUNK * 64 * 2)?,
            d_p_mat: a(GDN_HV * MAX_CHUNK * 64 * 2)?,
            d_o_f32: a(GDN_HV * MAX_CHUNK * GDN_D * 4)?,
            d_gdn_y: a(MAX_CHUNK * GDN_Z_CH * 2)?,
            d_qkv: a(MAX_CHUNK * ATTN_QKV_OUT * 2)?,
            d_q_buf: a(MAX_CHUNK * ATTN_Q_HEADS * ATTN_D * 2)?,
            d_gate_buf: a(MAX_CHUNK * ATTN_Q_HEADS * ATTN_D * 2)?,
            d_attn_out: a(MAX_CHUNK * ATTN_Q_HEADS * ATTN_D * 2)?,
            d_gu: a(MAX_CHUNK * 2 * I * 2)?,
            d_act: a(MAX_CHUNK * I * 2)?,
            d_slot_pos: a(MAX_Q_SLOTS * 4)?,
            d_slot_h: a(MAX_Q_SLOTS * H * 2)?,
            d_logits: a(MAX_Q_SLOTS * num_cls * 4)?,
            ctx,
        };
        let (free_b, tot_b) = eng.ctx.mem_info().unwrap_or((0, 0));
        eprintln!(
            "[catrt-decide] Loaded Qwen3.5-0.8B ({}L, {} GDN + {} Full, cls={}, kv_cap={}, gpu={}) in {:.2}s | VRAM free={:.2}/{:.2} GiB",
            num_layers,
            gdn_count,
            attn_count,
            num_cls,
            kv_cap,
            gpu,
            t0.elapsed().as_secs_f32(),
            free_b as f64 / (1024.0 * 1024.0 * 1024.0),
            tot_b as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        Ok(eng)
    }

    fn classify_slots(&mut self, ids: &[i32], slots: &[usize]) -> Result<Vec<Vec<f32>>, String> {
        if ids.is_empty() {
            return Err("empty token sequence".into());
        }
        if ids.len() > self.kv_cap {
            return Err(format!("request length {} exceeds pre-allocated kv_cap {}", ids.len(), self.kv_cap));
        }
        self.ctx.bind()?;
        let s = &self.stream;
        let k = &self.kernels;
        let sk = self.d_splitk.ptr;

        // Reset all GDN states in 2 async slab memsets (instead of 36!)
        self.gdn_conv_states_slab.zero_async(s)?;
        self.gdn_ssm_states_slab.zero_async(s)?;

        let mut out_rows = vec![vec![0.0f32; self.num_cls]; slots.len()];
        let mut start = 0usize;
        while start < ids.len() {
            let end = (start + MAX_CHUNK).min(ids.len());
            let chunk = &ids[start..end];
            let t_len = chunk.len() as i32;
            let sp = start as i32;

            self.h_tok_ids.as_mut_slice()[..chunk.len()].copy_from_slice(chunk);
            self.d_tok_ids.copy_from_host_async(&self.h_tok_ids.as_slice()[..chunk.len()], s)?;

            // Embed lookup (128-bit vectorized, bounds-checked against vocab_size!)
            {
                let mut ti = self.d_tok_ids.ptr;
                let mut te = self.tok_emb.ptr;
                let mut ho = self.d_h.ptr;
                let mut tl = t_len;
                let mut vs = self.vocab_size;
                let mut params = [
                    &mut ti as *mut _ as *mut c_void,
                    &mut te as *mut _ as *mut c_void,
                    &mut ho as *mut _ as *mut c_void,
                    &mut tl as *mut _ as *mut c_void,
                    &mut vs as *mut _ as *mut c_void,
                ];
                unsafe { k.embed_lookup.launch((t_len as u32, 1, 1), (128, 1, 1), 0, s, &mut params)?; }
            }

            let mut has_delta = false;
            for lw in &self.layers {
                // input_layernorm (fused with previous MLP residual!)
                {
                    let mut hp = self.d_h.ptr;
                    let mut dp = if has_delta { self.d_delta.ptr } else { 0 };
                    let mut nw = lw.input_ln.ptr;
                    let mut no = self.d_norm.ptr;
                    let mut tl = t_len;
                    let mut ep = self.eps;
                    let mut params = [
                        &mut hp as *mut _ as *mut c_void,
                        &mut dp as *mut _ as *mut c_void,
                        &mut nw as *mut _ as *mut c_void,
                        &mut no as *mut _ as *mut c_void,
                        &mut tl as *mut _ as *mut c_void,
                        &mut ep as *mut _ as *mut c_void,
                    ];
                    unsafe { k.res_gemma_norm.launch((t_len as u32, 1, 1), (256, 1, 1), 32, s, &mut params)?; }
                }

                match &lw.attn {
                    LayerAttn::Gdn { in_proj_w, conv_w, a_log, dt_bias, norm_w, out_proj_w, gdn_idx } => {
                        k.linear(s, self.d_norm.ptr, in_proj_w.ptr, self.d_gdn_in.ptr, sk, t_len, GDN_IN_STRIDE as i32, H as i32)?;
                        let cs_ptr = self.gdn_conv_states_slab.ptr + (*gdn_idx * GDN_QKV_CH * 3 * 2) as u64;
                        let ss_ptr = self.gdn_ssm_states_slab.ptr + (*gdn_idx * GDN_HV * GDN_D * GDN_D * 4) as u64;
                        // 1. Causal conv1d + SiLU + L2 norm + g/beta (v2: 0-barrier, 0-SMEM, 8 tok/warp!)
                        {
                            let mut qi = self.d_gdn_in.ptr;
                            let mut cw = conv_w.ptr;
                            let mut csr = cs_ptr;
                            let mut al = a_log.ptr;
                            let mut db = dt_bias.ptr;
                            let mut qn = self.d_q_norm.ptr;
                            let mut kn = self.d_k_norm.ptr;
                            let mut vb = self.d_v_buf.ptr;
                            let mut gb = self.d_g_buf.ptr;
                            let mut bb = self.d_beta_buf.ptr;
                            let mut tl = t_len;
                            let mut hk = GDN_HK as i32;
                            let mut hv = GDN_HV as i32;
                            let mut ist = GDN_IN_STRIDE as i32;
                            let mut ao = (GDN_QKV_CH + GDN_Z_CH) as i32;
                            let mut bo = (GDN_QKV_CH + GDN_Z_CH + GDN_HV) as i32;
                            let mut ep = self.eps;
                            let mut params = [
                                &mut qi as *mut _ as *mut c_void, &mut cw as *mut _ as *mut c_void,
                                &mut csr as *mut _ as *mut c_void, &mut al as *mut _ as *mut c_void,
                                &mut db as *mut _ as *mut c_void, &mut qn as *mut _ as *mut c_void,
                                &mut kn as *mut _ as *mut c_void, &mut vb as *mut _ as *mut c_void,
                                &mut gb as *mut _ as *mut c_void, &mut bb as *mut _ as *mut c_void,
                                &mut tl as *mut _ as *mut c_void, &mut hk as *mut _ as *mut c_void,
                                &mut hv as *mut _ as *mut c_void, &mut ist as *mut _ as *mut c_void,
                                &mut ao as *mut _ as *mut c_void, &mut bo as *mut _ as *mut c_void,
                                &mut ep as *mut _ as *mut c_void,
                            ];
                            let gx = ((t_len as u32) + 31) / 32;
                            let gy = (GDN_HK * 2 + GDN_HV) as u32;
                            unsafe { k.gdn_prep_qkv.launch((gx, gy, 1), (128, 1, 1), 0, s, &mut params)?; }
                        }
                        // 2. Update conv state
                        {
                            let mut qi = self.d_gdn_in.ptr;
                            let mut csio = cs_ptr;
                            let mut tl = t_len;
                            let mut ch = GDN_QKV_CH as i32;
                            let mut ist = GDN_IN_STRIDE as i32;
                            let mut params = [
                                &mut qi as *mut _ as *mut c_void, &mut csio as *mut _ as *mut c_void,
                                &mut tl as *mut _ as *mut c_void, &mut ch as *mut _ as *mut c_void,
                                &mut ist as *mut _ as *mut c_void,
                            ];
                            unsafe { k.gdn_upd_conv.launch((((GDN_QKV_CH as u32) + 255) / 256, 1, 1), (256, 1, 1), 0, s, &mut params)?; }
                        }
                        // 3. WY chunk-64 prep A/P (v2: XOR-swizzled 0 bank conflicts, 33280 B SMEM!)
                        {
                            let mut qn = self.d_q_norm.ptr;
                            let mut kn = self.d_k_norm.ptr;
                            let mut gb = self.d_g_buf.ptr;
                            let mut bb = self.d_beta_buf.ptr;
                            let mut ab = self.d_a_bar.ptr;
                            let mut pm = self.d_p_mat.ptr;
                            let mut tl = t_len;
                            let mut hk = GDN_HK as i32;
                            let mut hv = GDN_HV as i32;
                            let mut params = [
                                &mut qn as *mut _ as *mut c_void, &mut kn as *mut _ as *mut c_void,
                                &mut gb as *mut _ as *mut c_void, &mut bb as *mut _ as *mut c_void,
                                &mut ab as *mut _ as *mut c_void, &mut pm as *mut _ as *mut c_void,
                                &mut tl as *mut _ as *mut c_void, &mut hk as *mut _ as *mut c_void,
                                &mut hv as *mut _ as *mut c_void,
                            ];
                            let nc = ((t_len as u32) + 63) / 64;
                            unsafe { k.gdn_prep_ap.launch((nc, GDN_HK as u32, 1), (256, 1, 1), 33280, s, &mut params)?; }
                        }
                        // 4. WY chunk-64 recurrence (v2: XOR-swizzled 0 bank conflicts, 61056 B SMEM!)
                        {
                            let mut qn = self.d_q_norm.ptr;
                            let mut kn = self.d_k_norm.ptr;
                            let mut vb = self.d_v_buf.ptr;
                            let mut ab = self.d_a_bar.ptr;
                            let mut pm = self.d_p_mat.ptr;
                            let mut gb = self.d_g_buf.ptr;
                            let mut ssm = ss_ptr;
                            let mut of = self.d_o_f32.ptr;
                            let mut tl = t_len;
                            let mut hk = GDN_HK as i32;
                            let mut hv = GDN_HV as i32;
                            let mut params = [
                                &mut qn as *mut _ as *mut c_void, &mut kn as *mut _ as *mut c_void,
                                &mut vb as *mut _ as *mut c_void, &mut ab as *mut _ as *mut c_void,
                                &mut pm as *mut _ as *mut c_void, &mut gb as *mut _ as *mut c_void,
                                &mut ssm as *mut _ as *mut c_void, &mut of as *mut _ as *mut c_void,
                                &mut tl as *mut _ as *mut c_void, &mut hk as *mut _ as *mut c_void,
                                &mut hv as *mut _ as *mut c_void,
                            ];
                            unsafe { k.gdn_recurrent.launch(((GDN_HV * 4) as u32, 1, 1), (256, 1, 1), 61056, s, &mut params)?; }
                        }
                        // 5. RMSNormGated with **SiLU(z)** (v2: 0-barrier, 0-SMEM, 128-bit!)
                        {
                            let mut of = self.d_o_f32.ptr;
                            let mut zp = self.d_gdn_in.ptr + (GDN_QKV_CH * 2) as u64;
                            let mut nw = norm_w.ptr;
                            let mut yo = self.d_gdn_y.ptr;
                            let mut tl = t_len;
                            let mut hv = GDN_HV as i32;
                            let mut zs = GDN_IN_STRIDE as i32;
                            let mut ep = self.eps;
                            let mut params = [
                                &mut of as *mut _ as *mut c_void, &mut zp as *mut _ as *mut c_void,
                                &mut nw as *mut _ as *mut c_void, &mut yo as *mut _ as *mut c_void,
                                &mut tl as *mut _ as *mut c_void, &mut hv as *mut _ as *mut c_void,
                                &mut zs as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
                            ];
                            let gy = ((t_len as u32) + 3) / 4;
                            unsafe { k.gdn_silu_norm.launch((GDN_HV as u32, gy, 1), (128, 1, 1), 0, s, &mut params)?; }
                        }
                        // 6. out_proj -> d_delta
                        k.linear(s, self.d_gdn_y.ptr, out_proj_w.ptr, self.d_delta.ptr, sk, t_len, H as i32, GDN_Z_CH as i32)?;
                    }
                    LayerAttn::Full { qkv_proj_w, q_norm_w, k_norm_w, o_proj_w, attn_idx } => {
                        k.linear(s, self.d_norm.ptr, qkv_proj_w.ptr, self.d_qkv.ptr, sk, t_len, ATTN_QKV_OUT as i32, H as i32)?;
                        let kc = &self.k_caches[*attn_idx];
                        let vc = &self.v_caches[*attn_idx];
                        {
                            let mut qkv = self.d_qkv.ptr;
                            let mut qnw = q_norm_w.ptr;
                            let mut knw = k_norm_w.ptr;
                            let mut inf = self.inv_freqs.ptr;
                            let mut qo = self.d_q_buf.ptr;
                            let mut go = self.d_gate_buf.ptr;
                            let mut kcp = kc.ptr;
                            let mut vcp = vc.ptr;
                            let mut tl = t_len;
                            let mut stp = sp;
                            let mut ep = self.eps;
                            let mut params = [
                                &mut qkv as *mut _ as *mut c_void, &mut qnw as *mut _ as *mut c_void,
                                &mut knw as *mut _ as *mut c_void, &mut inf as *mut _ as *mut c_void,
                                &mut qo as *mut _ as *mut c_void, &mut go as *mut _ as *mut c_void,
                                &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
                                &mut tl as *mut _ as *mut c_void, &mut stp as *mut _ as *mut c_void,
                                &mut ep as *mut _ as *mut c_void,
                            ];
                            unsafe { k.qk_norm_rope.launch((t_len as u32, 10, 1), (256, 1, 1), 1088, s, &mut params)?; }
                        }
                        {
                            let mut qi = self.d_q_buf.ptr;
                            let mut gi = self.d_gate_buf.ptr;
                            let mut kcp = kc.ptr;
                            let mut vcp = vc.ptr;
                            let mut ao = self.d_attn_out.ptr;
                            let mut tl = t_len;
                            let mut stp = sp;
                            let mut params = [
                                &mut qi as *mut _ as *mut c_void, &mut gi as *mut _ as *mut c_void,
                                &mut kcp as *mut _ as *mut c_void, &mut vcp as *mut _ as *mut c_void,
                                &mut ao as *mut _ as *mut c_void, &mut tl as *mut _ as *mut c_void,
                                &mut stp as *mut _ as *mut c_void,
                            ];
                            if t_len >= 16 {
                                let gx = ((t_len as u32) + 15) / 16;
                                unsafe { k.causal_attn_gated_hmma.launch((gx, ATTN_Q_HEADS as u32, 1), (128, 1, 1), 28864, s, &mut params)?; }
                            } else {
                                let gx = ((t_len as u32) + 3) / 4;
                                unsafe { k.causal_attn_gated.launch((gx, ATTN_Q_HEADS as u32, 1), (128, 1, 1), 16384, s, &mut params)?; }
                            }
                        }
                        k.linear(s, self.d_attn_out.ptr, o_proj_w.ptr, self.d_delta.ptr, sk, t_len, H as i32, (ATTN_Q_HEADS * ATTN_D) as i32)?;
                    }
                }

                // post_attention_layernorm (fused with attn residual!)
                {
                    let mut hp = self.d_h.ptr;
                    let mut dp = self.d_delta.ptr;
                    let mut nw = lw.post_ln.ptr;
                    let mut no = self.d_norm.ptr;
                    let mut tl = t_len;
                    let mut ep = self.eps;
                    let mut params = [
                        &mut hp as *mut _ as *mut c_void, &mut dp as *mut _ as *mut c_void,
                        &mut nw as *mut _ as *mut c_void, &mut no as *mut _ as *mut c_void,
                        &mut tl as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
                    ];
                    unsafe { k.res_gemma_norm.launch((t_len as u32, 1, 1), (256, 1, 1), 32, s, &mut params)?; }
                }

                // Dense SwiGLU MLP (128-bit vectorized SwiGLU!)
                k.linear(s, self.d_norm.ptr, lw.gate_up_w.ptr, self.d_gu.ptr, sk, t_len, (2 * I) as i32, H as i32)?;
                {
                    let mut gup = self.d_gu.ptr;
                    let mut actp = self.d_act.ptr;
                    let mut tl = t_len;
                    let mut params = [
                        &mut gup as *mut _ as *mut c_void, &mut actp as *mut _ as *mut c_void,
                        &mut tl as *mut _ as *mut c_void,
                    ];
                    unsafe { k.swiglu.launch((t_len as u32, 2, 1), (224, 1, 1), 0, s, &mut params)?; }
                }
                k.linear(s, self.d_act.ptr, lw.down_w.ptr, self.d_delta.ptr, sk, t_len, H as i32, I as i32)?;
                has_delta = true;
            }

            // Collect any question slots falling in [start, end)
            let mut local_q_idx = Vec::new();
            let mut local_pos = Vec::new();
            for (qi, &slot) in slots.iter().enumerate() {
                if slot >= start && slot < end {
                    local_q_idx.push(qi);
                    local_pos.push((slot - start) as i32);
                }
            }
            if !local_pos.is_empty() {
                // Fuse final residual (d_h + d_delta) + GemmaRMSNorm ONLY on the gathered question slots!
                let mut off = 0usize;
                while off < local_pos.len() {
                    let take = (local_pos.len() - off).min(MAX_Q_SLOTS);
                    let nq = take as i32;
                    let nc = self.num_cls as i32;
                    self.h_slot_pos.as_mut_slice()[..take].copy_from_slice(&local_pos[off..off + take]);
                    self.d_slot_pos.copy_from_host_async(&self.h_slot_pos.as_slice()[..take], s)?;
                    {
                        let mut hp = self.d_h.ptr;
                        let mut dp = self.d_delta.ptr;
                        let mut sp_p = self.d_slot_pos.ptr;
                        let mut nw = self.final_norm_w.ptr;
                        let mut outp = self.d_slot_h.ptr;
                        let mut qn = nq;
                        let mut tl = t_len;
                        let mut ep = self.eps;
                        let mut params = [
                            &mut hp as *mut _ as *mut c_void, &mut dp as *mut _ as *mut c_void,
                            &mut sp_p as *mut _ as *mut c_void, &mut nw as *mut _ as *mut c_void,
                            &mut outp as *mut _ as *mut c_void, &mut qn as *mut _ as *mut c_void,
                            &mut tl as *mut _ as *mut c_void, &mut ep as *mut _ as *mut c_void,
                        ];
                        unsafe { k.gather_norm.launch((nq as u32, 1, 1), (256, 1, 1), 32, s, &mut params)?; }
                    }
                    {
                        let mut shp = self.d_slot_h.ptr;
                        let mut cwp = self.cls_w.ptr;
                        let mut lgp = self.d_logits.ptr;
                        let mut qn = nq;
                        let mut c_n = nc;
                        let mut params = [
                            &mut shp as *mut _ as *mut c_void, &mut cwp as *mut _ as *mut c_void,
                            &mut lgp as *mut _ as *mut c_void, &mut qn as *mut _ as *mut c_void,
                            &mut c_n as *mut _ as *mut c_void,
                        ];
                        let gx = ((nc as u32) + 7) / 8;
                        unsafe { k.classify.launch((gx, nq as u32, 1), (256, 1, 1), 0, s, &mut params)?; }
                    }
                    let n_flt = take * self.num_cls;
                    self.d_logits.copy_to_host_async(&mut self.h_logits.as_mut_slice()[..n_flt], s)?;
                    s.sync()?;
                    let flat = self.h_logits.as_slice();
                    for j in 0..take {
                        let qi = local_q_idx[off + j];
                        out_rows[qi].copy_from_slice(&flat[j * self.num_cls..(j + 1) * self.num_cls]);
                    }
                    off += take;
                }
            }
            start = end;
        }
        s.sync()?;
        Ok(out_rows)
    }
}

struct AppState {
    engine: Mutex<DecideEngine>,
    tok: DecideTokenizer,
    api_key: Option<String>,
    model_dir: String,
    served_name: String,
    max_request_tokens: usize,
}

fn add_identity_headers(hdrs: &mut HeaderMap, model_dir: &str) {
    if let Ok(hv) = HeaderValue::from_str(model_dir) {
        let _ = hdrs.insert("x-hindsight-decision-model", hv);
    }
    let _ = hdrs.insert("x-hindsight-decision-plugin-version", HeaderValue::from_static("0.6.0-catrt-rs"));
}

fn check_auth(headers: &HeaderMap, api_key: &Option<String>) -> bool {
    match api_key {
        None => true,
        Some(key) => {
            let expected = format!("Bearer {key}");
            headers
                .get(header::AUTHORIZATION)
                .and_then(|v| v.to_str().ok())
                .map(|s| s == expected)
                .unwrap_or(false)
        }
    }
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    let mut resp = Json(json!({"status": "ok"})).into_response();
    add_identity_headers(resp.headers_mut(), &st.model_dir);
    resp
}

async fn version(State(st): State<Arc<AppState>>) -> Response {
    let mut resp = Json(json!({"version": "catrt-decide-rs"})).into_response();
    add_identity_headers(resp.headers_mut(), &st.model_dir);
    resp
}

async fn list_models(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if !check_auth(&headers, &st.api_key) {
        return (StatusCode::UNAUTHORIZED, Json(json!({"error": "Unauthorized"}))).into_response();
    }
    let mut resp = Json(json!({
        "object": "list",
        "data": [{
            "id": st.served_name,
            "object": "model",
            "owned_by": "catrt-decide",
            "root": st.model_dir,
            "max_model_len": st.max_request_tokens,
            "hindsight_decision": {
                "model": st.model_dir,
                "revision": null,
                "plugin_version": "0.6.0-catrt-rs",
                "plugin_commit": null,
                "plugin_sha256": "catrt-decide-pure-rust-sm70"
            }
        }]
    }))
    .into_response();
    add_identity_headers(resp.headers_mut(), &st.model_dir);
    resp
}

async fn systemone(State(st): State<Arc<AppState>>, headers: HeaderMap, body_bytes: Bytes) -> Response {
    if !check_auth(&headers, &st.api_key) {
        let mut r = (StatusCode::UNAUTHORIZED, Json(json!({"error": "Unauthorized"}))).into_response();
        add_identity_headers(r.headers_mut(), &st.model_dir);
        return r;
    }
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<Response, Response> {
        let val = ordered_json::parse_ordered_json(&body_bytes).map_err(|_| {
            (StatusCode::BAD_REQUEST, Json(json!({"error": "the body is not valid JSON"}))).into_response()
        })?;
        let rendered = match st2.tok.render_request(&val, st2.max_request_tokens) {
            Ok(r) => r,
            Err(RenderError::ContextOverflow(msg)) => {
                let mut r = (StatusCode::BAD_REQUEST, Json(json!({"detail": {"error_type": "max_tokens_exceeded", "msg": msg}}))).into_response();
                add_identity_headers(r.headers_mut(), &st2.model_dir);
                return Err(r);
            }
            Err(RenderError::Unanswerable(msg)) => {
                let mut r = (StatusCode::UNPROCESSABLE_ENTITY, Json(json!({"detail": [{"loc": ["body"], "msg": msg, "type": "value_error"}]}))).into_response();
                add_identity_headers(r.headers_mut(), &st2.model_dir);
                return Err(r);
            }
            Err(RenderError::BadRequest(msg)) => {
                return Err((StatusCode::BAD_REQUEST, Json(json!({"error": msg}))).into_response());
            }
        };
        let slots: Vec<usize> = rendered.questions.iter().map(|q| q.slot).collect();
        let mut eng = st2.engine.lock().unwrap_or_else(|e| e.into_inner());
        let rows = eng.classify_slots(&rendered.ids, &slots).map_err(|e| {
            let mut r = (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e}))).into_response();
            add_identity_headers(r.headers_mut(), &st2.model_dir);
            r
        })?;
        let mut resp = Json(build_response(&rendered, &rows)).into_response();
        add_identity_headers(resp.headers_mut(), &st2.model_dir);
        Ok(resp)
    })
    .await;
    match res {
        Ok(Ok(resp)) | Ok(Err(resp)) => resp,
        Err(e) => {
            let mut resp = (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response();
            add_identity_headers(resp.headers_mut(), &st.model_dir);
            resp
        }
    }
}

fn parse_args() -> HashMap<String, String> {
    let mut map = HashMap::new();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        if let Some(k) = args[i].strip_prefix("--") {
            let v = args.get(i + 1).cloned().unwrap_or_default();
            map.insert(k.to_string(), v);
            i += 2;
        } else {
            i += 1;
        }
    }
    map
}

#[tokio::main]
async fn main() {
    let args = parse_args();
    let model_dir = args
        .get("model-dir")
        .cloned()
        .unwrap_or_else(|| "/opt/serve/models/hs-decide-1-flash".into());
    let tok = DecideTokenizer::from_file(&Path::new(&model_dir).join("tokenizer.json"))
        .expect("load DecideTokenizer");
    eprintln!(
        "[catrt-decide] classifier_ids={}, pair_codes={}, slot_token_id={}",
        tok.classifier_ids.len(),
        tok.pair_codes.len(),
        tok.slot_token_id
    );

    if let Some(dump_path) = args.get("dump-tokens") {
        let raw = std::fs::read(dump_path).expect("read dump json");
        let val = ordered_json::parse_ordered_json(&raw).expect("parse dump json");
        let r = match tok.render_request(&val, DEFAULT_MAX_KV) {
            Ok(x) => x,
            Err(RenderError::ContextOverflow(m) | RenderError::Unanswerable(m) | RenderError::BadRequest(m)) => panic!("{m}"),
        };
        let slots: Vec<usize> = r.questions.iter().map(|q| q.slot).collect();
        println!("{}", json!({"ids": r.ids, "slots": slots}));
        return;
    }

    let served_name = args
        .get("served-model-name")
        .cloned()
        .unwrap_or_else(|| "hs-decide-1-flash".into());
    let cubin = args
        .get("cubin")
        .cloned()
        .unwrap_or_else(|| {
            for cand in [
                "/dev/shm/catrt-rs-cubin/catrt_kernels_sm70.cubin",
                "/opt/serve/catrt-rs/bin/catrt_kernels_sm70.cubin",
                "bin/catrt_kernels_sm70.cubin",
            ] {
                if Path::new(cand).exists() {
                    return cand.into();
                }
            }
            "/opt/serve/catrt-rs/bin/catrt_kernels_sm70.cubin".into()
        });
    let gpu: i32 = args.get("gpu").and_then(|s| s.parse().ok()).unwrap_or(0);
    let host = args.get("host").cloned().unwrap_or_else(|| "0.0.0.0".into());
    let port: u16 = args.get("port").and_then(|s| s.parse().ok()).unwrap_or(8022);
    let api_key = args.get("api-key").cloned().filter(|s| !s.is_empty());
    let max_kv_tokens: usize = args
        .get("max-kv-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_MAX_KV)
        .max(MAX_CHUNK);
    let max_request_tokens: usize = args
        .get("max-request-tokens")
        .and_then(|s| s.parse().ok())
        .unwrap_or(max_kv_tokens)
        .min(max_kv_tokens);

    let eng = DecideEngine::load(&model_dir, &cubin, gpu, &tok.classifier_ids, max_kv_tokens)
        .expect("load DecideEngine");
    let st = Arc::new(AppState {
        engine: Mutex::new(eng),
        tok,
        api_key,
        model_dir,
        served_name,
        max_request_tokens,
    });

    let app = Router::new()
        .route("/health", get(health))
        .route("/version", get(version))
        .route("/v1/models", get(list_models))
        .route("/v1/systemone", post(systemone))
        .with_state(st);

    let addr = format!("{host}:{port}");
    eprintln!("[catrt-decide] listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(&addr).await.expect("bind");
    axum::serve(listener, app).tcp_nodelay(true).await.expect("serve");
}
