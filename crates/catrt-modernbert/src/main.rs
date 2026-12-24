//! Pure-Rust Volta SM70 ModernBERT Server (`hs-embed-1` :8092 & `hs-rerank-1` :8093).
//! Zero Python, zero PyTorch, zero C/C++ kernels — 100% pure Rust + SM70 CUBIN!

use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use catrt_cuda::{CudaContext, CudaFunc, CudaModule, CudaStream, DeviceBuf, PinnedBuf};
use catrt_loader::SafetensorFile;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokenizers::Tokenizer;
use uuid::Uuid;

const H: usize = 384;
const HEAD_DIM: usize = 64;
const INTER: usize = 1152;
const MAX_BATCH_TOKENS: usize = 16384;
const MAX_SEQ_LEN: usize = 8192;
const MAX_BATCH_SEQS: usize = 512;
const MAX_Q_TILES: usize = (MAX_BATCH_TOKENS / 4) + MAX_BATCH_SEQS + 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Embed,
    Rerank,
}

struct MbKernels {
    _module: CudaModule,
    embed_ln: CudaFunc,
    res_ln: CudaFunc,
    rope_qkv: CudaFunc,
    flash_varlen: CudaFunc,
    flash_varlen_hmma: CudaFunc,
    geglu: CudaFunc,
    mean_pool: CudaFunc,
    cls_gather: CudaFunc,
    head_norm_cls_sig: CudaFunc,
    gemv_m8: CudaFunc,
    gemm_128x128: CudaFunc,
    gemm_64x64: CudaFunc,
    gemm_32x32: CudaFunc,
    gemm_m16: CudaFunc,
}

impl MbKernels {
    fn load(cubin_path: &str) -> Result<Self, String> {
        let m = CudaModule::load_file(cubin_path)?;
        let f = |n: &str| m.get_function(n);
        let flash_varlen = f("mb_flash_attn_varlen_f16")?;
        let flash_varlen_hmma = f("mb_flash_attn_varlen_hmma_f16")?;
        flash_varlen_hmma.set_preferred_smem_carveout(100)?;
        let gemv_m8 = f("gemv_fp16_m8")?;
        let gemm_128x128 = f("gemm_fp16_hmma_128x128_w64x64")?;
        gemm_128x128.set_preferred_smem_carveout(100)?;
        let gemm_64x64 = f("gemm_fp16_hmma_64x64_v2")?;
        gemm_64x64.set_preferred_smem_carveout(100)?;
        let gemm_32x32 = f("gemm_fp16_hmma_32x32")?;
        let gemm_m16 = f("gemm_fp16_hmma_m16_bn16")?;
        let embed_ln = f("mb_embed_layernorm_f16")?;
        let res_ln = f("mb_residual_layernorm_f16")?;
        let rope_qkv = f("mb_rope_qkv_unpad_f16")?;
        let geglu = f("mb_geglu_f16")?;
        let mean_pool = f("mb_mean_pool_f32")?;
        let cls_gather = f("mb_cls_gather_f16")?;
        let head_norm_cls_sig = f("mb_head_norm_classify_sigmoid_f32")?;
        Ok(Self {
            _module: m,
            embed_ln,
            res_ln,
            rope_qkv,
            flash_varlen,
            flash_varlen_hmma,
            geglu,
            mean_pool,
            cls_gather,
            head_norm_cls_sig,
            gemv_m8,
            gemm_128x128,
            gemm_64x64,
            gemm_32x32,
            gemm_m16,
        })
    }

    fn linear(
        &self,
        s: &CudaStream,
        a: u64,
        b: u64,
        c: u64,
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
        let mut params = [
            &mut pa as *mut _ as *mut c_void,
            &mut pb as *mut _ as *mut c_void,
            &mut pc as *mut _ as *mut c_void,
            &mut ppeer as *mut _ as *mut c_void,
            &mut pm as *mut _ as *mut c_void,
            &mut pn as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
        ];
        if m <= 8 {
            let gx = ((n as u32) + 3) / 4;
            unsafe {
                self.gemv_m8
                    .launch((gx, 1, 1), (128, 1, 1), 0, s, &mut params)
            }
        } else if m <= 16 && (k & 63) == 0 {
            let gx = ((n as u32) + 15) / 16;
            unsafe {
                self.gemm_m16
                    .launch((gx, 1, 1), (128, 1, 1), 9216, s, &mut params)
            }
        } else if (m <= 32 && n <= 1152) || (m <= 192 && n <= 384 && k >= 1024) {
            let gx = ((n as u32) + 31) / 32;
            let gy = ((m as u32) + 31) / 32;
            unsafe {
                self.gemm_32x32
                    .launch((gx, gy, 1), (128, 1, 1), 10240, s, &mut params)
            }
        } else {
            let gx128 = ((n as u32) + 127) / 128;
            let gy128 = ((m as u32) + 127) / 128;
            if m >= 2048 && n >= 1024 && gx128 * gy128 >= 64 {
                unsafe {
                    self.gemm_128x128
                        .launch((gx128, gy128, 1), (128, 1, 1), 32768, s, &mut params)
                }
            } else {
                let gx = ((n as u32) + 63) / 64;
                let gy = ((m as u32) + 63) / 64;
                unsafe {
                    self.gemm_64x64
                        .launch((gx, gy, 1), (128, 1, 1), 16384, s, &mut params)
                }
            }
        }
    }
}

struct MbLayerWeights {
    is_sliding: bool,
    attn_norm_w: Option<DeviceBuf>, // None for layer 0
    wqkv: DeviceBuf,                  // [1152, 384] f16
    wo: DeviceBuf,                    // [384, 384] f16
    mlp_norm_w: DeviceBuf,            // [384] f16
    wi: DeviceBuf,                    // [2304, 384] f16
    mlp_wo: DeviceBuf,                // [384, 1152] f16
}

struct MbHeadWeights {
    dense: DeviceBuf,    // [384, 384] f16
    norm: DeviceBuf,     // [384] f16
    cls_w: DeviceBuf,    // [384] f16
    cls_bias: DeviceBuf, // [1] f16
}

struct MbEngine {
    stream: CudaStream,
    kernels: MbKernels,
    mode: Mode,
    vocab_size: i32,
    use_tanh_gelu: i32,
    window_half: i32,
    eps: f32,
    tok_emb: DeviceBuf,
    emb_norm_w: DeviceBuf,
    final_norm_w: DeviceBuf,
    layers: Vec<MbLayerWeights>,
    head: Option<MbHeadWeights>,
    inv_freqs_global: DeviceBuf,
    inv_freqs_local: DeviceBuf,
    // Page-locked host staging (zero pageable DMA bounce, dropped before ctx!)
    h_tok_ids: PinnedBuf<i32>,
    h_pos_ids: PinnedBuf<i32>,
    h_cu_seqlens: PinnedBuf<i32>,
    h_tile_meta: PinnedBuf<i32>,
    h_out_f32: PinnedBuf<f32>,
    // Pre-allocated scratch buffers
    d_tok_ids: DeviceBuf,
    d_pos_ids: DeviceBuf,
    d_cu_seqlens: DeviceBuf,
    d_tile_meta: DeviceBuf,
    d_h: DeviceBuf,
    d_norm: DeviceBuf,
    d_qkv: DeviceBuf,
    d_attn: DeviceBuf,
    d_wo: DeviceBuf,
    d_wi: DeviceBuf,
    d_act: DeviceBuf,
    d_cls: DeviceBuf,
    d_dense: DeviceBuf,
    d_out_f32: DeviceBuf,
    ctx: CudaContext,
}

fn upload_f16_tensor(sf: &SafetensorFile, name: &str) -> Result<DeviceBuf, String> {
    let (_meta, bytes) = sf.bytes(name)?;
    let buf = DeviceBuf::alloc(bytes.len())?;
    buf.copy_from_host(bytes)?;
    Ok(buf)
}

fn make_inv_freqs(theta: f64) -> Result<DeviceBuf, String> {
    let mut v = [0.0f32; 32];
    for d in 0..32 {
        let exp = (2 * d) as f64 / (HEAD_DIM as f64);
        v[d] = (1.0f64 / theta.powf(exp)) as f32;
    }
    let b = DeviceBuf::alloc(32 * 4)?;
    b.copy_from_host(&v)?;
    Ok(b)
}

impl MbEngine {
    fn load(model_dir: &str, cubin_path: &str, gpu: i32, mode: Mode) -> Result<Self, String> {
        let t0 = Instant::now();
        let cfg_text = std::fs::read_to_string(Path::new(model_dir).join("config.json"))
            .map_err(|e| format!("read config.json: {e}"))?;
        let cfg: Value = serde_json::from_str(&cfg_text).map_err(|e| format!("parse config: {e}"))?;
        let num_layers = cfg["num_hidden_layers"].as_u64().ok_or("num_hidden_layers")? as usize;
        let eps = cfg["norm_eps"]
            .as_f64()
            .or_else(|| cfg["layer_norm_eps"].as_f64())
            .unwrap_or(1e-5) as f32;
        let local_attn = cfg["local_attention"].as_u64().unwrap_or(128) as i32;
        let window_half = local_attn / 2;
        let global_theta = cfg["global_rope_theta"].as_f64().unwrap_or(160000.0);
        let local_theta = cfg["local_rope_theta"].as_f64().unwrap_or(160000.0);
        let hidden_act = cfg["hidden_activation"].as_str().unwrap_or("gelu");
        let use_tanh_gelu = if hidden_act.contains("tanh") { 1 } else { 0 };
        let layer_types: Vec<bool> = cfg["layer_types"]
            .as_array()
            .ok_or("layer_types")?
            .iter()
            .map(|v| v.as_str().unwrap_or("full_attention") == "sliding_attention")
            .collect();

        let ctx = CudaContext::retain_primary(gpu)?;
        ctx.bind()?;
        let stream = CudaStream::new()?;
        let kernels = MbKernels::load(cubin_path)?;

        let sf = SafetensorFile::open(Path::new(model_dir).join("model.safetensors"))?;
        let pfx = if mode == Mode::Rerank { "model." } else { "" };

        let tok_emb = upload_f16_tensor(&sf, &format!("{pfx}embeddings.tok_embeddings.weight"))?;
        let vocab_size = (tok_emb.bytes / (H * 2)) as i32;
        let emb_norm_w = upload_f16_tensor(&sf, &format!("{pfx}embeddings.norm.weight"))?;
        let final_norm_w = upload_f16_tensor(&sf, &format!("{pfx}final_norm.weight"))?;

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let attn_norm_w = if l == 0 {
                None
            } else {
                Some(upload_f16_tensor(&sf, &format!("{pfx}layers.{l}.attn_norm.weight"))?)
            };
            layers.push(MbLayerWeights {
                is_sliding: layer_types[l],
                attn_norm_w,
                wqkv: upload_f16_tensor(&sf, &format!("{pfx}layers.{l}.attn.Wqkv.weight"))?,
                wo: upload_f16_tensor(&sf, &format!("{pfx}layers.{l}.attn.Wo.weight"))?,
                mlp_norm_w: upload_f16_tensor(&sf, &format!("{pfx}layers.{l}.mlp_norm.weight"))?,
                wi: upload_f16_tensor(&sf, &format!("{pfx}layers.{l}.mlp.Wi.weight"))?,
                mlp_wo: upload_f16_tensor(&sf, &format!("{pfx}layers.{l}.mlp.Wo.weight"))?,
            });
        }

        let head = if mode == Mode::Rerank {
            Some(MbHeadWeights {
                dense: upload_f16_tensor(&sf, "head.dense.weight")?,
                norm: upload_f16_tensor(&sf, "head.norm.weight")?,
                cls_w: upload_f16_tensor(&sf, "classifier.weight")?,
                cls_bias: upload_f16_tensor(&sf, "classifier.bias")?,
            })
        } else {
            None
        };

        let inv_freqs_global = make_inv_freqs(global_theta)?;
        let inv_freqs_local = make_inv_freqs(local_theta)?;

        let a = |bytes: usize| DeviceBuf::alloc(bytes);
        let eng = Self {
            stream,
            kernels,
            mode,
            vocab_size,
            use_tanh_gelu,
            window_half,
            eps,
            tok_emb,
            emb_norm_w,
            final_norm_w,
            layers,
            head,
            inv_freqs_global,
            inv_freqs_local,
            h_tok_ids: PinnedBuf::alloc(MAX_BATCH_TOKENS)?,
            h_pos_ids: PinnedBuf::alloc(MAX_BATCH_TOKENS)?,
            h_cu_seqlens: PinnedBuf::alloc(MAX_BATCH_SEQS + 1)?,
            h_tile_meta: PinnedBuf::alloc(MAX_Q_TILES * 3)?,
            h_out_f32: PinnedBuf::alloc(MAX_BATCH_SEQS * H)?,
            d_tok_ids: a(MAX_BATCH_TOKENS * 4)?,
            d_pos_ids: a(MAX_BATCH_TOKENS * 4)?,
            d_cu_seqlens: a((MAX_BATCH_SEQS + 1) * 4)?,
            d_tile_meta: a(MAX_Q_TILES * 3 * 4)?,
            d_h: a(MAX_BATCH_TOKENS * H * 2)?,
            d_norm: a(MAX_BATCH_TOKENS * H * 2)?,
            d_qkv: a(MAX_BATCH_TOKENS * 3 * H * 2)?,
            d_attn: a(MAX_BATCH_TOKENS * H * 2)?,
            d_wo: a(MAX_BATCH_TOKENS * H * 2)?,
            d_wi: a(MAX_BATCH_TOKENS * 2 * INTER * 2)?,
            d_act: a(MAX_BATCH_TOKENS * INTER * 2)?,
            d_cls: a(MAX_BATCH_SEQS * H * 2)?,
            d_dense: a(MAX_BATCH_SEQS * H * 2)?,
            d_out_f32: a(MAX_BATCH_SEQS * H * 4)?,
            ctx,
        };
        let (free_b, tot_b) = eng.ctx.mem_info().unwrap_or((0, 0));
        eprintln!(
            "[catrt-modernbert] Loaded {} ({}L, mode={}, gpu={}) in {:.2}s | VRAM free={:.2}/{:.2} GiB",
            model_dir,
            num_layers,
            if mode == Mode::Embed { "embed" } else { "rerank" },
            gpu,
            t0.elapsed().as_secs_f32(),
            free_b as f64 / (1024.0 * 1024.0 * 1024.0),
            tot_b as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        Ok(eng)
    }

    fn forward_batch(&mut self, seqs: &[Vec<i32>]) -> Result<(Vec<f32>, usize), String> {
        let batch = seqs.len();
        if batch == 0 {
            return Ok((Vec::new(), 0));
        }
        // Chunk automatically if batch > MAX_BATCH_SEQS or total tokens > MAX_BATCH_TOKENS
        if batch > MAX_BATCH_SEQS {
            let dim = if self.mode == Mode::Embed { H } else { 1 };
            let mut all_out = Vec::with_capacity(batch * dim);
            let mut tot_toks = 0usize;
            for ch in seqs.chunks(MAX_BATCH_SEQS) {
                let (o, t) = self.forward_batch(ch)?;
                all_out.extend_from_slice(&o);
                tot_toks += t;
            }
            return Ok((all_out, tot_toks));
        }
        let total_toks: usize = seqs.iter().map(|s| s.len()).sum();
        if total_toks > MAX_BATCH_TOKENS && batch > 1 {
            let mid = batch / 2;
            let (mut o0, t0) = self.forward_batch(&seqs[..mid])?;
            let (o1, t1) = self.forward_batch(&seqs[mid..])?;
            o0.extend_from_slice(&o1);
            return Ok((o0, t0 + t1));
        }
        if total_toks > MAX_BATCH_TOKENS {
            return Err(format!("single sequence {total_toks} exceeds {MAX_BATCH_TOKENS}"));
        }

        let max_slen = seqs.iter().map(|s| s.len()).max().unwrap_or(0);
        let use_hmma_attn = max_slen >= 16;
        let q_step = if use_hmma_attn { 16i32 } else { 4i32 };
        let mut flat_len = 0usize;
        let mut tm_len = 0usize;
        {
            let h_ids = self.h_tok_ids.as_mut_slice();
            let h_pos = self.h_pos_ids.as_mut_slice();
            let h_cu = self.h_cu_seqlens.as_mut_slice();
            let h_tm = self.h_tile_meta.as_mut_slice();
            h_cu[0] = 0;
            for (bi, s) in seqs.iter().enumerate() {
                let start = flat_len as i32;
                let slen = s.len() as i32;
                h_ids[flat_len..flat_len + s.len()].copy_from_slice(s);
                for p in 0..s.len() {
                    h_pos[flat_len + p] = p as i32;
                }
                flat_len += s.len();
                let mut q = 0i32;
                while q < slen {
                    h_tm[tm_len] = start;
                    h_tm[tm_len + 1] = slen;
                    h_tm[tm_len + 2] = q;
                    tm_len += 3;
                    q += q_step;
                }
                h_cu[bi + 1] = start + slen;
            }
        }
        let num_tiles = (tm_len / 3) as i32;
        let t_len = total_toks as i32;

        self.ctx.bind()?;
        let s = &self.stream;
        self.d_tok_ids.copy_from_host_async(&self.h_tok_ids.as_slice()[..total_toks], s)?;
        self.d_pos_ids.copy_from_host_async(&self.h_pos_ids.as_slice()[..total_toks], s)?;
        self.d_cu_seqlens.copy_from_host_async(&self.h_cu_seqlens.as_slice()[..batch + 1], s)?;
        self.d_tile_meta.copy_from_host_async(&self.h_tile_meta.as_slice()[..tm_len], s)?;

        // 1. Embeddings + embeddings.norm (layer 0 skips attn_norm, bounds-checked against vocab_size!)
        {
            let mut tid_p = self.d_tok_ids.ptr;
            let mut te_p = self.tok_emb.ptr;
            let mut nw_p = self.emb_norm_w.ptr;
            let mut out_p = self.d_h.ptr;
            let mut tl = t_len;
            let mut vs = self.vocab_size;
            let mut ep = self.eps;
            let mut params = [
                &mut tid_p as *mut _ as *mut c_void,
                &mut te_p as *mut _ as *mut c_void,
                &mut nw_p as *mut _ as *mut c_void,
                &mut out_p as *mut _ as *mut c_void,
                &mut tl as *mut _ as *mut c_void,
                &mut vs as *mut _ as *mut c_void,
                &mut ep as *mut _ as *mut c_void,
            ];
            unsafe {
                self.kernels
                    .embed_ln
                    .launch((t_len as u32, 1, 1), (192, 1, 1), 64, s, &mut params)?;
            }
        }

        let k = &self.kernels;
        let mut has_pending_delta = false;
        for (l, lw) in self.layers.iter().enumerate() {
            let attn_in = if l == 0 {
                self.d_h.ptr
            } else {
                let mut h_p = self.d_h.ptr;
                let mut d_p = if has_pending_delta { self.d_wo.ptr } else { 0 };
                let mut nw_p = lw.attn_norm_w.as_ref().unwrap().ptr;
                let mut out_p = self.d_norm.ptr;
                let mut tl = t_len;
                let mut ep = self.eps;
                let mut params = [
                    &mut h_p as *mut _ as *mut c_void,
                    &mut d_p as *mut _ as *mut c_void,
                    &mut nw_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut tl as *mut _ as *mut c_void,
                    &mut ep as *mut _ as *mut c_void,
                ];
                unsafe {
                    k.res_ln
                        .launch((t_len as u32, 1, 1), (192, 1, 1), 64, s, &mut params)?;
                }
                self.d_norm.ptr
            };

            // Wqkv: [T, 384] x [1152, 384]^T -> [T, 1152]
            k.linear(s, attn_in, lw.wqkv.ptr, self.d_qkv.ptr, t_len, 3 * H as i32, H as i32)?;

            // RoPE Q and K (1 CTA per token covering all 12 Q/K heads!)
            {
                let mut qkv_p = self.d_qkv.ptr;
                let mut pos_p = self.d_pos_ids.ptr;
                let mut inf_p = if lw.is_sliding {
                    self.inv_freqs_local.ptr
                } else {
                    self.inv_freqs_global.ptr
                };
                let mut tl = t_len;
                let mut params = [
                    &mut qkv_p as *mut _ as *mut c_void,
                    &mut pos_p as *mut _ as *mut c_void,
                    &mut inf_p as *mut _ as *mut c_void,
                    &mut tl as *mut _ as *mut c_void,
                ];
                unsafe {
                    k.rope_qkv
                        .launch((t_len as u32, 1, 1), (384, 1, 1), 0, s, &mut params)?;
                }
            }

            // Bidirectional varlen FlashAttention (full or sliding, padded SMEM = 17088 B!)
            {
                let mut qkv_p = self.d_qkv.ptr;
                let mut tm_p = self.d_tile_meta.ptr;
                let mut out_p = self.d_attn.ptr;
                let mut nt = num_tiles;
                let mut wh = if lw.is_sliding { self.window_half } else { 0 };
                let mut params = [
                    &mut qkv_p as *mut _ as *mut c_void,
                    &mut tm_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut nt as *mut _ as *mut c_void,
                    &mut wh as *mut _ as *mut c_void,
                ];
                unsafe {
                    if use_hmma_attn {
                        k.flash_varlen_hmma
                            .launch((num_tiles as u32, 6, 1), (128, 1, 1), 17088, s, &mut params)?;
                    } else {
                        k.flash_varlen
                            .launch((num_tiles as u32, 6, 1), (128, 1, 1), 8192, s, &mut params)?;
                    }
                }
            }

            // Wo: [T, 384] x [384, 384]^T -> d_wo [T, 384]
            k.linear(s, self.d_attn.ptr, lw.wo.ptr, self.d_wo.ptr, t_len, H as i32, H as i32)?;

            // Fuse attn residual add + mlp_norm
            {
                let mut h_p = self.d_h.ptr;
                let mut d_p = self.d_wo.ptr;
                let mut nw_p = lw.mlp_norm_w.ptr;
                let mut out_p = self.d_norm.ptr;
                let mut tl = t_len;
                let mut ep = self.eps;
                let mut params = [
                    &mut h_p as *mut _ as *mut c_void,
                    &mut d_p as *mut _ as *mut c_void,
                    &mut nw_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut tl as *mut _ as *mut c_void,
                    &mut ep as *mut _ as *mut c_void,
                ];
                unsafe {
                    k.res_ln
                        .launch((t_len as u32, 1, 1), (192, 1, 1), 64, s, &mut params)?;
                }
            }

            // Wi: [T, 384] x [2304, 384]^T -> d_wi [T, 2304]
            k.linear(s, self.d_norm.ptr, lw.wi.ptr, self.d_wi.ptr, t_len, (2 * INTER) as i32, H as i32)?;

            // GeGLU: [T, 2304] -> d_act [T, 1152] (128-bit vectorized, 1 CTA/token!)
            {
                let mut wi_p = self.d_wi.ptr;
                let mut act_p = self.d_act.ptr;
                let mut tl = t_len;
                let mut ut = self.use_tanh_gelu;
                let mut params = [
                    &mut wi_p as *mut _ as *mut c_void,
                    &mut act_p as *mut _ as *mut c_void,
                    &mut tl as *mut _ as *mut c_void,
                    &mut ut as *mut _ as *mut c_void,
                ];
                unsafe {
                    k.geglu
                        .launch((t_len as u32, 1, 1), (144, 1, 1), 0, s, &mut params)?;
                }
            }

            // mlp.Wo: [T, 1152] x [384, 1152]^T -> d_wo [T, 384]
            k.linear(s, self.d_act.ptr, lw.mlp_wo.ptr, self.d_wo.ptr, t_len, H as i32, INTER as i32)?;
            has_pending_delta = true;
        }

        // Fuse final residual add + final_norm -> d_norm
        {
            let mut h_p = self.d_h.ptr;
            let mut d_p = self.d_wo.ptr;
            let mut nw_p = self.final_norm_w.ptr;
            let mut out_p = self.d_norm.ptr;
            let mut tl = t_len;
            let mut ep = self.eps;
            let mut params = [
                &mut h_p as *mut _ as *mut c_void,
                &mut d_p as *mut _ as *mut c_void,
                &mut nw_p as *mut _ as *mut c_void,
                &mut out_p as *mut _ as *mut c_void,
                &mut tl as *mut _ as *mut c_void,
                &mut ep as *mut _ as *mut c_void,
            ];
            unsafe {
                k.res_ln
                    .launch((t_len as u32, 1, 1), (192, 1, 1), 64, s, &mut params)?;
            }
        }

        match self.mode {
            Mode::Embed => {
                let mut h_p = self.d_norm.ptr;
                let mut cu_p = self.d_cu_seqlens.ptr;
                let mut o_p = self.d_out_f32.ptr;
                let mut bb = batch as i32;
                let mut params = [
                    &mut h_p as *mut _ as *mut c_void,
                    &mut cu_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                ];
                unsafe {
                    k.mean_pool
                        .launch((batch as u32, 1, 1), (192, 1, 1), 0, s, &mut params)?;
                }
                let n_out = batch * H;
                self.d_out_f32.copy_to_host_async(&mut self.h_out_f32.as_mut_slice()[..n_out], s)?;
                s.sync()?;
                Ok((self.h_out_f32.as_slice()[..n_out].to_vec(), total_toks))
            }
            Mode::Rerank => {
                let hw = self.head.as_ref().unwrap();
                let mut h_p = self.d_norm.ptr;
                let mut cu_p = self.d_cu_seqlens.ptr;
                let mut c_p = self.d_cls.ptr;
                let mut bb = batch as i32;
                let mut params = [
                    &mut h_p as *mut _ as *mut c_void,
                    &mut cu_p as *mut _ as *mut c_void,
                    &mut c_p as *mut _ as *mut c_void,
                    &mut bb as *mut _ as *mut c_void,
                ];
                unsafe {
                    k.cls_gather
                        .launch((batch as u32, 1, 1), (192, 1, 1), 0, s, &mut params)?;
                }
                k.linear(s, self.d_cls.ptr, hw.dense.ptr, self.d_dense.ptr, bb, H as i32, H as i32)?;
                {
                    let mut dn_p = self.d_dense.ptr;
                    let mut hn_p = hw.norm.ptr;
                    let mut cw_p = hw.cls_w.ptr;
                    let mut cb_p = hw.cls_bias.ptr;
                    let mut sc_p = self.d_out_f32.ptr;
                    let mut ep = self.eps;
                    // ModernBertPooler in vLLM uses exact nn.GELU()!
                    let mut ut = 0i32;
                    let mut params = [
                        &mut dn_p as *mut _ as *mut c_void,
                        &mut hn_p as *mut _ as *mut c_void,
                        &mut cw_p as *mut _ as *mut c_void,
                        &mut cb_p as *mut _ as *mut c_void,
                        &mut sc_p as *mut _ as *mut c_void,
                        &mut bb as *mut _ as *mut c_void,
                        &mut ep as *mut _ as *mut c_void,
                        &mut ut as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        k.head_norm_cls_sig
                            .launch((batch as u32, 1, 1), (192, 1, 1), 64, s, &mut params)?;
                    }
                }
                self.d_out_f32.copy_to_host_async(&mut self.h_out_f32.as_mut_slice()[..batch], s)?;
                s.sync()?;
                Ok((self.h_out_f32.as_slice()[..batch].to_vec(), total_toks))
            }
        }
    }
}

struct AppState {
    engine: Mutex<MbEngine>,
    tokenizer: Tokenizer,
    model_name: String,
    mode: Mode,
    vocab_size: i32,
    cls_id: i32,
    sep_id: i32,
}

fn b64_encode(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((bytes.len() + 2) / 3) * 4);
    for c in bytes.chunks(3) {
        let b0 = c[0] as u32;
        let b1 = if c.len() > 1 { c[1] as u32 } else { 0 };
        let b2 = if c.len() > 2 { c[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if c.len() > 1 { T[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if c.len() > 2 { T[(n & 63) as usize] as char } else { '=' });
    }
    out
}

async fn health() -> impl IntoResponse {
    Json(json!({"status": "ok"}))
}

async fn list_models(State(st): State<Arc<AppState>>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.model_name,
            "object": "model",
            "owned_by": "catrt-modernbert",
            "max_model_len": MAX_SEQ_LEN
        }]
    }))
}

#[derive(Deserialize)]
struct EmbedReq {
    input: Value,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    dimensions: Option<usize>,
}

fn clamp_single_ids(mut ids: Vec<i32>, cls_id: i32, sep_id: i32) -> Vec<i32> {
    if ids.len() > MAX_SEQ_LEN {
        ids.truncate(MAX_SEQ_LEN);
        if let Some(last) = ids.last_mut() {
            *last = sep_id;
        }
    }
    if ids.is_empty() {
        ids.push(cls_id);
        ids.push(sep_id);
    }
    ids
}

fn encode_singles_batch(tok: &Tokenizer, texts: &[String], cls_id: i32, sep_id: i32) -> Result<Vec<Vec<i32>>, String> {
    let refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
    let encs = tok.encode_batch(refs, true).map_err(|e| format!("tok batch: {e}"))?;
    Ok(encs
        .into_iter()
        .map(|enc| {
            let ids: Vec<i32> = enc.get_ids().iter().map(|&x| x as i32).collect();
            clamp_single_ids(ids, cls_id, sep_id)
        })
        .collect())
}

fn encode_pairs_batch(
    tok: &Tokenizer,
    pairs: &[(String, String)],
    cls_id: i32,
    sep_id: i32,
) -> Result<Vec<Vec<i32>>, String> {
    let inputs: Vec<(&str, &str)> = pairs.iter().map(|(q, d)| (q.as_str(), d.as_str())).collect();
    let encs = tok.encode_batch(inputs, true).map_err(|e| format!("tok pair batch: {e}"))?;
    let mut out = Vec::with_capacity(encs.len());
    for (idx, enc) in encs.into_iter().enumerate() {
        let ids = enc.get_ids();
        if ids.len() <= MAX_SEQ_LEN {
            let mut v: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
            if v.is_empty() {
                v.push(cls_id);
                v.push(sep_id);
            }
            out.push(v);
        } else {
            // Preserve query tokens and truncate document first (LongestFirst / doc-truncation)!
            let (q, d) = &pairs[idx];
            let q_enc = tok.encode(q.as_str(), false).map_err(|e| format!("tok q: {e}"))?;
            let d_enc = tok.encode(d.as_str(), false).map_err(|e| format!("tok d: {e}"))?;
            let budget = MAX_SEQ_LEN - 3; // [CLS] q [SEP] d [SEP]
            let q_raw = q_enc.get_ids();
            let d_raw = d_enc.get_ids();
            let q_take = if q_raw.len() + d_raw.len() <= budget {
                q_raw.len()
            } else if q_raw.len() <= budget / 2 {
                q_raw.len()
            } else {
                budget.saturating_sub(d_raw.len().min(budget / 2)).min(q_raw.len())
            };
            let d_take = budget.saturating_sub(q_take).min(d_raw.len());
            let mut v = Vec::with_capacity(3 + q_take + d_take);
            v.push(cls_id);
            v.extend(q_raw[..q_take].iter().map(|&x| x as i32));
            v.push(sep_id);
            v.extend(d_raw[..d_take].iter().map(|&x| x as i32));
            v.push(sep_id);
            out.push(v);
        }
    }
    Ok(out)
}

fn parse_valid_token_slice(arr: &[Value], vocab_size: i32) -> Result<Vec<i32>, String> {
    if arr.is_empty() {
        return Err("token array must not be empty".into());
    }
    let mut out = Vec::with_capacity(arr.len().min(MAX_SEQ_LEN));
    for x in arr.iter().take(MAX_SEQ_LEN) {
        let Some(v) = x.as_i64() else {
            return Err("token array must contain only integer token IDs".into());
        };
        if v < 0 || v >= vocab_size as i64 {
            return Err(format!("token ID {v} out of valid range 0..{vocab_size}"));
        }
        out.push(v as i32);
    }
    Ok(out)
}

enum ParsedEmbedInput {
    Strings(Vec<String>),
    TokenSeqs(Vec<Vec<i32>>),
}

#[derive(Serialize)]
struct FloatEmbedItem<'a> {
    object: &'static str,
    index: usize,
    embedding: &'a [f32],
}

#[derive(Serialize)]
struct FloatEmbedUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct FloatEmbedResp<'a> {
    object: &'static str,
    data: Vec<FloatEmbedItem<'a>>,
    model: String,
    usage: FloatEmbedUsage,
}

async fn embeddings(State(st): State<Arc<AppState>>, Json(req): Json<EmbedReq>) -> Response {
    if st.mode != Mode::Embed {
        return (StatusCode::NOT_FOUND, Json(json!({"error": "not an embed server"}))).into_response();
    }
    if let Some(d) = req.dimensions {
        if d == 0 || d > H {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"error": format!("dimensions must be in 1..={H}")})),
            )
                .into_response();
        }
    }
    let parsed: Result<ParsedEmbedInput, String> = match &req.input {
        Value::String(s) => Ok(ParsedEmbedInput::Strings(vec![s.clone()])),
        Value::Array(arr) if arr.is_empty() => Err("input batch must not be empty".into()),
        Value::Array(arr) => {
            if arr[0].is_string() {
                let mut texts = Vec::with_capacity(arr.len());
                for v in arr {
                    let Some(s) = v.as_str() else {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({"error": "mixed types in input array; expected all strings"})),
                        )
                            .into_response();
                    };
                    texts.push(s.to_string());
                }
                Ok(ParsedEmbedInput::Strings(texts))
            } else if arr[0].is_number() {
                parse_valid_token_slice(arr, st.vocab_size).map(|v| ParsedEmbedInput::TokenSeqs(vec![v]))
            } else if arr[0].is_array() {
                let mut seqs = Vec::with_capacity(arr.len());
                for sub in arr {
                    let Some(sub_arr) = sub.as_array() else {
                        return (
                            StatusCode::BAD_REQUEST,
                            Json(json!({"error": "mixed types in input array; expected all token arrays"})),
                        )
                            .into_response();
                    };
                    match parse_valid_token_slice(sub_arr, st.vocab_size) {
                        Ok(s) => seqs.push(s),
                        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
                    }
                }
                Ok(ParsedEmbedInput::TokenSeqs(seqs))
            } else {
                Err("unsupported input type".into())
            }
        }
        _ => Err("input must be string or array".into()),
    };
    let parsed = match parsed {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
    };
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<(Vec<f32>, usize, usize), (StatusCode, String)> {
        let seqs = match parsed {
            ParsedEmbedInput::Strings(texts) => {
                encode_singles_batch(&st2.tokenizer, &texts, st2.cls_id, st2.sep_id)
                    .map_err(|e| (StatusCode::BAD_REQUEST, e))?
            }
            ParsedEmbedInput::TokenSeqs(s) => s,
        };
        let b = seqs.len();
        let mut eng = st2.engine.lock().unwrap_or_else(|e| e.into_inner());
        let (vecs, total_toks) = eng.forward_batch(&seqs).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
        Ok((vecs, total_toks, b))
    })
    .await;
    let (vecs, total_toks, b) = match res {
        Ok(Ok(x)) => x,
        Ok(Err((code, e))) => return (code, Json(json!({"error": e}))).into_response(),
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response(),
    };
    let use_b64 = req.encoding_format.as_deref() == Some("base64");
    let dim = req.dimensions.unwrap_or(H).min(H);
    let model_name = req.model.unwrap_or_else(|| st.model_name.clone());
    if use_b64 {
        let mut data = Vec::with_capacity(b);
        for i in 0..b {
            let slice = &vecs[i * H..i * H + dim];
            let bytes: Vec<u8> = slice.iter().flat_map(|f| f.to_le_bytes()).collect();
            data.push(json!({
                "object": "embedding",
                "index": i,
                "embedding": b64_encode(&bytes)
            }));
        }
        Json(json!({
            "object": "list",
            "data": data,
            "model": model_name,
            "usage": {
                "prompt_tokens": total_toks,
                "total_tokens": total_toks
            }
        }))
        .into_response()
    } else {
        let mut data = Vec::with_capacity(b);
        for i in 0..b {
            data.push(FloatEmbedItem {
                object: "embedding",
                index: i,
                embedding: &vecs[i * H..i * H + dim],
            });
        }
        let body = serde_json::to_vec(&FloatEmbedResp {
            object: "list",
            data,
            model: model_name,
            usage: FloatEmbedUsage {
                prompt_tokens: total_toks,
                total_tokens: total_toks,
            },
        })
        .unwrap_or_default();
        ([(axum::http::header::CONTENT_TYPE, "application/json")], body).into_response()
    }
}

#[derive(Deserialize)]
struct RerankReq {
    query: String,
    documents: Vec<Value>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    top_n: Option<usize>,
    #[serde(default)]
    return_documents: Option<bool>,
}

async fn rerank(State(st): State<Arc<AppState>>, Json(req): Json<RerankReq>) -> Response {
    if st.mode != Mode::Rerank {
        return (StatusCode::NOT_FOUND, Json(json!({"error": "not a rerank server"}))).into_response();
    }
    if req.documents.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "documents must not be empty"}))).into_response();
    }
    let mut texts = Vec::with_capacity(req.documents.len());
    let mut pairs = Vec::with_capacity(req.documents.len());
    for doc in &req.documents {
        let t = match doc {
            Value::String(s) => s.clone(),
            Value::Object(m) => match m.get("text").and_then(|v| v.as_str()) {
                Some(s) => s.to_string(),
                None => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"error": "document object must contain string field 'text'"})),
                    )
                        .into_response()
                }
            },
            _ => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({"error": "each document must be a string or {\"text\": ...} object"})),
                )
                    .into_response()
            }
        };
        pairs.push((req.query.clone(), t.clone()));
        texts.push(t);
    }
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<(Vec<f32>, usize), (StatusCode, String)> {
        let seqs = encode_pairs_batch(&st2.tokenizer, &pairs, st2.cls_id, st2.sep_id)
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        let mut eng = st2.engine.lock().unwrap_or_else(|e| e.into_inner());
        eng.forward_batch(&seqs).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
    })
    .await;
    let (scores, total_toks) = match res {
        Ok(Ok(x)) => x,
        Ok(Err((code, e))) => return (code, Json(json!({"error": e}))).into_response(),
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response(),
    };
    let mut idxs: Vec<usize> = (0..scores.len()).collect();
    idxs.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(std::cmp::Ordering::Equal));
    if let Some(top_n) = req.top_n {
        if top_n < idxs.len() {
            idxs.truncate(top_n);
        }
    }
    let ret_doc = req.return_documents.unwrap_or(true);
    let results: Vec<Value> = idxs
        .into_iter()
        .map(|i| {
            if ret_doc {
                json!({
                    "index": i,
                    "document": {"text": texts[i]},
                    "relevance_score": scores[i]
                })
            } else {
                json!({
                    "index": i,
                    "relevance_score": scores[i]
                })
            }
        })
        .collect();
    Json(json!({
        "id": format!("rerank-{}", Uuid::new_v4().simple()),
        "model": req.model.unwrap_or_else(|| st.model_name.clone()),
        "usage": {"total_tokens": total_toks},
        "results": results
    }))
    .into_response()
}

#[derive(Deserialize)]
struct ScoreReq {
    text_1: Value,
    text_2: Value,
    #[serde(default)]
    model: Option<String>,
}

fn as_str_vec(v: &Value) -> Result<Vec<String>, &'static str> {
    match v {
        Value::String(s) => Ok(vec![s.clone()]),
        Value::Array(a) => {
            let mut out = Vec::with_capacity(a.len());
            for x in a {
                let Some(s) = x.as_str() else {
                    return Err("text_1 and text_2 arrays must contain only strings");
                };
                out.push(s.to_string());
            }
            Ok(out)
        }
        _ => Err("text_1 and text_2 must be string or array of strings"),
    }
}

async fn score(State(st): State<Arc<AppState>>, Json(req): Json<ScoreReq>) -> Response {
    if st.mode != Mode::Rerank {
        return (StatusCode::NOT_FOUND, Json(json!({"error": "not a rerank server"}))).into_response();
    }
    let t1 = match as_str_vec(&req.text_1) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
    };
    let t2 = match as_str_vec(&req.text_2) {
        Ok(v) => v,
        Err(e) => return (StatusCode::BAD_REQUEST, Json(json!({"error": e}))).into_response(),
    };
    let n = t1.len().max(t2.len());
    if t1.is_empty() || t2.is_empty() || (t1.len() != t2.len() && t1.len() != 1 && t2.len() != 1) {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": "text_1 and text_2 length mismatch"}))).into_response();
    }
    let mut pairs = Vec::with_capacity(n);
    for i in 0..n {
        let a = t1[if t1.len() == 1 { 0 } else { i }].clone();
        let b = t2[if t2.len() == 1 { 0 } else { i }].clone();
        pairs.push((a, b));
    }
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || -> Result<(Vec<f32>, usize), (StatusCode, String)> {
        let seqs = encode_pairs_batch(&st2.tokenizer, &pairs, st2.cls_id, st2.sep_id)
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
        let mut eng = st2.engine.lock().unwrap_or_else(|e| e.into_inner());
        eng.forward_batch(&seqs).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))
    })
    .await;
    let (scores, total_toks) = match res {
        Ok(Ok(x)) => x,
        Ok(Err((code, e))) => return (code, Json(json!({"error": e}))).into_response(),
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"error": e.to_string()}))).into_response(),
    };
    let data: Vec<Value> = scores
        .into_iter()
        .enumerate()
        .map(|(i, s)| json!({"index": i, "object": "score", "score": s}))
        .collect();
    Json(json!({
        "id": format!("score-{}", Uuid::new_v4().simple()),
        "object": "list",
        "model": req.model.unwrap_or_else(|| st.model_name.clone()),
        "usage": {"prompt_tokens": total_toks, "total_tokens": total_toks},
        "data": data
    }))
    .into_response()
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
    let mode = match args.get("mode").map(|s| s.as_str()).unwrap_or("embed") {
        "embed" => Mode::Embed,
        "rerank" => Mode::Rerank,
        other => panic!("invalid --mode {other}"),
    };
    let model_dir = args.get("model-dir").cloned().unwrap_or_else(|| {
        if mode == Mode::Embed {
            "/opt/serve/models/hs-embed-1".into()
        } else {
            "/opt/serve/models/hs-rerank-1".into()
        }
    });
    let served_name = args.get("served-model-name").cloned().unwrap_or_else(|| {
        if mode == Mode::Embed { "hs-embed-1".into() } else { "hs-rerank-1".into() }
    });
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
    let gpu: i32 = args.get("gpu").and_then(|s| s.parse().ok()).unwrap_or(1);
    let host = args.get("host").cloned().unwrap_or_else(|| "0.0.0.0".into());
    let port: u16 = args
        .get("port")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if mode == Mode::Embed { 8092 } else { 8093 });

    let tok_path = Path::new(&model_dir).join("tokenizer.json");
    let mut tokenizer = Tokenizer::from_file(&tok_path).expect("load tokenizer.json");
    let _ = tokenizer.with_padding(None);
    let _ = tokenizer.with_truncation(None);
    let cls_id = tokenizer
        .token_to_id("[CLS]")
        .or_else(|| tokenizer.token_to_id("<s>"))
        .unwrap_or(50281) as i32;
    let sep_id = tokenizer
        .token_to_id("[SEP]")
        .or_else(|| tokenizer.token_to_id("</s>"))
        .unwrap_or(50282) as i32;

    let eng = MbEngine::load(&model_dir, &cubin, gpu, mode).expect("load MbEngine");
    let vocab_size = eng.vocab_size;
    eprintln!(
        "[catrt-modernbert] special tokens resolved: cls_id={cls_id}, sep_id={sep_id}, vocab_size={vocab_size}"
    );
    let st = Arc::new(AppState {
        engine: Mutex::new(eng),
        tokenizer,
        model_name: served_name,
        mode,
        vocab_size,
        cls_id,
        sep_id,
    });

    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/rerank", post(rerank))
        .route("/rerank", post(rerank))
        .route("/score", post(score))
        .with_state(st);

    let addr = format!("{host}:{port}");
    eprintln!("[catrt-modernbert] listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(&addr).await.expect("bind");
    axum::serve(listener, app).tcp_nodelay(true).await.expect("serve");
}
