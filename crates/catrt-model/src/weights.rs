//! Parallel TP=2 Safetensors weight loader for Qwen4-35B-A3B NVFP4 + PLE (pinned UVA host RAM).
//! Zero Python, zero PyTorch — loads and packs directly onto V100 GPU 0 & GPU 1 in pure Rust!

use catrt_cuda::{CudaContext, DeviceBuf, PinnedBuf};
use catrt_loader::{ShardedCheckpoint, bf16_to_f16, pack_nvfp4_qpn2_expert};
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;

pub const H_DIM: usize = 2048;
pub const HC_COUNT: usize = 4;
pub const HC_DIM: usize = H_DIM * HC_COUNT; // 8192
pub const HC_RANK: usize = 256;
pub const NUM_LAYERS: usize = 40;
pub const NUM_EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const I_LOCAL: usize = 256; // 512 / 2
pub const VOCAB_SIZE: usize = 248320;
pub const VOCAB_LOCAL: usize = VOCAB_SIZE / 2; // 124160
pub const EOS_TOKEN_ID: i32 = 248044;
pub const EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 1.0e7;

// GDN TP=2 local constants
pub const GDN_HK_LOCAL: usize = 8;
pub const GDN_HV_LOCAL: usize = 16;
pub const GDN_D: usize = 128;
pub const GDN_QKV_LOCAL: usize = (2 * GDN_HK_LOCAL + GDN_HV_LOCAL) * GDN_D; // 4096
pub const GDN_Z_LOCAL: usize = GDN_HV_LOCAL * GDN_D; // 2048

// QSA TP=2 local constants
pub const QSA_HQ_LOCAL: usize = 8;
pub const QSA_HKV_LOCAL: usize = 1;
pub const QSA_D: usize = 256;
pub const QSA_BLOCK_SIZE: usize = 4096;
pub const QSA_BUDGET: usize = 4096;
pub const QSA_COMPRESS: usize = 4;

pub struct HcWeights {
    pub norm_w: DeviceBuf,          // [8192] f16
    pub down_inj_w: DeviceBuf,      // [260, 8192] f16 (or [256, 8192] for final mixer)
    pub up_w: DeviceBuf,            // [8192, 256] f16
    pub down_inj_packed: DeviceBuf, // [33, 512, 8, 16] f16 (HMMA.884 tile-swizzled)
    pub up_packed: DeviceBuf,       // [128, 4, 16, 16, 16] f16 (HMMA.884 tile-swizzled)
    pub has_inj: bool,
}

pub struct GdnWeights {
    pub in_qkvzab_w: DeviceBuf,      // [6176, 2048] f16 (qkv 0..4096, z 4096..6144, a 6144..6160, b 6160..6176)
    pub in_qkvzab_packed: DeviceBuf, // [386, 128, 16, 16] f16
    pub conv1d_w: DeviceBuf,    // [4096, 4] f16
    pub a_log: DeviceBuf,       // [16] f32
    pub dt_bias: DeviceBuf,     // [16] f32
    pub norm_w: DeviceBuf,      // [128] f16
    pub out_proj_w: DeviceBuf,       // [2048, 2048] f16
    pub out_proj_packed: DeviceBuf,  // [128, 128, 16, 16] f16
}

pub struct QsaWeights {
    pub qkv_w: DeviceBuf,        // [4608, 2048] f16 (qg 0..4096, k 4096..4352, v 4352..4608)
    pub qkv_packed: DeviceBuf,   // [288, 128, 16, 16] f16
    pub q_norm_w: DeviceBuf,     // [256] f16
    pub k_norm_w: DeviceBuf,     // [256] f16
    pub o_proj_w: DeviceBuf,     // [2048, 2048] f16
    pub o_proj_packed: DeviceBuf,// [128, 128, 16, 16] f16
    pub idx_qk_w: DeviceBuf,     // [640, 2048] f16 (replicated)
    pub idx_qk_packed: DeviceBuf,// [40, 128, 16, 16] f16 (HMMA M8 packed)
    pub idx_q_norm_w: DeviceBuf, // [128] f16
    pub idx_k_norm_w: DeviceBuf, // [128] f16
    pub k_scale: f32,
    pub v_scale: f32,
}

pub struct MoeWeights {
    pub router_sh_gu_w: DeviceBuf, // [776, 2048] f16 (router 0..256, sh_g 256..512, sh_u 512..768, sh_r 768, pad 769..776)
    pub gate_codes: DeviceBuf,     // [256, 16, 64, 16, 16] u8
    pub gate_scales: DeviceBuf,    // [256, 16, 64, 16, 2] f16
    pub up_codes: DeviceBuf,       // [256, 16, 64, 16, 16] u8
    pub up_scales: DeviceBuf,      // [256, 16, 64, 16, 2] f16
    pub down_codes: DeviceBuf,     // [256, 128, 8, 16, 16] u8
    pub down_scales: DeviceBuf,    // [256, 128, 8, 16, 2] f16
    pub sh_down_packed: DeviceBuf, // [128, 8, 4, 16, 4] u32 (= [2048, 256] f16 coalesced)
    pub sh_down_w: DeviceBuf,      // [2048, 256] f16 (row-major for prefill HMMA GEMM)
}

pub struct PleWeights {
    pub key_proj_w: DeviceBuf,   // [8192, 2048] f16
    pub value_proj_w: DeviceBuf, // [2048, 2048] f16
    pub norm_key_w: DeviceBuf,   // [8192] f16
    pub norm_query_w: DeviceBuf, // [8192] f16
    pub norm_conv_w: DeviceBuf,  // [8192] f16
    pub conv1d_w: DeviceBuf,     // [8192, 4] f16
    pub multipliers: DeviceBuf,  // [3] i64
    pub vocab_sizes: DeviceBuf,  // [16] i64
    pub offsets: DeviceBuf,      // [16] i64
}

pub enum LayerAttn {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

pub struct LayerWeights {
    pub ple: Option<PleWeights>,
    pub attn_hc: HcWeights,
    pub attn: LayerAttn,
    pub mlp_hc: HcWeights,
    pub moe: MoeWeights,
}

pub struct RankWeights {
    pub rank: usize,
    pub vocab_start: usize,
    pub embed_w: DeviceBuf,   // [VOCAB_LOCAL, 2048] f16
    pub lm_head_w: DeviceBuf, // [VOCAB_LOCAL, 2048] f16
    pub layers: Vec<LayerWeights>,
    pub final_hc: HcWeights,
}

fn upload<T>(data: &[T]) -> Result<DeviceBuf, String> {
    let bytes = std::mem::size_of_val(data);
    let buf = DeviceBuf::alloc(bytes)?;
    buf.copy_from_host(data)?;
    Ok(buf)
}

fn slice_rows_f16(w: &[u16], cols: usize, r0: usize, r1: usize) -> Vec<u16> {
    w[r0 * cols..r1 * cols].to_vec()
}

fn slice_cols_f16(w: &[u16], rows: usize, cols: usize, c0: usize, c1: usize) -> Vec<u16> {
    let sub_c = c1 - c0;
    let mut out = Vec::with_capacity(rows * sub_c);
    for r in 0..rows {
        out.extend_from_slice(&w[r * cols + c0..r * cols + c1]);
    }
    out
}

fn pack_sh_down_coalesced(w: &[u16]) -> Vec<u32> {
    // w: [2048, 256] f16 -> [h_blk=128, k_slot=8, c=4, r=16, u4=4] u32
    let mut out = vec![0u32; 128 * 8 * 4 * 16 * 4];
    for h_blk in 0..128usize {
        for r in 0..16usize {
            let row = h_blk * 16 + r;
            let row_off = row * 256;
            for k_slot in 0..8usize {
                for c in 0..4usize {
                    for u in 0..4usize {
                        let col = (k_slot * 16 + c * 4 + u) * 2;
                        let lo = w[row_off + col] as u32;
                        let hi = w[row_off + col + 1] as u32;
                        out[((((h_blk * 8 + k_slot) * 4 + c) * 16 + r) * 4) + u] = lo | (hi << 16);
                    }
                }
            }
        }
    }
    out
}

fn load_hc(ckpt: &mut ShardedCheckpoint, prefix: &str, with_inj: bool) -> Result<HcWeights, String> {
    let (_, norm_w) = ckpt.load_f16(&format!("{prefix}.hc_norm.weight"))?;
    let (_, mut down_w) = ckpt.load_f16(&format!("{prefix}.input_mix_weight_down.weight"))?;
    let (_, up_w) = ckpt.load_f16(&format!("{prefix}.input_mix_weight_up.weight"))?;
    if with_inj {
        let (_, iw) = ckpt.load_f16(&format!("{prefix}.block_inject_weight.weight"))?;
        down_w.extend_from_slice(&iw);
    }
    Ok(HcWeights {
        norm_w: upload(&norm_w)?,
        down_inj_w: upload(&down_w)?,
        up_w: upload(&up_w)?,
        down_inj_packed: DeviceBuf::alloc(33 * 512 * 8 * 16 * 2)?,
        up_packed: DeviceBuf::alloc(128 * 4 * 16 * 16 * 16 * 2)?,
        has_inj: with_inj,
    })
}

pub fn load_qwen4_rank(
    model_dir: &str,
    rank: usize,
    ctx: &CudaContext,
) -> Result<RankWeights, String> {
    let t0 = Instant::now();
    ctx.bind()?;
    let mut ckpt = ShardedCheckpoint::open_dir(model_dir)?;
    ckpt.preload_files(&["nonexpert-00001.safetensors", "nonexpert-00002.safetensors", "qsa_kv_scales_e4m3.safetensors"])?;

    let vocab_start = rank * VOCAB_LOCAL;
    let (_, emb_full) = ckpt.load_f16("model.language_model.embed_tokens.weight")?;
    let embed_w = upload(&slice_rows_f16(&emb_full, H_DIM, vocab_start, vocab_start + VOCAB_LOCAL))?;
    drop(emb_full);

    let (_, lm_full) = ckpt.load_f16("lm_head.weight")?;
    let lm_head_w = upload(&slice_rows_f16(&lm_full, H_DIM, vocab_start, vocab_start + VOCAB_LOCAL))?;
    drop(lm_full);

    let final_hc = load_hc(&mut ckpt, "model.language_model.hyper_connection_mixer", false)?;

    let mut layers = Vec::with_capacity(NUM_LAYERS);
    for l in 0..NUM_LAYERS {
        let lp = format!("model.language_model.layers.{l}");
        let ple = if l == 1 {
            let pp = format!("{lp}.ple");
            let (_, kp) = ckpt.load_f16(&format!("{pp}.key_proj.weight"))?;
            let (_, vp) = ckpt.load_f16(&format!("{pp}.value_proj.weight"))?;
            let (_, nk) = ckpt.load_f16(&format!("{pp}.norm_key.weight"))?;
            let (_, nq) = ckpt.load_f16(&format!("{pp}.norm_query.weight"))?;
            let (_, nc) = ckpt.load_f16(&format!("{pp}.norm_conv.weight"))?;
            let (_, cw) = ckpt.load_f16(&format!("{pp}.conv1d.weight"))?;
            let (_, m_raw) = ckpt.get_tensor(&format!("{pp}.ple_embedding.layer_multipliers"))?;
            let mults: Vec<i64> = m_raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
            let (_, v_raw) = ckpt.get_tensor(&format!("{pp}.ple_embedding.ngram_heads_vocab_sizes"))?;
            let vs: Vec<i64> = v_raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
            let (_, o_raw) = ckpt.get_tensor(&format!("{pp}.ple_embedding.ngram_heads_offsets"))?;
            let os: Vec<i64> = o_raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
            Some(PleWeights {
                key_proj_w: upload(&kp)?,
                value_proj_w: upload(&vp)?,
                norm_key_w: upload(&nk)?,
                norm_query_w: upload(&nq)?,
                norm_conv_w: upload(&nc)?,
                conv1d_w: upload(&cw)?,
                multipliers: upload(&mults)?,
                vocab_sizes: upload(&vs)?,
                offsets: upload(&os)?,
            })
        } else {
            None
        };

        let attn_hc = load_hc(&mut ckpt, &format!("{lp}.attn_hyper_connection"), true)?;

        let is_qsa = (l + 1) % 4 == 0;
        let attn = if is_qsa {
            let ap = format!("{lp}.self_attn");
            let (_, q_full) = ckpt.load_f16(&format!("{ap}.q_proj.weight"))?;
            let (_, k_full) = ckpt.load_f16(&format!("{ap}.k_proj.weight"))?;
            let (_, v_full) = ckpt.load_f16(&format!("{ap}.v_proj.weight"))?;
            let (_, qnw) = ckpt.load_f16(&format!("{ap}.q_norm.weight"))?;
            let (_, knw) = ckpt.load_f16(&format!("{ap}.k_norm.weight"))?;
            let (_, o_full) = ckpt.load_f16(&format!("{ap}.o_proj.weight"))?;
            let (_, iqk) = ckpt.load_f16(&format!("{ap}.indexer.index_qk_proj.weight"))?;
            let (_, iqnw) = ckpt.load_f16(&format!("{ap}.indexer.q_layernorm.weight"))?;
            let (_, iknw) = ckpt.load_f16(&format!("{ap}.indexer.k_layernorm.weight"))?;
            let (_, ks) = ckpt.load_f32(&format!("{ap}.k_scale"))?;
            let (_, vs) = ckpt.load_f32(&format!("{ap}.v_scale"))?;

            let mut qkv_loc = Vec::with_capacity(4608 * H_DIM);
            qkv_loc.extend_from_slice(&q_full[rank * 4096 * H_DIM..(rank + 1) * 4096 * H_DIM]);
            qkv_loc.extend_from_slice(&k_full[rank * 256 * H_DIM..(rank + 1) * 256 * H_DIM]);
            qkv_loc.extend_from_slice(&v_full[rank * 256 * H_DIM..(rank + 1) * 256 * H_DIM]);
            LayerAttn::Qsa(QsaWeights {
                qkv_w: upload(&qkv_loc)?,
                qkv_packed: DeviceBuf::alloc(4608 * H_DIM * 2)?,
                q_norm_w: upload(&qnw)?,
                k_norm_w: upload(&knw)?,
                o_proj_w: upload(&slice_cols_f16(&o_full, H_DIM, 4096, rank * 2048, (rank + 1) * 2048))?,
                o_proj_packed: DeviceBuf::alloc(H_DIM * H_DIM * 2)?,
                idx_qk_w: upload(&iqk)?,
                idx_qk_packed: DeviceBuf::alloc(640 * H_DIM * 2)?,
                idx_q_norm_w: upload(&iqnw)?,
                idx_k_norm_w: upload(&iknw)?,
                k_scale: ks[0],
                v_scale: vs[0],
            })
        } else {
            let ap = format!("{lp}.linear_attn");
            let (_, qkv_full) = ckpt.load_f16(&format!("{ap}.in_proj_qkv.weight"))?; // [8192, 2048]
            let (_, z_full) = ckpt.load_f16(&format!("{ap}.in_proj_z.weight"))?;     // [4096, 2048]
            let (_, a_full) = ckpt.load_f16(&format!("{ap}.in_proj_a.weight"))?;     // [32, 2048]
            let (_, b_full) = ckpt.load_f16(&format!("{ap}.in_proj_b.weight"))?;     // [32, 2048]
            let (_, cw_full) = ckpt.load_f16(&format!("{ap}.conv1d.weight"))?;       // [8192, 1, 4]
            let (_, al_full) = ckpt.load_f32(&format!("{ap}.A_log"))?;               // [32]
            let (_, dt_full) = ckpt.load_f32(&format!("{ap}.dt_bias"))?;             // [32]
            let (_, nw) = ckpt.load_f16(&format!("{ap}.norm.weight"))?;              // [128]
            let (_, o_full) = ckpt.load_f16(&format!("{ap}.out_proj.weight"))?;      // [2048, 4096]

            // Shard qkv (q: 0..2048, k: 2048..4096, v: 4096..8192)
            let mut qkv_loc = Vec::with_capacity(GDN_QKV_LOCAL * H_DIM);
            qkv_loc.extend_from_slice(&qkv_full[rank * 1024 * H_DIM..(rank + 1) * 1024 * H_DIM]);
            qkv_loc.extend_from_slice(&qkv_full[(2048 + rank * 1024) * H_DIM..(2048 + (rank + 1) * 1024) * H_DIM]);
            qkv_loc.extend_from_slice(&qkv_full[(4096 + rank * 2048) * H_DIM..(4096 + (rank + 1) * 2048) * H_DIM]);

            let mut cw_loc = Vec::with_capacity(GDN_QKV_LOCAL * 4);
            cw_loc.extend_from_slice(&cw_full[rank * 1024 * 4..(rank + 1) * 1024 * 4]);
            cw_loc.extend_from_slice(&cw_full[(2048 + rank * 1024) * 4..(2048 + (rank + 1) * 1024) * 4]);
            cw_loc.extend_from_slice(&cw_full[(4096 + rank * 2048) * 4..(4096 + (rank + 1) * 2048) * 4]);

            let mut qkvzab_loc = Vec::with_capacity(6176 * H_DIM);
            qkvzab_loc.extend_from_slice(&qkv_loc);
            qkvzab_loc.extend_from_slice(&z_full[rank * 2048 * H_DIM..(rank + 1) * 2048 * H_DIM]);
            qkvzab_loc.extend_from_slice(&a_full[rank * 16 * H_DIM..(rank + 1) * 16 * H_DIM]);
            qkvzab_loc.extend_from_slice(&b_full[rank * 16 * H_DIM..(rank + 1) * 16 * H_DIM]);
            LayerAttn::Gdn(GdnWeights {
                in_qkvzab_w: upload(&qkvzab_loc)?,
                in_qkvzab_packed: DeviceBuf::alloc(6176 * H_DIM * 2)?,
                conv1d_w: upload(&cw_loc)?,
                a_log: upload(&al_full[rank * 16..(rank + 1) * 16])?,
                dt_bias: upload(&dt_full[rank * 16..(rank + 1) * 16])?,
                norm_w: upload(&nw)?,
                out_proj_w: upload(&slice_cols_f16(&o_full, H_DIM, 4096, rank * 2048, (rank + 1) * 2048))?,
                out_proj_packed: DeviceBuf::alloc(H_DIM * H_DIM * 2)?,
            })
        };

        let mlp_hc = load_hc(&mut ckpt, &format!("{lp}.mlp_hyper_connection"), true)?;

        // Load router + shared expert
        let mp = format!("{lp}.mlp");
        let (_, router_w) = ckpt.load_f16(&format!("{mp}.gate.weight"))?;
        let (_, sh_g_full) = ckpt.load_f16(&format!("{mp}.shared_expert.gate_proj.weight"))?;
        let (_, sh_u_full) = ckpt.load_f16(&format!("{mp}.shared_expert.up_proj.weight"))?;
        let (_, sh_d_full) = ckpt.load_f16(&format!("{mp}.shared_expert.down_proj.weight"))?;
        let (_, sh_r_w) = ckpt.load_f16(&format!("{mp}.shared_expert_gate.weight"))?;

        // Load & pack all 256 NVFP4 experts for this layer in parallel!
        let exp_file = format!("experts-L{l:02}.safetensors");
        let sf = catrt_loader::SafetensorFile::open(Path::new(model_dir).join(&exp_file))?;
        let r0 = rank * I_LOCAL;
        let packed: Vec<_> = (0..NUM_EXPERTS)
            .into_par_iter()
            .map(|e| -> Result<_, String> {
                let ep = format!("{mp}.experts.{e}");
                let (_, gc_all) = sf.bytes(&format!("{ep}.gate_proj.weight"))?;
                let (_, gs_all) = sf.bytes(&format!("{ep}.gate_proj.weight_scale"))?;
                let (_, g2_all) = sf.bytes(&format!("{ep}.gate_proj.weight_scale_2"))?;
                let g2 = f32::from_le_bytes(g2_all.try_into().map_err(|_| format!("{ep}.gate_proj.weight_scale_2 bad len"))?);
                let gc_s = &gc_all[r0 * (H_DIM / 2)..(r0 + I_LOCAL) * (H_DIM / 2)];
                let gs_s = &gs_all[r0 * (H_DIM / 16)..(r0 + I_LOCAL) * (H_DIM / 16)];
                let (pgc, pgs) = pack_nvfp4_qpn2_expert(gc_s, gs_s, g2, I_LOCAL, H_DIM);

                let (_, uc_all) = sf.bytes(&format!("{ep}.up_proj.weight"))?;
                let (_, us_all) = sf.bytes(&format!("{ep}.up_proj.weight_scale"))?;
                let (_, u2_all) = sf.bytes(&format!("{ep}.up_proj.weight_scale_2"))?;
                let u2 = f32::from_le_bytes(u2_all.try_into().map_err(|_| format!("{ep}.up_proj.weight_scale_2 bad len"))?);
                let uc_s = &uc_all[r0 * (H_DIM / 2)..(r0 + I_LOCAL) * (H_DIM / 2)];
                let us_s = &us_all[r0 * (H_DIM / 16)..(r0 + I_LOCAL) * (H_DIM / 16)];
                let (puc, pus) = pack_nvfp4_qpn2_expert(uc_s, us_s, u2, I_LOCAL, H_DIM);

                let (_, dc_all) = sf.bytes(&format!("{ep}.down_proj.weight"))?;
                let (_, ds_all) = sf.bytes(&format!("{ep}.down_proj.weight_scale"))?;
                let (_, d2_all) = sf.bytes(&format!("{ep}.down_proj.weight_scale_2"))?;
                let d2 = f32::from_le_bytes(d2_all.try_into().map_err(|_| format!("{ep}.down_proj.weight_scale_2 bad len"))?);
                // Slice columns r0..r0+256 of down_proj [2048, 512]
                let mut dc_s = Vec::with_capacity(H_DIM * (I_LOCAL / 2));
                let mut ds_s = Vec::with_capacity(H_DIM * (I_LOCAL / 16));
                let cb0 = r0 / 2;
                let sb0 = r0 / 16;
                for row in 0..H_DIM {
                    dc_s.extend_from_slice(&dc_all[row * 256 + cb0..row * 256 + cb0 + I_LOCAL / 2]);
                    ds_s.extend_from_slice(&ds_all[row * 32 + sb0..row * 32 + sb0 + I_LOCAL / 16]);
                }
                let (pdc, pds) = pack_nvfp4_qpn2_expert(&dc_s, &ds_s, d2, H_DIM, I_LOCAL);
                Ok((pgc, pgs, puc, pus, pdc, pds))
            })
            .collect::<Result<Vec<_>, String>>()?;

        let mut g_codes = Vec::with_capacity(NUM_EXPERTS * I_LOCAL * (H_DIM / 2));
        let mut g_scales = Vec::with_capacity(NUM_EXPERTS * I_LOCAL * (H_DIM / 16));
        let mut u_codes = Vec::with_capacity(NUM_EXPERTS * I_LOCAL * (H_DIM / 2));
        let mut u_scales = Vec::with_capacity(NUM_EXPERTS * I_LOCAL * (H_DIM / 16));
        let mut d_codes = Vec::with_capacity(NUM_EXPERTS * H_DIM * (I_LOCAL / 2));
        let mut d_scales = Vec::with_capacity(NUM_EXPERTS * H_DIM * (I_LOCAL / 16));
        for (pgc, pgs, puc, pus, pdc, pds) in packed {
            g_codes.extend_from_slice(&pgc);
            g_scales.extend_from_slice(&pgs);
            u_codes.extend_from_slice(&puc);
            u_scales.extend_from_slice(&pus);
            d_codes.extend_from_slice(&pdc);
            d_scales.extend_from_slice(&pds);
        }

        let mut router_sh_gu = Vec::with_capacity(776 * H_DIM);
        router_sh_gu.extend_from_slice(&router_w);
        router_sh_gu.extend_from_slice(&sh_g_full[r0 * H_DIM..(r0 + I_LOCAL) * H_DIM]);
        router_sh_gu.extend_from_slice(&sh_u_full[r0 * H_DIM..(r0 + I_LOCAL) * H_DIM]);
        router_sh_gu.extend_from_slice(&sh_r_w);
        router_sh_gu.resize(776 * H_DIM, 0u16);
        let sh_d_loc = slice_cols_f16(&sh_d_full, H_DIM, 512, r0, r0 + I_LOCAL);
        let sh_d_packed = pack_sh_down_coalesced(&sh_d_loc);
        let moe = MoeWeights {
            router_sh_gu_w: upload(&router_sh_gu)?,
            gate_codes: upload(&g_codes)?,
            gate_scales: upload(&g_scales)?,
            up_codes: upload(&u_codes)?,
            up_scales: upload(&u_scales)?,
            down_codes: upload(&d_codes)?,
            down_scales: upload(&d_scales)?,
            sh_down_packed: upload(&sh_d_packed)?,
            sh_down_w: upload(&sh_d_loc)?,
        };

        layers.push(LayerWeights { ple, attn_hc, attn, mlp_hc, moe });
        if (l + 1) % 10 == 0 {
            eprintln!("[rank {rank}] loaded {}/{NUM_LAYERS} layers in {:.2}s", l + 1, t0.elapsed().as_secs_f32());
        }
    }

    let (free, total) = ctx.mem_info()?;
    eprintln!(
        "[rank {rank}] Qwen4-35B-A3B loaded in {:.2}s | VRAM free={:.2}/{:.2} GiB",
        t0.elapsed().as_secs_f32(),
        free as f64 / (1024.0 * 1024.0 * 1024.0),
        total as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    Ok(RankWeights { rank, vocab_start, embed_w, lm_head_w, layers, final_hc })
}

/// Load all 128 PLE BF16 shards into ONE contiguous pinned UVA host buffer (~38.15 GiB).
pub fn load_ple_uva_table(model_dir: &str) -> Result<PinnedBuf<u16>, String> {
    let t0 = Instant::now();
    let num_shards = 128usize;
    let rows_per_shard = 1_250_028usize;
    let dim = 128usize;
    let total_elems = num_shards * rows_per_shard * dim;
    eprintln!("[PLE] allocating {:.2} GiB pinned UVA host RAM...", (total_elems * 2) as f64 / (1024.0*1024.0*1024.0));
    let buf = PinnedBuf::<u16>::alloc(total_elems)?;

    let mut ckpt = ShardedCheckpoint::open_dir(model_dir)?;
    let shard_files: Vec<String> = (1..=11).map(|i| format!("ple-bf16-{i:05}.safetensors")).collect();
    let refs: Vec<&str> = shard_files.iter().map(|s| s.as_str()).collect();
    ckpt.preload_files(&refs)?;

    let dst_base = buf.host_ptr as usize;
    let shard_elems = rows_per_shard * dim;
    for s in 0..num_shards {
        let key = format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight");
        let (meta, raw) = ckpt.get_tensor(&key)?;
        let copy_bytes = raw.len().min(shard_elems * 2);
        let dst = (dst_base + s * shard_elems * 2) as *mut u8;
        unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), dst, copy_bytes); }
        let _ = meta;
    }
    let _ = bf16_to_f16(0);
    eprintln!("[PLE] loaded 128 BF16 shards into pinned UVA in {:.2}s", t0.elapsed().as_secs_f32());
    Ok(buf)
}
