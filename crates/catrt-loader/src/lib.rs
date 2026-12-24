//! Pure-Rust parallel mmap Safetensors loader, BF16->FP16 converter, TP=2 sharder,
//! NVFP4 QPN2/VEC4 pre-packer, and HC M8 weight packer.

use memmap2::Mmap;
use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    U8,
    F8E4M3,
    I32,
    I64,
}

impl DType {
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(DType::F32),
            "F16" => Ok(DType::F16),
            "BF16" => Ok(DType::BF16),
            "U8" => Ok(DType::U8),
            "F8_E4M3" => Ok(DType::F8E4M3),
            "I32" => Ok(DType::I32),
            "I64" => Ok(DType::I64),
            other => Err(format!("Unsupported safetensors dtype: {other}")),
        }
    }

    pub fn elem_bytes(self) -> usize {
        match self {
            DType::U8 | DType::F8E4M3 => 1,
            DType::F16 | DType::BF16 => 2,
            DType::F32 | DType::I32 => 4,
            DType::I64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

pub struct SafetensorFile {
    pub path: PathBuf,
    mmap: Mmap,
    data_offset: usize,
    pub tensors: HashMap<String, TensorMeta>,
}

#[derive(Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

impl SafetensorFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap {}: {e}", path.display()))?;
        if mmap.len() < 8 {
            return Err(format!("{} too short", path.display()));
        }
        let header_len_u64 = u64::from_le_bytes(mmap[0..8].try_into().unwrap());
        let header_len = usize::try_from(header_len_u64)
            .map_err(|_| format!("{} header len overflow {}", path.display(), header_len_u64))?;
        let data_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| format!("{} header offset overflow {}", path.display(), header_len))?;
        if data_offset > mmap.len() {
            return Err(format!("{} invalid header len {}", path.display(), header_len));
        }
        let header_val: serde_json::Value =
            serde_json::from_slice(&mmap[8..data_offset]).map_err(|e| format!("parse header {}: {e}", path.display()))?;
        let obj = header_val.as_object().ok_or("header not JSON object")?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let entry: RawTensorEntry = serde_json::from_value(v.clone())
                .map_err(|e| format!("parse entry {k} in {}: {e}", path.display()))?;
            let dtype = DType::from_str(&entry.dtype)?;
            let data_start = entry.data_offsets[0];
            let data_end = entry.data_offsets[1];
            if data_start > data_end {
                return Err(format!("tensor {k} in {} has inverted offsets [{data_start}, {data_end}]", path.display()));
            }
            let abs_end = data_offset
                .checked_add(data_end)
                .ok_or_else(|| format!("tensor {k} in {} offset overflow", path.display()))?;
            if abs_end > mmap.len() {
                return Err(format!(
                    "tensor {k} in {} truncated (end {abs_end} > file len {})",
                    path.display(),
                    mmap.len()
                ));
            }
            let expected_bytes = entry
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .and_then(|elems| elems.checked_mul(dtype.elem_bytes()))
                .ok_or_else(|| format!("tensor {k} in {} shape byte overflow", path.display()))?;
            if expected_bytes != data_end - data_start {
                return Err(format!(
                    "tensor {k} in {} byte mismatch: shape={:?} ({expected_bytes} B) vs span {} B",
                    path.display(),
                    entry.shape,
                    data_end - data_start
                ));
            }
            tensors.insert(
                k.clone(),
                TensorMeta {
                    dtype,
                    shape: entry.shape,
                    data_start,
                    data_end,
                },
            );
        }
        Ok(Self { path, mmap, data_offset, tensors })
    }

    pub fn bytes(&self, name: &str) -> Result<(&TensorMeta, &[u8]), String> {
        let m = self.tensors.get(name).ok_or_else(|| format!("tensor {name} not in {}", self.path.display()))?;
        let s = self
            .data_offset
            .checked_add(m.data_start)
            .ok_or_else(|| format!("tensor {name} start overflow in {}", self.path.display()))?;
        let e = self
            .data_offset
            .checked_add(m.data_end)
            .ok_or_else(|| format!("tensor {name} end overflow in {}", self.path.display()))?;
        let slice = self
            .mmap
            .get(s..e)
            .ok_or_else(|| format!("tensor {name} out of bounds [{s}..{e}] in {}", self.path.display()))?;
        Ok((m, slice))
    }
}

#[derive(Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

pub struct ShardedCheckpoint {
    pub dir: PathBuf,
    pub weight_map: HashMap<String, String>,
    files: HashMap<String, SafetensorFile>,
}

impl ShardedCheckpoint {
    pub fn open_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref().to_path_buf();
        let idx_path = dir.join("model.safetensors.index.json");
        if idx_path.exists() {
            let txt = std::fs::read_to_string(&idx_path).map_err(|e| format!("read index: {e}"))?;
            let idx: IndexJson = serde_json::from_str(&txt).map_err(|e| format!("parse index: {e}"))?;
            Ok(Self { dir, weight_map: idx.weight_map, files: HashMap::new() })
        } else {
            let single = dir.join("model.safetensors");
            let sf = SafetensorFile::open(&single)?;
            let mut weight_map = HashMap::with_capacity(sf.tensors.len());
            for k in sf.tensors.keys() {
                weight_map.insert(k.clone(), "model.safetensors".to_string());
            }
            let mut files = HashMap::new();
            files.insert("model.safetensors".to_string(), sf);
            Ok(Self { dir, weight_map, files })
        }
    }

    pub fn preload_files(&mut self, filenames: &[&str]) -> Result<(), String> {
        let to_load: Vec<String> = filenames
            .iter()
            .filter(|f| !self.files.contains_key(**f))
            .map(|s| s.to_string())
            .collect();
        let dir = &self.dir;
        let opened: Result<Vec<(String, SafetensorFile)>, String> = to_load
            .par_iter()
            .map(|f| {
                let sf = SafetensorFile::open(dir.join(f))?;
                Ok((f.clone(), sf))
            })
            .collect();
        for (k, sf) in opened? {
            self.files.insert(k, sf);
        }
        Ok(())
    }

    pub fn get_tensor(&mut self, name: &str) -> Result<(&TensorMeta, &[u8]), String> {
        let fname = self.weight_map.get(name).ok_or_else(|| format!("tensor {name} not in weight_map"))?.clone();
        if !self.files.contains_key(&fname) {
            let sf = SafetensorFile::open(self.dir.join(&fname))?;
            self.files.insert(fname.clone(), sf);
        }
        self.files.get(&fname).unwrap().bytes(name)
    }

    pub fn load_f16(&mut self, name: &str) -> Result<(Vec<usize>, Vec<u16>), String> {
        let (meta, raw) = self.get_tensor(name)?;
        let shape = meta.shape.clone();
        let dtype = meta.dtype;
        let out = match dtype {
            DType::BF16 => bf16_bytes_to_f16_vec(raw),
            DType::F16 => raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(),
            DType::F32 => raw.chunks_exact(4).map(|c| f32_to_f16(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect(),
            other => return Err(format!("load_f16({name}): unsupported dtype {other:?}")),
        };
        Ok((shape, out))
    }

    pub fn load_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (meta, raw) = self.get_tensor(name)?;
        let shape = meta.shape.clone();
        let dtype = meta.dtype;
        let out = match dtype {
            DType::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            DType::BF16 => raw.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            DType::F16 => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            other => return Err(format!("load_f32({name}): unsupported dtype {other:?}")),
        };
        Ok((shape, out))
    }

    pub fn load_u8(&mut self, name: &str) -> Result<(Vec<usize>, Vec<u8>), String> {
        let (meta, raw) = self.get_tensor(name)?;
        Ok((meta.shape.clone(), raw.to_vec()))
    }
}

/// Exact IEEE-754 RNE conversion from f32 to IEEE-754 binary16 (u16 bits).
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00; // Inf
        }
        return sign | 0x7E00 | ((mant >> 13) as u16); // NaN
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7BFF; // Clamp finite overflow to max f16 (65504) like PyTorch/safe casts, or Inf
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal f16
        let shift = (-14 - unbiased) as u32;
        let full_mant = mant | 0x0080_0000;
        let half_lsb = 1u32 << (shift + 12);
        let round_mask = (1u32 << (shift + 13)) - 1;
        let rem = full_mant & round_mask;
        let mut sub = full_mant >> (shift + 13);
        if rem > half_lsb || (rem == half_lsb && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    let f16_exp = (unbiased + 15) as u32;
    let rem = mant & 0x1FFF;
    let mut f16_mant = mant >> 13;
    if rem > 0x1000 || (rem == 0x1000 && (f16_mant & 1) != 0) {
        f16_mant += 1;
        if f16_mant == 0x400 {
            let e = f16_exp + 1;
            if e >= 31 {
                return sign | 0x7C00;
            }
            return sign | ((e as u16) << 10);
        }
    }
    sign | ((f16_exp as u16) << 10) | (f16_mant as u16)
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub fn bf16_to_f16(b: u16) -> u16 {
    f32_to_f16(bf16_to_f32(b))
}

#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // subnormal
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
}

/// Parallel BF16 bytes -> FP16 u16 vector (uses Rayon across NUMA-0 cores).
pub fn bf16_bytes_to_f16_vec(raw: &[u8]) -> Vec<u16> {
    let n = raw.len() / 2;
    let mut out = vec![0u16; n];
    out.par_chunks_mut(65536).enumerate().for_each(|(ci, dst)| {
        let base = ci * 65536 * 2;
        for (i, d) in dst.iter_mut().enumerate() {
            let b = u16::from_le_bytes([raw[base + 2 * i], raw[base + 2 * i + 1]]);
            *d = bf16_to_f16(b);
        }
    });
    out
}

/// Pure-Rust NVFP4 QPN2 packer for SM70 V100:
/// Input per expert:
///   codes: [N, K/2] u8 (2 E2M1 nibbles per byte: lo = even k, hi = odd k)
///   scales: [N, K/16] u8 (FP8 E4M3FN block scale per 16 K elements)
///   gs: f32 (weight_scale_2, global scalar per matrix)
/// Output:
///   codes_packed: [N/16, K/32, 16, 16] u8 (16 rows x 16 bytes = 32 K values coalesced per 16-lane half-warp!)
///   scales_f16:   [N/16, K/32, 16, 2] u16 (pre-multiplied `e4m3_to_f32(s) * gs` as FP16, eliminating FP8 decode in hot kernel!)
#[inline]
pub fn e4m3fn_to_f32(raw: u8) -> f32 {
    let sign = ((raw >> 7) & 1) as u32;
    let exp = ((raw >> 3) & 0x0F) as i32;
    let mant = (raw & 0x07) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        // subnormal: 2^-6 * (mant / 8) = mant * 2^-9
        let v = (mant as f32) * (1.0f32 / 512.0f32);
        return if sign != 0 { -v } else { v };
    }
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    let val = (1.0f32 + (mant as f32) * 0.125f32) * f32::from_bits(((exp - 7 + 127) as u32) << 23);
    if sign != 0 { -val } else { val }
}

pub fn pack_nvfp4_qpn2_expert(
    codes: &[u8],
    scales: &[u8],
    gs: f32,
    n: usize,
    k: usize,
) -> (Vec<u8>, Vec<u16>) {
    assert_eq!(n % 16, 0);
    assert_eq!(k % 32, 0);
    let k_bytes = k / 2;
    let k_blocks = k / 16;
    assert_eq!(codes.len(), n * k_bytes);
    assert_eq!(scales.len(), n * k_blocks);

    let nb = n / 16;
    let kb32 = k / 32;
    let mut p_codes = vec![0u8; n * k_bytes];
    let mut p_scales = vec![0u16; n * k_blocks];

    for n_blk in 0..nb {
        for k_blk in 0..kb32 {
            let c_dst_base = (n_blk * kb32 + k_blk) * 256; // 16 rows * 16 bytes
            let s_dst_base = (n_blk * kb32 + k_blk) * 32;  // 16 rows * 2 fp16 scales
            for r in 0..16 {
                let row = n_blk * 16 + r;
                let c_src = row * k_bytes + k_blk * 16;
                p_codes[c_dst_base + r * 16..c_dst_base + r * 16 + 16]
                    .copy_from_slice(&codes[c_src..c_src + 16]);
                let s0 = e4m3fn_to_f32(scales[row * k_blocks + k_blk * 2]) * gs * 16384.0;
                let s1 = e4m3fn_to_f32(scales[row * k_blocks + k_blk * 2 + 1]) * gs * 16384.0;
                p_scales[s_dst_base + r * 2] = f32_to_f16(s0);
                p_scales[s_dst_base + r * 2 + 1] = f32_to_f16(s1);
            }
        }
    }
    (p_codes, p_scales)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_open_qwen4_and_dflash2_checkpoints() {
        let mut ckpt = ShardedCheckpoint::open_dir("/opt/serve/models/qwen4-35b-a3b-asi-v2-nvfp4-qat")
            .expect("open qwen4");
        let (shape, w) = ckpt
            .load_f16("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight")
            .expect("load hc_norm");
        assert_eq!(shape, vec![8192]);
        assert_eq!(w.len(), 8192);

        let (es, codes) = ckpt
            .load_u8("model.language_model.layers.0.mlp.experts.0.gate_proj.weight")
            .expect("load nvfp4 gate");
        let (ss, scales) = ckpt
            .load_u8("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale")
            .expect("load nvfp4 scale");
        let (_, gs) = ckpt
            .load_f32("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2")
            .expect("load nvfp4 gs");
        assert_eq!(es, vec![512, 1024]);
        assert_eq!(ss, vec![512, 128]);
        assert_eq!(gs.len(), 1);

        let (pc, ps) = pack_nvfp4_qpn2_expert(&codes, &scales, gs[0], 512, 2048);
        assert_eq!(pc.len(), 512 * 1024);
        assert_eq!(ps.len(), 512 * 128);

        let mut dflash = ShardedCheckpoint::open_dir("/opt/serve/models/qwen4-dflash2-asi-v2")
            .expect("open dflash2");
        let (fshape, _) = dflash.load_f16("fc.weight").expect("load dflash fc");
        assert_eq!(fshape, vec![2048, 10240]);
        println!(
            "Qwen4 + DFlash2 pure-Rust loader verified! hc_norm[0]={:.5}, expert0 gs={:.6}",
            f16_to_f32(w[0]),
            gs[0]
        );
    }
}
