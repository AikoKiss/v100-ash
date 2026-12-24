//! Block + Partial-Tail Prefix Cache & GPU Hybrid State Pool for Qwen4-35B-A3B.
//!
//! Because Qwen4 is a hybrid GDN + PLE + QSA architecture, caching a prefix requires:
//! - Refcounted physical FP8 KV blocks (`4096` tokens/block, plus optional COW partial tail block)
//! - Exact GPU snapshots of GDN conv/SSM states, PLE conv ring, and QSA raw K ring per cached prefix
//!
//! Zero CPU round-trips for state save/restore: all copies use `cuMemcpyDtoDAsync_v2`!

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use catrt_cuda::{CUdeviceptr, CudaContext, CudaStream, DeviceBuf};
use crate::engine::RankScratch;
use crate::kernels::Sm70Kernels;
use crate::weights::{GDN_D, GDN_HV_LOCAL, GDN_QKV_LOCAL, HC_DIM, QSA_BLOCK_SIZE, QSA_D};

const PLE_SLOT_BYTES: usize = HC_DIM * 9 * 2; // 147,456 B
const GDN_CONV_SLOT_BYTES: usize = GDN_QKV_LOCAL * 3 * 2; // 24,576 B
const GDN_SSM_SLOT_BYTES: usize = GDN_HV_LOCAL * GDN_D * GDN_D * 4; // 1,048,576 B
const QSA_RAWK_SLOT_BYTES: usize = 4 * 128 * 2; // 1,024 B
pub const DFLASH_KV_SLOT_BYTES: usize = 5 * 2 * 2048 * 128 * 2; // 5,242,880 B

/// Per-rank GPU pool of hybrid recurrent/conv state snapshots.
/// For `max_slots = 32`: ~1.0 GiB per GPU (`32 * (30 * 1.024 MB + 0.147 MB)`).
pub struct RankStatePool {
    pub max_slots: usize,
    pub ple_conv_pool: DeviceBuf,       // [max_slots, 8192, 9] f16
    pub gdn_conv_pool: Vec<DeviceBuf>,  // 30 x [max_slots, 4096, 3] f16
    pub gdn_ssm_pool: Vec<DeviceBuf>,   // 30 x [max_slots, 16, 128, 128] f32
    pub qsa_raw_k_pool: Vec<DeviceBuf>, // 10 x [max_slots, 4, 128] f16
    pub gdn_conv_pool_ptrs: DeviceBuf,  // [30] u64
    pub gdn_ssm_pool_ptrs: DeviceBuf,   // [30] u64
    pub qsa_rawk_pool_ptrs: DeviceBuf,  // [10] u64
    pub dflash_kv_pool: Option<DeviceBuf>, // [max_slots, 5, 2, 2048, 128] f16
}

impl RankStatePool {
    pub fn alloc(ctx: &CudaContext, stream: &CudaStream, max_slots: usize, with_dflash: bool) -> Result<Self, String> {
        ctx.bind()?;
        let ple_conv_pool = DeviceBuf::alloc_zeroed(max_slots * PLE_SLOT_BYTES, stream)?;
        let mut gdn_conv_pool = Vec::with_capacity(30);
        let mut gdn_ssm_pool = Vec::with_capacity(30);
        for _ in 0..30 {
            gdn_conv_pool.push(DeviceBuf::alloc_zeroed(max_slots * GDN_CONV_SLOT_BYTES, stream)?);
            gdn_ssm_pool.push(DeviceBuf::alloc_zeroed(max_slots * GDN_SSM_SLOT_BYTES, stream)?);
        }
        let mut qsa_raw_k_pool = Vec::with_capacity(10);
        for _ in 0..10 {
            qsa_raw_k_pool.push(DeviceBuf::alloc_zeroed(max_slots * QSA_RAWK_SLOT_BYTES, stream)?);
        }
        let gdn_conv_pool_ptrs = {
            let v: Vec<u64> = gdn_conv_pool.iter().map(|b| b.ptr).collect();
            let buf = DeviceBuf::alloc(30 * 8)?;
            buf.copy_from_host(&v)?;
            buf
        };
        let gdn_ssm_pool_ptrs = {
            let v: Vec<u64> = gdn_ssm_pool.iter().map(|b| b.ptr).collect();
            let buf = DeviceBuf::alloc(30 * 8)?;
            buf.copy_from_host(&v)?;
            buf
        };
        let qsa_rawk_pool_ptrs = {
            let v: Vec<u64> = qsa_raw_k_pool.iter().map(|b| b.ptr).collect();
            let buf = DeviceBuf::alloc(10 * 8)?;
            buf.copy_from_host(&v)?;
            buf
        };
        let dflash_kv_pool = if with_dflash {
            Some(DeviceBuf::alloc_zeroed(max_slots * DFLASH_KV_SLOT_BYTES, stream)?)
        } else {
            None
        };
        Ok(Self {
            max_slots,
            ple_conv_pool,
            gdn_conv_pool,
            gdn_ssm_pool,
            qsa_raw_k_pool,
            gdn_conv_pool_ptrs,
            gdn_ssm_pool_ptrs,
            qsa_rawk_pool_ptrs,
            dflash_kv_pool,
        })
    }

    pub fn save_slot_to_pool(
        &self,
        kernels: &Sm70Kernels,
        sc: &RankScratch,
        seq_slot: usize,
        pool_idx: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(pool_idx < self.max_slots);
        let mut ssm_sc = sc.gdn_ssm_dst_ptrs.ptr;
        let mut ssm_pl = self.gdn_ssm_pool_ptrs.ptr;
        let mut cnv_sc = sc.gdn_conv_dst_ptrs.ptr;
        let mut cnv_pl = self.gdn_conv_pool_ptrs.ptr;
        let mut rwk_sc = sc.qsa_rawk_dst_ptrs.ptr;
        let mut rwk_pl = self.qsa_rawk_pool_ptrs.ptr;
        let mut ple_sc = sc.ple_conv_state.ptr;
        let mut ple_pl = self.ple_conv_pool.ptr;
        let mut s_slot = seq_slot as i32;
        let mut p_idx = pool_idx as i32;
        let mut mode = 0i32;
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
        unsafe { kernels.prefix_state_copy_kernel.launch((528, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    pub fn save_dflash_kv(&self, pool_idx: usize, kv_src: CUdeviceptr, stream: &CudaStream) -> Result<(), String> {
        if let Some(pool) = &self.dflash_kv_pool {
            assert!(pool_idx < self.max_slots);
            DeviceBuf::copy_dtod_async(
                pool.ptr + (pool_idx * DFLASH_KV_SLOT_BYTES) as u64,
                kv_src,
                DFLASH_KV_SLOT_BYTES,
                stream,
            )?;
        }
        Ok(())
    }

    pub fn restore_dflash_kv(&self, pool_idx: usize, kv_dst: CUdeviceptr, stream: &CudaStream) -> Result<(), String> {
        if let Some(pool) = &self.dflash_kv_pool {
            assert!(pool_idx < self.max_slots);
            DeviceBuf::copy_dtod_async(
                kv_dst,
                pool.ptr + (pool_idx * DFLASH_KV_SLOT_BYTES) as u64,
                DFLASH_KV_SLOT_BYTES,
                stream,
            )?;
        }
        Ok(())
    }

    pub fn restore_pool_to_slot(
        &self,
        kernels: &Sm70Kernels,
        sc: &RankScratch,
        pool_idx: usize,
        seq_slot: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        assert!(pool_idx < self.max_slots);
        let mut ssm_sc = sc.gdn_ssm_dst_ptrs.ptr;
        let mut ssm_pl = self.gdn_ssm_pool_ptrs.ptr;
        let mut cnv_sc = sc.gdn_conv_dst_ptrs.ptr;
        let mut cnv_pl = self.gdn_conv_pool_ptrs.ptr;
        let mut rwk_sc = sc.qsa_rawk_dst_ptrs.ptr;
        let mut rwk_pl = self.qsa_rawk_pool_ptrs.ptr;
        let mut ple_sc = sc.ple_conv_state.ptr;
        let mut ple_pl = self.ple_conv_pool.ptr;
        let mut s_slot = seq_slot as i32;
        let mut p_idx = pool_idx as i32;
        let mut mode = 1i32;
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
        unsafe { kernels.prefix_state_copy_kernel.launch((528, 1, 1), (256, 1, 1), 0, stream, &mut params) }
    }

    /// Copy the populated prefix `[0..tail_len)` of a partial FP8 KV block (and its compressed K groups)
    /// from `src_blk` to `dst_blk` across all 10 QSA layers (COW for partial tail cache hits!).
    pub fn copy_partial_kv_block(
        sc: &RankScratch,
        src_blk: i32,
        dst_blk: i32,
        tail_len: usize,
        stream: &CudaStream,
    ) -> Result<(), String> {
        if tail_len == 0 {
            return Ok(());
        }
        let kv_blk_bytes = QSA_BLOCK_SIZE * QSA_D;
        let kv_copy_bytes = tail_len.min(QSA_BLOCK_SIZE) * QSA_D;
        let comp_blk_bytes = (QSA_BLOCK_SIZE / 4) * 128 * 2;
        let comp_groups = (tail_len / 4).min(QSA_BLOCK_SIZE / 4);
        let comp_copy_bytes = comp_groups * 128 * 2;

        let sb = src_blk as usize;
        let db = dst_blk as usize;
        for i in 0..10 {
            DeviceBuf::copy_dtod_async(
                sc.qsa_k_caches[i].ptr + (db * kv_blk_bytes) as u64,
                sc.qsa_k_caches[i].ptr + (sb * kv_blk_bytes) as u64,
                kv_copy_bytes,
                stream,
            )?;
            DeviceBuf::copy_dtod_async(
                sc.qsa_v_caches[i].ptr + (db * kv_blk_bytes) as u64,
                sc.qsa_v_caches[i].ptr + (sb * kv_blk_bytes) as u64,
                kv_copy_bytes,
                stream,
            )?;
            if comp_copy_bytes > 0 {
                DeviceBuf::copy_dtod_async(
                    sc.qsa_comp_k_caches[i].ptr + (db * comp_blk_bytes) as u64,
                    sc.qsa_comp_k_caches[i].ptr + (sb * comp_blk_bytes) as u64,
                    comp_copy_bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

/// FNV-1a 128-bit rolling hash for collision-free prefix lookup.
#[derive(Clone, Copy)]
pub struct RollingHash128 {
    h0: u64,
    h1: u64,
}

impl RollingHash128 {
    pub fn new() -> Self {
        Self {
            h0: 0xcbf2_9ce4_8422_2325,
            h1: 0x8422_2325_cbf2_9ce4,
        }
    }

    #[inline]
    pub fn push(&mut self, tok: i32) {
        let u = tok as u32 as u64;
        self.h0 ^= u;
        self.h0 = self.h0.wrapping_mul(0x0100_0000_01b3);
        self.h1 ^= u.wrapping_add(0x9e37_79b9_7f4a_7c15);
        self.h1 = self.h1.wrapping_mul(0x517c_c1b7_2722_0a95);
        self.h1 = self.h1.rotate_left(17) ^ self.h0;
    }

    #[inline]
    pub fn finish(&self) -> u128 {
        ((self.h1 as u128) << 64) | (self.h0 as u128)
    }
}

pub fn hash_tokens(tokens: &[i32]) -> u128 {
    let mut rh = RollingHash128::new();
    for &t in tokens {
        rh.push(t);
    }
    rh.finish()
}

#[derive(Clone, Debug)]
pub struct CachedPrefix {
    pub prefix_len: usize,
    pub hash: u128,
    pub full_blocks: Vec<i32>,
    pub tail_block: Option<(i32, usize)>,
    pub state_pool_idx: usize,
    pub ngram_ctx: [i32; 2],
    pub has_dflash_kv: bool,
    pub last_used: u64,
}

pub struct PrefixCache {
    pub num_kv_blocks: usize,
    pub max_state_slots: usize,
    block_refs: Vec<u32>,
    free_state_slots: Vec<usize>,
    entries: HashMap<(usize, u128), CachedPrefix>,
    recent_prompts: VecDeque<Vec<i32>>,
    clock: u64,
}

impl PrefixCache {
    pub fn new(num_kv_blocks: usize, max_state_slots: usize) -> Self {
        Self {
            num_kv_blocks,
            max_state_slots,
            block_refs: vec![0u32; num_kv_blocks],
            free_state_slots: (0..max_state_slots).rev().collect(),
            entries: HashMap::new(),
            recent_prompts: VecDeque::new(),
            clock: 0,
        }
    }

    pub fn clear(&mut self) {
        self.block_refs.fill(0);
        self.free_state_slots = (0..self.max_state_slots).rev().collect();
        self.entries.clear();
        self.recent_prompts.clear();
        self.clock = 0;
    }

    /// Returns longest common prefix (strictly < tokens.len()) with the last 16 prompts,
    /// then records `tokens` for future LCP checkpointing.
    pub fn record_and_find_lcp(&mut self, tokens: &[i32]) -> usize {
        let max_l = tokens.len().saturating_sub(1);
        let mut best = 0usize;
        for prev in &self.recent_prompts {
            let lim = prev.len().min(max_l);
            if lim <= best { continue; }
            let mut l = 0usize;
            while l < lim && prev[l] == tokens[l] {
                l += 1;
            }
            if l > best {
                best = l;
            }
        }
        if tokens.len() >= 64 {
            if self.recent_prompts.len() >= 32 {
                self.recent_prompts.pop_front();
            }
            self.recent_prompts.push_back(tokens.to_vec());
        }
        best
    }

    pub fn free_block_count(&self) -> usize {
        self.block_refs.iter().filter(|&&r| r == 0).count()
    }

    pub fn alloc_block(&mut self) -> Result<i32, String> {
        for (i, r) in self.block_refs.iter_mut().enumerate() {
            if *r == 0 {
                *r = 1;
                return Ok(i as i32);
            }
        }
        // Evict LRU cached prefixes until a block frees up!
        while self.evict_one_lru() {
            for (i, r) in self.block_refs.iter_mut().enumerate() {
                if *r == 0 {
                    *r = 1;
                    return Ok(i as i32);
                }
            }
        }
        Err(format!("KV block pool exhausted (num_kv_blocks={})", self.num_kv_blocks))
    }

    pub fn inc_ref(&mut self, blk: i32) {
        if blk >= 0 && (blk as usize) < self.num_kv_blocks {
            self.block_refs[blk as usize] = self.block_refs[blk as usize].saturating_add(1);
        }
    }

    pub fn dec_ref(&mut self, blk: i32) {
        if blk >= 0 && (blk as usize) < self.num_kv_blocks {
            let r = &mut self.block_refs[blk as usize];
            if *r > 0 {
                *r -= 1;
            }
        }
    }

    pub fn release_blocks(&mut self, blocks: &[i32]) {
        for &b in blocks {
            self.dec_ref(b);
        }
    }

    fn evict_one_lru(&mut self) -> bool {
        let key = self
            .entries
            .iter()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(&k, _)| k);
        if let Some(k) = key {
            if let Some(ev) = self.entries.remove(&k) {
                for b in ev.full_blocks {
                    self.dec_ref(b);
                }
                if let Some((tb, _)) = ev.tail_block {
                    self.dec_ref(tb);
                }
                self.free_state_slots.push(ev.state_pool_idx);
                return true;
            }
        }
        false
    }

    /// Find the longest cached prefix strictly shorter than `tokens.len()`
    /// (leaving at least 1 token to prefill and emit the first token logits!).
    pub fn lookup_longest(&mut self, tokens: &[i32]) -> Option<CachedPrefix> {
        if tokens.len() <= 1 || self.entries.is_empty() {
            return None;
        }
        // Collect unique candidate lengths present in the cache strictly below tokens.len().
        let mut best_key: Option<(usize, u128)> = None;
        let max_len = tokens.len() - 1;
        let mut rh = RollingHash128::new();
        // Fast check: only hash up to max cached len <= max_len
        let mut target_lens: Vec<usize> = self
            .entries
            .keys()
            .map(|&(len, _)| len)
            .filter(|&len| len > 0 && len <= max_len)
            .collect();
        if target_lens.is_empty() {
            return None;
        }
        target_lens.sort_unstable();
        target_lens.dedup();
        let stop_len = *target_lens.last().unwrap();
        let mut ti = 0usize;
        for (i, &tok) in tokens.iter().take(stop_len).enumerate() {
            rh.push(tok);
            let len = i + 1;
            if ti < target_lens.len() && len == target_lens[ti] {
                let h = rh.finish();
                if self.entries.contains_key(&(len, h)) {
                    best_key = Some((len, h));
                }
                ti += 1;
            }
        }
        if let Some(k) = best_key {
            self.clock += 1;
            let clk = self.clock;
            if let Some(entry) = self.entries.get_mut(&k) {
                entry.last_used = clk;
                return Some(entry.clone());
            }
        }
        None
    }

    /// Insert or refresh a cached prefix entry. Increments refcounts on owned blocks
    /// and returns `(state_pool_idx, state_already_valid)`:
    /// - `Some((idx, false))`: new entry, caller must snapshot BOTH hybrid state and (if `has_dflash_kv`) `dflash_kv`
    /// - `Some((idx, true))`: existing entry upgraded with `has_dflash_kv = true`, caller only snapshots `dflash_kv`
    /// - `None`: already cached with matching `dflash_kv` (or cache full with 0 evictable entries)
    pub fn insert_or_touch(
        &mut self,
        prefix_len: usize,
        hash: u128,
        full_blocks: Vec<i32>,
        tail_block: Option<(i32, usize)>,
        ngram_ctx: [i32; 2],
        has_dflash_kv: bool,
    ) -> Option<(usize, bool)> {
        self.clock += 1;
        let clk = self.clock;
        if let Some(existing) = self.entries.get_mut(&(prefix_len, hash)) {
            existing.last_used = clk;
            if !existing.has_dflash_kv && has_dflash_kv {
                existing.has_dflash_kv = true;
                return Some((existing.state_pool_idx, true));
            }
            return None;
        }
        let pool_idx = loop {
            if let Some(s) = self.free_state_slots.pop() {
                break s;
            }
            if !self.evict_one_lru() {
                return None;
            }
        };
        for &b in &full_blocks {
            self.inc_ref(b);
        }
        if let Some((tb, _)) = tail_block {
            self.inc_ref(tb);
        }
        self.entries.insert(
            (prefix_len, hash),
            CachedPrefix {
                prefix_len,
                hash,
                full_blocks,
                tail_block,
                state_pool_idx: pool_idx,
                ngram_ctx,
                has_dflash_kv,
                last_used: clk,
            },
        );
        Some((pool_idx, false))
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }
}
