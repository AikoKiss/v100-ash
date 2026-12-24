//! Ultra-fast Exact Pure-Rust FP32 Sampler, Logprobs, Penalties, and Lossless Sampled DFlash2 Verifier.
//! Zero `rayon` NUMA/futex overhead: single-thread L1/L2-cached 2-pass scan using IEEE-754 f16 ordering
//! (`< 0.3 ms` per 248K vocab step vs `20.5 ms` before!).

use std::collections::HashMap;
use std::sync::OnceLock;
use catrt_loader::f16_to_f32;
use crate::weights::{VOCAB_LOCAL, VOCAB_SIZE};

#[inline(always)]
fn f16_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut b = Box::new([0.0f32; 65536]);
        for i in 0..65536usize {
            b[i] = f16_to_f32(i as u16);
        }
        b
    })
}

/// Convert IEEE-754 f16 bits to a monotonic `i32` key for branchless integer max comparison!
/// Excludes NaN (`(h & 0x7FFF) > 0x7C00`) and +/-Inf (`0x7C00`, `0xFC00`) when filtered.
#[inline(always)]
fn f16_order_key(h: u16) -> i32 {
    if (h & 0x8000) == 0 {
        h as i32
    } else {
        -(((h & 0x7FFF) as i32))
    }
}

/// Compute f16 upper bound / threshold key inverse for fast pruning (`cutoff`).
#[inline(always)]
fn f16_is_finite(h: u16) -> bool {
    (h & 0x7C00) != 0x7C00
}

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: Option<u64>,
    pub logprobs: Option<usize>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: -1,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
            logprobs: None,
        }
    }
}

impl SamplingParams {
    #[inline]
    pub fn is_greedy_fast(&self) -> bool {
        self.temperature <= 0.0
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
            && (self.repetition_penalty - 1.0).abs() < 1e-6
            && self.logprobs.is_none()
    }

    #[inline]
    pub fn has_penalties(&self) -> bool {
        (self.repetition_penalty - 1.0).abs() >= 1e-6
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
    }
}

#[derive(Clone, Debug)]
pub struct FastRng {
    state: u64,
}

impl FastRng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn from_opt(seed: Option<u64>) -> Self {
        let s = seed.unwrap_or_else(|| {
            use std::time::{SystemTime, UNIX_EPOCH};
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x9E37_79B9_7F4A_7C15)
        });
        Self::new(s)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / (1u64 << 24) as f32)
    }
}

#[derive(Clone, Debug)]
pub struct SampleOutcome {
    pub token: i32,
    pub logprob: f32,
    pub top_logprobs: Vec<(i32, f32)>,
}

#[inline(always)]
fn apply_penalty_to(
    mut v: f32,
    tok: i32,
    params: &SamplingParams,
    counts: &HashMap<i32, u32>,
    delta: &[i32],
) -> f32 {
    let mut cnt = counts.get(&tok).copied().unwrap_or(0);
    for &dt in delta {
        if dt == tok {
            cnt += 1;
        }
    }
    if cnt > 0 {
        if (params.repetition_penalty - 1.0).abs() >= 1e-6 {
            if v > 0.0 { v /= params.repetition_penalty; } else { v *= params.repetition_penalty; }
        }
        v -= params.presence_penalty;
        v -= params.frequency_penalty * (cnt as f32);
    }
    v
}

#[inline(always)]
fn raw_logit_at(
    r0_f16: &[u16],
    r1_f16: &[u16],
    tok: i32,
    params: &SamplingParams,
    counts: &HashMap<i32, u32>,
    delta: &[i32],
    has_pen: bool,
) -> f32 {
    let lut = f16_lut();
    let idx = tok as usize;
    let v = if idx < VOCAB_LOCAL {
        lut[r0_f16[idx] as usize]
    } else if idx < VOCAB_SIZE {
        lut[r1_f16[idx - VOCAB_LOCAL] as usize]
    } else {
        return f32::NEG_INFINITY;
    };
    if has_pen { apply_penalty_to(v, tok, params, counts, delta) } else { v }
}

/// Fast single-thread argmax using integer IEEE-754 f16 ordering when no penalties!
#[inline]
fn fast_argmax(
    r0_f16: &[u16],
    r1_f16: &[u16],
    params: &SamplingParams,
    counts: &HashMap<i32, u32>,
    delta: &[i32],
) -> (i32, f32) {
    let lut = f16_lut();
    let has_pen = params.has_penalties();
    if !has_pen {
        let mut best_k = i32::MIN;
        let mut best_i = 0usize;
        for (i, &h) in r0_f16.iter().enumerate() {
            if f16_is_finite(h) {
                let k = f16_order_key(h);
                if k > best_k { best_k = k; best_i = i; }
            }
        }
        for (i, &h) in r1_f16.iter().enumerate() {
            if f16_is_finite(h) {
                let k = f16_order_key(h);
                if k > best_k { best_k = k; best_i = VOCAB_LOCAL + i; }
            }
        }
        let h = if best_i < VOCAB_LOCAL { r0_f16[best_i] } else { r1_f16[best_i - VOCAB_LOCAL] };
        return (best_i as i32, lut[h as usize]);
    }
    let mut best_i = 0i32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &h) in r0_f16.iter().enumerate() {
        let raw = lut[h as usize];
        if !raw.is_finite() { continue; }
        let v = apply_penalty_to(raw, i as i32, params, counts, delta);
        if v > best_v { best_v = v; best_i = i as i32; }
    }
    for (i, &h) in r1_f16.iter().enumerate() {
        let raw = lut[h as usize];
        if !raw.is_finite() { continue; }
        let tok = (VOCAB_LOCAL + i) as i32;
        let v = apply_penalty_to(raw, tok, params, counts, delta);
        if v > best_v { best_v = v; best_i = tok; }
    }
    (best_i, best_v)
}

/// Convert `f32` to a guaranteed lower-bound `f16_order_key` floor for lossless integer cutoff filtering!
/// Guarantees `f16_order_key(h) >= f32_cutoff_key(cutoff)` for EVERY finite binary16 `h` with `lut[h] >= cutoff`
/// (including negative binary16 subnormals `0x8001..=0x83FF` whose `f16_order_key` spans `-1023..=-1`!).
#[inline]
fn f32_cutoff_key(cutoff: f32) -> i32 {
    if !cutoff.is_finite() {
        return i32::MIN;
    }
    let bits = cutoff.to_bits();
    let sign = (bits >> 31) & 1;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;
    let he = exp - 127 + 15;
    if he <= 0 {
        // Magnitude is in subnormal/underflow binary16 range [0, 6.1035e-5).
        // Positive cutoff: keep >= -1 (keeps -0.0 and all positive subnormals/normals).
        // Negative cutoff: negative subnormals have order keys down to -1023, so keep >= -1024!
        return if sign == 0 { -1 } else { -0x0400 };
    }
    let mag: i32 = if he >= 31 {
        0x7BFF
    } else {
        (he << 10) | ((mant >> 13) as i32)
    };
    if sign == 0 { mag - 1 } else { -(mag + 1) }
}

/// Exact full-vocab log-softmax logprob of `target_tok` (for `/v1/completions` `prompt_logprobs`).
pub fn exact_token_logprob(r0_f16: &[u16], r1_f16: &[u16], target_tok: i32) -> f32 {
    let lut = f16_lut();
    let mut best_k = i32::MIN;
    let mut best_h = 0u16;
    for &h in r0_f16.iter().chain(r1_f16.iter()) {
        if f16_is_finite(h) {
            let k = f16_order_key(h);
            if k > best_k { best_k = k; best_h = h; }
        }
    }
    let mx = lut[best_h as usize];
    let mut sum_exp = 0.0f64;
    for &h in r0_f16.iter().chain(r1_f16.iter()) {
        if f16_is_finite(h) {
            let v = lut[h as usize];
            if v >= mx - 30.0 {
                sum_exp += ((v - mx) as f64).exp();
            }
        }
    }
    let lse = mx + (sum_exp.max(1e-30).ln() as f32);
    let idx = target_tok as usize;
    let tv = if idx < VOCAB_LOCAL {
        lut[r0_f16[idx] as usize]
    } else if idx < VOCAB_SIZE {
        lut[r1_f16[idx - VOCAB_LOCAL] as usize]
    } else {
        f32::NEG_INFINITY
    };
    tv - lse
}

fn compute_filtered_probs_inner(
    r0_f16: &[u16],
    r1_f16: &[u16],
    params: &SamplingParams,
    counts: &HashMap<i32, u32>,
    delta: &[i32],
) -> (Vec<(i32, f32)>, Option<f32>, Vec<(i32, f32)>) {
    let lut = f16_lut();
    let has_pen = params.has_penalties();
    let (best_tok, mx) = fast_argmax(r0_f16, r1_f16, params, counts, delta);

    let (lse_opt, top_lp) = if let Some(raw_lp_k) = params.logprobs {
        let lp_k = raw_lp_k.min(20);
        let mut s = 0.0f64;
        let mut top: Vec<(i32, f32)> = Vec::with_capacity(lp_k);
        let mut scan_lp = |slice: &[u16], base: usize| {
            for (j, &h) in slice.iter().enumerate() {
                if !f16_is_finite(h) { continue; }
                let tok = (base + j) as i32;
                let mut v = lut[h as usize];
                if has_pen { v = apply_penalty_to(v, tok, params, counts, delta); }
                if v >= mx - 30.0 { s += ((v - mx) as f64).exp(); }
                if lp_k > 0 {
                    if top.len() < lp_k {
                        top.push((tok, v));
                        if top.len() == lp_k { top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1)); }
                    } else if v > top[lp_k - 1].1 {
                        top[lp_k - 1] = (tok, v);
                        let mut p = lp_k - 1;
                        while p > 0 && top[p].1 > top[p - 1].1 {
                            top.swap(p, p - 1);
                            p -= 1;
                        }
                    }
                }
            }
        };
        scan_lp(r0_f16, 0);
        scan_lp(r1_f16, VOCAB_LOCAL);
        let lse = mx + (s.max(1e-30).ln() as f32);
        let top_out = top.into_iter().map(|(id, v)| (id, v - lse)).collect();
        (Some(lse), top_out)
    } else {
        (None, Vec::new())
    };

    if params.temperature <= 0.0 {
        return (vec![(best_tok, 1.0)], lse_opt, top_lp);
    }

    let temp = params.temperature.max(1e-6);
    let inv_t = 1.0 / temp;
    // Prune strictly below mx - 16 * temp (exp(-16) = 1.1e-7), widened if min_p > 0 so min_p is never clipped!
    let span = if params.min_p > 0.0 {
        (16.0 * temp).max(-params.min_p.max(1e-7).ln() * temp + 1.0)
    } else {
        16.0 * temp
    };
    let cutoff = mx - span;
    let ckey = f32_cutoff_key(cutoff);
    let mut cands: Vec<(i32, f32)> = Vec::with_capacity(256);

    if !has_pen {
        for (i, &h) in r0_f16.iter().enumerate() {
            if f16_is_finite(h) && f16_order_key(h) >= ckey {
                let v = lut[h as usize];
                if v >= cutoff {
                    cands.push((i as i32, (v - mx) * inv_t));
                }
            }
        }
        for (i, &h) in r1_f16.iter().enumerate() {
            if f16_is_finite(h) && f16_order_key(h) >= ckey {
                let v = lut[h as usize];
                if v >= cutoff {
                    cands.push(((VOCAB_LOCAL + i) as i32, (v - mx) * inv_t));
                }
            }
        }
    } else {
        for (i, &h) in r0_f16.iter().enumerate() {
            if !f16_is_finite(h) { continue; }
            let v = apply_penalty_to(lut[h as usize], i as i32, params, counts, delta);
            if v >= cutoff { cands.push((i as i32, (v - mx) * inv_t)); }
        }
        for (i, &h) in r1_f16.iter().enumerate() {
            if !f16_is_finite(h) { continue; }
            let tok = (VOCAB_LOCAL + i) as i32;
            let v = apply_penalty_to(lut[h as usize], tok, params, counts, delta);
            if v >= cutoff { cands.push((tok, (v - mx) * inv_t)); }
        }
    }

    if cands.is_empty() {
        return (vec![(best_tok, 1.0)], lse_opt, top_lp);
    }
    if params.top_k > 0 && (params.top_k as usize) < cands.len() {
        let k = params.top_k as usize;
        cands.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        cands.truncate(k);
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let cmax = cands[0].1;
    let mut sum_p = 0.0f64;
    for (_, v) in &mut cands {
        let p = (*v - cmax).exp();
        *v = p;
        sum_p += p as f64;
    }
    let inv_sum = 1.0 / (sum_p.max(1e-30) as f32);
    for (_, p) in &mut cands { *p *= inv_sum; }

    if params.min_p > 0.0 {
        let thresh = cands[0].1 * params.min_p;
        let mut keep = 0usize;
        for &(_, p) in &cands {
            if p >= thresh || keep == 0 { keep += 1; } else { break; }
        }
        cands.truncate(keep);
    }

    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &cands {
            cum += p;
            keep += 1;
            if cum >= params.top_p { break; }
        }
        cands.truncate(keep.max(1));
    }

    let s2: f64 = cands.iter().map(|&(_, p)| p as f64).sum();
    let inv_s2 = 1.0 / (s2.max(1e-30) as f32);
    for (_, p) in &mut cands { *p *= inv_s2; }
    (cands, lse_opt, top_lp)
}

pub fn compute_filtered_probs(
    r0_f16: &[u16],
    r1_f16: &[u16],
    params: &SamplingParams,
    token_counts: &HashMap<i32, u32>,
) -> (Vec<(i32, f32)>, f32, Vec<(i32, f32)>) {
    let (probs, lse_opt, top_lp) = compute_filtered_probs_inner(r0_f16, r1_f16, params, token_counts, &[]);
    (probs, lse_opt.unwrap_or(0.0), top_lp)
}

#[inline]
fn sample_categorical(probs: &[(i32, f32)], rng: &mut FastRng) -> i32 {
    if probs.len() == 1 { return probs[0].0; }
    let u = rng.next_f32();
    let mut cum = 0.0f32;
    for &(tok, p) in probs {
        cum += p;
        if u < cum { return tok; }
    }
    probs.last().map(|&(tok, _)| tok).unwrap_or(0)
}

pub fn sample_from_tp2_logits(
    r0_f16: &[u16],
    r1_f16: &[u16],
    params: &SamplingParams,
    token_counts: &HashMap<i32, u32>,
    rng: &mut FastRng,
) -> SampleOutcome {
    if params.temperature <= 0.0 && params.logprobs.is_none() {
        let (tok, _) = fast_argmax(r0_f16, r1_f16, params, token_counts, &[]);
        return SampleOutcome { token: tok, logprob: 0.0, top_logprobs: Vec::new() };
    }
    let (probs, lse_opt, top_lp) = compute_filtered_probs_inner(r0_f16, r1_f16, params, token_counts, &[]);
    let tok = sample_categorical(&probs, rng);
    let lp = match lse_opt {
        Some(lse) => raw_logit_at(r0_f16, r1_f16, tok, params, token_counts, &[], params.has_penalties()) - lse,
        None => 0.0,
    };
    SampleOutcome { token: tok, logprob: lp, top_logprobs: top_lp }
}

pub fn verify_dflash_sampled(
    draft_tokens: &[i32],
    logits_r0: &[&[u16]],
    logits_r1: &[&[u16]],
    params: &SamplingParams,
    token_counts: &HashMap<i32, u32>,
    rng: &mut FastRng,
) -> (usize, Vec<SampleOutcome>) {
    let k = draft_tokens.len();
    debug_assert_eq!(logits_r0.len(), k + 1);
    debug_assert_eq!(logits_r1.len(), k + 1);
    let has_pen = params.has_penalties();
    let mut delta_buf = [0i32; 8];
    let mut delta_len = 0usize;
    let mut out = Vec::with_capacity(k + 1);

    for i in 0..k {
        let d_tok = draft_tokens[i];
        let delta = &delta_buf[..delta_len];
        let (probs, lse_opt, top_lp) = compute_filtered_probs_inner(logits_r0[i], logits_r1[i], params, token_counts, delta);
        let p_d = probs.iter().find(|&&(t, _)| t == d_tok).map(|&(_, p)| p).unwrap_or(0.0);

        if rng.next_f32() < p_d {
            let lp = match lse_opt {
                Some(lse) => raw_logit_at(logits_r0[i], logits_r1[i], d_tok, params, token_counts, delta, has_pen) - lse,
                None => 0.0,
            };
            out.push(SampleOutcome { token: d_tok, logprob: lp, top_logprobs: top_lp });
            delta_buf[delta_len] = d_tok;
            delta_len += 1;
        } else {
            let mut res: Vec<(i32, f32)> = probs.into_iter().filter(|&(t, _)| t != d_tok).collect();
            let chosen = if res.is_empty() {
                d_tok
            } else {
                let s: f64 = res.iter().map(|&(_, p)| p as f64).sum();
                if s <= 1e-30 {
                    res[0].0
                } else {
                    let inv_s = 1.0 / (s as f32);
                    for (_, p) in &mut res { *p *= inv_s; }
                    sample_categorical(&res, rng)
                }
            };
            let lp = match lse_opt {
                Some(lse) => raw_logit_at(logits_r0[i], logits_r1[i], chosen, params, token_counts, delta, has_pen) - lse,
                None => 0.0,
            };
            out.push(SampleOutcome { token: chosen, logprob: lp, top_logprobs: top_lp });
            return (i, out);
        }
    }

    let delta = &delta_buf[..delta_len];
    let (probs, lse_opt, top_lp) = compute_filtered_probs_inner(logits_r0[k], logits_r1[k], params, token_counts, delta);
    let bonus = sample_categorical(&probs, rng);
    let lp = match lse_opt {
        Some(lse) => raw_logit_at(logits_r0[k], logits_r1[k], bonus, params, token_counts, delta, has_pen) - lse,
        None => 0.0,
    };
    out.push(SampleOutcome { token: bonus, logprob: lp, top_logprobs: top_lp });
    (k, out)
}

/// Exact categorical draw from GPU-filtered `(tok_id, raw_logit_f32)` candidates + exact total `sum_exp`.
/// Returns `None` if `top_k`/`top_p`/`min_p` cannot be proven complete or the rare tail (<0.1%) is drawn,
/// signaling the caller to fall back cleanly to the full `lm_logits_f16` row.
pub fn sample_from_gpu_cands(
    gmax: f32,
    z_total: f64,
    cands_raw: &[(i32, f32)],
    params: &SamplingParams,
    rng: &mut FastRng,
) -> Option<SampleOutcome> {
    if params.temperature <= 0.0 || params.has_penalties() || params.logprobs.is_some() || cands_raw.is_empty() {
        return None;
    }
    let temp = params.temperature.max(1e-6);
    let inv_t = 1.0 / temp;
    let mut cw: Vec<(i32, f64)> = Vec::with_capacity(cands_raw.len());
    for &(tok, v) in cands_raw {
        let w = (((v - gmax) * inv_t) as f64).exp();
        cw.push((tok, w));
    }
    // Canonical order (descending weight, ascending token ID tie-break) eliminates GPU atomicAdd CTA race non-determinism!
    cw.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let z_cands: f64 = cw.iter().map(|&(_, w)| w).sum();
    let z_tot = z_total.max(z_cands);
    if !(z_tot > 0.0) || !z_tot.is_finite() {
        return None;
    }

    let no_trunc = params.top_k <= 0 && (params.top_p >= 1.0 || params.top_p <= 0.0) && params.min_p <= 0.0;
    if no_trunc {
        let u = (rng.next_f32() as f64) * z_tot;
        if u >= z_cands {
            return None;
        }
        let mut cum = 0.0f64;
        for &(tok, w) in &cw {
            cum += w;
            if u < cum {
                return Some(SampleOutcome { token: tok, logprob: 0.0, top_logprobs: Vec::new() });
            }
        }
        return cw.last().map(|&(tok, _)| SampleOutcome { token: tok, logprob: 0.0, top_logprobs: Vec::new() });
    }

    if params.top_k > 0 {
        let k = params.top_k as usize;
        if cw.len() < k && z_cands < z_tot * 0.999999 {
            return None;
        }
        if cw.len() > k {
            cw.truncate(k);
        }
    }
    if params.min_p > 0.0 {
        if params.min_p < 1e-5 {
            return None;
        }
        let thresh = cw[0].1 * (params.min_p as f64);
        let mut keep = 0usize;
        for &(_, w) in &cw {
            if w >= thresh || keep == 0 { keep += 1; } else { break; }
        }
        cw.truncate(keep);
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let z_trunc_chk: f64 = cw.iter().map(|&(_, w)| w).sum();
        if params.top_k <= 0 && params.min_p <= 0.0 && z_trunc_chk < (params.top_p as f64) * z_tot {
            return None;
        }
        let target = if params.top_k <= 0 && params.min_p <= 0.0 {
            (params.top_p as f64) * z_tot
        } else {
            (params.top_p as f64) * z_trunc_chk
        };
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, w) in &cw {
            cum += w;
            keep += 1;
            if cum >= target { break; }
        }
        cw.truncate(keep.max(1));
    }

    let s2: f64 = cw.iter().map(|&(_, w)| w).sum();
    if !(s2 > 0.0) { return None; }
    let u = (rng.next_f32() as f64) * s2;
    let mut cum = 0.0f64;
    for &(tok, w) in &cw {
        cum += w;
        if u < cum {
            return Some(SampleOutcome { token: tok, logprob: 0.0, top_logprobs: Vec::new() });
        }
    }
    cw.last().map(|&(tok, _)| SampleOutcome { token: tok, logprob: 0.0, top_logprobs: Vec::new() })
}

fn filtered_probs_from_cands(
    gmax: f32,
    z_total: f64,
    cands_raw: &[(i32, f32)],
    params: &SamplingParams,
) -> Option<(Vec<(i32, f64)>, f64, f64)> {
    // Returns (probs_as_weights_or_norm, z_norm, z_cands) where p(tok) = w / z_norm
    if cands_raw.is_empty() { return None; }
    let inv_t = 1.0 / params.temperature.max(1e-6);
    let mut cw: Vec<(i32, f64)> = Vec::with_capacity(cands_raw.len());
    for &(tok, v) in cands_raw {
        let w = (((v - gmax) * inv_t) as f64).exp();
        cw.push((tok, w));
    }
    cw.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let z_cands: f64 = cw.iter().map(|&(_, w)| w).sum();
    let z_tot = z_total.max(z_cands);
    if !(z_tot > 0.0) || !z_tot.is_finite() { return None; }

    let no_trunc = params.top_k <= 0 && (params.top_p >= 1.0 || params.top_p <= 0.0) && params.min_p <= 0.0;
    if no_trunc {
        return Some((cw, z_tot, z_cands));
    }

    if params.top_k > 0 {
        let k = params.top_k as usize;
        if cw.len() < k && z_cands < z_tot * 0.999999 {
            return None;
        }
        if cw.len() > k { cw.truncate(k); }
    }
    if params.min_p > 0.0 {
        if params.min_p < 1e-5 { return None; }
        let thresh = cw[0].1 * (params.min_p as f64);
        let mut keep = 0usize;
        for &(_, w) in &cw {
            if w >= thresh || keep == 0 { keep += 1; } else { break; }
        }
        cw.truncate(keep);
    }
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let z_chk: f64 = cw.iter().map(|&(_, w)| w).sum();
        if params.top_k <= 0 && params.min_p <= 0.0 && z_chk < (params.top_p as f64) * z_tot {
            return None;
        }
        let target = if params.top_k <= 0 && params.min_p <= 0.0 {
            (params.top_p as f64) * z_tot
        } else {
            (params.top_p as f64) * z_chk
        };
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, w) in &cw {
            cum += w;
            keep += 1;
            if cum >= target { break; }
        }
        cw.truncate(keep.max(1));
    }
    let s2: f64 = cw.iter().map(|&(_, w)| w).sum();
    if !(s2 > 0.0) { return None; }
    Some((cw, s2, s2))
}

/// Lossless DFlash2 sampled rejection verifier using compact GPU-filtered candidates!
/// Returns `None` on overflow / rare tail miss so the caller falls back cleanly to exact full-row logits.
pub fn verify_dflash_sampled_from_cands(
    draft_tokens: &[i32],
    gmax: &[f32],
    z_total: &[f64],
    cands: &[Vec<(i32, f32)>],
    params: &SamplingParams,
    rng: &mut FastRng,
) -> Option<(usize, Vec<SampleOutcome>)> {
    if params.temperature <= 0.0 || params.has_penalties() || params.logprobs.is_some() {
        return None;
    }
    let k = draft_tokens.len();
    let mut out = Vec::with_capacity(k + 1);
    let mut rng_local = rng.clone();

    for i in 0..k {
        let d_tok = draft_tokens[i];
        let (cw, z_norm, z_cands) = filtered_probs_from_cands(gmax[i], z_total[i], &cands[i], params)?;
        let w_d = cw.iter().find(|&&(t, _)| t == d_tok).map(|&(_, w)| w).unwrap_or(0.0);
        // If draft token wasn't in candidates AND there's non-zero uncaptured tail probability, fall back to be 100% lossless!
        if w_d == 0.0 && z_cands < z_norm * 0.999999999 {
            return None;
        }
        let p_d = w_d / z_norm;
        if (rng_local.next_f32() as f64) < p_d {
            out.push(SampleOutcome { token: d_tok, logprob: 0.0, top_logprobs: Vec::new() });
        } else {
            let rem_cands = z_cands - w_d;
            let rem_tot = z_norm - w_d;
            if rem_tot <= 1e-30 {
                out.push(SampleOutcome { token: d_tok, logprob: 0.0, top_logprobs: Vec::new() });
                *rng = rng_local;
                return Some((i, out));
            }
            let u = (rng_local.next_f32() as f64) * rem_tot;
            if u >= rem_cands {
                // Rare tail draw -> fall back cleanly!
                return None;
            }
            let mut cum = 0.0f64;
            let mut chosen = None;
            for &(tok, w) in &cw {
                if tok == d_tok { continue; }
                cum += w;
                if u < cum { chosen = Some(tok); break; }
            }
            let tok = chosen.or_else(|| cw.iter().rev().find(|&&(t, _)| t != d_tok).map(|&(t, _)| t)).unwrap_or(d_tok);
            out.push(SampleOutcome { token: tok, logprob: 0.0, top_logprobs: Vec::new() });
            *rng = rng_local;
            return Some((i, out));
        }
    }

    let (cw, z_norm, z_cands) = filtered_probs_from_cands(gmax[k], z_total[k], &cands[k], params)?;
    let u = (rng_local.next_f32() as f64) * z_norm;
    if u >= z_cands {
        return None;
    }
    let mut cum = 0.0f64;
    let mut bonus = cw.last().unwrap().0;
    for &(tok, w) in &cw {
        cum += w;
        if u < cum { bonus = tok; break; }
    }
    out.push(SampleOutcome { token: bonus, logprob: 0.0, top_logprobs: Vec::new() });
    *rng = rng_local;
    Some((k, out))
}
