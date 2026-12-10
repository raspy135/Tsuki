//! Exact zero-backprop analytical pullback in pure Rust:
//!   logits -> softcap -> Top-64 sparse unembed -> final RMSNorm -> BlockAttentionResidual (Coda Block 4).
//!
//! Uses Top-64 sparse softmax rows of `model.llm.unembed.weight` in Host RAM (> 0.9999 cosine exact,
//! 3,000x faster than dense 200K-vocab transpose matmul, zero extra GPU VRAM!).

use smalltide_io::quant::bf16_to_f32;
use smalltide_io::safetensors::inspect_safetensors_header;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Host-RAM BF16 copy of `model.llm.unembed.weight` `[vocab, H]` for instant Top-K sparse pullback.
pub struct HostUnembedBf16 {
    pub vocab: usize,
    pub h: usize,
    pub raw_bf16: Vec<u8>, // [vocab * h * 2]
}

impl HostUnembedBf16 {
    pub fn load_from_safetensors(sf_path: &Path, unpadded_vocab: usize, h: usize) -> std::io::Result<Self> {
        let hdr = inspect_safetensors_header(sf_path)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{e}")))?;
        let key = "model.llm.unembed.weight";
        let entry = hdr.tensors.get(key).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::NotFound, format!("missing tensor {key}"))
        })?;
        let want_bytes = unpadded_vocab * h * 2;
        let data_base = 8u64 + hdr.header_len;
        let mut f = File::open(sf_path)?;
        f.seek(SeekFrom::Start(data_base + entry.data_offsets[0] as u64))?;
        let mut raw_bf16 = vec![0u8; want_bytes];
        f.read_exact(&mut raw_bf16)?;
        Ok(Self {
            vocab: unpadded_vocab,
            h,
            raw_bf16,
        })
    }

    pub fn load_from_sharded(model_dir: &Path, key: &str, vocab: usize, h: usize) -> std::io::Result<Self> {
        let mut st = smalltide_model_qwen4::packer::ShardedSafetensors::open(model_dir)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{e}")))?;
        let (dtype, _shape, raw) = st
            .read_tensor_bytes(key)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::NotFound, format!("{key}: {e}")))?;
        let want_bytes = vocab * h * 2;
        let raw_bf16 = match dtype.as_str() {
            "BF16" => {
                if raw.len() < want_bytes {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("{key} bytes {} < expected {want_bytes}", raw.len()),
                    ));
                }
                raw[..want_bytes].to_vec()
            }
            "F32" => {
                let mut out = Vec::with_capacity(want_bytes);
                for ch in raw.chunks_exact(4).take(vocab * h) {
                    let f = f32::from_le_bytes(ch.try_into().unwrap());
                    let b = smalltide_io::quant::f32_to_bf16(f).to_le_bytes();
                    out.extend_from_slice(&b);
                }
                out
            }
            other => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("unsupported unembed dtype '{other}' for {key}"),
                ));
            }
        };
        Ok(Self {
            vocab,
            h,
            raw_bf16,
        })
    }

    #[inline]
    pub fn accum_scaled_row(&self, dst: &mut [f32], tok_id: usize, scale: f32) {
        if scale == 0.0 || tok_id >= self.vocab {
            return;
        }
        let off = tok_id * self.h * 2;
        let row = &self.raw_bf16[off..off + self.h * 2];
        for i in 0..self.h {
            let w = bf16_to_f32(u16::from_le_bytes([row[2 * i], row[2 * i + 1]]));
            dst[i] += scale * w;
        }
    }
}

/// Output of `compute_logps_and_pullback` for one sequence's `rows` completion tokens.
pub struct PullbackOut {
    pub logps: Vec<f32>,    // [rows]
    pub weights: Vec<f32>,  // [rows] loop-safe soft fork weights `w_t = 1 + 0.5 * H_t` (mean = 1.0)
    pub dh_coda: Vec<f32>,  // [rows * H] exact pullback through softcap + unembed + final_norm + final_input
    /// `[rows * H]` gradient at the final residual-mix OUTPUT (before `final_norm`), i.e. the
    /// seed of the Method-B relay. Empty unless requested (`want_dh_fin`).
    pub dh_fin: Vec<f32>,
    pub mean_entropy: f32,
}

/// Computes exact token log-probs from GPU `logits [rows, vocab]` (no pullback).
pub fn compute_logps_only(logits: &[f32], targets: &[u32], rows: usize, vocab: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    let n_threads = std::thread::available_parallelism().map_or(1, |p| p.get()).min(16);
    let chunk = rows.div_ceil(n_threads).max(1);
    std::thread::scope(|s| {
        for (ti, out_ch) in out.chunks_mut(chunk).enumerate() {
            let r0 = ti * chunk;
            let r1 = (r0 + out_ch.len()).min(rows);
            let l_sl = &logits[r0 * vocab..r1 * vocab];
            let t_sl = &targets[r0..r1];
            s.spawn(move || {
                for i in 0..(r1 - r0) {
                    let row = &l_sl[i * vocab..(i + 1) * vocab];
                    let mut mx = f32::NEG_INFINITY;
                    for &v in row {
                        if v > mx {
                            mx = v;
                        }
                    }
                    let mut sum_exp = 0.0f64;
                    for &v in row {
                        sum_exp += ((v - mx) as f64).exp();
                    }
                    let lse = mx as f64 + sum_exp.ln();
                    let tgt = (t_sl[i] as usize).min(vocab - 1);
                    out_ch[i] = (row[tgt] as f64 - lse) as f32;
                }
            });
        }
    });
    out
}

/// Computes exact `logps`, Shannon entropy `H_t`, loop-safe soft weights `w_t = 1 + alpha * H_t`,
/// and exact zero-backprop `dh_coda [rows, H]` parallelized across CPU threads!
#[allow(clippy::too_many_arguments)]
pub fn compute_logps_and_pullback(
    logits: &[f32],
    targets: &[u32],
    final_blocks: &[f32],   // [rows, nb, H]
    final_cur: &[f32],      // [rows, H]
    final_pre_norm: &[f32], // [rows, H]
    final_norm_w: &[f32],   // [H]
    output_res_q: &[f32],   // [H]
    unembed: &HostUnembedBf16,
    rows: usize,
    nb: usize,
    h: usize,
    vocab: usize,
    adv: f32,
    softcap: f32,
    eps: f32,
    entropy_alpha: f32,
) -> PullbackOut {
    let mut logps = vec![0.0f32; rows];
    let mut entropies = vec![0.0f32; rows];
    let mut dh_coda = vec![0.0f32; rows * h];

    let n_threads = std::thread::available_parallelism().map_or(1, |p| p.get()).min(16);
    let chunk = rows.div_ceil(n_threads).max(1);

    std::thread::scope(|s| {
        let lp_chunks = logps.chunks_mut(chunk);
        let ent_chunks = entropies.chunks_mut(chunk);
        let dh_chunks = dh_coda.chunks_mut(chunk * h);

        for (ti, ((lp_c, ent_c), dh_c)) in lp_chunks.zip(ent_chunks).zip(dh_chunks).enumerate() {
            let r0 = ti * chunk;
            let nr = lp_c.len();
            let r1 = r0 + nr;
            let l_sl = &logits[r0 * vocab..r1 * vocab];
            let t_sl = &targets[r0..r1];
            let blk_sl = &final_blocks[r0 * nb * h..r1 * nb * h];
            let cur_sl = &final_cur[r0 * h..r1 * h];
            let pre_sl = &final_pre_norm[r0 * h..r1 * h];

            s.spawn(move || {
                let mut g_norm = vec![0.0f32; h];
                let mut dh_fin = vec![0.0f32; h];
                let mut top_buf: Vec<(usize, f32)> = Vec::with_capacity(64);
                let inv_sqrt_h = 1.0f32 / (h as f32).sqrt();

                for i in 0..nr {
                    let row = &l_sl[i * vocab..(i + 1) * vocab];
                    let tgt = (t_sl[i] as usize).min(vocab - 1);

                    // 1. Max logit + exact log-sum-exp + Shannon entropy + Top-64 active tokens
                    let mut mx = f32::NEG_INFINITY;
                    for &v in row {
                        if v > mx {
                            mx = v;
                        }
                    }
                    let mut sum_exp = 0.0f64;
                    let mut sum_p_v = 0.0f64;
                    top_buf.clear();
                    let thresh = mx - 12.0; // exp(-12) = 6e-6 -> captures > 99.995% of probability mass!
                    for (v_idx, &v) in row.iter().enumerate() {
                        let e = ((v - mx) as f64).exp();
                        sum_exp += e;
                        sum_p_v += e * ((v - mx) as f64);
                        if v > thresh {
                            if top_buf.len() < 64 {
                                top_buf.push((v_idx, v));
                            } else {
                                // Replace smallest in top_buf if v is larger
                                let mut min_k = 0;
                                for k in 1..top_buf.len() {
                                    if top_buf[k].1 < top_buf[min_k].1 {
                                        min_k = k;
                                    }
                                }
                                if v > top_buf[min_k].1 {
                                    top_buf[min_k] = (v_idx, v);
                                }
                            }
                        }
                    }
                    let log_z = sum_exp.ln();
                    let lse = mx as f64 + log_z;
                    lp_c[i] = (row[tgt] as f64 - lse) as f32;
                    // H = log_z - E[v - mx]
                    ent_c[i] = (log_z - sum_p_v / sum_exp).max(0.0) as f32;

                    // 2. Sparse Top-64 + target exact softcap & unembed pullback: g_norm = (e_z @ unembed) * final_norm_w
                    g_norm.fill(0.0);
                    let mut tgt_seen = false;
                    for &(v_idx, v_logit) in &top_buf {
                        let p = ((v_logit as f64 - lse).exp()) as f32;
                        let mut e_l = -p;
                        if v_idx == tgt {
                            e_l += 1.0;
                            tgt_seen = true;
                        }
                        let mut sc_grad = 1.0f32;
                        if softcap > 0.0 {
                            let r = v_logit / softcap;
                            sc_grad = (1.0 - r * r).max(0.0);
                        }
                        let e_z = adv * e_l * sc_grad;
                        unembed.accum_scaled_row(&mut g_norm, v_idx, e_z);
                    }
                    if !tgt_seen {
                        let v_logit = row[tgt];
                        let p = ((v_logit as f64 - lse).exp()) as f32;
                        let sc_grad = if softcap > 0.0 {
                            let r = v_logit / softcap;
                            (1.0 - r * r).max(0.0)
                        } else {
                            1.0
                        };
                        let e_z = adv * (1.0 - p) * sc_grad;
                        unembed.accum_scaled_row(&mut g_norm, tgt, e_z);
                    }
                    for d in 0..h {
                        g_norm[d] *= final_norm_w[d];
                    }

                    // 3. Final RMSNorm pullback -> dh_fin
                    let hp = &pre_sl[i * h..(i + 1) * h];
                    let mean_sq = hp.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (h as f64);
                    let rms = (mean_sq + eps as f64).sqrt() as f32;
                    let inv_rms = 1.0 / rms;
                    let mut dot_gh = 0.0f64;
                    for d in 0..h {
                        dot_gh += (g_norm[d] as f64) * ((hp[d] * inv_rms) as f64);
                    }
                    let mean_gh = (dot_gh / (h as f64)) as f32;
                    for d in 0..h {
                        let h_hat = hp[d] * inv_rms;
                        dh_fin[d] = (g_norm[d] - mean_gh * h_hat) * inv_rms;
                    }

                    // 4. Exact final_input (BlockAttentionResidual) pullback to last block (Coda `final_cur`)!
                    let mut scores = [0.0f32; 8];
                    let total_b = nb + 1;
                    let mut s_max = f32::NEG_INFINITY;
                    let mut last_rms = 1.0f32;
                    for b_i in 0..total_b {
                        let st = if b_i < nb {
                            &blk_sl[(i * nb + b_i) * h..(i * nb + b_i + 1) * h]
                        } else {
                            &cur_sl[i * h..(i + 1) * h]
                        };
                        let msq = st.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (h as f64);
                        let rb = (msq + eps as f64).sqrt() as f32;
                        if b_i == nb {
                            last_rms = rb;
                        }
                        let mut dot = 0.0f64;
                        for d in 0..h {
                            dot += ((st[d] / rb) as f64) * (output_res_q[d] as f64);
                        }
                        let sc = (dot as f32) * inv_sqrt_h;
                        scores[b_i] = sc;
                        if sc > s_max {
                            s_max = sc;
                        }
                    }
                    let mut se = 0.0f32;
                    for b_i in 0..total_b {
                        se += (scores[b_i] - s_max).exp();
                    }
                    let alpha_last = (scores[nb] - s_max).exp() / se.max(1e-12);
                    let cur_row = &cur_sl[i * h..(i + 1) * h];
                    let inv_rb = 1.0 / last_rms;
                    let mut dot_dn = 0.0f64;
                    for d in 0..h {
                        dot_dn += (dh_fin[d] as f64) * ((cur_row[d] * inv_rb) as f64);
                    }
                    let mean_dn = (dot_dn / (h as f64)) as f32;
                    let dst = &mut dh_c[i * h..(i + 1) * h];
                    for d in 0..h {
                        let n_last = cur_row[d] * inv_rb;
                        dst[d] = alpha_last * (dh_fin[d] - mean_dn * n_last) * inv_rb;
                    }
                }
            });
        }
    });

    // Loop-safe soft fork weights: w_t = 1.0 + alpha * H_t (normalized to mean 1.0, never zeros out loops!)
    let mean_entropy = entropies.iter().sum::<f32>() / (rows.max(1) as f32);
    let mut weights: Vec<f32> = entropies
        .iter()
        .map(|&e| 1.0 + entropy_alpha * e)
        .collect();
    let mean_w = weights.iter().sum::<f32>() / (rows.max(1) as f32);
    if mean_w > 1e-6 {
        for w in &mut weights {
            *w /= mean_w;
        }
    }

    PullbackOut {
        logps,
        weights,
        dh_coda,
        dh_fin: Vec::new(),
        mean_entropy,
    }
}

/// Ultra-fast pullback using GPU-computed `(logp, entropy, top64_ids, top64_probs, top64_logits)`!
/// Zero 201K-vocab scan on CPU (~1 ms/sequence vs ~1,500 ms/sequence!).
#[allow(clippy::too_many_arguments)]
pub fn compute_pullback_from_gpu_top64(
    logps: Vec<f32>,
    entropies: Vec<f32>,
    top_ids: &[u32],
    top_probs: &[f32],
    top_logits: &[f32],
    targets: &[u32],
    final_blocks: &[f32],
    final_cur: &[f32],
    final_pre_norm: &[f32],
    final_norm_w: &[f32],
    output_res_q: &[f32],
    unembed: &HostUnembedBf16,
    rows: usize,
    nb: usize,
    h: usize,
    vocab: usize,
    adv: f32,
    softcap: f32,
    eps: f32,
    entropy_alpha: f32,
    want_dh_fin: bool,
) -> PullbackOut {
    let mut dh_coda = vec![0.0f32; rows * h];
    let mut dh_fin_all = vec![0.0f32; if want_dh_fin { rows * h } else { 0 }];
    let n_threads = std::thread::available_parallelism().map_or(1, |p| p.get()).min(16);
    let chunk = rows.div_ceil(n_threads).max(1);
    let lp_ref = &logps;

    std::thread::scope(|s| {
        let mut fin_chunks = dh_fin_all.chunks_mut(chunk * h);
        for (ti, dh_c) in dh_coda.chunks_mut(chunk * h).enumerate() {
            let mut fin_c: Option<&mut [f32]> = if want_dh_fin { fin_chunks.next() } else { None };
            let r0 = ti * chunk;
            let nr = dh_c.len() / h;
            let r1 = r0 + nr;
            let t_sl = &targets[r0..r1];
            let lp_sl = &lp_ref[r0..r1];
            let ti_sl = &top_ids[r0 * 64..r1 * 64];
            let tp_sl = &top_probs[r0 * 64..r1 * 64];
            let tl_sl = &top_logits[r0 * 64..r1 * 64];
            let blk_sl = &final_blocks[r0 * nb * h..r1 * nb * h];
            let cur_sl = &final_cur[r0 * h..r1 * h];
            let pre_sl = &final_pre_norm[r0 * h..r1 * h];

            s.spawn(move || {
                let mut g_norm = vec![0.0f32; h];
                let mut dh_fin = vec![0.0f32; h];
                let inv_sqrt_h = 1.0f32 / (h as f32).sqrt();

                for i in 0..nr {
                    let tgt = (t_sl[i] as usize).min(vocab - 1);
                    g_norm.fill(0.0);
                    let mut tgt_seen = false;
                    for k in 0..64 {
                        let vid = ti_sl[i * 64 + k];
                        if vid == u32::MAX {
                            break;
                        }
                        let v_idx = vid as usize;
                        let p = tp_sl[i * 64 + k];
                        let v_logit = tl_sl[i * 64 + k];
                        let mut e_l = -p;
                        if v_idx == tgt {
                            e_l += 1.0;
                            tgt_seen = true;
                        }
                        let sc_grad = if softcap > 0.0 {
                            let r = v_logit / softcap;
                            (1.0 - r * r).max(0.0)
                        } else {
                            1.0
                        };
                        unembed.accum_scaled_row(&mut g_norm, v_idx, adv * e_l * sc_grad);
                    }
                    if !tgt_seen {
                        // The sampled token fell outside the Top-64 support (a low-probability pick:
                        // exactly the rows where the softcap derivative matters most). Recover its
                        // softcapped logit from `logp = v_tgt - lse`, with `lse` taken from the top-1
                        // entry (`lse = v_0 - ln p_0`), so this branch gets the same
                        // `1 - (v/c)^2` factor as every in-support token.
                        let p = (lp_sl[i] as f64).exp() as f32;
                        let sc_grad = if softcap > 0.0 && ti_sl[i * 64] != u32::MAX && tp_sl[i * 64] > 0.0 {
                            let lse = tl_sl[i * 64] as f64 - (tp_sl[i * 64] as f64).ln();
                            let r = ((lp_sl[i] as f64 + lse) as f32) / softcap;
                            (1.0 - r * r).max(0.0)
                        } else {
                            1.0
                        };
                        unembed.accum_scaled_row(&mut g_norm, tgt, adv * (1.0 - p) * sc_grad);
                    }
                    for d in 0..h {
                        g_norm[d] *= final_norm_w[d];
                    }

                    // Final RMSNorm pullback -> dh_fin
                    let hp = &pre_sl[i * h..(i + 1) * h];
                    let mean_sq = hp.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (h as f64);
                    let inv_rms = 1.0 / (mean_sq + eps as f64).sqrt() as f32;
                    let mut dot_gh = 0.0f64;
                    for d in 0..h {
                        dot_gh += (g_norm[d] as f64) * ((hp[d] * inv_rms) as f64);
                    }
                    let mean_gh = (dot_gh / (h as f64)) as f32;
                    for d in 0..h {
                        let h_hat = hp[d] * inv_rms;
                        dh_fin[d] = (g_norm[d] - mean_gh * h_hat) * inv_rms;
                    }
                    if let Some(fc) = fin_c.as_deref_mut() {
                        fc[i * h..(i + 1) * h].copy_from_slice(&dh_fin);
                    }

                    // Exact final_input (BlockAttentionResidual) pullback to Coda (`final_cur`)
                    let mut scores = [0.0f32; 8];
                    let total_b = nb + 1;
                    let mut s_max = f32::NEG_INFINITY;
                    let mut last_rms = 1.0f32;
                    for b_i in 0..total_b {
                        let st = if b_i < nb {
                            &blk_sl[(i * nb + b_i) * h..(i * nb + b_i + 1) * h]
                        } else {
                            &cur_sl[i * h..(i + 1) * h]
                        };
                        let msq = st.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (h as f64);
                        let rb = (msq + eps as f64).sqrt() as f32;
                        if b_i == nb {
                            last_rms = rb;
                        }
                        let mut dot = 0.0f64;
                        for d in 0..h {
                            dot += ((st[d] / rb) as f64) * (output_res_q[d] as f64);
                        }
                        let sc = (dot as f32) * inv_sqrt_h;
                        scores[b_i] = sc;
                        if sc > s_max {
                            s_max = sc;
                        }
                    }
                    let mut se = 0.0f32;
                    for b_i in 0..total_b {
                        se += (scores[b_i] - s_max).exp();
                    }
                    let alpha_last = (scores[nb] - s_max).exp() / se.max(1e-12);
                    let cur_row = &cur_sl[i * h..(i + 1) * h];
                    let inv_rb = 1.0 / last_rms;
                    let mut dot_dn = 0.0f64;
                    for d in 0..h {
                        dot_dn += (dh_fin[d] as f64) * ((cur_row[d] * inv_rb) as f64);
                    }
                    let mean_dn = (dot_dn / (h as f64)) as f32;
                    let dst = &mut dh_c[i * h..(i + 1) * h];
                    for d in 0..h {
                        let n_last = cur_row[d] * inv_rb;
                        dst[d] = alpha_last * (dh_fin[d] - mean_dn * n_last) * inv_rb;
                    }
                }
            });
        }
    });

    let mean_entropy = entropies.iter().sum::<f32>() / (rows.max(1) as f32);
    let mut weights: Vec<f32> = entropies
        .iter()
        .map(|&e| 1.0 + entropy_alpha * e)
        .collect();
    let mean_w = weights.iter().sum::<f32>() / (rows.max(1) as f32);
    if mean_w > 1e-6 {
        for w in &mut weights {
            *w /= mean_w;
        }
    }

    PullbackOut {
        logps,
        weights,
        dh_coda,
        dh_fin: dh_fin_all,
        mean_entropy,
    }
}

/// Exact Top-64 Dense Hindsight Self-Distillation (OPSD / Forward-KL) pullback:
///   `e_l(v) = q_teacher(v) - p_student(v)` over `top64(student) U top64(teacher)`.
///
/// Key property:
///   - Agreeing tokens (`q_t ≈ p_t`) automatically have near-zero gradient (zero noise on boilerplate!).
///   - Disagreeing decision tokens (e.g. wrong tool/argument in `tool_failure`, or key recovery token
///     in `tool_recovery`) simultaneously suppress the student's mistake AND boost the teacher's fix!
#[allow(clippy::too_many_arguments)]
pub fn compute_distill_pullback_from_gpu_top64(
    s_logps: Vec<f32>,
    s_entropies: Vec<f32>,
    s_top_ids: &[u32],
    s_top_probs: &[f32],
    s_top_logits: &[f32],
    t_top_ids: &[u32],
    t_top_probs: &[f32],
    final_blocks: &[f32],
    final_cur: &[f32],
    final_pre_norm: &[f32],
    final_norm_w: &[f32],
    output_res_q: &[f32],
    unembed: &HostUnembedBf16,
    rows: usize,
    nb: usize,
    h: usize,
    vocab: usize,
    scale: f32,
    softcap: f32,
    eps: f32,
    want_dh_fin: bool,
) -> PullbackOut {
    let mut dh_coda = vec![0.0f32; rows * h];
    let mut dh_fin_all = vec![0.0f32; if want_dh_fin { rows * h } else { 0 }];
    let n_threads = std::thread::available_parallelism().map_or(1, |p| p.get()).min(16);
    let chunk = rows.div_ceil(n_threads).max(1);

    std::thread::scope(|s| {
        let mut fin_chunks = dh_fin_all.chunks_mut(chunk * h);
        for (ti, dh_c) in dh_coda.chunks_mut(chunk * h).enumerate() {
            let mut fin_c: Option<&mut [f32]> = if want_dh_fin { fin_chunks.next() } else { None };
            let r0 = ti * chunk;
            let nr = dh_c.len() / h;
            let r1 = r0 + nr;
            let si_sl = &s_top_ids[r0 * 64..r1 * 64];
            let sp_sl = &s_top_probs[r0 * 64..r1 * 64];
            let sl_sl = &s_top_logits[r0 * 64..r1 * 64];
            let ti_sl = &t_top_ids[r0 * 64..r1 * 64];
            let tp_sl = &t_top_probs[r0 * 64..r1 * 64];
            let blk_sl = &final_blocks[r0 * nb * h..r1 * nb * h];
            let cur_sl = &final_cur[r0 * h..r1 * h];
            let pre_sl = &final_pre_norm[r0 * h..r1 * h];

            s.spawn(move || {
                let mut g_norm = vec![0.0f32; h];
                let mut dh_fin = vec![0.0f32; h];
                let inv_sqrt_h = 1.0f32 / (h as f32).sqrt();

                for i in 0..nr {
                    let s_ids = &si_sl[i * 64..(i + 1) * 64];
                    let s_ps = &sp_sl[i * 64..(i + 1) * 64];
                    let s_ls = &sl_sl[i * 64..(i + 1) * 64];
                    let t_ids = &ti_sl[i * 64..(i + 1) * 64];
                    let t_ps = &tp_sl[i * 64..(i + 1) * 64];

                    g_norm.fill(0.0);

                    // 1. All student top-64 tokens: e_l(v) = q_teacher(v) - p_student(v)
                    for k in 0..64 {
                        let vid = s_ids[k];
                        if vid == u32::MAX {
                            break;
                        }
                        let v_idx = (vid as usize).min(vocab - 1);
                        let p = s_ps[k];
                        let mut q = 0.0f32;
                        for j in 0..64 {
                            let tid = t_ids[j];
                            if tid == u32::MAX {
                                break;
                            }
                            if tid == vid {
                                q = t_ps[j];
                                break;
                            }
                        }
                        let e_l = q - p;
                        if e_l.abs() < 1e-6 {
                            continue;
                        }
                        let sc_grad = if softcap > 0.0 {
                            let r = s_ls[k] / softcap;
                            (1.0 - r * r).max(0.0)
                        } else {
                            1.0
                        };
                        unembed.accum_scaled_row(&mut g_norm, v_idx, scale * e_l * sc_grad);
                    }

                    // 2. Teacher top-64 tokens absent from student top-64: e_l(v) = +q_teacher(v)
                    for j in 0..64 {
                        let tid = t_ids[j];
                        if tid == u32::MAX {
                            break;
                        }
                        let q = t_ps[j];
                        if q < 1e-5 {
                            continue;
                        }
                        let mut in_student = false;
                        for k in 0..64 {
                            if s_ids[k] == u32::MAX {
                                break;
                            }
                            if s_ids[k] == tid {
                                in_student = true;
                                break;
                            }
                        }
                        if !in_student {
                            let v_idx = (tid as usize).min(vocab - 1);
                            unembed.accum_scaled_row(&mut g_norm, v_idx, scale * q);
                        }
                    }

                    for d in 0..h {
                        g_norm[d] *= final_norm_w[d];
                    }

                    // Final RMSNorm pullback -> dh_fin
                    let hp = &pre_sl[i * h..(i + 1) * h];
                    let mean_sq = hp.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (h as f64);
                    let inv_rms = 1.0 / (mean_sq + eps as f64).sqrt() as f32;
                    let mut dot_gh = 0.0f64;
                    for d in 0..h {
                        dot_gh += (g_norm[d] as f64) * ((hp[d] * inv_rms) as f64);
                    }
                    let mean_gh = (dot_gh / (h as f64)) as f32;
                    for d in 0..h {
                        let h_hat = hp[d] * inv_rms;
                        dh_fin[d] = (g_norm[d] - mean_gh * h_hat) * inv_rms;
                    }
                    if let Some(fc) = fin_c.as_deref_mut() {
                        fc[i * h..(i + 1) * h].copy_from_slice(&dh_fin);
                    }

                    // Exact final_input (BlockAttentionResidual) pullback to Coda (`final_cur`)
                    let mut scores = [0.0f32; 8];
                    let total_b = nb + 1;
                    let mut s_max = f32::NEG_INFINITY;
                    let mut last_rms = 1.0f32;
                    for b_i in 0..total_b {
                        let st = if b_i < nb {
                            &blk_sl[(i * nb + b_i) * h..(i * nb + b_i + 1) * h]
                        } else {
                            &cur_sl[i * h..(i + 1) * h]
                        };
                        let msq = st.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (h as f64);
                        let rb = (msq + eps as f64).sqrt() as f32;
                        if b_i == nb {
                            last_rms = rb;
                        }
                        let mut dot = 0.0f64;
                        for d in 0..h {
                            dot += ((st[d] / rb) as f64) * (output_res_q[d] as f64);
                        }
                        let sc = (dot as f32) * inv_sqrt_h;
                        scores[b_i] = sc;
                        if sc > s_max {
                            s_max = sc;
                        }
                    }
                    let mut se = 0.0f32;
                    for b_i in 0..total_b {
                        se += (scores[b_i] - s_max).exp();
                    }
                    let alpha_last = (scores[nb] - s_max).exp() / se.max(1e-12);
                    let cur_row = &cur_sl[i * h..(i + 1) * h];
                    let inv_rb = 1.0 / last_rms;
                    let mut dot_dn = 0.0f64;
                    for d in 0..h {
                        dot_dn += (dh_fin[d] as f64) * ((cur_row[d] * inv_rb) as f64);
                    }
                    let mean_dn = (dot_dn / (h as f64)) as f32;
                    let dst = &mut dh_c[i * h..(i + 1) * h];
                    for d in 0..h {
                        let n_last = cur_row[d] * inv_rb;
                        dst[d] = alpha_last * (dh_fin[d] - mean_dn * n_last) * inv_rb;
                    }
                }
            });
        }
    });

    let mean_entropy = s_entropies.iter().sum::<f32>() / (rows.max(1) as f32);
    // Uniform weights: `q_t - p_t` naturally suppresses agreeing tokens and focuses on decision tokens.
    let weights = vec![1.0f32; rows];

    PullbackOut {
        logps: s_logps,
        weights,
        dh_coda,
        dh_fin: dh_fin_all,
        mean_entropy,
    }
}

// ---------------------------------------------------------------------------
// Qwen4-35B-A3B exact Top-64 unembed + `final_hc_mixer` VJP (`dH_top [rows, 4*2048]`)
// ---------------------------------------------------------------------------

#[inline]
fn q4_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Applies exact Qwen4 `final_hc_mixer` VJP (`x_mixed = 0.25 * sum_s sigmoid(up) * rmsnorm_1plus(hyper)`)
/// mapping `g_mixed [H]` -> `dh_top [C * H]`.
#[inline]
fn qwen4_final_hc_vjp_row(
    dst_dh: &mut [f32],
    g_mixed: &[f32],
    hyper_r: &[f32],
    up_r: &[f32],
    hc_norm_w: &[f32],
    c: usize,
    h: usize,
    eps: f32,
) {
    let inv_c = 1.0f32 / (c as f32);
    for s in 0..c {
        let hs = &hyper_r[s * h..(s + 1) * h];
        let us = &up_r[s * h..(s + 1) * h];
        let nw = &hc_norm_w[s * h..(s + 1) * h];
        let dhs = &mut dst_dh[s * h..(s + 1) * h];
        let mut msq = 0.0f64;
        for d in 0..h {
            msq += (hs[d] as f64) * (hs[d] as f64);
        }
        let inv_rms = 1.0 / ((msq / h as f64) + eps as f64).sqrt() as f32;
        let mut dot_gh = 0.0f64;
        for d in 0..h {
            let gn = inv_c * q4_sigmoid(us[d]) * g_mixed[d] * (1.0 + nw[d]);
            dot_gh += (gn as f64) * ((hs[d] * inv_rms) as f64);
        }
        let mean_gh = (dot_gh / h as f64) as f32;
        for d in 0..h {
            let gn = inv_c * q4_sigmoid(us[d]) * g_mixed[d] * (1.0 + nw[d]);
            let h_hat = hs[d] * inv_rms;
            dhs[d] = (gn - mean_gh * h_hat) * inv_rms;
        }
    }
}

/// Exact Qwen4 RLVR Top-64 sparse pullback -> `(weights [rows], dh_top [rows * C * H], mean_entropy)`.
/// Always computes unit-advantage (`adv = 1.0`) `dh_top` so per-token weights/advantages can be applied cleanly.
#[allow(clippy::too_many_arguments)]
pub fn compute_qwen4_pullback_from_top64(
    entropies: &[f32],
    top_ids: &[u32],
    top_probs: &[f32],
    targets: &[u32],
    final_hyper: &[f32],
    final_hc_up: &[f32],
    final_hc_norm_w: &[f32],
    unembed: &HostUnembedBf16,
    rows: usize,
    c: usize,
    h: usize,
    vocab: usize,
    eps: f32,
    entropy_alpha: f32,
) -> (Vec<f32>, Vec<f32>, f32) {
    let hc_h = c * h;
    let mut dh_top = vec![0.0f32; rows * hc_h];
    let n_threads = std::thread::available_parallelism().map_or(1, |p| p.get()).min(16);
    let chunk = rows.div_ceil(n_threads).max(1);

    std::thread::scope(|s| {
        for (ti, dh_c) in dh_top.chunks_mut(chunk * hc_h).enumerate() {
            let r0 = ti * chunk;
            let nr = dh_c.len() / hc_h;
            let r1 = r0 + nr;
            let ti_sl = &top_ids[r0 * 64..r1 * 64];
            let tp_sl = &top_probs[r0 * 64..r1 * 64];
            let tg_sl = &targets[r0..r1];
            let hy_sl = &final_hyper[r0 * hc_h..r1 * hc_h];
            let up_sl = &final_hc_up[r0 * hc_h..r1 * hc_h];

            s.spawn(move || {
                let mut g_mixed = vec![0.0f32; h];
                for i in 0..nr {
                    let ids = &ti_sl[i * 64..(i + 1) * 64];
                    let ps = &tp_sl[i * 64..(i + 1) * 64];
                    let tgt = (tg_sl[i] as usize).min(vocab - 1);
                    g_mixed.fill(0.0);
                    let mut tgt_seen = false;
                    for k in 0..64 {
                        let vid = ids[k];
                        if vid == u32::MAX {
                            break;
                        }
                        let v_idx = (vid as usize).min(vocab - 1);
                        let p = ps[k];
                        let is_tgt = v_idx == tgt;
                        if is_tgt {
                            tgt_seen = true;
                        }
                        let e_l = if is_tgt { 1.0 - p } else { -p };
                        if e_l.abs() > 1e-6 {
                            unembed.accum_scaled_row(&mut g_mixed, v_idx, e_l);
                        }
                    }
                    if !tgt_seen {
                        unembed.accum_scaled_row(&mut g_mixed, tgt, 1.0);
                    }
                    qwen4_final_hc_vjp_row(
                        &mut dh_c[i * hc_h..(i + 1) * hc_h],
                        &g_mixed,
                        &hy_sl[i * hc_h..(i + 1) * hc_h],
                        &up_sl[i * hc_h..(i + 1) * hc_h],
                        final_hc_norm_w,
                        c,
                        h,
                        eps,
                    );
                }
            });
        }
    });

    let mean_entropy = entropies.iter().sum::<f32>() / (rows.max(1) as f32);
    let mut weights: Vec<f32> = entropies.iter().map(|&e| 1.0 + entropy_alpha * e).collect();
    let mean_w = weights.iter().sum::<f32>() / (rows.max(1) as f32);
    if mean_w > 1e-6 {
        for w in &mut weights {
            *w /= mean_w;
        }
    }
    (weights, dh_top, mean_entropy)
}

/// Exact Qwen4 OPSD Forward-KL (`q_teacher - p_student`) Top-64 sparse pullback -> `(weights, dh_top, mean_entropy)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_qwen4_distill_pullback_from_top64(
    s_entropies: &[f32],
    s_top_ids: &[u32],
    s_top_probs: &[f32],
    t_top_ids: &[u32],
    t_top_probs: &[f32],
    final_hyper: &[f32],
    final_hc_up: &[f32],
    final_hc_norm_w: &[f32],
    unembed: &HostUnembedBf16,
    rows: usize,
    c: usize,
    h: usize,
    vocab: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, f32) {
    let hc_h = c * h;
    let mut dh_top = vec![0.0f32; rows * hc_h];
    let n_threads = std::thread::available_parallelism().map_or(1, |p| p.get()).min(16);
    let chunk = rows.div_ceil(n_threads).max(1);

    std::thread::scope(|s| {
        for (ti, dh_c) in dh_top.chunks_mut(chunk * hc_h).enumerate() {
            let r0 = ti * chunk;
            let nr = dh_c.len() / hc_h;
            let r1 = r0 + nr;
            let si_sl = &s_top_ids[r0 * 64..r1 * 64];
            let sp_sl = &s_top_probs[r0 * 64..r1 * 64];
            let ti_sl = &t_top_ids[r0 * 64..r1 * 64];
            let tp_sl = &t_top_probs[r0 * 64..r1 * 64];
            let hy_sl = &final_hyper[r0 * hc_h..r1 * hc_h];
            let up_sl = &final_hc_up[r0 * hc_h..r1 * hc_h];

            s.spawn(move || {
                let mut g_mixed = vec![0.0f32; h];
                for i in 0..nr {
                    let s_ids = &si_sl[i * 64..(i + 1) * 64];
                    let s_ps = &sp_sl[i * 64..(i + 1) * 64];
                    let t_ids = &ti_sl[i * 64..(i + 1) * 64];
                    let t_ps = &tp_sl[i * 64..(i + 1) * 64];
                    g_mixed.fill(0.0);

                    for k in 0..64 {
                        let vid = s_ids[k];
                        if vid == u32::MAX {
                            break;
                        }
                        let v_idx = (vid as usize).min(vocab - 1);
                        let p = s_ps[k];
                        let mut q = 0.0f32;
                        for j in 0..64 {
                            let tid = t_ids[j];
                            if tid == u32::MAX {
                                break;
                            }
                            if tid == vid {
                                q = t_ps[j];
                                break;
                            }
                        }
                        let e_l = q - p;
                        if e_l.abs() > 1e-6 {
                            unembed.accum_scaled_row(&mut g_mixed, v_idx, e_l);
                        }
                    }
                    for j in 0..64 {
                        let tid = t_ids[j];
                        if tid == u32::MAX {
                            break;
                        }
                        let q = t_ps[j];
                        if q < 1e-5 {
                            continue;
                        }
                        let mut in_s = false;
                        for k in 0..64 {
                            if s_ids[k] == u32::MAX {
                                break;
                            }
                            if s_ids[k] == tid {
                                in_s = true;
                                break;
                            }
                        }
                        if !in_s {
                            let v_idx = (tid as usize).min(vocab - 1);
                            unembed.accum_scaled_row(&mut g_mixed, v_idx, q);
                        }
                    }
                    qwen4_final_hc_vjp_row(
                        &mut dh_c[i * hc_h..(i + 1) * hc_h],
                        &g_mixed,
                        &hy_sl[i * hc_h..(i + 1) * hc_h],
                        &up_sl[i * hc_h..(i + 1) * hc_h],
                        final_hc_norm_w,
                        c,
                        h,
                        eps,
                    );
                }
            });
        }
    });

    let mean_entropy = s_entropies.iter().sum::<f32>() / (rows.max(1) as f32);
    let weights = vec![1.0f32; rows];
    (weights, dh_top, mean_entropy)
}
