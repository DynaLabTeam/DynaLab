//! Tier 2 & Tier 3 MLE trainers on Burn 0.22 `device.autodiff()`, Chen et al. (arXiv:2602.10637)
//! clipped Boltzmann importance reweighting (Algorithm 3 & Appendix G.2), and systematic resampling.

use burn::optim::{AdamWConfig, GradientsParams};
use burn::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

use crate::flow::{
    interleave_psi_phi, TorsionalFlow, TorsionalFlowConfig, TransferableTorsionalFlow,
    TransferableTorsionalFlowConfig,
};
use crate::geometry::wrap_angle;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_bins: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub weight_decay: f32,
    /// Small periodic angular smoothing noise (radians) applied during MLE training
    /// to prevent spline spike overfitting on finite MD trajectories.
    pub train_noise_std: f32,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 128,
            n_layers: 6,
            n_bins: 8,
            epochs: 80,
            batch_size: 32,
            learning_rate: 2e-3,
            weight_decay: 1e-4,
            train_noise_std: 0.04,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tier3TrainConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub ff_dim: usize,
    pub n_layers: usize,
    pub n_bins: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub weight_decay: f32,
    pub train_noise_std: f32,
    pub seed: u64,
}

impl Default for Tier3TrainConfig {
    fn default() -> Self {
        Self {
            d_model: 64,
            n_heads: 4,
            ff_dim: 128,
            n_layers: 4,
            n_bins: 8,
            epochs: 40,
            batch_size: 32,
            learning_rate: 2e-3,
            weight_decay: 1e-4,
            train_noise_std: 0.04,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainSummary {
    pub initial_nll: f32,
    pub final_nll: f32,
    pub best_val_nll: f32,
    pub n_samples: usize,
    pub dim: usize,
}

#[inline]
fn cosine_lr(base_lr: f64, epoch: usize, total_epochs: usize) -> f64 {
    if total_epochs <= 1 {
        return base_lr;
    }
    let min_lr = base_lr * 0.05;
    let progress = (epoch as f64) / ((total_epochs - 1) as f64);
    min_lr + 0.5 * (base_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
}

fn eval_tier2_nll(model: &TorsionalFlow, dataset: &[Vec<f32>], indices: &[usize], device: &Device) -> f32 {
    if indices.is_empty() {
        return f32::NAN;
    }
    let dim = dataset[0].len();
    let eval_model = model.clone().to_device(device);
    let mut flat = Vec::with_capacity(indices.len() * dim);
    for &idx in indices {
        flat.extend_from_slice(&dataset[idx]);
    }
    let x = Tensor::<1>::from_floats(flat.as_slice(), device).reshape([indices.len(), dim]);
    eval_model
        .nll_loss(x)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap()[0]
}

/// Fit a Tier 2 Circular RQS `TorsionalFlow` via MLE on `[-pi, pi]^D` with AdamW, cosine LR,
/// 90/10 train/val split, and best-validation checkpointing.
pub fn train_mle(
    dataset: &[Vec<f32>],
    cfg: &TrainConfig,
    base_device: &Device,
) -> (TorsionalFlow, TrainSummary) {
    assert!(!dataset.is_empty(), "MLE dataset must not be empty");
    let n = dataset.len();
    let dim = dataset[0].len();

    let ad_device = base_device.clone().autodiff();
    let mut model = TorsionalFlowConfig::new(dim)
        .with_hidden_dim(cfg.hidden_dim)
        .with_n_layers(cfg.n_layers)
        .with_n_bins(cfg.n_bins)
        .init(&ad_device);
    let mut optim = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .init();
    let mut rng = StdRng::seed_from_u64(cfg.seed);

    let mut all_indices: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.gen_range(0..=i);
        all_indices.swap(i, j);
    }

    let (mut train_indices, val_indices) = if n >= 20 {
        let n_val = (n / 10).max(2);
        let split = n - n_val;
        (all_indices[..split].to_vec(), all_indices[split..].to_vec())
    } else {
        (all_indices.clone(), Vec::new())
    };

    let n_train = train_indices.len();
    let batch_sz = cfg.batch_size.min(n_train).max(1);
    let mut initial_nll = f32::NAN;
    let mut final_nll = f32::NAN;
    let mut best_val_nll = f32::INFINITY;
    let mut best_eval_model: Option<TorsionalFlow> = None;

    for epoch in 0..cfg.epochs {
        for i in (1..n_train).rev() {
            let j = rng.gen_range(0..=i);
            train_indices.swap(i, j);
        }

        let lr = cosine_lr(cfg.learning_rate, epoch, cfg.epochs);
        let mut epoch_loss_sum = 0.0f32;
        let mut n_batches = 0usize;

        for start in (0..n_train).step_by(batch_sz) {
            let end = (start + batch_sz).min(n_train);
            let cur_b = end - start;
            let mut flat = Vec::with_capacity(cur_b * dim);
            for &idx in &train_indices[start..end] {
                if cfg.train_noise_std > 0.0 {
                    for &ang in &dataset[idx] {
                        let eps: f32 = rng.sample(StandardNormal);
                        flat.push(wrap_angle(ang + eps * cfg.train_noise_std));
                    }
                } else {
                    flat.extend_from_slice(&dataset[idx]);
                }
            }

            let x = Tensor::<1>::from_floats(flat.as_slice(), &ad_device).reshape([cur_b, dim]);
            let loss = model.nll_loss(x);
            let loss_val = loss.clone().into_data().try_to_vec::<f32>().unwrap()[0];

            let grads = loss.backward();
            let grads_params = GradientsParams::from_grads(grads, &model);
            model = optim.step(lr, model, grads_params);

            epoch_loss_sum += loss_val;
            n_batches += 1;
        }

        let mean_nll = epoch_loss_sum / (n_batches as f32);
        if epoch == 0 {
            initial_nll = mean_nll;
        }
        final_nll = mean_nll;

        if !val_indices.is_empty() {
            let val_nll = eval_tier2_nll(&model, dataset, &val_indices, base_device);
            if val_nll.is_finite() && val_nll < best_val_nll {
                best_val_nll = val_nll;
                best_eval_model = Some(model.clone().to_device(base_device));
            }
        }
    }

    let eval_model = best_eval_model.unwrap_or_else(|| model.to_device(base_device));
    if !best_val_nll.is_finite() {
        best_val_nll = final_nll;
    }
    (
        eval_model,
        TrainSummary {
            initial_nll,
            final_nll,
            best_val_nll,
            n_samples: n,
            dim,
        },
    )
}

/// Draw `n_samples` independent torsional conformations from Uniform`[-pi, pi]^D` base prior
/// and compute their exact torus log-densities `log q_theta(u)`.
pub fn sample_flow(
    model: &TorsionalFlow,
    n_samples: usize,
    seed: u64,
    device: &Device,
) -> (Vec<Vec<f32>>, Vec<f32>) {
    let dim = model.dim();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut z_flat = Vec::with_capacity(n_samples * dim);
    for _ in 0..(n_samples * dim) {
        let u: f32 = rng.gen_range(-PI..PI);
        z_flat.push(u);
    }

    let z = Tensor::<1>::from_floats(z_flat.as_slice(), device).reshape([n_samples, dim]);
    let (u_tensor, log_q_tensor) = model.sample_from_z(z);

    let u_flat = u_tensor.into_data().try_to_vec::<f32>().unwrap();
    let log_q = log_q_tensor.into_data().try_to_vec::<f32>().unwrap();

    let samples: Vec<Vec<f32>> = (0..n_samples)
        .map(|i| u_flat[i * dim..(i + 1) * dim].to_vec())
        .collect();
    (samples, log_q)
}

/// Training trajectory for one protein in a Tier 3 multi-protein corpus.
#[derive(Debug, Clone)]
pub struct ProteinTorsionDataset {
    pub aa_tokens: Vec<i64>,       // length N_res
    pub psi_frames: Vec<Vec<f32>>, // [N_frames][N_res - 1]
    pub phi_frames: Vec<Vec<f32>>, // [N_frames][N_res - 1]
}

impl ProteinTorsionDataset {
    pub fn from_interleaved(aa_tokens: Vec<i64>, interleaved: &[Vec<f32>]) -> Self {
        let l = aa_tokens.len() - 1;
        let mut psi_frames = Vec::with_capacity(interleaved.len());
        let mut phi_frames = Vec::with_capacity(interleaved.len());
        for row in interleaved {
            assert_eq!(row.len(), 2 * l);
            let mut psi = Vec::with_capacity(l);
            let mut phi = Vec::with_capacity(l);
            for r in 0..l {
                psi.push(row[2 * r]);
                phi.push(row[2 * r + 1]);
            }
            psi_frames.push(psi);
            phi_frames.push(phi);
        }
        Self {
            aa_tokens,
            psi_frames,
            phi_frames,
        }
    }
}

/// Fit ONE Tier 3 `TransferableTorsionalFlow` jointly across multiple proteins of arbitrary chain lengths.
pub fn train_tier3_mle(
    corpus: &[ProteinTorsionDataset],
    cfg: &Tier3TrainConfig,
    base_device: &Device,
) -> (TransferableTorsionalFlow, TrainSummary) {
    assert!(!corpus.is_empty(), "Tier 3 training corpus must not be empty");
    let ad_device = base_device.clone().autodiff();
    let mut model = TransferableTorsionalFlowConfig::new()
        .with_d_model(cfg.d_model)
        .with_n_heads(cfg.n_heads)
        .with_ff_dim(cfg.ff_dim)
        .with_n_layers(cfg.n_layers)
        .with_n_bins(cfg.n_bins)
        .init(&ad_device);
    let mut optim = AdamWConfig::new()
        .with_weight_decay(cfg.weight_decay)
        .init();
    let mut rng = StdRng::seed_from_u64(cfg.seed);

    let total_frames: usize = corpus.iter().map(|p| p.psi_frames.len()).sum();
    let mut initial_nll = f32::NAN;
    let mut final_nll = f32::NAN;

    // Pre-build per-protein index buffers
    let mut prot_indices: Vec<Vec<usize>> = corpus
        .iter()
        .map(|p| (0..p.psi_frames.len()).collect())
        .collect();

    for epoch in 0..cfg.epochs {
        let lr = cosine_lr(cfg.learning_rate, epoch, cfg.epochs);
        let mut epoch_loss_sum = 0.0f32;
        let mut n_batches = 0usize;

        for (p_idx, prot) in corpus.iter().enumerate() {
            let n = prot.psi_frames.len();
            if n == 0 {
                continue;
            }
            let l = prot.aa_tokens.len() - 1;
            let n_res = prot.aa_tokens.len();
            let idxs = &mut prot_indices[p_idx];
            for i in (1..n).rev() {
                let j = rng.gen_range(0..=i);
                idxs.swap(i, j);
            }

            let bsz = cfg.batch_size.min(n).max(1);
            for start in (0..n).step_by(bsz) {
                let end = (start + bsz).min(n);
                let cur_b = end - start;

                let mut aa_flat = Vec::with_capacity(cur_b * n_res);
                let mut psi_flat = Vec::with_capacity(cur_b * l);
                let mut phi_flat = Vec::with_capacity(cur_b * l);
                for &fi in &idxs[start..end] {
                    aa_flat.extend_from_slice(&prot.aa_tokens);
                    if cfg.train_noise_std > 0.0 {
                        for &ang in &prot.psi_frames[fi] {
                            let eps: f32 = rng.sample(StandardNormal);
                            psi_flat.push(wrap_angle(ang + eps * cfg.train_noise_std));
                        }
                        for &ang in &prot.phi_frames[fi] {
                            let eps: f32 = rng.sample(StandardNormal);
                            phi_flat.push(wrap_angle(ang + eps * cfg.train_noise_std));
                        }
                    } else {
                        psi_flat.extend_from_slice(&prot.psi_frames[fi]);
                        phi_flat.extend_from_slice(&prot.phi_frames[fi]);
                    }
                }

                let aa = Tensor::<1, Int>::from_ints(aa_flat.as_slice(), &ad_device)
                    .reshape([cur_b, n_res]);
                let psi = Tensor::<1>::from_floats(psi_flat.as_slice(), &ad_device)
                    .reshape([cur_b, l]);
                let phi = Tensor::<1>::from_floats(phi_flat.as_slice(), &ad_device)
                    .reshape([cur_b, l]);

                let loss = model.nll_loss(aa, psi, phi);
                let loss_val = loss.clone().into_data().try_to_vec::<f32>().unwrap()[0];

                let grads = loss.backward();
                let grads_params = GradientsParams::from_grads(grads, &model);
                model = optim.step(lr, model, grads_params);

                epoch_loss_sum += loss_val;
                n_batches += 1;
            }
        }

        let mean_nll = epoch_loss_sum / (n_batches.max(1) as f32);
        if epoch == 0 {
            initial_nll = mean_nll;
        }
        final_nll = mean_nll;
    }

    let eval_model = model.to_device(base_device);
    (
        eval_model,
        TrainSummary {
            initial_nll,
            final_nll,
            best_val_nll: final_nll,
            n_samples: total_frames,
            dim: 0, // variable length across proteins
        },
    )
}

/// Sample `n_samples` conformations from a Tier 3 `TransferableTorsionalFlow` for any target
/// sequence `aa_tokens` (length `N_res`), returning interleaved `[psi_0, phi_1, ...]` & exact `log_q`.
pub fn sample_tier3_flow(
    model: &TransferableTorsionalFlow,
    aa_tokens: &[i64],
    n_samples: usize,
    seed: u64,
    device: &Device,
) -> (Vec<Vec<f32>>, Vec<f32>) {
    let n_res = aa_tokens.len();
    assert!(n_res >= 3);
    let l = n_res - 1;
    let dim = 2 * l;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut aa_flat = Vec::with_capacity(n_samples * n_res);
    let mut z_psi_flat = Vec::with_capacity(n_samples * l);
    let mut z_phi_flat = Vec::with_capacity(n_samples * l);

    for _ in 0..n_samples {
        aa_flat.extend_from_slice(aa_tokens);
        for _ in 0..l {
            z_psi_flat.push(rng.gen_range(-PI..PI));
            z_phi_flat.push(rng.gen_range(-PI..PI));
        }
    }

    let aa = Tensor::<1, Int>::from_ints(aa_flat.as_slice(), device).reshape([n_samples, n_res]);
    let z_psi = Tensor::<1>::from_floats(z_psi_flat.as_slice(), device).reshape([n_samples, l]);
    let z_phi = Tensor::<1>::from_floats(z_phi_flat.as_slice(), device).reshape([n_samples, l]);

    let (u_psi, u_phi, log_q_t) = model.sample_from_z(aa, z_psi, z_phi);
    let u_interleaved = interleave_psi_phi(u_psi, u_phi);

    let u_flat = u_interleaved.into_data().try_to_vec::<f32>().unwrap();
    let log_q = log_q_t.into_data().try_to_vec::<f32>().unwrap();

    let samples: Vec<Vec<f32>> = (0..n_samples)
        .map(|i| u_flat[i * dim..(i + 1) * dim].to_vec())
        .collect();
    (samples, log_q)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReweightStats {
    pub normalized_weights: Vec<f64>,
    pub ess: f64,
    pub ess_fraction: f64,
    pub ess_raw: f64,
    pub ess_fraction_raw: f64,
    pub n_clipped: usize,
    pub mean_energy_raw: f64,
    pub mean_energy_reweighted: f64,
}

fn normalize_and_ess(log_w: &[f64]) -> (Vec<f64>, f64) {
    let max_lw = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let raw_w: Vec<f64> = log_w
        .iter()
        .map(|&lw| if lw.is_finite() { (lw - max_lw).exp() } else { 0.0 })
        .collect();
    let sum_w: f64 = raw_w.iter().sum::<f64>().max(1e-300);
    let norm_w: Vec<f64> = raw_w.iter().map(|&w| w / sum_w).collect();
    let sum_w2: f64 = norm_w.iter().map(|&w| w * w).sum::<f64>().max(1e-300);
    let ess = 1.0 / sum_w2;
    (norm_w, ess)
}

/// Compute exact Boltzmann importance weights `w_i \propto exp(-beta * U_i - log q_i)`
/// with Chen et al. (arXiv:2602.10637, Algorithm 3 & Appendix G.2) top-`clip_fraction`
/// log-weight clipping (discarding top `floor(clip_fraction * N)` outlier weights).
pub fn importance_reweight(
    energies: &[f32],
    log_q: &[f32],
    temperature: f32,
    clip_fraction: f64,
) -> ReweightStats {
    assert_eq!(energies.len(), log_q.len());
    let n = energies.len();
    assert!(n > 0);
    let beta = 1.0f64 / (temperature as f64);

    let log_w: Vec<f64> = energies
        .iter()
        .zip(log_q.iter())
        .map(|(&u, &lq)| {
            if u.is_finite() && lq.is_finite() {
                -beta * (u as f64) - (lq as f64)
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();

    // 1) Unclipped (0% clip) baseline ESS
    let (norm_w_raw, ess_raw) = normalize_and_ess(&log_w);

    // 2) Top-k% log-weight clipping (discarding largest outlier log-weights per Appendix G.2)
    let mut finite_idx: Vec<usize> = (0..n).filter(|&i| log_w[i].is_finite()).collect();
    let n_clip = if clip_fraction > 0.0 && finite_idx.len() > 2 {
        ((clip_fraction * (finite_idx.len() as f64)).floor() as usize)
            .min(finite_idx.len().saturating_sub(2))
    } else {
        0
    };

    let (norm_w, ess) = if n_clip > 0 {
        finite_idx.sort_by(|&a, &b| log_w[a].partial_cmp(&log_w[b]).unwrap());
        let mut clipped_lw = log_w.clone();
        for &drop_i in &finite_idx[(finite_idx.len() - n_clip)..] {
            clipped_lw[drop_i] = f64::NEG_INFINITY;
        }
        normalize_and_ess(&clipped_lw)
    } else {
        (norm_w_raw, ess_raw)
    };

    let n_eff_total = (n - n_clip).max(1) as f64;
    let mean_raw = energies.iter().map(|&e| e as f64).sum::<f64>() / (n as f64);
    let mean_rew: f64 = energies
        .iter()
        .zip(norm_w.iter())
        .map(|(&e, &w)| (e as f64) * w)
        .sum();

    ReweightStats {
        normalized_weights: norm_w,
        ess,
        ess_fraction: ess / n_eff_total,
        ess_raw,
        ess_fraction_raw: ess_raw / (n as f64),
        n_clipped: n_clip,
        mean_energy_raw: mean_raw,
        mean_energy_reweighted: mean_rew,
    }
}

/// Low-variance systematic importance resampling of `k` sample indices from normalized weights.
pub fn systematic_resample(weights: &[f64], k: usize, seed: u64) -> Vec<usize> {
    if k == 0 || weights.is_empty() {
        return Vec::new();
    }
    let mut rng = StdRng::seed_from_u64(seed);
    let u0: f64 = rng.gen::<f64>() / (k as f64);
    let mut out = Vec::with_capacity(k);
    let mut cdf = weights[0];
    let mut idx = 0usize;
    for j in 0..k {
        let target = u0 + (j as f64) / (k as f64);
        while target > cdf && idx + 1 < weights.len() {
            idx += 1;
            cdf += weights[idx];
        }
        out.push(idx);
    }
    out
}

/// Select one Boltzmann-resampled seed per T-REMD replica temperature `T_k` using exact
/// multi-temperature importance reweighting `w_i(T_k) \propto exp(-U_i / T_k - log q_i)`.
/// Masks previously selected indices in log-space before softmax normalization so replicas
/// receive distinct conformations even when unmasked ESS is small.
pub fn select_multitemp_seeds(
    energies: &[f32],
    log_q: &[f32],
    replica_temperatures: &[f32],
    clip_fraction: f64,
    seed: u64,
) -> Vec<usize> {
    let n = energies.len();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut chosen = Vec::with_capacity(replica_temperatures.len());

    for &temp in replica_temperatures {
        let beta = 1.0f64 / (temp as f64);
        let mut log_w: Vec<f64> = energies
            .iter()
            .zip(log_q.iter())
            .map(|(&u, &lq)| {
                if u.is_finite() && lq.is_finite() {
                    -beta * (u as f64) - (lq as f64)
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();

        // Apply top-clip_fraction log-weight clipping first
        let mut finite_idx: Vec<usize> = (0..n).filter(|&i| log_w[i].is_finite()).collect();
        let n_clip = if clip_fraction > 0.0 && finite_idx.len() > 2 {
            ((clip_fraction * (finite_idx.len() as f64)).floor() as usize)
                .min(finite_idx.len().saturating_sub(2))
        } else {
            0
        };
        if n_clip > 0 {
            finite_idx.sort_by(|&a, &b| log_w[a].partial_cmp(&log_w[b]).unwrap());
            for &drop_i in &finite_idx[(finite_idx.len() - n_clip)..] {
                log_w[drop_i] = f64::NEG_INFINITY;
            }
        }

        // Mask already-selected replica seeds in log-space if remaining finite candidates exist
        let remaining_finite = (0..n)
            .filter(|&i| log_w[i].is_finite() && !chosen.contains(&i))
            .count();
        if remaining_finite > 0 {
            for &prev in &chosen {
                log_w[prev] = f64::NEG_INFINITY;
            }
        }

        let (weights, _) = normalize_and_ess(&log_w);
        let u: f64 = rng.gen();
        let mut cdf = 0.0;
        let mut pick = weights.len() - 1;
        for (i, &w) in weights.iter().enumerate() {
            cdf += w;
            if u <= cdf {
                pick = i;
                break;
            }
        }
        chosen.push(pick);
    }
    chosen
}
