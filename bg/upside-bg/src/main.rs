//! CLI entrypoint for `upside-bg` (Tier 2 & Tier 3 Periodic CRQS CG-BG on Burn 0.22 WGPU / Flex).
//!
//! Subcommands:
//!   upside-bg train-sample       <input.json> <output.json> [--backend wgpu|flex]
//!   upside-bg train-sample-tier3 <input.json> <output.json> [--backend wgpu|flex]

use burn::prelude::Device;
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use upside_bg::geometry::{
    fasta_to_aa_tokens, flatten_coords, radius_of_gyration, BackboneTemplate, Vec3,
};
use upside_bg::oracle::UpsideOracle;
use upside_bg::trainer::{
    importance_reweight, sample_flow, sample_tier3_flow, select_multitemp_seeds,
    systematic_resample, train_mle, train_tier3_mle, ProteinTorsionDataset, Tier3TrainConfig,
    TrainConfig,
};

#[derive(Deserialize)]
struct Tier2CliInput {
    #[serde(default)]
    ref_coords: Option<Vec<Vec3>>,
    traj_coords: Vec<Vec<Vec3>>,
    libupside_path: PathBuf,
    up_config_path: PathBuf,
    temperature: f32,
    n_samples: usize,
    n_seeds_out: usize,
    #[serde(default)]
    replica_temperatures: Option<Vec<f32>>,
    #[serde(default = "default_epochs")]
    epochs: usize,
    #[serde(default = "default_hidden")]
    hidden_dim: usize,
    #[serde(default = "default_layers")]
    n_layers: usize,
    #[serde(default = "default_bins")]
    n_bins: usize,
    #[serde(default = "default_clip")]
    clip_fraction: f64,
    #[serde(default = "default_lr")]
    learning_rate: f64,
    #[serde(default = "default_wd")]
    weight_decay: f32,
    #[serde(default = "default_noise")]
    train_noise_std: f32,
    #[serde(default = "default_seed")]
    seed: u64,
}

#[derive(Deserialize)]
struct Tier3TrainProtein {
    fasta: String,
    traj_coords: Vec<Vec<Vec3>>,
}

#[derive(Deserialize)]
struct Tier3CliInput {
    train_proteins: Vec<Tier3TrainProtein>,
    target_fasta: String,
    /// Optional target ensemble frames for equilibrium bond/angle template; falls back to
    /// idealized Engh-Huber geometry when omitted (true zero-shot from FASTA!).
    #[serde(default)]
    target_template_coords: Option<Vec<Vec<Vec3>>>,
    libupside_path: PathBuf,
    up_config_path: PathBuf,
    temperature: f32,
    n_samples: usize,
    n_seeds_out: usize,
    #[serde(default)]
    replica_temperatures: Option<Vec<f32>>,
    #[serde(default = "default_t3_epochs")]
    epochs: usize,
    #[serde(default = "default_d_model")]
    d_model: usize,
    #[serde(default = "default_n_heads")]
    n_heads: usize,
    #[serde(default = "default_ff_dim")]
    ff_dim: usize,
    #[serde(default = "default_t3_layers")]
    n_layers: usize,
    #[serde(default = "default_bins")]
    n_bins: usize,
    #[serde(default = "default_clip")]
    clip_fraction: f64,
    #[serde(default = "default_lr")]
    learning_rate: f64,
    #[serde(default = "default_wd")]
    weight_decay: f32,
    #[serde(default = "default_noise")]
    train_noise_std: f32,
    #[serde(default = "default_seed")]
    seed: u64,
}

fn default_epochs() -> usize {
    80
}
fn default_t3_epochs() -> usize {
    40
}
fn default_hidden() -> usize {
    128
}
fn default_layers() -> usize {
    6
}
fn default_t3_layers() -> usize {
    4
}
fn default_d_model() -> usize {
    64
}
fn default_n_heads() -> usize {
    4
}
fn default_ff_dim() -> usize {
    128
}
fn default_bins() -> usize {
    8
}
fn default_clip() -> f64 {
    0.01
}
fn default_lr() -> f64 {
    2e-3
}
fn default_wd() -> f32 {
    1e-4
}
fn default_noise() -> f32 {
    0.04
}
fn default_seed() -> u64 {
    42
}

#[derive(Serialize)]
struct CliOutput {
    tier: String,
    backend: String,
    n_res: usize,
    torsion_dim: usize,
    initial_nll: f32,
    final_nll: f32,
    best_val_nll: f32,
    train_seconds: f64,
    sample_seconds: f64,
    ess: f64,
    ess_fraction: f64,
    ess_raw: f64,
    ess_fraction_raw: f64,
    n_clipped: usize,
    mean_energy_raw: f64,
    mean_energy_reweighted: f64,
    min_energy: f32,
    seed_energies: Vec<f32>,
    seed_rg: Vec<f32>,
    seed_coords: Vec<Vec<Vec3>>,
    /// Full sample diagnostics for JS divergence, PMF error, and §4.3 simulation-free reweighting
    sampled_torsions: Vec<Vec<f32>>,
    sample_energies: Vec<f32>,
    sample_log_q: Vec<f32>,
    normalized_weights: Vec<f64>,
}

fn score_reweight_and_select(
    tier: &str,
    backend_name: &str,
    tmpl: &BackboneTemplate,
    libupside_path: &PathBuf,
    up_config_path: &PathBuf,
    sampled_torsions: Vec<Vec<f32>>,
    log_q: Vec<f32>,
    temperature: f32,
    clip_fraction: f64,
    n_seeds_out: usize,
    replica_temperatures: &Option<Vec<f32>>,
    seed: u64,
    initial_nll: f32,
    final_nll: f32,
    best_val_nll: f32,
    train_seconds: f64,
    sample_seconds: f64,
) -> Result<CliOutput, String> {
    let mut oracle = UpsideOracle::open(libupside_path, up_config_path, tmpl.n_res * 3)?;

    let mut all_coords: Vec<Vec<Vec3>> = Vec::with_capacity(sampled_torsions.len());
    let mut energies: Vec<f32> = Vec::with_capacity(sampled_torsions.len());
    let mut rgs: Vec<f32> = Vec::with_capacity(sampled_torsions.len());

    for abs_t in &sampled_torsions {
        let coords = tmpl.abs_torsions_to_coords(abs_t);
        let flat = flatten_coords(&coords);
        let e = oracle.energy(&flat)?;
        rgs.push(radius_of_gyration(&coords));
        energies.push(e);
        all_coords.push(coords);
    }

    let rw = importance_reweight(&energies, &log_q, temperature, clip_fraction);

    // Boltzmann-weighted importance resampling (multi-T when replica_temperatures provided!)
    let seed_indices = if let Some(temps) = replica_temperatures {
        select_multitemp_seeds(&energies, &log_q, temps, clip_fraction, seed + 2000)
    } else {
        systematic_resample(&rw.normalized_weights, n_seeds_out, seed + 2000)
    };

    let seed_coords: Vec<Vec<Vec3>> = seed_indices
        .iter()
        .map(|&i| all_coords[i].clone())
        .collect();
    let seed_energies: Vec<f32> = seed_indices.iter().map(|&i| energies[i]).collect();
    let seed_rg: Vec<f32> = seed_indices.iter().map(|&i| rgs[i]).collect();
    let min_energy = energies
        .iter()
        .copied()
        .filter(|e| e.is_finite())
        .fold(f32::INFINITY, f32::min);

    Ok(CliOutput {
        tier: tier.to_string(),
        backend: backend_name.to_string(),
        n_res: tmpl.n_res,
        torsion_dim: tmpl.torsion_dim(),
        initial_nll,
        final_nll,
        best_val_nll,
        train_seconds,
        sample_seconds,
        ess: rw.ess,
        ess_fraction: rw.ess_fraction,
        ess_raw: rw.ess_raw,
        ess_fraction_raw: rw.ess_fraction_raw,
        n_clipped: rw.n_clipped,
        mean_energy_raw: rw.mean_energy_raw,
        mean_energy_reweighted: rw.mean_energy_reweighted,
        min_energy,
        seed_energies,
        seed_rg,
        seed_coords,
        sampled_torsions,
        sample_energies: energies,
        sample_log_q: log_q,
        normalized_weights: rw.normalized_weights,
    })
}

fn run_tier2(backend_name: &str, input: &Tier2CliInput, device: &Device) -> Result<CliOutput, String> {
    // Equilibrium-averaged bond lengths, bond angles, and circular-mean omegas
    let tmpl = if !input.traj_coords.is_empty() {
        BackboneTemplate::from_ensemble(&input.traj_coords)
    } else if let Some(ref_c) = &input.ref_coords {
        BackboneTemplate::from_backbone_coords(ref_c)
    } else {
        return Err("Either traj_coords or ref_coords must be non-empty".to_string());
    };

    let dataset: Vec<Vec<f32>> = input
        .traj_coords
        .iter()
        .map(|frame| tmpl.coords_to_abs_torsions(frame))
        .collect();

    let cfg = TrainConfig {
        hidden_dim: input.hidden_dim,
        n_layers: input.n_layers,
        n_bins: input.n_bins,
        epochs: input.epochs,
        batch_size: 32,
        learning_rate: input.learning_rate,
        weight_decay: input.weight_decay,
        train_noise_std: input.train_noise_std,
        seed: input.seed,
    };

    let t0 = Instant::now();
    let (model, summary) = train_mle(&dataset, &cfg, device);
    let train_seconds = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let (sampled_torsions, log_q) = sample_flow(&model, input.n_samples, input.seed + 1000, device);
    let sample_seconds = t1.elapsed().as_secs_f64();

    score_reweight_and_select(
        "tier2",
        backend_name,
        &tmpl,
        &input.libupside_path,
        &input.up_config_path,
        sampled_torsions,
        log_q,
        input.temperature,
        input.clip_fraction,
        input.n_seeds_out,
        &input.replica_temperatures,
        input.seed,
        summary.initial_nll,
        summary.final_nll,
        summary.best_val_nll,
        train_seconds,
        sample_seconds,
    )
}

fn run_tier3(backend_name: &str, input: &Tier3CliInput, device: &Device) -> Result<CliOutput, String> {
    let mut corpus = Vec::with_capacity(input.train_proteins.len());
    for tp in &input.train_proteins {
        let tokens = fasta_to_aa_tokens(&tp.fasta);
        let tmpl = BackboneTemplate::from_ensemble(&tp.traj_coords);
        if tokens.len() != tmpl.n_res {
            return Err(format!(
                "FASTA length {} != coordinate n_res {}",
                tokens.len(),
                tmpl.n_res
            ));
        }
        let abs_rows: Vec<Vec<f32>> = tp
            .traj_coords
            .iter()
            .map(|f| tmpl.coords_to_abs_torsions(f))
            .collect();
        corpus.push(ProteinTorsionDataset::from_interleaved(tokens, &abs_rows));
    }

    let target_tokens = fasta_to_aa_tokens(&input.target_fasta);
    let target_tmpl = match &input.target_template_coords {
        Some(frames) if !frames.is_empty() => BackboneTemplate::from_ensemble(frames),
        _ => BackboneTemplate::idealized(target_tokens.len()),
    };

    let cfg = Tier3TrainConfig {
        d_model: input.d_model,
        n_heads: input.n_heads,
        ff_dim: input.ff_dim,
        n_layers: input.n_layers,
        n_bins: input.n_bins,
        epochs: input.epochs,
        batch_size: 32,
        learning_rate: input.learning_rate,
        weight_decay: input.weight_decay,
        train_noise_std: input.train_noise_std,
        seed: input.seed,
    };

    let t0 = Instant::now();
    let (model, summary) = train_tier3_mle(&corpus, &cfg, device);
    let train_seconds = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let (sampled_torsions, log_q) = sample_tier3_flow(
        &model,
        &target_tokens,
        input.n_samples,
        input.seed + 1000,
        device,
    );
    let sample_seconds = t1.elapsed().as_secs_f64();

    score_reweight_and_select(
        "tier3",
        backend_name,
        &target_tmpl,
        &input.libupside_path,
        &input.up_config_path,
        sampled_torsions,
        log_q,
        input.temperature,
        input.clip_fraction,
        input.n_seeds_out,
        &input.replica_temperatures,
        input.seed,
        summary.initial_nll,
        summary.final_nll,
        summary.best_val_nll,
        train_seconds,
        sample_seconds,
    )
}

fn select_device(backend: &str) -> (&'static str, Device) {
    match backend {
        "flex" | "ndarray" | "cpu" => ("flex", Device::flex()),
        "wgpu" => {
            #[cfg(feature = "wgpu")]
            {
                ("wgpu", Device::wgpu(Default::default()))
            }
            #[cfg(not(feature = "wgpu"))]
            {
                eprintln!("ERROR: wgpu feature not enabled at compile time");
                std::process::exit(1);
            }
        }
        other => {
            eprintln!("ERROR: unsupported backend: {other}");
            std::process::exit(2);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 || (args[1] != "train-sample" && args[1] != "train-sample-tier3") {
        eprintln!(
            "Usage: upside-bg <train-sample|train-sample-tier3> <input.json> <output.json> [--backend wgpu|flex]"
        );
        std::process::exit(2);
    }
    let cmd = args[1].as_str();
    let in_path = &args[2];
    let out_path = &args[3];
    let mut backend = "wgpu";
    for i in 4..args.len() {
        if args[i] == "--backend" && i + 1 < args.len() {
            backend = args[i + 1].as_str();
        }
    }

    let raw = fs::read_to_string(in_path).expect("failed to read input json");
    let (label, device) = select_device(backend);

    let res = if cmd == "train-sample" {
        let input: Tier2CliInput = serde_json::from_str(&raw).expect("failed to parse tier2 input json");
        run_tier2(label, &input, &device)
    } else {
        let input: Tier3CliInput = serde_json::from_str(&raw).expect("failed to parse tier3 input json");
        run_tier3(label, &input, &device)
    };

    match res {
        Ok(out) => {
            let json = serde_json::to_string_pretty(&out).unwrap();
            fs::write(out_path, &json).expect("failed to write output json");
            println!(
                "{{\"status\":\"ok\",\"tier\":\"{}\",\"backend\":\"{}\",\"initial_nll\":{:.3},\"final_nll\":{:.3},\"ess\":{:.2},\"ess_raw\":{:.2},\"min_energy\":{:.2},\"train_s\":{:.2}}}",
                out.tier, out.backend, out.initial_nll, out.final_nll, out.ess, out.ess_raw, out.min_energy, out.train_seconds
            );
        }
        Err(e) => {
            eprintln!("ERROR: {e}");
            std::process::exit(1);
        }
    }
}
