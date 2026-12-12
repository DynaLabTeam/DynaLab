//! Test #17: TAB geometry round-trip (single-frame, ensemble, idealized), Tier 2 & Tier 3
//! Circular RQS torus flow invertibility, exact analytical vs. numerical Jacobian log|det J|,
//! Chen et al. (arXiv:2602.10637) 1%-clipped reweighting, and WGPU vs. Flex CPU parity.

use burn::prelude::*;
use std::f32::consts::PI;

#[cfg(feature = "wgpu")]
use upside_bg::flow::TorsionalFlowConfig;
use upside_bg::flow::TransferableTorsionalFlowConfig;
use upside_bg::geometry::{
    fasta_to_aa_tokens, place_nerf, raw_rmsd, wrap_angle, BackboneTemplate, Vec3,
};
use upside_bg::trainer::{
    importance_reweight, sample_tier3_flow, select_multitemp_seeds, train_mle, train_tier3_mle,
    ProteinTorsionDataset, Tier3TrainConfig, TrainConfig,
};

fn make_synthetic_backbone(n_res: usize, phase: f32) -> Vec<Vec3> {
    let mut coords: Vec<Vec3> = Vec::with_capacity(3 * n_res);
    coords.push([0.0, 0.0, 0.0]);
    coords.push([1.453, 0.0, 0.0]);
    let ang_nca_c = 109.5f32.to_radians();
    coords.push([
        1.453 - 1.526 * ang_nca_c.cos(),
        1.526 * ang_nca_c.sin(),
        0.0,
    ]);

    let ang_ca_c_n = 116.2f32.to_radians();
    let ang_c_n_ca = 121.7f32.to_radians();

    for r in 0..(n_res - 1) {
        let psi = -0.8f32 + 0.35 * ((r as f32) + phase).sin();
        let omega = PI - 0.03 * ((r as f32) + phase).cos();
        let phi = -1.1f32 + 0.4 * ((r as f32) + phase).cos();

        let n_next = place_nerf(
            coords[3 * r],
            coords[3 * r + 1],
            coords[3 * r + 2],
            1.329,
            ang_ca_c_n,
            psi,
        );
        let ca_next = place_nerf(
            coords[3 * r + 1],
            coords[3 * r + 2],
            n_next,
            1.458,
            ang_c_n_ca,
            omega,
        );
        let c_next = place_nerf(
            coords[3 * r + 2],
            n_next,
            ca_next,
            1.525,
            ang_nca_c,
            phi,
        );
        coords.push(n_next);
        coords.push(ca_next);
        coords.push(c_next);
    }

    let n = coords.len() as f32;
    let mut com = [0.0f32; 3];
    for p in &coords {
        com[0] += p[0] / n;
        com[1] += p[1] / n;
        com[2] += p[2] / n;
    }
    for p in &mut coords {
        p[0] -= com[0];
        p[1] -= com[1];
        p[2] -= com[2];
    }
    coords
}

fn log_abs_det_gaussian_elim(mut mat: Vec<Vec<f64>>) -> f64 {
    let n = mat.len();
    let mut log_det = 0.0f64;
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = mat[col][col].abs();
        for r in (col + 1)..n {
            if mat[r][col].abs() > max_val {
                max_val = mat[r][col].abs();
                pivot_row = r;
            }
        }
        assert!(max_val > 1e-12, "Singular Jacobian matrix at col {col}");
        if pivot_row != col {
            mat.swap(col, pivot_row);
        }
        let piv = mat[col][col];
        log_det += piv.abs().ln();
        for r in (col + 1)..n {
            let factor = mat[r][col] / piv;
            for c in col..n {
                mat[r][c] -= factor * mat[col][c];
            }
        }
    }
    log_det
}

#[test]
fn test_tab_geometry_exact_roundtrip() {
    let coords = make_synthetic_backbone(16, 0.0);
    let tmpl = BackboneTemplate::from_backbone_coords(&coords);
    assert_eq!(tmpl.torsion_dim(), 30);

    // 1) Delta torsion exact reconstruction
    let zeros = vec![0.0f32; tmpl.torsion_dim()];
    let recon = tmpl.delta_torsions_to_coords(&zeros);
    let rmsd = raw_rmsd(&coords, &recon);
    assert!(rmsd < 1e-4, "TAB zero-delta reconstruction RMSD too high: {rmsd}");

    // 2) Absolute torsion round-trip including angles straddling +/-pi
    let abs_t: Vec<f32> = (0..tmpl.torsion_dim())
        .map(|i| wrap_angle(2.9 + 0.5 * (i as f32)))
        .collect();
    let moved = tmpl.abs_torsions_to_coords(&abs_t);
    let recovered = tmpl.coords_to_abs_torsions(&moved);
    for (a, b) in abs_t.iter().zip(recovered.iter()) {
        let err = wrap_angle(a - b).abs();
        assert!(err < 1e-4, "Abs torsion round-trip mismatch: orig={a}, got={b}, err={err}");
    }

    // 3) Ensemble-averaged template & idealized Engh-Huber template
    let frames = vec![
        make_synthetic_backbone(16, 0.0),
        make_synthetic_backbone(16, 0.3),
        make_synthetic_backbone(16, 0.6),
    ];
    let ens_tmpl = BackboneTemplate::from_ensemble(&frames);
    assert_eq!(ens_tmpl.torsion_dim(), 30);

    let ideal = BackboneTemplate::idealized(12);
    let ideal_coords = ideal.abs_torsions_to_coords(&vec![-1.0f32; ideal.torsion_dim()]);
    assert_eq!(ideal_coords.len(), 36);

    let toks = fasta_to_aa_tokens(">test\nMQIFVKTLTG\n");
    assert_eq!(toks.len(), 10);
}

#[test]
fn test_tier2_crqs_torus_invertibility_and_numerical_jacobian() {
    let dev = Device::flex();
    let dim = 8usize;

    // Periodic full-rank torus dataset including modes straddling +/-pi!
    let mut dataset = Vec::with_capacity(80);
    for i in 0..80 {
        let t = (i as f32) * 0.19;
        let row: Vec<f32> = (0..dim)
            .map(|d| {
                let center = if d % 2 == 0 { 2.95 } else { -1.1 };
                let freq = 1.0 + (d as f32) * 0.71;
                wrap_angle(center + 0.55 * (t * freq + d as f32).sin() + 0.2 * (t * 1.3).cos())
            })
            .collect();
        dataset.push(row);
    }

    let cfg = TrainConfig {
        hidden_dim: 48,
        n_layers: 4,
        n_bins: 8,
        epochs: 25,
        batch_size: 16,
        learning_rate: 3e-3,
        weight_decay: 1e-5,
        train_noise_std: 0.0,
        seed: 7,
    };
    let (flow, summary) = train_mle(&dataset, &cfg, &dev);
    assert!(
        summary.final_nll < summary.initial_nll,
        "Expected CRQS MLE NLL to decrease: init={}, final={}",
        summary.initial_nll,
        summary.final_nll
    );

    // 1) Round-trip torus invertibility across [-pi, pi] including points near +/-pi
    let z_vals: Vec<f32> = (0..(4 * dim))
        .map(|i| wrap_angle(-3.0 + (i as f32) * 0.23))
        .collect();
    let z = Tensor::<1>::from_floats(z_vals.as_slice(), &dev).reshape([4, dim]);
    let (u, ld_fwd) = flow.forward(z.clone());
    let (z_rec, ld_inv) = flow.inverse(u.clone());

    let z_orig_vec = z.into_data().try_to_vec::<f32>().unwrap();
    let z_rec_vec = z_rec.into_data().try_to_vec::<f32>().unwrap();
    let max_inv_err = z_orig_vec
        .iter()
        .zip(z_rec_vec.iter())
        .map(|(a, b)| wrap_angle(a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_inv_err < 1e-4,
        "CRQS torus invertibility error ||wrap(f^-1(f(z)) - z)||_inf = {max_inv_err} >= 1e-4"
    );

    // Verify all outputs stay strictly inside [-pi, pi]
    let u_vec = u.into_data().try_to_vec::<f32>().unwrap();
    assert!(u_vec.iter().all(|&v| v >= -PI - 1e-5 && v <= PI + 1e-5));

    let ld_f = ld_fwd.into_data().try_to_vec::<f32>().unwrap();
    let ld_i = ld_inv.into_data().try_to_vec::<f32>().unwrap();
    for (a, b) in ld_f.iter().zip(ld_i.iter()) {
        assert!((a + b).abs() < 1e-4, "log_det_fwd + log_det_inv != 0: {a} + {b}");
    }

    // 2) Full 8x8 numerical Jacobian check against analytical log|det J| on the torus
    let z0: Vec<f32> = (0..dim).map(|d| -1.4 + 0.37 * (d as f32)).collect();
    let z0_t = Tensor::<1>::from_floats(z0.as_slice(), &dev).reshape([1, dim]);
    let (_, analytic_ld_t) = flow.forward(z0_t);
    let analytic_ld = analytic_ld_t.into_data().try_to_vec::<f32>().unwrap()[0] as f64;

    let eps = 2e-3f32;
    let mut jac = vec![vec![0.0f64; dim]; dim];
    for j in 0..dim {
        let mut zp = z0.clone();
        let mut zm = z0.clone();
        zp[j] = wrap_angle(zp[j] + eps);
        zm[j] = wrap_angle(zm[j] - eps);
        let up = flow
            .forward(Tensor::<1>::from_floats(zp.as_slice(), &dev).reshape([1, dim]))
            .0
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let um = flow
            .forward(Tensor::<1>::from_floats(zm.as_slice(), &dev).reshape([1, dim]))
            .0
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        for i in 0..dim {
            jac[i][j] = (wrap_angle(up[i] - um[i]) as f64) / (2.0 * eps as f64);
        }
    }
    let numeric_ld = log_abs_det_gaussian_elim(jac);
    let ld_err = (analytic_ld - numeric_ld).abs();
    let rel_err = ld_err / analytic_ld.abs().max(1.0);
    assert!(
        rel_err < 1e-3,
        "CRQS analytical log|det J| ({analytic_ld:.6}) != numerical ({numeric_ld:.6}), abs={ld_err:.2e}, rel={rel_err:.2e}"
    );
}

#[test]
fn test_tier3_transferable_crqs_variable_lengths_and_training() {
    let dev = Device::flex();

    // Build synthetic multi-protein training corpus of TWO DIFFERENT LENGTHS (8 res & 14 res)
    let make_prot = |fasta: &str, n_frames: usize| -> ProteinTorsionDataset {
        let toks = fasta_to_aa_tokens(fasta);
        let l = toks.len() - 1;
        let rows: Vec<Vec<f32>> = (0..n_frames)
            .map(|i| {
                let t = (i as f32) * 0.2;
                (0..(2 * l))
                    .map(|d| {
                        let base = if d % 2 == 0 { -0.8 } else { -1.1 };
                        wrap_angle(base + 0.35 * (t + d as f32 * 0.4).sin())
                    })
                    .collect()
            })
            .collect();
        ProteinTorsionDataset::from_interleaved(toks, &rows)
    };

    let corpus = vec![
        make_prot("ACDEFGHI", 24),
        make_prot("MQIFVKTLTGKTIT", 24),
    ];

    let cfg = Tier3TrainConfig {
        d_model: 32,
        n_heads: 4,
        ff_dim: 64,
        n_layers: 4,
        n_bins: 8,
        epochs: 15,
        batch_size: 12,
        learning_rate: 3e-3,
        weight_decay: 1e-5,
        train_noise_std: 0.0,
        seed: 13,
    };

    let (flow, summary) = train_tier3_mle(&corpus, &cfg, &dev);
    assert!(
        summary.final_nll < summary.initial_nll,
        "Tier 3 multi-protein NLL did not decrease: {} -> {}",
        summary.initial_nll,
        summary.final_nll
    );

    // Evaluate zero-shot invertibility and sampling on UNSEEN length N_res = 20!
    let unseen_toks = fasta_to_aa_tokens("ACDEFGHIKLMNPQRSTVWY");
    let l_unseen = unseen_toks.len() - 1;
    let (samples, log_q) = sample_tier3_flow(&flow, &unseen_toks, 4, 99, &dev);
    assert_eq!(samples.len(), 4);
    assert_eq!(samples[0].len(), 2 * l_unseen);
    assert!(log_q.iter().all(|v| v.is_finite()));

    // Verify exact invertibility & log_prob consistency on unseen length
    let mut aa_flat = Vec::new();
    for _ in 0..2 {
        aa_flat.extend_from_slice(&unseen_toks);
    }
    let aa = Tensor::<1, Int>::from_ints(aa_flat.as_slice(), &dev).reshape([2, unseen_toks.len()]);
    let psi_in: Vec<f32> = (0..(2 * l_unseen))
        .map(|i| wrap_angle(2.5 + 0.3 * (i as f32)))
        .collect();
    let phi_in: Vec<f32> = (0..(2 * l_unseen))
        .map(|i| wrap_angle(-2.5 + 0.25 * (i as f32)))
        .collect();
    let z_psi = Tensor::<1>::from_floats(psi_in.as_slice(), &dev).reshape([2, l_unseen]);
    let z_phi = Tensor::<1>::from_floats(phi_in.as_slice(), &dev).reshape([2, l_unseen]);

    let (u_psi, u_phi, ld_fwd) = flow.forward(aa.clone(), z_psi.clone(), z_phi.clone());
    let (r_psi, r_phi, ld_inv) = flow.inverse(aa.clone(), u_psi.clone(), u_phi.clone());
    let lp_inv = flow.log_prob(aa, u_psi, u_phi).into_data().try_to_vec::<f32>().unwrap();

    let zp_v = z_psi.into_data().try_to_vec::<f32>().unwrap();
    let rp_v = r_psi.into_data().try_to_vec::<f32>().unwrap();
    let zph_v = z_phi.into_data().try_to_vec::<f32>().unwrap();
    let rph_v = r_phi.into_data().try_to_vec::<f32>().unwrap();
    let err_psi = zp_v.iter().zip(rp_v.iter()).map(|(a, b)| wrap_angle(a - b).abs()).fold(0.0f32, f32::max);
    let err_phi = zph_v.iter().zip(rph_v.iter()).map(|(a, b)| wrap_angle(a - b).abs()).fold(0.0f32, f32::max);
    let err_ld = (ld_fwd.clone() + ld_inv).abs().max().into_data().try_to_vec::<f32>().unwrap()[0];

    assert!(err_psi < 1e-4, "Tier 3 unseen L=19 psi invertibility error {err_psi}");
    assert!(err_phi < 1e-4, "Tier 3 unseen L=19 phi invertibility error {err_phi}");
    assert!(err_ld < 1e-4, "Tier 3 unseen L=19 log_det error {err_ld}");

    let ldf_v = ld_fwd.into_data().try_to_vec::<f32>().unwrap();
    let base_lp = -((2 * l_unseen) as f32) * (2.0 * PI).ln();
    for i in 0..2 {
        assert!((lp_inv[i] - (base_lp - ldf_v[i])).abs() < 1e-4);
    }

    let _fresh = TransferableTorsionalFlowConfig::new().init(&dev);
}

#[test]
fn test_clipped_reweighting_and_multitemp_resampling() {
    // 99 clean samples + 1 extreme outlier weight (simulating Chen et al. Table 6 degeneracy)
    let mut energies = vec![-10.0f32; 100];
    let log_q = vec![-5.0f32; 100];
    energies[0] = -40.0; // catastrophic +30 log-weight outlier

    let rw = importance_reweight(&energies, &log_q, 1.0, 0.01);
    assert_eq!(rw.n_clipped, 1);
    assert!(rw.ess_raw < 1.05, "Expected raw ESS collapsed to ~1, got {}", rw.ess_raw);
    assert!(
        rw.ess_fraction > 0.99,
        "Expected 1% clipped ESS fraction ~1.0, got {}",
        rw.ess_fraction
    );

    let seeds = select_multitemp_seeds(&energies, &log_q, &[0.65, 0.75, 0.85, 0.95], 0.01, 42);
    assert_eq!(seeds.len(), 4);
    assert!(seeds.iter().all(|&i| i != 0), "Clipped outlier index 0 should never be resampled");
}

#[cfg(feature = "wgpu")]
#[test]
fn test_wgpu_gpu_vs_flex_cpu_parity_and_invertibility() {
    let gpu_dev = Device::wgpu(Default::default());
    let cpu_dev = Device::flex();
    let dim = 16usize;

    let dataset: Vec<Vec<f32>> = (0..40)
        .map(|i| {
            (0..dim)
                .map(|d| wrap_angle(-1.0 + 0.5 * ((i as f32) * 0.25 + (d as f32) * 0.4).sin()))
                .collect()
        })
        .collect();

    let cfg = TrainConfig {
        hidden_dim: 48,
        n_layers: 4,
        n_bins: 8,
        epochs: 15,
        batch_size: 16,
        learning_rate: 3e-3,
        weight_decay: 1e-5,
        train_noise_std: 0.0,
        seed: 42,
    };

    // Train Circular RQS TorsionalFlow on real WGPU hardware GPU!
    let (gpu_flow, summary) = train_mle(&dataset, &cfg, &gpu_dev);
    assert!(summary.final_nll.is_finite());
    assert!(
        summary.final_nll < summary.initial_nll,
        "WGPU CRQS MLE NLL did not decrease: {} -> {}",
        summary.initial_nll,
        summary.final_nll
    );

    // Move identical trained weights to Flex CPU and verify exact cross-backend parity (< 1e-4)!
    let cpu_flow = gpu_flow.clone().to_device(&cpu_dev);

    let z_vals: Vec<f32> = (0..(4 * dim))
        .map(|i| wrap_angle(2.7 + 0.33 * (i as f32)))
        .collect();
    let z_gpu = Tensor::<1>::from_floats(z_vals.as_slice(), &gpu_dev).reshape([4, dim]);
    let z_cpu = Tensor::<1>::from_floats(z_vals.as_slice(), &cpu_dev).reshape([4, dim]);

    let (u_gpu, ld_gpu) = gpu_flow.forward(z_gpu.clone());
    let (u_cpu, ld_cpu) = cpu_flow.forward(z_cpu);

    let ug = u_gpu.clone().into_data().try_to_vec::<f32>().unwrap();
    let uc = u_cpu.into_data().try_to_vec::<f32>().unwrap();
    let max_cross_err = ug
        .iter()
        .zip(uc.iter())
        .map(|(a, b)| wrap_angle(a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_cross_err < 1e-4,
        "WGPU vs Flex CPU CRQS forward parity mismatch: {max_cross_err}"
    );

    let ldg = ld_gpu.clone().into_data().try_to_vec::<f32>().unwrap();
    let ldc = ld_cpu.into_data().try_to_vec::<f32>().unwrap();
    for (a, b) in ldg.iter().zip(ldc.iter()) {
        assert!((a - b).abs() < 1e-4, "WGPU vs Flex CPU CRQS log_det mismatch: {a} vs {b}");
    }

    // Verify exact torus round-trip invertibility on WGPU
    let (z_rec, ld_inv) = gpu_flow.inverse(u_gpu);
    let zg_v = z_gpu.into_data().try_to_vec::<f32>().unwrap();
    let zr_v = z_rec.into_data().try_to_vec::<f32>().unwrap();
    let max_err = zg_v
        .iter()
        .zip(zr_v.iter())
        .map(|(a, b)| wrap_angle(a - b).abs())
        .fold(0.0f32, f32::max);
    let ld_err = (ld_gpu + ld_inv).abs().max().into_data().try_to_vec::<f32>().unwrap()[0];
    assert!(max_err < 1e-4, "WGPU CRQS torus invertibility error: {max_err}");
    assert!(ld_err < 1e-4, "WGPU CRQS log_det consistency error: {ld_err}");

    let _fresh = TorsionalFlowConfig::new(dim).init(&gpu_dev);
}
