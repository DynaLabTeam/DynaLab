//! Exact Periodic Torus Boltzmann Generators built on Burn 0.22 (WGPU / Flex):
//! - Tier 2 (`TorsionalFlow`): Per-system checkerboard `(psi <-> phi)` Circular RQS flow on `[-pi, pi]^{2L}`.
//! - Tier 3 (`TransferableTorsionalFlow`): Variable-length sequence-conditioned `(psi <-> phi)`
//!   Circular RQS flow on `[-pi, pi]^L x [-pi, pi]^L` with multi-head attention & positional encoding.
//!
//! Both tiers use a Uniform base distribution on `[-pi, pi]^D` (`log p_0 = -D * ln(2*pi)`),
//! guaranteeing zero boundary wrap-around bias and exact analytical `log |det J|` in O(1) passes.

use burn::module::Module;
use burn::prelude::*;
use std::f32::consts::PI;

use crate::conditioner::{
    MlpConditioner, MlpConditionerConfig, SequenceConditioner, SequenceConditionerConfig,
};
use crate::spline::{circular_rqs_forward, circular_rqs_inverse};

const TWO_PI: f32 = 2.0 * PI;

/// Constant log-density of the Uniform base distribution on `[-pi, pi]^dim`.
#[inline]
pub fn uniform_torus_log_prob(batch: usize, dim: usize, device: &Device) -> Tensor<1> {
    let val = -(dim as f32) * TWO_PI.ln();
    Tensor::<1>::full([batch], val, device)
}

/// Split interleaved `[psi_0, phi_1, psi_1, phi_2, ...]` (`[B, 2L]`) into `(psi [B, L], phi [B, L])`.
pub fn split_psi_phi(x: Tensor<2>) -> (Tensor<2>, Tensor<2>) {
    let [b, d] = x.dims();
    debug_assert_eq!(d % 2, 0);
    let l = d / 2;
    let pairs = x.reshape([b, l, 2]);
    let psi = pairs.clone().slice([0..b, 0..l, 0..1]).reshape([b, l]);
    let phi = pairs.slice([0..b, 0..l, 1..2]).reshape([b, l]);
    (psi, phi)
}

/// Interleave `(psi [B, L], phi [B, L])` back into `[psi_0, phi_1, ...]` (`[B, 2L]`).
pub fn interleave_psi_phi(psi: Tensor<2>, phi: Tensor<2>) -> Tensor<2> {
    let [b, l] = psi.dims();
    let p = psi.reshape([b, l, 1]);
    let ph = phi.reshape([b, l, 1]);
    Tensor::cat(vec![p, ph], 2).reshape([b, 2 * l])
}

/// Single Tier 2 checkerboard `(psi <-> phi)` Circular RQS coupling block.
#[derive(Module, Debug)]
pub struct SplineCouplingLayer {
    cond: MlpConditioner,
    update_phi: bool,
    n_bins: usize,
}

impl SplineCouplingLayer {
    pub fn new(
        half_dim: usize,
        hidden_dim: usize,
        n_bins: usize,
        update_phi: bool,
        device: &Device,
    ) -> Self {
        let cond = MlpConditionerConfig::new(half_dim, hidden_dim, half_dim)
            .with_n_bins(n_bins)
            .init(device);
        Self {
            cond,
            update_phi,
            n_bins,
        }
    }

    pub fn forward(&self, psi: Tensor<2>, phi: Tensor<2>) -> (Tensor<2>, Tensor<2>, Tensor<1>) {
        if self.update_phi {
            let raw = self.cond.forward(psi.clone());
            let (phi_new, ld) = circular_rqs_forward(phi, raw, self.n_bins);
            (psi, phi_new, ld)
        } else {
            let raw = self.cond.forward(phi.clone());
            let (psi_new, ld) = circular_rqs_forward(psi, raw, self.n_bins);
            (psi_new, phi, ld)
        }
    }

    pub fn inverse(&self, psi: Tensor<2>, phi: Tensor<2>) -> (Tensor<2>, Tensor<2>, Tensor<1>) {
        if self.update_phi {
            let raw = self.cond.forward(psi.clone());
            let (phi_old, ld) = circular_rqs_inverse(phi, raw, self.n_bins);
            (psi, phi_old, ld)
        } else {
            let raw = self.cond.forward(phi.clone());
            let (psi_old, ld) = circular_rqs_inverse(psi, raw, self.n_bins);
            (psi_old, phi, ld)
        }
    }
}

/// Tier 2 Per-System Coarse-Grained Periodic Torsional Boltzmann Generator (`z <-> torsions in [-pi, pi]^D`).
#[derive(Module, Debug)]
pub struct TorsionalFlow {
    layers: Vec<SplineCouplingLayer>,
    dim: usize,
}

#[derive(Config, Debug)]
pub struct TorsionalFlowConfig {
    pub dim: usize,
    #[config(default = 128)]
    pub hidden_dim: usize,
    #[config(default = 6)]
    pub n_layers: usize,
    #[config(default = 8)]
    pub n_bins: usize,
}

impl TorsionalFlowConfig {
    pub fn init(&self, device: &Device) -> TorsionalFlow {
        assert!(
            self.dim >= 2 && self.dim % 2 == 0,
            "TorsionalFlow dim must be even (2*(N_res - 1)), got {}",
            self.dim
        );
        let half_dim = self.dim / 2;
        let mut layers = Vec::with_capacity(self.n_layers);
        for i in 0..self.n_layers {
            layers.push(SplineCouplingLayer::new(
                half_dim,
                self.hidden_dim,
                self.n_bins,
                i % 2 == 0,
                device,
            ));
        }
        TorsionalFlow {
            layers,
            dim: self.dim,
        }
    }
}

impl TorsionalFlow {
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Map base torus samples `z ~ Uniform[-pi, pi]^D` to `u in [-pi, pi]^D` + exact `log |det du/dz|`.
    pub fn forward(&self, z: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let b = z.dims()[0];
        let device = z.device();
        let (mut psi, mut phi) = split_psi_phi(z);
        let mut total_log_det = Tensor::<1>::zeros([b], &device);
        for layer in &self.layers {
            let (p_new, ph_new, ld) = layer.forward(psi, phi);
            psi = p_new;
            phi = ph_new;
            total_log_det = total_log_det + ld;
        }
        (interleave_psi_phi(psi, phi), total_log_det)
    }

    /// Exact inverse `u in [-pi, pi]^D -> z in [-pi, pi]^D` + exact `log |det dz/du|`.
    pub fn inverse(&self, u: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let b = u.dims()[0];
        let device = u.device();
        let (mut psi, mut phi) = split_psi_phi(u);
        let mut total_log_det = Tensor::<1>::zeros([b], &device);
        for layer in self.layers.iter().rev() {
            let (p_old, ph_old, ld) = layer.inverse(psi, phi);
            psi = p_old;
            phi = ph_old;
            total_log_det = total_log_det + ld;
        }
        (interleave_psi_phi(psi, phi), total_log_det)
    }

    /// Exact model log-density on the torus `log q_theta(u) = -D*ln(2*pi) + log |det df^{-1}/du|`.
    pub fn log_prob(&self, u: Tensor<2>) -> Tensor<1> {
        let b = u.dims()[0];
        let device = u.device();
        let (_z, log_det_inv) = self.inverse(u);
        uniform_torus_log_prob(b, self.dim, &device) + log_det_inv
    }

    /// Negative log-likelihood loss `-E[log q_theta(u)]` for MLE training.
    pub fn nll_loss(&self, u: Tensor<2>) -> Tensor<1> {
        -self.log_prob(u).mean()
    }

    /// Map Uniform torus base vectors `z ~ Uniform[-pi, pi]^D` to `(u, log q_theta(u))`.
    pub fn sample_from_z(&self, z: Tensor<2>) -> (Tensor<2>, Tensor<1>) {
        let b = z.dims()[0];
        let device = z.device();
        let (u, log_det_fwd) = self.forward(z);
        let log_q = uniform_torus_log_prob(b, self.dim, &device) - log_det_fwd;
        (u, log_q)
    }
}

/// Tier 3 Variable-Length Sequence-Conditioned Circular RQS Coupling Layer (`psi <-> phi`).
#[derive(Module, Debug)]
pub struct SequenceCouplingLayer {
    cond: SequenceConditioner,
    update_phi: bool,
    n_bins: usize,
}

impl SequenceCouplingLayer {
    pub fn new(
        d_model: usize,
        n_heads: usize,
        ff_dim: usize,
        n_bins: usize,
        update_phi: bool,
        device: &Device,
    ) -> Self {
        let cond = SequenceConditionerConfig::new()
            .with_d_model(d_model)
            .with_n_heads(n_heads)
            .with_ff_dim(ff_dim)
            .with_n_bins(n_bins)
            .init(device);
        Self {
            cond,
            update_phi,
            n_bins,
        }
    }

    pub fn forward(
        &self,
        aa_tokens: Tensor<2, Int>,
        psi: Tensor<2>,
        phi: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<1>) {
        if self.update_phi {
            let raw = self.cond.forward(aa_tokens, psi.clone());
            let (phi_new, ld) = circular_rqs_forward(phi, raw, self.n_bins);
            (psi, phi_new, ld)
        } else {
            let raw = self.cond.forward(aa_tokens, phi.clone());
            let (psi_new, ld) = circular_rqs_forward(psi, raw, self.n_bins);
            (psi_new, phi, ld)
        }
    }

    pub fn inverse(
        &self,
        aa_tokens: Tensor<2, Int>,
        psi: Tensor<2>,
        phi: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<1>) {
        if self.update_phi {
            let raw = self.cond.forward(aa_tokens, psi.clone());
            let (phi_old, ld) = circular_rqs_inverse(phi, raw, self.n_bins);
            (psi, phi_old, ld)
        } else {
            let raw = self.cond.forward(aa_tokens, phi.clone());
            let (psi_old, ld) = circular_rqs_inverse(psi, raw, self.n_bins);
            (psi_old, phi, ld)
        }
    }
}

/// Tier 3 Transferable Sequence-Conditioned Circular RQS Flow supporting arbitrary chain lengths `L`.
#[derive(Module, Debug)]
pub struct TransferableTorsionalFlow {
    layers: Vec<SequenceCouplingLayer>,
}

#[derive(Config, Debug)]
pub struct TransferableTorsionalFlowConfig {
    #[config(default = 64)]
    pub d_model: usize,
    #[config(default = 4)]
    pub n_heads: usize,
    #[config(default = 128)]
    pub ff_dim: usize,
    #[config(default = 4)]
    pub n_layers: usize,
    #[config(default = 8)]
    pub n_bins: usize,
}

impl TransferableTorsionalFlowConfig {
    pub fn init(&self, device: &Device) -> TransferableTorsionalFlow {
        let mut layers = Vec::with_capacity(self.n_layers);
        for i in 0..self.n_layers {
            layers.push(SequenceCouplingLayer::new(
                self.d_model,
                self.n_heads,
                self.ff_dim,
                self.n_bins,
                i % 2 == 0,
                device,
            ));
        }
        TransferableTorsionalFlow { layers }
    }
}

impl TransferableTorsionalFlow {
    pub fn forward(
        &self,
        aa_tokens: Tensor<2, Int>,
        z_psi: Tensor<2>,
        z_phi: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<1>) {
        let b = z_psi.dims()[0];
        let device = z_psi.device();
        let mut psi = z_psi;
        let mut phi = z_phi;
        let mut total_ld = Tensor::<1>::zeros([b], &device);
        for layer in &self.layers {
            let (p_new, ph_new, ld) = layer.forward(aa_tokens.clone(), psi, phi);
            psi = p_new;
            phi = ph_new;
            total_ld = total_ld + ld;
        }
        (psi, phi, total_ld)
    }

    pub fn inverse(
        &self,
        aa_tokens: Tensor<2, Int>,
        psi: Tensor<2>,
        phi: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<1>) {
        let b = psi.dims()[0];
        let device = psi.device();
        let mut cur_psi = psi;
        let mut cur_phi = phi;
        let mut total_ld = Tensor::<1>::zeros([b], &device);
        for layer in self.layers.iter().rev() {
            let (p_old, ph_old, ld) = layer.inverse(aa_tokens.clone(), cur_psi, cur_phi);
            cur_psi = p_old;
            cur_phi = ph_old;
            total_ld = total_ld + ld;
        }
        (cur_psi, cur_phi, total_ld)
    }

    /// Exact sequence-conditioned log-density `log q_theta(psi, phi | aa)` on `[-pi, pi]^{2L}`.
    pub fn log_prob(
        &self,
        aa_tokens: Tensor<2, Int>,
        psi: Tensor<2>,
        phi: Tensor<2>,
    ) -> Tensor<1> {
        let [b, l] = psi.dims();
        let device = psi.device();
        let (_z_psi, _z_phi, ld_inv) = self.inverse(aa_tokens, psi, phi);
        uniform_torus_log_prob(b, 2 * l, &device) + ld_inv
    }

    /// Negative log-likelihood loss `-E[log q_theta(psi, phi | aa)]` normalized per-DOF for
    /// length-balanced multi-protein training.
    pub fn nll_loss(
        &self,
        aa_tokens: Tensor<2, Int>,
        psi: Tensor<2>,
        phi: Tensor<2>,
    ) -> Tensor<1> {
        let l = psi.dims()[1];
        -self.log_prob(aa_tokens, psi, phi).mean() / ((2 * l) as f32)
    }

    /// Map Uniform torus base samples `(z_psi, z_phi) ~ Uniform[-pi, pi]^{2L}` to `(psi, phi, log_q)`.
    pub fn sample_from_z(
        &self,
        aa_tokens: Tensor<2, Int>,
        z_psi: Tensor<2>,
        z_phi: Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<1>) {
        let [b, l] = z_psi.dims();
        let device = z_psi.device();
        let (u_psi, u_phi, ld_fwd) = self.forward(aa_tokens, z_psi, z_phi);
        let log_q = uniform_torus_log_prob(b, 2 * l, &device) - ld_fwd;
        (u_psi, u_phi, log_q)
    }
}
