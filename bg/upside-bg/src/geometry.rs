//! Exact Upside internal-coordinate (phi, psi, omega) <-> 3D backbone (N, CA, C) TAB geometry.
//!
//! Mirrors `make_tab_matrices` and `construct_equilibrium_structure` from `py/upside_config.py`,
//! preserving per-residue native bond lengths, angles, and omega dihedrals so native structures
//! reconstruct to < 1e-4 A RMSD while torsional flows operate purely on the 2*(N-1) (phi, psi) DOFs.

use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

pub type Vec3 = [f32; 3];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackboneTemplate {
    pub n_res: usize,
    /// Per-residue reference (phi, psi, omega) in radians.
    /// Active flow DOFs are psi[0..n_res-1] and phi[1..n_res] (2*(n_res-1) total).
    pub ref_phi: Vec<f32>,
    pub ref_psi: Vec<f32>,
    pub ref_omega: Vec<f32>,
    /// Per-atom bond lengths along the 3*n_res backbone chain (atom[k-1] -> atom[k]).
    pub bond_lengths: Vec<f32>,
    /// Per-atom bond angles (radians) at atom[k-1] between atom[k-2]-atom[k-1]-atom[k].
    pub bond_angles: Vec<f32>,
    /// First 3 atoms (N0, CA0, C0) to anchor the global rigid-body frame.
    pub anchor: [Vec3; 3],
}

#[inline]
fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm(a: Vec3) -> f32 {
    dot(a, a).sqrt()
}

#[inline]
fn normalize(a: Vec3) -> Vec3 {
    let n = norm(a).max(1e-12);
    scale(a, 1.0 / n)
}

/// Wrap any angle into [-pi, pi].
#[inline]
pub fn wrap_angle(angle: f32) -> f32 {
    let mut x = (angle + PI) % (2.0 * PI);
    if x < 0.0 {
        x += 2.0 * PI;
    }
    x - PI
}

/// Standard IUPAC dihedral angle (radians, [-pi, pi]) for 4 points a-b-c-d.
pub fn dihedral(a: Vec3, b: Vec3, c: Vec3, d: Vec3) -> f32 {
    let b0 = sub(a, b);
    let b1 = normalize(sub(c, b));
    let b2 = sub(d, c);
    let v = sub(b0, scale(b1, dot(b0, b1)));
    let w = sub(b2, scale(b1, dot(b2, b1)));
    let x = dot(v, w);
    let y = dot(cross(b1, v), w);
    y.atan2(x)
}

/// Bond angle (radians, [0, pi]) at vertex b between a-b-c.
pub fn bond_angle(a: Vec3, b: Vec3, c: Vec3) -> f32 {
    let u = normalize(sub(a, b));
    let v = normalize(sub(c, b));
    dot(u, v).clamp(-1.0, 1.0).acos()
}

/// Place atom d given (a, b, c), bond length |c-d|, bond angle (b-c-d), and dihedral (a-b-c-d).
/// Standard NeRF (Natural Extension Reference Frame) placement matching IUPAC dihedral convention.
pub fn place_nerf(a: Vec3, b: Vec3, c: Vec3, length: f32, angle: f32, dih: f32) -> Vec3 {
    let bc = normalize(sub(c, b));
    let ab = sub(b, a);
    let n_vec = normalize(cross(ab, bc));
    let m_vec = cross(n_vec, bc);

    let cos_th = (PI - angle).cos();
    let sin_th = (PI - angle).sin();
    let cos_d = dih.cos();
    let sin_d = dih.sin();

    // Local coordinates along (bc, m_vec, n_vec) matching dihedral(a, b, c, d) == dih
    let dx = length * cos_th;
    let dy = length * sin_th * cos_d;
    let dz = length * sin_th * sin_d;

    add(
        c,
        add(
            scale(bc, dx),
            add(scale(m_vec, dy), scale(n_vec, dz)),
        ),
    )
}

impl BackboneTemplate {
    /// Extract a BackboneTemplate directly from a reference (3*n_res, 3) (N, CA, C) coordinate array.
    pub fn from_backbone_coords(coords: &[Vec3]) -> Self {
        assert!(coords.len() >= 9 && coords.len() % 3 == 0, "coords must have 3*n_res atoms (n_res >= 3)");
        let n_atom = coords.len();
        let n_res = n_atom / 3;

        let mut bond_lengths = vec![0.0f32; n_atom];
        let mut bond_angles = vec![0.0f32; n_atom];
        for k in 1..n_atom {
            bond_lengths[k] = norm(sub(coords[k], coords[k - 1]));
        }
        for k in 2..n_atom {
            bond_angles[k] = bond_angle(coords[k - 2], coords[k - 1], coords[k]);
        }

        let mut ref_phi = vec![0.0f32; n_res];
        let mut ref_psi = vec![0.0f32; n_res];
        let mut ref_omega = vec![PI; n_res];

        for r in 0..n_res {
            let n_i = coords[3 * r];
            let ca_i = coords[3 * r + 1];
            let c_i = coords[3 * r + 2];
            if r > 0 {
                let prev_c = coords[3 * (r - 1) + 2];
                ref_phi[r] = dihedral(prev_c, n_i, ca_i, c_i);
            }
            if r + 1 < n_res {
                let next_n = coords[3 * (r + 1)];
                let next_ca = coords[3 * (r + 1) + 1];
                ref_psi[r] = dihedral(n_i, ca_i, c_i, next_n);
                ref_omega[r] = dihedral(ca_i, c_i, next_n, next_ca);
            }
        }

        Self {
            n_res,
            ref_phi,
            ref_psi,
            ref_omega,
            bond_lengths,
            bond_angles,
            anchor: [coords[0], coords[1], coords[2]],
        }
    }

    /// Construct an equilibrium-averaged BackboneTemplate across an ensemble of frames,
    /// avoiding single-snapshot bond/angle/omega distortion.
    pub fn from_ensemble(frames: &[Vec<Vec3>]) -> Self {
        assert!(!frames.is_empty(), "ensemble must contain at least one frame");
        let n_atom = frames[0].len();
        assert!(n_atom >= 9 && n_atom % 3 == 0);
        let n_res = n_atom / 3;
        let nf = frames.len() as f32;

        let mut bond_lengths = vec![0.0f32; n_atom];
        let mut bond_angles = vec![0.0f32; n_atom];
        let mut sin_phi = vec![0.0f32; n_res];
        let mut cos_phi = vec![0.0f32; n_res];
        let mut sin_psi = vec![0.0f32; n_res];
        let mut cos_psi = vec![0.0f32; n_res];
        let mut sin_omg = vec![0.0f32; n_res];
        let mut cos_omg = vec![0.0f32; n_res];

        for coords in frames {
            assert_eq!(coords.len(), n_atom);
            for k in 1..n_atom {
                bond_lengths[k] += norm(sub(coords[k], coords[k - 1])) / nf;
            }
            for k in 2..n_atom {
                bond_angles[k] += bond_angle(coords[k - 2], coords[k - 1], coords[k]) / nf;
            }
            for r in 0..n_res {
                let n_i = coords[3 * r];
                let ca_i = coords[3 * r + 1];
                let c_i = coords[3 * r + 2];
                if r > 0 {
                    let phi = dihedral(coords[3 * (r - 1) + 2], n_i, ca_i, c_i);
                    sin_phi[r] += phi.sin();
                    cos_phi[r] += phi.cos();
                }
                if r + 1 < n_res {
                    let next_n = coords[3 * (r + 1)];
                    let next_ca = coords[3 * (r + 1) + 1];
                    let psi = dihedral(n_i, ca_i, c_i, next_n);
                    let omg = dihedral(ca_i, c_i, next_n, next_ca);
                    sin_psi[r] += psi.sin();
                    cos_psi[r] += psi.cos();
                    sin_omg[r] += omg.sin();
                    cos_omg[r] += omg.cos();
                }
            }
        }

        let mut ref_phi = vec![0.0f32; n_res];
        let mut ref_psi = vec![0.0f32; n_res];
        let mut ref_omega = vec![PI; n_res];
        for r in 0..n_res {
            if r > 0 {
                ref_phi[r] = sin_phi[r].atan2(cos_phi[r]);
            }
            if r + 1 < n_res {
                ref_psi[r] = sin_psi[r].atan2(cos_psi[r]);
                ref_omega[r] = sin_omg[r].atan2(cos_omg[r]);
            }
        }

        // Canonical anchor from averaged initial bond lengths and N0-CA0-C0 angle
        let l_nca = bond_lengths[1];
        let l_cac = bond_lengths[2];
        let ang_ncac = bond_angles[2];
        let anchor = [
            [0.0, 0.0, 0.0],
            [l_nca, 0.0, 0.0],
            [l_nca - l_cac * ang_ncac.cos(), l_cac * ang_ncac.sin(), 0.0],
        ];

        Self {
            n_res,
            ref_phi,
            ref_psi,
            ref_omega,
            bond_lengths,
            bond_angles,
            anchor,
        }
    }

    /// Idealized Engh-Huber peptide backbone template for zero-shot Tier 3 generation from FASTA.
    pub fn idealized(n_res: usize) -> Self {
        assert!(n_res >= 3);
        let n_atom = 3 * n_res;
        let mut bond_lengths = vec![0.0f32; n_atom];
        let mut bond_angles = vec![0.0f32; n_atom];

        let l_nca = 1.458f32;
        let l_cac = 1.525f32;
        let l_cn = 1.329f32;
        let ang_ncac = 111.2f32.to_radians();
        let ang_cacn = 116.2f32.to_radians();
        let ang_cnca = 121.7f32.to_radians();

        for r in 0..n_res {
            let idx_n = 3 * r;
            let idx_ca = idx_n + 1;
            let idx_c = idx_n + 2;
            if r > 0 {
                bond_lengths[idx_n] = l_cn;
                bond_angles[idx_n] = ang_cacn;
            }
            bond_lengths[idx_ca] = l_nca;
            if r > 0 {
                bond_angles[idx_ca] = ang_cnca;
            }
            bond_lengths[idx_c] = l_cac;
            bond_angles[idx_c] = ang_ncac;
        }

        let anchor = [
            [0.0, 0.0, 0.0],
            [l_nca, 0.0, 0.0],
            [l_nca - l_cac * ang_ncac.cos(), l_cac * ang_ncac.sin(), 0.0],
        ];

        Self {
            n_res,
            ref_phi: vec![0.0f32; n_res],
            ref_psi: vec![0.0f32; n_res],
            ref_omega: vec![PI; n_res],
            bond_lengths,
            bond_angles,
            anchor,
        }
    }

    /// Number of active torsional degrees of freedom: 2 * (n_res - 1).
    /// Layout: [psi_0, phi_1, psi_1, phi_2, ..., psi_{N-2}, phi_{N-1}].
    pub fn torsion_dim(&self) -> usize {
        2 * (self.n_res - 1)
    }

    /// Extract absolute backbone torsions `[psi_0, phi_1, ..., psi_{N-2}, phi_{N-1}]` in `[-pi, pi]`.
    pub fn coords_to_abs_torsions(&self, coords: &[Vec3]) -> Vec<f32> {
        assert_eq!(coords.len(), 3 * self.n_res);
        let mut out = Vec::with_capacity(self.torsion_dim());
        for r in 0..(self.n_res - 1) {
            let psi = dihedral(
                coords[3 * r],
                coords[3 * r + 1],
                coords[3 * r + 2],
                coords[3 * (r + 1)],
            );
            let phi_next = dihedral(
                coords[3 * r + 2],
                coords[3 * (r + 1)],
                coords[3 * (r + 1) + 1],
                coords[3 * (r + 1) + 2],
            );
            out.push(wrap_angle(psi));
            out.push(wrap_angle(phi_next));
        }
        out
    }

    /// Reconstruct 3D `(N, CA, C)` coordinates from absolute torsions `[psi_0, phi_1, ...]`.
    pub fn abs_torsions_to_coords(&self, abs_torsions: &[f32]) -> Vec<Vec3> {
        assert_eq!(abs_torsions.len(), self.torsion_dim());
        let n_atom = 3 * self.n_res;
        let mut coords = vec![[0.0f32; 3]; n_atom];
        coords[0] = self.anchor[0];
        coords[1] = self.anchor[1];
        coords[2] = self.anchor[2];

        for r in 0..(self.n_res - 1) {
            let psi_r = wrap_angle(abs_torsions[2 * r]);
            let phi_next = wrap_angle(abs_torsions[2 * r + 1]);
            let omega_r = self.ref_omega[r];

            let idx_n = 3 * (r + 1);
            let idx_ca = idx_n + 1;
            let idx_c = idx_n + 2;

            coords[idx_n] = place_nerf(
                coords[3 * r],
                coords[3 * r + 1],
                coords[3 * r + 2],
                self.bond_lengths[idx_n],
                self.bond_angles[idx_n],
                psi_r,
            );
            coords[idx_ca] = place_nerf(
                coords[3 * r + 1],
                coords[3 * r + 2],
                coords[idx_n],
                self.bond_lengths[idx_ca],
                self.bond_angles[idx_ca],
                omega_r,
            );
            coords[idx_c] = place_nerf(
                coords[3 * r + 2],
                coords[idx_n],
                coords[idx_ca],
                self.bond_lengths[idx_c],
                self.bond_angles[idx_c],
                phi_next,
            );
        }

        let mut com = [0.0f32; 3];
        for p in &coords {
            com[0] += p[0];
            com[1] += p[1];
            com[2] += p[2];
        }
        let inv = 1.0 / (n_atom as f32);
        com = scale(com, inv);
        for p in &mut coords {
            *p = sub(*p, com);
        }
        coords
    }

    /// Extract centered torsion deviations d_theta in [-pi, pi] from any (3*n_res, 3) conformation.
    pub fn coords_to_delta_torsions(&self, coords: &[Vec3]) -> Vec<f32> {
        assert_eq!(coords.len(), 3 * self.n_res);
        let mut out = Vec::with_capacity(self.torsion_dim());
        for r in 0..(self.n_res - 1) {
            let psi = dihedral(
                coords[3 * r],
                coords[3 * r + 1],
                coords[3 * r + 2],
                coords[3 * (r + 1)],
            );
            let phi_next = dihedral(
                coords[3 * r + 2],
                coords[3 * (r + 1)],
                coords[3 * (r + 1) + 1],
                coords[3 * (r + 1) + 2],
            );
            out.push(wrap_angle(psi - self.ref_psi[r]));
            out.push(wrap_angle(phi_next - self.ref_phi[r + 1]));
        }
        out
    }

    /// Reconstruct 3D (N, CA, C) coordinates from centered torsion deviations d_theta.
    pub fn delta_torsions_to_coords(&self, delta_torsions: &[f32]) -> Vec<Vec3> {
        assert_eq!(delta_torsions.len(), self.torsion_dim());
        let n_atom = 3 * self.n_res;
        let mut coords = vec![[0.0f32; 3]; n_atom];
        coords[0] = self.anchor[0];
        coords[1] = self.anchor[1];
        coords[2] = self.anchor[2];

        for r in 0..(self.n_res - 1) {
            let psi_r = wrap_angle(self.ref_psi[r] + delta_torsions[2 * r]);
            let phi_next = wrap_angle(self.ref_phi[r + 1] + delta_torsions[2 * r + 1]);
            let omega_r = self.ref_omega[r];

            let idx_n = 3 * (r + 1);
            let idx_ca = idx_n + 1;
            let idx_c = idx_n + 2;

            // Place N_{r+1} using psi_r (N_r - CA_r - C_r - N_{r+1})
            coords[idx_n] = place_nerf(
                coords[3 * r],
                coords[3 * r + 1],
                coords[3 * r + 2],
                self.bond_lengths[idx_n],
                self.bond_angles[idx_n],
                psi_r,
            );
            // Place CA_{r+1} using omega_r (CA_r - C_r - N_{r+1} - CA_{r+1})
            coords[idx_ca] = place_nerf(
                coords[3 * r + 1],
                coords[3 * r + 2],
                coords[idx_n],
                self.bond_lengths[idx_ca],
                self.bond_angles[idx_ca],
                omega_r,
            );
            // Place C_{r+1} using phi_{r+1} (C_r - N_{r+1} - CA_{r+1} - C_{r+1})
            coords[idx_c] = place_nerf(
                coords[3 * r + 2],
                coords[idx_n],
                coords[idx_ca],
                self.bond_lengths[idx_c],
                self.bond_angles[idx_c],
                phi_next,
            );
        }

        // Center backbone on origin
        let mut com = [0.0f32; 3];
        for p in &coords {
            com[0] += p[0];
            com[1] += p[1];
            com[2] += p[2];
        }
        let inv = 1.0 / (n_atom as f32);
        com = scale(com, inv);
        for p in &mut coords {
            *p = sub(*p, com);
        }
        coords
    }
}

/// Radius of gyration (Angstroms) over all atoms in coords.
pub fn radius_of_gyration(coords: &[Vec3]) -> f32 {
    let n = coords.len() as f32;
    let mut com = [0.0f32; 3];
    for p in coords {
        com[0] += p[0];
        com[1] += p[1];
        com[2] += p[2];
    }
    com = scale(com, 1.0 / n);
    let mut sum_sq = 0.0f32;
    for p in coords {
        let d = sub(*p, com);
        sum_sq += dot(d, d);
    }
    (sum_sq / n).sqrt()
}

/// Flatten &[Vec3] to Vec<f32> of length 3 * n_atom for libupside FFI.
pub fn flatten_coords(coords: &[Vec3]) -> Vec<f32> {
    let mut out = Vec::with_capacity(coords.len() * 3);
    for p in coords {
        out.push(p[0]);
        out.push(p[1]);
        out.push(p[2]);
    }
    out
}

/// Compute simple RMSD (without superposition) between two coordinate sets.
pub fn raw_rmsd(a: &[Vec3], b: &[Vec3]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut s = 0.0f32;
    for (p, q) in a.iter().zip(b.iter()) {
        let d = sub(*p, *q);
        s += dot(d, d);
    }
    (s / (a.len() as f32)).sqrt()
}

/// Convert a FASTA sequence (ignoring `>` header lines and whitespace) into integer amino-acid
/// tokens in `0..21` (`ACDEFGHIKLMNPQRSTVWY` -> `0..20`, unknown -> `20`).
pub fn fasta_to_aa_tokens(fasta: &str) -> Vec<i64> {
    const AA: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";
    let mut tokens = Vec::new();
    for line in fasta.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('>') {
            continue;
        }
        for b in trimmed.bytes() {
            let up = b.to_ascii_uppercase();
            if up.is_ascii_alphabetic() {
                let idx = AA.iter().position(|&c| c == up).unwrap_or(20);
                tokens.push(idx as i64);
            }
        }
    }
    tokens
}
