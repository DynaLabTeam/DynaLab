//! Exact Circular Rational Quadratic Spline (CRQS) bijector on the torus [-pi, pi].
//!
//! Based on Durkan et al. (2019, Neural Spline Flows) and Rezende et al. (2020,
//! Normalizing Flows on Tori and Spheres):
//! - Boundary slopes satisfy `d_K = d_0`, making the spline C^1-smooth across the +/-pi seam.
//! - A learned circular phase shift `c` (applied after the spline in forward, before in inverse)
//!   makes the transform S^1-equivariant so modes straddling +/-pi are modeled without boundary
//!   artifacts and `c` receives gradients in every layer even with a Uniform base prior.
//! - Zero-initialized raw parameters yield the exact identity map (`log_det = 0`).

use burn::prelude::*;
use burn::tensor::activation::{softmax, softplus};
use std::f32::consts::PI;

const MIN_BIN_WIDTH: f32 = 1e-3;
const MIN_BIN_HEIGHT: f32 = 1e-3;
const MIN_DERIVATIVE: f32 = 1e-3;
const TWO_PI: f32 = 2.0 * PI;

/// Differentiable modulo-1 fractional part `x - floor(x) in [0, 1)`.
/// Detaches `floor(x)` because d/dx floor(x) = 0 almost everywhere.
#[inline]
fn frac_01<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    let fl = x.clone().floor().detach();
    let r = x - fl;
    // Guard against f32 rounding giving 1.0 when x is tiny negative (e.g. -1e-9 -> 1.0)
    r.clamp(0.0, 1.0 - 1e-6)
}

/// Build constant `[K, K]` strict-lower-triangular matrix `M[j, k] = 1 if j < k else 0`
/// so `widths.matmul(M)` computes exact cumulative left knot positions `[0, w0, w0+w1, ...]`.
fn build_cumsum_mat(k: usize, device: &Device) -> Tensor<2> {
    let mut data = vec![0.0f32; k * k];
    for j in 0..k {
        for col in (j + 1)..k {
            data[j * k + col] = 1.0;
        }
    }
    Tensor::<1>::from_floats(data.as_slice(), device).reshape([k, k])
}

/// Build constant `[K, K]` cyclic shift matrix so `(d.matmul(R))[..., k] = d[..., (k + 1) % K]`,
/// enforcing the circular C^1 boundary condition `d_K = d_0`.
fn build_cyclic_roll_mat(k: usize, device: &Device) -> Tensor<2> {
    let mut data = vec![0.0f32; k * k];
    for col in 0..k {
        let src = (col + 1) % k;
        data[src * k + col] = 1.0;
    }
    Tensor::<1>::from_floats(data.as_slice(), device).reshape([k, k])
}

/// Build constant `[1, 1, K]` edge-padding offsets so bin 0 catches `<= 0` and bin K-1 catches `>= 1`.
fn build_cmp_bounds(k: usize, device: &Device) -> (Tensor<3>, Tensor<3>) {
    let mut left_pad = vec![0.0f32; k];
    let mut right_pad = vec![0.0f32; k];
    left_pad[0] = -1.0;
    right_pad[k - 1] = 1.0;
    let lp = Tensor::<1>::from_floats(left_pad.as_slice(), device).reshape([1, 1, k]);
    let rp = Tensor::<1>::from_floats(right_pad.as_slice(), device).reshape([1, 1, k]);
    (lp, rp)
}

struct SplineParams {
    cum_x: Tensor<3>,   // [B, M, K] left x knots
    w: Tensor<3>,       // [B, M, K] bin widths
    cum_y: Tensor<3>,   // [B, M, K] left y knots
    h: Tensor<3>,       // [B, M, K] bin heights
    d_left: Tensor<3>,  // [B, M, K] derivatives d_k
    d_right: Tensor<3>, // [B, M, K] derivatives d_{k+1} with d_K = d_0
    shift: Tensor<2>,   // [B, M] circular shift in [0, 1)
}

fn unpack_params(raw: Tensor<3>, n_bins: usize) -> SplineParams {
    let [b, m, p] = raw.dims();
    debug_assert_eq!(p, 3 * n_bins + 1);
    let device = raw.device();

    let raw_w = raw.clone().slice([0..b, 0..m, 0..n_bins]);
    let raw_h = raw.clone().slice([0..b, 0..m, n_bins..(2 * n_bins)]);
    let raw_d = raw.clone().slice([0..b, 0..m, (2 * n_bins)..(3 * n_bins)]);
    let raw_shift = raw
        .slice([0..b, 0..m, (3 * n_bins)..(3 * n_bins + 1)])
        .reshape([b, m]);

    let w_scale = 1.0 - (n_bins as f32) * MIN_BIN_WIDTH;
    let h_scale = 1.0 - (n_bins as f32) * MIN_BIN_HEIGHT;
    let w = softmax(raw_w, 2) * w_scale + MIN_BIN_WIDTH;
    let h = softmax(raw_h, 2) * h_scale + MIN_BIN_HEIGHT;

    // Shift softplus so raw_d == 0 -> d == 1.0 (exact identity at initialization)
    let c0 = ((1.0f32 - MIN_DERIVATIVE).exp() - 1.0).ln();
    let d_left = softplus(raw_d + c0, 1.0) + MIN_DERIVATIVE;

    let cum_mat = build_cumsum_mat(n_bins, &device).unsqueeze_dim::<3>(0); // [1, K, K]
    let roll_mat = build_cyclic_roll_mat(n_bins, &device).unsqueeze_dim::<3>(0);

    let cum_x = w.clone().matmul(cum_mat.clone());
    let cum_y = h.clone().matmul(cum_mat);
    let d_right = d_left.clone().matmul(roll_mat);

    // Bounded smooth circular shift in (-0.5, 0.5) so zero init gives exact 0 shift
    let shift = raw_shift.tanh() * 0.5;

    SplineParams {
        cum_x,
        w,
        cum_y,
        h,
        d_left,
        d_right,
        shift,
    }
}

/// Select the unique bin index mask `[B, M, K]` for `val in [0, 1)` against knot intervals.
fn select_bin_mask(
    val: &Tensor<2>,
    left: &Tensor<3>,
    width: &Tensor<3>,
    n_bins: usize,
) -> Tensor<3> {
    let [b, m] = val.dims();
    let device = val.device();
    let v = val.clone().reshape([b, m, 1]);
    let (lp, rp) = build_cmp_bounds(n_bins, &device);
    let left_cmp = left.clone() + lp;
    let right_cmp = left.clone() + width.clone() + rp;
    let ge = v.clone().greater_equal(left_cmp);
    let lt = v.lower(right_cmp);
    ge.bool_and(lt).float().detach()
}

/// Reduce a `[B, M, K]` per-bin tensor to `[B, M]` using the 1-hot bin mask.
#[inline]
fn gather_bin(vals: Tensor<3>, mask: &Tensor<3>) -> Tensor<2> {
    let [b, m, _] = vals.dims();
    (vals * mask.clone()).sum_dim(2).reshape([b, m])
}

/// Forward Circular RQS: `z in [-pi, pi] -> u in [-pi, pi]` and exact `log |det du/dz|` (`[B]`).
pub fn circular_rqs_forward(z: Tensor<2>, raw_params: Tensor<3>, n_bins: usize) -> (Tensor<2>, Tensor<1>) {
    let [b, _m] = z.dims();
    let sp = unpack_params(raw_params, n_bins);

    // Map [-pi, pi] -> [0, 1)
    let x = frac_01((z + PI) / TWO_PI);

    let mask = select_bin_mask(&x, &sp.cum_x, &sp.w, n_bins);
    let xk = gather_bin(sp.cum_x, &mask);
    let wk = gather_bin(sp.w, &mask);
    let yk = gather_bin(sp.cum_y, &mask);
    let hk = gather_bin(sp.h, &mask);
    let dk = gather_bin(sp.d_left, &mask);
    let dk1 = gather_bin(sp.d_right, &mask);

    let sk = hk.clone() / wk.clone();
    let xi = ((x - xk) / wk).clamp(0.0, 1.0);
    let one_minus_xi = -xi.clone() + 1.0;
    let xi_prod = xi.clone() * one_minus_xi.clone();
    let delta_d = dk1.clone() + dk.clone() - sk.clone() * 2.0;

    let denom = sk.clone() + delta_d * xi_prod.clone();
    let num = hk * (sk.clone() * xi.clone() * xi.clone() + dk.clone() * xi_prod.clone());
    let y_spline = yk + num / denom.clone();

    // Apply circular phase shift after spline, then map [0, 1) -> [-pi, pi)
    let y_shifted = frac_01(y_spline + sp.shift);
    let u = y_shifted * TWO_PI - PI;

    // Exact log-derivative: ln(dy/dx)
    let deriv_num = sk.clone()
        * sk.clone()
        * (dk1 * xi.clone() * xi
            + sk * xi_prod * 2.0
            + dk * one_minus_xi.clone() * one_minus_xi);
    let deriv_den = denom.clone() * denom;
    let log_det_elem = (deriv_num / deriv_den).clamp_min(1e-12).log();
    let log_det = log_det_elem.sum_dim(1).reshape([b]);

    (u, log_det)
}

/// Exact inverse Circular RQS: `u in [-pi, pi] -> z in [-pi, pi]` and exact `log |det dz/du|` (`[B]`).
pub fn circular_rqs_inverse(u: Tensor<2>, raw_params: Tensor<3>, n_bins: usize) -> (Tensor<2>, Tensor<1>) {
    let [b, _m] = u.dims();
    let sp = unpack_params(raw_params, n_bins);

    // Map [-pi, pi] -> [0, 1) and undo circular phase shift BEFORE inverting spline
    let y_shifted = frac_01((u + PI) / TWO_PI);
    let y = frac_01(y_shifted - sp.shift);

    let mask = select_bin_mask(&y, &sp.cum_y, &sp.h, n_bins);
    let xk = gather_bin(sp.cum_x, &mask);
    let wk = gather_bin(sp.w, &mask);
    let yk = gather_bin(sp.cum_y, &mask);
    let hk = gather_bin(sp.h, &mask);
    let dk = gather_bin(sp.d_left, &mask);
    let dk1 = gather_bin(sp.d_right, &mask);

    let sk = hk.clone() / wk.clone();
    let dy = (y - yk).clamp_min(0.0);
    let delta_d = dk1.clone() + dk.clone() - sk.clone() * 2.0;

    // Quadratic coefficients: a*xi^2 + b*xi + c = 0 (singularity-free Citardauq root)
    let qa = hk.clone() * (sk.clone() - dk.clone()) + dy.clone() * delta_d.clone();
    let qb = hk * dk.clone() - dy.clone() * delta_d.clone();
    let qc = -sk.clone() * dy.clone();

    let disc = (qb.clone() * qb.clone() - qa * qc * 4.0).clamp_min(0.0);
    let xi = ((sk.clone() * dy * 2.0) / (qb + disc.sqrt()).clamp_min(1e-12)).clamp(0.0, 1.0);
    let x = xk + wk * xi.clone();

    let z = x * TWO_PI - PI;

    // Exact inverse log-derivative: -ln(dy/dx(xi))
    let one_minus_xi = -xi.clone() + 1.0;
    let xi_prod = xi.clone() * one_minus_xi.clone();
    let denom = sk.clone() + delta_d * xi_prod.clone();
    let deriv_num = sk.clone()
        * sk.clone()
        * (dk1 * xi.clone() * xi
            + sk * xi_prod * 2.0
            + dk * one_minus_xi.clone() * one_minus_xi);
    let deriv_den = denom.clone() * denom;
    let log_det_elem = -(deriv_num / deriv_den).clamp_min(1e-12).log();
    let log_det = log_det_elem.sum_dim(1).reshape([b]);

    (z, log_det)
}
