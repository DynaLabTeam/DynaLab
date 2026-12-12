# `upside-bg` — Coarse-Grained Boltzmann Generators for DynaLab (Rust Burn 0.22 + WGPU)

`upside-bg` implements **Tier 2** (per-system) and **Tier 3** (variable-length sequence-conditioned) **Coarse-Grained Boltzmann Generators (CG-BGs)** targeting the Upside `(N, CA, C)` backbone Potential of Mean Force (`libupside.so`), aligned with the theoretical framework of Chen, Zhao, Eckwert & Zavadlav (*"Coarse-Grained Boltzmann Generators"*, [arXiv:2602.10637](https://arxiv.org/abs/2602.10637), ICML 2026).

## Architecture (Concrete v1)

- **Exact Periodic Torus Flow (`src/spline.rs`, `src/flow.rs`)**:
  - Uses **Circular Rational Quadratic Splines (CRQS)** (Durkan et al. 2019; Rezende et al. 2020) with $C^1$ boundary slope matching ($d_K = d_0$) and a learned circular phase shift on $[-\pi, \pi]^{2(N_{\text{res}}-1)}$.
  - Base distribution is $\text{Uniform}[-\pi, \pi]^D$ ($\log p_0 = -D \ln(2\pi)$), eliminating $\pm\pi$ branch-cut wrap bias and light-tailed importance-weight degeneracy.
  - Analytical $\log|\det J|$ is computed in $O(1)$ forward/inverse passes (no ODE solver or autodiff divergence blowup), making local WGPU and future browser WebGPU execution practical.
- **Tier 2 (`TorsionalFlow`)**:
  - Alternating checkerboard $(\psi \leftrightarrow \phi)$ CRQS coupling stack with periodic `(sin, cos)` `MlpConditioner` (`src/conditioner.rs`).
- **Tier 3 (`TransferableTorsionalFlow`)**:
  - Variable-length sequence-conditioned CRQS coupling stack using residue-pair amino-acid embeddings `(aa_r, aa_{r+1})`, periodic `(sin, cos)` angle features, sinusoidal positional encoding, and multi-head self-attention. Trains jointly across multiple protein lengths and supports zero-shot generation via idealized Engh-Huber peptide geometry (`BackboneTemplate::idealized`).
- **TAB Geometry & Upside PMF Oracle (`src/geometry.rs`, `src/oracle.rs`)**:
  - Exact NeRF/TAB reconstruction (`< 1e-4` Å zero-delta round-trip), equilibrium-averaged `BackboneTemplate::from_ensemble`, and dynamic `libloading` FFI into `obj/libupside.so` (Upside's rotamer-marginalized CG PMF).
- **Training, Clipped Reweighting & Multi-T T-REMD Seeding (`src/trainer.rs`, `src/main.rs`)**:
  - Burn 0.22 `device.autodiff()` MLE trainer with AdamW weight decay, cosine LR decay, periodic angular smoothing (`train_noise_std`), 90/10 train/val split, and best-validation checkpointing.
  - Exact Boltzmann importance reweighting $w_i \propto \exp(-\beta U_i - \log q_i)$ with **top-1% log-weight clipping** (Chen et al. Algorithm 3 & Appendix G.2) and log-space deduplicated **multi-temperature systematic resampling** for T-REMD `JobSpec.initial_structures[]`.

## CLI Usage

```bash
# Build with WGPU (GPU) + Flex (CPU) backends
cd bg/upside-bg && cargo build --release

# Tier 2 per-system CRQS training, sampling, reweighting & multi-T seeding
./target/release/upside-bg train-sample input_t2.json output_t2.json --backend wgpu

# Tier 3 multi-protein sequence-conditioned CRQS training & target sampling
./target/release/upside-bg train-sample-tier3 input_t3.json output_t3.json --backend wgpu
```

## Measured v1 Benchmark Results (NVIDIA RTX A2000 12GB, Burn 0.22.1 WGPU)

| Benchmark | Backend | Train Time | Sample Time | Metric Highlights |
| :--- | :--- | ---: | ---: | :--- |
| **Test #17 Unit Suite** (TAB, Tier 2 8×8 Jacobian, Tier 3 unseen `L=20`, 1% clip, WGPU vs Flex parity) | WGPU + Flex | — | — | **5/5 passed** (`1.44s`), `< 1e-4` WGPU-vs-Flex parity |
| **Test #18a — AGDA Tetrapeptide (6 DOFs)** Biased $T=1.10 \to$ Target $T=0.60$ vs. 4-rep T-REMD Ref | WGPU | `19.51s` | `62.4ms` (2,048 samples) | **ESS(1%) = `201.8` (`10.0%`)**, raw = `5.1%`; **JS `0.0828 -> 0.0261` (-68.5%)**; **PMF err `2.44 -> 0.92` (-62.5%)**; Mean E `6.62 -> 2.15` |
| **Test #18b — Ubiquitin `1ubq.pdb` (76 res, 150 DOFs)** Tier 2 CRQS → 4-rep T-REMD (`T=0.65..0.95`) | WGPU | `11.49s` | `11.3ms` (96 samples) | `minE = -77.2`; Multi-T seeds `E = [-77.2, -26.8, 6.6, 18.2]`; 4/4 T-REMD replicas stable (0 NaNs) |
| **Test #18c — Tier 3 Multi-Length (`L=14 + L=76`)** Joint training → zero-shot idealized target (`L=14`) | WGPU | `4.60s` | `8.2ms` (64 samples) | Per-DOF NLL `1.622 -> 0.208`; `minE = 5.42`; ESS(1%) = `2.5%` |

## Licensing

`bg/upside-bg/` is decoupled from the GPLv2 Upside C++ engine and communicates exclusively via JSON CLI payloads and runtime dynamic loading (`libloading`) of `libupside.so`.
