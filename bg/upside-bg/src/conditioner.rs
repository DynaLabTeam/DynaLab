//! Periodic coupling-layer conditioners for Tier 2 and Tier 3 Circular RQS CG-BGs:
//! - Tier 2 (`MlpConditioner`): Periodic `(sin, cos)` MLP producing per-angle CRQS parameters.
//! - Tier 3 (`SequenceConditioner`): Variable-length amino-acid pair embedding + sinusoidal
//!   positional encoding + multi-head self-attention producing per-residue CRQS parameters.

use burn::module::Module;
use burn::nn::{
    Embedding, EmbeddingConfig, Gelu, Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig,
};
use burn::prelude::*;
use burn::tensor::activation::softmax;

/// Tier 2 per-system conditioner: encodes conditioning angles via periodic `(sin, cos)`
/// and predicts `[B, out_dim, 3*n_bins + 1]` raw Circular RQS parameters.
/// Zero-initialized output projection yields the exact identity spline at initialization.
#[derive(Module, Debug)]
pub struct MlpConditioner {
    fc1: Linear,
    ln1: LayerNorm,
    fc2: Linear,
    ln2: LayerNorm,
    out: Linear,
    act: Gelu,
    out_dim: usize,
    params_per_dim: usize,
}

#[derive(Config, Debug)]
pub struct MlpConditionerConfig {
    pub cond_dim: usize,
    pub hidden_dim: usize,
    pub out_dim: usize,
    #[config(default = 8)]
    pub n_bins: usize,
}

impl MlpConditionerConfig {
    pub fn init(&self, device: &Device) -> MlpConditioner {
        let params_per_dim = 3 * self.n_bins + 1;
        // Periodic (sin, cos) encoding doubles the input width
        let fc1 = LinearConfig::new(2 * self.cond_dim, self.hidden_dim).init(device);
        let ln1 = LayerNormConfig::new(self.hidden_dim).init(device);
        let fc2 = LinearConfig::new(self.hidden_dim, self.hidden_dim).init(device);
        let ln2 = LayerNormConfig::new(self.hidden_dim).init(device);
        let out = LinearConfig::new(self.hidden_dim, self.out_dim * params_per_dim)
            .with_initializer(Initializer::Zeros)
            .init(device);
        MlpConditioner {
            fc1,
            ln1,
            fc2,
            ln2,
            out,
            act: Gelu::new(),
            out_dim: self.out_dim,
            params_per_dim,
        }
    }
}

impl MlpConditioner {
    /// Input: `cond_angles [B, cond_dim]` in `[-pi, pi]`.
    /// Output: raw spline parameters `[B, out_dim, 3*n_bins + 1]`.
    pub fn forward(&self, cond_angles: Tensor<2>) -> Tensor<3> {
        let b = cond_angles.dims()[0];
        let feat = Tensor::cat(vec![cond_angles.clone().sin(), cond_angles.cos()], 1);
        let h = self.act.forward(self.ln1.forward(self.fc1.forward(feat)));
        let h = self.act.forward(self.ln2.forward(self.fc2.forward(h)));
        self.out
            .forward(h)
            .reshape([b, self.out_dim, self.params_per_dim])
    }
}

/// Sinusoidal positional encoding `[1, L, d_model]` matching Transformer PE so multi-head
/// self-attention distinguishes sequence order and relative residue separation `|i - j|`.
fn sinusoidal_pe(seq_len: usize, d_model: usize, device: &Device) -> Tensor<3> {
    let mut pe = vec![0.0f32; seq_len * d_model];
    for pos in 0..seq_len {
        for i in (0..d_model).step_by(2) {
            let div = (10000.0f32).powf((i as f32) / (d_model as f32));
            let angle = (pos as f32) / div;
            pe[pos * d_model + i] = angle.sin();
            if i + 1 < d_model {
                pe[pos * d_model + i + 1] = angle.cos();
            }
        }
    }
    Tensor::<1>::from_floats(pe.as_slice(), device).reshape([1, seq_len, d_model])
}

/// Tier 3 transferable conditioner: residue-pair AA embeddings + periodic `(sin, cos)` angles
/// + sinusoidal positional encoding + multi-head self-attention over variable chain lengths `L = N_res - 1`.
#[derive(Module, Debug)]
pub struct SequenceConditioner {
    aa_curr_embed: Embedding,
    aa_next_embed: Embedding,
    in_proj: Linear,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    attn_out: Linear,
    ln1: LayerNorm,
    ff1: Linear,
    ff2: Linear,
    ln2: LayerNorm,
    head: Linear,
    act: Gelu,
    d_model: usize,
    n_heads: usize,
}

#[derive(Config, Debug)]
pub struct SequenceConditionerConfig {
    #[config(default = 21)]
    pub vocab_size: usize,
    #[config(default = 64)]
    pub d_model: usize,
    #[config(default = 4)]
    pub n_heads: usize,
    #[config(default = 128)]
    pub ff_dim: usize,
    #[config(default = 8)]
    pub n_bins: usize,
}

impl SequenceConditionerConfig {
    pub fn init(&self, device: &Device) -> SequenceConditioner {
        assert_eq!(
            self.d_model % self.n_heads,
            0,
            "d_model ({}) must be divisible by n_heads ({})",
            self.d_model,
            self.n_heads
        );
        let d = self.d_model;
        let params_per_dim = 3 * self.n_bins + 1;
        SequenceConditioner {
            aa_curr_embed: EmbeddingConfig::new(self.vocab_size, d).init(device),
            aa_next_embed: EmbeddingConfig::new(self.vocab_size, d).init(device),
            in_proj: LinearConfig::new(2, d).init(device),
            q_proj: LinearConfig::new(d, d).init(device),
            k_proj: LinearConfig::new(d, d).init(device),
            v_proj: LinearConfig::new(d, d).init(device),
            attn_out: LinearConfig::new(d, d).init(device),
            ln1: LayerNormConfig::new(d).init(device),
            ff1: LinearConfig::new(d, self.ff_dim).init(device),
            ff2: LinearConfig::new(self.ff_dim, d).init(device),
            ln2: LayerNormConfig::new(d).init(device),
            head: LinearConfig::new(d, params_per_dim)
                .with_initializer(Initializer::Zeros)
                .init(device),
            act: Gelu::new(),
            d_model: d,
            n_heads: self.n_heads,
        }
    }
}

impl SequenceConditioner {
    /// Forward pass for variable chain length `L = N_res - 1`:
    /// - `aa_tokens`: `[B, N_res]` integer residue IDs in `0..21` (or `[B, L]` if pre-aligned)
    /// - `cond_angle`: `[B, L]` conditioning half-torsions in `[-pi, pi]`
    /// Returns raw CRQS parameters `[B, L, 3*n_bins + 1]`.
    pub fn forward(&self, aa_tokens: Tensor<2, Int>, cond_angle: Tensor<2>) -> Tensor<3> {
        let [b, l] = cond_angle.dims();
        let aa_len = aa_tokens.dims()[1];
        let device = cond_angle.device();

        let (aa_curr, aa_next) = if aa_len == l + 1 {
            (
                aa_tokens.clone().slice([0..b, 0..l]),
                aa_tokens.slice([0..b, 1..(l + 1)]),
            )
        } else {
            assert_eq!(aa_len, l, "aa_tokens width must be L or L+1");
            (aa_tokens.clone(), aa_tokens)
        };

        let sin_a = cond_angle.clone().sin().reshape([b, l, 1]);
        let cos_a = cond_angle.cos().reshape([b, l, 1]);
        let ang_feat = Tensor::cat(vec![sin_a, cos_a], 2);

        let pe = sinusoidal_pe(l, self.d_model, &device);
        let x = self.aa_curr_embed.forward(aa_curr)
            + self.aa_next_embed.forward(aa_next)
            + self.in_proj.forward(ang_feat)
            + pe;

        // Multi-head self-attention: [B, H, L, head_dim]
        let h = self.n_heads;
        let hd = self.d_model / h;
        let q = self
            .q_proj
            .forward(x.clone())
            .reshape([b, l, h, hd])
            .swap_dims(1, 2);
        let k = self
            .k_proj
            .forward(x.clone())
            .reshape([b, l, h, hd])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(x.clone())
            .reshape([b, l, h, hd])
            .swap_dims(1, 2);

        let scale = (hd as f32).sqrt().recip();
        let scores = q.matmul(k.swap_dims(2, 3)) * scale; // [B, H, L, L]
        let weights = softmax(scores, 3);
        let ctx = weights
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([b, l, self.d_model]);
        let attn = self.attn_out.forward(ctx);

        let h1 = self.ln1.forward(x + attn);
        let ff = self.ff2.forward(self.act.forward(self.ff1.forward(h1.clone())));
        let h2 = self.ln2.forward(h1 + ff);

        self.head.forward(h2)
    }
}
