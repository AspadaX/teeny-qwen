//! Qwen3.5 full (gated) attention layer.

use anyhow::{Result, bail};
use candle_core::Tensor;

use super::AttentionConfig;

/// Weights of one Qwen3.5 full-attention layer, in GGUF orientation.
///
/// A linear layer computes `input · weightᵀ`, so every weight is stored as
/// `[output, input]`.
pub struct FullAttentionWeights {
    /// `[2 * head_count * head_dimension, hidden_size]`.
    /// Each head stores its query first, then its output gate.
    pub query: Tensor,
    /// `[key_value_head_count * head_dimension, hidden_size]`.
    pub key: Tensor,
    /// `[key_value_head_count * head_dimension, hidden_size]`.
    pub value: Tensor,
    /// `[hidden_size, head_count * head_dimension]`.
    pub output: Tensor,
    /// `[head_dimension]`, applied per query head before RoPE.
    pub query_norm: Tensor,
    /// `[head_dimension]`, applied per key head before RoPE.
    pub key_norm: Tensor,
}

/// Runs one Qwen3.5 full-attention layer on a fresh sequence.
///
/// `hidden_states` is `[batch, sequence, hidden_size]`; the result has the
/// same shape. Text positions are `0..sequence`.
pub fn compute_full_attention(
    hidden_states: &Tensor,
    weights: &FullAttentionWeights,
    config: &AttentionConfig,
    rms_norm_epsilon: f32,
) -> Result<Tensor> {
    // RMSNorm

    // Linear projection, y = Wx + b
    // However, b is dropped.

    // Normalize Q and K

    // Partial RoPE

    // KV Cache

    // Groupped Query Attention

    // Concat the heads
    bail!(
        "compute_full_attention is not implemented yet; start with step_1 in tests/full_attention.rs"
    )
}
