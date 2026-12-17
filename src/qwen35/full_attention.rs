//! Qwen3.5 full (gated) attention layer.

use anyhow::{Result, bail};
use candle_core::{D, Tensor};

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
    // [batch, sequence, in] - hidden_states
    let (batch, sequence, hidden_dimension) = hidden_states.dims3()?;
    // We need 2D tensor for computing with query weight, which is 2D
    let hidden_states = hidden_states.reshape((batch * sequence, hidden_dimension))?;

    // Linear projection, y = Wx + b
    // However, b is dropped.
    //
    // For q and gate, we need to reshape them into [batch, sequence, heads, head dims * 2] first,
    // because q and gate are fused together in qwen35 arch.
    let fused_query_gate = hidden_states.matmul(&weights.query.t()?)?.reshape((
        batch,
        sequence,
        config.head_count,
        config.head_dimension * 2,
    ))?;

    // Split the fused q gate weight into two along the last dim, which is head dim.
    // Then we get the q and gate.
    let splited_q_gate = fused_query_gate.chunk(2, D::Minus1)?;
    let q = splited_q_gate[0].contiguous()?;
    let gate = splited_q_gate[1].contiguous()?;

    let k = hidden_states.matmul(&weights.key.t()?)?.reshape((
        batch,
        sequence,
        config.key_value_head_count,
        config.head_dimension,
    ))?;
    let v = hidden_states.matmul(&weights.value.t()?)?.reshape((
        batch,
        sequence,
        config.key_value_head_count,
        config.head_dimension,
    ))?;

    // Normalize Q and K

    // Partial RoPE

    // KV Cache

    // Groupped Query Attention

    // Concat the heads
    bail!(
        "compute_full_attention is not implemented yet; start with step_1 in tests/full_attention.rs"
    )
}
