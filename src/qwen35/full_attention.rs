//! Qwen3.5 full (gated) attention layer.

use anyhow::Result;
use candle_core::{D, Tensor};
use candle_nn::ops::{rms_norm, sigmoid};

use crate::qwen35::{
    attention::compute_attention, mask::create_causal_mask, rope::compute_partial_rope,
};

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
/// same shape.
///
/// `rope_cos` and `rope_sin` are `[sequence, rope_dimension / 2]`, the layout
/// `candle_nn::rotary_emb::rope` expects. Row `t` holds `cos(angle)` and
/// `sin(angle)` for the token at row `t`, with
/// `angle_i = position_t / rope_frequency_base^(2i / rope_dimension)`.
/// Column `i` rotates the NEOX pair `(i, i + rope_dimension / 2)`. The caller
/// chooses the positions, so the tables also encode where the sequence starts.
pub fn compute_full_attention(
    hidden_states: &Tensor,
    rope_cos: &Tensor,
    rope_sin: &Tensor,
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
    let splited_query_gate = fused_query_gate.chunk(2, D::Minus1)?;
    // [batch, sequence, heads, head dims]
    let query = splited_query_gate[0].contiguous()?;
    let gate = splited_query_gate[1].contiguous()?;

    // hidden_states: [B * S, in]
    // key: [out, in], after being transposed: [in, out]
    // Result without rehsape: [B * S, out]
    // After reshape: [B, S, 2, 256]
    let key = hidden_states.matmul(&weights.key.t()?)?.reshape((
        batch,
        sequence,
        config.key_value_head_count,
        config.head_dimension,
    ))?;
    let value = hidden_states.matmul(&weights.value.t()?)?.reshape((
        batch,
        sequence,
        config.key_value_head_count,
        config.head_dimension,
    ))?;

    // Normalize Q and K
    let normalized_query = rms_norm(&query, &weights.query_norm, rms_norm_epsilon)?;
    let normalized_key = rms_norm(&key, &weights.key_norm, rms_norm_epsilon)?;

    let causal_mask = create_causal_mask(&query, &key, hidden_states.device())?;

    // Partial RoPE, for feeding model positional info of the input tokens
    // by rotating the first half of the input tokens differently.
    //
    // Shape for xs: [batch, sequence, heads, dim]
    let roped_query = compute_partial_rope(
        &normalized_query,
        rope_cos,
        rope_sin,
        sequence,
        config.rope_dimension,
    )?;
    let roped_key = compute_partial_rope(
        &normalized_key,
        rope_cos,
        rope_sin,
        sequence,
        config.rope_dimension,
    )?;

    // Groupped Query Attention
    let g = config.head_count / config.key_value_head_count;
    let key = roped_key.unsqueeze(3)?.repeat((1, 1, 1, g, 1))?.reshape((
        batch,
        sequence,
        config.head_count,
        config.head_dimension,
    ))?;
    let value = value.unsqueeze(3)?.repeat((1, 1, 1, g, 1))?.reshape((
        batch,
        sequence,
        config.head_count,
        config.head_dimension,
    ))?;

    // [batch, sequence, heads, head dims] -> [batch, heads, sequence, head dims]
    let attention = compute_attention(
        &roped_query.transpose(1, 2)?.contiguous()?,
        &key.transpose(1, 2)?.contiguous()?,
        &value.transpose(1, 2)?.contiguous()?,
        Some(&causal_mask),
    )?;

    let output = attention
        .broadcast_mul(&sigmoid(&gate.transpose(1, 2)?.contiguous()?)?)?
        // [batch, heads, sequence, head dims] -> [batch, sequence, heads, head dims]
        .transpose(1, 2)?;

    let merged = output
        // merge b and s, heads and head dims
        .reshape((
            output.dims()[0] * output.dims()[1],
            output.dims()[2] * output.dims()[3],
        ))?
        // project out
        .matmul(&weights.output.t()?)?;

    // Reshape to match the hidden_states at start
    Ok(merged.reshape((batch, sequence, hidden_dimension))?)
}
