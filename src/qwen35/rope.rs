//! RoPE cos/sin tables for Qwen3.5 partial rotary embeddings.

use anyhow::{Result, anyhow, bail};
use candle_core::{D, Device, Tensor};
use candle_nn::rotary_emb::rope_thd;

use super::AttentionConfig;

/// Cos and sin tables for `candle_nn::rotary_emb::rope`.
pub struct RopeTables {
    /// `[sequence, rope_dimension / 2]`.
    pub cos: Tensor,
    /// `[sequence, rope_dimension / 2]`.
    pub sin: Tensor,
}

/// Builds the RoPE tables for positions `first_position..first_position + sequence`.
///
/// Row `t`, column `i` holds `cos(angle)` and `sin(angle)` with
/// `angle = (first_position + t) / rope_frequency_base^(2i / rope_dimension)`.
/// Column `i` rotates the NEOX pair `(i, i + rope_dimension / 2)`.
/// Both tables are `f32` on `device`.
pub fn compute_rope_tables(
    first_position: usize,
    sequence: usize,
    config: &AttentionConfig,
    device: &Device,
) -> Result<RopeTables> {
    let rotation_pairs = config.rope_dimension / 2;

    let frequency: Vec<f32> = (0..rotation_pairs)
        .map(|pair_index| {
            1.0 / config
                .rope_frequency_base
                .powf((pair_index as f32 * 2.0) / config.rope_dimension as f32)
        })
        .collect();

    let frequency = Tensor::from_vec(frequency, (1, rotation_pairs), device)?;

    let positions = Tensor::arange(
        first_position as u32,
        (first_position + sequence) as u32,
        device,
    )?
    .to_dtype(candle_core::DType::F32)?
    .reshape((sequence, 1))?;

    let angles = positions.matmul(&frequency)?;

    Ok(RopeTables {
        cos: angles.cos()?,
        sin: angles.sin()?,
    })
}

/// The partial rope only rotates the first chunk of a tensor
pub fn compute_partial_rope(
    xs: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    sequence: usize,
    rope_dimension: usize,
) -> Result<Tensor> {
    let expected_table_shape = [sequence, rope_dimension / 2];

    if cos.dims() != expected_table_shape || sin.dims() != expected_table_shape {
        return Err(anyhow!(
            "Wrong cos and sin talbe shape, expected: {:?}",
            expected_table_shape
        ));
    }

    let left_not_to_rope_length = xs.dim(D::Minus1)? - rope_dimension;

    let to_rope = xs.narrow(D::Minus1, 0, rope_dimension)?.contiguous()?;
    let not_to_rope = xs.narrow(D::Minus1, rope_dimension, left_not_to_rope_length)?;

    Ok(Tensor::cat(
        &[&rope_thd(&to_rope, cos, sin)?, &not_to_rope],
        D::Minus1,
    )?)
}
