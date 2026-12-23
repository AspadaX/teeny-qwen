use anyhow::Result;
use candle_core::{Device, Tensor};

/// Shapes: [b, s, h, d]
pub fn create_causal_mask(query: &Tensor, key: &Tensor, device: &Device) -> Result<Tensor> {
    let key_sequence = key.dim(1)?;
    let query_sequence = query.dim(1)?;

    // Key.sequence.length >= Query.sequence.length, always
    // Key.sequence - Query.sequence = offset / cache
    let offset = key_sequence - query_sequence;

    // Total size of a mask
    let mut mask: Vec<f32> = Vec::with_capacity(key_sequence * query_sequence);

    for t in 0..query_sequence {
        for s in 0..key_sequence {
            // Condition to not mask: K.sequence.i <= offset - Query.sequence.i
            if s <= offset + t {
                mask.push(0.0);
                continue;
            }

            mask.push(f32::NEG_INFINITY);
        }
    }

    Ok(Tensor::from_vec(
        mask,
        (query_sequence, key_sequence),
        device,
    )?)
}
