use anyhow::Result;
use candle_core::Tensor;
use candle_nn::ops::softmax;

/// If a mask is supplied, then it will apply it against the qk.
/// expected input and output tensors:
/// [batch, sequence, heads, head dims] -> [batch, heads, sequence, head dims]
pub fn compute_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    mask: Option<&Tensor>,
) -> Result<Tensor> {
    let key_dimension = key.shape().dims().len();
    let scale = (key.dim(key_dimension - 1)? as f64).sqrt();

    let mut qk = (query.matmul(&key.t()?)? / scale as f64)?;

    if let Some(mask) = mask {
        qk = qk.broadcast_add(mask)?;
    }

    let softmaxed = softmax(&qk, key_dimension - 1)?;

    Ok(softmaxed.matmul(value)?)
}
