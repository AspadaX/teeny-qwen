use anyhow::Result;
use candle_core::Tensor;
use candle_nn::ops::softmax;

/// query, key, value shapes: [batch, sequence, number of heads, attention heads]
///
/// However, it seems that gguf has already switched the dims, which looks like:
/// [batch, heads, sequence, head dim]
pub fn compute_attention(query: &Tensor, key: &Tensor, value: &Tensor) -> Result<Tensor> {
    let key_dimension = key.shape().dims().len();
    let scale = (key.dim(key_dimension - 1)? as f64).sqrt();

    let qk = (query.matmul(&key.t()?)? / scale as f64)?;

    let softmaxed = softmax(&qk, key_dimension - 1)?;

    Ok(softmaxed.matmul(value)?)
}
