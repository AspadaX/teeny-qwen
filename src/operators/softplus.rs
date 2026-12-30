use anyhow::Result;
use candle_core::Tensor;

pub fn softplus(x: &Tensor) -> Result<Tensor> {
    let correction = (x.abs()?.neg()?.exp()? + 1.0)?.log()?;
    let positive = x.maximum(0)?;

    Ok((correction + positive)?)
}
