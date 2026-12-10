use anyhow::Result;
use candle_core::Tensor;

pub fn compute_rms(tensor: &Tensor) -> Result<Tensor> {
    let sum = tensor.sqr()?.sum_all()?;

    let n = sum.elem_count() as f64;

    Ok((sum / n)?)
}

pub fn compute_rms_norm(tensor: &Tensor, g: &Tensor) -> Result<Tensor> {
    let rms = compute_rms(tensor)?;

    Ok((tensor * g / rms)?)
}
