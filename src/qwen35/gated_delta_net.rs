use anyhow::Result;
use candle_core::{IndexOp, Tensor};
use candle_nn::ops::{rms_norm, sigmoid, softmax};

use crate::{operators::softplus::softplus, qwen35::DeltaNetConfig};

/// |    2 | blk.0.ssm_a                      | Block 0 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
/// |    3 | blk.0.ssm_conv1d.weight          | Block 0 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
/// |    4 | blk.0.ssm_dt.bias                | Block 0 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
/// |    5 | blk.0.ssm_beta_alpha.weight      | Block 0 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
/// |    6 | blk.0.attn_qkv_gate.weight       | Block 0 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
/// |    7 | blk.0.ssm_norm.weight            | Block 0 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
/// |    8 | blk.0.ssm_out.weight             | Block 0 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
///
///     const int64_t d_inner      = hparams.ssm_d_inner;
///
/// const int64_t n_seqs       = ubatch.n_seqs;
/// const int64_t head_k_dim   = hparams.ssm_d_state;
/// const int64_t num_k_heads  = hparams.ssm_n_group;
/// const int64_t num_v_heads  = hparams.ssm_dt_rank;
/// const int64_t head_v_dim   = d_inner / num_v_heads;
/// const int64_t n_seq_tokens = ubatch.n_seq_tokens;
///
/// [out, in]
pub struct GatedDeltaNetWeights {
    pub a: Tensor,
    pub conv1d: Tensor,
    pub dt: Tensor,
    /// [beta, alpha]
    pub beta_alpha: Tensor,
    /// [Wb, Wa]
    pub attention_query_key_value_gate: Tensor,
    pub norm: Tensor,
    pub output: Tensor,
}

pub fn compute_gated_delta_net(
    hidden_states: &Tensor,
    weights: &GatedDeltaNetWeights,
    config: &DeltaNetConfig,
    rms_norm_epsilon: f32,
) -> Result<Tensor> {
    let (batch, sequence, hidden_dimension) = hidden_states.dims3()?;
    let hidden_states = hidden_states.reshape((batch * sequence, hidden_dimension))?;

    let normalized_hidden_states = rms_norm(&hidden_states, &weights.norm, rms_norm_epsilon)?;

    let ba = normalized_hidden_states.matmul(&weights.beta_alpha.t()?)?;
    let uz = normalized_hidden_states
        // [bs, h] * [in, out]
        .matmul(&weights.attention_query_key_value_gate.t()?)?;

    let b = ba.narrow(1, 0, config.value_heads)?;
    let a = ba.narrow(1, config.value_heads, config.value_heads)?;

    let (channels, kernel_size) = weights.conv1d.dims2()?;

    // in len, we use query and key's total head dims to plus value's, because they
    // are fused together to form an u
    let u = uz.narrow(
        1,
        0,
        (config.key_heads * 2 * config.key_head_dimension)
            + (config.value_heads * config.value_head_dimension),
    )?; // [b * s, d]
    let z = uz.narrow(
        1,
        channels,
        config.value_heads * config.value_head_dimension,
    )?;

    let u_reshaped = u
        .reshape((batch, sequence, *u.dims().last().unwrap()))?
        .t()?
        .pad_with_zeros(2, kernel_size - 1, 0)?;
    let convoluted_u = u_reshaped
        .conv1d(&weights.conv1d.unsqueeze(1)?, 0, 1, 1, channels)?
        .silu()?
        .t()?; // [b, s, d]

    // Split query, key and value back after conv1d
    let query = convoluted_u
        .narrow(2, 0, config.key_heads * config.key_head_dimension)?
        .reshape((batch, sequence, config.key_heads, config.key_head_dimension))?;
    let key = convoluted_u
        .narrow(
            2,
            config.key_heads * config.key_head_dimension,
            config.key_heads * config.key_head_dimension,
        )?
        .reshape((batch, sequence, config.key_heads, config.key_head_dimension))?;
    let value = convoluted_u
        .narrow(
            2,
            (config.key_heads * config.key_head_dimension) * 2,
            config.value_heads * config.value_head_dimension,
        )?
        .reshape((
            batch,
            sequence,
            config.value_heads,
            config.value_head_dimension,
        ))?;

    let g = weights
        .a
        .broadcast_mul(&softplus(&a.broadcast_add(&weights.dt)?)?)?;

    // Shaped to [b, s, h]
    let alpha_t = g.exp()?.reshape((batch, sequence, config.value_heads))?;
    let beta_t = sigmoid(&b)?.reshape((batch, sequence, config.value_heads))?;

    Ok(())
}
