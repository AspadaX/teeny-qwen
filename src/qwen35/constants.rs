//! Constants of the Qwen3.5 architecture, kept in one place.

/// Expected value of `general.architecture`, and the prefix of its metadata keys.
pub const ARCHITECTURE: &str = "qwen35";

// GGUF metadata keys, relative to the architecture prefix (`block_count` is stored as
// `qwen35.block_count`). Read them through `Metadata::scope_to_architecture`.

/// Total blocks in the file: main stack plus MTP blocks.
pub const BLOCK_COUNT_KEY: &str = "block_count";
/// Number of trailing multi-token-prediction blocks.
pub const NEXT_N_PREDICT_LAYERS_KEY: &str = "nextn_predict_layers";
pub const FULL_ATTENTION_INTERVAL_KEY: &str = "full_attention_interval";
/// Per-block flags: `true` means Gated DeltaNet, `false` means full attention.
pub const RECURRENT_LAYERS_KEY: &str = "attention.recurrent_layers";
pub const CONTEXT_LENGTH_KEY: &str = "context_length";
/// Hidden size.
pub const EMBEDDING_LENGTH_KEY: &str = "embedding_length";
/// Intermediate size of the MLP.
pub const FEED_FORWARD_LENGTH_KEY: &str = "feed_forward_length";
pub const RMS_NORM_EPSILON_KEY: &str = "attention.layer_norm_rms_epsilon";

// Full attention.
pub const ATTENTION_HEAD_COUNT_KEY: &str = "attention.head_count";
pub const ATTENTION_KEY_VALUE_HEAD_COUNT_KEY: &str = "attention.head_count_kv";
/// Per-head dimension of the key.
pub const ATTENTION_KEY_LENGTH_KEY: &str = "attention.key_length";
/// Per-head dimension of the value.
pub const ATTENTION_VALUE_LENGTH_KEY: &str = "attention.value_length";
pub const ROPE_DIMENSION_COUNT_KEY: &str = "rope.dimension_count";
pub const ROPE_FREQUENCY_BASE_KEY: &str = "rope.freq_base";

// Gated DeltaNet.
pub const SSM_CONVOLUTION_KERNEL_KEY: &str = "ssm.conv_kernel";
/// Query/key head count.
pub const SSM_GROUP_COUNT_KEY: &str = "ssm.group_count";
/// Value head count.
pub const SSM_TIME_STEP_RANK_KEY: &str = "ssm.time_step_rank";
/// Per-head query/key dimension.
pub const SSM_STATE_SIZE_KEY: &str = "ssm.state_size";
/// Value head count * per-head value dimension.
pub const SSM_INNER_SIZE_KEY: &str = "ssm.inner_size";

// GGUF tensor names. Per-layer names are suffixes; join them with
// [`super::tensor_names::build_block_name`].

pub const TOKEN_EMBEDDING: &str = "token_embd.weight";
pub const OUTPUT_NORM: &str = "output_norm.weight";
/// Absent when the lm_head is tied to [`TOKEN_EMBEDDING`].
pub const OUTPUT: &str = "output.weight";

// Shared by every layer.
pub const ATTENTION_NORM: &str = "attn_norm.weight";
pub const POST_ATTENTION_NORM: &str = "post_attention_norm.weight";
pub const FFN_GATE: &str = "ffn_gate.weight";
pub const FFN_UP: &str = "ffn_up.weight";
pub const FFN_DOWN: &str = "ffn_down.weight";

// Full (gated) attention layers.
/// Query and output gate, fused: `[2 * head_count * head_dimension, hidden_size]`.
pub const ATTENTION_QUERY: &str = "attn_q.weight";
pub const ATTENTION_KEY: &str = "attn_k.weight";
pub const ATTENTION_VALUE: &str = "attn_v.weight";
pub const ATTENTION_OUTPUT: &str = "attn_output.weight";
pub const ATTENTION_QUERY_NORM: &str = "attn_q_norm.weight";
pub const ATTENTION_KEY_NORM: &str = "attn_k_norm.weight";

// Gated DeltaNet layers. Projections come in two layouts, see `DeltaNetTensorLayout`.
/// Fused layout: query, key, value and z (output gate) in one matrix.
pub const ATTENTION_QUERY_KEY_VALUE_GATE: &str = "attn_qkv_gate.weight";
/// Fused layout: beta (write strength) and alpha (decay input) in one matrix.
pub const SSM_BETA_ALPHA: &str = "ssm_beta_alpha.weight";
/// Split layout: query, key, value.
pub const ATTENTION_QUERY_KEY_VALUE: &str = "attn_qkv.weight";
/// Split layout: z (output gate).
pub const ATTENTION_GATE: &str = "attn_gate.weight";
/// Split layout: beta.
pub const SSM_BETA: &str = "ssm_beta.weight";
/// Split layout: alpha.
pub const SSM_ALPHA: &str = "ssm_alpha.weight";
/// Depthwise causal convolution over query, key, value.
pub const SSM_CONVOLUTION_1D: &str = "ssm_conv1d.weight";
pub const SSM_A: &str = "ssm_a";
/// Bias of the time step (delta t).
pub const SSM_TIME_STEP_BIAS: &str = "ssm_dt.bias";
pub const SSM_NORM: &str = "ssm_norm.weight";
pub const SSM_OUTPUT: &str = "ssm_out.weight";
