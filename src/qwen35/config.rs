use anyhow::{Result, bail, ensure};

use super::{
    constants::{self, ARCHITECTURE},
    tensor_names::build_block_name,
};
use crate::gguf::{
    GGUFFile,
    constants::{TOKENIZER_EOS_TOKEN_ID_KEY, TOKENIZER_TOKENS_KEY},
};

/// Which token mixer a layer uses. Every layer also has the same MLP.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    GatedDeltaNet,
    FullAttention,
}

impl LayerKind {
    /// Every `interval`-th layer (1-based) is full attention, the rest are DeltaNet.
    pub fn determine_from_interval(layer_index: usize, interval: usize) -> Self {
        match (layer_index + 1) % interval {
            0 => LayerKind::FullAttention,
            _ => LayerKind::GatedDeltaNet,
        }
    }

    /// `recurrent_layers` flag: `true` is DeltaNet, `false` is full attention.
    pub fn determine_from_recurrent_flag(is_recurrent: bool) -> Self {
        match is_recurrent {
            true => LayerKind::GatedDeltaNet,
            false => LayerKind::FullAttention,
        }
    }
}

/// Hyperparameters of the full (gated) attention layers.
#[derive(Debug, Clone)]
pub struct AttentionConfig {
    pub head_count: usize,
    pub key_value_head_count: usize,
    /// Per-head dimension for query, key and value (`key_length == value_length`).
    pub head_dimension: usize,
    /// Partial RoPE: only the first `rope_dimension` dimensions of each head rotate.
    pub rope_dimension: usize,
    pub rope_frequency_base: f32,
}

impl AttentionConfig {
    /// `head_count * head_dimension`
    pub fn get_query_dimension(&self) -> usize {
        self.head_count * self.head_dimension
    }

    /// `key_value_head_count * head_dimension`
    pub fn get_key_value_dimension(&self) -> usize {
        self.key_value_head_count * self.head_dimension
    }

    /// Output width of `attn_q`: query plus an equally sized output gate.
    pub fn get_query_projection_dimension(&self) -> usize {
        2 * self.get_query_dimension()
    }
}

/// How a file stores the DeltaNet input projections. Same math, different converters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaNetTensorLayout {
    /// `attn_qkv_gate` (query+key+value+z) and `ssm_beta_alpha` (beta+alpha).
    Fused,
    /// `attn_qkv` (query+key+value), `attn_gate` (z), `ssm_beta`, `ssm_alpha`.
    Split,
}

/// Hyperparameters of the Gated DeltaNet (linear attention) layers.
#[derive(Debug, Clone)]
pub struct DeltaNetConfig {
    pub tensor_layout: DeltaNetTensorLayout,
    pub convolution_kernel: usize,
    /// Query/key heads (`ssm.group_count`).
    pub key_heads: usize,
    /// Value heads (`ssm.time_step_rank`). A multiple of `key_heads`.
    pub value_heads: usize,
    /// Per-head query/key dimension (`ssm.state_size`).
    pub key_head_dimension: usize,
    /// Per-head value dimension (`ssm.inner_size / value_heads`).
    pub value_head_dimension: usize,
    /// `value_heads * value_head_dimension` (`ssm.inner_size`).
    pub inner_size: usize,
}

impl DeltaNetConfig {
    /// Width of the query (and of the key): `key_heads * key_head_dimension`.
    pub fn get_key_dimension(&self) -> usize {
        self.key_heads * self.key_head_dimension
    }

    /// Width of the value (and of the gate z).
    pub fn get_value_dimension(&self) -> usize {
        self.inner_size
    }

    /// Channels of the short convolution: query + key + value.
    pub fn get_convolution_dimension(&self) -> usize {
        2 * self.get_key_dimension() + self.get_value_dimension()
    }

    /// Output width of `attn_qkv_gate`: query + key + value + z.
    pub fn get_input_projection_dimension(&self) -> usize {
        self.get_convolution_dimension() + self.get_value_dimension()
    }
}

/// Facts about the model, read from GGUF metadata.
#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub rms_norm_epsilon: f32,
    pub vocabulary_size: usize,
    pub context_length: usize,
    pub eos_token_id: u32,
    /// No `output.weight`: the lm_head reuses `token_embd.weight`.
    pub tied_embeddings: bool,
    /// Main stack only (MTP layers excluded). `layers.len()` is the layer count.
    pub layers: Vec<LayerKind>,
    /// Trailing multi-token-prediction blocks in the file (`blk.{layers.len()}..`), unused for now.
    pub mtp_layers: usize,
    /// Every n-th layer is full attention, if the file says so. Used as a cross-check.
    pub full_attention_interval: Option<usize>,
    pub attention: AttentionConfig,
    pub delta_net: DeltaNetConfig,
}

impl Qwen35Config {
    pub fn load_from_gguf(gguf: &GGUFFile) -> Result<Self> {
        let metadata = gguf.view_metadata();
        let architecture_name = metadata.get_architecture()?;
        ensure!(
            architecture_name == ARCHITECTURE,
            "unsupported architecture `{architecture_name}`, expected `{ARCHITECTURE}`"
        );
        let architecture_metadata = metadata.scope_to_architecture()?;

        // Layer layout. Blocks = main stack followed by the MTP blocks.
        let block_count = architecture_metadata.get_usize(constants::BLOCK_COUNT_KEY)?;
        let mtp_layers = architecture_metadata
            .get_optional_usize(constants::NEXT_N_PREDICT_LAYERS_KEY)?
            .unwrap_or(0);
        ensure!(
            mtp_layers < block_count,
            "{} ({mtp_layers}) must be < {} ({block_count})",
            constants::NEXT_N_PREDICT_LAYERS_KEY,
            constants::BLOCK_COUNT_KEY
        );
        let main_layer_count = block_count - mtp_layers;

        let full_attention_interval =
            architecture_metadata.get_optional_usize(constants::FULL_ATTENTION_INTERVAL_KEY)?;
        let recurrent_flags =
            architecture_metadata.get_optional_bool_array(constants::RECURRENT_LAYERS_KEY)?;

        // Prefer the explicit per-block list; older conversions only have the interval.
        let layers: Vec<LayerKind> = match (recurrent_flags, full_attention_interval) {
            (Some(recurrent_flags), _) => {
                ensure!(
                    recurrent_flags.len() == block_count,
                    "{} has {} entries, {} is {block_count}",
                    constants::RECURRENT_LAYERS_KEY,
                    recurrent_flags.len(),
                    constants::BLOCK_COUNT_KEY
                );
                recurrent_flags[..main_layer_count]
                    .iter()
                    .map(|&is_recurrent| LayerKind::determine_from_recurrent_flag(is_recurrent))
                    .collect()
            }
            (None, Some(interval)) => {
                ensure!(
                    interval > 0,
                    "{} must be > 0",
                    constants::FULL_ATTENTION_INTERVAL_KEY
                );
                (0..main_layer_count)
                    .map(|layer_index| LayerKind::determine_from_interval(layer_index, interval))
                    .collect()
            }
            (None, None) => bail!(
                "need `{ARCHITECTURE}.{}` or `{ARCHITECTURE}.{}` to lay out layers",
                constants::RECURRENT_LAYERS_KEY,
                constants::FULL_ATTENTION_INTERVAL_KEY
            ),
        };

        let key_length = architecture_metadata.get_usize(constants::ATTENTION_KEY_LENGTH_KEY)?;
        let value_length =
            architecture_metadata.get_usize(constants::ATTENTION_VALUE_LENGTH_KEY)?;
        ensure!(
            key_length == value_length,
            "{} ({key_length}) != {} ({value_length})",
            constants::ATTENTION_KEY_LENGTH_KEY,
            constants::ATTENTION_VALUE_LENGTH_KEY
        );
        let attention = AttentionConfig {
            head_count: architecture_metadata.get_usize(constants::ATTENTION_HEAD_COUNT_KEY)?,
            key_value_head_count: architecture_metadata
                .get_usize(constants::ATTENTION_KEY_VALUE_HEAD_COUNT_KEY)?,
            head_dimension: key_length,
            rope_dimension: architecture_metadata.get_usize(constants::ROPE_DIMENSION_COUNT_KEY)?,
            rope_frequency_base: architecture_metadata
                .get_f32(constants::ROPE_FREQUENCY_BASE_KEY)?,
        };

        let value_heads = architecture_metadata.get_usize(constants::SSM_TIME_STEP_RANK_KEY)?;
        let inner_size = architecture_metadata.get_usize(constants::SSM_INNER_SIZE_KEY)?;
        ensure!(
            value_heads > 0 && inner_size % value_heads == 0,
            "{} ({inner_size}) is not divisible by {} ({value_heads})",
            constants::SSM_INNER_SIZE_KEY,
            constants::SSM_TIME_STEP_RANK_KEY
        );
        let delta_net = DeltaNetConfig {
            tensor_layout: detect_delta_net_layout(gguf, &layers)?,
            convolution_kernel: architecture_metadata
                .get_usize(constants::SSM_CONVOLUTION_KERNEL_KEY)?,
            key_heads: architecture_metadata.get_usize(constants::SSM_GROUP_COUNT_KEY)?,
            value_heads,
            key_head_dimension: architecture_metadata.get_usize(constants::SSM_STATE_SIZE_KEY)?,
            value_head_dimension: inner_size / value_heads,
            inner_size,
        };

        Ok(Self {
            hidden_size: architecture_metadata.get_usize(constants::EMBEDDING_LENGTH_KEY)?,
            intermediate_size: architecture_metadata
                .get_usize(constants::FEED_FORWARD_LENGTH_KEY)?,
            rms_norm_epsilon: architecture_metadata.get_f32(constants::RMS_NORM_EPSILON_KEY)?,
            vocabulary_size: metadata.get_array_length(TOKENIZER_TOKENS_KEY)?,
            context_length: architecture_metadata.get_usize(constants::CONTEXT_LENGTH_KEY)?,
            eos_token_id: metadata.get_u32(TOKENIZER_EOS_TOKEN_ID_KEY)?,
            tied_embeddings: !gguf.has_tensor(constants::OUTPUT),
            layers,
            mtp_layers,
            full_attention_interval,
            attention,
            delta_net,
        })
    }
}

/// Look at the first DeltaNet layer to see which projection layout the file uses.
/// `validate()` then checks every DeltaNet layer against it.
fn detect_delta_net_layout(gguf: &GGUFFile, layers: &[LayerKind]) -> Result<DeltaNetTensorLayout> {
    let Some(layer_index) = layers
        .iter()
        .position(|&kind| kind == LayerKind::GatedDeltaNet)
    else {
        // No DeltaNet layers: the layout is irrelevant.
        return Ok(DeltaNetTensorLayout::Fused);
    };
    let fused = build_block_name(layer_index, constants::ATTENTION_QUERY_KEY_VALUE_GATE);
    let split = build_block_name(layer_index, constants::ATTENTION_QUERY_KEY_VALUE);
    match (gguf.has_tensor(&fused), gguf.has_tensor(&split)) {
        (true, _) => Ok(DeltaNetTensorLayout::Fused),
        (false, true) => Ok(DeltaNetTensorLayout::Split),
        (false, false) => {
            bail!("layer {layer_index} is GatedDeltaNet but has neither `{fused}` nor `{split}`")
        }
    }
}
