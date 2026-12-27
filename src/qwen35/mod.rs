//! Qwen3.5 (`general.architecture = qwen35`): hybrid Gated DeltaNet + gated full attention.

pub mod attention;
mod config;
pub mod constants;
pub mod full_attention;
pub mod gated_delta_net;
pub mod mask;
pub mod rope;
pub mod tensor_names;
mod validate;
pub mod weight;

pub use config::{AttentionConfig, DeltaNetConfig, DeltaNetTensorLayout, LayerKind, Qwen35Config};
