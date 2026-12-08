//! Builds GGUF tensor names for Qwen3.5. The name constants live in [`super::constants`].

/// Full name of a per-layer tensor, e.g. `build_block_name(3, ATTENTION_QUERY)` -> `blk.3.attn_q.weight`.
///
/// [`ATTENTION_QUERY`]: super::constants::ATTENTION_QUERY
pub fn build_block_name(layer: usize, suffix: &str) -> String {
    format!("blk.{layer}.{suffix}")
}
