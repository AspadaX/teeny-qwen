//! Constants of the GGUF format itself, shared by every architecture.

// Metadata keys. These are full keys, not scoped to an architecture.

/// Metadata key naming the model architecture (e.g. `qwen35`).
pub const ARCHITECTURE_KEY: &str = "general.architecture";
/// Array of every token string; its length is the vocabulary size.
pub const TOKENIZER_TOKENS_KEY: &str = "tokenizer.ggml.tokens";
pub const TOKENIZER_EOS_TOKEN_ID_KEY: &str = "tokenizer.ggml.eos_token_id";
