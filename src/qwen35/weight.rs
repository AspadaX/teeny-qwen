use crate::qwen35::{full_attention::FullAttentionWeights, gated_delta_net::GatedDeltaNetWeights};

pub enum Layer {
    FullAttentionLayer(FullAttentionWeights),
    GatedDeltaNetLayer(GatedDeltaNetWeights),
}

pub struct Weights {
    layers: Vec<Layer>,
}
