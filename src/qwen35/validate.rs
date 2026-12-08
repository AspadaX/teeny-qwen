use anyhow::{Context, Result, ensure};

use crate::gguf::GGUFFile;

use super::{
    DeltaNetTensorLayout, LayerKind, Qwen35Config, constants, tensor_names::build_block_name,
};

impl Qwen35Config {
    /// Check the config is self-consistent and matches the tensor shapes in the file.
    /// Reads only the GGUF header.
    pub fn validate(&self, gguf: &GGUFFile) -> Result<()> {
        self.check_consistency()
            .context("inconsistent hyperparameters")?;
        self.check_tensor_shapes(gguf)
            .context("hyperparameters do not match tensor shapes")?;
        Ok(())
    }

    fn check_consistency(&self) -> Result<()> {
        let attention = &self.attention;
        let delta_net = &self.delta_net;

        ensure!(!self.layers.is_empty(), "model has no layers");
        ensure!(
            attention.key_value_head_count > 0
                && attention.head_count % attention.key_value_head_count == 0,
            "head_count ({}) must be a multiple of key_value_head_count ({})",
            attention.head_count,
            attention.key_value_head_count
        );
        ensure!(
            attention.rope_dimension <= attention.head_dimension
                && attention.rope_dimension % 2 == 0,
            "rope_dimension ({}) must be even and <= head_dimension ({})",
            attention.rope_dimension,
            attention.head_dimension
        );
        ensure!(
            delta_net.key_heads > 0 && delta_net.value_heads % delta_net.key_heads == 0,
            "DeltaNet value_heads ({}) must be a multiple of key_heads ({})",
            delta_net.value_heads,
            delta_net.key_heads
        );
        ensure!(
            delta_net.value_heads * delta_net.value_head_dimension == delta_net.inner_size,
            "DeltaNet value_heads ({}) * value_head_dimension ({}) != inner_size ({})",
            delta_net.value_heads,
            delta_net.value_head_dimension,
            delta_net.inner_size
        );

        match self.full_attention_interval {
            Some(interval) => self.check_layer_pattern(interval),
            None => Ok(()),
        }
    }

    /// Cross-check the layer list against `full_attention_interval`.
    fn check_layer_pattern(&self, interval: usize) -> Result<()> {
        ensure!(
            interval > 0,
            "{} must be > 0",
            constants::FULL_ATTENTION_INTERVAL_KEY
        );
        for (layer_index, &kind) in self.layers.iter().enumerate() {
            let expected = LayerKind::determine_from_interval(layer_index, interval);
            ensure!(
                kind == expected,
                "layer {layer_index} is {kind:?}, but {} = {interval} implies {expected:?}",
                constants::FULL_ATTENTION_INTERVAL_KEY
            );
        }
        Ok(())
    }

    fn check_tensor_shapes(&self, gguf: &GGUFFile) -> Result<()> {
        let hidden_size = self.hidden_size;
        let intermediate_size = self.intermediate_size;
        let attention = &self.attention;
        let delta_net = &self.delta_net;

        expect_shape(
            gguf,
            constants::TOKEN_EMBEDDING,
            &[self.vocabulary_size, hidden_size],
        )?;
        expect_shape(gguf, constants::OUTPUT_NORM, &[hidden_size])?;
        if !self.tied_embeddings {
            expect_shape(
                gguf,
                constants::OUTPUT,
                &[self.vocabulary_size, hidden_size],
            )?;
        }

        for (layer_index, kind) in self.layers.iter().enumerate() {
            let check = |suffix: &str, dimensions: &[usize]| {
                expect_shape(gguf, &build_block_name(layer_index, suffix), dimensions)
            };

            check(constants::ATTENTION_NORM, &[hidden_size])?;
            check(constants::POST_ATTENTION_NORM, &[hidden_size])?;
            check(constants::FFN_GATE, &[intermediate_size, hidden_size])?;
            check(constants::FFN_UP, &[intermediate_size, hidden_size])?;
            check(constants::FFN_DOWN, &[hidden_size, intermediate_size])?;

            match kind {
                LayerKind::FullAttention => {
                    let key_value_dimension = attention.get_key_value_dimension();
                    check(
                        constants::ATTENTION_QUERY,
                        &[attention.get_query_projection_dimension(), hidden_size],
                    )?;
                    check(
                        constants::ATTENTION_KEY,
                        &[key_value_dimension, hidden_size],
                    )?;
                    check(
                        constants::ATTENTION_VALUE,
                        &[key_value_dimension, hidden_size],
                    )?;
                    check(
                        constants::ATTENTION_OUTPUT,
                        &[hidden_size, attention.get_query_dimension()],
                    )?;
                    check(constants::ATTENTION_QUERY_NORM, &[attention.head_dimension])?;
                    check(constants::ATTENTION_KEY_NORM, &[attention.head_dimension])?;
                }
                LayerKind::GatedDeltaNet => {
                    match delta_net.tensor_layout {
                        DeltaNetTensorLayout::Fused => {
                            check(
                                constants::ATTENTION_QUERY_KEY_VALUE_GATE,
                                &[delta_net.get_input_projection_dimension(), hidden_size],
                            )?;
                            check(
                                constants::SSM_BETA_ALPHA,
                                &[2 * delta_net.value_heads, hidden_size],
                            )?;
                        }
                        DeltaNetTensorLayout::Split => {
                            check(
                                constants::ATTENTION_QUERY_KEY_VALUE,
                                &[delta_net.get_convolution_dimension(), hidden_size],
                            )?;
                            check(
                                constants::ATTENTION_GATE,
                                &[delta_net.get_value_dimension(), hidden_size],
                            )?;
                            check(constants::SSM_BETA, &[delta_net.value_heads, hidden_size])?;
                            check(constants::SSM_ALPHA, &[delta_net.value_heads, hidden_size])?;
                        }
                    }
                    check(
                        constants::SSM_CONVOLUTION_1D,
                        &[
                            delta_net.get_convolution_dimension(),
                            delta_net.convolution_kernel,
                        ],
                    )?;
                    check(constants::SSM_A, &[delta_net.value_heads])?;
                    check(constants::SSM_TIME_STEP_BIAS, &[delta_net.value_heads])?;
                    check(constants::SSM_NORM, &[delta_net.value_head_dimension])?;
                    check(
                        constants::SSM_OUTPUT,
                        &[hidden_size, delta_net.get_value_dimension()],
                    )?;
                }
            }
        }

        Ok(())
    }
}

fn expect_shape(gguf: &GGUFFile, name: &str, expected: &[usize]) -> Result<()> {
    let actual = gguf.get_tensor_shape(name)?.dims();
    ensure!(
        actual == expected,
        "tensor `{name}` has shape {actual:?}, config implies {expected:?}"
    );
    Ok(())
}
