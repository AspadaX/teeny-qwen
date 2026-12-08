use confique::Config;

/// Runtime settings chosen by the user, read from `configurations.toml`.
///
/// Facts about the model itself live in [`crate::qwen35::Qwen35Config`].
#[derive(Debug, Config)]
pub struct InputParameters {
    /// A path that points to the model file
    pub model_filepath: String,
}

impl InputParameters {
    pub fn get_model_filepath(&self) -> &str {
        &self.model_filepath
    }
}
