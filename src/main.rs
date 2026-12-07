use std::{collections::HashMap, path::PathBuf};

use anyhow::{Context, Result};
use candle_core::{
    CudaDevice, Device,
    backend::BackendDevice,
    quantized::{
        QTensor,
        gguf_file::{self, Value},
    },
};
use confique::Config;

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

pub trait Model {
    /// Load the model filepath.
    fn load(model_filepath: &str) -> Result<Self>
    where
        Self: Sized;

    /// Get a reference of the model's tensors.
    fn get_tensor(&mut self, layer: &str, device: &Device) -> Result<QTensor>;

    fn get_metadata(&self) -> &HashMap<String, Value>;
}

/// A loaded Qwen model.
pub struct Qwen35 {
    file: std::fs::File,
    content: gguf_file::Content,
}

impl Model for Qwen35 {
    fn load(model_filepath: &str) -> Result<Self> {
        let path = PathBuf::from(model_filepath);

        let mut file = std::fs::File::open(path).context("Loading gguf failed")?;

        Ok(Self {
            content: gguf_file::Content::read(&mut file).context("Reading gguf failed")?,
            file,
        })
    }

    fn get_tensor(&mut self, layer: &str, device: &Device) -> Result<QTensor> {
        Ok(self.content.tensor(&mut self.file, layer, device)?)
    }

    fn get_metadata(&self) -> &HashMap<String, Value> {
        &self.content.metadata
    }
}

/// /data/llama-cpp/Qwen3.8-27B-Q4_0.gguf
fn main() -> Result<()> {
    let input_parameters = InputParameters::from_file("./configurations.toml")?;

    let model = Qwen35::load(input_parameters.get_model_filepath())?;
    let device = Device::Cpu;

    for entry in model.get_metadata() {
        println!("{:?}", entry);
    }

    Ok(())
}
