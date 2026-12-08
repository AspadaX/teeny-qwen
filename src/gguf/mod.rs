//! Generic GGUF access. Knows nothing about any specific model architecture.

pub mod constants;
mod metadata;

pub use metadata::Metadata;

use std::{fs::File, path::Path};

use anyhow::{Context, Result};
use candle_core::{
    Device, Shape,
    quantized::{QTensor, gguf_file::Content},
};

/// An opened GGUF file: the parsed header plus the handle used to read tensor data.
pub struct GGUFFile {
    file: File,
    content: Content,
}

impl GGUFFile {
    /// Open the file and parse its header (metadata + tensor infos). No tensor data is read.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut file = File::open(path).context(format!("opening gguf {}", path.display()))?;
        let content =
            Content::read(&mut file).context(format!("reading gguf header {}", path.display()))?;

        Ok(Self { file, content })
    }

    /// Typed view over the metadata key/value pairs.
    pub fn view_metadata(&self) -> Metadata<'_> {
        Metadata::new(&self.content.metadata)
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.content.tensor_infos.contains_key(name)
    }

    /// Shape of a tensor in candle order (GGUF dims reversed, so matmul weights are
    /// `[out, in]`). Reads only the header, never the tensor data.
    pub fn get_tensor_shape(&self, name: &str) -> Result<&Shape> {
        self.content
            .tensor_infos
            .get(name)
            .map(|tensor_information| &tensor_information.shape)
            .context(format!("missing gguf tensor `{name}`"))
    }

    /// Load a tensor's data onto `device`.
    pub fn load_tensor(&mut self, name: &str, device: &Device) -> Result<QTensor> {
        self.content
            .tensor(&mut self.file, name, device)
            .context(format!("loading gguf tensor `{name}`"))
    }
}
