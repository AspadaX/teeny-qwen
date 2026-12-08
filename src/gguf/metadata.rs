use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use candle_core::quantized::gguf_file::Value;

use super::constants::ARCHITECTURE_KEY;

/// Read-only, typed view over GGUF metadata.
///
/// An unscoped view takes full keys (`tokenizer.ggml.eos_token_id`). A view returned by
/// [`Metadata::scope_to_architecture`] prefixes every key with the architecture name,
/// so `block_count` resolves to e.g. `qwen35.block_count`.
///
/// Every getter names the full key in its error.
#[derive(Clone, Copy)]
pub struct Metadata<'a> {
    map: &'a HashMap<String, Value>,
    prefix: Option<&'a str>,
}

impl<'a> Metadata<'a> {
    pub fn new(map: &'a HashMap<String, Value>) -> Self {
        Self { map, prefix: None }
    }

    /// Value of `general.architecture`, e.g. `qwen35`.
    pub fn get_architecture(&self) -> Result<&'a str> {
        let value = self
            .map
            .get(ARCHITECTURE_KEY)
            .context(format!("missing gguf key `{ARCHITECTURE_KEY}`"))?;
        match value {
            Value::String(string) => Ok(string.as_str()),
            other => bail!("gguf key `{ARCHITECTURE_KEY}`: expected a string, got {other:?}"),
        }
    }

    /// A view whose keys are prefixed with `{architecture}.`.
    pub fn scope_to_architecture(self) -> Result<Self> {
        Ok(Self {
            prefix: Some(self.get_architecture()?),
            ..self
        })
    }

    fn build_full_key(&self, key: &str) -> String {
        match self.prefix {
            Some(prefix) => format!("{prefix}.{key}"),
            None => key.to_string(),
        }
    }

    pub fn contains(&self, key: &str) -> bool {
        self.map.contains_key(&self.build_full_key(key))
    }

    fn get(&self, key: &str) -> Result<(&'a Value, String)> {
        let full_key = self.build_full_key(key);
        let value = self
            .map
            .get(&full_key)
            .context(format!("missing gguf key `{full_key}`"))?;
        Ok((value, full_key))
    }

    /// Any integer type, converted to `usize` if it fits.
    pub fn get_usize(&self, key: &str) -> Result<usize> {
        let (value, full_key) = self.get(key)?;
        convert_to_usize(value).context(format!("gguf key `{full_key}`"))
    }

    /// Like [`Self::get_usize`], but `None` when the key is absent.
    pub fn get_optional_usize(&self, key: &str) -> Result<Option<usize>> {
        match self.contains(key) {
            true => self.get_usize(key).map(Some),
            false => Ok(None),
        }
    }

    /// Any integer type, converted to `u32` if it fits.
    pub fn get_u32(&self, key: &str) -> Result<u32> {
        let number = self.get_usize(key)?;
        u32::try_from(number).context(format!(
            "gguf key `{}`: {number} does not fit in u32",
            self.build_full_key(key)
        ))
    }

    /// `f32`, or `f64` narrowed to `f32`.
    pub fn get_f32(&self, key: &str) -> Result<f32> {
        let (value, full_key) = self.get(key)?;
        match value {
            Value::F32(float) => Ok(*float),
            Value::F64(float) => Ok(*float as f32),
            other => bail!("gguf key `{full_key}`: expected a float, got {other:?}"),
        }
    }

    pub fn get_bool_array(&self, key: &str) -> Result<Vec<bool>> {
        let (value, full_key) = self.get(key)?;
        let Value::Array(items) = value else {
            bail!("gguf key `{full_key}`: expected an array, got {value:?}");
        };
        items
            .iter()
            .enumerate()
            .map(|(index, item)| match item {
                Value::Bool(boolean) => Ok(*boolean),
                other => bail!("gguf key `{full_key}`[{index}]: expected a bool, got {other:?}"),
            })
            .collect()
    }

    /// Like [`Self::get_bool_array`], but `None` when the key is absent.
    pub fn get_optional_bool_array(&self, key: &str) -> Result<Option<Vec<bool>>> {
        match self.contains(key) {
            true => self.get_bool_array(key).map(Some),
            false => Ok(None),
        }
    }

    /// Number of elements in an array value (without converting them).
    pub fn get_array_length(&self, key: &str) -> Result<usize> {
        let (value, full_key) = self.get(key)?;
        match value {
            Value::Array(items) => Ok(items.len()),
            other => bail!(
                "gguf key `{full_key}`: expected an array, got {}",
                describe_type(other)
            ),
        }
    }
}

fn convert_to_usize(value: &Value) -> Result<usize> {
    let number: i128 = match value {
        Value::U8(integer) => (*integer).into(),
        Value::I8(integer) => (*integer).into(),
        Value::U16(integer) => (*integer).into(),
        Value::I16(integer) => (*integer).into(),
        Value::U32(integer) => (*integer).into(),
        Value::I32(integer) => (*integer).into(),
        Value::U64(integer) => (*integer).into(),
        Value::I64(integer) => (*integer).into(),
        other => bail!("expected an integer, got {}", describe_type(other)),
    };
    usize::try_from(number).context(format!("{number} does not fit in usize"))
}

/// Short type name for error messages (avoids dumping huge arrays/strings).
fn describe_type(value: &Value) -> String {
    format!("{:?}", value.value_type())
}
