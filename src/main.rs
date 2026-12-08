use anyhow::Result;
use confique::Config;

use teeny_qwen::{gguf::GGUFFile, qwen35::Qwen35Config, settings::InputParameters};

fn main() -> Result<()> {
    let settings = InputParameters::from_file("./configurations.toml")?;

    let gguf = GGUFFile::open(settings.get_model_filepath())?;

    let config = Qwen35Config::load_from_gguf(&gguf)?;
    config.validate(&gguf)?;

    println!("{config:#?}");

    Ok(())
}
