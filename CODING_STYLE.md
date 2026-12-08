# Coding style

## Naming

- **Functions and methods start with a verb.
- **Variables, fields and constants use full words.
- **Common abbreviations are fine:** GGUF, RMS, RoPE, SSM, FFN, MTP, EOS, `id`, `norm`.
- **Acronyms in type names are all caps:** `GGUFFile`, not `GgufFile`.

## Constants

- **Every key used to read a value is a constant.** Don't put string literals in getter calls.
  - Good: `metadata.get_usize(constants::BLOCK_COUNT_KEY)`
  - Bad: `metadata.get_usize("block_count")`
- **Each module keeps its constants in its own `constants.rs`** (`gguf/constants.rs`, `qwen35/constants.rs`).
- **Metadata key constants end in `_KEY`**, so they don't get mixed up with tensor names.

## Control flow

- **Prefer `match` over `if` / `else` to keep code flat.**
  - Match on a tuple instead of chaining `else if`: `match (has_fused, has_split) { … }`
  - Match on a bool or a value: `match (layer_index + 1) % interval { 0 => …, _ => … }`
- **For optional values, use a getter that returns `Option`** (`get_optional_usize`). Don't check `contains` and then call get.
- **Move a nested loop or block into its own method** instead of nesting it.

## Errors

- **Use `anyhow` and add context with `.context(...)`**, not `.with_context(|| ...)`.
- **Error messages name what failed**, such as the key, the tensor or the layer.

## Structure

- **Split code into modules by concern, one concern per file.**
- **Dependencies go one way:** `main → qwen35 → gguf → candle`. `gguf` knows nothing about Qwen.
- **Keep `main.rs` thin.** It only wires the steps together.
