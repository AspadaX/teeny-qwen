# ./Qwen3.5-0.8B-BF16.gguf - GGUF Internal File Dump

- Endian: LITTLE endian

## Key Value Metadata Store

There are 48 key-value pairs in this file

| POS | TYPE     |  Count | Key                                     | Value                                                               |
|----:|:---------|-------:|:----------------------------------------|:--------------------------------------------------------------------|
|   1 | UINT32   |      1 | GGUF.version                            | 3                                                                   |
|   2 | UINT64   |      1 | GGUF.tensor_count                       | 299                                                                 |
|   3 | UINT64   |      1 | GGUF.kv_count                           | 45                                                                  |
|   4 | STRING   |      1 | general.architecture                    | `qwen35`                                                            |
|   5 | STRING   |      1 | general.type                            | `model`                                                             |
|   6 | STRING   |      1 | general.name                            | `Qwen3.5-0.8B`                                                      |
|   7 | STRING   |      1 | general.size_label                      | `773M`                                                              |
|   8 | STRING   |      1 | general.license                         | `apache-2.0`                                                        |
|   9 | STRING   |      1 | general.license.link                    | `https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/LICENSE`        |
|  10 | UINT32   |      1 | general.base_model.count                | 1                                                                   |
|  11 | STRING   |      1 | general.base_model.0.name               | `Qwen3.5 0.8B Base`                                                 |
|  12 | STRING   |      1 | general.base_model.0.organization       | `Qwen`                                                              |
|  13 | STRING   |      1 | general.base_model.0.repo_url           | `https://huggingface.co/Qwen/Qwen3.5-0.8B-Base`                     |
|  14 | [STRING] |      1 | general.tags                            | [ `image-text-to-text` ]                                            |
|  15 | UINT32   |      1 | qwen35.block_count                      | 25                                                                  |
|  16 | UINT32   |      1 | qwen35.context_length                   | 262144                                                              |
|  17 | UINT32   |      1 | qwen35.embedding_length                 | 1024                                                                |
|  18 | UINT32   |      1 | qwen35.feed_forward_length              | 3584                                                                |
|  19 | UINT32   |      1 | qwen35.attention.head_count             | 8                                                                   |
|  20 | UINT32   |      1 | qwen35.attention.head_count_kv          | 2                                                                   |
|  21 | [INT32]  |      4 | qwen35.rope.dimension_sections          | [ 11, 11, 10, 0 ]                                                   |
|  22 | FLOAT32  |      1 | qwen35.rope.freq_base                   | 1e+07                                                               |
|  23 | FLOAT32  |      1 | qwen35.attention.layer_norm_rms_epsilon | 1e-06                                                               |
|  24 | UINT32   |      1 | qwen35.attention.key_length             | 256                                                                 |
|  25 | UINT32   |      1 | qwen35.attention.value_length           | 256                                                                 |
|  26 | UINT32   |      1 | general.file_type                       | 32                                                                  |
|  27 | UINT32   |      1 | qwen35.nextn_predict_layers             | 1                                                                   |
|  28 | UINT32   |      1 | qwen35.ssm.conv_kernel                  | 4                                                                   |
|  29 | UINT32   |      1 | qwen35.ssm.state_size                   | 128                                                                 |
|  30 | UINT32   |      1 | qwen35.ssm.group_count                  | 16                                                                  |
|  31 | UINT32   |      1 | qwen35.ssm.time_step_rank               | 16                                                                  |
|  32 | UINT32   |      1 | qwen35.ssm.inner_size                   | 2048                                                                |
|  33 | [BOOL]   |     25 | qwen35.attention.recurrent_layers       | [ True, True, True, False, True, True, True, ... ]                  |
|  34 | UINT32   |      1 | qwen35.full_attention_interval          | 4                                                                   |
|  35 | UINT32   |      1 | qwen35.rope.dimension_count             | 64                                                                  |
|  36 | UINT32   |      1 | general.quantization_version            | 2                                                                   |
|  37 | STRING   |      1 | tokenizer.ggml.model                    | `gpt2`                                                              |
|  38 | STRING   |      1 | tokenizer.ggml.pre                      | `qwen35`                                                            |
|  39 | [STRING] | 248320 | tokenizer.ggml.tokens                   | [ `!`, `"`, `#`, `$`, `%`, ... ]                                    |
|  40 | [INT32]  | 248320 | tokenizer.ggml.token_type               | [ 1, 1, 1, 1, 1, 1, 1, ... ]                                        |
|  41 | [STRING] | 247587 | tokenizer.ggml.merges                   | [ `Ġ Ġ`, `ĠĠ ĠĠ`, `i n`, `Ġ t`, `ĠĠĠĠ ĠĠĠĠ`, ... ]                  |
|  42 | UINT32   |      1 | tokenizer.ggml.eos_token_id             | 248046                                                              |
|  43 | UINT32   |      1 | tokenizer.ggml.padding_token_id         | 248044                                                              |
|  44 | BOOL     |      1 | tokenizer.ggml.add_bos_token            | False                                                               |
|  45 | BOOL     |      1 | tokenizer.ggml.add_eos_token            | False                                                               |
|  46 | STRING   |      1 | tokenizer.chat_template                 | `{%- set image_count = namespac`...`

    {%- endif %}
{%- endif %}` |
|  47 | BOOL     |      1 | tokenizer.ggml.normalizer.nfc           | True                                                                |
|  48 | BOOL     |      1 | tokenizer.ggml.clean_spaces             | False                                                               |

## Tensors Overview ~773M Elements

Total number of elements in all tensors: 772845888 Elements

- [Base Tensor Group - ~254M Elements](#base)
- [Block 0 Tensor Group - ~22M Elements](#blk_0)
- [Block 1 Tensor Group - ~22M Elements](#blk_1)
- [Block 10 Tensor Group - ~22M Elements](#blk_10)
- [Block 11 Tensor Group - ~18M Elements](#blk_11)
- [Block 12 Tensor Group - ~22M Elements](#blk_12)
- [Block 13 Tensor Group - ~22M Elements](#blk_13)
- [Block 14 Tensor Group - ~22M Elements](#blk_14)
- [Block 15 Tensor Group - ~18M Elements](#blk_15)
- [Block 16 Tensor Group - ~22M Elements](#blk_16)
- [Block 17 Tensor Group - ~22M Elements](#blk_17)
- [Block 18 Tensor Group - ~22M Elements](#blk_18)
- [Block 19 Tensor Group - ~18M Elements](#blk_19)
- [Block 2 Tensor Group - ~22M Elements](#blk_2)
- [Block 20 Tensor Group - ~22M Elements](#blk_20)
- [Block 21 Tensor Group - ~22M Elements](#blk_21)
- [Block 22 Tensor Group - ~22M Elements](#blk_22)
- [Block 23 Tensor Group - ~18M Elements](#blk_23)
- [Block 3 Tensor Group - ~18M Elements](#blk_3)
- [Block 4 Tensor Group - ~22M Elements](#blk_4)
- [Block 5 Tensor Group - ~22M Elements](#blk_5)
- [Block 6 Tensor Group - ~22M Elements](#blk_6)
- [Block 7 Tensor Group - ~18M Elements](#blk_7)
- [Block 8 Tensor Group - ~22M Elements](#blk_8)
- [Block 9 Tensor Group - ~22M Elements](#blk_9)
- [Block 24 Tensor Group - ~20M Elements](#blk_24)

### Tensor Data Offset

This table contains the offset and data segment relative to start of file

| T_ID | Tensor Layer Name                    |  Data Offset (B) |    Data Size (B) |
|-----:|:-------------------------------------|-----------------:|-----------------:|
|    0 | token_embd.weight                    |         0xa73ee0 |       0x1e500000 |
|    1 | blk.0.attn_norm.weight               |       0x1ef73ee0 |           0x1000 |
|    2 | blk.0.ssm_a                          |       0x1ef74ee0 |             0x40 |
|    3 | blk.0.ssm_conv1d.weight              |       0x1ef74f20 |          0x18000 |
|    4 | blk.0.ssm_dt.bias                    |       0x1ef8cf20 |             0x40 |
|    5 | blk.0.ssm_beta_alpha.weight          |       0x1ef8cf60 |          0x10000 |
|    6 | blk.0.attn_qkv_gate.weight           |       0x1ef9cf60 |        0x1000000 |
|    7 | blk.0.ssm_norm.weight                |       0x1ff9cf60 |            0x200 |
|    8 | blk.0.ssm_out.weight                 |       0x1ff9d160 |         0x400000 |
|    9 | blk.0.ffn_down.weight                |       0x2039d160 |         0x700000 |
|   10 | blk.0.ffn_gate.weight                |       0x20a9d160 |         0x700000 |
|   11 | blk.0.ffn_up.weight                  |       0x2119d160 |         0x700000 |
|   12 | blk.0.post_attention_norm.weight     |       0x2189d160 |           0x1000 |
|   13 | blk.1.attn_norm.weight               |       0x2189e160 |           0x1000 |
|   14 | blk.1.ssm_a                          |       0x2189f160 |             0x40 |
|   15 | blk.1.ssm_conv1d.weight              |       0x2189f1a0 |          0x18000 |
|   16 | blk.1.ssm_dt.bias                    |       0x218b71a0 |             0x40 |
|   17 | blk.1.ssm_beta_alpha.weight          |       0x218b71e0 |          0x10000 |
|   18 | blk.1.attn_qkv_gate.weight           |       0x218c71e0 |        0x1000000 |
|   19 | blk.1.ssm_norm.weight                |       0x228c71e0 |            0x200 |
|   20 | blk.1.ssm_out.weight                 |       0x228c73e0 |         0x400000 |
|   21 | blk.1.ffn_down.weight                |       0x22cc73e0 |         0x700000 |
|   22 | blk.1.ffn_gate.weight                |       0x233c73e0 |         0x700000 |
|   23 | blk.1.ffn_up.weight                  |       0x23ac73e0 |         0x700000 |
|   24 | blk.1.post_attention_norm.weight     |       0x241c73e0 |           0x1000 |
|   25 | blk.10.attn_norm.weight              |       0x241c83e0 |           0x1000 |
|   26 | blk.10.ssm_a                         |       0x241c93e0 |             0x40 |
|   27 | blk.10.ssm_conv1d.weight             |       0x241c9420 |          0x18000 |
|   28 | blk.10.ssm_dt.bias                   |       0x241e1420 |             0x40 |
|   29 | blk.10.ssm_beta_alpha.weight         |       0x241e1460 |          0x10000 |
|   30 | blk.10.attn_qkv_gate.weight          |       0x241f1460 |        0x1000000 |
|   31 | blk.10.ssm_norm.weight               |       0x251f1460 |            0x200 |
|   32 | blk.10.ssm_out.weight                |       0x251f1660 |         0x400000 |
|   33 | blk.10.ffn_down.weight               |       0x255f1660 |         0x700000 |
|   34 | blk.10.ffn_gate.weight               |       0x25cf1660 |         0x700000 |
|   35 | blk.10.ffn_up.weight                 |       0x263f1660 |         0x700000 |
|   36 | blk.10.post_attention_norm.weight    |       0x26af1660 |           0x1000 |
|   37 | blk.11.attn_norm.weight              |       0x26af2660 |           0x1000 |
|   38 | blk.11.ffn_down.weight               |       0x26af3660 |         0x700000 |
|   39 | blk.11.ffn_gate.weight               |       0x271f3660 |         0x700000 |
|   40 | blk.11.ffn_up.weight                 |       0x278f3660 |         0x700000 |
|   41 | blk.11.post_attention_norm.weight    |       0x27ff3660 |           0x1000 |
|   42 | blk.11.attn_k_norm.weight            |       0x27ff4660 |            0x400 |
|   43 | blk.11.attn_k.weight                 |       0x27ff4a60 |         0x100000 |
|   44 | blk.11.attn_output.weight            |       0x280f4a60 |         0x400000 |
|   45 | blk.11.attn_q_norm.weight            |       0x284f4a60 |            0x400 |
|   46 | blk.11.attn_q.weight                 |       0x284f4e60 |         0x800000 |
|   47 | blk.11.attn_v.weight                 |       0x28cf4e60 |         0x100000 |
|   48 | blk.12.attn_norm.weight              |       0x28df4e60 |           0x1000 |
|   49 | blk.12.ssm_a                         |       0x28df5e60 |             0x40 |
|   50 | blk.12.ssm_conv1d.weight             |       0x28df5ea0 |          0x18000 |
|   51 | blk.12.ssm_dt.bias                   |       0x28e0dea0 |             0x40 |
|   52 | blk.12.ssm_beta_alpha.weight         |       0x28e0dee0 |          0x10000 |
|   53 | blk.12.attn_qkv_gate.weight          |       0x28e1dee0 |        0x1000000 |
|   54 | blk.12.ssm_norm.weight               |       0x29e1dee0 |            0x200 |
|   55 | blk.12.ssm_out.weight                |       0x29e1e0e0 |         0x400000 |
|   56 | blk.12.ffn_down.weight               |       0x2a21e0e0 |         0x700000 |
|   57 | blk.12.ffn_gate.weight               |       0x2a91e0e0 |         0x700000 |
|   58 | blk.12.ffn_up.weight                 |       0x2b01e0e0 |         0x700000 |
|   59 | blk.12.post_attention_norm.weight    |       0x2b71e0e0 |           0x1000 |
|   60 | blk.13.attn_norm.weight              |       0x2b71f0e0 |           0x1000 |
|   61 | blk.13.ssm_a                         |       0x2b7200e0 |             0x40 |
|   62 | blk.13.ssm_conv1d.weight             |       0x2b720120 |          0x18000 |
|   63 | blk.13.ssm_dt.bias                   |       0x2b738120 |             0x40 |
|   64 | blk.13.ssm_beta_alpha.weight         |       0x2b738160 |          0x10000 |
|   65 | blk.13.attn_qkv_gate.weight          |       0x2b748160 |        0x1000000 |
|   66 | blk.13.ssm_norm.weight               |       0x2c748160 |            0x200 |
|   67 | blk.13.ssm_out.weight                |       0x2c748360 |         0x400000 |
|   68 | blk.13.ffn_down.weight               |       0x2cb48360 |         0x700000 |
|   69 | blk.13.ffn_gate.weight               |       0x2d248360 |         0x700000 |
|   70 | blk.13.ffn_up.weight                 |       0x2d948360 |         0x700000 |
|   71 | blk.13.post_attention_norm.weight    |       0x2e048360 |           0x1000 |
|   72 | blk.14.attn_norm.weight              |       0x2e049360 |           0x1000 |
|   73 | blk.14.ssm_a                         |       0x2e04a360 |             0x40 |
|   74 | blk.14.ssm_conv1d.weight             |       0x2e04a3a0 |          0x18000 |
|   75 | blk.14.ssm_dt.bias                   |       0x2e0623a0 |             0x40 |
|   76 | blk.14.ssm_beta_alpha.weight         |       0x2e0623e0 |          0x10000 |
|   77 | blk.14.attn_qkv_gate.weight          |       0x2e0723e0 |        0x1000000 |
|   78 | blk.14.ssm_norm.weight               |       0x2f0723e0 |            0x200 |
|   79 | blk.14.ssm_out.weight                |       0x2f0725e0 |         0x400000 |
|   80 | blk.14.ffn_down.weight               |       0x2f4725e0 |         0x700000 |
|   81 | blk.14.ffn_gate.weight               |       0x2fb725e0 |         0x700000 |
|   82 | blk.14.ffn_up.weight                 |       0x302725e0 |         0x700000 |
|   83 | blk.14.post_attention_norm.weight    |       0x309725e0 |           0x1000 |
|   84 | blk.15.attn_norm.weight              |       0x309735e0 |           0x1000 |
|   85 | blk.15.ffn_down.weight               |       0x309745e0 |         0x700000 |
|   86 | blk.15.ffn_gate.weight               |       0x310745e0 |         0x700000 |
|   87 | blk.15.ffn_up.weight                 |       0x317745e0 |         0x700000 |
|   88 | blk.15.post_attention_norm.weight    |       0x31e745e0 |           0x1000 |
|   89 | blk.15.attn_k_norm.weight            |       0x31e755e0 |            0x400 |
|   90 | blk.15.attn_k.weight                 |       0x31e759e0 |         0x100000 |
|   91 | blk.15.attn_output.weight            |       0x31f759e0 |         0x400000 |
|   92 | blk.15.attn_q_norm.weight            |       0x323759e0 |            0x400 |
|   93 | blk.15.attn_q.weight                 |       0x32375de0 |         0x800000 |
|   94 | blk.15.attn_v.weight                 |       0x32b75de0 |         0x100000 |
|   95 | blk.16.attn_norm.weight              |       0x32c75de0 |           0x1000 |
|   96 | blk.16.ssm_a                         |       0x32c76de0 |             0x40 |
|   97 | blk.16.ssm_conv1d.weight             |       0x32c76e20 |          0x18000 |
|   98 | blk.16.ssm_dt.bias                   |       0x32c8ee20 |             0x40 |
|   99 | blk.16.ssm_beta_alpha.weight         |       0x32c8ee60 |          0x10000 |
|  100 | blk.16.attn_qkv_gate.weight          |       0x32c9ee60 |        0x1000000 |
|  101 | blk.16.ssm_norm.weight               |       0x33c9ee60 |            0x200 |
|  102 | blk.16.ssm_out.weight                |       0x33c9f060 |         0x400000 |
|  103 | blk.16.ffn_down.weight               |       0x3409f060 |         0x700000 |
|  104 | blk.16.ffn_gate.weight               |       0x3479f060 |         0x700000 |
|  105 | blk.16.ffn_up.weight                 |       0x34e9f060 |         0x700000 |
|  106 | blk.16.post_attention_norm.weight    |       0x3559f060 |           0x1000 |
|  107 | blk.17.attn_norm.weight              |       0x355a0060 |           0x1000 |
|  108 | blk.17.ssm_a                         |       0x355a1060 |             0x40 |
|  109 | blk.17.ssm_conv1d.weight             |       0x355a10a0 |          0x18000 |
|  110 | blk.17.ssm_dt.bias                   |       0x355b90a0 |             0x40 |
|  111 | blk.17.ssm_beta_alpha.weight         |       0x355b90e0 |          0x10000 |
|  112 | blk.17.attn_qkv_gate.weight          |       0x355c90e0 |        0x1000000 |
|  113 | blk.17.ssm_norm.weight               |       0x365c90e0 |            0x200 |
|  114 | blk.17.ssm_out.weight                |       0x365c92e0 |         0x400000 |
|  115 | blk.17.ffn_down.weight               |       0x369c92e0 |         0x700000 |
|  116 | blk.17.ffn_gate.weight               |       0x370c92e0 |         0x700000 |
|  117 | blk.17.ffn_up.weight                 |       0x377c92e0 |         0x700000 |
|  118 | blk.17.post_attention_norm.weight    |       0x37ec92e0 |           0x1000 |
|  119 | blk.18.attn_norm.weight              |       0x37eca2e0 |           0x1000 |
|  120 | blk.18.ssm_a                         |       0x37ecb2e0 |             0x40 |
|  121 | blk.18.ssm_conv1d.weight             |       0x37ecb320 |          0x18000 |
|  122 | blk.18.ssm_dt.bias                   |       0x37ee3320 |             0x40 |
|  123 | blk.18.ssm_beta_alpha.weight         |       0x37ee3360 |          0x10000 |
|  124 | blk.18.attn_qkv_gate.weight          |       0x37ef3360 |        0x1000000 |
|  125 | blk.18.ssm_norm.weight               |       0x38ef3360 |            0x200 |
|  126 | blk.18.ssm_out.weight                |       0x38ef3560 |         0x400000 |
|  127 | blk.18.ffn_down.weight               |       0x392f3560 |         0x700000 |
|  128 | blk.18.ffn_gate.weight               |       0x399f3560 |         0x700000 |
|  129 | blk.18.ffn_up.weight                 |       0x3a0f3560 |         0x700000 |
|  130 | blk.18.post_attention_norm.weight    |       0x3a7f3560 |           0x1000 |
|  131 | blk.19.attn_norm.weight              |       0x3a7f4560 |           0x1000 |
|  132 | blk.19.ffn_down.weight               |       0x3a7f5560 |         0x700000 |
|  133 | blk.19.ffn_gate.weight               |       0x3aef5560 |         0x700000 |
|  134 | blk.19.ffn_up.weight                 |       0x3b5f5560 |         0x700000 |
|  135 | blk.19.post_attention_norm.weight    |       0x3bcf5560 |           0x1000 |
|  136 | blk.19.attn_k_norm.weight            |       0x3bcf6560 |            0x400 |
|  137 | blk.19.attn_k.weight                 |       0x3bcf6960 |         0x100000 |
|  138 | blk.19.attn_output.weight            |       0x3bdf6960 |         0x400000 |
|  139 | blk.19.attn_q_norm.weight            |       0x3c1f6960 |            0x400 |
|  140 | blk.19.attn_q.weight                 |       0x3c1f6d60 |         0x800000 |
|  141 | blk.19.attn_v.weight                 |       0x3c9f6d60 |         0x100000 |
|  142 | blk.2.attn_norm.weight               |       0x3caf6d60 |           0x1000 |
|  143 | blk.2.ssm_a                          |       0x3caf7d60 |             0x40 |
|  144 | blk.2.ssm_conv1d.weight              |       0x3caf7da0 |          0x18000 |
|  145 | blk.2.ssm_dt.bias                    |       0x3cb0fda0 |             0x40 |
|  146 | blk.2.ssm_beta_alpha.weight          |       0x3cb0fde0 |          0x10000 |
|  147 | blk.2.attn_qkv_gate.weight           |       0x3cb1fde0 |        0x1000000 |
|  148 | blk.2.ssm_norm.weight                |       0x3db1fde0 |            0x200 |
|  149 | blk.2.ssm_out.weight                 |       0x3db1ffe0 |         0x400000 |
|  150 | blk.2.ffn_down.weight                |       0x3df1ffe0 |         0x700000 |
|  151 | blk.2.ffn_gate.weight                |       0x3e61ffe0 |         0x700000 |
|  152 | blk.2.ffn_up.weight                  |       0x3ed1ffe0 |         0x700000 |
|  153 | blk.2.post_attention_norm.weight     |       0x3f41ffe0 |           0x1000 |
|  154 | blk.20.attn_norm.weight              |       0x3f420fe0 |           0x1000 |
|  155 | blk.20.ssm_a                         |       0x3f421fe0 |             0x40 |
|  156 | blk.20.ssm_conv1d.weight             |       0x3f422020 |          0x18000 |
|  157 | blk.20.ssm_dt.bias                   |       0x3f43a020 |             0x40 |
|  158 | blk.20.ssm_beta_alpha.weight         |       0x3f43a060 |          0x10000 |
|  159 | blk.20.attn_qkv_gate.weight          |       0x3f44a060 |        0x1000000 |
|  160 | blk.20.ssm_norm.weight               |       0x4044a060 |            0x200 |
|  161 | blk.20.ssm_out.weight                |       0x4044a260 |         0x400000 |
|  162 | blk.20.ffn_down.weight               |       0x4084a260 |         0x700000 |
|  163 | blk.20.ffn_gate.weight               |       0x40f4a260 |         0x700000 |
|  164 | blk.20.ffn_up.weight                 |       0x4164a260 |         0x700000 |
|  165 | blk.20.post_attention_norm.weight    |       0x41d4a260 |           0x1000 |
|  166 | blk.21.attn_norm.weight              |       0x41d4b260 |           0x1000 |
|  167 | blk.21.ssm_a                         |       0x41d4c260 |             0x40 |
|  168 | blk.21.ssm_conv1d.weight             |       0x41d4c2a0 |          0x18000 |
|  169 | blk.21.ssm_dt.bias                   |       0x41d642a0 |             0x40 |
|  170 | blk.21.ssm_beta_alpha.weight         |       0x41d642e0 |          0x10000 |
|  171 | blk.21.attn_qkv_gate.weight          |       0x41d742e0 |        0x1000000 |
|  172 | blk.21.ssm_norm.weight               |       0x42d742e0 |            0x200 |
|  173 | blk.21.ssm_out.weight                |       0x42d744e0 |         0x400000 |
|  174 | blk.21.ffn_down.weight               |       0x431744e0 |         0x700000 |
|  175 | blk.21.ffn_gate.weight               |       0x438744e0 |         0x700000 |
|  176 | blk.21.ffn_up.weight                 |       0x43f744e0 |         0x700000 |
|  177 | blk.21.post_attention_norm.weight    |       0x446744e0 |           0x1000 |
|  178 | blk.22.attn_norm.weight              |       0x446754e0 |           0x1000 |
|  179 | blk.22.ssm_a                         |       0x446764e0 |             0x40 |
|  180 | blk.22.ssm_conv1d.weight             |       0x44676520 |          0x18000 |
|  181 | blk.22.ssm_dt.bias                   |       0x4468e520 |             0x40 |
|  182 | blk.22.ssm_beta_alpha.weight         |       0x4468e560 |          0x10000 |
|  183 | blk.22.attn_qkv_gate.weight          |       0x4469e560 |        0x1000000 |
|  184 | blk.22.ssm_norm.weight               |       0x4569e560 |            0x200 |
|  185 | blk.22.ssm_out.weight                |       0x4569e760 |         0x400000 |
|  186 | blk.22.ffn_down.weight               |       0x45a9e760 |         0x700000 |
|  187 | blk.22.ffn_gate.weight               |       0x4619e760 |         0x700000 |
|  188 | blk.22.ffn_up.weight                 |       0x4689e760 |         0x700000 |
|  189 | blk.22.post_attention_norm.weight    |       0x46f9e760 |           0x1000 |
|  190 | blk.23.attn_norm.weight              |       0x46f9f760 |           0x1000 |
|  191 | blk.23.ffn_down.weight               |       0x46fa0760 |         0x700000 |
|  192 | blk.23.ffn_gate.weight               |       0x476a0760 |         0x700000 |
|  193 | blk.23.ffn_up.weight                 |       0x47da0760 |         0x700000 |
|  194 | blk.23.post_attention_norm.weight    |       0x484a0760 |           0x1000 |
|  195 | blk.23.attn_k_norm.weight            |       0x484a1760 |            0x400 |
|  196 | blk.23.attn_k.weight                 |       0x484a1b60 |         0x100000 |
|  197 | blk.23.attn_output.weight            |       0x485a1b60 |         0x400000 |
|  198 | blk.23.attn_q_norm.weight            |       0x489a1b60 |            0x400 |
|  199 | blk.23.attn_q.weight                 |       0x489a1f60 |         0x800000 |
|  200 | blk.23.attn_v.weight                 |       0x491a1f60 |         0x100000 |
|  201 | blk.3.attn_norm.weight               |       0x492a1f60 |           0x1000 |
|  202 | blk.3.ffn_down.weight                |       0x492a2f60 |         0x700000 |
|  203 | blk.3.ffn_gate.weight                |       0x499a2f60 |         0x700000 |
|  204 | blk.3.ffn_up.weight                  |       0x4a0a2f60 |         0x700000 |
|  205 | blk.3.post_attention_norm.weight     |       0x4a7a2f60 |           0x1000 |
|  206 | blk.3.attn_k_norm.weight             |       0x4a7a3f60 |            0x400 |
|  207 | blk.3.attn_k.weight                  |       0x4a7a4360 |         0x100000 |
|  208 | blk.3.attn_output.weight             |       0x4a8a4360 |         0x400000 |
|  209 | blk.3.attn_q_norm.weight             |       0x4aca4360 |            0x400 |
|  210 | blk.3.attn_q.weight                  |       0x4aca4760 |         0x800000 |
|  211 | blk.3.attn_v.weight                  |       0x4b4a4760 |         0x100000 |
|  212 | blk.4.attn_norm.weight               |       0x4b5a4760 |           0x1000 |
|  213 | blk.4.ssm_a                          |       0x4b5a5760 |             0x40 |
|  214 | blk.4.ssm_conv1d.weight              |       0x4b5a57a0 |          0x18000 |
|  215 | blk.4.ssm_dt.bias                    |       0x4b5bd7a0 |             0x40 |
|  216 | blk.4.ssm_beta_alpha.weight          |       0x4b5bd7e0 |          0x10000 |
|  217 | blk.4.attn_qkv_gate.weight           |       0x4b5cd7e0 |        0x1000000 |
|  218 | blk.4.ssm_norm.weight                |       0x4c5cd7e0 |            0x200 |
|  219 | blk.4.ssm_out.weight                 |       0x4c5cd9e0 |         0x400000 |
|  220 | blk.4.ffn_down.weight                |       0x4c9cd9e0 |         0x700000 |
|  221 | blk.4.ffn_gate.weight                |       0x4d0cd9e0 |         0x700000 |
|  222 | blk.4.ffn_up.weight                  |       0x4d7cd9e0 |         0x700000 |
|  223 | blk.4.post_attention_norm.weight     |       0x4decd9e0 |           0x1000 |
|  224 | blk.5.attn_norm.weight               |       0x4dece9e0 |           0x1000 |
|  225 | blk.5.ssm_a                          |       0x4decf9e0 |             0x40 |
|  226 | blk.5.ssm_conv1d.weight              |       0x4decfa20 |          0x18000 |
|  227 | blk.5.ssm_dt.bias                    |       0x4dee7a20 |             0x40 |
|  228 | blk.5.ssm_beta_alpha.weight          |       0x4dee7a60 |          0x10000 |
|  229 | blk.5.attn_qkv_gate.weight           |       0x4def7a60 |        0x1000000 |
|  230 | blk.5.ssm_norm.weight                |       0x4eef7a60 |            0x200 |
|  231 | blk.5.ssm_out.weight                 |       0x4eef7c60 |         0x400000 |
|  232 | blk.5.ffn_down.weight                |       0x4f2f7c60 |         0x700000 |
|  233 | blk.5.ffn_gate.weight                |       0x4f9f7c60 |         0x700000 |
|  234 | blk.5.ffn_up.weight                  |       0x500f7c60 |         0x700000 |
|  235 | blk.5.post_attention_norm.weight     |       0x507f7c60 |           0x1000 |
|  236 | blk.6.attn_norm.weight               |       0x507f8c60 |           0x1000 |
|  237 | blk.6.ssm_a                          |       0x507f9c60 |             0x40 |
|  238 | blk.6.ssm_conv1d.weight              |       0x507f9ca0 |          0x18000 |
|  239 | blk.6.ssm_dt.bias                    |       0x50811ca0 |             0x40 |
|  240 | blk.6.ssm_beta_alpha.weight          |       0x50811ce0 |          0x10000 |
|  241 | blk.6.attn_qkv_gate.weight           |       0x50821ce0 |        0x1000000 |
|  242 | blk.6.ssm_norm.weight                |       0x51821ce0 |            0x200 |
|  243 | blk.6.ssm_out.weight                 |       0x51821ee0 |         0x400000 |
|  244 | blk.6.ffn_down.weight                |       0x51c21ee0 |         0x700000 |
|  245 | blk.6.ffn_gate.weight                |       0x52321ee0 |         0x700000 |
|  246 | blk.6.ffn_up.weight                  |       0x52a21ee0 |         0x700000 |
|  247 | blk.6.post_attention_norm.weight     |       0x53121ee0 |           0x1000 |
|  248 | blk.7.attn_norm.weight               |       0x53122ee0 |           0x1000 |
|  249 | blk.7.ffn_down.weight                |       0x53123ee0 |         0x700000 |
|  250 | blk.7.ffn_gate.weight                |       0x53823ee0 |         0x700000 |
|  251 | blk.7.ffn_up.weight                  |       0x53f23ee0 |         0x700000 |
|  252 | blk.7.post_attention_norm.weight     |       0x54623ee0 |           0x1000 |
|  253 | blk.7.attn_k_norm.weight             |       0x54624ee0 |            0x400 |
|  254 | blk.7.attn_k.weight                  |       0x546252e0 |         0x100000 |
|  255 | blk.7.attn_output.weight             |       0x547252e0 |         0x400000 |
|  256 | blk.7.attn_q_norm.weight             |       0x54b252e0 |            0x400 |
|  257 | blk.7.attn_q.weight                  |       0x54b256e0 |         0x800000 |
|  258 | blk.7.attn_v.weight                  |       0x553256e0 |         0x100000 |
|  259 | blk.8.attn_norm.weight               |       0x554256e0 |           0x1000 |
|  260 | blk.8.ssm_a                          |       0x554266e0 |             0x40 |
|  261 | blk.8.ssm_conv1d.weight              |       0x55426720 |          0x18000 |
|  262 | blk.8.ssm_dt.bias                    |       0x5543e720 |             0x40 |
|  263 | blk.8.ssm_beta_alpha.weight          |       0x5543e760 |          0x10000 |
|  264 | blk.8.attn_qkv_gate.weight           |       0x5544e760 |        0x1000000 |
|  265 | blk.8.ssm_norm.weight                |       0x5644e760 |            0x200 |
|  266 | blk.8.ssm_out.weight                 |       0x5644e960 |         0x400000 |
|  267 | blk.8.ffn_down.weight                |       0x5684e960 |         0x700000 |
|  268 | blk.8.ffn_gate.weight                |       0x56f4e960 |         0x700000 |
|  269 | blk.8.ffn_up.weight                  |       0x5764e960 |         0x700000 |
|  270 | blk.8.post_attention_norm.weight     |       0x57d4e960 |           0x1000 |
|  271 | blk.9.attn_norm.weight               |       0x57d4f960 |           0x1000 |
|  272 | blk.9.ssm_a                          |       0x57d50960 |             0x40 |
|  273 | blk.9.ssm_conv1d.weight              |       0x57d509a0 |          0x18000 |
|  274 | blk.9.ssm_dt.bias                    |       0x57d689a0 |             0x40 |
|  275 | blk.9.ssm_beta_alpha.weight          |       0x57d689e0 |          0x10000 |
|  276 | blk.9.attn_qkv_gate.weight           |       0x57d789e0 |        0x1000000 |
|  277 | blk.9.ssm_norm.weight                |       0x58d789e0 |            0x200 |
|  278 | blk.9.ssm_out.weight                 |       0x58d78be0 |         0x400000 |
|  279 | blk.9.ffn_down.weight                |       0x59178be0 |         0x700000 |
|  280 | blk.9.ffn_gate.weight                |       0x59878be0 |         0x700000 |
|  281 | blk.9.ffn_up.weight                  |       0x59f78be0 |         0x700000 |
|  282 | blk.9.post_attention_norm.weight     |       0x5a678be0 |           0x1000 |
|  283 | output_norm.weight                   |       0x5a679be0 |           0x1000 |
|  284 | blk.24.nextn.eh_proj.weight          |       0x5a67abe0 |         0x400000 |
|  285 | blk.24.attn_norm.weight              |       0x5aa7abe0 |           0x1000 |
|  286 | blk.24.ffn_down.weight               |       0x5aa7bbe0 |         0x700000 |
|  287 | blk.24.ffn_gate.weight               |       0x5b17bbe0 |         0x700000 |
|  288 | blk.24.ffn_up.weight                 |       0x5b87bbe0 |         0x700000 |
|  289 | blk.24.post_attention_norm.weight    |       0x5bf7bbe0 |           0x1000 |
|  290 | blk.24.attn_k_norm.weight            |       0x5bf7cbe0 |            0x400 |
|  291 | blk.24.attn_k.weight                 |       0x5bf7cfe0 |         0x100000 |
|  292 | blk.24.attn_output.weight            |       0x5c07cfe0 |         0x400000 |
|  293 | blk.24.attn_q_norm.weight            |       0x5c47cfe0 |            0x400 |
|  294 | blk.24.attn_q.weight                 |       0x5c47d3e0 |         0x800000 |
|  295 | blk.24.attn_v.weight                 |       0x5cc7d3e0 |         0x100000 |
|  296 | blk.24.nextn.shared_head_norm.weight |       0x5cd7d3e0 |           0x1000 |
|  297 | blk.24.nextn.enorm.weight            |       0x5cd7e3e0 |           0x1000 |
|  298 | blk.24.nextn.hnorm.weight            |       0x5cd7f3e0 |           0x1000 |

### <a name="base">Base Tensor Group : ~254M Elements</a>

| T_ID | Tensor Layer Name  | Human Friendly Tensor Layer Name | Elements          | Shape                 | Type |     BPW |
|-----:|:-------------------|:---------------------------------|:------------------|:----------------------|:-----|--------:|
|    0 | token_embd.weight  | Token Embedding (W)              | (~254M) 254279680 | 1024 x 248320 x 1 x 1 | BF16 | 16.0000 |
|  283 | output_norm.weight | Output Normalization (W)         | (  ~1K)      1024 | 1024 x      1 x 1 x 1 | F32  | 32.0000 |

- Total elements in base: (~254M) 254280704
- Percentage of total elements: 32.90%
- Bits per Weight (BPW) for base: 16.0001 bits

### <a name="blk_0">Block 0 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                | Human Friendly Tensor Layer Name                | Elements       | Shape               | Type |     BPW |
|-----:|:---------------------------------|:------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|    1 | blk.0.attn_norm.weight           | Block 0 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|    2 | blk.0.ssm_a                      | Block 0 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|    3 | blk.0.ssm_conv1d.weight          | Block 0 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|    4 | blk.0.ssm_dt.bias                | Block 0 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|    5 | blk.0.ssm_beta_alpha.weight      | Block 0 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|    6 | blk.0.attn_qkv_gate.weight       | Block 0 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|    7 | blk.0.ssm_norm.weight            | Block 0 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|    8 | blk.0.ssm_out.weight             | Block 0 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|    9 | blk.0.ffn_down.weight            | Block 0 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   10 | blk.0.ffn_gate.weight            | Block 0 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   11 | blk.0.ffn_up.weight              | Block 0 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   12 | blk.0.post_attention_norm.weight | Block 0 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.0: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.0: 16.0199 bits

### <a name="blk_1">Block 1 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                | Human Friendly Tensor Layer Name                | Elements       | Shape               | Type |     BPW |
|-----:|:---------------------------------|:------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|   13 | blk.1.attn_norm.weight           | Block 1 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|   14 | blk.1.ssm_a                      | Block 1 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|   15 | blk.1.ssm_conv1d.weight          | Block 1 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|   16 | blk.1.ssm_dt.bias                | Block 1 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|   17 | blk.1.ssm_beta_alpha.weight      | Block 1 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|   18 | blk.1.attn_qkv_gate.weight       | Block 1 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|   19 | blk.1.ssm_norm.weight            | Block 1 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|   20 | blk.1.ssm_out.weight             | Block 1 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   21 | blk.1.ffn_down.weight            | Block 1 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   22 | blk.1.ffn_gate.weight            | Block 1 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   23 | blk.1.ffn_up.weight              | Block 1 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   24 | blk.1.post_attention_norm.weight | Block 1 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.1: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.1: 16.0199 bits

### <a name="blk_10">Block 10 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name                 | Elements       | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|   25 | blk.10.attn_norm.weight           | Block 10 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|   26 | blk.10.ssm_a                      | Block 10 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|   27 | blk.10.ssm_conv1d.weight          | Block 10 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|   28 | blk.10.ssm_dt.bias                | Block 10 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|   29 | blk.10.ssm_beta_alpha.weight      | Block 10 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|   30 | blk.10.attn_qkv_gate.weight       | Block 10 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|   31 | blk.10.ssm_norm.weight            | Block 10 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|   32 | blk.10.ssm_out.weight             | Block 10 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   33 | blk.10.ffn_down.weight            | Block 10 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   34 | blk.10.ffn_gate.weight            | Block 10 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   35 | blk.10.ffn_up.weight              | Block 10 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   36 | blk.10.post_attention_norm.weight | Block 10 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.10: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.10: 16.0199 bits

### <a name="blk_11">Block 11 Tensor Group : ~18M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name         | Elements        | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-----------------------------------------|:----------------|:--------------------|:-----|--------:|
|   37 | blk.11.attn_norm.weight           | Block 11 Attention Normalization (W)     | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|   38 | blk.11.ffn_down.weight            | Block 11 Feed-Forward Network "Down" (W) | (  ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   39 | blk.11.ffn_gate.weight            | Block 11 Feed-Forward Network "Gate" (W) | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   40 | blk.11.ffn_up.weight              | Block 11 Feed-Forward Network "Up" (W)   | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   41 | blk.11.post_attention_norm.weight | Block 11 Post_Attention_Norm (W)         | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|   42 | blk.11.attn_k_norm.weight         | Block 11 Attn_K_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|   43 | blk.11.attn_k.weight              | Block 11 Attention Key (W)               | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |
|   44 | blk.11.attn_output.weight         | Block 11 Attention Output (W)            | (  ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   45 | blk.11.attn_q_norm.weight         | Block 11 Attn_Q_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|   46 | blk.11.attn_q.weight              | Block 11 Attention Query (W)             | (  ~4M) 4194304 | 1024 x 4096 x 1 x 1 | BF16 | 16.0000 |
|   47 | blk.11.attn_v.weight              | Block 11 Attention Value (W)             | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |

- Total elements in blk.11: (~18M) 18352640
- Percentage of total elements: 2.37%
- Bits per Weight (BPW) for blk.11: 16.0022 bits

### <a name="blk_12">Block 12 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name                 | Elements       | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|   48 | blk.12.attn_norm.weight           | Block 12 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|   49 | blk.12.ssm_a                      | Block 12 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|   50 | blk.12.ssm_conv1d.weight          | Block 12 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|   51 | blk.12.ssm_dt.bias                | Block 12 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|   52 | blk.12.ssm_beta_alpha.weight      | Block 12 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|   53 | blk.12.attn_qkv_gate.weight       | Block 12 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|   54 | blk.12.ssm_norm.weight            | Block 12 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|   55 | blk.12.ssm_out.weight             | Block 12 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   56 | blk.12.ffn_down.weight            | Block 12 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   57 | blk.12.ffn_gate.weight            | Block 12 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   58 | blk.12.ffn_up.weight              | Block 12 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   59 | blk.12.post_attention_norm.weight | Block 12 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.12: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.12: 16.0199 bits

### <a name="blk_13">Block 13 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name                 | Elements       | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|   60 | blk.13.attn_norm.weight           | Block 13 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|   61 | blk.13.ssm_a                      | Block 13 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|   62 | blk.13.ssm_conv1d.weight          | Block 13 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|   63 | blk.13.ssm_dt.bias                | Block 13 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|   64 | blk.13.ssm_beta_alpha.weight      | Block 13 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|   65 | blk.13.attn_qkv_gate.weight       | Block 13 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|   66 | blk.13.ssm_norm.weight            | Block 13 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|   67 | blk.13.ssm_out.weight             | Block 13 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   68 | blk.13.ffn_down.weight            | Block 13 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   69 | blk.13.ffn_gate.weight            | Block 13 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   70 | blk.13.ffn_up.weight              | Block 13 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   71 | blk.13.post_attention_norm.weight | Block 13 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.13: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.13: 16.0199 bits

### <a name="blk_14">Block 14 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name                 | Elements       | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|   72 | blk.14.attn_norm.weight           | Block 14 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|   73 | blk.14.ssm_a                      | Block 14 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|   74 | blk.14.ssm_conv1d.weight          | Block 14 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|   75 | blk.14.ssm_dt.bias                | Block 14 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|   76 | blk.14.ssm_beta_alpha.weight      | Block 14 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|   77 | blk.14.attn_qkv_gate.weight       | Block 14 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|   78 | blk.14.ssm_norm.weight            | Block 14 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|   79 | blk.14.ssm_out.weight             | Block 14 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   80 | blk.14.ffn_down.weight            | Block 14 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   81 | blk.14.ffn_gate.weight            | Block 14 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   82 | blk.14.ffn_up.weight              | Block 14 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   83 | blk.14.post_attention_norm.weight | Block 14 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.14: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.14: 16.0199 bits

### <a name="blk_15">Block 15 Tensor Group : ~18M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name         | Elements        | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-----------------------------------------|:----------------|:--------------------|:-----|--------:|
|   84 | blk.15.attn_norm.weight           | Block 15 Attention Normalization (W)     | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|   85 | blk.15.ffn_down.weight            | Block 15 Feed-Forward Network "Down" (W) | (  ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   86 | blk.15.ffn_gate.weight            | Block 15 Feed-Forward Network "Gate" (W) | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   87 | blk.15.ffn_up.weight              | Block 15 Feed-Forward Network "Up" (W)   | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|   88 | blk.15.post_attention_norm.weight | Block 15 Post_Attention_Norm (W)         | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|   89 | blk.15.attn_k_norm.weight         | Block 15 Attn_K_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|   90 | blk.15.attn_k.weight              | Block 15 Attention Key (W)               | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |
|   91 | blk.15.attn_output.weight         | Block 15 Attention Output (W)            | (  ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|   92 | blk.15.attn_q_norm.weight         | Block 15 Attn_Q_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|   93 | blk.15.attn_q.weight              | Block 15 Attention Query (W)             | (  ~4M) 4194304 | 1024 x 4096 x 1 x 1 | BF16 | 16.0000 |
|   94 | blk.15.attn_v.weight              | Block 15 Attention Value (W)             | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |

- Total elements in blk.15: (~18M) 18352640
- Percentage of total elements: 2.37%
- Bits per Weight (BPW) for blk.15: 16.0022 bits

### <a name="blk_16">Block 16 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name                 | Elements       | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|   95 | blk.16.attn_norm.weight           | Block 16 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|   96 | blk.16.ssm_a                      | Block 16 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|   97 | blk.16.ssm_conv1d.weight          | Block 16 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|   98 | blk.16.ssm_dt.bias                | Block 16 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|   99 | blk.16.ssm_beta_alpha.weight      | Block 16 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|  100 | blk.16.attn_qkv_gate.weight       | Block 16 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|  101 | blk.16.ssm_norm.weight            | Block 16 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|  102 | blk.16.ssm_out.weight             | Block 16 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  103 | blk.16.ffn_down.weight            | Block 16 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  104 | blk.16.ffn_gate.weight            | Block 16 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  105 | blk.16.ffn_up.weight              | Block 16 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  106 | blk.16.post_attention_norm.weight | Block 16 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.16: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.16: 16.0199 bits

### <a name="blk_17">Block 17 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name                 | Elements       | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|  107 | blk.17.attn_norm.weight           | Block 17 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  108 | blk.17.ssm_a                      | Block 17 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  109 | blk.17.ssm_conv1d.weight          | Block 17 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|  110 | blk.17.ssm_dt.bias                | Block 17 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  111 | blk.17.ssm_beta_alpha.weight      | Block 17 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|  112 | blk.17.attn_qkv_gate.weight       | Block 17 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|  113 | blk.17.ssm_norm.weight            | Block 17 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|  114 | blk.17.ssm_out.weight             | Block 17 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  115 | blk.17.ffn_down.weight            | Block 17 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  116 | blk.17.ffn_gate.weight            | Block 17 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  117 | blk.17.ffn_up.weight              | Block 17 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  118 | blk.17.post_attention_norm.weight | Block 17 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.17: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.17: 16.0199 bits

### <a name="blk_18">Block 18 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name                 | Elements       | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|  119 | blk.18.attn_norm.weight           | Block 18 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  120 | blk.18.ssm_a                      | Block 18 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  121 | blk.18.ssm_conv1d.weight          | Block 18 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|  122 | blk.18.ssm_dt.bias                | Block 18 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  123 | blk.18.ssm_beta_alpha.weight      | Block 18 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|  124 | blk.18.attn_qkv_gate.weight       | Block 18 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|  125 | blk.18.ssm_norm.weight            | Block 18 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|  126 | blk.18.ssm_out.weight             | Block 18 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  127 | blk.18.ffn_down.weight            | Block 18 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  128 | blk.18.ffn_gate.weight            | Block 18 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  129 | blk.18.ffn_up.weight              | Block 18 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  130 | blk.18.post_attention_norm.weight | Block 18 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.18: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.18: 16.0199 bits

### <a name="blk_19">Block 19 Tensor Group : ~18M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name         | Elements        | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-----------------------------------------|:----------------|:--------------------|:-----|--------:|
|  131 | blk.19.attn_norm.weight           | Block 19 Attention Normalization (W)     | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  132 | blk.19.ffn_down.weight            | Block 19 Feed-Forward Network "Down" (W) | (  ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  133 | blk.19.ffn_gate.weight            | Block 19 Feed-Forward Network "Gate" (W) | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  134 | blk.19.ffn_up.weight              | Block 19 Feed-Forward Network "Up" (W)   | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  135 | blk.19.post_attention_norm.weight | Block 19 Post_Attention_Norm (W)         | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  136 | blk.19.attn_k_norm.weight         | Block 19 Attn_K_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|  137 | blk.19.attn_k.weight              | Block 19 Attention Key (W)               | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |
|  138 | blk.19.attn_output.weight         | Block 19 Attention Output (W)            | (  ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  139 | blk.19.attn_q_norm.weight         | Block 19 Attn_Q_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|  140 | blk.19.attn_q.weight              | Block 19 Attention Query (W)             | (  ~4M) 4194304 | 1024 x 4096 x 1 x 1 | BF16 | 16.0000 |
|  141 | blk.19.attn_v.weight              | Block 19 Attention Value (W)             | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |

- Total elements in blk.19: (~18M) 18352640
- Percentage of total elements: 2.37%
- Bits per Weight (BPW) for blk.19: 16.0022 bits

### <a name="blk_2">Block 2 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                | Human Friendly Tensor Layer Name                | Elements       | Shape               | Type |     BPW |
|-----:|:---------------------------------|:------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|  142 | blk.2.attn_norm.weight           | Block 2 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  143 | blk.2.ssm_a                      | Block 2 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  144 | blk.2.ssm_conv1d.weight          | Block 2 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|  145 | blk.2.ssm_dt.bias                | Block 2 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  146 | blk.2.ssm_beta_alpha.weight      | Block 2 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|  147 | blk.2.attn_qkv_gate.weight       | Block 2 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|  148 | blk.2.ssm_norm.weight            | Block 2 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|  149 | blk.2.ssm_out.weight             | Block 2 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  150 | blk.2.ffn_down.weight            | Block 2 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  151 | blk.2.ffn_gate.weight            | Block 2 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  152 | blk.2.ffn_up.weight              | Block 2 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  153 | blk.2.post_attention_norm.weight | Block 2 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.2: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.2: 16.0199 bits

### <a name="blk_20">Block 20 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name                 | Elements       | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|  154 | blk.20.attn_norm.weight           | Block 20 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  155 | blk.20.ssm_a                      | Block 20 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  156 | blk.20.ssm_conv1d.weight          | Block 20 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|  157 | blk.20.ssm_dt.bias                | Block 20 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  158 | blk.20.ssm_beta_alpha.weight      | Block 20 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|  159 | blk.20.attn_qkv_gate.weight       | Block 20 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|  160 | blk.20.ssm_norm.weight            | Block 20 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|  161 | blk.20.ssm_out.weight             | Block 20 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  162 | blk.20.ffn_down.weight            | Block 20 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  163 | blk.20.ffn_gate.weight            | Block 20 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  164 | blk.20.ffn_up.weight              | Block 20 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  165 | blk.20.post_attention_norm.weight | Block 20 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.20: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.20: 16.0199 bits

### <a name="blk_21">Block 21 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name                 | Elements       | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|  166 | blk.21.attn_norm.weight           | Block 21 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  167 | blk.21.ssm_a                      | Block 21 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  168 | blk.21.ssm_conv1d.weight          | Block 21 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|  169 | blk.21.ssm_dt.bias                | Block 21 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  170 | blk.21.ssm_beta_alpha.weight      | Block 21 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|  171 | blk.21.attn_qkv_gate.weight       | Block 21 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|  172 | blk.21.ssm_norm.weight            | Block 21 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|  173 | blk.21.ssm_out.weight             | Block 21 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  174 | blk.21.ffn_down.weight            | Block 21 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  175 | blk.21.ffn_gate.weight            | Block 21 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  176 | blk.21.ffn_up.weight              | Block 21 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  177 | blk.21.post_attention_norm.weight | Block 21 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.21: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.21: 16.0199 bits

### <a name="blk_22">Block 22 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name                 | Elements       | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|  178 | blk.22.attn_norm.weight           | Block 22 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  179 | blk.22.ssm_a                      | Block 22 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  180 | blk.22.ssm_conv1d.weight          | Block 22 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|  181 | blk.22.ssm_dt.bias                | Block 22 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  182 | blk.22.ssm_beta_alpha.weight      | Block 22 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|  183 | blk.22.attn_qkv_gate.weight       | Block 22 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|  184 | blk.22.ssm_norm.weight            | Block 22 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|  185 | blk.22.ssm_out.weight             | Block 22 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  186 | blk.22.ffn_down.weight            | Block 22 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  187 | blk.22.ffn_gate.weight            | Block 22 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  188 | blk.22.ffn_up.weight              | Block 22 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  189 | blk.22.post_attention_norm.weight | Block 22 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.22: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.22: 16.0199 bits

### <a name="blk_23">Block 23 Tensor Group : ~18M Elements</a>

| T_ID | Tensor Layer Name                 | Human Friendly Tensor Layer Name         | Elements        | Shape               | Type |     BPW |
|-----:|:----------------------------------|:-----------------------------------------|:----------------|:--------------------|:-----|--------:|
|  190 | blk.23.attn_norm.weight           | Block 23 Attention Normalization (W)     | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  191 | blk.23.ffn_down.weight            | Block 23 Feed-Forward Network "Down" (W) | (  ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  192 | blk.23.ffn_gate.weight            | Block 23 Feed-Forward Network "Gate" (W) | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  193 | blk.23.ffn_up.weight              | Block 23 Feed-Forward Network "Up" (W)   | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  194 | blk.23.post_attention_norm.weight | Block 23 Post_Attention_Norm (W)         | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  195 | blk.23.attn_k_norm.weight         | Block 23 Attn_K_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|  196 | blk.23.attn_k.weight              | Block 23 Attention Key (W)               | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |
|  197 | blk.23.attn_output.weight         | Block 23 Attention Output (W)            | (  ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  198 | blk.23.attn_q_norm.weight         | Block 23 Attn_Q_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|  199 | blk.23.attn_q.weight              | Block 23 Attention Query (W)             | (  ~4M) 4194304 | 1024 x 4096 x 1 x 1 | BF16 | 16.0000 |
|  200 | blk.23.attn_v.weight              | Block 23 Attention Value (W)             | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |

- Total elements in blk.23: (~18M) 18352640
- Percentage of total elements: 2.37%
- Bits per Weight (BPW) for blk.23: 16.0022 bits

### <a name="blk_3">Block 3 Tensor Group : ~18M Elements</a>

| T_ID | Tensor Layer Name                | Human Friendly Tensor Layer Name        | Elements        | Shape               | Type |     BPW |
|-----:|:---------------------------------|:----------------------------------------|:----------------|:--------------------|:-----|--------:|
|  201 | blk.3.attn_norm.weight           | Block 3 Attention Normalization (W)     | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  202 | blk.3.ffn_down.weight            | Block 3 Feed-Forward Network "Down" (W) | (  ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  203 | blk.3.ffn_gate.weight            | Block 3 Feed-Forward Network "Gate" (W) | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  204 | blk.3.ffn_up.weight              | Block 3 Feed-Forward Network "Up" (W)   | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  205 | blk.3.post_attention_norm.weight | Block 3 Post_Attention_Norm (W)         | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  206 | blk.3.attn_k_norm.weight         | Block 3 Attn_K_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|  207 | blk.3.attn_k.weight              | Block 3 Attention Key (W)               | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |
|  208 | blk.3.attn_output.weight         | Block 3 Attention Output (W)            | (  ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  209 | blk.3.attn_q_norm.weight         | Block 3 Attn_Q_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|  210 | blk.3.attn_q.weight              | Block 3 Attention Query (W)             | (  ~4M) 4194304 | 1024 x 4096 x 1 x 1 | BF16 | 16.0000 |
|  211 | blk.3.attn_v.weight              | Block 3 Attention Value (W)             | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |

- Total elements in blk.3: (~18M) 18352640
- Percentage of total elements: 2.37%
- Bits per Weight (BPW) for blk.3: 16.0022 bits

### <a name="blk_4">Block 4 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                | Human Friendly Tensor Layer Name                | Elements       | Shape               | Type |     BPW |
|-----:|:---------------------------------|:------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|  212 | blk.4.attn_norm.weight           | Block 4 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  213 | blk.4.ssm_a                      | Block 4 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  214 | blk.4.ssm_conv1d.weight          | Block 4 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|  215 | blk.4.ssm_dt.bias                | Block 4 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  216 | blk.4.ssm_beta_alpha.weight      | Block 4 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|  217 | blk.4.attn_qkv_gate.weight       | Block 4 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|  218 | blk.4.ssm_norm.weight            | Block 4 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|  219 | blk.4.ssm_out.weight             | Block 4 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  220 | blk.4.ffn_down.weight            | Block 4 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  221 | blk.4.ffn_gate.weight            | Block 4 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  222 | blk.4.ffn_up.weight              | Block 4 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  223 | blk.4.post_attention_norm.weight | Block 4 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.4: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.4: 16.0199 bits

### <a name="blk_5">Block 5 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                | Human Friendly Tensor Layer Name                | Elements       | Shape               | Type |     BPW |
|-----:|:---------------------------------|:------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|  224 | blk.5.attn_norm.weight           | Block 5 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  225 | blk.5.ssm_a                      | Block 5 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  226 | blk.5.ssm_conv1d.weight          | Block 5 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|  227 | blk.5.ssm_dt.bias                | Block 5 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  228 | blk.5.ssm_beta_alpha.weight      | Block 5 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|  229 | blk.5.attn_qkv_gate.weight       | Block 5 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|  230 | blk.5.ssm_norm.weight            | Block 5 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|  231 | blk.5.ssm_out.weight             | Block 5 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  232 | blk.5.ffn_down.weight            | Block 5 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  233 | blk.5.ffn_gate.weight            | Block 5 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  234 | blk.5.ffn_up.weight              | Block 5 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  235 | blk.5.post_attention_norm.weight | Block 5 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.5: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.5: 16.0199 bits

### <a name="blk_6">Block 6 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                | Human Friendly Tensor Layer Name                | Elements       | Shape               | Type |     BPW |
|-----:|:---------------------------------|:------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|  236 | blk.6.attn_norm.weight           | Block 6 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  237 | blk.6.ssm_a                      | Block 6 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  238 | blk.6.ssm_conv1d.weight          | Block 6 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|  239 | blk.6.ssm_dt.bias                | Block 6 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  240 | blk.6.ssm_beta_alpha.weight      | Block 6 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|  241 | blk.6.attn_qkv_gate.weight       | Block 6 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|  242 | blk.6.ssm_norm.weight            | Block 6 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|  243 | blk.6.ssm_out.weight             | Block 6 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  244 | blk.6.ffn_down.weight            | Block 6 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  245 | blk.6.ffn_gate.weight            | Block 6 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  246 | blk.6.ffn_up.weight              | Block 6 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  247 | blk.6.post_attention_norm.weight | Block 6 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.6: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.6: 16.0199 bits

### <a name="blk_7">Block 7 Tensor Group : ~18M Elements</a>

| T_ID | Tensor Layer Name                | Human Friendly Tensor Layer Name        | Elements        | Shape               | Type |     BPW |
|-----:|:---------------------------------|:----------------------------------------|:----------------|:--------------------|:-----|--------:|
|  248 | blk.7.attn_norm.weight           | Block 7 Attention Normalization (W)     | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  249 | blk.7.ffn_down.weight            | Block 7 Feed-Forward Network "Down" (W) | (  ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  250 | blk.7.ffn_gate.weight            | Block 7 Feed-Forward Network "Gate" (W) | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  251 | blk.7.ffn_up.weight              | Block 7 Feed-Forward Network "Up" (W)   | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  252 | blk.7.post_attention_norm.weight | Block 7 Post_Attention_Norm (W)         | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  253 | blk.7.attn_k_norm.weight         | Block 7 Attn_K_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|  254 | blk.7.attn_k.weight              | Block 7 Attention Key (W)               | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |
|  255 | blk.7.attn_output.weight         | Block 7 Attention Output (W)            | (  ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  256 | blk.7.attn_q_norm.weight         | Block 7 Attn_Q_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|  257 | blk.7.attn_q.weight              | Block 7 Attention Query (W)             | (  ~4M) 4194304 | 1024 x 4096 x 1 x 1 | BF16 | 16.0000 |
|  258 | blk.7.attn_v.weight              | Block 7 Attention Value (W)             | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |

- Total elements in blk.7: (~18M) 18352640
- Percentage of total elements: 2.37%
- Bits per Weight (BPW) for blk.7: 16.0022 bits

### <a name="blk_8">Block 8 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                | Human Friendly Tensor Layer Name                | Elements       | Shape               | Type |     BPW |
|-----:|:---------------------------------|:------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|  259 | blk.8.attn_norm.weight           | Block 8 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  260 | blk.8.ssm_a                      | Block 8 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  261 | blk.8.ssm_conv1d.weight          | Block 8 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|  262 | blk.8.ssm_dt.bias                | Block 8 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  263 | blk.8.ssm_beta_alpha.weight      | Block 8 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|  264 | blk.8.attn_qkv_gate.weight       | Block 8 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|  265 | blk.8.ssm_norm.weight            | Block 8 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|  266 | blk.8.ssm_out.weight             | Block 8 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  267 | blk.8.ffn_down.weight            | Block 8 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  268 | blk.8.ffn_gate.weight            | Block 8 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  269 | blk.8.ffn_up.weight              | Block 8 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  270 | blk.8.post_attention_norm.weight | Block 8 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.8: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.8: 16.0199 bits

### <a name="blk_9">Block 9 Tensor Group : ~22M Elements</a>

| T_ID | Tensor Layer Name                | Human Friendly Tensor Layer Name                | Elements       | Shape               | Type |     BPW |
|-----:|:---------------------------------|:------------------------------------------------|:---------------|:--------------------|:-----|--------:|
|  271 | blk.9.attn_norm.weight           | Block 9 Attention Normalization (W)             | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  272 | blk.9.ssm_a                      | Block 9 State Space Model State Compression     | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  273 | blk.9.ssm_conv1d.weight          | Block 9 State Space Model Rolling/Shift (W)     | (~25K)   24576 |    4 x 6144 x 1 x 1 | F32  | 32.0000 |
|  274 | blk.9.ssm_dt.bias                | Block 9 State Space Model Time Step (B)         | (  16)      16 |   16 x    1 x 1 x 1 | F32  | 32.0000 |
|  275 | blk.9.ssm_beta_alpha.weight      | Block 9 Ssm_Beta_Alpha (W)                      | (~33K)   32768 | 1024 x   32 x 1 x 1 | BF16 | 16.0000 |
|  276 | blk.9.attn_qkv_gate.weight       | Block 9 Attn_Qkv_Gate (W)                       | ( ~8M) 8388608 | 1024 x 8192 x 1 x 1 | BF16 | 16.0000 |
|  277 | blk.9.ssm_norm.weight            | Block 9 Ssm_Norm (W)                            | ( 128)     128 |  128 x    1 x 1 x 1 | F32  | 32.0000 |
|  278 | blk.9.ssm_out.weight             | Block 9 State Space Model Output Projection (W) | ( ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  279 | blk.9.ffn_down.weight            | Block 9 Feed-Forward Network "Down" (W)         | ( ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  280 | blk.9.ffn_gate.weight            | Block 9 Feed-Forward Network "Gate" (W)         | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  281 | blk.9.ffn_up.weight              | Block 9 Feed-Forward Network "Up" (W)           | ( ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  282 | blk.9.post_attention_norm.weight | Block 9 Post_Attention_Norm (W)                 | ( ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.9: (~22M) 21555360
- Percentage of total elements: 2.79%
- Bits per Weight (BPW) for blk.9: 16.0199 bits

### <a name="blk_24">Block 24 Tensor Group : ~20M Elements</a>

| T_ID | Tensor Layer Name                    | Human Friendly Tensor Layer Name         | Elements        | Shape               | Type |     BPW |
|-----:|:-------------------------------------|:-----------------------------------------|:----------------|:--------------------|:-----|--------:|
|  284 | blk.24.nextn.eh_proj.weight          | Block 24 Nextn Eh_Proj (W)               | (  ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  285 | blk.24.attn_norm.weight              | Block 24 Attention Normalization (W)     | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  286 | blk.24.ffn_down.weight               | Block 24 Feed-Forward Network "Down" (W) | (  ~4M) 3670016 | 3584 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  287 | blk.24.ffn_gate.weight               | Block 24 Feed-Forward Network "Gate" (W) | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  288 | blk.24.ffn_up.weight                 | Block 24 Feed-Forward Network "Up" (W)   | (  ~4M) 3670016 | 1024 x 3584 x 1 x 1 | BF16 | 16.0000 |
|  289 | blk.24.post_attention_norm.weight    | Block 24 Post_Attention_Norm (W)         | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  290 | blk.24.attn_k_norm.weight            | Block 24 Attn_K_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|  291 | blk.24.attn_k.weight                 | Block 24 Attention Key (W)               | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |
|  292 | blk.24.attn_output.weight            | Block 24 Attention Output (W)            | (  ~2M) 2097152 | 2048 x 1024 x 1 x 1 | BF16 | 16.0000 |
|  293 | blk.24.attn_q_norm.weight            | Block 24 Attn_Q_Norm (W)                 | (  256)     256 |  256 x    1 x 1 x 1 | F32  | 32.0000 |
|  294 | blk.24.attn_q.weight                 | Block 24 Attention Query (W)             | (  ~4M) 4194304 | 1024 x 4096 x 1 x 1 | BF16 | 16.0000 |
|  295 | blk.24.attn_v.weight                 | Block 24 Attention Value (W)             | (~524K)  524288 | 1024 x  512 x 1 x 1 | BF16 | 16.0000 |
|  296 | blk.24.nextn.shared_head_norm.weight | Block 24 Nextn Shared_Head_Norm (W)      | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  297 | blk.24.nextn.enorm.weight            | Block 24 Nextn Enorm (W)                 | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |
|  298 | blk.24.nextn.hnorm.weight            | Block 24 Nextn Hnorm (W)                 | (  ~1K)    1024 | 1024 x    1 x 1 x 1 | F32  | 32.0000 |

- Total elements in blk.24: (~20M) 20452864
- Percentage of total elements: 2.65%
- Bits per Weight (BPW) for blk.24: 16.0044 bits

Total BPW for Qwen3.5-0.8B-BF16.gguf: 16.0104 bits
