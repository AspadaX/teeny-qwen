# Full Attention in Qwen3.5

## A guided tour from the inference loop down to the dot products

---

## 0. The one-paragraph version

Qwen3.5 is a hybrid decoder. Most of its layers use **Gated DeltaNet (GDN)**, a linear-attention mechanism with a fixed-size recurrent state. Every fourth layer uses **full attention**, meaning classic causal softmax attention where every token can look at every earlier token. Qwen’s full-attention layer is not plain vanilla attention: it adds **QK RMSNorm**, **partial RoPE**, **grouped-query attention**, and a **sigmoid output gate** fused into the query projection. The result is a layer that is more stable to train and cheaper to serve than full quadratic attention at every layer.

The layer you are implementing, `compute_full_attention`, is exactly that gated full-attention mixer — one box inside a decoder block, not the whole model.

---

## 1. What “full attention” means here

“Full attention” is Qwen’s name for the **softmax-attention layers in a hybrid stack**, as opposed to the Gated DeltaNet layers.

| | Gated DeltaNet layer | Full-attention layer |
|---|---|---|
| Type | Linear attention / recurrent | Softmax attention |
| Token mixing | Fixed-size recurrent state | Every token attends to earlier tokens |
| Compute vs sequence length | Linear | Quadratic |
| Decode state | Constant-size state | Growing KV cache |
| How often | 3 out of 4 layers | 1 out of 4 layers |
| Main strength | Cheap long-context processing | Precise recall and global mixing |

“Full” does **not** mean every layer is full attention. It means this layer performs the full token-to-token attention operation.

Qwen3.5 inherits this design from **Qwen3-Next**. The full-attention layer is often called **Gated Attention** because of its sigmoid output gate.

---

## 2. Zoom level 1: where attention sits in the inference loop

```mermaid
flowchart TD
    A["Prompt text"] --> B["Tokenizer"]
    B --> C["Token IDs<br/>[B, S]"]
    C --> D["Embedding lookup"]
    D --> E["Hidden states<br/>[B, S, H]"]

    E --> F["Prefill:<br/>all S prompt tokens<br/>through every decoder block"]
    F --> G["KV cache for full-attention layers<br/>recurrent state for GDN layers"]
    G --> H["Final RMSNorm + LM head"]
    H --> I["Logits for the last position"]
    I --> J["Sample next token"]

    J --> K{"EOS or limit?"}
    K -- "no" --> L["Decode:<br/>one new token<br/>through every decoder block"]
    L --> M["Append new K/V to cache<br/>update GDN state"]
    M --> H
    K -- "yes" --> N["Return generated text"]
```

There are two phases:

### Prefill

The prompt contains `S` tokens. All of them are processed in parallel. In full-attention layers, this produces an `S × S` causal score matrix. The K/V tensors for every prompt token are written into the KV cache.

### Decode

One new token is processed at a time. In full-attention layers:

- the new token produces one query,
- its key and value are appended to the cache,
- the query attends to all cached keys,
- the output becomes the new hidden state.

GDN layers do something different: instead of a growing KV cache, they update a fixed-size recurrent state.

This is the central efficiency trick of the hybrid architecture: only the full-attention layers pay the growing-cache cost.

---

## 3. Zoom level 2: the decoder stack is 3:1

```mermaid
flowchart LR
    subgraph Group1["One 3:1 group"]
        G1["GDN"] --> G2["GDN"] --> G3["GDN"] --> A1["Gated full attention"]
    end
    subgraph Group2["Next group"]
        G4["GDN"] --> G5["GDN"] --> G6["GDN"] --> A2["Gated full attention"]
    end
    A1 --> G4
    A2 --> D["..."]
```

For Qwen3.5-397B-A17B:

- 60 decoder layers,
- 15 groups of `3 × GDN + 1 × gated full attention`,
- so 45 GDN layers and 15 full-attention layers.

The GGUF metadata encodes this in `full_attention_interval` and `attention.recurrent_layers`. The interval is typically 4, but the file’s explicit per-layer list wins.

Each layer also has an FFN or MoE block after the mixer. The 3:1 pattern is only about the token-mixing part.

---

## 4. Zoom level 3: one decoder block

```mermaid
flowchart TD
    X["x [B, S, H]"] --> N1["RMSNorm<br/>attn_norm"]
    N1 --> M{"Which mixer?"}

    M -- "3 of 4 layers" --> GDN["Gated DeltaNet"]
    M -- "1 of 4 layers" --> FA["Gated full attention"]

    GDN --> R1["+ residual"]
    FA --> R1

    R1 --> N2["RMSNorm<br/>post_attention_norm"]
    N2 --> FFN["FFN or MoE"]
    FFN --> R2["+ residual"]
    R2 --> Y["x' [B, S, H]"]
```

Qwen3.5 uses **pre-norm** blocks:

1. normalize the residual stream,
2. run the mixer,
3. add the mixer output back to the residual stream,
4. normalize again,
5. run the FFN/MoE,
6. add again.

The `compute_full_attention` function corresponds only to the **Gated full attention** box. The surrounding RMSNorm, residual, FFN/MoE, and cache handling live outside it.

---

## 5. Zoom level 4: inside the full-attention mixer

```mermaid
flowchart TD
    X["x [B,S,H]"] --> WQ["query + gate projection"]
    X --> WK["key projection"]
    X --> WV["value projection"]

    WQ --> SPLIT["reshape to [B,S,Nq,2,D]<br/>split last axis"]
    SPLIT --> Q["q [B,S,Nq,D]"]
    SPLIT --> G["gate [B,S,Nq,D]"]

    Q --> QN["RMSNorm per query head"]
    WK --> KN["RMSNorm per key head"]
    QN --> QR["partial RoPE"]
    KN --> KR["partial RoPE"]

    QR --> QT["transpose to [B,Nq,S,D]"]
    KR --> KT["transpose to [B,Nkv,S,D]"]
    WV --> VT["transpose to [B,Nkv,S,D]"]

    KT --> RK["repeat KV heads<br/>[B,Nq,S,D]"]
    VT --> RV["repeat V heads<br/>[B,Nq,S,D]"]

    QT --> SC["scores = q · kᵀ / sqrt(D)<br/>[B,Nq,S,S]"]
    RK --> SC
    SC --> CM["causal mask"]
    CM --> SM["softmax over key axis"]
    SM --> AV["attention = weights · v<br/>[B,Nq,S,D]"]
    RV --> AV

    AV --> MERGE["merge heads<br/>[B,S,Nq·D]"]
    G --> SIG["sigmoid(gate)"]
    MERGE --> MUL["elementwise multiply"]
    SIG --> MUL
    MUL --> OUT["output projection<br/>[B,S,H]"]
```

Key shape transitions:

```text
hidden              [B, S, H]
q + gate             [B, S, 2 · Nq · D]
per-head split       [B, S, Nq, 2 · D]
q                    [B, S, Nq, D]
k, v                 [B, S, Nkv, D]
attention layout     [B, Nq, S, D] and [B, Nkv, S, D]
scores               [B, Nq, S, S]
attention output     [B, Nq, S, D]
merged output        [B, S, Nq · D]
final output         [B, S, H]
```

`Nq` is the query-head count, `Nkv` is the key/value-head count, and `D` is the per-head dimension.

---

## 6. The algorithm step by step

For one layer, one batch element, one head `h`, and token position `i`:

### 6.1 Project to query, key, value, and gate

The query projection is fused:

\[
[q_i \mid g_i] = x_i W_q^\top
\]

where `W_q` has shape `[2 · Nq · D, H]`. The output contains, for each head, `D` query values followed by `D` gate values.

The key and value projections are ordinary:

\[
k_j = x_j W_k^\top, \qquad v_j = x_j W_v^\top
\]

### 6.2 Normalize each head

Qwen applies RMSNorm separately to each query head and each key head, **before** RoPE:

\[
q_i^h \leftarrow \frac{q_i^h}{\sqrt{\mathrm{mean}((q_i^h)^2) + \epsilon}} \odot w_q
\]

The key head gets the same treatment with `w_k`.

This is why `query_norm` and `key_norm` are vectors of length `D`, not `Nq · D`.

### 6.3 Apply partial RoPE

Only the first `R` dimensions of each head are rotated. In Qwen3.5-397B-A17B, `D = 256` and `R = 64`, so 25% of the head dimensions carry position information.

For each pair `(i, i + R/2)`:

\[
\begin{aligned}
q'_i &= q_i \cos\theta - q_{i+R/2} \sin\theta \\
q'_{i+R/2} &= q_i \sin\theta + q_{i+R/2} \cos\theta
\end{aligned}
\]

with

\[
\theta = \frac{\text{position}}{10000^{2i/R}}
\]

The remaining `D - R` dimensions pass through unchanged. This is the **NEOX** pairing convention.

Qwen3.5 is multimodal and uses interleaved MRoPE with sections such as `[11, 11, 10, 0]`. For **text-only** inputs, the temporal, height, and width positions are identical, so MRoPE collapses to ordinary NEOX RoPE. The Rust function currently targets the text-only case.

### 6.4 Repeat KV heads for GQA

Qwen3.5-397B-A17B has `Nq = 32` query heads and `Nkv = 2` KV heads. Each KV head is shared by 16 query heads.

```mermaid
flowchart LR
    Q0["query head 0"] --> KV0["KV head 0"]
    Q1["query head 1"] --> KV0
    QD["..."] --> KV0
    Q16["query head 16"] --> KV1["KV head 1"]
    Q17["query head 17"] --> KV1
    QD2["..."] --> KV1
```

The mapping is contiguous:

\[
\text{kv head} = \left\lfloor \frac{h}{N_q / N_{kv}} \right\rfloor
\]

not `h % Nkv`.

### 6.5 Compute causal scores

\[
s_{ij}^h = \frac{q_i^h \cdot k_j^h}{\sqrt{D}}
\]

The scale `1/√D` keeps the dot products from growing with the head dimension, which would push softmax into saturation.

Then apply the causal mask:

\[
s_{ij}^h = -\infty \quad \text{if } j > i
\]

and softmax over the key axis:

\[
\alpha_{ij}^h = \frac{\exp(s_{ij}^h)}{\sum_{m \le i} \exp(s_{im}^h)}
\]

Every row of the attention matrix is a probability distribution over the tokens the query is allowed to see.

### 6.6 Weighted sum of values

\[
a_i^h = \sum_{j \le i} \alpha_{ij}^h v_j^h
\]

This is the standard attention output.

### 6.7 Apply the sigmoid gate

This is the Qwen-specific part:

\[
y_i = \left( \bigoplus_h a_i^h \odot \sigma(g_i) \right) W_o^\top
\]

where:

- `⊕` means concatenate the heads,
- `⊙` is elementwise multiplication,
- `σ` is the sigmoid function,
- `g_i` is the raw gate from the query projection,
- `W_o` maps `Nq · D` back to `H`.

The gate is **elementwise**, **per query head**, and **query-dependent**. It is not a softmax, not a scalar per head, and not applied after the output projection.

The gate is taken from the raw query projection, before RMSNorm and before RoPE.

---

## 7. Why this design?

### 7.1 Hybrid attention: pay quadratic cost only where it matters

Linear attention is cheap but weaker at precise recall. Full attention is expensive but good at exact retrieval and global mixing. Qwen3-Next found that a 3:1 mix consistently beats either pure architecture.

The efficiency win is large:

| | Full-attention layer | GDN layer |
|---|---|---|
| Prefill compute | `O(S² · D · Nq)` | roughly linear in `S` |
| Decode per token | `O(S · D · Nq)` | fixed-size state update |
| Decode state | KV cache grows with `S` | constant-size state |
| Number of layers | 1 in 4 | 3 in 4 |

For long contexts, most layers avoid the growing KV cache entirely.

### 7.2 The sigmoid gate

The Gated Attention paper (arXiv:2505.06708) found that a **head-specific sigmoid gate applied after SDPA** consistently improves quality and training stability. It introduces a non-linearity after the low-rank attention mapping and acts as a query-dependent filter.

Qwen3-Next adopted this for its full-attention layers. The gate also helps suppress “attention sinks” and “massive activations,” which are common sources of numerical instability in long-context training.

### 7.3 QK RMSNorm

Normalizing each query and key head before the dot product bounds the score magnitudes. This makes training more stable and works especially well with the gate.

Qwen3-Next uses **zero-centered RMSNorm** internally: the learned weight starts at zero and the effective scale is `1 + weight`. The GGUF converter folds that `+1` into the stored norm tensor, so when loading GGUF weights you can use ordinary RMSNorm directly.

### 7.4 Partial RoPE

Rotating only 25% of the head dimensions leaves most of the head as a position-free channel. Qwen3-Next reports that this improves extrapolation to longer sequences. It also reduces the size of the RoPE cache.

### 7.5 GQA

Grouped-query attention reduces the KV cache and memory bandwidth during decoding. Qwen3.5-397B-A17B’s 32 query heads share only 2 KV heads, a 16× reduction in KV cache compared with full multi-head attention.

### 7.6 Larger head dimension

Qwen3.5 uses `D = 256` for full attention, up from 128 in Qwen3. Combined with GQA, this keeps capacity high while keeping the KV cache small.

---

## 8. Prefill vs decode, and where the KV cache lives

```mermaid
sequenceDiagram
    participant T as Tokenizer
    participant B as Decoder blocks
    participant F as Full attention
    participant G as GDN
    participant C as KV cache
    participant S as Sampler

    T->>B: prompt tokens [B,S]
    B->>F: prefill all S tokens
    F->>C: write K,V for every token
    B->>G: prefill all S tokens
    G->>G: build recurrent state
    B->>S: logits for last position
    S-->>B: token 1

    loop each decode step
        B->>F: new token
        F->>C: append new K,V
        C-->>F: all past K,V
        B->>G: new token
        G->>G: update recurrent state
        B->>S: logits
        S-->>B: next token
    end
```

Full-attention layers keep a KV cache. GDN layers keep a recurrent state instead. That is why the hybrid model can serve long contexts much more cheaply than a pure transformer of the same size.

---

## 9. What our Rust function covers

```mermaid
flowchart LR
    subgraph Outside["Outside compute_full_attention"]
        A["attn_norm"] --> B["residual"]
        B --> C["post_attention_norm"]
        C --> D["FFN / MoE"]
        D --> E["residual"]
        F["KV cache"]
        G["sampling"]
    end

    subgraph Inside["compute_full_attention"]
        H["Q/K/V + gate projections"]
        I["QK RMSNorm"]
        J["partial RoPE"]
        K["GQA repeat"]
        L["causal attention"]
        M["sigmoid gate"]
        N["output projection"]
    end
```

`compute_full_attention` is the green box: the mixer for a fresh sequence, without a KV cache. It does not include:

- tokenization or embedding,
- the pre-attention RMSNorm,
- residual connections,
- the post-attention RMSNorm,
- the FFN/MoE,
- KV-cache management,
- the final LM head or sampling.

The already-implemented `compute_attention` is the inner kernel: it takes Q/K/V already shaped as `[B, Nq, S, D]`, and does not include projections, norms, RoPE, GQA, mask, or gate.

---

## 10. Common misconceptions

1. **Heads exist in the embedding.**  
   No. The embedding is `[B, S, H]`. Heads are created by the Q/K/V projections.

2. **“Sequence” means multiple sequences.**  
   No. The sequence axis is token positions. The batch axis indexes independent sequences.

3. **GGUF dictates `[B, heads, sequence, head_dim]`.**  
   No. GGUF stores weights. The 4D activation layout is chosen by the attention implementation so each head can do batched matmuls.

4. **The gate is a separate GGUF tensor.**  
   No. For full attention, query and gate are fused in `attn_q.weight`. The separate `attn_gate` tensor belongs to the split DeltaNet layout.

5. **The gate is applied before attention.**  
   No. It multiplies the attention output, before the output projection.

6. **QK norm happens after RoPE.**  
   No. Normalize each head first, then rotate.

7. **RoPE rotates the whole head.**  
   No. Only `rope_dimension` dims rotate; the rest are untouched.

8. **GQA repeats KV heads with modulo.**  
   No. It repeats them contiguously: query head `h` uses KV head `h / group_size`.

9. **The causal mask is applied after softmax.**  
   No. Mask the scores to `-inf` before softmax.

10. **“Full attention” is a new paper.**  
    No. It is Qwen3-Next’s gated attention design, built from standard SDPA plus the Gated Attention gate, QK-Norm, GQA, and partial RoPE.

---

## 11. Reading list

- **Qwen3-Next blog** — hybrid GDN + Gated Attention architecture:  
  https://qwen.ai/blog?id=qwen3-next
- **Gated Attention paper** — the sigmoid output gate:  
  https://arxiv.org/abs/2505.06708
- **Qwen3.5 release blog** — confirms Qwen3.5 builds on Qwen3-Next:  
  https://qwen.ai/blog?id=qwen3.5
- **Qwen3.5-Omni Technical Report** — closest official Qwen3.5 paper, though it focuses on the Omni model:  
  https://arxiv.org/abs/2604.15804
- **Qwen3 Technical Report** — QK-Norm and the Qwen3 background:  
  https://arxiv.org/abs/2505.09388
- **Gated DeltaNet paper** — the linear-attention half of the hybrid:  
  https://arxiv.org/abs/2412.06464
- **llama.cpp implementation** — `src/models/qwen35.cpp` in your local checkout is the most precise reference for the exact tensor wiring.
- **This repo’s tests** — `tests/full_attention.rs` encode the shapes, gate split, QK norm, partial RoPE, GQA, causal mask, and stability requirements.
