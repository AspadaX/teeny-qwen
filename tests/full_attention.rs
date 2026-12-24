//! Step-by-step tests for `compute_full_attention` (Qwen3.5 gated full attention).
//!
//!     cargo test --test full_attention -- --test-threads=1        # all steps, in order
//!     cargo test --test full_attention step_3                    # one step
//!
//! `hidden` is `[batch, sequence, hidden_size]`. The RoPE tables `rope_cos` and
//! `rope_sin` are `[sequence, rope_dimension / 2]` and are built outside the
//! layer by `create_rope_tables`. Every expected value comes from
//! `compute_reference`, plain loops with no candle. The first steps also use
//! hand-computed expectations, so the reference itself is checked.
//!
//! Qwen3.5 full attention, for one head at one position:
//!
//!     q_and_gate = hidden · query_weightᵀ        per head: [query | gate]
//!     q = rms_norm(q, query_norm)                per head
//!     k = rms_norm(k, key_norm)                  per head
//!     q, k = partial_rope(q, k, cos, sin)        first rope_dimension dims
//!     scores = q · kᵀ / sqrt(head_dimension)     causal mask before softmax
//!     attn = softmax(scores) · v
//!     output = (attn * sigmoid(gate)) · output_weightᵀ
//!
//! Candle traps that are easy to hit here:
//! - `matmul` requires both sides to have the same rank. Flatten
//!   `[batch, sequence, hidden]` to `[batch * sequence, hidden]` before
//!   multiplying by a 2D weight, then reshape back.
//! - `rms_norm`, RoPE, and `reshape` need contiguous inputs. Call
//!   `.contiguous()?` after a `transpose` or `expand`.
//! - `candle_nn::ops::softmax` is already numerically stable.

use candle_core::{DType, Device, Tensor};
use teeny_qwen::qwen35::AttentionConfig;
use teeny_qwen::qwen35::full_attention::{FullAttentionWeights, compute_full_attention};

const EPSILON: f32 = 1e-5;
const TOLERANCE: f32 = 2e-4;
const STABILITY_TOLERANCE: f32 = 1e-3;

struct Case {
    hidden: Tensor,
    /// Position of row 0. The RoPE tables cover `first_position..first_position + sequence`.
    first_position: usize,
    /// `[sequence, rope_dimension / 2]`.
    rope_cos: Tensor,
    /// `[sequence, rope_dimension / 2]`.
    rope_sin: Tensor,
    weights: FullAttentionWeights,
    config: AttentionConfig,
}

// ---------------------------------------------------------------------------
// Step 1: get the output shape right.
// ---------------------------------------------------------------------------

/// `hidden_size` is not a multiple of the head layout, so a missing output
/// projection or a wrong reshape shows up immediately.
#[test]
fn step_1_output_has_expected_shape() {
    let case = create_case(2, 5, 24, 4, 2, 8, 8, 101);

    let output = run("step 1", &case);

    assert_eq!(
        output.dims(),
        case.hidden.dims(),
        "\n[step 1] output shape is wrong.\n{}",
        describe_expected_shapes(&case)
    );
}

// ---------------------------------------------------------------------------
// Step 2: the causal mask and the value/output path.
// ---------------------------------------------------------------------------

/// With zero queries and keys every allowed key gets the same weight. With
/// identity value/output weights and a zero gate, row `position` must be
/// `sigmoid(0) = 0.5` times the average of value rows `0..=position`.
#[test]
fn step_2_causal_average_of_values() {
    let sequence = 4;
    let hidden_size = 8;
    let head_dimension = 8;
    let device = Device::Cpu;
    let mut case = create_case(
        1,
        sequence,
        hidden_size,
        1,
        1,
        head_dimension,
        head_dimension,
        201,
    );

    case.weights.query =
        Tensor::zeros((2 * head_dimension, hidden_size), DType::F32, &device).unwrap();
    case.weights.key = Tensor::zeros((head_dimension, hidden_size), DType::F32, &device).unwrap();
    case.weights.value = create_identity(hidden_size);
    case.weights.output = create_identity(hidden_size);
    case.weights.query_norm = Tensor::ones((head_dimension,), DType::F32, &device).unwrap();
    case.weights.key_norm = Tensor::ones((head_dimension,), DType::F32, &device).unwrap();

    let hidden = read_values(&case.hidden);
    let mut expected = vec![0.0; sequence * hidden_size];
    for position in 0..sequence {
        for component in 0..hidden_size {
            let mean = (0..=position)
                .map(|key_position| hidden[key_position * hidden_size + component])
                .sum::<f32>()
                / (position + 1) as f32;
            expected[position * hidden_size + component] = 0.5 * mean;
        }
    }
    assert_reference_matches("step 2", &case, &expected);

    let output = run("step 2", &case);
    assert_values_close(
        "step 2",
        &case,
        &output,
        &expected,
        TOLERANCE,
        "  Query and key are zero, so every allowed key gets weight 1/(position+1).\n\
         \x20 Value and output are identity, and gate = sigmoid(0) = 0.5.\n\
         \x20 Row `position` must be 0.5 * the average of value rows 0..=position.\n\
         \x20 A full average means the causal mask is missing; a factor of 1 means the gate is missing.",
    );
}

// ---------------------------------------------------------------------------
// Step 3: the query/gate split and the gate activation.
// ---------------------------------------------------------------------------

/// The query projection stores `[query | gate]` *inside each head*. A global
/// split gives different numbers. The gate is `sigmoid`, applied per element.
#[test]
fn step_3_gate_is_per_head_and_sigmoid() {
    let sequence = 3;
    let hidden_size = 8;
    let head_count = 2;
    let head_dimension = 4;
    let device = Device::Cpu;

    // The gate rows read column 0. Keep it at 1 so the gate is a known constant.
    let mut hidden_values = lcg_values(sequence * hidden_size, 301);
    for position in 0..sequence {
        hidden_values[position * hidden_size] = 1.0;
    }
    let hidden = Tensor::from_vec(hidden_values, (1, sequence, hidden_size), &device).unwrap();

    let query_dimension = head_count * head_dimension;
    let gate_values = [[-2.0_f32, -1.0, 0.5, 2.0], [3.0, 1.0, -1.0, -3.0]];
    let mut query_values = vec![0.0; 2 * query_dimension * hidden_size];
    for head in 0..head_count {
        for component in 0..head_dimension {
            let row = head * 2 * head_dimension + head_dimension + component;
            query_values[row * hidden_size] = gate_values[head][component];
        }
    }
    let query =
        Tensor::from_vec(query_values, (2 * query_dimension, hidden_size), &device).unwrap();

    let key = Tensor::zeros((head_dimension, hidden_size), DType::F32, &device).unwrap();

    // Value picks the first four components of the hidden state.
    let mut value_values: Vec<f32> = vec![0.0; head_dimension * hidden_size];
    for component in 0..head_dimension {
        value_values[component * hidden_size + component] = 1.0;
    }
    let value = Tensor::from_vec(value_values, (head_dimension, hidden_size), &device).unwrap();

    // Queries and keys are zero here, so RoPE has nothing to rotate.
    let config = create_config(head_count, 1, head_dimension, 4);
    let (rope_cos, rope_sin) = create_rope_tables(0, sequence, &config);
    let case = Case {
        hidden,
        first_position: 0,
        rope_cos,
        rope_sin,
        weights: FullAttentionWeights {
            query,
            key,
            value,
            output: create_identity(hidden_size),
            query_norm: Tensor::from_vec(vec![0.5_f32, 1.0, 1.5, 2.0], (head_dimension,), &device)
                .unwrap(),
            key_norm: Tensor::ones((head_dimension,), DType::F32, &device).unwrap(),
        },
        config,
    };

    let hidden = read_values(&case.hidden);
    let mut expected = vec![0.0; sequence * hidden_size];
    for position in 0..sequence {
        let mut attended = [0.0_f32; 4];
        for component in 0..head_dimension {
            attended[component] = (0..=position)
                .map(|key_position| hidden[key_position * hidden_size + component])
                .sum::<f32>()
                / (position + 1) as f32;
        }
        for head in 0..head_count {
            for component in 0..head_dimension {
                let gate = gate_values[head][component];
                expected[position * hidden_size + head * head_dimension + component] =
                    attended[component] * sigmoid(gate);
            }
        }
    }
    assert_reference_matches("step 3", &case, &expected);

    let output = run("step 3", &case);
    assert_values_close(
        "step 3",
        &case,
        &output,
        &expected,
        TOLERANCE,
        "  Each query head stores [query | gate] in its own slice of `attn_q`.\n\
         \x20 Here the queries are zero, so attention is the causal average of the value rows.\n\
         \x20 The gate is the raw projection value, and the multiplier is sigmoid(gate), not SiLU.\n\
         \x20 `query_norm` is deliberately non-uniform: it must not touch the gate half.",
    );
}

// ---------------------------------------------------------------------------
// Step 4: per-head RMSNorm on query and key.
// ---------------------------------------------------------------------------

/// Identity RoPE tables (`cos = 1`, `sin = 0`) rotate by angle 0, so this step
/// only tests normalization.
#[test]
fn step_4_query_key_rms_norm() {
    let mut case = create_case(1, 3, 16, 2, 1, 8, 4, 401);
    zero_gate(&mut case.weights, 2, 8);

    let (sequence, half) = (3, case.config.rope_dimension / 2);
    case.rope_cos = Tensor::ones((sequence, half), DType::F32, &Device::Cpu).unwrap();
    case.rope_sin = Tensor::zeros((sequence, half), DType::F32, &Device::Cpu).unwrap();

    // The reference without RoPE is the expected result for identity tables.
    let expected = compute_reference(&case, Mistake::NoRope);

    let output = run("step 4", &case);
    assert_values_close(
        "step 4",
        &case,
        &output,
        &expected,
        TOLERANCE,
        "  The RoPE tables are the identity here, so only the per-head RMSNorm is under test.\n\
         \x20 Normalize each query/key head over its own head_dimension, in float32:\n\
         \x20   y = x * weight / sqrt(mean(x²) + epsilon), with epsilon = 1e-5.\n\
         \x20 Do not normalize across heads, and do not normalize the gate.",
    );
}

// ---------------------------------------------------------------------------
// Step 5: partial RoPE.
// ---------------------------------------------------------------------------

/// Only the first `rope_dimension` dimensions rotate, using NEOX pairs.
#[test]
fn step_5_partial_rope() {
    let mut case = create_case(1, 4, 16, 2, 1, 8, 4, 501);
    zero_gate(&mut case.weights, 2, 8);

    let output = run("step 5", &case);
    assert_close(
        "step 5",
        &case,
        &output,
        "  head_dimension is 8 but rope_dimension is 4: only dims 0..3 rotate.\n\
         \x20 Use NEOX pairs: dim i rotates with dim i + rope_dimension/2.\n\
         \x20 angle = position / base^(2*i/rope_dimension), base = 10000.\n\
         \x20 RMSNorm comes before RoPE. Dims 4..7 pass through unchanged.",
    );
}

/// The layer must rotate with the tables it is given, not rebuild its own.
/// These tables start at position 5, as if 5 tokens came before this sequence.
#[test]
fn step_5_uses_given_rope_tables() {
    let mut case = create_case(1, 4, 16, 2, 1, 8, 4, 511);
    zero_gate(&mut case.weights, 2, 8);
    set_first_position(&mut case, 5);

    let output = run("step 5", &case);
    assert_close(
        "step 5",
        &case,
        &output,
        "  The RoPE tables here start at position 5, not 0.\n\
         \x20 Rotate with rope_cos/rope_sin exactly as passed in: row t of the tables\n\
         \x20 belongs to row t of the sequence. Do not rebuild the angles inside the layer.",
    );
}

// ---------------------------------------------------------------------------
// Step 6: grouped-query attention.
// ---------------------------------------------------------------------------

/// Four query heads share two key/value heads, in contiguous groups.
#[test]
fn step_6_grouped_query_attention() {
    let mut case = create_case(1, 4, 32, 4, 2, 8, 8, 601);
    zero_gate(&mut case.weights, 4, 8);

    let output = run("step 6", &case);
    assert_close(
        "step 6",
        &case,
        &output,
        "  There are 4 query heads and 2 key/value heads, so group_size = 2.\n\
         \x20 Query heads 0,1 share KV head 0; query heads 2,3 share KV head 1.\n\
         \x20 Repeat KV heads contiguously (head / group_size), not with h % key_value_head_count.",
    );
}

// ---------------------------------------------------------------------------
// Step 7: random inputs with several batches and heads.
// ---------------------------------------------------------------------------

/// Everything together, including a non-square output projection.
#[test]
fn step_7_matches_reference_on_random_inputs() {
    let case = create_case(2, 5, 24, 4, 2, 8, 4, 701);

    let output = run("step 7", &case);
    assert_close(
        "step 7",
        &case,
        &output,
        "  This combines everything: per-head query+gate split, q/k norm, partial RoPE,\n\
         \x20 causal attention, GQA, sigmoid gate, and a non-square output projection.\n\
         \x20 The output weight is [hidden_size, head_count * head_dimension], so compute\n\
         \x20 `gated · output_weightᵀ`.",
    );
    check_batches_independent(&case, &output);
}

// ---------------------------------------------------------------------------
// Step 8: numerical stability with large scores.
// ---------------------------------------------------------------------------

/// Large q/k norm weights make the scores large; a naive exp overflows.
#[test]
fn step_8_large_scores_are_stable() {
    let mut case = create_case(2, 5, 24, 4, 2, 8, 4, 801);
    case.weights.query_norm = (case.weights.query_norm * 30.0).unwrap();
    case.weights.key_norm = (case.weights.key_norm * 30.0).unwrap();

    let output = run("step 8", &case);
    let values = read_values(&output);
    let bad_count = values.iter().filter(|value| !value.is_finite()).count();
    assert_eq!(
        bad_count, 0,
        "\n[step 8] output has {bad_count} NaN/inf values. Use a stable softmax:\n\
         subtract the row maximum before exp, or use candle_nn::ops::softmax."
    );
    assert_close_with_tolerance(
        "step 8",
        &case,
        &output,
        STABILITY_TOLERANCE,
        "  The q/k norm weights are scaled by 30, so scores are large.\n\
         \x20 A naive exp(x) overflows float32. Subtract the maximum score in each row first.",
    );
}

// ---------------------------------------------------------------------------
// Step 9: reject bad shapes instead of panicking or silently reshaping.
// ---------------------------------------------------------------------------

#[test]
fn step_9_rejects_bad_shapes() {
    let case = create_case(1, 3, 16, 2, 1, 8, 4, 901);
    let valid = run("step 9", &case);
    assert_eq!(valid.dims(), case.hidden.dims());

    let device = Device::Cpu;
    let bad_hidden = Tensor::zeros((3, 16), DType::F32, &device).unwrap();
    assert!(
        call_layer(&case, &bad_hidden, &case.weights, &case.config).is_err(),
        "\n[step 9] a 2-D hidden state must return an error, not panic or silently reshape."
    );

    let mut bad_weights = create_weights(16, 2, 1, 8, 902);
    bad_weights.query = Tensor::zeros((3, 4), DType::F32, &device).unwrap();
    assert!(
        call_layer(&case, &case.hidden, &bad_weights, &case.config).is_err(),
        "\n[step 9] a query weight with the wrong shape must return an error."
    );

    let bad_config = create_config(3, 2, 8, 4);
    assert!(
        call_layer(&case, &case.hidden, &case.weights, &bad_config).is_err(),
        "\n[step 9] head_count must be divisible by key_value_head_count."
    );

    let bad_rope = create_config(2, 1, 8, 3);
    assert!(
        call_layer(&case, &case.hidden, &case.weights, &bad_rope).is_err(),
        "\n[step 9] rope_dimension must be even and <= head_dimension."
    );

    // The tables must be [sequence, rope_dimension / 2] = [3, 2].
    for bad_table_shape in [(4, 2), (3, 4), (3, 1)] {
        let bad_table = Tensor::zeros(bad_table_shape, DType::F32, &device).unwrap();
        assert!(
            compute_full_attention(
                &case.hidden,
                &bad_table,
                &bad_table,
                &case.weights,
                &case.config,
                EPSILON,
            )
            .is_err(),
            "\n[step 9] RoPE tables of shape {bad_table_shape:?} must return an error; \
             expected [sequence, rope_dimension / 2] = [3, 2]."
        );
    }
}

// ===========================================================================
// Reference implementation: plain loops, no candle.
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mistake {
    None,
    NoCausalMask,
    GlobalGateChunk,
    FullRope,
    AdjacentRope,
    NoRope,
    IgnoredRopeTables,
    NoQueryKeyNorm,
    NormAfterRope,
    SiluGate,
    NoGate,
    WrongGqaRepeat,
    NoScaling,
}

impl Mistake {
    const ALL: [Mistake; 12] = [
        Mistake::NoCausalMask,
        Mistake::GlobalGateChunk,
        Mistake::FullRope,
        Mistake::AdjacentRope,
        Mistake::NoRope,
        Mistake::IgnoredRopeTables,
        Mistake::NoQueryKeyNorm,
        Mistake::NormAfterRope,
        Mistake::SiluGate,
        Mistake::NoGate,
        Mistake::WrongGqaRepeat,
        Mistake::NoScaling,
    ];

    fn explain(self) -> &'static str {
        match self {
            Mistake::None => "no mistake",
            Mistake::NoCausalMask => {
                "You attended to future keys. Apply a lower-triangular mask before softmax."
            }
            Mistake::GlobalGateChunk => {
                "You split the query projection into two global halves. Split per head: each \
                 head stores [query | gate]."
            }
            Mistake::FullRope => {
                "You rotated all head_dimension dims. Only the first rope_dimension dims rotate."
            }
            Mistake::AdjacentRope => {
                "You rotated adjacent pairs (0,1), (2,3), ... Qwen3.5 uses NEOX pairs: \
                 dim i rotates with dim i + rope_dimension/2."
            }
            Mistake::NoRope => "You skipped RoPE.",
            Mistake::IgnoredRopeTables => {
                "You rotated with positions 0..sequence instead of the rope_cos/rope_sin tables \
                 you were given. Use the tables as passed in."
            }
            Mistake::NoQueryKeyNorm => {
                "You skipped the per-head RMSNorm on query and key before attention."
            }
            Mistake::NormAfterRope => {
                "You applied RMSNorm after RoPE. Qwen3.5 normalizes each head first, then rotates."
            }
            Mistake::SiluGate => "You used SiLU for the output gate. Qwen3.5 uses sigmoid(gate).",
            Mistake::NoGate => "You forgot the sigmoid output gate.",
            Mistake::WrongGqaRepeat => {
                "You mapped query head h to KV head h % key_value_head_count. Use \
                 h / (head_count / key_value_head_count)."
            }
            Mistake::NoScaling => "You forgot to divide the scores by sqrt(head_dimension).",
        }
    }
}

/// `compute_reference(case, Mistake::None)` is the definition of the layer.
/// The other variants reproduce common mistakes so failures can name the bug.
fn compute_reference(case: &Case, mistake: Mistake) -> Vec<f32> {
    let (batch, sequence, hidden_size) = case.hidden.dims3().unwrap();
    let attention = &case.config;
    let head_count = attention.head_count;
    let key_value_head_count = attention.key_value_head_count;
    let head_dimension = attention.head_dimension;
    let rope_dimension = attention.rope_dimension;
    let query_dimension = head_count * head_dimension;
    let key_value_dimension = key_value_head_count * head_dimension;
    let group_size = head_count / key_value_head_count;
    let base = attention.rope_frequency_base;

    let hidden = read_values(&case.hidden);
    let query_weight = read_values(&case.weights.query);
    let key_weight = read_values(&case.weights.key);
    let value_weight = read_values(&case.weights.value);
    let output_weight = read_values(&case.weights.output);
    let query_norm = read_values(&case.weights.query_norm);
    let key_norm = read_values(&case.weights.key_norm);

    let mut output = vec![0.0; batch * sequence * hidden_size];

    for batch_index in 0..batch {
        let mut queries = vec![vec![vec![0.0; head_dimension]; head_count]; sequence];
        let mut gates = vec![vec![vec![0.0; head_dimension]; head_count]; sequence];
        let mut keys = vec![vec![vec![0.0; head_dimension]; key_value_head_count]; sequence];
        let mut values = vec![vec![vec![0.0; head_dimension]; key_value_head_count]; sequence];

        for position in 0..sequence {
            let start = (batch_index * sequence + position) * hidden_size;
            let x = &hidden[start..start + hidden_size];
            let query_and_gate = linear(x, &query_weight, 2 * query_dimension, hidden_size);
            let key_projected = linear(x, &key_weight, key_value_dimension, hidden_size);
            let value_projected = linear(x, &value_weight, key_value_dimension, hidden_size);

            for head in 0..head_count {
                match mistake {
                    Mistake::GlobalGateChunk => {
                        let query_start = head * head_dimension;
                        queries[position][head].copy_from_slice(
                            &query_and_gate[query_start..query_start + head_dimension],
                        );
                        let gate_start = query_dimension + head * head_dimension;
                        gates[position][head].copy_from_slice(
                            &query_and_gate[gate_start..gate_start + head_dimension],
                        );
                    }
                    _ => {
                        let head_start = head * 2 * head_dimension;
                        queries[position][head].copy_from_slice(
                            &query_and_gate[head_start..head_start + head_dimension],
                        );
                        gates[position][head].copy_from_slice(
                            &query_and_gate
                                [head_start + head_dimension..head_start + 2 * head_dimension],
                        );
                    }
                }
            }

            for head in 0..key_value_head_count {
                keys[position][head].copy_from_slice(
                    &key_projected[head * head_dimension..(head + 1) * head_dimension],
                );
                values[position][head].copy_from_slice(
                    &value_projected[head * head_dimension..(head + 1) * head_dimension],
                );
            }

            let rope_position = match mistake {
                Mistake::IgnoredRopeTables => position,
                _ => case.first_position + position,
            };
            for head in 0..head_count {
                apply_norm_and_rope(
                    &mut queries[position][head],
                    &query_norm,
                    rope_dimension,
                    base,
                    rope_position,
                    mistake,
                );
            }
            for head in 0..key_value_head_count {
                apply_norm_and_rope(
                    &mut keys[position][head],
                    &key_norm,
                    rope_dimension,
                    base,
                    rope_position,
                    mistake,
                );
            }
        }

        for position in 0..sequence {
            let allowed = match mistake {
                Mistake::NoCausalMask => sequence,
                _ => position + 1,
            };
            let scale = match mistake {
                Mistake::NoScaling => 1.0,
                _ => 1.0 / (head_dimension as f32).sqrt(),
            };
            let mut gated = vec![0.0; query_dimension];

            for head in 0..head_count {
                let key_value_head = match mistake {
                    Mistake::WrongGqaRepeat => head % key_value_head_count,
                    _ => head / group_size,
                };

                let mut scores = vec![0.0; allowed];
                for key_position in 0..allowed {
                    let dot: f32 = (0..head_dimension)
                        .map(|component| {
                            queries[position][head][component]
                                * keys[key_position][key_value_head][component]
                        })
                        .sum();
                    scores[key_position] = dot * scale;
                }
                softmax(&mut scores);

                let mut attended = vec![0.0; head_dimension];
                for (key_position, &weight) in scores.iter().enumerate() {
                    for component in 0..head_dimension {
                        attended[component] +=
                            weight * values[key_position][key_value_head][component];
                    }
                }

                for component in 0..head_dimension {
                    let gate = gates[position][head][component];
                    let activation = match mistake {
                        Mistake::NoGate => 1.0,
                        Mistake::SiluGate => silu(gate),
                        _ => sigmoid(gate),
                    };
                    gated[head * head_dimension + component] = attended[component] * activation;
                }
            }

            let result = linear(&gated, &output_weight, hidden_size, query_dimension);
            let start = (batch_index * sequence + position) * hidden_size;
            output[start..start + hidden_size].copy_from_slice(&result);
        }
    }

    output
}

fn apply_norm_and_rope(
    values: &mut [f32],
    norm_weight: &[f32],
    rope_dimension: usize,
    base: f32,
    position: usize,
    mistake: Mistake,
) {
    match mistake {
        Mistake::NormAfterRope => {
            apply_rope(values, rope_dimension, base, position, false);
            rms_norm(values, norm_weight, EPSILON);
        }
        _ => {
            if mistake != Mistake::NoQueryKeyNorm {
                rms_norm(values, norm_weight, EPSILON);
            }
            match mistake {
                Mistake::NoRope => {}
                Mistake::FullRope => {
                    apply_rope(values, values.len(), base, position, false);
                }
                Mistake::AdjacentRope => {
                    apply_rope(values, rope_dimension, base, position, true);
                }
                _ => {
                    apply_rope(values, rope_dimension, base, position, false);
                }
            }
        }
    }
}

/// Partial RoPE over the first `rotated_dimension` values.
/// `adjacent = false` uses NEOX pairs `(i, i + rotated_dimension/2)`.
fn apply_rope(
    values: &mut [f32],
    rotated_dimension: usize,
    base: f32,
    position: usize,
    adjacent: bool,
) {
    if rotated_dimension == 0 {
        return;
    }
    let half = rotated_dimension / 2;
    for index in 0..half {
        let (left, right) = match adjacent {
            true => (2 * index, 2 * index + 1),
            false => (index, index + half),
        };
        let (sin, cos) = compute_rope_angle(position, index, rotated_dimension, base).sin_cos();
        let x0 = values[left];
        let x1 = values[right];
        values[left] = x0 * cos - x1 * sin;
        values[right] = x0 * sin + x1 * cos;
    }
}

fn rms_norm(values: &mut [f32], weight: &[f32], epsilon: f32) {
    let mean_square = values.iter().map(|value| value * value).sum::<f32>() / values.len() as f32;
    let scale = 1.0 / (mean_square + epsilon).sqrt();
    for (value, &norm_weight) in values.iter_mut().zip(weight) {
        *value = *value * scale * norm_weight;
    }
}

fn linear(input: &[f32], weight: &[f32], output_size: usize, input_size: usize) -> Vec<f32> {
    (0..output_size)
        .map(|output_index| {
            let row = &weight[output_index * input_size..(output_index + 1) * input_size];
            input.iter().zip(row).map(|(x, w)| x * w).sum()
        })
        .collect()
}

/// Numerically stable softmax.
fn softmax(values: &mut [f32]) {
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for value in values.iter_mut() {
        *value = (*value - maximum).exp();
        sum += *value;
    }
    for value in values.iter_mut() {
        *value /= sum;
    }
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

// ===========================================================================
// Helpers that build readable failure messages.
// ===========================================================================

/// Calls the layer with `case`'s RoPE tables and the given inputs.
fn call_layer(
    case: &Case,
    hidden: &Tensor,
    weights: &FullAttentionWeights,
    config: &AttentionConfig,
) -> anyhow::Result<Tensor> {
    compute_full_attention(
        hidden,
        &case.rope_cos,
        &case.rope_sin,
        weights,
        config,
        EPSILON,
    )
}

fn run(step: &str, case: &Case) -> Tensor {
    match call_layer(case, &case.hidden, &case.weights, &case.config) {
        Ok(output) => output,
        Err(error) => panic!(
            "\n[{step}] compute_full_attention returned an error:\n  {error}\n\n{}\n\
             Find the first line where your intermediate shape differs.\n\
             Tip: add `println!(\"{{:?}}\", tensor.shape());` after each line of your function.",
            describe_expected_shapes(case)
        ),
    }
}

fn assert_close(step: &str, case: &Case, output: &Tensor, note: &str) {
    assert_close_with_tolerance(step, case, output, TOLERANCE, note);
}

fn assert_close_with_tolerance(
    step: &str,
    case: &Case,
    output: &Tensor,
    tolerance: f32,
    note: &str,
) {
    let expected = compute_reference(case, Mistake::None);
    assert_values_close(step, case, output, &expected, tolerance, note);
}

fn assert_values_close(
    step: &str,
    case: &Case,
    output: &Tensor,
    expected: &[f32],
    tolerance: f32,
    note: &str,
) {
    let (batch, sequence, hidden_size) = case.hidden.dims3().unwrap();
    let expected_dims = [batch, sequence, hidden_size];
    assert_eq!(
        output.dims(),
        expected_dims,
        "\n[{step}] output shape is {:?}, expected {expected_dims:?}.\n{}",
        output.dims(),
        describe_expected_shapes(case)
    );

    let actual = read_values(output);
    assert_eq!(
        actual.len(),
        expected.len(),
        "\n[{step}] internal test error: output has {} values, expected {}.",
        actual.len(),
        expected.len()
    );

    let (worst_index, worst_difference) = find_largest_difference(&actual, expected);
    if worst_difference <= tolerance {
        return;
    }

    let first_actual = &actual[..sequence * hidden_size];
    let first_expected = &expected[..sequence * hidden_size];
    panic!(
        "\n[{step}] values are wrong. Largest difference is {worst_difference:.6} at flat index \
         {worst_index} (expected {:.6}, got {:.6}).\n\n\
         {note}\n\n\
         Expected (batch 0, rows = positions):\n{}\n\
         Actual   (batch 0):\n{}\n\n\
         {}\n\
         {}",
        expected[worst_index],
        actual[worst_index],
        format_matrix(first_expected, sequence, hidden_size),
        format_matrix(first_actual, sequence, hidden_size),
        describe_expected_shapes(case),
        diagnose(case, output),
    );
}

/// The hand-computed expectations in steps 2 and 3 must agree with the loop
/// reference before either is used to judge the implementation.
fn assert_reference_matches(step: &str, case: &Case, expected: &[f32]) {
    let reference = compute_reference(case, Mistake::None);
    assert_eq!(reference.len(), expected.len());
    let (_, difference) = find_largest_difference(expected, &reference);
    assert!(
        difference <= 1e-5,
        "\n[{step}] internal test error: the loop reference disagrees with the hand-computed \
         values by {difference:.6}. Fix the test oracle before implementing the layer."
    );
}

fn check_batches_independent(case: &Case, output: &Tensor) {
    let (batch, _, _) = case.hidden.dims3().unwrap();
    for batch_index in 0..batch {
        let hidden = case.hidden.narrow(0, batch_index, 1).unwrap();
        let alone = match call_layer(case, &hidden, &case.weights, &case.config) {
            Ok(output) => output,
            Err(error) => panic!(
                "\n[step 7] running batch {batch_index} alone returned an error:\n  {error}\n{}",
                describe_expected_shapes(case)
            ),
        };
        let from_full = output.narrow(0, batch_index, 1).unwrap();
        let difference = find_largest_difference(&read_values(&alone), &read_values(&from_full)).1;
        assert!(
            difference <= TOLERANCE,
            "\n[step 7] batch {batch_index}: running it alone differs from slicing the full \
             output by {difference:.6}.\n\
             The layer must not mix batches. Check every reshape/transpose that touches axis 0."
        );
    }
}

fn describe_expected_shapes(case: &Case) -> String {
    let (batch, sequence, hidden_size) = case.hidden.dims3().unwrap();
    let attention = &case.config;
    let head_dimension = attention.head_dimension;
    let query_dimension = attention.head_count * head_dimension;
    format!(
        "Inputs:\n\
         \x20 hidden:        {:?}  = [batch, sequence, hidden_size]\n\
         \x20 query weight:  {:?}  = [2 * head_count * head_dimension, hidden_size]\n\
         \x20 key weight:    {:?}  = [key_value_head_count * head_dimension, hidden_size]\n\
         \x20 value weight:  {:?}\n\
         \x20 output weight: {:?}  = [hidden_size, head_count * head_dimension]\n\
         \x20 query_norm/key_norm: [head_dimension] = [{head_dimension}]\n\
         \x20 rope_cos/rope_sin: {:?}  = [sequence, rope_dimension / 2], positions {}..{}\n\
         Expected shapes:\n\
         \x20 1. query+gate  -> [{batch}, {sequence}, {}]   (per head: {head_dimension} query then {head_dimension} gate)\n\
         \x20 2. query        -> [{batch}, {}, {sequence}, {head_dimension}]\n\
         \x20 3. key/value    -> [{batch}, {}, {sequence}, {head_dimension}]\n\
         \x20 4. scores       -> [{batch}, {}, {sequence}, {sequence}]   (causal)\n\
         \x20 5. gated output -> [{batch}, {sequence}, {}]\n\
         \x20 6. layer output -> [{batch}, {sequence}, {hidden_size}]\n\
         Scale: 1 / sqrt(head_dimension) = 1 / {:.6}.",
        case.hidden.dims(),
        case.weights.query.dims(),
        case.weights.key.dims(),
        case.weights.value.dims(),
        case.weights.output.dims(),
        case.rope_cos.dims(),
        case.first_position,
        case.first_position + sequence,
        2 * query_dimension,
        attention.head_count,
        attention.key_value_head_count,
        attention.head_count,
        query_dimension,
        (head_dimension as f64).sqrt(),
    )
}

fn diagnose(case: &Case, output: &Tensor) -> String {
    let actual = read_values(output);
    let matches: Vec<Mistake> = Mistake::ALL
        .iter()
        .copied()
        .filter(|&mistake| {
            let candidate = compute_reference(case, mistake);
            candidate.len() == actual.len()
                && find_largest_difference(&actual, &candidate).1 <= TOLERANCE
        })
        .collect();

    match matches.as_slice() {
        [] => "Diagnosis: no single common mistake matches. Print the intermediate shapes and\n\
               compare them with the expected shapes above."
            .to_string(),
        found => {
            let lines: Vec<String> = found
                .iter()
                .map(|mistake| format!("  - {}", mistake.explain()))
                .collect();
            let heading = match found.len() {
                1 => "Diagnosis: your output matches this common mistake:",
                _ => "Diagnosis: your output matches each of these mistakes with these inputs:",
            };
            format!("{heading}\n{}", lines.join("\n"))
        }
    }
}

// ===========================================================================
// Small utilities.
// ===========================================================================

fn create_case(
    batch: usize,
    sequence: usize,
    hidden_size: usize,
    head_count: usize,
    key_value_head_count: usize,
    head_dimension: usize,
    rope_dimension: usize,
    seed: u64,
) -> Case {
    let config = create_config(
        head_count,
        key_value_head_count,
        head_dimension,
        rope_dimension,
    );
    let (rope_cos, rope_sin) = create_rope_tables(0, sequence, &config);
    Case {
        hidden: create_tensor(&[batch, sequence, hidden_size], seed),
        first_position: 0,
        rope_cos,
        rope_sin,
        weights: create_weights(
            hidden_size,
            head_count,
            key_value_head_count,
            head_dimension,
            seed + 1,
        ),
        config,
    }
}

/// Builds the `[sequence, rope_dimension / 2]` cos and sin tables for
/// positions `first_position..first_position + sequence`.
fn create_rope_tables(
    first_position: usize,
    sequence: usize,
    config: &AttentionConfig,
) -> (Tensor, Tensor) {
    let half = config.rope_dimension / 2;
    let angles: Vec<f32> = (0..sequence)
        .flat_map(|row| {
            (0..half).map(move |index| {
                compute_rope_angle(
                    first_position + row,
                    index,
                    config.rope_dimension,
                    config.rope_frequency_base,
                )
            })
        })
        .collect();
    let cos = angles.iter().map(|angle| angle.cos()).collect();
    let sin = angles.iter().map(|angle| angle.sin()).collect();
    (
        Tensor::from_vec(cos, (sequence, half), &Device::Cpu).unwrap(),
        Tensor::from_vec(sin, (sequence, half), &Device::Cpu).unwrap(),
    )
}

/// `position / base^(2 * index / rotated_dimension)`.
fn compute_rope_angle(position: usize, index: usize, rotated_dimension: usize, base: f32) -> f32 {
    let frequency = 1.0 / base.powf(2.0 * index as f32 / rotated_dimension as f32);
    position as f32 * frequency
}

/// Moves the case's sequence to start at `first_position` and rebuilds its tables.
fn set_first_position(case: &mut Case, first_position: usize) {
    let (_, sequence, _) = case.hidden.dims3().unwrap();
    let (rope_cos, rope_sin) = create_rope_tables(first_position, sequence, &case.config);
    case.first_position = first_position;
    case.rope_cos = rope_cos;
    case.rope_sin = rope_sin;
}

fn create_config(
    head_count: usize,
    key_value_head_count: usize,
    head_dimension: usize,
    rope_dimension: usize,
) -> AttentionConfig {
    AttentionConfig {
        head_count,
        key_value_head_count,
        head_dimension,
        rope_dimension,
        rope_frequency_base: 10_000.0,
    }
}

fn create_weights(
    hidden_size: usize,
    head_count: usize,
    key_value_head_count: usize,
    head_dimension: usize,
    seed: u64,
) -> FullAttentionWeights {
    let query_dimension = head_count * head_dimension;
    let key_value_dimension = key_value_head_count * head_dimension;
    FullAttentionWeights {
        query: create_range_tensor(&[2 * query_dimension, hidden_size], seed, -0.4, 0.4),
        key: create_range_tensor(&[key_value_dimension, hidden_size], seed + 1, -0.4, 0.4),
        value: create_range_tensor(&[key_value_dimension, hidden_size], seed + 2, -0.4, 0.4),
        output: create_range_tensor(&[hidden_size, query_dimension], seed + 3, -0.4, 0.4),
        query_norm: create_range_tensor(&[head_dimension], seed + 4, 0.5, 1.5),
        key_norm: create_range_tensor(&[head_dimension], seed + 5, 0.5, 1.5),
    }
}

/// Sets every gate half of the query projection to zero, leaving the query
/// half random. Used by steps that want gate = sigmoid(0) = 0.5.
fn zero_gate(weights: &mut FullAttentionWeights, head_count: usize, head_dimension: usize) {
    let mut values = read_values(&weights.query);
    let per_head = 2 * head_dimension;
    for head in 0..head_count {
        let start = head * per_head + head_dimension;
        for value in &mut values[start..start + head_dimension] {
            *value = 0.0;
        }
    }
    let shape = weights.query.shape().clone();
    weights.query = Tensor::from_vec(values, shape, &Device::Cpu).unwrap();
}

/// Deterministic pseudo-random values in [-1, 1], so failures are reproducible.
fn create_tensor(shape: &[usize], seed: u64) -> Tensor {
    let count: usize = shape.iter().product();
    Tensor::from_vec(lcg_values(count, seed), shape, &Device::Cpu).unwrap()
}

fn create_range_tensor(shape: &[usize], seed: u64, low: f32, high: f32) -> Tensor {
    let count: usize = shape.iter().product();
    let values = lcg_values(count, seed)
        .into_iter()
        .map(|value| low + (value + 1.0) * 0.5 * (high - low))
        .collect();
    Tensor::from_vec(values, shape, &Device::Cpu).unwrap()
}

fn lcg_values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn create_identity(size: usize) -> Tensor {
    let values: Vec<f32> = (0..size * size)
        .map(|index| match index / size == index % size {
            true => 1.0,
            false => 0.0,
        })
        .collect();
    Tensor::from_vec(values, (size, size), &Device::Cpu).unwrap()
}

fn read_values(tensor: &Tensor) -> Vec<f32> {
    tensor
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

fn find_largest_difference(actual: &[f32], expected: &[f32]) -> (usize, f32) {
    actual
        .iter()
        .zip(expected)
        .map(
            |(actual, expected)| match (actual.is_finite(), expected.is_finite()) {
                (true, true) => (actual - expected).abs(),
                _ => f32::INFINITY,
            },
        )
        .enumerate()
        .fold((0, 0.0), |(best_index, best), (index, difference)| {
            match difference > best {
                true => (index, difference),
                false => (best_index, best),
            }
        })
}

/// Formats the first `rows x columns` values as a matrix.
fn format_matrix(values: &[f32], rows: usize, columns: usize) -> String {
    (0..rows)
        .map(|row| {
            let cells: Vec<String> = values[row * columns..(row + 1) * columns]
                .iter()
                .map(|value| format!("{value:>10.4}"))
                .collect();
            format!("    [{}]\n", cells.join(","))
        })
        .collect()
}
