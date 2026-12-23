//! Step-by-step tests for `compute_rope_tables` (RoPE cos/sin tables).
//!
//!     cargo test --test rope_tables -- --test-threads=1        # all steps, in order
//!     cargo test --test rope_tables step_3                    # one step
//!
//! What the function builds, for row `t` and column `i`:
//!
//!     position  = first_position + t
//!     frequency = 1 / base^(2i / rope_dimension)      i in 0..rope_dimension/2
//!     angle     = position * frequency
//!     cos[t][i] = cos(angle),  sin[t][i] = sin(angle)
//!
//! Both tables are `[sequence, rope_dimension / 2]`, the layout
//! `candle_nn::rotary_emb::rope` expects. Column `i` rotates the NEOX pair
//! `(i, i + rope_dimension / 2)`.
//!
//! Every expected value comes from `compute_reference`, plain f64 loops with no
//! candle. The first steps also use hand-computed expectations, so the
//! reference itself is checked.
//!
//! Candle hints:
//! - `Tensor::arange(start, end, &device)` builds a 1-D range; convert with
//!   `.to_dtype(DType::F32)`.
//! - An outer product of `[sequence]` and `[half]` is
//!   `positions.reshape((sequence, 1))?.matmul(&frequencies.reshape((1, half))?)`,
//!   or a `broadcast_mul` of the same two reshapes.
//! - `.cos()` and `.sin()` work element-wise on a tensor.
//! - You can also build a `Vec<f32>` with loops and call `Tensor::from_vec`.

use candle_core::{DType, Device, Tensor};
use teeny_qwen::qwen35::AttentionConfig;
use teeny_qwen::qwen35::rope::{RopeTables, compute_rope_tables};

/// f32 angles near position 4096 carry about 5e-4 of rounding error.
const TOLERANCE: f32 = 1e-3;
/// Small positions leave almost no rounding error.
const TIGHT_TOLERANCE: f32 = 1e-5;

// ---------------------------------------------------------------------------
// Step 1: shapes and dtype.
// ---------------------------------------------------------------------------

/// Each table is `[sequence, rope_dimension / 2]`, not `[sequence, rope_dimension]`
/// and not `[sequence, head_dimension]`.
#[test]
fn step_1_tables_have_expected_shape() {
    let config = create_config(16, 8);
    let tables = run("step 1", 0, 5, &config);

    for (name, table) in [("cos", &tables.cos), ("sin", &tables.sin)] {
        assert_eq!(
            table.dims(),
            [5, 4],
            "\n[step 1] {name} table shape is {:?}, expected [sequence, rope_dimension / 2] = \
             [5, 4].\n  head_dimension is 16 and rope_dimension is 8. Only rope_dimension \
             counts,\n  and each column covers a pair of dims, so there are 8 / 2 = 4 columns.",
            table.dims()
        );
        assert_eq!(
            table.dtype(),
            DType::F32,
            "\n[step 1] {name} table dtype is {:?}, expected F32.",
            table.dtype()
        );
    }
}

// ---------------------------------------------------------------------------
// Step 2: position 0 does not rotate.
// ---------------------------------------------------------------------------

/// At position 0 every angle is 0, so cos is 1 and sin is 0.
#[test]
fn step_2_position_zero_is_identity() {
    let config = create_config(8, 8);
    let expected_cos = vec![1.0; 4];
    let expected_sin = vec![0.0; 4];
    assert_reference_matches("step 2", 0, 1, &config, &expected_cos, &expected_sin);

    let tables = run("step 2", 0, 1, &config);
    assert_tables_close(
        "step 2",
        &tables,
        0,
        1,
        &config,
        &expected_cos,
        &expected_sin,
        TIGHT_TOLERANCE,
        "  At position 0 the angle is 0 * frequency = 0 for every column.\n\
         \x20 So cos must be all 1 and sin must be all 0.",
    );
}

// ---------------------------------------------------------------------------
// Step 3: column 0 spins once per position.
// ---------------------------------------------------------------------------

/// With `rope_dimension = 2` there is one column, and its frequency is
/// `1 / base^0 = 1`, so the angle equals the position.
#[test]
fn step_3_first_column_angle_is_position() {
    let config = create_config(2, 2);
    let expected_cos = vec![1.0, 0.540_302_3, -0.416_146_8, -0.989_992_5];
    let expected_sin = vec![0.0, 0.841_470_96, 0.909_297_4, 0.141_120_01];
    assert_reference_matches("step 3", 0, 4, &config, &expected_cos, &expected_sin);

    let tables = run("step 3", 0, 4, &config);
    assert_tables_close(
        "step 3",
        &tables,
        0,
        4,
        &config,
        &expected_cos,
        &expected_sin,
        TIGHT_TOLERANCE,
        "  rope_dimension is 2, so there is one column with frequency 1 / base^0 = 1.\n\
         \x20 Row t must hold cos(t) and sin(t), with the angle in radians.",
    );
}

// ---------------------------------------------------------------------------
// Step 4: frequencies shrink along the columns.
// ---------------------------------------------------------------------------

/// `base = 100` and `rope_dimension = 4` give frequencies `[1, 1/10]`.
/// `head_dimension = 16` is deliberately different: the exponent uses
/// `rope_dimension`, not `head_dimension`.
#[test]
fn step_4_frequencies_use_rope_dimension() {
    let mut config = create_config(16, 4);
    config.rope_frequency_base = 100.0;

    // Hand-computed: frequency_0 = 1 / 100^(0/4) = 1, frequency_1 = 1 / 100^(2/4) = 0.1.
    let angles = [[0.0_f32, 0.0], [1.0, 0.1], [2.0, 0.2]];
    let expected_cos: Vec<f32> = angles.iter().flatten().map(|angle| angle.cos()).collect();
    let expected_sin: Vec<f32> = angles.iter().flatten().map(|angle| angle.sin()).collect();
    assert_reference_matches("step 4", 0, 3, &config, &expected_cos, &expected_sin);

    let tables = run("step 4", 0, 3, &config);
    assert_tables_close(
        "step 4",
        &tables,
        0,
        3,
        &config,
        &expected_cos,
        &expected_sin,
        TIGHT_TOLERANCE,
        "  frequency_i = 1 / base^(2i / rope_dimension), here base = 100, rope_dimension = 4.\n\
         \x20 So the frequencies are [1, 0.1] and row t has angles [t, 0.1 * t].\n\
         \x20 Divide by rope_dimension (4), not head_dimension (16).",
    );
}

// ---------------------------------------------------------------------------
// Step 5: the sequence can start at any position.
// ---------------------------------------------------------------------------

/// Starting at position 5 gives the same rows as rows 5.. of a table that
/// starts at 0. This is what lets a later token reuse the same function.
#[test]
fn step_5_first_position_offsets_rows() {
    let config = create_config(16, 8);

    let tables = run("step 5", 5, 3, &config);
    assert_close(
        "step 5",
        &tables,
        5,
        3,
        &config,
        TIGHT_TOLERANCE,
        "  first_position is 5, so row t is for position 5 + t, not t.",
    );

    let longer = run("step 5", 0, 8, &config);
    for (name, short, long) in [
        ("cos", &tables.cos, &longer.cos),
        ("sin", &tables.sin, &longer.sin),
    ] {
        let tail = read_values(&long.narrow(0, 5, 3).unwrap());
        let (_, difference) = find_largest_difference(&read_values(short), &tail);
        assert!(
            difference <= TIGHT_TOLERANCE,
            "\n[step 5] {name}: tables from (first_position 5, sequence 3) differ from rows \
             5..8 of (first_position 0, sequence 8) by {difference:.6}."
        );
    }
}

// ---------------------------------------------------------------------------
// Step 6: real Qwen3.5 sizes.
// ---------------------------------------------------------------------------

/// Qwen3.5 uses `head_dimension = 256`, `rope_dimension = 64`, `base = 1e7`.
/// Large positions make f32 rounding visible, so the tolerance is looser.
#[test]
fn step_6_matches_reference_at_qwen_sizes() {
    let mut config = create_config(256, 64);
    config.rope_frequency_base = 10_000_000.0;

    let tables = run("step 6", 4080, 16, &config);
    assert_close(
        "step 6",
        &tables,
        4080,
        16,
        &config,
        TOLERANCE,
        "  Qwen3.5 sizes: rope_dimension 64, base 1e7, positions 4080..4096.\n\
         \x20 If only the late columns are wrong, check the exponent 2i / rope_dimension.\n\
         \x20 If everything is slightly off, compute the frequencies in f32 or f64, not f16.",
    );
}

// ---------------------------------------------------------------------------
// Step 7: rope_dimension 0 means no rotation.
// ---------------------------------------------------------------------------

/// `rope_dimension = 0` is valid and gives empty `[sequence, 0]` tables.
#[test]
fn step_7_zero_rope_dimension_gives_empty_tables() {
    let config = create_config(8, 0);
    let tables = run("step 7", 0, 3, &config);
    assert_eq!(
        (tables.cos.dims(), tables.sin.dims()),
        ([3, 0].as_slice(), [3, 0].as_slice()),
        "\n[step 7] rope_dimension is 0, so both tables must be [sequence, 0] = [3, 0].\n\
         \x20 Make sure you do not divide by rope_dimension when it is 0."
    );
}

// ---------------------------------------------------------------------------
// Step 8: the tables plug into candle's rope.
// ---------------------------------------------------------------------------

/// Rotating a tensor with `candle_nn::rotary_emb::rope` and your tables must
/// match a plain-loop NEOX rotation. This is how the attention layer uses them.
#[test]
fn step_8_tables_work_with_candle_rope() {
    let sequence = 4;
    let rope_dimension = 8;
    let config = create_config(rope_dimension, rope_dimension);
    let tables = run("step 8", 2, sequence, &config);

    // [batch, heads, sequence, rope_dimension], what candle's rope expects.
    let input_values = lcg_values(2 * sequence * rope_dimension, 801);
    let input = Tensor::from_vec(
        input_values.clone(),
        (1, 2, sequence, rope_dimension),
        &Device::Cpu,
    )
    .unwrap();
    let rotated = match candle_nn::rotary_emb::rope(&input, &tables.cos, &tables.sin) {
        Ok(rotated) => rotated,
        Err(error) => panic!(
            "\n[step 8] candle_nn::rotary_emb::rope rejected your tables:\n  {error}\n\
             \x20 It needs cos/sin of shape [sequence, rope_dimension / 2] = [{sequence}, {}],\n\
             \x20 contiguous, with the same dtype as the input (F32).",
            rope_dimension / 2
        ),
    };

    let (cos, sin) = compute_reference(2, sequence, &config, Mistake::None);
    let half = rope_dimension / 2;
    let mut expected = input_values;
    // Rows are ordered [head][position], so the position is the row index modulo sequence.
    for (row_index, row) in expected.chunks_mut(rope_dimension).enumerate() {
        let position = row_index % sequence;
        for index in 0..half {
            let cos_value = cos[position * half + index];
            let sin_value = sin[position * half + index];
            let x0 = row[index];
            let x1 = row[index + half];
            row[index] = x0 * cos_value - x1 * sin_value;
            row[index + half] = x0 * sin_value + x1 * cos_value;
        }
    }

    let (worst_index, difference) = find_largest_difference(&read_values(&rotated), &expected);
    assert!(
        difference <= TIGHT_TOLERANCE,
        "\n[step 8] rotating with candle's rope and your tables differs from the loop rotation \
         by {difference:.6} at flat index {worst_index}.\n\
         \x20 Steps 1-7 passing means the tables are right, so check that cos and sin are not \
         swapped\n\x20 and that column i belongs to the pair (i, i + rope_dimension / 2)."
    );
}

// ---------------------------------------------------------------------------
// Step 9: reject bad configs instead of panicking.
// ---------------------------------------------------------------------------

#[test]
fn step_9_rejects_bad_rope_dimension() {
    let device = Device::Cpu;

    let odd = create_config(8, 3);
    assert!(
        compute_rope_tables(0, 3, &odd, &device).is_err(),
        "\n[step 9] rope_dimension 3 is odd, so the dims cannot be paired. Return an error."
    );

    let too_large = create_config(8, 16);
    assert!(
        compute_rope_tables(0, 3, &too_large, &device).is_err(),
        "\n[step 9] rope_dimension 16 is larger than head_dimension 8. Return an error."
    );
}

// ===========================================================================
// Reference implementation: plain f64 loops, no candle.
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mistake {
    None,
    MissingInverse,
    HeadDimensionExponent,
    MissingFactorTwo,
    IgnoredFirstPosition,
    SwappedCosSin,
}

impl Mistake {
    const ALL: [Mistake; 5] = [
        Mistake::MissingInverse,
        Mistake::HeadDimensionExponent,
        Mistake::MissingFactorTwo,
        Mistake::IgnoredFirstPosition,
        Mistake::SwappedCosSin,
    ];

    fn explain(self) -> &'static str {
        match self {
            Mistake::None => "no mistake",
            Mistake::MissingInverse => {
                "You used frequency = base^(2i / rope_dimension). It is the inverse: \
                 1 / base^(2i / rope_dimension), so frequencies shrink along the columns."
            }
            Mistake::HeadDimensionExponent => {
                "You divided by head_dimension in the exponent. Partial RoPE uses \
                 2i / rope_dimension."
            }
            Mistake::MissingFactorTwo => {
                "You used the exponent i / rope_dimension. It is 2i / rope_dimension, because \
                 each column covers a pair of dims."
            }
            Mistake::IgnoredFirstPosition => {
                "You used positions 0..sequence. Row t is for position first_position + t."
            }
            Mistake::SwappedCosSin => "You swapped the cos and sin tables.",
        }
    }
}

/// `compute_reference(.., Mistake::None)` is the definition of the tables.
/// The other variants reproduce common mistakes so failures can name the bug.
/// Returns flat `(cos, sin)`, each `[sequence * rope_dimension / 2]`.
fn compute_reference(
    first_position: usize,
    sequence: usize,
    config: &AttentionConfig,
    mistake: Mistake,
) -> (Vec<f32>, Vec<f32>) {
    let half = config.rope_dimension / 2;
    let base = config.rope_frequency_base as f64;
    let denominator = match mistake {
        Mistake::HeadDimensionExponent => config.head_dimension,
        _ => config.rope_dimension,
    } as f64;
    let start = match mistake {
        Mistake::IgnoredFirstPosition => 0,
        _ => first_position,
    };

    let mut cos = Vec::with_capacity(sequence * half);
    let mut sin = Vec::with_capacity(sequence * half);
    for row in 0..sequence {
        let position = (start + row) as f64;
        for index in 0..half {
            let exponent = match mistake {
                Mistake::MissingFactorTwo => index as f64 / denominator,
                _ => 2.0 * index as f64 / denominator,
            };
            let frequency = match mistake {
                Mistake::MissingInverse => base.powf(exponent),
                _ => 1.0 / base.powf(exponent),
            };
            let angle = position * frequency;
            cos.push(angle.cos() as f32);
            sin.push(angle.sin() as f32);
        }
    }

    match mistake {
        Mistake::SwappedCosSin => (sin, cos),
        _ => (cos, sin),
    }
}

// ===========================================================================
// Helpers that build readable failure messages.
// ===========================================================================

fn run(step: &str, first_position: usize, sequence: usize, config: &AttentionConfig) -> RopeTables {
    match compute_rope_tables(first_position, sequence, config, &Device::Cpu) {
        Ok(tables) => tables,
        Err(error) => panic!(
            "\n[{step}] compute_rope_tables returned an error:\n  {error}\n\n\
             Inputs: first_position {first_position}, sequence {sequence}, rope_dimension {}, \
             head_dimension {}, base {}.\n\
             Expected: cos and sin of shape [{sequence}, {}].",
            config.rope_dimension,
            config.head_dimension,
            config.rope_frequency_base,
            config.rope_dimension / 2
        ),
    }
}

fn assert_close(
    step: &str,
    tables: &RopeTables,
    first_position: usize,
    sequence: usize,
    config: &AttentionConfig,
    tolerance: f32,
    note: &str,
) {
    let (cos, sin) = compute_reference(first_position, sequence, config, Mistake::None);
    assert_tables_close(
        step,
        tables,
        first_position,
        sequence,
        config,
        &cos,
        &sin,
        tolerance,
        note,
    );
}

#[allow(clippy::too_many_arguments)]
fn assert_tables_close(
    step: &str,
    tables: &RopeTables,
    first_position: usize,
    sequence: usize,
    config: &AttentionConfig,
    expected_cos: &[f32],
    expected_sin: &[f32],
    tolerance: f32,
    note: &str,
) {
    let half = config.rope_dimension / 2;
    for (name, table) in [("cos", &tables.cos), ("sin", &tables.sin)] {
        assert_eq!(
            table.dims(),
            [sequence, half],
            "\n[{step}] {name} table shape is {:?}, expected [sequence, rope_dimension / 2] = \
             [{sequence}, {half}].",
            table.dims()
        );
    }

    let actual_cos = read_values(&tables.cos);
    let actual_sin = read_values(&tables.sin);
    let (cos_index, cos_difference) = find_largest_difference(&actual_cos, expected_cos);
    let (sin_index, sin_difference) = find_largest_difference(&actual_sin, expected_sin);
    if cos_difference <= tolerance && sin_difference <= tolerance {
        return;
    }

    let (name, index, difference, expected, actual) = match cos_difference >= sin_difference {
        true => ("cos", cos_index, cos_difference, expected_cos, &actual_cos),
        false => ("sin", sin_index, sin_difference, expected_sin, &actual_sin),
    };
    panic!(
        "\n[{step}] {name} values are wrong. Largest difference is {difference:.6} at row {}, \
         column {} (position {}; expected {:.6}, got {:.6}).\n\n\
         {note}\n\n\
         Expected {name} (rows = positions, columns = pairs):\n{}\n\
         Actual {name}:\n{}\n\
         {}",
        index / half,
        index % half,
        first_position + index / half,
        expected[index],
        actual[index],
        format_matrix(expected, sequence, half),
        format_matrix(actual, sequence, half),
        diagnose(first_position, sequence, config, &actual_cos, &actual_sin),
    );
}

/// The hand-computed expectations must agree with the loop reference before
/// either is used to judge the implementation.
fn assert_reference_matches(
    step: &str,
    first_position: usize,
    sequence: usize,
    config: &AttentionConfig,
    expected_cos: &[f32],
    expected_sin: &[f32],
) {
    let (cos, sin) = compute_reference(first_position, sequence, config, Mistake::None);
    let difference = find_largest_difference(expected_cos, &cos)
        .1
        .max(find_largest_difference(expected_sin, &sin).1);
    assert!(
        difference <= 1e-6,
        "\n[{step}] internal test error: the loop reference disagrees with the hand-computed \
         values by {difference:.7}. Fix the test oracle before implementing the tables."
    );
}

fn diagnose(
    first_position: usize,
    sequence: usize,
    config: &AttentionConfig,
    actual_cos: &[f32],
    actual_sin: &[f32],
) -> String {
    let (correct_cos, correct_sin) =
        compute_reference(first_position, sequence, config, Mistake::None);
    let matches: Vec<Mistake> = Mistake::ALL
        .iter()
        .copied()
        .filter(|&mistake| {
            let (cos, sin) = compute_reference(first_position, sequence, config, mistake);
            let differs_from_correct = find_largest_difference(&cos, &correct_cos).1
                > TIGHT_TOLERANCE
                || find_largest_difference(&sin, &correct_sin).1 > TIGHT_TOLERANCE;
            differs_from_correct
                && find_largest_difference(actual_cos, &cos).1 <= TOLERANCE
                && find_largest_difference(actual_sin, &sin).1 <= TOLERANCE
        })
        .collect();

    match matches.as_slice() {
        [] => "Diagnosis: no single common mistake matches. Print your positions and\n\
               frequencies before taking cos/sin and compare them with the formula at the top."
            .to_string(),
        found => {
            let lines: Vec<String> = found
                .iter()
                .map(|mistake| format!("  - {}", mistake.explain()))
                .collect();
            let heading = match found.len() {
                1 => "Diagnosis: your tables match this common mistake:",
                _ => "Diagnosis: your tables match each of these mistakes with these inputs:",
            };
            format!("{heading}\n{}", lines.join("\n"))
        }
    }
}

// ===========================================================================
// Small utilities.
// ===========================================================================

/// Only `head_dimension`, `rope_dimension` and `rope_frequency_base` matter here.
fn create_config(head_dimension: usize, rope_dimension: usize) -> AttentionConfig {
    AttentionConfig {
        head_count: 1,
        key_value_head_count: 1,
        head_dimension,
        rope_dimension,
        rope_frequency_base: 10_000.0,
    }
}

/// Deterministic pseudo-random values in [-1, 1], so failures are reproducible.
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
    match actual.len() == expected.len() {
        true => {}
        false => return (0, f32::INFINITY),
    }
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
                .map(|value| format!("{value:>10.6}"))
                .collect();
            format!("    [{}]\n", cells.join(","))
        })
        .collect()
}
