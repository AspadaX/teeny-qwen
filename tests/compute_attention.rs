//! Step-by-step tests for `compute_attention` (scaled dot-product attention).
//!
//! Fix the steps in order. Each failure says what went wrong, which shapes were
//! expected, and which common mistake your output matches.
//!
//!     cargo test --test compute_attention -- --test-threads=1        # all steps, in order
//!     cargo test --test compute_attention step_2                    # one step
//!
//! The math, for one batch and one head:
//!
//!     scores  = Q · Kᵀ / sqrt(head_dimension)   [query_length, key_length]
//!     weights = softmax(scores) over key axis    [query_length, key_length]  each row sums to 1
//!     output  = weights · V                      [query_length, value_dimension]
//!
//! Input layout is `[batch, heads, sequence_length, dimension]`.
//! Every value is checked against `compute_reference`, which uses plain loops
//! and no candle. Read it as the definition of attention.

use candle_core::{DType, Device, Tensor};
use teeny_qwen::qwen35::gated_delta_net::compute_attention;

const TOLERANCE: f32 = 1e-4;

// ---------------------------------------------------------------------------
// Step 1: get the shapes right.
// ---------------------------------------------------------------------------

/// Every dimension has a different size, so a wrong axis shows up right away.
#[test]
fn step_1_output_has_expected_shape() {
    let query = create_tensor(&[1, 2, 3, 8], 1);
    let key = create_tensor(&[1, 2, 5, 8], 2);
    let value = create_tensor(&[1, 2, 5, 6], 3);

    let output = run_attention("step 1", &query, &key, &value);

    assert_eq!(
        output.dims(),
        &[1, 2, 3, 6],
        "\n[step 1] output shape is wrong.\n{}",
        describe_expected_shapes(&query, &key, &value)
    );
}

// ---------------------------------------------------------------------------
// Step 2: a tiny example you can check on paper.
// ---------------------------------------------------------------------------

/// The shapes are square (2x2) here, so `Q · K` without the transpose does NOT
/// error. It silently gives the wrong numbers. This test catches that.
#[test]
fn step_2_matches_hand_computed_example() {
    let device = Device::Cpu;
    let query = Tensor::from_vec(vec![1f32, 0.0], (1, 1, 1, 2), &device).unwrap();
    let key = Tensor::from_vec(vec![1f32, 1.0, 0.0, 0.0], (1, 1, 2, 2), &device).unwrap();
    let value = Tensor::from_vec(vec![10f32, 0.0, 0.0, 10.0], (1, 1, 2, 2), &device).unwrap();

    let walkthrough = "\
  query = [[1, 0]]                    (1 query, head_dimension = 2)
  key   = [[1, 1],                    key 0
           [0, 0]]                    key 1
  value = [[10,  0],                  value 0
           [ 0, 10]]                  value 1

  1. scores = query · keyᵀ = [1*1 + 0*1,  1*0 + 0*0] = [1, 0]
     (without the transpose you get [1, 1], and every key looks equally relevant)
  2. scale by sqrt(head_dimension) = sqrt(2) = 1.4142 (NOT the integer sqrt, which is 1)
     scaled = [0.7071, 0]
  3. softmax: e^0.7071 = 2.0281, e^0 = 1, sum = 3.0281
     weights = [0.6698, 0.3302]
  4. output = 0.6698 * [10, 0] + 0.3302 * [0, 10] = [6.698, 3.302]";

    let output = run_attention("step 2", &query, &key, &value);
    assert_close("step 2", &output, &query, &key, &value, walkthrough);
}

// ---------------------------------------------------------------------------
// Step 3: softmax runs over the right axis.
// ---------------------------------------------------------------------------

/// Trick: when `value` is the identity matrix, `output = weights · I = weights`.
/// So the output shows you the attention weights directly.
#[test]
fn step_3_attention_weights_are_a_probability_distribution() {
    let query_length = 3;
    let key_length = 4;
    let query = create_tensor(&[1, 1, query_length, 8], 11);
    let key = create_tensor(&[1, 1, key_length, 8], 12);
    let value = create_identity(key_length).reshape((1, 1, key_length, key_length)).unwrap();

    let weights = run_attention("step 3", &query, &key, &value);
    assert_eq!(
        weights.dims(),
        &[1, 1, query_length, key_length],
        "\n[step 3] shape is wrong. Go back to step 1."
    );
    let flat = read_values(&weights);

    for row in 0..query_length {
        let row_values = &flat[row * key_length..(row + 1) * key_length];
        let row_sum: f32 = row_values.iter().sum();
        let has_negative = row_values.iter().any(|&weight| weight < 0.0);
        match ((row_sum - 1.0).abs() < TOLERANCE, has_negative) {
            (true, false) => {}
            _ => panic!(
                "\n[step 3] attention weights for query {row} are not a probability distribution.\n\
                 Each query's weights must be >= 0 and sum to 1 over the KEYS.\n\
                 Row {row} sums to {row_sum:.6}, negatives present: {has_negative}\n\n\
                 Weights you produced (rows = queries, columns = keys):\n{}\n\
                 Hints:\n\
                 - Run softmax over the LAST axis (key_length), not over the query axis.\n\
                 - Did you skip softmax, or apply it to the output instead of the scores?\n\
                 {}",
                format_matrix(&flat, query_length, key_length),
                diagnose(&weights, &query, &key, &value)
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Step 4: the scale factor is exactly 1 / sqrt(head_dimension).
// ---------------------------------------------------------------------------

/// head_dimension = 8: sqrt(8) = 2.828, but integer sqrt(8) = 2.
/// The inputs are scaled up so a wrong scale clearly changes the result.
#[test]
fn step_4_scale_uses_exact_square_root() {
    let query = (create_tensor(&[1, 1, 3, 8], 21) * 3.0).unwrap();
    let key = (create_tensor(&[1, 1, 4, 8], 22) * 3.0).unwrap();
    let value = create_tensor(&[1, 1, 4, 5], 23);

    let note = "  head_dimension = 8, so scores must be divided by sqrt(8) = 2.828427.\n\
                \x20 Use floating point: `(head_dimension as f64).sqrt()`. Integer sqrt gives 2.";
    let output = run_attention("step 4", &query, &key, &value);
    assert_close("step 4", &output, &query, &key, &value, note);
}

// ---------------------------------------------------------------------------
// Step 5: random inputs with several batches and heads.
// ---------------------------------------------------------------------------

#[test]
fn step_5_matches_reference_on_random_inputs() {
    let query = create_tensor(&[2, 3, 4, 16], 31);
    let key = create_tensor(&[2, 3, 6, 16], 32);
    let value = create_tensor(&[2, 3, 6, 5], 33);

    let output = run_attention("step 5", &query, &key, &value);
    assert_close("step 5", &output, &query, &key, &value, "");
}

// ---------------------------------------------------------------------------
// Step 6: build intuition. A zero query pays equal attention to every key.
// ---------------------------------------------------------------------------

/// If the query is all zeros, every score is 0 and softmax gives equal weights
/// (1 / key_length). The output is then the average of the value rows.
#[test]
fn step_6_zero_query_averages_values() {
    let key_length = 4;
    let value_dimension = 3;
    let query = Tensor::zeros((1, 1, 2, 8), DType::F32, &Device::Cpu).unwrap();
    let key = create_tensor(&[1, 1, key_length, 8], 41);
    let value = create_tensor(&[1, 1, key_length, value_dimension], 42);

    let note = format!(
        "  query is all zeros, so every score is 0 and every weight is 1/{key_length}.\n\
         \x20 Each output row should equal the average of the value rows:\n\
         \x20 value =\n{}",
        format_matrix(&read_values(&value), key_length, value_dimension)
    );
    let output = run_attention("step 6", &query, &key, &value);
    assert_close("step 6", &output, &query, &key, &value, &note);
}

// ---------------------------------------------------------------------------
// Step 7: batches and heads must not mix.
// ---------------------------------------------------------------------------

/// Runs attention on the full tensor, then on each (batch, head) slice alone.
/// The results must match. If they don't, a reshape or transpose mixed heads.
#[test]
fn step_7_heads_and_batches_are_independent() {
    let query = create_tensor(&[2, 3, 4, 8], 51);
    let key = create_tensor(&[2, 3, 5, 8], 52);
    let value = create_tensor(&[2, 3, 5, 6], 53);

    let output = run_attention("step 7", &query, &key, &value);
    for batch in 0..2 {
        for head in 0..3 {
            check_slice_matches(&output, &query, &key, &value, batch, head);
        }
    }
}

// ---------------------------------------------------------------------------
// Step 8: numerical stability with large scores.
// ---------------------------------------------------------------------------

/// Scores near 1000 make a naive `exp(x) / sum(exp(x))` overflow to inf, and
/// the result becomes NaN. A stable softmax subtracts the row max first:
/// `exp(x - max) / sum(exp(x - max))`. `candle_nn::ops::softmax` already does this.
#[test]
fn step_8_large_scores_do_not_overflow() {
    let query = (create_tensor(&[1, 1, 3, 8], 61) * 40.0).unwrap();
    let key = (create_tensor(&[1, 1, 4, 8], 62) * 40.0).unwrap();
    let value = create_tensor(&[1, 1, 4, 5], 63);

    let output = run_attention("step 8", &query, &key, &value);
    let values = read_values(&output);
    let bad_count = values.iter().filter(|value| !value.is_finite()).count();
    assert_eq!(
        bad_count,
        0,
        "\n[step 8] output has {bad_count} NaN/inf values: {values:?}\n\
         Your softmax probably overflowed. Subtract the row max before exp,\n\
         or use `candle_nn::ops::softmax` / `softmax_last_dim`."
    );
    assert_close("step 8", &output, &query, &key, &value, "");
}

// ===========================================================================
// Reference implementation: plain loops, no candle. This is the definition.
// ===========================================================================

/// Common mistakes. The reference can reproduce each one, so a failing test
/// can tell you which mistake your output matches.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mistake {
    None,
    KeyNotTransposed,
    IntegerSquareRoot,
    NoScaling,
    MultipliedInsteadOfDivided,
    ScaledByKeyLength,
    SoftmaxOverQueryAxis,
    NoSoftmax,
}

impl Mistake {
    const ALL: [Mistake; 7] = [
        Mistake::KeyNotTransposed,
        Mistake::IntegerSquareRoot,
        Mistake::NoScaling,
        Mistake::MultipliedInsteadOfDivided,
        Mistake::ScaledByKeyLength,
        Mistake::SoftmaxOverQueryAxis,
        Mistake::NoSoftmax,
    ];

    fn explain(self) -> &'static str {
        match self {
            Mistake::None => "no mistake",
            Mistake::KeyNotTransposed => {
                "You multiplied Q · K, not Q · Kᵀ. Each query must be dotted with each KEY ROW, \
                 so transpose the last two axes of key first: `key.t()?` \
                 (same as `key.transpose(D::Minus2, D::Minus1)?`)."
            }
            Mistake::IntegerSquareRoot => {
                "You divided by the INTEGER square root of head_dimension (`isqrt`). \
                 Use `(head_dimension as f64).sqrt()`."
            }
            Mistake::NoScaling => "You forgot to divide the scores by sqrt(head_dimension).",
            Mistake::MultipliedInsteadOfDivided => {
                "You MULTIPLIED the scores by sqrt(head_dimension). Divide instead."
            }
            Mistake::ScaledByKeyLength => {
                "You divided by sqrt(key_length), the number of keys. Use sqrt(head_dimension), \
                 the size of the LAST axis of key."
            }
            Mistake::SoftmaxOverQueryAxis => {
                "Your softmax ran over the query axis (dim -2). It must run over the key axis \
                 (the last dim, -1), so each query's weights sum to 1."
            }
            Mistake::NoSoftmax => "You skipped softmax: the raw scaled scores multiply V.",
        }
    }
}

/// Computes attention with plain loops, optionally reproducing a `mistake`.
/// Returns `None` if the mistake can't happen with these shapes (it would have errored).
fn compute_reference(query: &Tensor, key: &Tensor, value: &Tensor, mistake: Mistake) -> Option<Vec<f32>> {
    let (batch, heads, query_length, head_dimension) = query.dims4().unwrap();
    let (_, _, key_length, _) = key.dims4().unwrap();
    let (_, _, _, value_dimension) = value.dims4().unwrap();
    match (mistake, head_dimension == key_length) {
        (Mistake::KeyNotTransposed, false) => return None,
        _ => {}
    }

    let query_values = read_values(query);
    let key_values = read_values(key);
    let value_values = read_values(value);
    let mut output = Vec::with_capacity(batch * heads * query_length * value_dimension);

    for slice in 0..batch * heads {
        let query_slice = &query_values[slice * query_length * head_dimension..][..query_length * head_dimension];
        let key_slice = &key_values[slice * key_length * head_dimension..][..key_length * head_dimension];
        let value_slice = &value_values[slice * key_length * value_dimension..][..key_length * value_dimension];

        let mut scores = compute_scores(query_slice, key_slice, query_length, key_length, head_dimension, mistake);
        apply_softmax(&mut scores, query_length, key_length, mistake);
        output.extend(multiply_weights_by_values(&scores, value_slice, query_length, key_length, value_dimension));
    }
    Some(output)
}

/// `scores[i][j] = dot(query_i, key_j) / sqrt(head_dimension)`, shape `[query_length, key_length]`.
fn compute_scores(
    query: &[f32],
    key: &[f32],
    query_length: usize,
    key_length: usize,
    head_dimension: usize,
    mistake: Mistake,
) -> Vec<f32> {
    let scale = match mistake {
        Mistake::IntegerSquareRoot => 1.0 / (head_dimension as f32).sqrt().floor(),
        Mistake::NoScaling => 1.0,
        Mistake::MultipliedInsteadOfDivided => (head_dimension as f32).sqrt(),
        Mistake::ScaledByKeyLength => 1.0 / (key_length as f32).sqrt(),
        _ => 1.0 / (head_dimension as f32).sqrt(),
    };
    let mut scores = vec![0.0; query_length * key_length];
    for query_index in 0..query_length {
        for key_index in 0..key_length {
            let dot: f32 = (0..head_dimension)
                .map(|component| {
                    let key_element = match mistake {
                        // Q · K treats key as [head_dimension, key_length]: element (component, key_index).
                        Mistake::KeyNotTransposed => key[component * key_length + key_index],
                        // Q · Kᵀ: element (key_index, component).
                        _ => key[key_index * head_dimension + component],
                    };
                    query[query_index * head_dimension + component] * key_element
                })
                .sum();
            scores[query_index * key_length + key_index] = dot * scale;
        }
    }
    scores
}

/// Numerically stable softmax over each row (or each column, to reproduce the mistake).
fn apply_softmax(scores: &mut [f32], query_length: usize, key_length: usize, mistake: Mistake) {
    let groups: Vec<Vec<usize>> = match mistake {
        Mistake::NoSoftmax => return,
        Mistake::SoftmaxOverQueryAxis => (0..key_length)
            .map(|column| (0..query_length).map(|row| row * key_length + column).collect())
            .collect(),
        _ => (0..query_length)
            .map(|row| (0..key_length).map(|column| row * key_length + column).collect())
            .collect(),
    };
    for group in groups {
        let maximum = group.iter().map(|&index| scores[index]).fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = group.iter().map(|&index| (scores[index] - maximum).exp()).sum();
        for index in group {
            scores[index] = (scores[index] - maximum).exp() / sum;
        }
    }
}

/// `output[i] = sum_j weights[i][j] * value_j`, shape `[query_length, value_dimension]`.
fn multiply_weights_by_values(
    weights: &[f32],
    value: &[f32],
    query_length: usize,
    key_length: usize,
    value_dimension: usize,
) -> Vec<f32> {
    let mut output = vec![0.0; query_length * value_dimension];
    for query_index in 0..query_length {
        for key_index in 0..key_length {
            let weight = weights[query_index * key_length + key_index];
            for component in 0..value_dimension {
                output[query_index * value_dimension + component] += weight * value[key_index * value_dimension + component];
            }
        }
    }
    output
}

// ===========================================================================
// Helpers that build readable failure messages.
// ===========================================================================

/// Calls `compute_attention`. If it returns an error, panics with the expected
/// shape after each intermediate step.
fn run_attention(step: &str, query: &Tensor, key: &Tensor, value: &Tensor) -> Tensor {
    match compute_attention(query, key, value) {
        Ok(output) => output,
        Err(error) => panic!(
            "\n[{step}] compute_attention returned an error:\n  {error}\n\n{}\n\
             Find the first line where your intermediate shape differs.\n\
             Tip: add `println!(\"{{:?}}\", tensor.shape());` after each line of your function.",
            describe_expected_shapes(query, key, value)
        ),
    }
}

fn describe_expected_shapes(query: &Tensor, key: &Tensor, value: &Tensor) -> String {
    let (batch, heads, query_length, head_dimension) = query.dims4().unwrap();
    let (_, _, key_length, _) = key.dims4().unwrap();
    let (_, _, _, value_dimension) = value.dims4().unwrap();
    let scale = (head_dimension as f64).sqrt();
    format!(
        "Inputs:\n\
         \x20 query: {:?}  = [batch, heads, query_length, head_dimension]\n\
         \x20 key:   {:?}  = [batch, heads, key_length,   head_dimension]\n\
         \x20 value: {:?}  = [batch, heads, key_length,   value_dimension]\n\
         Expected shape after each step:\n\
         \x20 1. keyᵀ      = key.t()                -> [{batch}, {heads}, {head_dimension}, {key_length}]   (swap the LAST TWO axes)\n\
         \x20 2. scores    = query.matmul(keyᵀ)     -> [{batch}, {heads}, {query_length}, {key_length}]   ([.., {query_length}, {head_dimension}] x [.., {head_dimension}, {key_length}])\n\
         \x20 3. scaled    = scores / sqrt({head_dimension}) = scores / {scale:.6}  -> [{batch}, {heads}, {query_length}, {key_length}]\n\
         \x20 4. weights   = softmax(scaled, last dim) -> [{batch}, {heads}, {query_length}, {key_length}]   (each row sums to 1)\n\
         \x20 5. output    = weights.matmul(value)  -> [{batch}, {heads}, {query_length}, {value_dimension}]   ([.., {query_length}, {key_length}] x [.., {key_length}, {value_dimension}])\n\
         Rule of matmul: [.., m, k] x [.., k, n] -> [.., m, n]. The inner sizes (k) must match.\n",
        query.dims(),
        key.dims(),
        value.dims(),
    )
}

/// Compares `output` with the reference. On mismatch, prints expected vs actual
/// for the first (batch, head) and any common mistakes it matches.
fn assert_close(step: &str, output: &Tensor, query: &Tensor, key: &Tensor, value: &Tensor, note: &str) {
    let expected = compute_reference(query, key, value, Mistake::None).unwrap();
    let (batch, heads, query_length, _) = query.dims4().unwrap();
    let (_, _, _, value_dimension) = value.dims4().unwrap();
    let expected_dims = [batch, heads, query_length, value_dimension];
    match output.dims() == expected_dims {
        true => {}
        false => panic!(
            "\n[{step}] output shape is {:?}, expected {expected_dims:?}. Fix step 1 first.\n{}",
            output.dims(),
            describe_expected_shapes(query, key, value)
        ),
    }

    let actual = read_values(output);
    let (worst_index, worst_difference) = find_largest_difference(&actual, &expected);
    match worst_difference <= TOLERANCE {
        true => {}
        false => panic!(
            "\n[{step}] values are wrong. Largest difference is {worst_difference:.6} at flat index {worst_index} \
             (expected {:.6}, got {:.6}).\n\n\
             {note}\n\n\
             Expected (batch 0, head 0), rows = queries:\n{}\n\
             Actual   (batch 0, head 0):\n{}\n\
             {}",
            expected[worst_index],
            actual[worst_index],
            format_matrix(&expected, query_length, value_dimension),
            format_matrix(&actual, query_length, value_dimension),
            diagnose(output, query, key, value),
        ),
    }
}

/// Lists every common mistake whose output matches `output`.
fn diagnose(output: &Tensor, query: &Tensor, key: &Tensor, value: &Tensor) -> String {
    let actual = read_values(output);
    let matches: Vec<Mistake> = Mistake::ALL
        .into_iter()
        .filter(|&mistake| {
            compute_reference(query, key, value, mistake)
                .is_some_and(|candidate| candidate.len() == actual.len() && find_largest_difference(&actual, &candidate).1 <= TOLERANCE)
        })
        .collect();
    match matches.as_slice() {
        [] => "Diagnosis: no single common mistake matches. Print the shape and values after each \
               step and compare them with the steps above."
            .to_string(),
        found => {
            let lines: Vec<String> = found.iter().map(|mistake| format!("  - {}", mistake.explain())).collect();
            let heading = match found.len() {
                1 => "Diagnosis: your output matches this common mistake:",
                _ => "Diagnosis: your output matches each of these common mistakes. With these inputs they \
                      give the same numbers, so check which one is in your code:",
            };
            format!("{heading}\n{}", lines.join("\n"))
        }
    }
}

fn check_slice_matches(output: &Tensor, query: &Tensor, key: &Tensor, value: &Tensor, batch: usize, head: usize) {
    let select = |tensor: &Tensor| tensor.narrow(0, batch, 1).unwrap().narrow(1, head, 1).unwrap().contiguous().unwrap();
    let alone = run_attention("step 7", &select(query), &select(key), &select(value));
    let from_full = select(output);
    let (_, difference) = find_largest_difference(&read_values(&alone), &read_values(&from_full));
    assert!(
        difference <= TOLERANCE,
        "\n[step 7] batch {batch}, head {head}: running this slice alone gives a different result \
         than slicing the full output (difference {difference:.6}).\n\
         Your function mixes data across batches or heads. Use only ops that keep the \
         first two axes separate: matmul on 4D tensors, `.t()` (last two axes), and softmax over the last axis. \
         Check any reshape, transpose or sum that touches axis 0 or 1."
    );
}

// ===========================================================================
// Small utilities.
// ===========================================================================

/// Deterministic pseudo-random values in [-1, 1], so failures are reproducible.
fn create_tensor(shape: &[usize], seed: u64) -> Tensor {
    let count: usize = shape.iter().product();
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let values: Vec<f32> = (0..count)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect();
    Tensor::from_vec(values, shape, &Device::Cpu).unwrap()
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
    tensor.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap()
}

fn find_largest_difference(actual: &[f32], expected: &[f32]) -> (usize, f32) {
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| match (a.is_finite(), e.is_finite()) {
            (true, true) => (a - e).abs(),
            _ => f32::INFINITY,
        })
        .enumerate()
        .fold((0, 0.0), |(best_index, best), (index, difference)| match difference > best {
            true => (index, difference),
            false => (best_index, best),
        })
}

/// Formats the first `rows x columns` values (batch 0, head 0) as a matrix.
fn format_matrix(values: &[f32], rows: usize, columns: usize) -> String {
    (0..rows)
        .map(|row| {
            let cells: Vec<String> = values[row * columns..(row + 1) * columns]
                .iter()
                .map(|value| format!("{value:>9.4}"))
                .collect();
            format!("    [{}]\n", cells.join(","))
        })
        .collect()
}
