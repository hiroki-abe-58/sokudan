//! Offline parity against the repository's recorded PyTorch outputs.
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use sokudan::{Question, Sokudan};

fn compare(a: &Value, b: &Value, tolerance: f64, path: &str) -> Result<()> {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => ensure!(
            (a.as_f64().unwrap() - b.as_f64().unwrap()).abs() <= tolerance,
            "{path}: {a} != {b}"
        ),
        (Value::Object(a), Value::Object(b)) => {
            ensure!(a.len() == b.len(), "{path}: object sizes differ");
            for (key, b) in b {
                compare(
                    a.get(key).context("missing field")?,
                    b,
                    tolerance,
                    &format!("{path}.{key}"),
                )?;
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            ensure!(a.len() == b.len(), "{path}: array sizes differ");
            for (i, (a, b)) in a.iter().zip(b).enumerate() {
                compare(a, b, tolerance, &format!("{path}[{i}]"))?;
            }
        }
        _ => ensure!(a == b, "{path}: {a} != {b}"),
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        matches!(args.len(), 1 | 2),
        "usage: verify MODEL.gguf [BACKBONE_CONFIG_JSON for safetensors directory]"
    );
    let model = if args.len() == 2 {
        Sokudan::from_safetensors(&args[0], &args[1])?
    } else {
        Sokudan::from_gguf(&args[0])?
    };
    let golden: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/joint_golden.json"))?;
    for case in golden["samples"].as_array().unwrap() {
        let q = Question::from_json(&case["question"])?;
        let encoded = model.encode(case["state"].as_str().unwrap(), &q)?;
        ensure!(
            serde_json::to_value(encoded.input_ids)? == case["input_ids"],
            "token IDs differ"
        );
        ensure!(
            serde_json::to_value(encoded.marker_positions)? == case["marker_positions"],
            "markers differ"
        );
    }
    println!("encoding: 9 Python golden cases matched exactly");
    let fixture: Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/mlx_parity.json"))?;
    let fixture = &fixture["predict"];
    for (i, state) in fixture["states"].as_array().unwrap().iter().enumerate() {
        let output = model.predict(state.as_str().unwrap(), &fixture["questions"])?;
        compare(&output, &fixture["outputs"][i], 2e-4, "output")?;
    }
    println!("calibrated predictions: 2 states x 3 question types matched (atol=2e-4)");
    let model = model.without_calibration();
    let mut max_error = 0.0f64;
    for (i, state) in fixture["states"].as_array().unwrap().iter().enumerate() {
        for (id, q) in fixture["questions"].as_object().unwrap() {
            let q = Question::from_json(q)?;
            let actual = model.probabilities(state.as_str().unwrap(), &q)?;
            let expected = fixture["raw"][i][id].as_array().unwrap();
            for (actual, expected) in actual.iter().zip(expected) {
                max_error = max_error.max((actual - expected.as_f64().unwrap()).abs());
            }
        }
    }
    ensure!(
        max_error <= 1e-4,
        "raw probability error {max_error} exceeds 1e-4"
    );
    println!("raw probabilities: max absolute error {max_error:.8} (atol=1e-4)");
    Ok(())
}
