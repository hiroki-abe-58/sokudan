//! Server-free sokudan inference. No network or Python is used by this crate.
mod config;
mod encoding;
mod model;
mod schema;
mod weights;
pub use config::EncoderConfig;
pub use encoding::Encoded;
pub use schema::Question;

use anyhow::{ensure, Context, Result};
use serde_json::{json, Map, Value};
use std::{fs::File, io::Cursor, path::Path};
use weights::Bundle;

/// A loaded CPU model, reusable across requests. Loading and prediction are synchronous;
/// use the application's blocking worker when calling from an async Rig tool or GUI.
pub struct Sokudan {
    model: model::Model,
    encoder: encoding::Encoder,
    input_order: String,
    max_tokens: usize,
    bool_temperature: f64,
}

impl Sokudan {
    /// Load a self-contained sokudan GGUF from disk, without any network access.
    pub fn from_gguf(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_bundle(Bundle::gguf(&mut File::open(path)?)?)
    }

    /// Load bytes, including `include_bytes!("model.gguf")` in a single executable.
    /// Weights are copied into Candle storage; this is not a zero-copy mapping.
    pub fn from_gguf_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bundle(Bundle::gguf(&mut Cursor::new(bytes))?)
    }

    /// Load the original sokudan directory and the backbone's config.json.
    /// Both paths must already exist locally.
    pub fn from_safetensors(
        directory: impl AsRef<Path>,
        backbone_config: impl AsRef<Path>,
    ) -> Result<Self> {
        let config = serde_json::from_str(&std::fs::read_to_string(backbone_config)?)?;
        Self::from_bundle(Bundle::directory(directory.as_ref(), config)?)
    }

    fn from_bundle(bundle: Bundle) -> Result<Self> {
        let encoder = encoding::Encoder::new(&bundle.tokenizer, &bundle.tokenizer_config)?;
        let bool_temperature = bool_temperature(&bundle.calibration)?;
        let max_tokens = 1024.min(bundle.encoder.max_position_embeddings);
        Ok(Self {
            encoder,
            input_order: bundle.model.input_order,
            max_tokens,
            bool_temperature,
            model: model::Model::load(bundle.encoder, bundle.weights)?,
        })
    }

    /// Disable the shipped bool calibration, e.g. for backend parity measurements.
    pub fn without_calibration(mut self) -> Self {
        self.bool_temperature = 1.0;
        self
    }

    /// Inspect the exact token IDs and markers used for one prediction.
    pub fn encode(&self, state: &str, question: &Question) -> Result<Encoded> {
        self.encoder
            .encode(state, question, &self.input_order, self.max_tokens)
    }

    /// Unrounded probabilities in the question's original option order.
    pub fn probabilities(&self, state: &str, question: &Question) -> Result<Vec<f64>> {
        self.forward(&self.encode(state, question)?, question)
    }

    fn forward(&self, encoded: &Encoded, question: &Question) -> Result<Vec<f64>> {
        let mut probs = self.model.forward(encoded, question.kind == "score")?;
        if question.kind == "bool" && self.bool_temperature != 1.0 {
            let logits: Vec<_> = probs
                .iter()
                .map(|p| p.max(1e-12).ln() / self.bool_temperature)
                .collect();
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            probs = logits.iter().map(|p| (p - max).exp()).collect();
            let sum: f64 = probs.iter().sum();
            for p in &mut probs {
                *p /= sum;
            }
        }
        ensure!(
            probs.iter().all(|p| p.is_finite()),
            "model produced non-finite probabilities"
        );
        Ok(probs)
    }

    /// Python `agent.predict` answer shapes for a text state and an ordered JSON object
    /// of choice / score / bool / noul questions. This is not the HTTP server wire adapter.
    pub fn predict(&self, state: &str, questions: &Value) -> Result<Value> {
        let questions = questions
            .as_object()
            .context("questions must be an object")?;
        ensure!(!questions.is_empty(), "no questions given");
        let prepared = questions
            .iter()
            .map(|(id, q)| Ok((id, Question::from_json(q)?)))
            .collect::<Result<Vec<_>>>()?;
        let mut answers = Map::new();
        let mut calibrated = Vec::new();
        let mut state_tokens = 0;
        let mut truncated = false;
        let mut total_tokens = 0;
        for (id, q) in &prepared {
            let encoded = self.encode(state, q)?;
            state_tokens = state_tokens.max(encoded.state_tokens);
            truncated |= encoded.state_truncated;
            total_tokens += encoded.input_ids.len();
            answers.insert((*id).clone(), q.answer(&self.forward(&encoded, q)?));
            if q.kind == "bool" && self.bool_temperature != 1.0 {
                calibrated.push(*id);
            }
        }
        Ok(
            json!({"model":"sokudan-ja-310m", "encoding":"joint", "answers":answers,
            "calibrated":!calibrated.is_empty(), "calibrated_answers":calibrated,
            "usage":{"state_tokens":state_tokens, "state_truncated":truncated,
                "question_tokens":total_tokens.saturating_sub(state_tokens*prepared.len()),
                "backbone_passes":prepared.len(), "output_tokens":0}}),
        )
    }
}

/// Convert the original weights to a self-contained GGUF. Only backbone matrices
/// (including embeddings) are quantized with `q8_0=true`; heads and norms stay F32.
pub fn export_gguf(
    directory: impl AsRef<Path>,
    backbone_config: impl AsRef<Path>,
    output: impl AsRef<Path>,
    q8_0: bool,
) -> Result<()> {
    let config = serde_json::from_str(&std::fs::read_to_string(backbone_config)?)?;
    let bundle = Bundle::directory(directory.as_ref(), config)?;
    // Validate tokenizer/calibration and all model tensors before producing an artifact.
    encoding::Encoder::new(&bundle.tokenizer, &bundle.tokenizer_config)?;
    bool_temperature(&bundle.calibration)?;
    bundle.export(output.as_ref(), q8_0)
}

fn bool_temperature(calibration: &str) -> Result<f64> {
    let value: Value = serde_json::from_str(calibration)?;
    ensure!(value.is_object(), "calibration must be an object");
    if let Some(temperatures) = value.get("temperatures") {
        ensure!(temperatures.is_object(), "temperatures must be an object");
    }
    let temperature = match value.pointer("/temperatures/bool~12") {
        Some(value) => value
            .as_f64()
            .context("bool temperature must be a number")?,
        None => 1.0,
    };
    ensure!(
        temperature.is_finite() && temperature > 0.0,
        "invalid bool temperature"
    );
    Ok(temperature)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn calibration_rejects_invalid_values() -> Result<()> {
        for invalid in [
            "null",
            r#"{"temperatures":null}"#,
            r#"{"temperatures":{"bool/2":0}}"#,
            r#"{"temperatures":{"bool/2":"2"}}"#,
            r#"{"temperatures":{"bool/2":-1}}"#,
        ] {
            assert!(bool_temperature(invalid).is_err());
        }
        assert_eq!(bool_temperature("{}")?, 1.0);
        assert_eq!(
            bool_temperature(r#"{"temperatures":{"bool/2":2.0,"score/3":4.0}}"#)?,
            2.0
        );
        Ok(())
    }
    #[test]
    fn rejects_non_gguf_input_without_panicking() {
        for bytes in [
            b"".as_slice(),
            b"not a model".as_slice(),
            b"GGUF".as_slice(),
        ] {
            assert!(Sokudan::from_gguf_bytes(bytes).is_err());
        }
    }
}
