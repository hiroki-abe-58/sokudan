use crate::config::{EncoderConfig, ModelConfig};
use anyhow::{ensure, Context, Result};
use candle_core::{
    quantized::{gguf_file, GgmlDType, QMatMul, QTensor},
    Device, Tensor,
};
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek},
    path::Path,
};

pub(crate) struct Bundle {
    pub encoder: EncoderConfig,
    pub model: ModelConfig,
    pub tokenizer: String,
    pub tokenizer_config: String,
    pub calibration: String,
    pub weights: Weights,
}

pub(crate) struct Weights(pub HashMap<String, QMatMul>);

impl Weights {
    pub fn take(&mut self, name: &str, shape: &[usize]) -> Result<QMatMul> {
        let tensor = self
            .0
            .remove(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let dims = match &tensor {
            QMatMul::QTensor(t) => t.shape().dims(),
            QMatMul::Tensor(t) | QMatMul::TensorF16(t) => t.dims(),
        };
        ensure!(dims == shape, "{name}: expected {shape:?}, got {dims:?}");
        Ok(tensor)
    }
    pub fn dense(&mut self, name: &str, shape: &[usize]) -> Result<Tensor> {
        match self.take(name, shape)? {
            QMatMul::Tensor(t) => Ok(t),
            _ => anyhow::bail!("{name} must be stored as F32 (heads and norms are not quantized)"),
        }
    }
}

impl Bundle {
    pub fn directory(path: &Path, encoder: EncoderConfig) -> Result<Self> {
        let read = |name| std::fs::read_to_string(path.join(name));
        let weights = candle_core::safetensors::load(path.join("model.safetensors"), &Device::Cpu)?;
        let calibration = match read("calibration.json") {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => "{}".into(),
            Err(e) => return Err(e.into()),
        };
        let mut bundle = Self {
            encoder,
            model: serde_json::from_str(&read("config.json")?)?,
            tokenizer: read("tokenizer.json")?,
            tokenizer_config: read("tokenizer_config.json")?,
            calibration,
            weights: Weights(
                weights
                    .into_iter()
                    .map(|(k, v)| (k, QMatMul::Tensor(v)))
                    .collect(),
            ),
        };
        bundle.validate()?;
        Ok(bundle)
    }

    pub fn gguf<R: Read + Seek>(reader: &mut R) -> Result<Self> {
        let content = gguf_file::Content::read(reader)?;
        let string = |key: &str| -> Result<String> {
            Ok(content
                .metadata
                .get(key)
                .with_context(|| format!("missing GGUF metadata {key}"))?
                .to_string()?
                .clone())
        };
        ensure!(
            string("general.architecture")? == "sokudan",
            "expected a sokudan GGUF bundle"
        );
        ensure!(
            content
                .metadata
                .get("sokudan.bundle_version")
                .context("missing bundle version")?
                .to_u32()?
                == 1,
            "unsupported bundle version"
        );
        let mut bundle = Self {
            encoder: serde_json::from_str(&string("sokudan.encoder_config")?)?,
            model: serde_json::from_str(&string("sokudan.model_config")?)?,
            tokenizer: string("sokudan.tokenizer")?,
            tokenizer_config: string("sokudan.tokenizer_config")?,
            calibration: string("sokudan.calibration")?,
            weights: Weights(HashMap::new()),
        };
        bundle.validate()?;
        for name in content.tensor_infos.keys() {
            let tensor = content.tensor(reader, name, &Device::Cpu)?;
            bundle
                .weights
                .0
                .insert(name.clone(), QMatMul::from_qtensor(tensor)?);
        }
        Ok(bundle)
    }

    fn validate(&mut self) -> Result<()> {
        self.model.validate()?;
        if let Some(window) = self.model.local_attention {
            self.encoder.local_attention = window;
        }
        self.encoder.validate()
    }

    pub fn export(self, path: &Path, quantize: bool) -> Result<()> {
        crate::model::Model::load(self.encoder.clone(), Weights(self.weights.0.clone()))?;
        let metadata = [
            (
                "general.architecture",
                gguf_file::Value::String("sokudan".into()),
            ),
            ("sokudan.bundle_version", gguf_file::Value::U32(1)),
            (
                "sokudan.encoder_config",
                gguf_file::Value::String(serde_json::to_string(&self.encoder)?),
            ),
            (
                "sokudan.model_config",
                gguf_file::Value::String(serde_json::to_string(&self.model)?),
            ),
            (
                "sokudan.tokenizer",
                gguf_file::Value::String(self.tokenizer),
            ),
            (
                "sokudan.tokenizer_config",
                gguf_file::Value::String(self.tokenizer_config),
            ),
            (
                "sokudan.calibration",
                gguf_file::Value::String(self.calibration),
            ),
        ];
        let mut tensors = Vec::new();
        let mut weights: Vec<_> = self.weights.0.into_iter().collect();
        weights.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, weight) in weights {
            let QMatMul::Tensor(weight) = weight else {
                anyhow::bail!("export requires safetensors")
            };
            let dtype = if quantize && name.starts_with("backbone.model.") && weight.rank() == 2 {
                GgmlDType::Q8_0
            } else {
                GgmlDType::F32
            };
            tensors.push((name, QTensor::quantize(&weight, dtype)?));
        }
        // Do not overwrite an existing bundle or the source checkpoint.
        let mut file = File::create_new(path)?;
        gguf_file::write(
            &mut file,
            &metadata.iter().map(|(k, v)| (*k, v)).collect::<Vec<_>>(),
            &tensors
                .iter()
                .map(|(k, v)| (k.as_str(), v))
                .collect::<Vec<_>>(),
        )?;
        file.sync_all()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Question, Sokudan};
    use serde_json::json;

    fn tiny_bundle() -> Result<Bundle> {
        let encoder: EncoderConfig = serde_json::from_value(json!({
            "model_type":"modernbert","vocab_size":32,"hidden_size":32,
            "intermediate_size":32,"num_hidden_layers":2,"num_attention_heads":4,
            "max_position_embeddings":64,"norm_eps":0.00001,"norm_bias":false,
            "attention_bias":false,"mlp_bias":false,"hidden_activation":"gelu",
            "local_attention":4,"global_attn_every_n_layers":3,
            "global_rope_theta":160000.0,"local_rope_theta":10000.0
        }))?;
        let mut tensors = HashMap::new();
        let mut insert = |name: &str, shape: &[usize], norm: bool| -> Result<()> {
            let values: Vec<f32> = (0..shape.iter().product())
                .map(|i| {
                    if norm {
                        1.0
                    } else {
                        ((i as f32 + 1.0) * 0.17).sin() * 0.04
                    }
                })
                .collect();
            tensors.insert(
                name.into(),
                QMatMul::Tensor(Tensor::from_vec(values, shape, &Device::Cpu)?),
            );
            Ok(())
        };
        insert(
            "backbone.model.embeddings.tok_embeddings.weight",
            &[32, 32],
            false,
        )?;
        for name in [
            "backbone.model.embeddings.norm",
            "backbone.model.final_norm",
        ] {
            insert(&format!("{name}.weight"), &[32], true)?;
        }
        for layer in 0..2 {
            let prefix = format!("backbone.model.layers.{layer}");
            insert(&format!("{prefix}.mlp_norm.weight"), &[32], true)?;
            if layer > 0 {
                insert(&format!("{prefix}.attn_norm.weight"), &[32], true)?;
            }
            for (name, shape) in [
                ("attn.Wqkv", [96, 32]),
                ("attn.Wo", [32, 32]),
                ("mlp.Wi", [64, 32]),
                ("mlp.Wo", [32, 32]),
            ] {
                insert(&format!("{prefix}.{name}.weight"), &shape, false)?;
            }
        }
        insert("scorer.weight", &[1, 32], false)?;
        for name in ["ordinal.cut", "ordinal.location"] {
            insert(&format!("{name}.weight"), &[1, 32], false)?;
            insert(&format!("{name}.bias"), &[1], false)?;
        }
        Ok(Bundle {
            encoder,
            model: serde_json::from_value(
                json!({"encoding":"joint","input_order":"question_first"}),
            )?,
            tokenizer: crate::encoding::tests::tokenizer()?
                .to_string(false)
                .map_err(|e| anyhow::anyhow!(e))?,
            tokenizer_config: r#"{"mask_token":"<mask>"}"#.into(),
            calibration: r#"{"temperatures":{"bool/2":2.0}}"#.into(),
            weights: Weights(tensors),
        })
    }

    #[test]
    fn gguf_roundtrip_runs_dense_and_quantized_models_from_bytes() -> Result<()> {
        let reference = Sokudan::from_bundle(tiny_bundle()?)?;
        let questions = [
            json!({"type":"choice","instructions":"Q","criteria":{"no":"","yes":""}}),
            json!({"type":"score","instructions":"Q","criteria":["no","yes","state"]}),
            json!({"type":"noul","instructions":"Q","false_label":"no","true_label":"yes"}),
        ];
        for quantized in [false, true] {
            let path = std::env::temp_dir().join(format!(
                "sokudan-test-{}-{quantized}.gguf",
                std::process::id()
            ));
            tiny_bundle()?.export(&path, quantized)?;
            // Export never overwrites a user's existing model file.
            assert!(tiny_bundle()?.export(&path, quantized).is_err());
            let bytes = std::fs::read(&path)?;
            std::fs::remove_file(&path)?;
            let content = gguf_file::Content::read(&mut std::io::Cursor::new(&bytes))?;
            assert_eq!(
                content.tensor_infos["scorer.weight"].ggml_dtype,
                GgmlDType::F32
            );
            assert_eq!(
                content.tensor_infos["backbone.model.embeddings.tok_embeddings.weight"].ggml_dtype,
                if quantized {
                    GgmlDType::Q8_0
                } else {
                    GgmlDType::F32
                }
            );
            let model = Sokudan::from_gguf_bytes(&bytes)?;
            for value in &questions {
                let q = Question::from_json(value)?;
                let expected = reference.probabilities("state state", &q)?;
                let actual = model.probabilities("state state", &q)?;
                let tolerance = if quantized { 0.002 } else { 1e-6 };
                for (a, b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() < tolerance, "{a} != {b}");
                }
                assert!((actual.iter().sum::<f64>() - 1.0).abs() < 1e-6);
            }
            let result = model.predict("state", &json!({"test":questions[2]}))?;
            assert_eq!(result["calibrated_answers"], json!(["test"]));
        }
        Ok(())
    }

    #[test]
    fn incomplete_weights_and_unsupported_encoders_fail() -> Result<()> {
        let mut bundle = tiny_bundle()?;
        bundle
            .weights
            .0
            .remove("backbone.model.layers.1.attn_norm.weight");
        assert!(Sokudan::from_bundle(bundle).is_err());
        let mut bundle = tiny_bundle()?;
        bundle.encoder.hidden_activation = "relu".into();
        assert!(bundle.validate().is_err());
        let mut bundle = tiny_bundle()?;
        bundle.encoder.global_attn_every_n_layers = 0;
        assert!(bundle.validate().is_err());
        Ok(())
    }
}
