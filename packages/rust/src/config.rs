use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

/// The encoder configuration saved beside the original backbone weights.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct EncoderConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    pub norm_eps: f64,
    pub norm_bias: bool,
    pub attention_bias: bool,
    pub mlp_bias: bool,
    pub hidden_activation: String,
    pub local_attention: usize,
    pub global_attn_every_n_layers: usize,
    pub global_rope_theta: f64,
    pub local_rope_theta: f64,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
}

impl EncoderConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.model_type == "modernbert",
            "expected a ModernBERT encoder"
        );
        ensure!(
            self.hidden_activation == "gelu",
            "only exact GELU is supported"
        );
        ensure!(
            !self.norm_bias && !self.attention_bias && !self.mlp_bias,
            "this runtime supports the bias-free sokudan backbone"
        );
        ensure!(
            self.num_attention_heads > 0
                && self.hidden_size > 0
                && self.hidden_size.is_multiple_of(self.num_attention_heads)
                && (self.hidden_size / self.num_attention_heads).is_multiple_of(2),
            "attention requires an even, integral head dimension"
        );
        ensure!(
            self.num_hidden_layers > 0 && self.global_attn_every_n_layers > 0,
            "layer counts must be positive"
        );
        if let Some(types) = &self.layer_types {
            ensure!(
                types.len() == self.num_hidden_layers
                    && types.iter().enumerate().all(|(i, t)| t
                        == if i.is_multiple_of(self.global_attn_every_n_layers) {
                            "full_attention"
                        } else {
                            "sliding_attention"
                        }),
                "custom layer_types are not supported"
            );
        }
        ensure!(self.rope_parameters.is_none(),
            "rope_parameters is not supported; use the original backbone config with explicit theta values");
        ensure!(
            self.vocab_size > 0
                && self.intermediate_size > 0
                && self.max_position_embeddings > 0
                && self.local_attention > 0,
            "encoder dimensions must be positive"
        );
        ensure!(
            self.norm_eps.is_finite()
                && self.norm_eps > 0.0
                && self.global_rope_theta.is_finite()
                && self.global_rope_theta > 0.0
                && self.local_rope_theta.is_finite()
                && self.local_rope_theta > 0.0,
            "normalization and RoPE parameters must be finite and positive"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub(crate) struct ModelConfig {
    pub encoding: String,
    #[serde(default = "question_first")]
    pub input_order: String,
    pub local_attention: Option<usize>,
}

fn question_first() -> String {
    "question_first".into()
}

impl ModelConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.encoding == "joint",
            "only joint checkpoints are supported"
        );
        ensure!(
            matches!(
                self.input_order.as_str(),
                "question_first" | "state_first" | "sandwich"
            ),
            "unsupported input_order: {}",
            self.input_order
        );
        Ok(())
    }
}
