//! ModernBERT's inference path, shared by dense and Q8_0 weights.
//! Matches sokudan/backends/mlx/modernbert.py and Hugging Face ModernBERT:
//! non-interleaved RoPE, exact GELU, inclusive local window, no first-layer attn norm.
use crate::{config::EncoderConfig, encoding::Encoded, weights::Weights};
use anyhow::{ensure, Result};
use candle_core::{quantized::QMatMul, DType, Device, Module, Tensor, D};
use candle_nn::{LayerNorm, Linear};

struct Layer {
    attn_norm: Option<LayerNorm>,
    mlp_norm: LayerNorm,
    qkv: QMatMul,
    attn_out: QMatMul,
    wi: QMatMul,
    wo: QMatMul,
    local: bool,
}

pub(crate) struct Model {
    config: EncoderConfig,
    embeddings: QMatMul,
    embedding_norm: LayerNorm,
    layers: Vec<Layer>,
    final_norm: LayerNorm,
    scorer: Linear,
    pub(crate) ordinal: Ordinal,
}

pub(crate) struct Ordinal {
    pub cut: Linear,
    pub location: Linear,
}

impl Ordinal {
    pub fn forward(&self, states: &Tensor) -> Result<Vec<f64>> {
        let k = states.dim(0)?;
        let location = self
            .location
            .forward(&states.mean_keepdim(0)?)?
            .flatten_all()?
            .to_vec1::<f32>()?[0];
        let cuts = self.cut.forward(states)?.flatten_all()?.to_vec1::<f32>()?;
        let mut spacing = 0.0f32;
        let mut previous = 1.0f32;
        let mut probs = Vec::with_capacity(k);
        for (i, cut) in cuts.into_iter().enumerate() {
            // PyTorch softplus uses the linear branch above threshold 20.
            spacing += if cut > 20.0 { cut } else { cut.exp().ln_1p() };
            let ratio = (k - 1 - i) as f32 / k as f32;
            let survival = if i + 1 == k {
                0.0
            } else {
                let base = ratio.ln() - (-ratio).ln_1p();
                1.0 / (1.0 + (-(base + location - spacing).clamp(-15.0, 15.0)).exp())
            };
            probs.push((previous - survival).max(0.0) as f64);
            previous = survival;
        }
        Ok(probs)
    }
}

impl Model {
    pub fn load(config: EncoderConfig, mut w: Weights) -> Result<Self> {
        let h = config.hidden_size;
        let intermediate = config.intermediate_size;
        let norm = |w: &mut Weights, prefix: &str| -> Result<LayerNorm> {
            Ok(LayerNorm::new_no_bias(
                w.dense(&format!("{prefix}.weight"), &[h])?,
                config.norm_eps,
            ))
        };
        let embeddings = w.take(
            "backbone.model.embeddings.tok_embeddings.weight",
            &[config.vocab_size, h],
        )?;
        let embedding_norm = norm(&mut w, "backbone.model.embeddings.norm")?;
        let mut layers = Vec::new();
        for i in 0..config.num_hidden_layers {
            let p = format!("backbone.model.layers.{i}");
            layers.push(Layer {
                attn_norm: if i == 0 {
                    None
                } else {
                    Some(norm(&mut w, &format!("{p}.attn_norm"))?)
                },
                mlp_norm: norm(&mut w, &format!("{p}.mlp_norm"))?,
                qkv: w.take(&format!("{p}.attn.Wqkv.weight"), &[3 * h, h])?,
                attn_out: w.take(&format!("{p}.attn.Wo.weight"), &[h, h])?,
                wi: w.take(&format!("{p}.mlp.Wi.weight"), &[2 * intermediate, h])?,
                wo: w.take(&format!("{p}.mlp.Wo.weight"), &[h, intermediate])?,
                local: i % config.global_attn_every_n_layers != 0,
            });
        }
        let final_norm = norm(&mut w, "backbone.model.final_norm")?;
        let scorer = Linear::new(w.dense("scorer.weight", &[1, h])?, None);
        let mut linear = |prefix: &str| -> Result<Linear> {
            Ok(Linear::new(
                w.dense(&format!("{prefix}.weight"), &[1, h])?,
                Some(w.dense(&format!("{prefix}.bias"), &[1])?),
            ))
        };
        let ordinal = Ordinal {
            cut: linear("ordinal.cut")?,
            location: linear("ordinal.location")?,
        };
        ensure!(
            w.0.is_empty(),
            "unexpected checkpoint tensors: {:?}",
            w.0.keys().collect::<Vec<_>>()
        );
        Ok(Self {
            config,
            embeddings,
            embedding_norm,
            layers,
            final_norm,
            scorer,
            ordinal,
        })
    }

    pub fn forward(&self, encoded: &Encoded, ordered: bool) -> Result<Vec<f64>> {
        // One unpadded question per forward pass: no padded keys or all-masked queries.
        let dev = &Device::Cpu;
        let len = encoded.input_ids.len();
        let h = self.config.hidden_size;
        let heads = self.config.num_attention_heads;
        let dim = h / heads;
        let ids = Tensor::new(encoded.input_ids.as_slice(), dev)?.unsqueeze(0)?;
        let mut x = self
            .embedding_norm
            .forward(&self.embeddings.embedding(&ids)?)?;
        let rope = |theta: f64| -> Result<(Tensor, Tensor)> {
            let inv: Vec<f32> = (0..dim)
                .step_by(2)
                .map(|i| 1.0 / theta.powf(i as f64 / dim as f64) as f32)
                .collect();
            let inv = Tensor::new(inv.as_slice(), dev)?.unsqueeze(0)?;
            let pos = Tensor::arange(0u32, len as u32, dev)?
                .to_dtype(DType::F32)?
                .unsqueeze(1)?;
            let angles = pos.matmul(&inv)?;
            Ok((angles.cos()?, angles.sin()?))
        };
        let global_rope = rope(self.config.global_rope_theta)?;
        let local_rope = rope(self.config.local_rope_theta)?;
        let mask: Vec<f32> = (0..len)
            .flat_map(|i| {
                (0..len).map(move |j| {
                    if i.abs_diff(j) <= self.config.local_attention / 2 {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    }
                })
            })
            .collect();
        let mask = Tensor::from_vec(mask, (len, len), dev)?;
        for layer in &self.layers {
            let normalized = match &layer.attn_norm {
                Some(n) => n.forward(&x)?,
                None => x.clone(),
            };
            let qkv = layer
                .qkv
                .forward(&normalized)?
                .reshape((1, len, 3, heads, dim))?
                .permute((2, 0, 3, 1, 4))?;
            let (cos, sin) = if layer.local {
                &local_rope
            } else {
                &global_rope
            };
            let q = candle_nn::rotary_emb::rope(&qkv.get(0)?.contiguous()?, cos, sin)?;
            let k = candle_nn::rotary_emb::rope(&qkv.get(1)?.contiguous()?, cos, sin)?;
            let v = qkv.get(2)?.contiguous()?;
            let mut attention = (q.matmul(&k.t()?)? / (dim as f64).sqrt())?;
            if layer.local {
                attention = attention.broadcast_add(&mask)?;
            }
            let attention = candle_nn::ops::softmax_last_dim(&attention)?;
            let attended = attention
                .matmul(&v)?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((1, len, h))?;
            x = (x + layer.attn_out.forward(&attended)?)?;
            let parts = layer
                .wi
                .forward(&layer.mlp_norm.forward(&x)?)?
                .chunk(2, D::Minus1)?;
            let gated = (parts[0].gelu_erf()? * &parts[1])?;
            x = (x + layer.wo.forward(&gated.contiguous()?)?)?;
        }
        let hidden = self.final_norm.forward(&x)?.squeeze(0)?;
        let positions = Tensor::new(encoded.marker_positions.as_slice(), dev)?;
        let mut states = hidden.index_select(&positions, 0)?;
        if let Some(back) = &encoded.marker_positions_back {
            states =
                ((states + hidden.index_select(&Tensor::new(back.as_slice(), dev)?, 0)?)? / 2.0)?;
        }
        if ordered {
            self.ordinal.forward(&states)
        } else {
            Ok(
                candle_nn::ops::softmax_last_dim(&self.scorer.forward(&states)?.squeeze(1)?)?
                    .to_vec1::<f32>()?
                    .into_iter()
                    .map(f64::from)
                    .collect(),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn ordinal_matches_pytorch_for_dynamic_k() -> Result<()> {
        let fixture: Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/mlx_parity.json"))?;
        let f = &fixture["heads"];
        let make = |name: &str| -> Result<Linear> {
            let w: Vec<Vec<f32>> = serde_json::from_value(f[name]["weight"].clone())?;
            let b: Vec<f32> = serde_json::from_value(f[name]["bias"].clone())?;
            Ok(Linear::new(
                Tensor::new(w, &Device::Cpu)?,
                Some(Tensor::new(b.as_slice(), &Device::Cpu)?),
            ))
        };
        let head = Ordinal {
            cut: make("cut")?,
            location: make("location")?,
        };
        for (i, k) in [2, 3, 6, 4, 5].into_iter().enumerate() {
            let states: Vec<Vec<f32>> = serde_json::from_value(f["states"][i].clone())?;
            let states = Tensor::new(states[..k].to_vec(), &Device::Cpu)?;
            let probs = head.forward(&states)?;
            for (j, p) in probs.iter().enumerate() {
                let expected = f["ordinal"][i][j].as_f64().unwrap();
                assert!(
                    (p - expected).abs() < 2e-6,
                    "K={k}, level={j}: {p} != {expected}"
                );
            }
            assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-6);
        }
        Ok(())
    }
}
