use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Map, Value};

/// A validated question. Construct with `Question::from_json`; option order is preserved.
#[derive(Clone, Debug)]
pub struct Question {
    pub(crate) kind: String,
    pub(crate) instructions: String,
    pub(crate) labels: Vec<String>,
    pub(crate) texts: Vec<String>,
}

impl Question {
    pub fn from_json(value: &Value) -> Result<Self> {
        let obj = value.as_object().context("question must be an object")?;
        let kind = obj
            .get("type")
            .and_then(Value::as_str)
            .context("question needs type")?;
        let kind = if kind == "noul" { "bool" } else { kind };
        ensure!(
            matches!(kind, "choice" | "score" | "bool"),
            "unknown question type: {kind}"
        );
        let instructions = obj
            .get("instructions")
            .and_then(Value::as_str)
            .context("question needs instructions")?
            .to_owned();
        ensure!(
            !instructions.trim().is_empty(),
            "instructions must not be blank"
        );
        for key in obj.keys() {
            ensure!(
                matches!(key.as_str(), "type" | "instructions")
                    || (kind == "bool" && matches!(key.as_str(), "false_label" | "true_label"))
                    || (kind != "bool" && key == "criteria"),
                "unexpected question field: {key}"
            );
        }
        let (labels, texts): (Vec<String>, Vec<String>) = match kind {
            "choice" => {
                let criteria = obj
                    .get("criteria")
                    .and_then(Value::as_object)
                    .context("choice criteria must be an ordered object")?;
                ensure!(!criteria.is_empty(), "choice needs at least one option");
                let mut labels = Vec::new();
                let mut texts = Vec::new();
                for (label, desc) in criteria {
                    let desc = desc
                        .as_str()
                        .context("choice descriptions must be strings")?;
                    labels.push(label.clone());
                    texts.push(if desc.trim().is_empty() {
                        label.clone()
                    } else {
                        format!("{label}: {desc}")
                    });
                }
                (labels, texts)
            }
            "score" => {
                let levels = obj
                    .get("criteria")
                    .and_then(Value::as_array)
                    .context("score criteria must be an array")?;
                ensure!(levels.len() >= 2, "score needs at least two levels");
                let labels = levels
                    .iter()
                    .map(|v| {
                        v.as_str()
                            .map(str::to_owned)
                            .context("score levels must be strings")
                    })
                    .collect::<Result<Vec<_>>>()?;
                ensure!(
                    labels
                        .iter()
                        .collect::<std::collections::HashSet<_>>()
                        .len()
                        == labels.len(),
                    "score levels must be distinct"
                );
                (labels.clone(), labels)
            }
            "bool" => {
                let label = |key, fallback: &str| -> Result<String> {
                    match obj.get(key) {
                        Some(v) => Ok(v.as_str().context("bool labels must be strings")?.into()),
                        None => Ok(fallback.into()),
                    }
                };
                let labels = vec![
                    label("false_label", "いいえ")?,
                    label("true_label", "はい")?,
                ];
                ensure!(
                    labels[0].trim() != labels[1].trim(),
                    "bool labels must differ"
                );
                (labels.clone(), labels)
            }
            _ => bail!("unsupported type"),
        };
        ensure!(
            labels.iter().all(|s| !s.trim().is_empty()),
            "labels must not be blank"
        );
        Ok(Self {
            kind: kind.into(),
            instructions,
            labels,
            texts,
        })
    }

    pub fn labels(&self) -> &[String] {
        &self.labels
    }
    pub fn kind(&self) -> &str {
        &self.kind
    }

    pub(crate) fn answer(&self, probs: &[f64]) -> Value {
        let rounded = |p: f64| (p * 10000.0).round_ties_even() / 10000.0;
        let mut entry = json!({"type": self.kind});
        // Python/NumPy argmax chooses the first equal maximum.
        let best = probs
            .iter()
            .enumerate()
            .fold(0, |best, (i, p)| if *p > probs[best] { i } else { best });
        match self.kind.as_str() {
            "bool" => {
                entry["noul"] = json!(rounded(probs[1]));
            }
            "score" => {
                entry["score"] = json!(probs
                    .iter()
                    .enumerate()
                    .map(|(i, p)| i as f64 * p)
                    .sum::<f64>());
                entry["probabilities"] = Value::Object(
                    probs
                        .iter()
                        .enumerate()
                        .map(|(i, p)| (i.to_string(), json!(rounded(*p))))
                        .collect(),
                );
                entry["legend"] = Value::Object(
                    self.labels
                        .iter()
                        .enumerate()
                        .map(|(i, s)| (i.to_string(), json!(s)))
                        .collect(),
                );
            }
            _ => {
                entry["choice"] = json!(self.labels[best]);
                entry["probabilities"] = Value::Object(
                    self.labels
                        .iter()
                        .zip(probs)
                        .map(|(s, p)| (s.clone(), json!(rounded(*p))))
                        .collect::<Map<_, _>>(),
                );
            }
        }
        if self.kind != "bool" {
            entry["confidence"] = json!(rounded(probs[best]));
        }
        entry
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn option_order_and_literal_mask_are_preserved() -> Result<()> {
        let q = Question::from_json(&serde_json::from_str(
            r#"{"type":"choice","instructions":"分類","criteria":{"z":"<mask>","a":""}}"#,
        )?)?;
        assert_eq!(q.labels(), ["z", "a"]);
        assert_eq!(q.texts, ["z: <mask>", "a"]);
        assert_eq!(q.answer(&[0.5, 0.5])["choice"], "z");
        Ok(())
    }
    #[test]
    fn invalid_questions_are_rejected() {
        for value in [
            json!({"type":"choice","instructions":" ","criteria":{"x":""}}),
            json!({"type":"score","instructions":"Q","criteria":["a","a"]}),
            json!({"type":"score","instructions":"Q","criteria":["a"]}),
            json!({"type":"bool","instructions":"Q","false_label":"same","true_label":"same"}),
            json!({"type":"choice","instructions":"Q","criteria":{}}),
            json!({"type":"bool","instructions":"Q","unknown":true}),
        ] {
            assert!(Question::from_json(&value).is_err(), "accepted {value}");
        }
    }
    #[test]
    fn noul_is_bool_alias() -> Result<()> {
        let q = Question::from_json(&json!({"type":"noul","instructions":"Q"}))?;
        assert_eq!(q.kind(), "bool");
        assert_eq!(q.labels(), ["いいえ", "はい"]);
        assert_eq!(q.answer(&[0.25, 0.75]), json!({"type":"bool","noul":0.75}));
        Ok(())
    }
}
