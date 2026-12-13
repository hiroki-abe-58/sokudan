use crate::Question;
use anyhow::{anyhow, ensure, Context, Result};
use tokenizers::Tokenizer;

pub(crate) struct Encoder {
    tokenizer: Tokenizer,
    prefix: Vec<u32>,
    separator: Vec<u32>,
    suffix: Vec<u32>,
    mask: u32,
}

#[derive(Debug)]
pub struct Encoded {
    pub input_ids: Vec<u32>,
    pub marker_positions: Vec<u32>,
    pub marker_positions_back: Option<Vec<u32>>,
    pub state_tokens: usize,
    pub state_truncated: bool,
}

impl Encoder {
    pub fn new(json: &str, tokenizer_config: &str) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_bytes(json).map_err(|e| anyhow!(e))?;
        tokenizer.with_truncation(None).map_err(|e| anyhow!(e))?;
        tokenizer.with_padding(None);
        let config: serde_json::Value = serde_json::from_str(tokenizer_config)?;
        let mask = config.get("mask_token").context("missing mask_token")?;
        let mask = mask
            .as_str()
            .or_else(|| mask.get("content").and_then(|v| v.as_str()))
            .context("invalid mask_token")?;
        let mask = tokenizer
            .token_to_id(mask)
            .context("mask_token is not in vocabulary")?;
        let a = tokenizer.encode("a", false).map_err(|e| anyhow!(e))?;
        let b = tokenizer.encode("b", false).map_err(|e| anyhow!(e))?;
        let pair = tokenizer.encode(("a", "b"), true).map_err(|e| anyhow!(e))?;
        let ids = pair.get_ids();
        ensure!(!a.is_empty() && !b.is_empty(), "empty tokenizer sentinels");
        let start = ids
            .windows(a.len())
            .position(|w| w == a.get_ids())
            .context("missing sentinel a")?;
        let end_a = start + a.len();
        let start_b = end_a
            + ids[end_a..]
                .windows(b.len())
                .position(|w| w == b.get_ids())
                .context("missing sentinel b")?;
        Ok(Self {
            tokenizer,
            prefix: ids[..start].to_vec(),
            separator: ids[end_a..start_b].to_vec(),
            suffix: ids[start_b + b.len()..].to_vec(),
            mask,
        })
    }

    pub fn encode(
        &self,
        state: &str,
        question: &Question,
        order: &str,
        max: usize,
    ) -> Result<Encoded> {
        let ids = |s: &str| -> Result<Vec<u32>> {
            Ok(self
                .tokenizer
                .encode(s, false)
                .map_err(|e| anyhow!(e))?
                .get_ids()
                .to_vec())
        };
        let mut block = ids(&question.instructions)?;
        block.extend(&self.separator);
        let mut offsets = Vec::new();
        for text in &question.texts {
            block.extend(ids(text)?);
            offsets.push(block.len() as u32);
            block.push(self.mask);
        }
        let n_blocks = if order == "sandwich" { 2 } else { 1 };
        let overhead =
            self.prefix.len() + n_blocks * (block.len() + self.separator.len()) + self.suffix.len();
        ensure!(
            max > overhead,
            "question leaves no room for state within {max} tokens; markers are never truncated"
        );
        let mut state_ids = ids(state)?;
        let state_truncated = state_ids.len() > max - overhead;
        state_ids.truncate(max - overhead);
        let state_tokens = state_ids.len();
        let mut input_ids = self.prefix.clone();
        let question_start;
        let mut back = None;
        if order == "state_first" {
            input_ids.extend(&state_ids);
            input_ids.extend(&self.separator);
            question_start = input_ids.len();
            input_ids.extend(&block);
        } else {
            question_start = input_ids.len();
            input_ids.extend(&block);
            input_ids.extend(&self.separator);
            input_ids.extend(&state_ids);
            if order == "sandwich" {
                input_ids.extend(&self.separator);
                back = Some(offsets.iter().map(|p| p + input_ids.len() as u32).collect());
                input_ids.extend(&block);
            }
        }
        input_ids.extend(&self.suffix);
        Ok(Encoded {
            input_ids,
            marker_positions: offsets.iter().map(|p| p + question_start as u32).collect(),
            marker_positions_back: back,
            state_tokens,
            state_truncated,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;
    use tokenizers::{
        models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace,
        processors::template::TemplateProcessing,
    };

    pub(crate) fn tokenizer() -> Result<Tokenizer> {
        let vocab = [
            "<unk>", "<s>", "</s>", "<mask>", "a", "b", "Q", "yes", "no", "state",
        ]
        .into_iter()
        .enumerate()
        .map(|(i, s)| (s.to_string(), i as u32))
        .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".into())
            .build()
            .map_err(|e| anyhow!(e))?;
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(Whitespace));
        let template = TemplateProcessing::builder()
            .try_single("<s> $A </s>")
            .map_err(|e| anyhow!(e))?
            .try_pair("<s> $A </s> <s> $B </s>")
            .map_err(|e| anyhow!(e))?
            .special_tokens(vec![("<s>", 1), ("</s>", 2)])
            .build()?;
        tok.with_post_processor(Some(template));
        Ok(tok)
    }
    fn encoder() -> Result<Encoder> {
        Encoder::new(
            &tokenizer()?.to_string(false).map_err(|e| anyhow!(e))?,
            r#"{"mask_token":"<mask>"}"#,
        )
    }
    fn question() -> Result<Question> {
        Question::from_json(
            &json!({"type":"bool","instructions":"Q","false_label":"no","true_label":"yes"}),
        )
    }
    #[test]
    fn all_input_orders_place_the_same_markers() -> Result<()> {
        let enc = encoder()?;
        let q = question()?;
        for (order, ids, markers, back) in [
            (
                "question_first",
                vec![1, 6, 2, 1, 8, 3, 7, 3, 2, 1, 9, 2],
                vec![5, 7],
                None,
            ),
            (
                "state_first",
                vec![1, 9, 2, 1, 6, 2, 1, 8, 3, 7, 3, 2],
                vec![8, 10],
                None,
            ),
            (
                "sandwich",
                vec![
                    1, 6, 2, 1, 8, 3, 7, 3, 2, 1, 9, 2, 1, 6, 2, 1, 8, 3, 7, 3, 2,
                ],
                vec![5, 7],
                Some(vec![17, 19]),
            ),
        ] {
            let actual = enc.encode("state", &q, order, 1024)?;
            assert_eq!(actual.input_ids, ids, "{order}");
            assert_eq!(actual.marker_positions, markers);
            assert_eq!(actual.marker_positions_back, back);
        }
        Ok(())
    }
    #[test]
    fn truncation_preserves_markers_and_reports_state_loss() -> Result<()> {
        let enc = encoder()?;
        let q = question()?;
        let actual = enc.encode("state state state", &q, "question_first", 12)?;
        assert!(actual.state_truncated);
        assert_eq!(actual.state_tokens, 1);
        assert_eq!(actual.marker_positions, vec![5, 7]);
        assert!(enc.encode("state", &q, "question_first", 11).is_err());
        let empty = enc.encode("", &q, "question_first", 12)?;
        assert_eq!(empty.state_tokens, 0);
        assert!(!empty.state_truncated);
        Ok(())
    }
}
