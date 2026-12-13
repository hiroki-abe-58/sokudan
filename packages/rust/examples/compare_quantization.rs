//! Compare F32/Q8_0 on the unchanged bench_ja schema; no training or threshold fitting.
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use sokudan::{Question, Sokudan};
use std::{
    io::{BufRead, BufReader},
    time::Instant,
};

fn argmax(p: &[f64]) -> usize {
    p.iter().enumerate().fold(
        0,
        |best, (i, value)| if *value > p[best] { i } else { best },
    )
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() == 4,
        "usage: compare_quantization F32.gguf Q8_0.gguf BENCH.jsonl REPORT.json"
    );
    let models = [
        Sokudan::from_gguf(&args[0])?.without_calibration(),
        Sokudan::from_gguf(&args[1])?.without_calibration(),
    ];
    // sokudan.eval.bench_ja.bench_questions(), including the full descriptions.
    let questions = json!({
        "department":{"type":"choice","instructions":"この問い合わせはどの部署が担当すべきか",
            "criteria":{"請求":"支払い・返金・請求書・料金の二重引き落としなど金銭処理に関するもの",
            "技術":"不具合・障害・エラー・ログイン不能など製品が動かないことに関するもの",
            "営業":"料金プラン・新規契約・見積もり・増席など購入判断に関するもの",
            "その他":"上のどれにも当てはまらない一般的な連絡"}},
        "urgency":{"type":"score","instructions":"この依頼の緊急度は",
            "criteria":["急がない","早めに","業務が止まっている"]},
        "churn":{"type":"noul","instructions":"送信者は解約・契約終了を示唆しているか"}
    });
    let prepared = questions
        .as_object()
        .unwrap()
        .iter()
        .map(|(id, q)| Ok((id, Question::from_json(q)?)))
        .collect::<Result<Vec<_>>>()?;
    let mut correct = [[0usize; 3]; 2];
    let mut rps = [0.0; 2];
    let mut elapsed = [0.0; 2];
    let mut changed = [0usize; 3];
    let mut max_delta = [0.0f64; 3];
    let mut total_delta = [0.0f64; 3];
    let mut n = 0usize;
    for line in BufReader::new(std::fs::File::open(&args[2])?).lines() {
        let row: Value = serde_json::from_str(&line?)?;
        let state = row["state"].as_str().context("missing state")?;
        for (j, (id, q)) in prepared.iter().enumerate() {
            let gold = match id.as_str() {
                "department" => q
                    .labels()
                    .iter()
                    .position(|s| Some(s.as_str()) == row[*id].as_str())
                    .context("invalid department label")?,
                "urgency" => row[*id].as_u64().context("invalid urgency")? as usize,
                _ => usize::from(row[*id].as_bool().context("invalid churn")?),
            };
            let mut outputs = Vec::new();
            for (m, model) in models.iter().enumerate() {
                let start = Instant::now();
                let p = model.probabilities(state, q)?;
                elapsed[m] += start.elapsed().as_secs_f64();
                let prediction = if j == 2 {
                    usize::from(p[1] >= 0.5)
                } else {
                    argmax(&p)
                };
                correct[m][j] += usize::from(prediction == gold);
                if j == 1 {
                    let mut cdf = 0.0;
                    for (k, prob) in p.iter().take(p.len() - 1).enumerate() {
                        cdf += prob;
                        let gold_cdf = if gold <= k { 1.0 } else { 0.0 };
                        rps[m] += (cdf - gold_cdf).powi(2) / (p.len() - 1) as f64;
                    }
                }
                outputs.push(p);
            }
            changed[j] += usize::from(argmax(&outputs[0]) != argmax(&outputs[1]));
            for (a, b) in outputs[0].iter().zip(&outputs[1]) {
                let delta = (a - b).abs();
                max_delta[j] = max_delta[j].max(delta);
                total_delta[j] += delta / outputs[0].len() as f64;
            }
        }
        n += 1;
        if n.is_multiple_of(25) {
            eprintln!("compared {n} states");
        }
    }
    ensure!(n > 0, "empty benchmark");
    let metrics: Vec<_> = (0..2)
        .map(|m| {
            json!({"file":args[m],
        "bytes":std::fs::metadata(&args[m]).map(|m|m.len()).ok(),
        "choice_accuracy":correct[m][0] as f64/n as f64,
        "score_accuracy":correct[m][1] as f64/n as f64,
        "bool_accuracy":correct[m][2] as f64/n as f64,
        "score_rps":rps[m]/n as f64, "seconds":elapsed[m]})
        })
        .collect();
    let report = json!({"states":n,"calibrated":false,"models":metrics,
        "question_order":["department","urgency","churn"],
        "argmax_changes":changed,"max_probability_delta":max_delta,
        "mean_probability_delta":total_delta.map(|d| d/n as f64)});
    std::fs::write(&args[3], serde_json::to_string_pretty(&report)?)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
