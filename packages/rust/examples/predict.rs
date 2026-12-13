use anyhow::{Context, Result};
use serde_json::Value;
use std::io::{self, BufRead};

fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .context("usage: predict MODEL.gguf < requests.jsonl")?;
    let model = sokudan::Sokudan::from_gguf(path)?;
    // One load, then any number of requests. This is also a library call in a GUI/Rig tool.
    for line in io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line?)?;
        let state = request
            .get("state")
            .and_then(Value::as_str)
            .context("state must be a string")?;
        println!("{}", model.predict(state, &request["questions"])?);
    }
    Ok(())
}
