//! Run a Rig tool locally, with no provider, server, API key or network request.
use anyhow::{Context, Result};
use rig_core::tool::{tool_definition, PortableTool};
use serde::Deserialize;
use serde_json::{json, Value};
use sokudan::Sokudan;
use std::{io, sync::Arc};

#[derive(Deserialize)]
struct Arguments {
    state: String,
}

// Keep the application's routing schema fixed; the tool caller supplies only text.
struct RouteInquiry {
    model: Arc<Sokudan>,
}

impl PortableTool for RouteInquiry {
    const NAME: &'static str = "route_inquiry";
    type Args = Arguments;
    type Output = Value;
    type Error = io::Error;

    fn description(&self) -> String {
        "日本語の問い合わせを請求・技術・営業・その他へ分類する".into()
    }
    fn parameters(&self) -> Value {
        json!({"type":"object", "properties":{"state":{"type":"string"}},
            "required":["state"], "additionalProperties":false})
    }
    async fn call(&self, args: Arguments) -> std::result::Result<Value, io::Error> {
        let model = Arc::clone(&self.model);
        tokio::task::spawn_blocking(move || model.predict(&args.state, &json!({
            "department": {"type":"choice", "instructions":"この問い合わせはどの部署が担当すべきか",
                "criteria":{"請求":"支払い・返金","技術":"不具合・障害","営業":"料金・新規契約","その他":"上記以外"}}
        }))).await.map_err(io::Error::other)?.map_err(io::Error::other)
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .context("usage: rig_tool MODEL.gguf")?;
    let tool = RouteInquiry {
        model: Arc::new(Sokudan::from_gguf(path)?),
    };
    eprintln!("registered tool: {}", tool_definition(&tool).name);
    let output = tool
        .call(Arguments {
            state: "先月の請求で同じ金額が二回引き落とされています。至急ご確認ください。".into(),
        })
        .await?;
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}
