use anyhow::Result;
use serde_json::json;

fn main() -> Result<()> {
    // Set an absolute path at build time. No model file is opened at runtime.
    let model = sokudan::Sokudan::from_gguf_bytes(include_bytes!(env!("SOKUDAN_GGUF")))?;
    let output = model.predict("先月の請求で同じ金額が二回引き落とされています。至急ご確認ください。", &json!({
        "department": {"type":"choice","instructions":"この問い合わせはどの部署が担当すべきか",
            "criteria":{"請求":"支払い・返金","技術":"不具合・障害","営業":"料金・新規契約","その他":"上記以外"}}
    }))?;
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}
