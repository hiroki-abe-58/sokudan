use anyhow::{ensure, Result};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(
        args.len() == 4 && matches!(args[3].as_str(), "f32" | "q8_0"),
        "usage: export MODEL_DIRECTORY BACKBONE_CONFIG_JSON OUTPUT.gguf f32|q8_0"
    );
    sokudan::export_gguf(&args[0], &args[1], &args[2], args[3] == "q8_0")?;
    eprintln!(
        "exported {} ({} bytes)",
        args[2],
        std::fs::metadata(&args[2])?.len()
    );
    Ok(())
}
