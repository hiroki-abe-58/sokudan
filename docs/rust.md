# Rust / Candle でサーバーなしの組み込み推論

`packages/rust` は sokudan の CPU 推論ライブラリです。アプリの同じプロセス内で
`choice` / `score` / `bool`（`noul`）を評価します。実行時に Python、HTTP サーバー、
モデルダウンロード、API キーは不要です。モデルは事前に用意してください。

実装は **実験的** です。crates.io と GGUF モデルの公開リリースはまだありません。
既存の Python API / モデル重みは変更していません。

## できること

- 既存の `model.safetensors` から CPU / F32 で推論。
- 重み・トークナイザー・エンコーダー設定・bool の温度を **1つの GGUF** に格納。
- F32 と Q8_0 を出力。Q8_0 は埋め込みを含む backbone の行列だけを量子化し、
  判定ヘッドと LayerNorm は F32 のまま保持。Candle の量子化演算を使用します。
- `from_gguf_bytes(include_bytes!(...))` でモデルも実行ファイルに埋め込み。
- Rig の `PortableTool` からローカル呼び出しする実行可能なサンプル。

GGUF は保存形式です。このファイルは **sokudan 専用のスキーマ**
（`general.architecture=sokudan`、`sokudan.bundle_version=1`）を使います。
llama.cpp / Ollama / 汎用 GGUF ローダーでそのまま動くという意味ではありません。

既存 Python 版との数値一致を優先する場合は **F32** を使ってください。
Q8_0 は配布サイズを抑えるための実験的な選択肢です。確率や判定は変わり得るため、
[量子化の検証結果](rust-validation.md)と実際の用途での評価を確認してください。
WindowsとMacでそれぞれ変換・推論したQ8_0にも判定の差があり、原因は未特定です。

## モデルの準備（オンラインで一度だけ）

Rust と Cargo を用意します。今回の検証は Rust 1.96.0、Candle 0.11.1、
Rig サンプルは Rig 0.44.0 です。ライブラリ自体は Rig に依存せず、`rig` feature は
サンプルをビルドするときだけ必要です。
固定したRig 0.44.0にはRust 1.95.0以上が必要です。WindowsのRust 1.92.0では
全featureのcheckが失敗し、`cargo +1.96.0 ...` で検証しました。

次のコマンドはリポジトリのルートで実行します。[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)
の `hf` は取得時のみ使用します。既にローカルにファイルがあれば再取得不要です。

```sh
hf download GeneLab/sokudan-ja-310m model.safetensors config.json tokenizer.json tokenizer_config.json calibration.json --revision 5f91a0d962b45df1794cfadff008a4da88a67a53 --local-dir models/sokudan
hf download sbintuitions/modernbert-ja-310m config.json --revision 77675fc96a7e445e982e2ba90246b816efc74ec6 --local-dir models/backbone
```

元モデルの `config.json` と backbone の `config.json` は別物です。
backbone の重みを追加でダウンロードする必要はありません。

```sh
cargo run --release --locked --manifest-path packages/rust/Cargo.toml --example export -- models/sokudan models/backbone/config.json sokudan-f32.gguf f32
cargo run --release --locked --manifest-path packages/rust/Cargo.toml --example export -- models/sokudan models/backbone/config.json sokudan-q8_0.gguf q8_0
```

既存ファイルを上書きしないので、出力先には未使用のファイル名を指定してください。
変換・ビルド時は元モデル、出力モデル、ビルド成果物に十分な空き容量とメモリが必要です。
依存クレート取得後は Cargo に `--offline` を付けて変換・実行できます。

## アプリから呼ぶ

まだ crates.io へ公開していないため、ローカルの checkout を参照します。
Cargo.toml の `path` はアプリの Cargo.toml からの相対パスです。

```toml
[dependencies]
sokudan = { path = "../sokudan/packages/rust" }
serde_json = "1"
anyhow = "1"
```

```rust
use serde_json::json;
use sokudan::Sokudan;

fn main() -> anyhow::Result<()> {
    let model = Sokudan::from_gguf("sokudan-f32.gguf")?;
    let answer = model.predict("請求が二重になっています。", &json!({
        "department": {
            "type": "choice",
            "instructions": "この問い合わせはどの部署が担当すべきか",
            "criteria": {
                "請求": "支払い・返金",
                "技術": "不具合・障害",
                "営業": "料金・新規契約",
                "その他": "上記以外"
            }
        }
    }))?;
    println!("{}", answer["answers"]["department"]["choice"]);
    Ok(())
}
```

`Sokudan` は一度ロードして使い回します。`predict` の出力は Python の
`agent.predict` と同じ回答形です。HTTP `/v1/systemone` の追加の wire 変換は含みません。
state は文字列のみ。質問と選択肢の順序を保持し、質問ごとに1回推論します。

bool は同梱の `calibration.json` の温度を既定で適用。choice / score は未補正です。
`model.without_calibration()` で無効化でき、`probabilities` は丸め前の値を返します。

## Rig

```sh
cargo run --release --locked --manifest-path packages/rust/Cargo.toml --features rig --example rig_tool -- sokudan-q8_0.gguf
```

[`rig_tool.rs`](../packages/rust/examples/rig_tool.rs) は Rig 0.44.0 の `PortableTool`
を実装し、ツール呼び出し自体をオフライン実行します。CPU 推論は `spawn_blocking` へ渡すため、
非同期ランタイムのスレッドを占有しません。アプリの routing schema はツール側で固定しています。
LLM エージェント全体もオフラインにする場合は、別途ローカルの LLM を選んでください。

## モデルを実行ファイルに埋め込む

最小サンプルは [`examples/embedded`](../packages/rust/examples/embedded) です。
`SOKUDAN_GGUF` は **ビルド時のみ**使います。実行時の環境変数やモデルファイルは不要です。

macOS / Linux（リポジトリルートから）:

```sh
SOKUDAN_GGUF="$PWD/sokudan-q8_0.gguf" cargo build --release --locked --manifest-path packages/rust/examples/embedded/Cargo.toml
./packages/rust/examples/embedded/target/release/sokudan-embedded-example
```

Windows PowerShell:

```powershell
$env:SOKUDAN_GGUF = (Resolve-Path .\sokudan-q8_0.gguf).Path
cargo build --release --locked --manifest-path packages/rust/examples/embedded/Cargo.toml
.\packages\rust\examples\embedded\target\release\sokudan-embedded-example.exe
```

Windows の exe は Windows 用の Rust ツールチェーンでビルドします。
Windows x64 / MSVCで、モデルファイルを置かずにexeだけで起動できることを
[実機確認済み](rust-validation-windows.md)です。ただし生成したexeは
`VCRUNTIME140.dll` とWindows/UCRTに依存するため、互換性のあるMSVCランタイムが必要です。
ランタイム未導入の新規Windows環境と、ネットワーク遮断状態での試験は未実施です。
モデルのサイズだけ実行ファイルも大きくなります。`from_gguf_bytes` はゼロコピーではなく、
Candle の重み領域へロードします。モデル更新時に exe を作り直したくない場合は、
exe と GGUF を同じ配布物にまとめて `from_gguf` で読み込んでください。
配布時は Apache-2.0 の LICENSE / NOTICE と、backbone の MIT 表記を引き継いでください。

## 検証

```sh
cargo fmt --manifest-path packages/rust/Cargo.toml --check
cargo check --locked --all-targets --all-features --manifest-path packages/rust/Cargo.toml
cargo clippy --locked --all-targets --all-features --manifest-path packages/rust/Cargo.toml -- -D warnings
cargo test --locked --all-features --manifest-path packages/rust/Cargo.toml
cargo run --release --locked --manifest-path packages/rust/Cargo.toml --example verify -- sokudan-f32.gguf
cargo run --release --locked --manifest-path packages/rust/Cargo.toml --example compare_quantization -- sokudan-f32.gguf sokudan-q8_0.gguf data/bench_ja.jsonl quantization-report.json
```

`verify` は既存の Python/PyTorch golden fixture を使い、入力9ケースを完全一致、
公開モデルの2文書×3種類の回答を許容差内で検証します。Q8_0 に F32 の完全一致を要求する
テストではありません。量子化差は `compare_quantization` で別に測ります。

macOS / Linux / Windows の型チェック・lint・単体テストを実行する CI を追加しています。
実測結果と実際に確認したプラットフォームは [検証記録](rust-validation.md) を参照してください。

## 対応範囲

- 公開中の joint ModernBERT-ja-310m。question_first / state_first / sandwich の入力処理。
- 最大1024トークン。超過する state は末尾を切り、usage に記録。質問・選択肢は切らずエラー。
- CPU のみ。Metal / CUDA、Python のバッチ処理、order_marginalize、学習、separate モデルは未対応。
- GPU 最適化の代替ではありません。通常の attention 行列を構築し、質問単位で実行します。
- Q8_0 の確率は F32 と異なります。用途に応じて評価し、元の bool 温度も再検証してください。
- モデル自身の既知の制約（日本語中心、その他の過少選択、長文・位置への感度）は変わりません。
