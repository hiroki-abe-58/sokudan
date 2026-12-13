# Rust / Candle 検証記録

2026-12-13。macOS 15.6.1 / arm64、Rust 1.96.0、Candle 0.11.1。
元のコードは `eccded37532d8a9afe5d6715ab62231a24366e65`。
モデルは公開 v0.2 の `model.safetensors`
（SHA-256 `8750a833b3faa537a39709b8377b82a096286f040d78bb1915b82d9d101b5965`）。

## 型チェック・lint・単体テスト

リポジトリルートから:

```sh
cargo fmt --manifest-path packages/rust/Cargo.toml --check
cargo check --locked --offline --all-targets --all-features --manifest-path packages/rust/Cargo.toml
cargo clippy --locked --offline --all-targets --all-features --manifest-path packages/rust/Cargo.toml -- -D warnings
cargo test --locked --offline --all-features --manifest-path packages/rust/Cargo.toml
git diff --check
```

結果: 全コマンド exit 0。`10 passed; 0 failed; 0 ignored`。
入力順序3種類、state 切り詰め、選択肢順序、noul 別名、不正スキーマ、
PyTorch の ordinal head fixture（K=2,3,6,4,5）、不正な温度とファイル、
必須重みの欠落、非対応設定、F32 / Q8_0 の GGUF 往復とメモリからの推論を確認。
小さなモデルの往復テストはダウンロード不要で、CIでも実行します。

## 公開モデルの PyTorch との一致

```sh
cargo run --release --locked --offline --manifest-path packages/rust/Cargo.toml --example verify -- MODEL_DIRECTORY BACKBONE_CONFIG_JSON
cargo run --release --locked --offline --manifest-path packages/rust/Cargo.toml --example verify -- runs/candle/sokudan-f32.gguf
```

どちらも exit 0:

```text
encoding: 9 Python golden cases matched exactly
calibrated predictions: 2 states x 3 question types matched (atol=2e-4)
raw probabilities: max absolute error 0.00000012 (atol=1e-4)
```

既存の `tests/fixtures/joint_golden.json` と `mlx_parity.json` に保存された
Python/PyTorch 出力を比較対象にしています。今回 PyTorch の再推論はしていません。
すべての入力で完全一致するという保証ではありません。

## 生成した GGUF

| 形式 | サイズ（bytes） | SHA-256 |
|---|---:|---|
| F32 | 1,265,189,248 | `85bc363b0749640f305a2328b6af21f24d08689e9e764cfe1936eec95ea3e1ec` |
| Q8_0 | 341,131,648 | `a7b73c1bff3da74e91f67f3408be8986f40fdf2e64064654ad39ab52ca3ef0c6` |

トークナイザー等も含むサイズ。Q8_0 は F32 の約27%です。
このハッシュは今回生成したファイルの識別用で、メタデータのシリアライズが変わると
同一のモデル重みでもファイル全体のハッシュは変わります。

## Q8_0 の精度差（bench_ja 全300件）

`sokudan.eval.bench_ja.bench_questions()` と同じスキーマで、F32 と Q8_0 を
各300文書×3問評価しました。どちらも温度補正なし。閾値調整や再学習はしていません。

```sh
RAYON_NUM_THREADS=4 packages/rust/target/release/examples/compare_quantization runs/candle/sokudan-f32.gguf runs/candle/sokudan-q8_0.gguf data/bench_ja.jsonl runs/candle/quantization-report.json
```

exit 0、`compared 300 states`。数値全体: [candle_quantization.json](data/candle_quantization.json)。

| 指標 | F32 | Q8_0 |
|---|---:|---:|
| choice 正解率 | 0.8800（264/300） | 0.8767（263/300） |
| score 正解率 | 0.8167（245/300） | 0.8100（243/300） |
| bool 正解率（閾値0.5） | 0.7800（234/300） | 0.7733（232/300） |
| score RPS（小さいほど良い） | 0.07450944 | 0.07466879 |

F32 は既存の PyTorch / MLX の公表指標と表示精度の範囲で一致しました。
Q8_0 により argmax が変わったのは choice 1件、score 2件、bool 2件。
正解数は、それぞれ1件・2件・2件減りました。

| 確率の絶対差 | choice | score | bool |
|---|---:|---:|---:|
| 全文書・全選択肢の平均 | 0.000957 | 0.003249 | 0.003272 |
| 最大 | 0.053899 | 0.033655 | 0.115877 |

**Q8_0 は F32 と同等とは扱いません。** 特に閾値を使う用途では、この程度の確率変化も
判断を変え得ます。F32 を一致確認の基準とし、Q8_0 はサイズを優先する実験的な選択肢です。
別データでの一般化、Q8_0 に対する bool 温度の適合性は未確認です。

## Rig と単一バイナリ

```sh
cargo run --release --locked --offline --manifest-path packages/rust/Cargo.toml --features rig --example rig_tool -- runs/candle/sokudan-q8_0.gguf
```

exit 0。Rig 0.44.0 の `PortableTool` で `route_inquiry` を呼び、
「先月の請求で同じ金額が二回引き落とされています。至急ご確認ください。」に対して
`choice: 請求`、`confidence: 0.9984` を返しました。LLM provider は使用していません。

埋め込みサンプルも `SOKUDAN_GGUF` に Q8_0 の絶対パスを渡してビルドし、
モデルファイルを置いていない `/private/tmp` を作業ディレクトリにして起動しました。
同じ `請求 / 0.9984` を返し、exit 0。実行時のモデル読み込みは `include_bytes!` のみです。
`otool -L` では `libiconv.2.dylib` と `libSystem.B.dylib` のみで、Python / libtorch の
共有ライブラリ依存はありませんでした。

## Windowsでの追加検証

Windows x64 / MSVC / Rust 1.96.0 でも、同じ実装コミット `c43d1aa` の
型チェック・lint・全10テスト・releaseビルド・F32 golden検証・Rig呼び出し・
モデル内蔵exeの単体起動を確認しました。Rustソースの修正は不要でした。
コマンドと実測値は [Windows実機検証記録](rust-validation-windows.md) を参照してください。

Windowsでの300件の正解数（choice / score / bool）は、F32が264 / 245 / 234、
Q8_0が262 / 243 / 233でした。F32の集計値はMacと一致しますが、Q8_0は異なります。
各環境で変換したGGUFを使った比較のため、量子化時と推論時の差の原因は切り分けていません。
集計値の一致だけで、個々の入力の予測が環境間で一致するとは判断できません。

Windowsのexeは `VCRUNTIME140.dll` とWindows/UCRTに依存します。
モデルファイルなしの起動は確認済みですが、MSVCランタイムのない新規Windows環境と
ネットワーク遮断状態での試験は未実施です。

## 未確認の範囲

Linuxの実機ではまだ実行していません。
3 OS の型チェック・lint・単体テストの CI を追加していますが、この記録時点では未実行です。
公開 GGUF の配布、crates.io 公開、GPU 対応は含みません。
CPU 時間は他のビルド・検証と同時に測っているため、速度比較の根拠には使いません。
