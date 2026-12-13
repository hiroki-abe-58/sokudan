# Native Windows Rust / Candle validation

Date: 2026-12-13 (JST). This is a native Windows run, not WSL.

## Source and environment

- Independent checkout: `work/sokudan-windows-20261213`, branch `windows-validation`.
- HEAD: `c43d1aa4787608a4687ecedb8d1cd1c4d788446a`.
- Git bundle: 45,929 bytes; SHA256 `69cddb8456080c2b548fe7a34fe1d36aa414b2018460fb9b95f9867ea8f5fba6`.
- Bundle prerequisite: `eccded37532d8a9afe5d6715ab62231a24366e65`; `git bundle verify` exit 0.
- Windows 11 Pro, version 10.0.26300, x64.
- Intel Core Ultra 9 285K, 24 cores / 24 logical processors.
- At environment capture: 66,469,828 KiB total memory, 48,392,532 KiB free; 842,402,582,528 bytes free on C:.
- Rust 1.96.0 (`ac68faa20c58cbccd01ee7208bf3b6e93a7d7f96`), target `x86_64-pc-windows-msvc`, LLVM 22.1.2.
- Visual Studio 2022 Build Tools, MSVC tools 14.44.35207; linker 14.44.35222.0.
- `CARGO_BUILD_JOBS=4`, `RAYON_NUM_THREADS=4` for validation.
- Existing jobs were not stopped. No Python inference or LLM provider/API was used.

The existing default Rust 1.92.0 passed fmt but the first check exited 1: fixed Rig 0.44.0 requires Rust >=1.95.0. Official Rust 1.96.0 was installed alongside the default and selected explicitly with `+1.96.0`. Dependencies and lockfiles were not downgraded. The default toolchain was not changed.

## Evidence and commands

`validation-windows/*.json` records each validation command, arguments, exit code, start time, and elapsed wall time. Corresponding `.log` files contain stdout/stderr. The scripts used are delivered alongside these records. Commands run from the repository root unless explicitly stated otherwise.

```powershell
$env:CARGO_BUILD_JOBS='4'
$env:RAYON_NUM_THREADS='4'
cargo +1.96.0 fmt --manifest-path packages/rust/Cargo.toml --check
cargo +1.96.0 check --locked --all-targets --all-features --manifest-path packages/rust/Cargo.toml
cargo +1.96.0 clippy --locked --offline --all-targets --all-features --manifest-path packages/rust/Cargo.toml -- -D warnings
cargo +1.96.0 test --locked --offline --all-features --manifest-path packages/rust/Cargo.toml
cargo +1.96.0 build --release --locked --offline --all-features --examples --manifest-path packages/rust/Cargo.toml
```

Fmt/check/clippy/test passed with exit 0. Unit tests: **10 passed; 0 failed; 0 ignored**. There were no doc tests.

## Public model provenance

Downloaded only the five requested files from `GeneLab/sokudan-ja-310m` at revision `5f91a0d962b45df1794cfadff008a4da88a67a53`, and `config.json` from `sbintuitions/modernbert-ja-310m` at revision `77675fc96a7e445e982e2ba90246b816efc74ec6`.

The source weights match SHA256 `8750a833b3faa537a39709b8377b82a096286f040d78bb1915b82d9d101b5965`. File URLs, sizes and hashes are recorded in `validation-windows/downloads.json`.

## Public-model and application validation

All examples built in release mode with all features, exit 0. The generated native executables were then called directly:

```powershell
packages/rust/target/release/examples/verify.exe models/sokudan models/backbone/config.json
packages/rust/target/release/examples/export.exe models/sokudan models/backbone/config.json sokudan-f32.gguf f32
packages/rust/target/release/examples/export.exe models/sokudan models/backbone/config.json sokudan-q8_0.gguf q8_0
packages/rust/target/release/examples/verify.exe sokudan-f32.gguf
packages/rust/target/release/examples/rig_tool.exe sokudan-q8_0.gguf
```

Each command exited 0. Both verify runs matched all nine encoding cases exactly and calibrated predictions for two states x three question types within `atol=2e-4`. Raw probability maximum absolute error was 0.00000012 for safetensors and 0.00000018 for F32 GGUF (`atol=1e-4`). These are recorded golden fixtures, not newly run Python predictions. Q8_0 was not tested against F32's exact parity requirement.

| Artifact | Bytes | SHA256 |
|---|---:|---|
| `sokudan-f32.gguf` | 1,265,189,312 | `e3783dd9e2ac80ff92c13b0ca9eb54667ca004f6297fd7ad613b36b5988bc42d` |
| `sokudan-q8_0.gguf` | 341,131,712 | `9b364e393ddeb295239cd6c73132d051e7dc52d72d36ef7e860250c726416fe8` |
| `sokudan-embedded-example.exe` | 347,614,720 | `10de5101af968ca1e4d4490d77699979ede80ac4924a248f1cf454d38d68af09` |

These GGUF files are each 64 bytes larger than the Mac report's files; their hashes are different. GGUF byte identity is not asserted. F32 semantic parity passed as above; Q8 numeric differences are measured separately below.

Rig 0.44.0 registered and invoked `route_inquiry` locally on CPU. Result: `choice: 請求`, `confidence: 0.9983`; exit 0. Mac's recorded Q8 example was 0.9984, so bitwise or rounded-probability equality across platforms is not claimed.

## Embedded standalone executable

```powershell
$env:SOKUDAN_GGUF=(Resolve-Path sokudan-q8_0.gguf).Path
cargo +1.96.0 build --release --locked --manifest-path packages/rust/examples/embedded/Cargo.toml --target-dir packages/rust/target
```

Build exit 0. The executable was copied into the newly created `validation-windows/standalone` directory. `SOKUDAN_GGUF` was removed, and the executable was invoked from that directory. The directory contained **only the executable**, with no model file. Execution exited 0 and returned `請求 / 0.9983`. The program uses `include_bytes!` / `from_gguf_bytes`; it did not need Python or an inference service.

`dumpbin /DEPENDENTS` exited 0. Its direct imports were `kernel32.dll`, `bcryptprimitives.dll`, `api-ms-win-core-synch-l1-2-0.dll`, `KERNEL32.dll`, `ntdll.dll`, **`VCRUNTIME140.dll`**, and UCRT API sets for math/runtime/stdio/locale/heap. There are no Python/libtorch direct imports. This executable still requires the compatible MSVC runtime and Windows/UCRT components; this is not a claim of a fully statically linked executable. No fresh-Windows-without-VC-runtime test was performed.

## Quantization comparison

The unchanged public benchmark `data/bench_ja.jsonl` completed all **300 states x 3 questions x 2 models**, exit 0. Calibration was disabled for both models, as in the Mac reference. No training, threshold fitting or tolerance change was performed.

```powershell
packages/rust/target/release/examples/compare_quantization.exe sokudan-f32.gguf sokudan-q8_0.gguf data/bench_ja.jsonl validation-windows/quantization-report.json
```

| Platform / model | Department correct / 300 | Urgency correct / 300 | Churn correct / 300 | Urgency RPS | Measured inference seconds |
|---|---:|---:|---:|---:|---:|
| Windows F32 | 264 (88.00%) | 245 (81.67%) | 234 (78.00%) | 0.0745094792 | 312.269 |
| Windows Q8_0 | 262 (87.33%) | 243 (81.00%) | 233 (77.67%) | 0.0745700746 | 280.229 |
| Mac F32 reference | 264 (88.00%) | 245 (81.67%) | 234 (78.00%) | 0.0745094404 | 354.002 |
| Mac Q8_0 reference | 263 (87.67%) | 243 (81.00%) | 232 (77.33%) | 0.0746687908 | 259.034 |

Windows total command wall time was 594.412 seconds. Inference timings sum individual calls, excluding model loading; they do not establish isolated hardware speed differences.

The next table measures Q8_0 against F32 **within each platform**, not pairwise Windows-versus-Mac probabilities. Columns follow department / urgency / churn.

| Metric | Windows | Mac reference |
|---|---|---|
| Argmax changes / 300 | 2 / 2 / 3 | 1 / 2 / 2 |
| Maximum absolute probability difference | 0.159715 / 0.065912 / 0.169017 | 0.053899 / 0.033655 / 0.115877 |
| Mean absolute probability difference | 0.002061 / 0.006130 / 0.005529 | 0.000957 / 0.003249 / 0.003272 |

F32 aggregate correct counts match the Mac reference. Windows Q8_0 has one fewer correct department prediction and one more correct churn prediction than Mac Q8_0; urgency is equal. Q8_0 is therefore operational on Windows but is **not numerically interchangeable** with F32 or the Mac Q8_0 export. The cause of the cross-platform Q8 differences was not isolated in this validation. Aggregate counts do not prove per-case cross-platform prediction agreement.

Full precision results: `validation-windows/quantization-report.json`. Mac reference: `docs/data/candle_quantization.json` at the pinned source HEAD (also copied into the evidence ZIP).

## Source changes and delivery

No Rust source, Cargo lockfile, fixtures, benchmark, tolerances or test selection were changed. The only added document is this report. `windows-validation.patch` in the evidence ZIP adds this document to the pinned source revision.

The evidence ZIP includes command metadata/logs, environment and artifact hashes, benchmark results, the Mac comparison reference, and the exact validation/download/packaging scripts. It excludes the large public weights, GGUFs and executable; those remain at the paths above in the independent checkout. ZIP entries are checked against the included SHA256 manifest before delivery.

## Limits

Network access was not blocked at OS level, and this is not a network-isolation test. No security or other jobs' network settings were changed. Timings include other system activity and are not an isolated CPU comparison with macOS. Quantized probabilities need not match F32. No tolerances were relaxed and no tests were skipped.

## Evidence receipt on macOS

The delivered archive `sokudan-windows-validation-20261213-v2.zip` has SHA256
`8fc4cf1c2c27c893766e0386d619a1bcf60b18d2da44a3d0923bbbefb170cf29`.
Its CRC check and all 46 entries in `SHA256SUMS.json` passed on receipt; all 14
validation command records listed above have exit code 0. The Mac comparison
reference matches the repository JSON values exactly (CRLF versus LF only).
The Windows runs were not repeated on the receiving Mac.

The `validation-windows/` and `scripts/` paths above refer to files in that evidence
archive, which does not contain the large binaries. The benchmark JSON is also
available in this repository as [candle_quantization_windows.json](data/candle_quantization_windows.json).
