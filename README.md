# mnn-cli

Build [MNN](https://github.com/alibaba/MNN), convert Hugging Face LLMs, benchmark them and add them to an Android app, with one command: `mnn`.

This is not MNN's own `mnncli`, which downloads and serves already-converted models on a device.

A trimmed, patched copy of MNN ships inside the package, so building needs no MNN checkout and no network. The current version builds the **CPU backend only**.

## Requirements

- Python 3.11+
- `cmake` 3.20+, `ninja`, and a C++ compiler (Linux) or the Xcode command-line tools (macOS)
- `convert`: [`uv`](https://docs.astral.sh/uv/) (recommended) or Python 3.11–3.14. The first run downloads several hundred MB of Python packages.
- Android targets: NDK r27 or newer (`mnn` offers to download r27c) and, for `bench`, `adb`

## Install

```bash
pip install mnn-cli
```

Or from a clone of this repository: `pip install .`

## Use it

Check the toolchain:

```bash
mnn doctor
```

Build the libraries, `llm_demo` and `llm_bench` for this machine:

```bash
mnn build-lib
```

Convert a model (4-bit, memory-mapped by default):

```bash
mnn convert --model Qwen/Qwen3-0.6B
```

Measure prefill and decode speed:

```bash
mnn bench --model-dir ~/.mnn-cli/models/Qwen3-0.6B-low-ram
```

### Android

Build for `arm64-v8a`:

```bash
mnn build-lib --target android
```

Benchmark on a connected phone with USB debugging on (add `--device-id` if there are several):

```bash
mnn bench --target android --model-dir ~/.mnn-cli/models/Qwen3-0.6B-low-ram
```

Add MNN to an existing Android Studio project:

```bash
mnn scaffold --project-dir ./MyAndroidApp --package-name com.example.app
```

`scaffold` writes the libraries, headers, a JNI bridge and `MnnLlmEngine.kt` into the `app` module (`--module` picks another). It never overwrites a file, and it prints the lines to add to `build.gradle.kts`. After rebuilding the libraries, delete the old copies in `jniLibs/` and `cpp/include/` and run it again.

Then, in the app:

```kotlin
// Both calls belong off the main thread.
val engine = MnnLlmEngine.load(File(filesDir, "model"), cacheDir)
engine.generate("Why is the sky blue?").collect { piece -> append(piece) }
engine.close()
```

The model folder is not copied into the app: download it at run time, or push it with `adb` while testing. Each `generate` call is a single turn with no chat history. If you minify the release build, keep `MnnLlmEngine` and `TokenListener`:

```
-keep class com.example.app.MnnLlmEngine { *; }
-keep class com.example.app.TokenListener { *; }
```

## Where things go

Everything lives under `~/.mnn-cli/` (override with `MNN_CLI_HOME`): `build/`, `dist/<target>/`, `models/`, `hf/`, `export-venv/` and `ndk/`.

Targets: `linux-x86_64`, `linux-aarch64`, `macos-arm64`, `macos-x86_64`, `android-arm64-v8a` (or just `android`).

## What has been tested

| | Status |
|---|---|
| Linux x86_64: build, convert, bench | Tested with Qwen3-0.6B |
| Android arm64: build | Tested, 16 KB page alignment checked |
| Android scaffold | A sample app builds; the Kotlin and JNI code runs on a desktop JVM |
| Android: bench and the app **on a phone** | Not tested (`bench` is tested against a fake `adb`) |
| macOS, Linux aarch64 | Not tested |

## Development

```bash
git clone https://github.com/attabeezy/mnn-cli
cd mnn-cli
pip install -e ".[dev]"
```

```bash
pytest
```

MNN is updated with `scripts/sync-mnn.sh`; see [vendor/README.md](https://github.com/attabeezy/mnn-cli/blob/main/vendor/README.md). mnn-cli is MIT-licensed ([LICENSE](https://github.com/attabeezy/mnn-cli/blob/main/LICENSE)); the vendored MNN is Apache-2.0 ([vendor/mnn/LICENSE.txt](https://github.com/attabeezy/mnn-cli/blob/main/vendor/mnn/LICENSE.txt)).
