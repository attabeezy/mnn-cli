# mnn-cli: Multi-Platform CLI Tool

## Context

Blueprint (`mnn-cli.txt`) for a Python CLI that automates the MNN framework workflow: building native libs, converting Hugging Face models, benchmarking, and scaffolding Android projects. Broadened from Android-only to support **Linux, macOS, and Android** as first-class targets, with a platform abstraction that makes adding more targets later easy.

Key decisions:
- **Priority platforms**: Linux, macOS, Android
- **`bench` runs locally** on Linux/macOS (not just via ADB)
- **Scaffolding is optional**: Android JNI/Kotlin templates exist, but non-Android targets just get libs + headers
- **Package name**: `mnn-cli`; **command**: `mnn`; **module**: `mnn_cli`
- **Standalone, CPU first**: `mnn-cli` bundles a trimmed copy of [alibaba/MNN](https://github.com/alibaba/MNN) at `vendor/mnn/`, about 75 MB of upstream's 273 MB (23 MB of it is the CPU MVP, 22 MB the model converter, the rest the other backends). It holds the LLM build, the LLM export scripts and `MNNConvert`, plus every compute backend except CUDA, with three local fixes kept as patches. The tool needs no MNN checkout and no network to build. **The MVP builds CPU only** (`cpu` + `arm82`). The other backends (Metal, CoreML, OpenCL, Vulkan, NNAPI, QNN, ...) are vendored and ready, but stay `OFF` in our build flags until a later version turns them on. See `vendor/README.md`.

### How this relates to MNN

`mnn-cli` is a **host-side workflow tool** (build → convert → bench → scaffold) that extends MNN. It takes the essential parts of MNN's work and drives them rather than reimplementing them:

| MNN piece | Path in `vendor/mnn/` | How `mnn-cli` uses it |
|---|---|---|
| CMake build | `CMakeLists.txt` | `build-lib` configures, builds and runs `cmake --install` |
| LLM engine + `llm_demo` / `llm_bench` | `transformers/llm/engine/` | built by `build-lib`, run by `bench` |
| HF → MNN export | `transformers/llm/export/llmexport.py` | run by `convert` in an isolated venv |
| Reference Android JNI | upstream only: `apps/Android/MnnLlmChat/app/src/main/cpp/llm_mnn_jni.cpp`, `llm_session.cpp` | read once as the starting point for our own `scaffold` templates; not vendored |
| `mnncli` (C++, on-device) | upstream only: `apps/mnncli/` | **separate tool, not ours, not vendored.** It downloads, runs and serves already-converted models on the device. The names are close, so docs and `--help` should say plainly that `mnn` builds/converts/benchmarks and `mnncli` serves. |

---

## Directory Layout

```
mnn-cli/                         # this project
├── PLAN.md
├── mnn-cli.txt                  # original blueprint
├── pyproject.toml
├── mnn_cli/
│   ├── __init__.py              # __version__ only
│   ├── cli.py                   # Typer app, all commands
│   ├── platforms/
│   │   ├── __init__.py
│   │   ├── base.py              # Platform ABC + PlatformFactory
│   │   ├── linux.py
│   │   ├── macos.py
│   │   └── android.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── doctor.py
│   │   ├── builder.py
│   │   ├── converter.py
│   │   ├── runner.py            # LocalRunner + AdbRunner
│   │   └── scaffolder.py        # Android only, invoked optionally
│   └── templates/
│       └── android/
│           ├── mnn_jni.cpp.j2
│           ├── MnnLlmEngine.kt.j2
│           └── CMakeLists.txt.j2
├── scripts/
│   └── sync-mnn.sh              # regenerates vendor/mnn from an upstream commit
└── vendor/
    ├── README.md                # what is kept and why, patches, how to update
    ├── patches/                 # our only changes to MNN, applied in order
    │   ├── 0001-linux-gcc16-strict-ansi.patch
    │   ├── 0002-android-16kb-page-alignment.patch
    │   └── 0003-llm-install-rules.patch
    └── mnn/                     # generated, never edited by hand; UPSTREAM records the commit
```

`vendor/mnn/` is plain files committed with the project, not a submodule. Updating means running `scripts/sync-mnn.sh <MNN checkout> <commit>`, rebuilding, and committing the result.

---

## Platform Abstraction (`platforms/base.py`)

Each platform implements this ABC:

```python
class Platform(ABC):
    def info(self) -> PlatformInfo: ...           # os, arch, lib_suffix
    def cmake_flags(...) -> list[str]: ...         # all -D flags for cmake
    def validate_toolchain(self) -> list[str]: ... # problems list (empty = OK)
    def expected_artifacts(self) -> list[str]: ... # installed files to verify
    def bench_runner(self) -> type[BaseRunner]: ...# LocalRunner or AdbRunner
```

`PlatformFactory.detect(target_override)` is the single dispatch point: it reads `sys.platform` + `platform.machine()` and returns the right concrete instance.

### Target IDs

Every target has one ID in the form `{os}-{arch}`. It is the value `--target` accepts, and it names the build output folder `~/.mnn-cli/dist/{target}/`, so `build-lib`, `bench` and `scaffold` always agree on where libs live.

| Target ID | Platform | Notes |
|---|---|---|
| `linux-x86_64` | Linux | |
| `linux-aarch64` | Linux | `MNN_ARM82` is on by default in MNN |
| `macos-arm64` | macOS | Apple Silicon |
| `macos-x86_64` | macOS | Intel |
| `android-arm64-v8a` | Android | arch part is the Android ABI name |

`--target` with no value means the host (`linux-*` / `macos-*`). `--target android` is accepted as a short alias for `android-arm64-v8a`, the only Android ABI for now; adding another ABI later is a new ID, not a new folder scheme.

---

## Per-Platform Details

### Common CMake flags (all targets)

`-G Ninja -DCMAKE_BUILD_TYPE=Release -DMNN_BUILD_LLM=ON -DMNN_LOW_MEMORY=ON -DMNN_SUPPORT_TRANSFORMER_FUSE=ON -DMNN_BUILD_TOOLS=OFF`

- The blueprint's `MNN_CPU_WEIGHT_DEQUANT_GEMM` **no longer exists** in MNN (CMake reports it as unused), so it is dropped.
- `MNN_BUILD_TOOLS=OFF` skips MNN's general model tools, which the LLM workflow doesn't use and which roughly double build time. `llm_demo` and `llm_bench` are still built (`MNN_LLM_BUILD_DEMO` is on by default).
- **MVP: no GPU/NPU backend options are passed**, so all of them stay at MNN's default `OFF`. Android passes `-DMNN_OPENCL=OFF` explicitly as a reminder. Later, a `--backend` option (e.g. `--backend opencl,vulkan`) will add the matching `-DMNN_*=ON` flags. The source is already vendored; `vendor/README.md` lists each backend's option and SDK needs.

### `linux.py`
- `lib_suffix = ".so"`
- CMake flags: common flags only
- `validate_toolchain`: checks `cmake`, `ninja`, `gcc`/`clang`
- `bench_runner` → `LocalRunner`
- GCC 16+ needs patch `0001` (`CMAKE_CXX_EXTENSIONS OFF`). Unpatched upstream MNN fails on its first source file there.

### `macos.py`
- `lib_suffix = ".dylib"`
- CMake flags: common + `-DCMAKE_OSX_ARCHITECTURES=arm64` (or `x86_64`)
- `validate_toolchain`: checks `xcode-select -p` for CLT
- `bench_runner` → `LocalRunner`

### `android.py`
- CMake flags: common + `-DCMAKE_TOOLCHAIN_FILE={ndk}/build/cmake/android.toolchain.cmake -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-24 -DANDROID_STL=c++_static -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON -DMNN_BUILD_FOR_ANDROID_COMMAND=ON -DMNN_USE_LOGCAT=OFF -DMNN_ARM82=ON -DMNN_OPENCL=OFF`
  - `MNN_BUILD_FOR_ANDROID_COMMAND=ON`: without it MNN writes libs into a Gradle-style `NATIVE_LIBRARY_OUTPUT/{abi}` folder and skips installing the LLM headers.
  - `ANDROID_STL=c++_static`: matches MNN's own Android scripts, so no `libc++_shared.so` has to be shipped.
  - `MNN_USE_LOGCAT=OFF`: `llm_demo` output goes to stdout, where `bench` can parse it (logcat would swallow it).
- `validate_toolchain`: NDK path valid and within the supported range, `cmake`, `adb` discoverable, connected device is `arm64-v8a`
- `bench_runner` → `AdbRunner`

#### NDK policy

- **Pinned default: NDK r27c** (`27.2.12479018`). This is the version upstream MNN's release CI (`.github/workflows/mnn_release.yml`) and its Android apps (`MnnLlmChat`, `mnn_tts`) build with, so it is the toolchain MNN is actually tested against. `mnn` downloads it to `~/.mnn-cli/ndk/` when nothing usable is installed, and prefers it when several are installed.
- **16 KB pages** don't depend on the NDK version. The `MNN_ANDROID_16KB_PAGE` option from patch `0002` (on by default) passes `-Wl,-z,max-page-size=16384` on every Android link, which is the same approach MNN's own app build scripts use. Google Play blocks app updates whose `.so` files lack 16 KB support starting **February 1, 2027**.
- **Supported range:** `>= 27.0`. r27 is the first NDK that requires API 21+, matching our `android-24` floor, and newer majors (r28, r29, r30, …) are accepted. `doctor` shows a non-r27c version as a pass with a note.
- **Resolution order** (first usable wins):
  1. `--ndk PATH` (explicit; still version-checked, fails if outside the supported range)
  2. `ANDROID_NDK_HOME`, then `ANDROID_NDK_ROOT`, then `ANDROID_NDK` (the variable MNN's own scripts use)
  3. Installed under the SDK (`$ANDROID_HOME/ndk/`, `$ANDROID_SDK_ROOT/ndk/`, `~/Android/Sdk/ndk/`, `~/Library/Android/sdk/ndk/`): prefer `27.2.12479018`; otherwise the highest supported version
  4. `~/.mnn-cli/ndk/` (download r27c here if empty)
- **Version detection:** read `Pkg.Revision` from the NDK's `source.properties`, not the folder name. Compare versions as integer tuples (`27.2.12479018` → `(27, 2, 12479018)`), never as strings.
- **Post-build check:** `build-lib` runs `llvm-readelf -l` (from the NDK) on each installed `.so` and executable, and fails if any `LOAD` segment alignment is below `0x4000` (16 KB).

---

## Commands

### `mnn doctor`
Runs `core/doctor.py::run_doctor()`. Checks:
1. Python >= 3.11, cmake >= 3.20, ninja present
2. `platform.validate_toolchain()` results
3. MNN source exists at the resolved `--mnn-src`. For the bundled copy, it shows the upstream commit and patches from `vendor/mnn/UPSTREAM`. For a custom `--mnn-src` without an `UPSTREAM` file, it warns that the GCC 16, 16 KB and install fixes may be missing.
4. Export venv present (warn, not fail)
5. Dist dir has expected artifacts (warn if absent)
6. Android only: resolved NDK path, its version and which resolution step found it; ADB device connected, is `arm64-v8a`

Renders a Rich table with pass/warn/fail per check.

### `mnn build-lib`
Args: `--mnn-src`, `--output`, `--clean`, `--jobs`, `--target` (a target ID; default: host), `--ndk` (Android only), `--verbose` (stream all compiler output instead of a one-line progress status), `--yes` (download r27c without asking)

`--mnn-src` resolution: the flag → `MNN_CLI_SRC` env var → the bundled `vendor/mnn` (shipped inside the package). The flag exists for testing a newer upstream before syncing it.

`core/builder.py::Builder.run()`:
1. Calls `platform.cmake_flags(...)`, with no platform imports in builder
2. Runs `cmake -S {src} -B ~/.mnn-cli/build/{target}` and `cmake --build` via `subprocess.Popen`, streaming live output. The build dir is outside the source because an installed package's `vendor/mnn` may be read-only.
3. Runs `cmake --install {build} --prefix {output}`
4. Verifies `platform.expected_artifacts()` exist in the output dir (Android: also the 16 KB alignment check)
5. Returns `BuildResult(output, log_path, elapsed_seconds, artifacts)`; any failure raises `BuildError(stage, message, tail)`, and the CLI prints the last 40 lines and the log path (`~/.mnn-cli/build/{target}/build.log`)

Details:
- Before building, the same host, toolchain (`platform.build_checks()`: no device checks) and source checks as `doctor` run; any failure stops the build.
- **Stale build dirs:** a `mnn-cli-config.json` stamp records the source path and CMake flags. If either changed, the build dir is wiped, because CMake silently ignores a changed toolchain file on reconfigure.
- **Stale installs:** the output dir gets a `.mnn-cli-dist` marker. Only when it is present are `bin/`, `lib/` and `include/` emptied before installing, so a lib from an older build (e.g. a GPU backend) can't linger, and an `--output` folder mnn-cli didn't create is never deleted from.
- **NDK download:** if no NDK r27+ is found and `--ndk` wasn't given, `build-lib` offers to download r27c (`android-ndk-r27c-{linux,darwin}.zip` from `dl.google.com/android/repository/`), naming the Android SDK License and asking for confirmation (`--yes` skips it; without a terminal it refuses). The size and SHA-1 are pinned from Google's `repository2-3.xml`. Extraction keeps file modes and symlinks and rejects paths outside the destination.

Output: `~/.mnn-cli/dist/{target}/` by default, laid out by the install step:

```
dist/{target}/
├── bin/      llm_demo, llm_bench          (RPATH points at ../lib, so they run in place)
├── lib/      libMNN, libMNN_Express, libllm   (.so / .dylib)
└── include/  MNN/, llm/
```

### `mnn convert`
Args: `--model` (HF repo ID or local path), `--output`, `--profile` (`low-ram | fp16 | auto`, default `low-ram`), `--mnn-src`, `--verbose`

`core/converter.py::Converter`:
- **Export venv:** `~/.mnn-cli/export-venv/` with **Python 3.12**, created by `uv venv --python 3.12` (uv fetches a managed Python if needed), or with a system `python3.11`–`3.14` when uv is missing. Newer Pythons don't work: the `MNN` and `onnxruntime` wheels stop at 3.14. Installs `{mnn-src}/transformers/llm/export/requirements.txt` with CPU-only torch (`--torch-backend cpu`; the default Linux torch pulls several GB of CUDA). A SHA-256 of `requirements.txt` is stamped in the venv; a change reinstalls.
- **Executable-stack fix (Linux):** the `MNN` 3.6.2 wheel's `_mnncengine` and `_tools` request an executable stack, which glibc 2.41+ refuses to load. After every venv check, `convert` clears that flag on the libraries listed in the MNN wheel's `RECORD` (what `patchelf --clear-execstack` does). Nothing else in the venv is touched.
- **MNNConvert:** built for the host from the same MNN source into `~/.mnn-cli/build/mnnconvert/` (first run only; later runs are an incremental no-op) and passed as `--mnnconvert`. The pip wheel's converter is the last MNN release; `llmexport.py` from master runs with it but writes a ~1 MB `llm.mnn.weight` (found by converting Qwen3-0.6B: the model then crashes `llm_demo`).
- **Model input:** a local folder with `config.json` is used as is. A Hugging Face repo ID (`org/name`) is downloaded with `huggingface_hub.snapshot_download` (inside the venv) to `~/.mnn-cli/hf/org--name/` first.
- Runs the venv's Python on `llmexport.py --path {model} --export mnn --dst_path {output} --mnnconvert {MNNConvert} {profile flags}`, with the **output folder as working directory** (llmexport writes `.export.log` there; the vendored source may be read-only). `mnn-cli` never imports torch itself.
- **Output:** `--output`, default `~/.mnn-cli/models/{name}-{profile}/`.
- **Weight check:** `llm.mnn.weight` must be at least 25% of `source weight bytes × quant_bit / 16`; otherwise `convert` fails instead of reporting a broken model as converted.
- Profile flags (checked against `llmexport.py`'s argparse):
  - `low-ram` (**default**) → `--quant_bit 4 --quant_block 64` (also llmexport's defaults; passed explicitly so a future default change can't alter the profile). Afterwards, `convert` sets `"use_mmap": true` in the generated `config.json` (`llm_demo` sets `tmp_path` itself; an app must set it too). The export already writes `"thread_num": 4` and `"precision": "low"`.
  - `fp16` → `--quant_bit 16`. llmexport has no `--dtype` flag; 16-bit "quant" is how it exports FP16 weights.
  - `auto` → checks this machine's available RAM: < 8 GB → low-ram, ≥ 8 GB → fp16. Not the default, because the model usually runs on a different device (a phone) than the one converting it.
- **Verified:** Qwen3-0.6B → 4-bit: 337 MB `llm.mnn.weight`, runs in `llm_demo` on linux-x86_64 (prefill 114 tok/s, decode 33 tok/s).

### `mnn bench`
Args: `--model-dir`, `--prompt`, `--max-tokens` (default 128), `--device-id` (ADB serial; implies Android), `--target`

Dispatches via `platform.bench_runner()`:
- **`LocalRunner`** (Linux/macOS): RAM preflight via `/proc/meminfo` or `vm_stat`, runs `dist/{target}/bin/llm_demo {model-dir}/config.json {prompt-file} {max-tokens}` in a temporary folder, so `llm_demo`'s weight cache doesn't pile up
- **`AdbRunner`** (Android): RAM preflight via `adb shell cat /proc/meminfo`, pushes `bin/llm_demo`, `lib/*.so` and the model to `/data/local/tmp/mnn_bench/`, runs with `LD_LIBRARY_PATH=/data/local/tmp/mnn_bench`, then cleans up

Both share `parse_bench_output(raw)` → `BenchResult` (speeds and token counts), which matches the lines `llm_demo` prints:

```
prefill speed = 123.45 tok/s
 decode speed = 12.34 tok/s
```

The CLI renders a Rich table. Later: an option to run `llm_bench` instead, for repeated, more controlled runs.

### `mnn scaffold` (optional, Android-focused)
Args: `--project-dir`, `--lib-dir` (default `~/.mnn-cli/dist/android-arm64-v8a/`), `--package-name`, `--module` (default `app`), `--ndk` (only names the `ndkVersion` in the printed Gradle snippet)

`--lib-dir` is the build output folder, named by target ID. Inside the Android project, libs still go to the ABI-named `jniLibs/arm64-v8a/`, because Gradle requires that name.

`core/scaffolder.py::Scaffolder`:
- Copies `lib/*.so` → `jniLibs/arm64-v8a/`
- Copies `include/` → `cpp/include/`
- Renders Jinja2 templates `mnn_jni.cpp`, `MnnLlmEngine.kt` and `CMakeLists.txt`, adapted from MnnLlmChat's `llm_mnn_jni.cpp` / `llm_session.cpp`. The generated `CMakeLists.txt` also sets `-Wl,-z,max-page-size=16384`, so the app's own JNI library is 16 KB-aligned too.
- Never overwrites existing files (`_write_if_absent`); files that differ are listed so they can be deleted and rewritten
- Does not edit Gradle files; it prints the lines to add

---

## `pyproject.toml` Key Points
- Package name: `mnn-cli`; entry point: `mnn = "mnn_cli.cli:app"`
- Dependencies: `typer>=0.12`, `rich>=13`, `jinja2>=3.1`
- `requires-python = ">=3.11"`
- Package data includes `mnn_cli/templates/**/*.j2`
- No ML dependencies: the converter's isolated venv installs MNN's own `requirements.txt`
- `vendor/mnn/` ships inside the wheel as `mnn_cli/_vendor/mnn` (hatchling `force-include`), so a `pip install`ed `mnn` builds without the repo. The wheel grows by about 75 MB of source (about 10 MB compressed, since it is all text); `LICENSE.txt` (Apache-2.0) ships with it.

---

## Implementation Order

0. **Done:** vendor a trimmed, patched, CPU-only MNN at `vendor/mnn/` with `scripts/sync-mnn.sh`, and verify Linux and Android builds from it install the expected layout.
1. **Done:** `pyproject.toml` + `platforms/base.py` + `platforms/linux.py` + `platforms/android.py` + `core/doctor.py` + `cli.py` (doctor command). `platforms/macos.py` landed here too, untested.
2. **Done:** `core/builder.py` + `core/ndk_download.py` + `cli.py` (build-lib command)
3. **Done:** `core/runner.py` + `cli.py` (bench command). Not yet run on a phone.
4. **Done (before 3):** `core/converter.py` + `cli.py` (convert command)
5. **Done:** `core/scaffolder.py` + `templates/android/` + `cli.py` (scaffold command). A sample app builds; not yet run on a phone.

---

## Verification

- `pip install -e .` then `mnn --help` shows all commands
- `mnn doctor` on Linux shows green checks for cmake/ninja/gcc and the bundled MNN's upstream commit and patches
- `mnn doctor --target android` shows NDK path, version (r27c preferred, r28+ noted) and ADB device status
- `mnn doctor --target android` with only NDK r26 installed fails with an "install r27c" message
- `mnn build-lib --target android` produces `bin/` + `lib/` + `include/` in `~/.mnn-cli/dist/android-arm64-v8a/`, and everything passes the 16 KB alignment check
- `mnn build-lib` on a Linux host produces the same layout in `~/.mnn-cli/dist/linux-x86_64/`, and `bin/llm_demo` runs without `LD_LIBRARY_PATH`
- `mnn convert --model Qwen/Qwen3-0.6B --profile low-ram` produces a model dir whose `config.json` has `"use_mmap": true`
- `mnn bench --model-dir ./my-model` runs locally and prints a prefill/decode table
- `mnn bench --model-dir ./my-model --target android` uses the ADB path
