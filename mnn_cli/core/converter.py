"""`mnn convert`: export a Hugging Face model to MNN with the vendored llmexport.py, in an isolated venv.

mnn-cli never imports torch. The export runs in ~/.mnn-cli/export-venv with its own Python, because
the MNN and onnxruntime wheels llmexport needs lag behind the newest Python releases.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .. import paths

# Every package in llmexport's requirements.txt has wheels for 3.12 on Linux and macOS.
EXPORT_PYTHON = "3.12"
SUPPORTED_PYTHONS = [(3, 12), (3, 13), (3, 11), (3, 14)]  # fallbacks without uv, in order of preference
REQUIREMENTS_STAMP = ".mnn-cli-requirements"
LOW_RAM_THRESHOLD_MB = 8 * 1024

PROFILES = {
    # 4-bit weights in blocks of 64: llmexport's own defaults, passed explicitly so a change upstream can't move them.
    "low-ram": ["--quant_bit", "4", "--quant_block", "64"],
    # llmexport has no --dtype; a 16-bit "quant" is how it writes FP16 weights.
    "fp16": ["--quant_bit", "16"],
}
# Merged into the generated config.json after export.
CONFIG_OVERRIDES = {"low-ram": {"use_mmap": True}, "fp16": {}}

_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


class ConvertError(RuntimeError):
    pass


def export_dir(src: Path) -> Path:
    return src / "transformers" / "llm" / "export"


def host_mem_available_mb() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout
            return int(out.strip()) // (1024 * 1024)
        except (OSError, ValueError, subprocess.CalledProcessError):
            return None
    return None


def resolve_profile(profile: str, mem_mb: int | None = None) -> str:
    if profile != "auto":
        if profile not in PROFILES:
            raise ConvertError(f"unknown profile '{profile}' (known: {', '.join([*PROFILES, 'auto'])})")
        return profile
    mem_mb = host_mem_available_mb() if mem_mb is None else mem_mb
    return "fp16" if mem_mb is not None and mem_mb >= LOW_RAM_THRESHOLD_MB else "low-ram"


def is_repo_id(model: str) -> bool:
    return not Path(model).expanduser().exists() and bool(_REPO_ID.match(model))


def model_name(model: str) -> str:
    return Path(model.rstrip("/")).name


def default_output(model: str, profile: str) -> Path:
    return paths.home() / "models" / f"{model_name(model)}-{profile}"


def apply_config_overrides(config_path: Path, overrides: dict) -> None:
    if not overrides:
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(overrides)
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")


def requirements_hash(requirements: Path) -> str:
    return hashlib.sha256(requirements.read_bytes()).hexdigest()


def find_system_python() -> str | None:
    for major, minor in SUPPORTED_PYTHONS:
        found = shutil.which(f"python{major}.{minor}")
        if found:
            return found
    if sys.version_info[:2] in SUPPORTED_PYTHONS:
        return sys.executable
    return None


PT_GNU_STACK = 0x6474E551
PF_X = 0x1


def clear_execstack(path: Path) -> bool:
    """Drop the executable-stack request from an ELF shared library; True if it was set.

    glibc 2.41+ refuses to dlopen libraries that ask for an executable stack. The MNN wheel's
    _mnncengine and _tools ask for one only because some assembly files lack a .note.GNU-stack
    section, so the request can be dropped, which is what `patchelf --clear-execstack` does.
    """
    with path.open("r+b") as f:
        ident = f.read(16)
        if ident[:4] != b"\x7fELF":
            return False
        is64, order = ident[4] == 2, "<" if ident[5] == 1 else ">"
        if is64:
            f.seek(0x20)
            (phoff,) = struct.unpack(order + "Q", f.read(8))
            f.seek(0x36)
        else:
            f.seek(0x1C)
            (phoff,) = struct.unpack(order + "I", f.read(4))
            f.seek(0x2A)
        phentsize, phnum = struct.unpack(order + "HH", f.read(4))
        flags_at = 4 if is64 else 24  # p_flags follows p_type in ELF64, comes near the end in ELF32
        for i in range(phnum):
            entry = phoff + i * phentsize
            f.seek(entry)
            (p_type,) = struct.unpack(order + "I", f.read(4))
            if p_type != PT_GNU_STACK:
                continue
            f.seek(entry + flags_at)
            (p_flags,) = struct.unpack(order + "I", f.read(4))
            if not p_flags & PF_X:
                return False
            f.seek(entry + flags_at)
            f.write(struct.pack(order + "I", p_flags & ~PF_X))
            return True
    return False


def mnn_wheel_libraries(venv: Path) -> list[Path]:
    """Native libraries installed by the MNN pip package, from its dist-info RECORD."""
    libs = []
    for record in venv.glob("lib/python*/site-packages/*.dist-info/RECORD"):
        if not record.parent.name.lower().startswith("mnn-"):
            continue
        site = record.parent.parent
        for line in record.read_text(encoding="utf-8").splitlines():
            rel = line.split(",", 1)[0]
            if rel.endswith(".so") or ".so." in rel:
                libs.append(site / rel)
    return [lib for lib in libs if lib.is_file()]


# MNNConvert is built from the same MNN source as llmexport.py: the converter in the MNN pip wheel is the
# last release, and llmexport.py from master silently writes a near-empty llm.mnn.weight with it.
MNNCONVERT_FLAGS = [
    "-G", "Ninja",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DMNN_BUILD_CONVERTER=ON",
    "-DMNN_BUILD_TOOLS=OFF",
    "-DMNN_LOW_MEMORY=ON",
    "-DMNN_SUPPORT_TRANSFORMER_FUSE=ON",
]
WEIGHT_EXTENSIONS = (".safetensors", ".bin", ".pt", ".pth")
# A quantized export should be about source_size * quant_bit / 16 (sources are bf16/fp16). Far below that
# means weights were dropped, as with a mismatched converter.
MIN_WEIGHT_RATIO = 0.25


def source_weight_bytes(model_path: Path) -> int:
    return sum(p.stat().st_size for p in model_path.iterdir() if p.is_file() and p.suffix in WEIGHT_EXTENSIONS)


def quant_bits(profile: str) -> int:
    flags = PROFILES[profile]
    return int(flags[flags.index("--quant_bit") + 1])


def check_weight_size(output: Path, model_path: Path, profile: str) -> None:
    source = source_weight_bytes(model_path)
    weight = output / "llm.mnn.weight"
    if source == 0:
        return
    if not weight.is_file():
        raise ConvertError(f"the export finished without writing {weight}")
    expected = source * quant_bits(profile) / 16
    if weight.stat().st_size < expected * MIN_WEIGHT_RATIO:
        raise ConvertError(
            f"{weight.name} is {weight.stat().st_size / 1e6:.1f} MB, but a {profile} export of "
            f"{source / 1e6:.0f} MB of weights should be about {expected / 1e6:.0f} MB; the export dropped weights"
        )


@dataclass
class ConvertResult:
    output: Path
    profile: str
    files: list[Path]


Runner = Callable[[str, list[str], Path | None], None]


class Converter:
    def __init__(
        self,
        src: Path,
        *,
        venv: Path | None = None,
        mnnconvert_build: Path | None = None,
        on_stage: Callable[[str], None] | None = None,
        on_line: Callable[[str], None] | None = None,
        runner: Runner | None = None,
    ) -> None:
        self.src = src
        self.venv = venv or paths.export_venv()
        self.mnnconvert_build = mnnconvert_build or paths.build_dir("mnnconvert")
        self.on_stage = on_stage or (lambda _: None)
        self.on_line = on_line or (lambda _: None)
        self.runner = runner or self._stream
        self.requirements = export_dir(src) / "requirements.txt"

    @property
    def python(self) -> Path:
        return self.venv / "bin" / "python"

    # --- venv ---------------------------------------------------------------------------------------

    def venv_ready(self) -> bool:
        stamp = self.venv / REQUIREMENTS_STAMP
        return self.python.exists() and stamp.exists() and stamp.read_text().strip() == requirements_hash(self.requirements)

    def ensure_venv(self) -> None:
        if not self.requirements.is_file():
            raise ConvertError(f"{self.requirements} not found; is {self.src} an MNN source with transformers/llm/export?")
        if not self.venv_ready():
            self._install_venv()
        if sys.platform.startswith("linux"):
            fixed = [lib.name for lib in mnn_wheel_libraries(self.venv) if clear_execstack(lib)]
            if fixed:
                self.on_stage(f"Cleared the executable-stack flag glibc 2.41+ rejects from {', '.join(fixed)}")

    def _install_venv(self) -> None:
        uv = shutil.which("uv")
        if not self.python.exists():
            self.on_stage(f"Creating the export venv at {self.venv} (Python {EXPORT_PYTHON})")
            if uv:
                # uv fetches a managed Python if no suitable one is installed.
                self.runner("venv", [uv, "venv", "--python", EXPORT_PYTHON, str(self.venv)], None)
            else:
                python = find_system_python()
                if python is None:
                    raise ConvertError(
                        "the export needs Python 3.11 to 3.14 (MNN has no wheels for newer ones); "
                        "install uv (https://docs.astral.sh/uv/) or python3.12"
                    )
                self.runner("venv", [python, "-m", "venv", str(self.venv)], None)

        self.on_stage("Installing llmexport's requirements (torch, transformers, MNN, ...); the first time takes a while")
        if uv:
            # CPU-only torch: the default Linux wheel pulls several GB of CUDA libraries the export never uses.
            cmd = [uv, "pip", "install", "--python", str(self.python), "--torch-backend", "cpu", "-r", str(self.requirements)]
            self.runner("install", cmd, None)
        else:
            pip = [str(self.python), "-m", "pip", "install", "--disable-pip-version-check"]
            if sys.platform.startswith("linux"):
                self.runner("install", [*pip, "torch", "--index-url", "https://download.pytorch.org/whl/cpu"], None)
            self.runner("install", [*pip, "-r", str(self.requirements)], None)
        (self.venv / REQUIREMENTS_STAMP).write_text(requirements_hash(self.requirements) + "\n")

    # --- MNNConvert ----------------------------------------------------------------------------------

    @property
    def mnnconvert(self) -> Path:
        return self.mnnconvert_build / "MNNConvert"

    def ensure_mnnconvert(self) -> Path:
        """Build MNNConvert for this host from the MNN source; incremental after the first time."""
        stamp_path = self.mnnconvert_build / "mnn-cli-config.json"
        stamp = json.dumps({"src": str(self.src.resolve()), "flags": MNNCONVERT_FLAGS})
        configured = stamp_path.is_file() and stamp_path.read_text() == stamp
        if not configured:
            if self.mnnconvert_build.exists():
                shutil.rmtree(self.mnnconvert_build)
            self.mnnconvert_build.mkdir(parents=True)
            self.on_stage("Building MNNConvert from the MNN source (first time only, a few minutes)")
            self.runner("configure", ["cmake", "-S", str(self.src), "-B", str(self.mnnconvert_build), *MNNCONVERT_FLAGS], None)
            stamp_path.write_text(stamp)
        elif not self.mnnconvert.exists():
            self.on_stage("Building MNNConvert")
        jobs = str(os.cpu_count() or 2)
        self.runner("build", ["cmake", "--build", str(self.mnnconvert_build), "--target", "MNNConvert", "-j", jobs], None)
        if not self.mnnconvert.exists():
            raise ConvertError(f"MNNConvert build finished but {self.mnnconvert} is missing")
        return self.mnnconvert

    # --- model --------------------------------------------------------------------------------------

    def fetch_model(self, model: str) -> Path:
        """A local folder as is; a Hugging Face repo ID is downloaded into ~/.mnn-cli/hf/ first."""
        local = Path(model).expanduser()
        if local.exists():
            if not (local / "config.json").is_file():
                raise ConvertError(f"{local} has no config.json; expected a Hugging Face model folder")
            return local.resolve()
        if not is_repo_id(model):
            raise ConvertError(f"'{model}' is neither a folder nor a Hugging Face repo ID like Qwen/Qwen3-0.6B")
        dest = paths.home() / "hf" / model.replace("/", "--")
        self.on_stage(f"Downloading {model} from Hugging Face")
        script = "import sys; from huggingface_hub import snapshot_download; snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])"
        self.runner("download", [str(self.python), "-c", script, model, str(dest)], None)
        return dest

    # --- export -------------------------------------------------------------------------------------

    def export_command(self, model_path: Path, output: Path, profile: str) -> list[str]:
        return [
            str(self.python), str(export_dir(self.src) / "llmexport.py"),
            "--path", str(model_path),
            "--export", "mnn",
            "--dst_path", str(output),
            "--mnnconvert", str(self.mnnconvert),
            *PROFILES[profile],
        ]

    def run(self, model: str, output: Path | None, profile: str) -> ConvertResult:
        profile = resolve_profile(profile)
        self.ensure_venv()
        self.ensure_mnnconvert()
        model_path = self.fetch_model(model)
        output = (output or default_output(model, profile)).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)

        self.on_stage(f"Exporting {model_path.name} ({profile}) to {output}")
        # Run from the output folder: llmexport writes .export.log into its working directory, and the
        # vendored source may be read-only. Python puts the script's own folder on sys.path for `utils`.
        self.runner("export", self.export_command(model_path, output, profile), output)

        config = output / "config.json"
        if not config.is_file():
            raise ConvertError(f"the export finished without writing {config}")
        check_weight_size(output, model_path, profile)
        apply_config_overrides(config, CONFIG_OVERRIDES[profile])
        (output / ".export.log").unlink(missing_ok=True)
        return ConvertResult(output, profile, sorted(p for p in output.iterdir() if p.is_file()))

    def _stream(self, stage: str, cmd: list[str], cwd: Path | None) -> None:
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        env.pop("VIRTUAL_ENV", None)  # mnn-cli's own venv must not leak into the export's
        try:
            proc = subprocess.Popen(
                cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"
            )
        except OSError as err:
            raise ConvertError(f"couldn't run {cmd[0]}: {err}") from err
        assert proc.stdout is not None
        tail: list[str] = []
        with proc:
            for raw in proc.stdout:
                line = raw.rstrip("\n")
                tail = [*tail[-39:], line]
                self.on_line(line)
        if proc.returncode != 0:
            raise ConvertError(f"{stage} failed (exit code {proc.returncode}):\n" + "\n".join(tail))
