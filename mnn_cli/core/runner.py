"""`mnn bench`: run MNN's llm_demo on a converted model, locally or on an Android device over adb."""

from __future__ import annotations

import re
import shlex
import subprocess
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..platforms.android import find_adb, parse_adb_devices, parse_mem_available_mb
from ..util import run

DEFAULT_PROMPT = "Explain in a few sentences why the sky is blue."
DEFAULT_MAX_TOKENS = 128
REMOTE_DIR = "/data/local/tmp/mnn_bench"
# Warn when the weights alone need more than this share of the free RAM.
RAM_HEADROOM = 0.75
TAIL_LINES = 20

_PREFILL = re.compile(r"prefill speed\s*=\s*([\d.]+)\s*tok/s")
_DECODE = re.compile(r"decode speed\s*=\s*([\d.]+)\s*tok/s")
_PROMPT_TOKENS = re.compile(r"prompt tokens num\s*=\s*(\d+)")
_DECODE_TOKENS = re.compile(r"decode tokens num\s*=\s*(\d+)")


class BenchError(RuntimeError):
    def __init__(self, message: str, output: str = "") -> None:
        super().__init__(message)
        self.tail = output.splitlines()[-TAIL_LINES:]


@dataclass(frozen=True)
class BenchResult:
    prefill_tps: float
    decode_tps: float
    prompt_tokens: int | None = None
    decode_tokens: int | None = None


def parse_bench_output(raw: str) -> BenchResult:
    prefill, decode = _PREFILL.search(raw), _DECODE.search(raw)
    if not prefill or not decode:
        raise BenchError("llm_demo printed no prefill/decode speeds", raw)
    prompt, generated = _PROMPT_TOKENS.search(raw), _DECODE_TOKENS.search(raw)
    return BenchResult(
        float(prefill.group(1)),
        float(decode.group(1)),
        int(prompt.group(1)) if prompt else None,
        int(generated.group(1)) if generated else None,
    )


def prompt_line(prompt: str) -> str:
    """llm_demo runs each line of the prompt file separately and skips lines starting with '#'."""
    line = " ".join(prompt.split())
    if not line:
        raise BenchError("the prompt is empty")
    return (" " + line if line.startswith("#") else line) + "\n"


def model_files(model_dir: Path) -> list[Path]:
    """The files that make up a converted model; export logs and llm_demo's caches are left behind."""
    if not (model_dir / "config.json").is_file():
        raise BenchError(f"{model_dir} has no config.json; point --model-dir at a folder `mnn convert` wrote")
    return sorted(p for p in model_dir.iterdir() if p.is_file() and not p.name.startswith("."))


def model_size_mb(model_dir: Path) -> int:
    return sum(p.stat().st_size for p in model_files(model_dir)) // (1024 * 1024)


def ram_warning(model_mb: int, available_mb: int | None, where: str) -> str | None:
    if available_mb is None or model_mb <= available_mb * RAM_HEADROOM:
        return None
    return f"the model is {model_mb} MB but {where} has {available_mb} MB of RAM available; it may be slow or get killed"


def parse_vm_stat(output: str) -> int | None:
    """Free + inactive pages from macOS `vm_stat`, in MB."""
    size = re.search(r"page size of (\d+) bytes", output)
    pages = re.findall(r"^Pages (?:free|inactive|speculative):\s+(\d+)", output, re.MULTILINE)
    if not size or not pages:
        return None
    return sum(map(int, pages)) * int(size.group(1)) // (1024 * 1024)


def host_available_mb() -> int | None:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        return parse_mem_available_mb(meminfo.read_text(encoding="utf-8"))
    result = run(["vm_stat"])
    return parse_vm_stat(result.stdout) if result and result.returncode == 0 else None


class BaseRunner(ABC):
    def __init__(
        self,
        dist: Path,
        *,
        device_id: str | None = None,
        on_stage: Callable[[str], None] = lambda stage: None,
        on_warning: Callable[[str], None] = lambda message: None,
        timeout: float = 1800,
    ) -> None:
        self.dist = dist
        self.device_id = device_id
        self.on_stage = on_stage
        self.on_warning = on_warning
        self.timeout = timeout

    def run(self, model_dir: Path, prompt: str = DEFAULT_PROMPT, max_tokens: int = DEFAULT_MAX_TOKENS) -> BenchResult:
        model_dir = model_dir.expanduser().resolve()
        size = model_size_mb(model_dir)
        line = prompt_line(prompt)
        demo = self.dist / "bin" / "llm_demo"
        if not demo.is_file():
            raise BenchError(f"{demo} not found; run `mnn build-lib` for this target first")
        return parse_bench_output(self._execute(model_dir, size, line, max_tokens))

    @abstractmethod
    def _execute(self, model_dir: Path, model_mb: int, prompt: str, max_tokens: int) -> str:
        """Run llm_demo and return everything it printed."""

    def _call(self, cmd: list[str], what: str, cwd: Path | None = None) -> str:
        try:
            done = subprocess.run(
                cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                text=True, errors="replace", timeout=self.timeout, check=False,
            )
        except subprocess.TimeoutExpired as err:
            raise BenchError(f"{what} did not finish within {self.timeout:.0f}s") from err
        except OSError as err:
            raise BenchError(f"{what} could not start: {err}") from err
        if done.returncode != 0:
            raise BenchError(f"{what} failed with exit code {done.returncode}", done.stdout)
        return done.stdout


class LocalRunner(BaseRunner):
    def _execute(self, model_dir: Path, model_mb: int, prompt: str, max_tokens: int) -> str:
        warning = ram_warning(model_mb, host_available_mb(), "this machine")
        if warning:
            self.on_warning(warning)
        with tempfile.TemporaryDirectory(prefix="mnn-bench-") as tmp:
            (Path(tmp) / "prompt.txt").write_text(prompt, encoding="utf-8")
            self.on_stage("Running llm_demo")
            demo = (self.dist / "bin" / "llm_demo").resolve()
            return self._call(
                [str(demo), str(model_dir / "config.json"), "prompt.txt", str(max_tokens)], "llm_demo", cwd=Path(tmp)
            )


class AdbRunner(BaseRunner):
    abi = "arm64-v8a"

    def _execute(self, model_dir: Path, model_mb: int, prompt: str, max_tokens: int) -> str:
        adb = self._connect()
        abi = self._call([*adb, "shell", "getprop", "ro.product.cpu.abi"], "adb").strip()
        if abi != self.abi:
            raise BenchError(f"the device's ABI is {abi or 'unknown'}; mnn-cli builds for {self.abi}")
        meminfo = self._call([*adb, "shell", "cat", "/proc/meminfo"], "adb")
        warning = ram_warning(model_mb, parse_mem_available_mb(meminfo), "the device")
        if warning:
            self.on_warning(warning)

        remote = REMOTE_DIR
        self._shell(adb, f"rm -rf {remote} && mkdir -p {remote}/model")
        try:
            self.on_stage("Pushing llm_demo and libraries")
            for file in [self.dist / "bin" / "llm_demo", *sorted((self.dist / "lib").glob("*.so"))]:
                self._call([*adb, "push", str(file), f"{remote}/{file.name}"], "adb push")
            self.on_stage(f"Pushing the model ({model_mb} MB)")
            for file in model_files(model_dir):
                self._call([*adb, "push", str(file), f"{remote}/model/{file.name}"], "adb push")
            with tempfile.TemporaryDirectory(prefix="mnn-bench-") as tmp:
                prompt_file = Path(tmp) / "prompt.txt"
                prompt_file.write_text(prompt, encoding="utf-8")
                self._call([*adb, "push", str(prompt_file), f"{remote}/prompt.txt"], "adb push")
            self.on_stage("Running llm_demo on the device")
            return self._shell(
                adb,
                f"cd {remote} && chmod +x llm_demo && "
                f"LD_LIBRARY_PATH={remote} ./llm_demo model/config.json prompt.txt {int(max_tokens)} 2>&1",
                "llm_demo",
            )
        finally:
            try:
                self._shell(adb, f"rm -rf {remote}")
            except BenchError as err:
                self.on_warning(f"could not remove {shlex.quote(remote)} from the device: {err}")

    def _connect(self) -> list[str]:
        """The adb command prefix for exactly one ready device."""
        adb = find_adb()
        if adb is None:
            raise BenchError("adb not found; install the Android SDK platform-tools")
        devices = parse_adb_devices(self._call([adb, "devices"], "adb devices"))
        if self.device_id:
            devices = [d for d in devices if d.serial == self.device_id]
        ready = [d for d in devices if d.state == "device"]
        if not ready:
            if devices:
                states = ", ".join(f"{d.serial} ({d.state})" for d in devices)
                raise BenchError(f"device not usable: {states}; accept the USB debugging prompt")
            wanted = f"device {self.device_id}" if self.device_id else "a device"
            raise BenchError(f"{wanted} is not connected; enable USB debugging and check `adb devices`")
        if len(ready) > 1:
            serials = ", ".join(d.serial for d in ready)
            raise BenchError(f"several devices connected ({serials}); pick one with --device-id")
        return [adb, "-s", ready[0].serial]

    def _shell(self, adb: list[str], command: str, what: str = "adb shell") -> str:
        return self._call([*adb, "shell", command], what)
