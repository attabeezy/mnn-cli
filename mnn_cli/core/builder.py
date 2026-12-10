"""`mnn build-lib`: configure, build and install MNN for one target, then check what was installed."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..platforms import Platform

# Written into the build dir. If the source or flags change, CMake's cache would silently keep stale
# values (a changed toolchain file is ignored on reconfigure), so the build dir is started fresh instead.
STAMP = "mnn-cli-config.json"
# Written into the output dir. bin/, lib/ and include/ are only emptied before an install when this is
# present, so a user's --output folder that mnn-cli didn't create is never touched.
DIST_MARKER = ".mnn-cli-dist"
LOG_NAME = "build.log"
TAIL_LINES = 40


class BuildError(RuntimeError):
    def __init__(self, stage: str, message: str, tail: list[str] | None = None) -> None:
        super().__init__(message)
        self.stage = stage
        self.tail = tail or []


@dataclass
class BuildResult:
    output: Path
    log_path: Path
    elapsed_seconds: float
    artifacts: list[Path] = field(default_factory=list)


def default_jobs() -> int:
    return os.cpu_count() or 2


class Builder:
    def __init__(
        self,
        platform: Platform,
        src: Path,
        output: Path,
        build_dir: Path,
        *,
        jobs: int | None = None,
        clean: bool = False,
        on_stage: Callable[[str], None] | None = None,
        on_line: Callable[[str], None] | None = None,
    ) -> None:
        self.platform = platform
        self.src = src
        self.output = output
        self.build_dir = build_dir
        self.jobs = jobs or default_jobs()
        self.clean = clean
        self.on_stage = on_stage or (lambda _: None)
        self.on_line = on_line or (lambda _: None)
        self.log_path = build_dir / LOG_NAME

    def run(self) -> BuildResult:
        start = time.monotonic()
        flags = self.platform.cmake_flags()
        self._prepare_build_dir(flags)

        with self.log_path.open("w", encoding="utf-8") as log:
            self._log = log
            self.on_stage("Configuring")
            self._exec("configure", ["cmake", "-S", str(self.src), "-B", str(self.build_dir), *flags])
            self._write_stamp(flags)
            self.on_stage(f"Building with {self.jobs} jobs")
            self._exec("build", ["cmake", "--build", str(self.build_dir), "-j", str(self.jobs)])
            self.on_stage(f"Installing to {self.output}")
            self._prepare_output()
            self._exec("install", ["cmake", "--install", str(self.build_dir), "--prefix", str(self.output)])

        self.on_stage("Checking the install")
        artifacts = self._verify()
        return BuildResult(self.output, self.log_path, time.monotonic() - start, artifacts)

    def _stamp(self, flags: list[str]) -> dict:
        return {"src": str(self.src.resolve()), "flags": flags}

    def _prepare_build_dir(self, flags: list[str]) -> None:
        stamp_path = self.build_dir / STAMP
        if self.build_dir.exists() and not self.clean:
            try:
                previous = json.loads(stamp_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                previous = None
            if previous != self._stamp(flags) and (self.build_dir / "CMakeCache.txt").exists():
                self.on_stage("Source or flags changed since the last build; starting a fresh build dir")
                self.clean = True
        if self.clean and self.build_dir.exists():
            shutil.rmtree(self.build_dir)
        self.build_dir.mkdir(parents=True, exist_ok=True)

    def _write_stamp(self, flags: list[str]) -> None:
        (self.build_dir / STAMP).write_text(json.dumps(self._stamp(flags), indent=2), encoding="utf-8")

    def _prepare_output(self) -> None:
        """Empty our own previous install, so files from an older build (e.g. a GPU backend lib) don't linger."""
        if (self.output / DIST_MARKER).exists():
            for sub in ("bin", "lib", "include"):
                shutil.rmtree(self.output / sub, ignore_errors=True)
        elif self.output.exists() and any(self.output.iterdir()):
            self._log.write(f"note: {self.output} is not empty and wasn't created by mnn-cli; installing over it\n")
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / DIST_MARKER).write_text(f"{self.platform.target_id}\n", encoding="utf-8")

    def _exec(self, stage: str, cmd: list[str]) -> None:
        self._log.write(f"$ {subprocess.list2cmdline(cmd)}\n")
        self._log.flush()
        tail: deque[str] = deque(maxlen=TAIL_LINES)
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1
            )
        except OSError as err:
            raise BuildError(stage, f"couldn't run {cmd[0]}: {err}") from err
        assert proc.stdout is not None
        with proc:
            for raw in proc.stdout:
                line = raw.rstrip("\n")
                self._log.write(raw)
                tail.append(line)
                self.on_line(line)
        self._log.flush()
        if proc.returncode != 0:
            raise BuildError(stage, f"{stage} failed (exit code {proc.returncode})", list(tail))

    def _verify(self) -> list[Path]:
        expected = [self.output / rel for rel in self.platform.expected_artifacts()]
        missing = [str(p.relative_to(self.output)) for p in expected if not p.exists()]
        if missing:
            raise BuildError("verify", f"the install is missing {', '.join(missing)}")
        problems = self.platform.verify_install(self.output)
        if problems:
            raise BuildError("verify", "the install failed its checks", problems)
        return expected
