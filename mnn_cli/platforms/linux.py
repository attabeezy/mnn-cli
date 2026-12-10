from __future__ import annotations

import os
from pathlib import Path

from ..util import format_version, run
from .base import COMMON_CMAKE_FLAGS, Check, Platform, PlatformInfo, Status

SECTION = "Toolchain"
GCC16_PATCH = "0001-linux-gcc16-strict-ansi.patch"


def detect_cxx() -> tuple[str, str, tuple[int, ...]] | None:
    """(command, 'gcc' | 'clang', version) for the C++ compiler CMake will pick, or None."""
    candidates = [os.environ["CXX"]] if os.environ.get("CXX") else ["c++", "g++", "clang++"]
    for cmd in candidates:
        result = run([cmd, "--version"])
        if result is None or result.returncode != 0:
            continue
        kind = "clang" if "clang" in result.stdout.lower() else "gcc"
        dump = run([cmd, "-dumpfullversion" if kind == "gcc" else "-dumpversion"])
        text = dump.stdout.strip() if dump and dump.returncode == 0 else ""
        version = tuple(int(p) for p in text.split(".") if p.isdigit()) or (0,)
        return cmd, kind, version
    return None


class LinuxPlatform(Platform):
    def info(self) -> PlatformInfo:
        return PlatformInfo(f"linux-{self.arch}", "linux", self.arch, ".so")

    def cmake_flags(self) -> list[str]:
        return list(COMMON_CMAKE_FLAGS)

    def validate_toolchain(self) -> list[Check]:
        cxx = detect_cxx()
        if cxx is None:
            return [Check(SECTION, "C++ compiler", Status.FAIL, "no c++, g++ or clang++ found; install gcc-c++ or clang")]
        cmd, kind, version = cxx
        return [Check(SECTION, "C++ compiler", Status.PASS, f"{kind} {format_version(version)} ({cmd})")]

    def source_checks(self, src: Path, upstream: dict[str, str]) -> list[Check]:
        cxx = detect_cxx()
        if cxx is None or cxx[1] != "gcc" or cxx[2][0] < 16:
            return []
        if GCC16_PATCH in upstream.get("patches", ""):
            return [Check("MNN source", "GCC 16 compatibility", Status.PASS, f"{GCC16_PATCH} applied")]
        return [
            Check(
                "MNN source",
                "GCC 16 compatibility",
                Status.FAIL,
                f"GCC {cxx[2][0]} can't build unpatched MNN; use the bundled source or apply vendor/patches/{GCC16_PATCH}",
            )
        ]
