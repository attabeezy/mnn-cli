from __future__ import annotations

from ..util import run
from .base import COMMON_CMAKE_FLAGS, Check, Platform, PlatformInfo, Status

SECTION = "Toolchain"


class MacosPlatform(Platform):
    def info(self) -> PlatformInfo:
        return PlatformInfo(f"macos-{self.arch}", "macos", self.arch, ".dylib")

    def cmake_flags(self) -> list[str]:
        return [*COMMON_CMAKE_FLAGS, f"-DCMAKE_OSX_ARCHITECTURES={self.arch}"]

    def validate_toolchain(self) -> list[Check]:
        result = run(["xcode-select", "-p"])
        if result is None or result.returncode != 0:
            return [
                Check(SECTION, "Xcode command-line tools", Status.FAIL, "not installed; run: xcode-select --install")
            ]
        return [Check(SECTION, "Xcode command-line tools", Status.PASS, result.stdout.strip())]
