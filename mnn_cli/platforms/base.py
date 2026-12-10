"""Platform abstraction: one subclass per OS, one instance per target ID."""

from __future__ import annotations

import platform as host_platform
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.runner import BaseRunner


class Status(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


@dataclass(frozen=True)
class Check:
    section: str
    name: str
    status: Status
    detail: str = ""


@dataclass(frozen=True)
class PlatformInfo:
    target_id: str
    os: str
    arch: str
    lib_suffix: str


class UnknownTarget(ValueError):
    pass


class ToolchainError(RuntimeError):
    pass


# Shared by every target. The MVP is CPU only: no GPU/NPU backend option is passed, so all stay at MNN's
# default OFF. `MNN_BUILD_TOOLS=OFF` skips MNN's general model tools; llm_demo/llm_bench are still built.
COMMON_CMAKE_FLAGS = [
    "-G", "Ninja",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DMNN_BUILD_LLM=ON",
    "-DMNN_LOW_MEMORY=ON",
    "-DMNN_SUPPORT_TRANSFORMER_FUSE=ON",
    "-DMNN_BUILD_TOOLS=OFF",
]


class Platform(ABC):
    def __init__(self, arch: str) -> None:
        self.arch = arch

    @abstractmethod
    def info(self) -> PlatformInfo: ...

    @abstractmethod
    def cmake_flags(self) -> list[str]:
        """All arguments for `cmake -S <src> -B <build>` other than the paths."""

    @abstractmethod
    def validate_toolchain(self) -> list[Check]: ...

    def bench_runner(self) -> type[BaseRunner]:
        """How `mnn bench` runs llm_demo for this target: on this machine unless a subclass says otherwise."""
        from ..core.runner import LocalRunner

        return LocalRunner

    def build_checks(self) -> list[Check]:
        """The subset of validate_toolchain that build-lib needs (no device checks)."""
        return self.validate_toolchain()

    def verify_install(self, prefix: Path) -> list[str]:
        """Problems with an installed build beyond missing files; empty if it is fine."""
        return []

    def source_checks(self, src: Path, upstream: dict[str, str]) -> list[Check]:
        """Checks that depend on both this platform's toolchain and the MNN source being built."""
        return []

    @property
    def target_id(self) -> str:
        return self.info().target_id

    def expected_artifacts(self) -> list[str]:
        """Paths, relative to the install prefix, that a successful build-lib must produce."""
        suffix = self.info().lib_suffix
        return [
            "bin/llm_demo",
            "bin/llm_bench",
            f"lib/libMNN{suffix}",
            f"lib/libMNN_Express{suffix}",
            f"lib/libllm{suffix}",
            "include/MNN/Interpreter.hpp",
            "include/llm/llm.hpp",
        ]


# Target ID -> (platform class name, arch). Classes are looked up lazily to avoid circular imports.
TARGETS: dict[str, tuple[str, str]] = {
    "linux-x86_64": ("linux", "x86_64"),
    "linux-aarch64": ("linux", "aarch64"),
    "macos-arm64": ("macos", "arm64"),
    "macos-x86_64": ("macos", "x86_64"),
    "android-arm64-v8a": ("android", "arm64-v8a"),
}
ALIASES = {"android": "android-arm64-v8a"}


def host_target_id(sys_platform: str | None = None, machine: str | None = None) -> str:
    sys_platform = sys_platform or sys.platform
    machine = (machine or host_platform.machine()).lower()
    if machine in ("x86_64", "amd64"):
        arch = "x86_64"
    elif machine in ("aarch64", "arm64"):
        arch = "arm64" if sys_platform == "darwin" else "aarch64"
    else:
        raise UnknownTarget(f"unsupported host CPU '{machine}'")
    if sys_platform.startswith("linux"):
        return f"linux-{arch}"
    if sys_platform == "darwin":
        return f"macos-{arch}"
    raise UnknownTarget(f"unsupported host OS '{sys_platform}'; pass --target android to cross-build")


def resolve_target_id(target: str | None) -> str:
    if target is None:
        return host_target_id()
    target_id = ALIASES.get(target, target)
    if target_id not in TARGETS:
        known = ", ".join([*TARGETS, *ALIASES])
        raise UnknownTarget(f"unknown target '{target}' (known: {known})")
    return target_id


class PlatformFactory:
    @staticmethod
    def detect(
        target: str | None = None, *, ndk: Path | None = None, device_id: str | None = None
    ) -> Platform:
        target_id = resolve_target_id(target)
        kind, arch = TARGETS[target_id]
        if kind == "linux":
            from .linux import LinuxPlatform

            return LinuxPlatform(arch)
        if kind == "macos":
            from .macos import MacosPlatform

            return MacosPlatform(arch)
        from .android import AndroidPlatform

        return AndroidPlatform(arch, ndk=ndk, device_id=device_id)
