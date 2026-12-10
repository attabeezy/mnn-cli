"""Android (arm64-v8a) cross-builds with the NDK, and device checks over adb."""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from .. import paths
from ..util import format_version, parse_version, run
from .base import COMMON_CMAKE_FLAGS, Check, Platform, PlatformInfo, Status, ToolchainError

if TYPE_CHECKING:
    from ..core.runner import BaseRunner

# MNN's own release CI and Android apps build with r27c; it is the NDK MNN is actually tested against.
PREFERRED_NDK = (27, 2, 12479018)
# r27 is the first NDK whose minimum API (21) fits our android-24 floor; 16 KB alignment comes from patch 0002.
MIN_NDK = (27, 0)
API_LEVEL = 24
# Android 15+ devices may use 16 KB memory pages; Google Play requires 16 KB-aligned native code from 2027-02-01.
PAGE_ALIGN = 0x4000

SECTION = "Android"
INSTALL_HINT = f'install r27c: sdkmanager "ndk;{format_version(PREFERRED_NDK)}"'


def release_name(version: tuple[int, ...]) -> str:
    """NDK marketing name: (27, 2, ...) -> 'r27c', (28, 0, ...) -> 'r28'."""
    major, minor = version[0], version[1] if len(version) > 1 else 0
    return f"r{major}{chr(ord('a') + minor) if minor else ''}"


def is_supported(version: tuple[int, ...]) -> bool:
    return version >= MIN_NDK


@dataclass(frozen=True)
class Ndk:
    path: Path
    version: tuple[int, ...]
    origin: str

    @property
    def toolchain_file(self) -> Path:
        return self.path / "build" / "cmake" / "android.toolchain.cmake"

    @property
    def label(self) -> str:
        return f"{release_name(self.version)} ({format_version(self.version)})"

    @property
    def readelf(self) -> Path | None:
        found = sorted((self.path / "toolchains" / "llvm" / "prebuilt").glob("*/bin/llvm-readelf"))
        return found[0] if found else None


def read_ndk(path: Path, origin: str) -> Ndk | None:
    """An NDK's version comes from Pkg.Revision in source.properties, never from the folder name."""
    props = path / "source.properties"
    if not props.is_file():
        return None
    for line in props.read_text(encoding="utf-8", errors="replace").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "Pkg.Revision":
            version = parse_version(value)
            return Ndk(path, version, origin) if version else None
    return None


def pick(candidates: list[Ndk]) -> Ndk | None:
    supported = [ndk for ndk in candidates if is_supported(ndk.version)]
    for ndk in supported:
        if ndk.version == PREFERRED_NDK:
            return ndk
    return max(supported, key=lambda ndk: ndk.version, default=None)


def sdk_roots(env: Mapping[str, str], home: Path) -> list[Path]:
    roots = [Path(env[var]) for var in ("ANDROID_HOME", "ANDROID_SDK_ROOT") if env.get(var)]
    roots += [home / "Android" / "Sdk", home / "Library" / "Android" / "sdk"]
    unique = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def ndks_under(directory: Path, origin: str) -> list[Ndk]:
    if not directory.is_dir():
        return []
    found = (read_ndk(child, origin) for child in sorted(directory.iterdir()) if child.is_dir())
    return [ndk for ndk in found if ndk is not None]


@dataclass
class NdkResolution:
    ndk: Ndk | None
    notes: list[str] = field(default_factory=list)


def resolve_ndk(
    explicit: Path | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    cache_dir: Path | None = None,
) -> NdkResolution:
    """First usable NDK: --ndk, then NDK env vars, then the Android SDK, then mnn-cli's own cache."""
    env = os.environ if env is None else env
    home = Path.home() if home is None else home
    cache_dir = paths.ndk_cache() if cache_dir is None else cache_dir
    notes: list[str] = []

    if explicit is not None:
        ndk = read_ndk(explicit.expanduser(), "--ndk")
        if ndk is None:
            notes.append(f"--ndk {explicit} is not an NDK (no source.properties)")
        elif not is_supported(ndk.version):
            notes.append(f"--ndk {explicit} is {ndk.label}; mnn-cli needs r27 or newer")
            ndk = None
        return NdkResolution(ndk, notes)

    for var in ("ANDROID_NDK_HOME", "ANDROID_NDK_ROOT", "ANDROID_NDK"):
        if not env.get(var):
            continue
        ndk = read_ndk(Path(env[var]), f"${var}")
        if ndk is None:
            notes.append(f"${var}={env[var]} is not an NDK; ignored")
        elif not is_supported(ndk.version):
            notes.append(f"${var} points at {ndk.label}, older than r27; ignored")
        else:
            return NdkResolution(ndk, notes)

    sdk_ndks: list[Ndk] = []
    for root in sdk_roots(env, home):
        sdk_ndks += ndks_under(root / "ndk", "Android SDK")
        bundle = read_ndk(root / "ndk-bundle", "Android SDK")
        if bundle:
            sdk_ndks.append(bundle)
    for group in (sdk_ndks, ndks_under(cache_dir, "mnn-cli cache")):
        chosen = pick(group)
        if chosen:
            return NdkResolution(chosen, notes)
        notes += [f"{ndk.label} at {ndk.path} is older than r27; ignored" for ndk in group]
    return NdkResolution(None, notes)


_LOAD = re.compile(r"^\s*LOAD\s.*\s(0x[0-9a-fA-F]+)\s*$")


def load_alignments(readelf_output: str) -> list[int]:
    """Align column of each LOAD segment in `llvm-readelf -lW` output."""
    return [int(m.group(1), 16) for line in readelf_output.splitlines() if (m := _LOAD.match(line))]


def check_alignment(readelf: Path, files: list[Path]) -> list[str]:
    problems = []
    for file in files:
        result = run([str(readelf), "-lW", str(file)])
        if result is None or result.returncode != 0:
            problems.append(f"{file.name}: llvm-readelf failed")
            continue
        aligns = load_alignments(result.stdout)
        if not aligns:
            problems.append(f"{file.name}: no LOAD segments found")
        elif min(aligns) < PAGE_ALIGN:
            problems.append(f"{file.name}: LOAD aligned to {hex(min(aligns))}, needs {hex(PAGE_ALIGN)} (16 KB pages)")
    return problems


@dataclass(frozen=True)
class Device:
    serial: str
    state: str


def find_adb(env: Mapping[str, str] | None = None) -> str | None:
    env = os.environ if env is None else env
    found = shutil.which("adb")
    if found:
        return found
    for root in sdk_roots(env, Path.home()):
        candidate = root / "platform-tools" / "adb"
        if candidate.is_file():
            return str(candidate)
    return None


def parse_adb_devices(output: str) -> list[Device]:
    devices = []
    for line in output.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2:
            devices.append(Device(parts[0], parts[1]))
    return devices


def parse_mem_available_mb(meminfo: str) -> int | None:
    for line in meminfo.splitlines():
        if line.startswith("MemAvailable:"):
            fields = line.split()
            return int(fields[1]) // 1024 if len(fields) > 1 and fields[1].isdigit() else None
    return None


class AndroidPlatform(Platform):
    def __init__(self, arch: str, *, ndk: Path | None = None, device_id: str | None = None) -> None:
        super().__init__(arch)
        self.ndk_flag = ndk
        self.device_id = device_id

    def info(self) -> PlatformInfo:
        return PlatformInfo(f"android-{self.arch}", "android", self.arch, ".so")

    @cached_property
    def ndk_resolution(self) -> NdkResolution:
        return resolve_ndk(self.ndk_flag)

    def require_ndk(self) -> Ndk:
        ndk = self.ndk_resolution.ndk
        if ndk is None:
            raise ToolchainError(f"no usable Android NDK found; {INSTALL_HINT}")
        return ndk

    def cmake_flags(self) -> list[str]:
        ndk = self.require_ndk()
        return [
            *COMMON_CMAKE_FLAGS,
            f"-DCMAKE_TOOLCHAIN_FILE={ndk.toolchain_file}",
            f"-DANDROID_ABI={self.arch}",
            f"-DANDROID_PLATFORM=android-{API_LEVEL}",
            "-DANDROID_STL=c++_static",
            "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
            "-DMNN_BUILD_FOR_ANDROID_COMMAND=ON",
            "-DMNN_USE_LOGCAT=OFF",
            "-DMNN_ARM82=ON",
            "-DMNN_OPENCL=OFF",
        ]

    def validate_toolchain(self) -> list[Check]:
        return [self._ndk_check(), *self._device_checks()]

    def bench_runner(self) -> type[BaseRunner]:
        from ..core.runner import AdbRunner

        return AdbRunner

    def build_checks(self) -> list[Check]:
        return [self._ndk_check()]

    def verify_install(self, prefix: Path) -> list[str]:
        readelf = self.require_ndk().readelf
        if readelf is None:
            return [f"llvm-readelf not found in {self.require_ndk().path}; can't check 16 KB alignment"]
        files = sorted((prefix / "lib").glob("*.so")) + sorted(p for p in (prefix / "bin").glob("*") if p.is_file())
        return check_alignment(readelf, files)

    def _ndk_check(self) -> Check:
        resolution = self.ndk_resolution
        notes = "; ".join(resolution.notes)
        ndk = resolution.ndk
        if ndk is None:
            detail = f"no NDK r27 or newer found; {INSTALL_HINT}"
            return Check(SECTION, "NDK", Status.FAIL, f"{detail} ({notes})" if notes else detail)
        if not ndk.toolchain_file.is_file():
            return Check(SECTION, "NDK", Status.FAIL, f"{ndk.label} at {ndk.path} has no CMake toolchain file")
        detail = f"{ndk.label} at {ndk.path} (via {ndk.origin})"
        if ndk.version != PREFERRED_NDK:
            detail += "; supported, though MNN's own CI uses r27c"
        if notes:
            detail += f"; {notes}"
        return Check(SECTION, "NDK", Status.PASS, detail)

    def _device_checks(self) -> list[Check]:
        adb = find_adb()
        if adb is None:
            return [Check(SECTION, "adb", Status.WARN, "not found; needed only for `mnn bench` on a device")]
        checks = [Check(SECTION, "adb", Status.PASS, adb)]
        result = run([adb, "devices"])
        if result is None or result.returncode != 0:
            return [*checks, Check(SECTION, "Device", Status.WARN, "`adb devices` failed")]

        devices = parse_adb_devices(result.stdout)
        if self.device_id:
            devices = [d for d in devices if d.serial == self.device_id]
            if not devices:
                return [*checks, Check(SECTION, "Device", Status.FAIL, f"device {self.device_id} not connected")]
        ready = [d for d in devices if d.state == "device"]
        if not devices:
            return [*checks, Check(SECTION, "Device", Status.WARN, "none connected; needed only for `mnn bench`")]
        if not ready:
            states = ", ".join(f"{d.serial} ({d.state})" for d in devices)
            return [*checks, Check(SECTION, "Device", Status.WARN, f"not usable: {states}; accept the USB debugging prompt")]
        if len(ready) > 1:
            serials = ", ".join(d.serial for d in ready)
            return [*checks, Check(SECTION, "Device", Status.WARN, f"several connected ({serials}); pick one with --device-id")]
        return [*checks, *self._check_device(adb, ready[0].serial)]

    def _check_device(self, adb: str, serial: str) -> list[Check]:
        abi_result = run([adb, "-s", serial, "shell", "getprop", "ro.product.cpu.abi"])
        abi = abi_result.stdout.strip() if abi_result and abi_result.returncode == 0 else "unknown"
        mem_result = run([adb, "-s", serial, "shell", "cat", "/proc/meminfo"])
        mem_mb = parse_mem_available_mb(mem_result.stdout) if mem_result and mem_result.returncode == 0 else None
        detail = f"{serial}, ABI {abi}" + (f", {mem_mb} MB RAM available" if mem_mb is not None else "")
        if abi != self.arch:
            return [Check(SECTION, "Device", Status.FAIL, f"{detail}; mnn-cli builds for {self.arch}")]
        return [Check(SECTION, "Device", Status.PASS, detail)]
