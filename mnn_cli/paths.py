"""Where mnn-cli keeps its state and finds the MNN source."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def home() -> Path:
    return Path(os.environ.get("MNN_CLI_HOME", Path.home() / ".mnn-cli")).expanduser()


def dist_dir(target_id: str) -> Path:
    return home() / "dist" / target_id


def build_dir(target_id: str) -> Path:
    return home() / "build" / target_id


def export_venv() -> Path:
    return home() / "export-venv"


def ndk_cache() -> Path:
    return home() / "ndk"


def bundled_mnn_src() -> Path | None:
    """The vendored MNN: inside the installed package, or at the repo root for a checkout."""
    package = Path(__file__).resolve().parent
    for candidate in (package / "_vendor" / "mnn", package.parent / "vendor" / "mnn"):
        if (candidate / "CMakeLists.txt").is_file():
            return candidate
    return None


@dataclass(frozen=True)
class MnnSource:
    path: Path | None
    origin: str


def resolve_mnn_src(flag: Path | None = None) -> MnnSource:
    if flag is not None:
        return MnnSource(flag.expanduser().resolve(), "--mnn-src")
    env = os.environ.get("MNN_CLI_SRC")
    if env:
        return MnnSource(Path(env).expanduser().resolve(), "MNN_CLI_SRC")
    return MnnSource(bundled_mnn_src(), "bundled")


def read_upstream(src: Path) -> dict[str, str]:
    """Parse vendor/mnn/UPSTREAM (`key: value` lines) written by scripts/sync-mnn.sh."""
    upstream = src / "UPSTREAM"
    if not upstream.is_file():
        return {}
    fields = {}
    for line in upstream.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition(":")
        if sep:
            fields[key.strip()] = value.strip()
    return fields
