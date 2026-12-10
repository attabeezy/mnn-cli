from __future__ import annotations

import re
import shutil
import subprocess

_VERSION = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")


def parse_version(text: str) -> tuple[int, ...] | None:
    """First dotted version in `text`, as integers: '28.2.13676358-rc1' -> (28, 2, 13676358)."""
    match = _VERSION.search(text)
    if not match:
        return None
    return tuple(int(part) for part in match.groups() if part is not None)


def format_version(version: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in version)


def run(cmd: list[str], timeout: float = 15) -> subprocess.CompletedProcess[str] | None:
    """Run a short command and capture its output; None if it can't be found or doesn't finish."""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None


def tool_version(cmd: list[str]) -> tuple[int, ...] | None:
    result = run(cmd)
    if result is None or result.returncode != 0:
        return None
    return parse_version(result.stdout + result.stderr)
