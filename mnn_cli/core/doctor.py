"""`mnn doctor`: everything a build, convert or bench for one target depends on."""

from __future__ import annotations

import shutil
import sys

from .. import paths
from ..platforms import Check, Platform, Status
from ..util import format_version, tool_version

MIN_PYTHON = (3, 11)
MIN_CMAKE = (3, 20)


def host_checks() -> list[Check]:
    section = "Host"
    py = sys.version_info[:3]
    checks = [
        Check(
            section,
            "Python",
            Status.PASS if py >= MIN_PYTHON else Status.FAIL,
            f"{format_version(py)}" + ("" if py >= MIN_PYTHON else f"; needs {format_version(MIN_PYTHON)}+"),
        )
    ]

    cmake = tool_version(["cmake", "--version"])
    if cmake is None:
        checks.append(Check(section, "cmake", Status.FAIL, f"not found; install cmake {format_version(MIN_CMAKE)}+"))
    elif cmake < MIN_CMAKE:
        checks.append(Check(section, "cmake", Status.FAIL, f"{format_version(cmake)}; needs {format_version(MIN_CMAKE)}+"))
    else:
        checks.append(Check(section, "cmake", Status.PASS, format_version(cmake)))

    ninja = shutil.which("ninja")
    checks.append(
        Check(section, "ninja", Status.PASS, ninja) if ninja else Check(section, "ninja", Status.FAIL, "not found; install ninja")
    )
    return checks


def source_checks(platform: Platform, source: paths.MnnSource) -> list[Check]:
    section = "MNN source"
    src = source.path
    if src is None:
        return [Check(section, "Location", Status.FAIL, "bundled MNN source missing; reinstall mnn-cli or pass --mnn-src")]
    if not (src / "CMakeLists.txt").is_file():
        return [Check(section, "Location", Status.FAIL, f"{src} (from {source.origin}) has no CMakeLists.txt")]

    checks = [Check(section, "Location", Status.PASS, f"{src} ({source.origin})")]
    upstream = paths.read_upstream(src)
    if upstream:
        commit = upstream.get("commit", "?")[:10]
        patches = upstream.get("patches", "").split()
        checks.append(
            Check(
                section,
                "Upstream",
                Status.PASS,
                f"alibaba/MNN {commit} ({upstream.get('date', '?')}), {len(patches)} patches applied",
            )
        )
    else:
        checks.append(
            Check(section, "Upstream", Status.WARN, "no UPSTREAM file: not the bundled copy, so mnn-cli's patches may be missing")
        )
    checks += platform.source_checks(src, upstream)
    return checks


def output_checks(platform: Platform) -> list[Check]:
    section = "Outputs"
    venv = paths.export_venv()
    checks = [
        Check(section, "Export venv", Status.PASS, str(venv))
        if (venv / "bin" / "python").exists()
        else Check(section, "Export venv", Status.WARN, f"not created yet; `mnn convert` sets it up in {venv}")
    ]

    dist = paths.dist_dir(platform.target_id)
    missing = [rel for rel in platform.expected_artifacts() if not (dist / rel).exists()]
    if not missing:
        checks.append(Check(section, "Built libraries", Status.PASS, str(dist)))
    elif len(missing) == len(platform.expected_artifacts()):
        checks.append(
            Check(section, "Built libraries", Status.WARN, f"none yet in {dist}; run `mnn build-lib --target {platform.target_id}`")
        )
    else:
        checks.append(Check(section, "Built libraries", Status.WARN, f"incomplete in {dist}; missing {', '.join(missing)}"))
    return checks


def run_doctor(platform: Platform, source: paths.MnnSource) -> list[Check]:
    return [
        *host_checks(),
        *platform.validate_toolchain(),
        *source_checks(platform, source),
        *output_checks(platform),
    ]
