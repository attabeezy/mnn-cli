"""`mnn scaffold`: add the built MNN libraries and a Kotlin/JNI wrapper to an Android project."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from jinja2 import Environment, PackageLoader, StrictUndefined

ABI = "arm64-v8a"
LIBRARIES = ("libMNN.so", "libMNN_Express.so", "libllm.so")

_SEGMENT = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
# Java and Kotlin hard keywords can't be package segments without escaping.
_KEYWORDS = frozenset(
    "abstract as assert boolean break byte case catch char class const continue default do double else enum "
    "extends false final finally float for fun goto if implements import in instanceof int interface is long "
    "native new null object package private protected public return short static strictfp super switch "
    "synchronized this throw throws transient true try typealias typeof val var void volatile when while".split()
)


class ScaffoldError(RuntimeError):
    pass


@dataclass
class ScaffoldResult:
    module_dir: Path
    written: list[Path] = field(default_factory=list)
    unchanged: list[Path] = field(default_factory=list)
    # Files that already exist with different content; left as they were.
    kept: list[Path] = field(default_factory=list)


def check_package_name(name: str) -> None:
    parts = name.split(".")
    if len(parts) < 2 or not all(_SEGMENT.fullmatch(p) and p not in _KEYWORDS for p in parts):
        raise ScaffoldError(f"'{name}' is not a usable Android package name (e.g. com.example.app)")


class Scaffolder:
    def __init__(self, lib_dir: Path, project_dir: Path, package_name: str, module: str = "app") -> None:
        self.lib_dir = lib_dir.expanduser().resolve()
        self.project_dir = project_dir.expanduser().resolve()
        self.package_name = package_name
        self.module = module

    def run(self) -> ScaffoldResult:
        self._validate()
        main = self.project_dir / self.module / "src" / "main"
        result = ScaffoldResult(self.project_dir / self.module)
        for name in LIBRARIES:
            self._write_if_absent(main / "jniLibs" / ABI / name, (self.lib_dir / "lib" / name).read_bytes(), result)
        include = self.lib_dir / "include"
        for header in sorted(p for p in include.rglob("*") if p.is_file()):
            self._write_if_absent(main / "cpp" / "include" / header.relative_to(include), header.read_bytes(), result)

        env = Environment(
            loader=PackageLoader("mnn_cli", "templates/android"),
            undefined=StrictUndefined,
            keep_trailing_newline=True,
        )
        package_path = self.package_name.replace(".", "/")
        for template, target in (
            ("CMakeLists.txt.j2", main / "cpp" / "CMakeLists.txt"),
            ("mnn_jni.cpp.j2", main / "cpp" / "mnn_jni.cpp"),
            ("MnnLlmEngine.kt.j2", main / "java" / package_path / "MnnLlmEngine.kt"),
        ):
            text = env.get_template(template).render(package_name=self.package_name, package_path=package_path)
            self._write_if_absent(target, text.encode("utf-8"), result)
        return result

    def _validate(self) -> None:
        check_package_name(self.package_name)
        if not self.project_dir.is_dir():
            raise ScaffoldError(f"{self.project_dir} is not a folder")
        if not (self.project_dir / self.module).is_dir():
            raise ScaffoldError(
                f"{self.project_dir} has no '{self.module}' module; pass --module with your app module's folder"
            )
        missing = [f"lib/{name}" for name in LIBRARIES if not (self.lib_dir / "lib" / name).is_file()]
        if not (self.lib_dir / "include" / "llm" / "llm.hpp").is_file():
            missing.append("include/llm/llm.hpp")
        if missing:
            raise ScaffoldError(
                f"{self.lib_dir} is missing {', '.join(missing)}; run `mnn build-lib --target android` first"
            )

    @staticmethod
    def _write_if_absent(path: Path, data: bytes, result: ScaffoldResult) -> None:
        if path.exists():
            (result.unchanged if path.read_bytes() == data else result.kept).append(path)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        result.written.append(path)


def gradle_snippet(ndk_version: str | None) -> str:
    """What the user still has to add to the module's build.gradle.kts; mnn-cli doesn't edit Gradle files."""
    ndk_line = f'    ndkVersion = "{ndk_version}"\n' if ndk_version else ""
    return f"""android {{
{ndk_line}    defaultConfig {{
        minSdk = 24  // or higher
        ndk {{ abiFilters += "{ABI}" }}
        externalNativeBuild {{ cmake {{ arguments += "-DANDROID_STL=c++_static" }} }}
    }}
    externalNativeBuild {{ cmake {{ path = file("src/main/cpp/CMakeLists.txt") }} }}
}}
dependencies {{
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.0")
}}"""
