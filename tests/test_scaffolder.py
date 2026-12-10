from pathlib import Path

import pytest
from typer.testing import CliRunner

from mnn_cli.cli import app
from mnn_cli.core.scaffolder import ScaffoldError, Scaffolder


def make_inputs(tmp_path: Path) -> tuple[Path, Path]:
    libs = tmp_path / "dist"
    for rel in ("lib/libMNN.so", "lib/libMNN_Express.so", "lib/libllm.so", "include/llm/llm.hpp", "include/MNN/a.hpp"):
        (libs / rel).parent.mkdir(parents=True, exist_ok=True)
        (libs / rel).write_text(rel)
    project = tmp_path / "project"
    (project / "app").mkdir(parents=True)
    return libs, project


def test_writes_libs_headers_and_sources(tmp_path):
    libs, project = make_inputs(tmp_path)
    result = Scaffolder(libs, project, "com.example.my_app").run()
    main = project / "app" / "src" / "main"
    assert (main / "jniLibs" / "arm64-v8a" / "libllm.so").read_text() == "lib/libllm.so"
    assert (main / "cpp" / "include" / "MNN" / "a.hpp").is_file()
    assert "max-page-size=16384" in (main / "cpp" / "CMakeLists.txt").read_text()
    assert '"com/example/my_app/MnnLlmEngine"' in (main / "cpp" / "mnn_jni.cpp").read_text()
    kotlin = (main / "java" / "com" / "example" / "my_app" / "MnnLlmEngine.kt").read_text()
    assert "package com.example.my_app\n" in kotlin
    assert len(result.written) == 8 and not result.kept


def test_never_overwrites(tmp_path):
    libs, project = make_inputs(tmp_path)
    Scaffolder(libs, project, "com.example.app").run()
    edited = project / "app" / "src" / "main" / "cpp" / "mnn_jni.cpp"
    edited.write_text("mine")
    result = Scaffolder(libs, project, "com.example.app").run()
    assert edited.read_text() == "mine"
    assert result.kept == [edited] and not result.written and len(result.unchanged) == 7


@pytest.mark.parametrize("name", ["app", "com.1x", "com.example.class", "com..x", "com.ex-ample"])
def test_rejects_bad_package_names(tmp_path, name):
    libs, project = make_inputs(tmp_path)
    with pytest.raises(ScaffoldError, match="package name"):
        Scaffolder(libs, project, name).run()


def test_needs_a_module_and_built_libs(tmp_path):
    libs, project = make_inputs(tmp_path)
    with pytest.raises(ScaffoldError, match="--module"):
        Scaffolder(libs, project, "com.example.app", module="mobile").run()
    with pytest.raises(ScaffoldError, match="build-lib"):
        Scaffolder(tmp_path / "nothing", project, "com.example.app").run()
    assert not (project / "app" / "src").exists()


def test_cli(tmp_path):
    libs, project = make_inputs(tmp_path)
    args = ["scaffold", "--project-dir", str(project), "--lib-dir", str(libs), "--package-name", "com.example.app"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "abiFilters" in result.output
