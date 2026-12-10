"""Builder tests run against a tiny fake CMake project, so they take seconds rather than a real MNN build."""

import json
import shutil

import pytest

from mnn_cli.core.builder import DIST_MARKER, STAMP, Builder, BuildError
from mnn_cli.platforms import PlatformFactory
from mnn_cli.platforms.base import Platform, PlatformInfo

pytestmark = pytest.mark.skipif(not (shutil.which("cmake") and shutil.which("ninja")), reason="needs cmake and ninja")

FAKE_PROJECT = """
cmake_minimum_required(VERSION 3.20)
project(fake NONE)
option(FAIL_BUILD "" OFF)
if(FAIL_BUILD)
  add_custom_target(boom ALL COMMAND ${CMAKE_COMMAND} -E false)
endif()
foreach(f bin/llm_demo bin/llm_bench lib/libMNN.so lib/libMNN_Express.so lib/libllm.so
          include/MNN/Interpreter.hpp include/llm/llm.hpp)
  get_filename_component(dir ${f} DIRECTORY)
  file(WRITE ${CMAKE_BINARY_DIR}/stage/${f} "")
  install(FILES ${CMAKE_BINARY_DIR}/stage/${f} DESTINATION ${dir})
endforeach()
"""


class FakePlatform(Platform):
    def __init__(self, flags=(), problems=()):
        super().__init__("x86_64")
        self.flags = ["-G", "Ninja", *flags]
        self.problems = list(problems)

    def info(self):
        return PlatformInfo("linux-x86_64", "linux", "x86_64", ".so")

    def cmake_flags(self):
        return list(self.flags)

    def validate_toolchain(self):
        return []

    def verify_install(self, prefix):
        return self.problems


@pytest.fixture
def project(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "CMakeLists.txt").write_text(FAKE_PROJECT)
    return src


def builder(tmp_path, src, platform=None, **kwargs):
    return Builder(platform or FakePlatform(), src, tmp_path / "out", tmp_path / "build", **kwargs)


def test_builds_installs_and_verifies(tmp_path, project):
    stages = []
    result = builder(tmp_path, project, on_stage=stages.append).run()
    assert (result.output / "lib" / "libMNN.so").exists()
    assert (result.output / DIST_MARKER).read_text().strip() == "linux-x86_64"
    assert len(result.artifacts) == 7
    assert result.log_path.read_text().startswith("$ cmake -S")
    assert stages[0] == "Configuring"
    assert json.loads((tmp_path / "build" / STAMP).read_text())["flags"] == ["-G", "Ninja"]


def test_build_failure_reports_stage_and_tail(tmp_path, project):
    with pytest.raises(BuildError) as err:
        builder(tmp_path, project, FakePlatform(["-DFAIL_BUILD=ON"])).run()
    assert err.value.stage == "build"
    assert err.value.tail


def test_verify_problems_fail_the_build(tmp_path, project):
    with pytest.raises(BuildError, match="checks") as err:
        builder(tmp_path, project, FakePlatform(problems=["libMNN.so: LOAD aligned to 0x1000"])).run()
    assert err.value.stage == "verify"
    assert "0x1000" in err.value.tail[0]


def test_changed_flags_start_a_fresh_build_dir(tmp_path, project):
    builder(tmp_path, project).run()
    leftover = tmp_path / "build" / "leftover"
    leftover.write_text("")
    builder(tmp_path, project).run()
    assert leftover.exists()  # same flags: incremental

    stages = []
    builder(tmp_path, project, FakePlatform(["-DSOMETHING=1"]), on_stage=stages.append).run()
    assert not leftover.exists()
    assert any("starting a fresh build dir" in s for s in stages)


def test_old_install_is_replaced_but_foreign_output_is_kept(tmp_path, project):
    out = tmp_path / "out"
    builder(tmp_path, project).run()
    stale = out / "lib" / "libMNN_Vulkan.so"
    stale.write_text("")
    builder(tmp_path, project).run()
    assert not stale.exists()

    foreign = tmp_path / "foreign"
    (foreign / "lib").mkdir(parents=True)
    (foreign / "lib" / "mine.so").write_text("")
    Builder(FakePlatform(), project, foreign, tmp_path / "build").run()
    assert (foreign / "lib" / "mine.so").exists()


def test_real_platforms_have_no_extra_checks_on_linux(tmp_path):
    assert PlatformFactory.detect("linux-x86_64").verify_install(tmp_path) == []
