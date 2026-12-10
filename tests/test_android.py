from pathlib import Path

import pytest

from mnn_cli.platforms import ToolchainError
from mnn_cli.platforms.android import (
    AndroidPlatform,
    parse_adb_devices,
    parse_mem_available_mb,
    release_name,
    resolve_ndk,
)


def make_ndk(path: Path, revision: str) -> Path:
    path.mkdir(parents=True)
    (path / "source.properties").write_text(f"Pkg.Desc = Android NDK\nPkg.Revision = {revision}\n")
    toolchain = path / "build" / "cmake"
    toolchain.mkdir(parents=True)
    (toolchain / "android.toolchain.cmake").write_text("")
    return path


def resolve(tmp_path, explicit=None, env=None):
    return resolve_ndk(explicit, env=env or {}, home=tmp_path / "home", cache_dir=tmp_path / "cache")


@pytest.mark.parametrize(
    ("version", "name"),
    [((27, 2, 12479018), "r27c"), ((27, 0, 1), "r27"), ((28, 2, 13676358), "r28c"), ((30, 0, 1), "r30")],
)
def test_release_name(version, name):
    assert release_name(version) == name


def test_prefers_r27c_over_newer(tmp_path):
    sdk = tmp_path / "home" / "Android" / "Sdk" / "ndk"
    make_ndk(sdk / "30.0.16248370", "30.0.16248370")
    make_ndk(sdk / "27.2.12479018", "27.2.12479018")
    assert resolve(tmp_path).ndk.version == (27, 2, 12479018)


def test_compares_versions_numerically_not_as_strings(tmp_path):
    sdk = tmp_path / "home" / "Android" / "Sdk" / "ndk"
    make_ndk(sdk / "9.9.9", "9.9.9")  # sorts after "28..." as a string
    make_ndk(sdk / "28.2.13676358", "28.2.13676358")
    make_ndk(sdk / "30.0.16248370", "30.0.16248370")
    assert resolve(tmp_path).ndk.version == (30, 0, 16248370)


def test_reads_version_from_source_properties_not_folder_name(tmp_path):
    make_ndk(tmp_path / "home" / "Android" / "Sdk" / "ndk" / "android-ndk-latest", "28.2.13676358")
    assert resolve(tmp_path).ndk.version == (28, 2, 13676358)


def test_rejects_ndk_older_than_r27(tmp_path):
    make_ndk(tmp_path / "home" / "Android" / "Sdk" / "ndk" / "26.3.11579264", "26.3.11579264")
    resolution = resolve(tmp_path)
    assert resolution.ndk is None
    assert any("older than r27" in note for note in resolution.notes)


def test_env_var_wins_over_sdk(tmp_path):
    make_ndk(tmp_path / "home" / "Android" / "Sdk" / "ndk" / "27.2.12479018", "27.2.12479018")
    env_ndk = make_ndk(tmp_path / "custom", "28.2.13676358")
    resolution = resolve(tmp_path, env={"ANDROID_NDK_HOME": str(env_ndk)})
    assert resolution.ndk.path == env_ndk
    assert resolution.ndk.origin == "$ANDROID_NDK_HOME"


def test_too_old_env_var_falls_through(tmp_path):
    make_ndk(tmp_path / "home" / "Android" / "Sdk" / "ndk" / "28.2.13676358", "28.2.13676358")
    old = make_ndk(tmp_path / "old", "25.2.9519653")
    resolution = resolve(tmp_path, env={"ANDROID_NDK": str(old)})
    assert resolution.ndk.version == (28, 2, 13676358)
    assert any("$ANDROID_NDK" in note for note in resolution.notes)


def test_explicit_ndk_is_not_overridden(tmp_path):
    old = make_ndk(tmp_path / "old", "26.1.10909125")
    make_ndk(tmp_path / "home" / "Android" / "Sdk" / "ndk" / "27.2.12479018", "27.2.12479018")
    assert resolve(tmp_path, explicit=old).ndk is None


def test_falls_back_to_cache(tmp_path):
    make_ndk(tmp_path / "cache" / "android-ndk-r27c", "27.2.12479018")
    resolution = resolve(tmp_path)
    assert resolution.ndk.origin == "mnn-cli cache"


def test_cmake_flags(tmp_path, monkeypatch):
    ndk = make_ndk(tmp_path / "ndk", "27.2.12479018")
    flags = AndroidPlatform("arm64-v8a", ndk=ndk).cmake_flags()
    assert f"-DCMAKE_TOOLCHAIN_FILE={ndk}/build/cmake/android.toolchain.cmake" in flags
    for flag in (
        "-DANDROID_ABI=arm64-v8a",
        "-DANDROID_PLATFORM=android-24",
        "-DANDROID_STL=c++_static",
        "-DMNN_BUILD_FOR_ANDROID_COMMAND=ON",
        "-DMNN_USE_LOGCAT=OFF",
        "-DMNN_OPENCL=OFF",
    ):
        assert flag in flags


def test_cmake_flags_without_ndk(tmp_path):
    with pytest.raises(ToolchainError, match="sdkmanager"):
        AndroidPlatform("arm64-v8a", ndk=tmp_path / "missing").cmake_flags()


def test_parse_adb_devices():
    output = "List of devices attached\nR58N12ABC\tdevice\nemulator-5554\tunauthorized\n\n"
    devices = parse_adb_devices(output)
    assert [(d.serial, d.state) for d in devices] == [("R58N12ABC", "device"), ("emulator-5554", "unauthorized")]


def test_parse_mem_available():
    assert parse_mem_available_mb("MemTotal: 3800000 kB\nMemAvailable:    1572864 kB\n") == 1536
    assert parse_mem_available_mb("MemTotal: 1 kB\n") is None


READELF_16K = """
Program Headers:
  Type           Offset   VirtAddr           PhysAddr           FileSiz  MemSiz   Flg Align
  PHDR           0x000040 0x0000000000000040 0x0000000000000040 0x000230 0x000230 R   0x8
  LOAD           0x000000 0x0000000000000000 0x0000000000000000 0x0a1b2c 0x0a1b2c R   0x4000
  LOAD           0x0a4000 0x00000000000a4000 0x00000000000a4000 0x3e8a10 0x3e8a10 R E 0x4000
  GNU_STACK      0x000000 0x0000000000000000 0x0000000000000000 0x000000 0x000000 RW  0x0
"""


def test_load_alignments():
    from mnn_cli.platforms.android import load_alignments

    assert load_alignments(READELF_16K) == [0x4000, 0x4000]
    assert load_alignments(READELF_16K.replace("R E 0x4000", "R E 0x1000")) == [0x4000, 0x1000]


def test_check_alignment_flags_4k_libraries(tmp_path):
    from mnn_cli.platforms.android import check_alignment

    readelf = tmp_path / "llvm-readelf"
    good = READELF_16K
    bad = READELF_16K.replace("R E 0x4000", "R E 0x1000")
    (tmp_path / "good.txt").write_text(good)
    (tmp_path / "bad.txt").write_text(bad)
    readelf.write_text('#!/bin/sh\ncase "$2" in *good*) cat "$2.txt";; *bad*) cat "$2.txt";; esac\n')
    readelf.chmod(0o755)
    problems = check_alignment(readelf, [tmp_path / "good", tmp_path / "bad"])
    assert len(problems) == 1 and problems[0].startswith("bad: LOAD aligned to 0x1000")
