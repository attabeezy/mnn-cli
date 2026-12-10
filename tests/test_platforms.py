import pytest

from mnn_cli.platforms import PlatformFactory, UnknownTarget, host_target_id, resolve_target_id
from mnn_cli.platforms.android import AndroidPlatform
from mnn_cli.platforms.linux import LinuxPlatform
from mnn_cli.platforms.macos import MacosPlatform


@pytest.mark.parametrize(
    ("sys_platform", "machine", "expected"),
    [
        ("linux", "x86_64", "linux-x86_64"),
        ("linux", "AMD64", "linux-x86_64"),
        ("linux", "aarch64", "linux-aarch64"),
        ("linux", "arm64", "linux-aarch64"),
        ("darwin", "arm64", "macos-arm64"),
        ("darwin", "x86_64", "macos-x86_64"),
    ],
)
def test_host_target_id(sys_platform, machine, expected):
    assert host_target_id(sys_platform, machine) == expected


@pytest.mark.parametrize(("sys_platform", "machine"), [("win32", "x86_64"), ("linux", "riscv64")])
def test_host_target_id_unsupported(sys_platform, machine):
    with pytest.raises(UnknownTarget):
        host_target_id(sys_platform, machine)


def test_android_alias():
    assert resolve_target_id("android") == "android-arm64-v8a"


def test_unknown_target_lists_known_ids():
    with pytest.raises(UnknownTarget, match="linux-x86_64"):
        resolve_target_id("windows-x86_64")


@pytest.mark.parametrize(
    ("target", "cls", "suffix"),
    [
        ("linux-x86_64", LinuxPlatform, ".so"),
        ("macos-arm64", MacosPlatform, ".dylib"),
        ("android", AndroidPlatform, ".so"),
    ],
)
def test_factory(target, cls, suffix):
    platform = PlatformFactory.detect(target)
    assert isinstance(platform, cls)
    assert platform.info().lib_suffix == suffix
    assert f"lib/libllm{suffix}" in platform.expected_artifacts()


def test_mvp_builds_cpu_only():
    flags = PlatformFactory.detect("linux-x86_64").cmake_flags()
    assert "-DMNN_BUILD_LLM=ON" in flags
    assert not any(f.startswith(("-DMNN_OPENCL=ON", "-DMNN_VULKAN=ON", "-DMNN_METAL=ON")) for f in flags)
    assert "-DMNN_CPU_WEIGHT_DEQUANT_GEMM=ON" not in flags  # no longer exists in MNN


def test_macos_sets_architecture():
    assert "-DCMAKE_OSX_ARCHITECTURES=arm64" in PlatformFactory.detect("macos-arm64").cmake_flags()
