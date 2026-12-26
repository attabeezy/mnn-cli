"""Converter tests swap the subprocess runner for a fake, so no venv, torch or network is needed."""

import json
import sys
from pathlib import Path

import pytest

from mnn_cli import paths
from mnn_cli.core import converter as conv
from mnn_cli.core.converter import ConvertError, Converter, is_repo_id, resolve_profile


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MNN_CLI_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture
def src(tmp_path):
    export = tmp_path / "mnn" / "transformers" / "llm" / "export"
    export.mkdir(parents=True)
    (export / "requirements.txt").write_text("torch\nMNN\n")
    return tmp_path / "mnn"


class FakeRunner:
    """Records commands and imitates what venv creation, install, download and export leave behind."""

    def __init__(self, weight_bytes=0):
        self.calls = []
        self.weight_bytes = weight_bytes

    def __call__(self, stage, cmd, cwd):
        self.calls.append((stage, cmd, cwd))
        if stage == "venv":
            python = Path(cmd[-1]) / "bin" / "python"
            python.parent.mkdir(parents=True)
            python.write_text("")
        elif stage == "build":
            build_dir = Path(cmd[cmd.index("--build") + 1])
            (build_dir / "MNNConvert").write_text("")
        elif stage == "download":
            dest = Path(cmd[-1])
            dest.mkdir(parents=True)
            (dest / "config.json").write_text("{}")
        elif stage == "export":
            dst = Path(cmd[cmd.index("--dst_path") + 1])
            (dst / "config.json").write_text(json.dumps({"llm_model": "llm.mnn", "thread_num": 4}))
            (dst / "llm.mnn").write_text("")
            (dst / "llm.mnn.weight").write_bytes(b"\0" * self.weight_bytes)
            (dst / ".export.log").write_text("log")

    def stages(self):
        return [c[0] for c in self.calls]


def hf_model(tmp_path):
    model = tmp_path / "Qwen3-0.6B"
    model.mkdir()
    (model / "config.json").write_text("{}")
    return model


@pytest.mark.parametrize(
    ("profile", "mem", "expected"),
    [("low-ram", None, "low-ram"), ("fp16", None, "fp16"), ("auto", 4096, "low-ram"), ("auto", 16384, "fp16"), ("auto", None, "low-ram")],
)
def test_resolve_profile(profile, mem, expected, monkeypatch):
    monkeypatch.setattr(conv, "host_mem_available_mb", lambda: None)
    assert resolve_profile(profile, mem) == expected


def test_unknown_profile():
    with pytest.raises(ConvertError, match="unknown profile"):
        resolve_profile("int8")


def test_is_repo_id(tmp_path):
    assert is_repo_id("Qwen/Qwen3-0.6B")
    assert not is_repo_id("just-a-name")
    assert not is_repo_id("a/b/c")
    assert not is_repo_id(str(hf_model(tmp_path)))


def test_low_ram_export_from_local_folder(tmp_path, home, src, monkeypatch):
    monkeypatch.setattr(conv.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    runner = FakeRunner()
    result = Converter(src, runner=runner).run(str(hf_model(tmp_path)), None, "low-ram")

    assert runner.stages() == ["venv", "install", "configure", "build", "export"]
    venv_cmd, install_cmd = runner.calls[0][1], runner.calls[1][1]
    assert venv_cmd[:4] == ["/usr/bin/uv", "venv", "--python", "3.12"]
    assert "--torch-backend" in install_cmd and "cpu" in install_cmd

    configure = runner.calls[2][1]
    assert configure[:3] == ["cmake", "-S", str(src)] and "-DMNN_BUILD_CONVERTER=ON" in configure

    stage, cmd, cwd = runner.calls[4]
    out = home / "models" / "Qwen3-0.6B-low-ram"
    assert cwd == out  # not the (possibly read-only) vendored source
    assert cmd[1:] == [
        str(conv.export_dir(src) / "llmexport.py"), "--path", str(tmp_path / "Qwen3-0.6B"), "--export", "mnn",
        "--dst_path", str(out), "--mnnconvert", str(home / "build" / "mnnconvert" / "MNNConvert"),
        "--quant_bit", "4", "--quant_block", "64",
    ]
    assert not (out / ".export.log").exists()
    config = json.loads((result.output / "config.json").read_text())
    assert config == {"llm_model": "llm.mnn", "thread_num": 4, "use_mmap": True}
    assert result.output == home / "models" / "Qwen3-0.6B-low-ram"


def test_fp16_leaves_config_alone_and_reuses_venv(tmp_path, home, src, monkeypatch):
    monkeypatch.setattr(conv.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    runner = FakeRunner()
    converter = Converter(src, runner=runner)
    out = tmp_path / "out"
    converter.run(str(hf_model(tmp_path)), out, "fp16")
    assert "use_mmap" not in json.loads((out / "config.json").read_text())
    assert "--quant_bit" in runner.calls[-1][1] and runner.calls[-1][1][-1] == "16"

    runner.calls.clear()
    converter.run(str(tmp_path / "Qwen3-0.6B"), out, "fp16")
    assert runner.stages() == ["build", "export"]  # venv reused, MNNConvert not reconfigured


def test_changed_requirements_reinstall(tmp_path, home, src, monkeypatch):
    monkeypatch.setattr(conv.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    runner = FakeRunner()
    converter = Converter(src, runner=runner)
    converter.ensure_venv()
    (conv.export_dir(src) / "requirements.txt").write_text("torch\nMNN\nnew-dep\n")
    runner.calls.clear()
    converter.ensure_venv()
    assert runner.stages() == ["install"]


def test_repo_id_is_downloaded_first(tmp_path, home, src, monkeypatch):
    monkeypatch.setattr(conv.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    runner = FakeRunner()
    result = Converter(src, runner=runner).run("Qwen/Qwen3-0.6B", None, "low-ram")
    stage, cmd, _ = runner.calls[4]
    assert stage == "download"
    assert cmd[-2:] == ["Qwen/Qwen3-0.6B", str(home / "hf" / "Qwen--Qwen3-0.6B")]
    assert runner.calls[5][1][3] == str(home / "hf" / "Qwen--Qwen3-0.6B")
    assert result.output.name == "Qwen3-0.6B-low-ram"


def test_without_uv_or_supported_python(tmp_path, home, src, monkeypatch):
    monkeypatch.setattr(conv.shutil, "which", lambda name: None)
    monkeypatch.setattr(conv, "find_system_python", lambda: None)
    with pytest.raises(ConvertError, match="install uv"):
        Converter(src, runner=FakeRunner()).ensure_venv()


def test_bad_inputs(tmp_path, home, src, monkeypatch):
    monkeypatch.setattr(conv.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    converter = Converter(src, runner=FakeRunner())
    (tmp_path / "empty").mkdir()
    with pytest.raises(ConvertError, match="no config.json"):
        converter.run(str(tmp_path / "empty"), None, "low-ram")
    with pytest.raises(ConvertError, match="neither a folder"):
        converter.run("not-a-repo", None, "low-ram")


def test_bundled_source_has_llmexport():
    src = paths.resolve_mnn_src().path
    assert (conv.export_dir(src) / "llmexport.py").is_file()
    assert (conv.export_dir(src) / "requirements.txt").is_file()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="ELF and GNU ld only; convert clears execstack on Linux only")
def test_clear_execstack_on_real_elf(tmp_path):
    import shutil as sh
    import subprocess

    cc = sh.which("cc") or sh.which("gcc")
    if not cc:
        pytest.skip("needs a C compiler")
    (tmp_path / "x.c").write_text("int f(void) { return 1; }\n")
    lib = tmp_path / "libx.so"
    subprocess.run([cc, "-shared", "-fPIC", "-Wl,-z,execstack", "-o", lib, tmp_path / "x.c"], check=True, capture_output=True)
    assert conv.clear_execstack(lib) is True
    assert conv.clear_execstack(lib) is False  # already clear
    out = subprocess.run(["readelf", "-lW", lib], capture_output=True, text=True).stdout
    stack = next(line for line in out.splitlines() if "GNU_STACK" in line)
    assert "RW " in stack and "RWE" not in stack


def test_mnn_wheel_libraries(tmp_path):
    site = tmp_path / "lib" / "python3.12" / "site-packages"
    (site / "mnn-3.6.2.dist-info").mkdir(parents=True)
    (site / "torch-2.0.dist-info").mkdir()
    for name in ("_mnncengine.cpython-312-x86_64-linux-gnu.so", "MNN/__init__.py", "torch/lib/libtorch.so"):
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text("")
    (site / "mnn-3.6.2.dist-info" / "RECORD").write_text(
        "_mnncengine.cpython-312-x86_64-linux-gnu.so,sha256=x,1\nMNN/__init__.py,sha256=y,1\n"
    )
    (site / "torch-2.0.dist-info" / "RECORD").write_text("torch/lib/libtorch.so,sha256=z,1\n")
    assert [p.name for p in conv.mnn_wheel_libraries(tmp_path)] == ["_mnncengine.cpython-312-x86_64-linux-gnu.so"]


@pytest.mark.parametrize(("profile", "weight_bytes", "ok"), [("low-ram", 250_000, True), ("low-ram", 10_000, False), ("fp16", 1_000_000, True), ("fp16", 100_000, False)])
def test_weight_size_check(tmp_path, home, src, monkeypatch, profile, weight_bytes, ok):
    monkeypatch.setattr(conv.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    model = hf_model(tmp_path)
    (model / "model.safetensors").write_bytes(b"\0" * 1_000_000)  # 4-bit should give ~250 KB, fp16 ~1 MB
    converter = Converter(src, runner=FakeRunner(weight_bytes))
    if ok:
        converter.run(str(model), tmp_path / "out", profile)
    else:
        with pytest.raises(ConvertError, match="dropped weights"):
            converter.run(str(model), tmp_path / "out", profile)


def test_bundled_source_has_converter():
    src = paths.resolve_mnn_src().path
    assert (src / "tools" / "converter" / "source").is_dir()
    assert (src / "3rd_party" / "protobuf").is_dir()
