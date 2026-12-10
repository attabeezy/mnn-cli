from pathlib import Path

import pytest
from typer.testing import CliRunner

from mnn_cli.cli import app
from mnn_cli.core import runner
from mnn_cli.core.runner import AdbRunner, BenchError, LocalRunner, parse_bench_output, parse_vm_stat
from mnn_cli.platforms import PlatformFactory

OUTPUT = """prompt tokens num = 21
decode tokens num = 128
prefill speed = 114.50 tok/s
 decode speed = 33.25 tok/s
 vision speed = 0.000 MP/s
"""


def make_model(tmp_path: Path) -> Path:
    model = tmp_path / "model"
    model.mkdir()
    for name in ("config.json", "llm.mnn", "llm.mnn.weight", ".export.log"):
        (model / name).write_text("x")
    return model


def make_dist(tmp_path: Path, script: str) -> Path:
    dist = tmp_path / "dist"
    (dist / "bin").mkdir(parents=True)
    (dist / "lib").mkdir()
    (dist / "lib" / "libMNN.so").write_text("x")
    demo = dist / "bin" / "llm_demo"
    demo.write_text(f"#!/bin/sh\n{script}\n")
    demo.chmod(0o755)
    return dist


def test_parses_speeds_and_token_counts():
    result = parse_bench_output(OUTPUT)
    assert (result.prefill_tps, result.decode_tps) == (114.50, 33.25)
    assert (result.prompt_tokens, result.decode_tokens) == (21, 128)


def test_missing_speeds_keeps_the_output_tail():
    with pytest.raises(BenchError) as err:
        parse_bench_output("LLM init error")
    assert err.value.tail == ["LLM init error"]


def test_prompt_is_one_line_that_llm_demo_will_not_skip():
    assert runner.prompt_line("two\nlines ") == "two lines\n"
    assert runner.prompt_line("# heading") == " # heading\n"
    with pytest.raises(BenchError):
        runner.prompt_line("  \n")


def test_ram_warning_only_when_the_model_is_large():
    assert runner.ram_warning(100, 1000, "x") is None
    assert runner.ram_warning(800, 1000, "x") is not None
    assert runner.ram_warning(800, None, "x") is None


def test_parse_vm_stat():
    output = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               64.\n"
        "Pages inactive:                           64.\n"
    )
    assert parse_vm_stat(output) == 2
    assert parse_vm_stat("nonsense") is None


def test_platform_picks_the_runner():
    assert PlatformFactory.detect("linux-x86_64").bench_runner() is LocalRunner
    assert PlatformFactory.detect("android").bench_runner() is AdbRunner


def test_local_run(tmp_path):
    model = make_model(tmp_path)
    dist = make_dist(tmp_path, f'echo "$@" > {tmp_path}/args\ncat "$2" >> {tmp_path}/args\ncat <<EOF\n{OUTPUT}EOF')
    result = LocalRunner(dist).run(model, "hi there", 16)
    assert result.decode_tps == 33.25
    args = (tmp_path / "args").read_text()
    assert args == f"{model}/config.json prompt.txt 16\nhi there\n"


def test_local_failure_reports_the_output(tmp_path):
    dist = make_dist(tmp_path, "echo boom; exit 3")
    with pytest.raises(BenchError, match="exit code 3") as err:
        LocalRunner(dist).run(make_model(tmp_path))
    assert err.value.tail == ["boom"]


def test_needs_a_built_demo_and_a_model(tmp_path):
    with pytest.raises(BenchError, match="build-lib"):
        LocalRunner(tmp_path / "empty").run(make_model(tmp_path))
    with pytest.raises(BenchError, match="config.json"):
        LocalRunner(tmp_path / "empty").run(tmp_path)


def fake_adb(tmp_path: Path, monkeypatch, devices: str, abi: str = "arm64-v8a", demo: str = "cat output") -> Path:
    """An adb that logs its arguments and answers the questions AdbRunner asks."""
    (tmp_path / "output").write_text(OUTPUT)
    log = tmp_path / "adb.log"
    adb = tmp_path / "adb"
    adb.write_text(
        f"""#!/bin/sh
cd {tmp_path}
echo "$@" >> adb.log
case "$*" in
  devices) printf 'List of devices attached\\n{devices}' ;;
  *getprop*) echo {abi} ;;
  *meminfo*) echo 'MemAvailable: 4000000 kB' ;;
  *llm_demo\\ model*) {demo} ;;
esac
"""
    )
    adb.chmod(0o755)
    monkeypatch.setattr(runner, "find_adb", lambda: str(adb))
    return log


def test_adb_pushes_runs_and_cleans_up(tmp_path, monkeypatch):
    log = fake_adb(tmp_path, monkeypatch, "SER1\\tdevice\\n")
    result = AdbRunner(make_dist(tmp_path, "")).run(make_model(tmp_path), max_tokens=8)
    assert result.prefill_tps == 114.50
    calls = log.read_text()
    assert "-s SER1 push" in calls
    assert "model/llm.mnn.weight" in calls and "libMNN.so" in calls
    assert ".export.log" not in calls
    assert "LD_LIBRARY_PATH=/data/local/tmp/mnn_bench ./llm_demo model/config.json prompt.txt 8" in calls
    assert calls.rstrip().endswith("shell rm -rf /data/local/tmp/mnn_bench")


def test_adb_cleans_up_after_a_failed_run(tmp_path, monkeypatch):
    log = fake_adb(tmp_path, monkeypatch, "SER1\\tdevice\\n", demo="echo killed; exit 137")
    with pytest.raises(BenchError, match="137"):
        AdbRunner(make_dist(tmp_path, "")).run(make_model(tmp_path))
    assert log.read_text().rstrip().endswith("shell rm -rf /data/local/tmp/mnn_bench")


@pytest.mark.parametrize(
    ("devices", "abi", "message"),
    [
        ("", "arm64-v8a", "not connected"),
        ("SER1\\tunauthorized\\n", "arm64-v8a", "not usable"),
        ("A\\tdevice\\nB\\tdevice\\n", "arm64-v8a", "--device-id"),
        ("SER1\\tdevice\\n", "x86_64", "ABI is x86_64"),
    ],
)
def test_adb_refuses_unusable_devices(tmp_path, monkeypatch, devices, abi, message):
    fake_adb(tmp_path, monkeypatch, devices, abi)
    with pytest.raises(BenchError, match=message):
        AdbRunner(make_dist(tmp_path, "")).run(make_model(tmp_path))


def test_cli_prints_a_table(tmp_path, monkeypatch):
    monkeypatch.setenv("MNN_CLI_HOME", str(tmp_path / "home"))
    target = PlatformFactory.detect().target_id
    dist = make_dist(tmp_path, f"cat <<EOF\n{OUTPUT}EOF")
    (tmp_path / "home" / "dist").mkdir(parents=True)
    dist.rename(tmp_path / "home" / "dist" / target)
    result = CliRunner().invoke(app, ["bench", "--model-dir", str(make_model(tmp_path))])
    assert result.exit_code == 0, result.output
    assert "114.50" in result.output and "33.25" in result.output
