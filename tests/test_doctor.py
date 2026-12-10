from mnn_cli import paths
from mnn_cli.core.doctor import output_checks, source_checks
from mnn_cli.platforms import PlatformFactory, Status


def by_name(checks):
    return {c.name: c for c in checks}


def test_bundled_source_is_found_and_patched():
    source = paths.resolve_mnn_src()
    assert source.origin == "bundled"
    checks = by_name(source_checks(PlatformFactory.detect("linux-x86_64"), source))
    assert checks["Location"].status is Status.PASS
    assert checks["Upstream"].status is Status.PASS
    assert "3 patches" in checks["Upstream"].detail


def test_source_without_upstream_file_warns(tmp_path):
    (tmp_path / "CMakeLists.txt").write_text("")
    checks = by_name(source_checks(PlatformFactory.detect("macos-arm64"), paths.resolve_mnn_src(tmp_path)))
    assert checks["Upstream"].status is Status.WARN


def test_missing_source_fails(tmp_path):
    checks = by_name(source_checks(PlatformFactory.detect("macos-arm64"), paths.resolve_mnn_src(tmp_path / "nope")))
    assert checks["Location"].status is Status.FAIL


def test_outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("MNN_CLI_HOME", str(tmp_path))
    platform = PlatformFactory.detect("linux-x86_64")
    checks = by_name(output_checks(platform))
    assert checks["Built libraries"].status is Status.WARN
    assert "none yet" in checks["Built libraries"].detail

    dist = paths.dist_dir(platform.target_id)
    for rel in platform.expected_artifacts():
        (dist / rel).parent.mkdir(parents=True, exist_ok=True)
        (dist / rel).write_text("")
    assert by_name(output_checks(platform))["Built libraries"].status is Status.PASS
