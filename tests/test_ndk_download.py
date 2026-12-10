import hashlib
import os
import stat
import zipfile

import pytest

from mnn_cli.core import ndk_download
from mnn_cli.core.ndk_download import DownloadError, NdkArchive, archive_for_host, extract, install_ndk
from mnn_cli.platforms.android import read_ndk


def add_symlink(zf, name, target):
    info = zipfile.ZipInfo(name)
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    zf.writestr(info, target)


def add_file(zf, name, data, mode=0o644):
    info = zipfile.ZipInfo(name)
    info.external_attr = (stat.S_IFREG | mode) << 16
    zf.writestr(info, data)


def fake_ndk_zip(path):
    with zipfile.ZipFile(path, "w") as zf:
        add_file(zf, "android-ndk-r27c/source.properties", "Pkg.Revision = 27.2.12479018\n")
        add_file(zf, "android-ndk-r27c/bin/clang-18", "#!/bin/sh\n", 0o755)
        add_symlink(zf, "android-ndk-r27c/bin/clang", "clang-18")
    return path


def test_extract_keeps_modes_and_symlinks(tmp_path):
    extract(fake_ndk_zip(tmp_path / "ndk.zip"), tmp_path / "out")
    bin_dir = tmp_path / "out" / "android-ndk-r27c" / "bin"
    assert os.access(bin_dir / "clang-18", os.X_OK)
    assert (bin_dir / "clang").is_symlink() and os.readlink(bin_dir / "clang") == "clang-18"


@pytest.mark.parametrize("name", ["../evil", "/abs/evil"])
def test_extract_rejects_paths_outside_dest(tmp_path, name):
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as zf:
        add_file(zf, name, "x")
    with pytest.raises(DownloadError, match="unsafe"):
        extract(tmp_path / "bad.zip", tmp_path / "out")


def test_extract_rejects_absolute_symlinks(tmp_path):
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as zf:
        add_symlink(zf, "link", "/etc/passwd")
    with pytest.raises(DownloadError, match="absolute symlink"):
        extract(tmp_path / "bad.zip", tmp_path / "out")


def local_archive(zip_path, sha1=None):
    data = zip_path.read_bytes()
    return NdkArchive(zip_path.as_uri(), len(data), sha1 or hashlib.sha1(data).hexdigest())


def test_install_ndk_end_to_end(tmp_path):
    archive = local_archive(fake_ndk_zip(tmp_path / "ndk.zip"))
    seen = []
    root = install_ndk(tmp_path / "cache", archive, lambda done, total: seen.append((done, total)))
    assert root == tmp_path / "cache" / "android-ndk-r27c"
    assert read_ndk(root, "cache").version == (27, 2, 12479018)
    assert seen[-1] == (archive.size, archive.size)
    assert [p.name for p in (tmp_path / "cache").iterdir()] == ["android-ndk-r27c"]  # temp files gone


def test_checksum_mismatch_is_rejected(tmp_path):
    archive = local_archive(fake_ndk_zip(tmp_path / "ndk.zip"), sha1="0" * 40)
    with pytest.raises(DownloadError, match="checksum"):
        install_ndk(tmp_path / "cache", archive)
    assert not (tmp_path / "cache" / "android-ndk-r27c").exists()


def test_archive_for_host():
    assert archive_for_host("linux").url.endswith("android-ndk-r27c-linux.zip")
    assert archive_for_host("darwin").url.endswith("android-ndk-r27c-darwin.zip")
    with pytest.raises(DownloadError):
        archive_for_host("win32")


def test_pinned_archives_are_r27c():
    for archive in ndk_download.ARCHIVES.values():
        assert "r27c" in archive.url and len(archive.sha1) == 40
