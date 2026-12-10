"""Download NDK r27c into mnn-cli's cache when no usable NDK is installed."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import sys
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..platforms.android import read_ndk

BASE_URL = "https://dl.google.com/android/repository/"
LICENSE_URL = "https://developer.android.com/studio/terms"
INSTALL_NAME = "android-ndk-r27c"


@dataclass(frozen=True)
class NdkArchive:
    url: str
    size: int
    sha1: str


# Sizes and checksums from Google's SDK repository manifest (repository2-3.xml, package ndk;27.2.12479018).
ARCHIVES = {
    "linux": NdkArchive(BASE_URL + "android-ndk-r27c-linux.zip", 663_987_688, "090e8083a715fdb1a3e402d0763c388abb03fb4e"),
    "darwin": NdkArchive(BASE_URL + "android-ndk-r27c-darwin.zip", 836_128_272, "0217c10ffbec496bb9fbfbb3c6fc2477c6b77297"),
}


class DownloadError(RuntimeError):
    pass


def archive_for_host(sys_platform: str | None = None) -> NdkArchive:
    sys_platform = sys_platform or sys.platform
    key = "linux" if sys_platform.startswith("linux") else sys_platform
    if key not in ARCHIVES:
        raise DownloadError(f"no NDK download for host '{sys_platform}'; install NDK r27c with Android Studio's SDK Manager")
    return ARCHIVES[key]


Progress = Callable[[int, int], None]  # (bytes so far, total bytes)


def download(archive: NdkArchive, dest: Path, progress: Progress | None = None) -> None:
    sha1 = hashlib.sha1()
    done = 0
    try:
        with urllib.request.urlopen(archive.url, timeout=60) as response, dest.open("wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
                sha1.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, archive.size)
    except OSError as err:
        raise DownloadError(f"download of {archive.url} failed: {err}") from err
    if done != archive.size or sha1.hexdigest() != archive.sha1:
        raise DownloadError(
            f"{archive.url} doesn't match its published checksum "
            f"({done} bytes, sha1 {sha1.hexdigest()}; expected {archive.size} bytes, sha1 {archive.sha1})"
        )


def extract(zip_path: Path, dest: Path) -> None:
    """Unzip keeping file modes and symlinks, which zipfile.extractall drops (the NDK's clang is a symlink)."""
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            target = (dest / info.filename).resolve()
            if target != root and root not in target.parents:
                raise DownloadError(f"unsafe path in archive: {info.filename}")
            mode = info.external_attr >> 16
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif stat.S_ISLNK(mode):
                link = zf.read(info).decode("utf-8")
                if os.path.isabs(link):
                    raise DownloadError(f"absolute symlink in archive: {info.filename} -> {link}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.unlink(missing_ok=True)
                os.symlink(link, target)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, target.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if mode & 0o777:
                    target.chmod(mode & 0o777)


def find_ndk_root(directory: Path, max_depth: int = 4) -> Path | None:
    """The folder holding source.properties: android-ndk-r27c/ on Linux, deeper inside the macOS app bundle."""
    level = [directory]
    for _ in range(max_depth + 1):
        for folder in level:
            if read_ndk(folder, "") is not None:
                return folder
        level = [child for folder in level for child in sorted(folder.iterdir()) if child.is_dir() and not child.is_symlink()]
    return None


def install_ndk(cache_dir: Path, archive: NdkArchive | None = None, progress: Progress | None = None) -> Path:
    """Download, verify and unpack r27c into cache_dir/android-ndk-r27c; returns the NDK root."""
    archive = archive or archive_for_host()
    cache_dir.mkdir(parents=True, exist_ok=True)
    final = cache_dir / INSTALL_NAME
    with tempfile.TemporaryDirectory(dir=cache_dir, prefix=".download-") as tmp:
        tmp_path = Path(tmp)
        zip_path = tmp_path / "ndk.zip"
        download(archive, zip_path, progress)
        unpacked = tmp_path / "unpacked"
        extract(zip_path, unpacked)
        zip_path.unlink()
        root = find_ndk_root(unpacked)
        if root is None:
            raise DownloadError("the downloaded archive has no NDK in it (no source.properties)")
        if final.exists():
            shutil.rmtree(final)
        root.rename(final)
    return final
