from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.table import Table

from . import __version__, paths
from .core.builder import Builder, BuildError, default_jobs
from .core.doctor import host_checks, run_doctor, source_checks
from .platforms import Check, Platform, PlatformFactory, Status, ToolchainError, UnknownTarget, host_target_id

app = typer.Typer(
    help=(
        "Build, convert, benchmark and package MNN LLMs for Linux, macOS and Android.\n\n"
        "Not to be confused with MNN's own `mnncli`, which serves already-converted models on a device."
    ),
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

STATUS_STYLE = {
    Status.PASS: "[green]✓ pass[/green]",
    Status.WARN: "[yellow]! warn[/yellow]",
    Status.FAIL: "[red]✗ fail[/red]",
}

TargetOption = Annotated[
    Optional[str],
    typer.Option("--target", "-t", help="Target ID, e.g. linux-x86_64 or android (= android-arm64-v8a). Default: this host."),
]
MnnSrcOption = Annotated[
    Optional[Path],
    typer.Option("--mnn-src", help="MNN source to use instead of the bundled copy (or set MNN_CLI_SRC)."),
]
NdkOption = Annotated[Optional[Path], typer.Option("--ndk", help="Android NDK to use (r27 or newer).")]
DeviceOption = Annotated[Optional[str], typer.Option("--device-id", help="adb serial, when several devices are connected.")]


def _version(value: bool) -> None:
    if value:
        console.print(f"mnn-cli {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version and exit.")
    ] = False,
) -> None:
    pass


def render(checks: list[Check], title: str) -> None:
    table = Table(title=title, title_justify="left", show_lines=False)
    table.add_column("Check", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Detail", overflow="fold")
    section = None
    for check in checks:
        if check.section != section:
            section = check.section
            table.add_row(f"[bold]{section}[/bold]", "", "")
        table.add_row(f"  {check.name}", STATUS_STYLE[check.status], check.detail)
    console.print(table)


@app.command()
def doctor(
    target: TargetOption = None,
    mnn_src: MnnSrcOption = None,
    ndk: NdkOption = None,
    device_id: DeviceOption = None,
) -> None:
    """Check the toolchain, MNN source and outputs for a target."""
    platform = _detect(target, ndk=ndk, device_id=device_id)

    checks = run_doctor(platform, paths.resolve_mnn_src(mnn_src))
    render(checks, f"mnn doctor: {platform.target_id}")

    failed = sum(c.status is Status.FAIL for c in checks)
    warned = sum(c.status is Status.WARN for c in checks)
    if failed:
        console.print(f"[red]{failed} failed[/red], {warned} warnings")
        raise typer.Exit(1)
    console.print(f"[green]Ready to build {platform.target_id}[/green]" + (f" ({warned} warnings)" if warned else ""))


def _detect(target: str | None, **kwargs) -> Platform:
    try:
        return PlatformFactory.detect(target, **kwargs)
    except UnknownTarget as err:
        raise typer.BadParameter(str(err), param_hint="--target") from err


def _offer_ndk_download(platform: Platform, yes: bool) -> Platform:
    """No usable NDK found: offer to fetch r27c into mnn-cli's cache, then retarget at it."""
    from rich.progress import BarColumn, DownloadColumn, Progress, TimeRemainingColumn, TransferSpeedColumn

    from .core.ndk_download import LICENSE_URL, DownloadError, archive_for_host, install_ndk

    try:
        archive = archive_for_host()
    except DownloadError as err:
        console.print(f"[red]{err}[/red]")
        raise typer.Exit(1) from err
    cache = paths.ndk_cache()
    console.print(
        f"No Android NDK r27 or newer was found. mnn-cli can download NDK r27c "
        f"({archive.size / 1e6:.0f} MB) from dl.google.com into {cache}.\n"
        f"The NDK is covered by the Android SDK License: {LICENSE_URL}"
    )
    if not yes:
        if not sys.stdin.isatty():
            console.print("[red]Not downloading without a terminal to confirm; pass --yes or --ndk.[/red]")
            raise typer.Exit(1)
        if not typer.confirm("Accept the license and download NDK r27c?", default=False):
            raise typer.Exit(1)

    with Progress("[progress.description]{task.description}", BarColumn(), DownloadColumn(), TransferSpeedColumn(),
                  TimeRemainingColumn(), console=console) as bar:
        task = bar.add_task("NDK r27c", total=archive.size)
        try:
            root = install_ndk(cache, archive, lambda done, total: bar.update(task, completed=done))
        except DownloadError as err:
            console.print(f"[red]{err}[/red]")
            raise typer.Exit(1) from err
    console.print(f"[green]Installed NDK r27c at {root}[/green]")
    return PlatformFactory.detect(platform.target_id, ndk=root)


@app.command("build-lib")
def build_lib(
    target: TargetOption = None,
    mnn_src: MnnSrcOption = None,
    ndk: NdkOption = None,
    output: Annotated[
        Optional[Path], typer.Option("--output", "-o", help="Install prefix. Default: ~/.mnn-cli/dist/<target>.")
    ] = None,
    clean: Annotated[bool, typer.Option("--clean", help="Delete the build dir first and build from scratch.")] = False,
    jobs: Annotated[Optional[int], typer.Option("--jobs", "-j", min=1, help="Parallel compile jobs. Default: CPU count.")] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Print all CMake and compiler output.")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Download NDK r27c without asking if none is installed.")] = False,
) -> None:
    """Build MNN's libraries, llm_demo and llm_bench for a target (CPU backend)."""
    platform = _detect(target, ndk=ndk)
    source = paths.resolve_mnn_src(mnn_src)

    from .platforms.android import AndroidPlatform

    if isinstance(platform, AndroidPlatform) and ndk is None and platform.ndk_resolution.ndk is None:
        platform = _offer_ndk_download(platform, yes)

    checks = [*host_checks(), *platform.build_checks(), *source_checks(platform, source)]
    failed = [c for c in checks if c.status is Status.FAIL]
    if failed:
        render(failed, f"Can't build {platform.target_id}")
        raise typer.Exit(1)
    for check in checks:
        if check.name in ("NDK", "C++ compiler", "Xcode command-line tools", "Location"):
            console.print(f"[dim]{check.name}: {check.detail}[/dim]")

    target_id = platform.target_id
    out = (output.expanduser().resolve() if output else paths.dist_dir(target_id))
    assert source.path is not None
    builder = Builder(platform, source.path, out, paths.build_dir(target_id), jobs=jobs or default_jobs(), clean=clean)

    try:
        if verbose:
            builder.on_stage = lambda stage: console.print(f"[bold]{stage}[/bold]")
            builder.on_line = lambda line: console.print(line, markup=False, highlight=False)
            result = builder.run()
        else:
            with console.status(f"Building {target_id}") as status:
                state = {"stage": ""}

                def on_stage(stage: str) -> None:
                    console.print(f"[bold]{stage}[/bold]")
                    state["stage"] = stage
                    status.update(stage)

                def on_line(line: str) -> None:
                    if line.startswith("["):  # ninja progress, e.g. "[123/456] Building CXX object ..."
                        status.update(f"{state['stage']} {line.split(' ', 1)[0]}")

                builder.on_stage, builder.on_line = on_stage, on_line
                result = builder.run()
    except ToolchainError as err:
        console.print(f"[red]{err}[/red]")
        raise typer.Exit(1) from err
    except BuildError as err:
        if err.tail and not verbose:
            console.print("\n".join(err.tail), markup=False, highlight=False)
        console.print(f"[red]Build failed during {err.stage}: {err}[/red]")
        console.print(f"Full log: {builder.log_path}")
        raise typer.Exit(1) from err

    minutes, seconds = divmod(int(result.elapsed_seconds), 60)
    console.print(f"[green]Built {target_id} in {minutes}m {seconds:02d}s[/green] → {result.output}")
    for artifact in result.artifacts:
        if artifact.parent.name in ("bin", "lib"):
            console.print(f"  {artifact.relative_to(result.output)}")
    if isinstance(platform, AndroidPlatform):
        console.print("  [dim]all libraries and binaries are 16 KB page aligned[/dim]")


@app.command()
def convert(
    model: Annotated[str, typer.Option("--model", "-m", help="Hugging Face repo ID (e.g. Qwen/Qwen3-0.6B) or a local model folder.")],
    output: Annotated[
        Optional[Path], typer.Option("--output", "-o", help="Where to write the MNN model. Default: ~/.mnn-cli/models/<name>-<profile>.")
    ] = None,
    profile: Annotated[
        str,
        typer.Option(
            "--profile", "-p",
            help="low-ram: 4-bit weights, memory-mapped. fp16: 16-bit weights. auto: fp16 if this machine has 8 GB+ free.",
        ),
    ] = "low-ram",
    mnn_src: MnnSrcOption = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Print all pip and export output.")] = False,
) -> None:
    """Convert a Hugging Face LLM to MNN format with MNN's llmexport (runs in its own venv)."""
    from .core.converter import ConvertError, Converter

    source = paths.resolve_mnn_src(mnn_src)
    if source.path is None:
        console.print("[red]bundled MNN source missing; reinstall mnn-cli or pass --mnn-src[/red]")
        raise typer.Exit(1)

    with console.status("Converting") as status:
        def on_stage(stage: str) -> None:
            console.print(f"[bold]{stage}[/bold]")
            status.update(stage)

        def on_line(line: str) -> None:
            if verbose:
                console.print(line, markup=False, highlight=False)
            elif line.strip():
                status.update(line.strip()[:100])

        converter = Converter(source.path, on_stage=on_stage, on_line=on_line)
        try:
            result = converter.run(model, output, profile)
        except ConvertError as err:
            status.stop()
            console.print(str(err), markup=False, highlight=False)
            console.print("[red]Convert failed[/red]")
            raise typer.Exit(1) from err

    size = sum(f.stat().st_size for f in result.files)
    console.print(f"[green]Converted to {result.output}[/green] ({result.profile}, {size / 1e6:.0f} MB)")
    console.print(f"  try it: ~/.mnn-cli/dist/<target>/bin/llm_demo {result.output}/config.json prompt.txt", highlight=False)


@app.command()
def bench(
    model_dir: Annotated[Path, typer.Option("--model-dir", "-m", help="A model folder written by `mnn convert`.")],
    prompt: Annotated[Optional[str], typer.Option("--prompt", help="Text to generate from.")] = None,
    max_tokens: Annotated[int, typer.Option("--max-tokens", min=1, help="Tokens to generate.")] = 128,
    target: TargetOption = None,
    device_id: DeviceOption = None,
) -> None:
    """Measure prefill and decode speed with llm_demo, here or on an Android device (--target android)."""
    from .core.runner import DEFAULT_PROMPT, BenchError

    # --device-id only means something over adb, so it implies Android.
    platform = _detect(target or ("android" if device_id else None))
    target_id = platform.target_id
    if platform.info().os != "android":
        try:
            host = host_target_id()
        except UnknownTarget as err:
            raise typer.BadParameter(str(err), param_hint="--target") from err
        if target_id != host:
            raise typer.BadParameter(f"{target_id} can't run on this {host} machine", param_hint="--target")

    with console.status(f"Benchmarking on {target_id}") as status:
        def on_stage(stage: str) -> None:
            console.print(f"[bold]{stage}[/bold]")
            status.update(stage)

        def on_warning(message: str) -> None:
            console.print(f"Warning: {message}", style="yellow", markup=False)

        runner = platform.bench_runner()(
            paths.dist_dir(target_id), device_id=device_id, on_stage=on_stage, on_warning=on_warning
        )
        try:
            result = runner.run(model_dir, DEFAULT_PROMPT if prompt is None else prompt, max_tokens)
        except BenchError as err:
            status.stop()
            if err.tail:
                console.print("\n".join(err.tail), markup=False, highlight=False)
            console.print(f"Bench failed: {err}", style="red", markup=False)
            raise typer.Exit(1) from err

    table = Table(title=f"{model_dir.expanduser().resolve().name} on {target_id}", title_justify="left")
    table.add_column("Stage")
    table.add_column("Tokens", justify="right")
    table.add_column("Speed (tok/s)", justify="right")
    count = lambda n: "?" if n is None else str(n)
    table.add_row("prefill", count(result.prompt_tokens), f"{result.prefill_tps:.2f}")
    table.add_row("decode", count(result.decode_tokens), f"{result.decode_tps:.2f}")
    console.print(table)


@app.command()
def scaffold(
    project_dir: Annotated[Path, typer.Option("--project-dir", help="Root folder of your Android project.")],
    package_name: Annotated[str, typer.Option("--package-name", help="Kotlin package for MnnLlmEngine, e.g. com.example.app.")],
    lib_dir: Annotated[
        Optional[Path], typer.Option("--lib-dir", help="A build-lib output folder. Default: ~/.mnn-cli/dist/android-arm64-v8a.")
    ] = None,
    module: Annotated[str, typer.Option("--module", help="App module folder inside the project.")] = "app",
    ndk: NdkOption = None,
) -> None:
    """Add the MNN libraries, headers, a JNI bridge and a Kotlin engine to an Android project."""
    from .core.scaffolder import ScaffoldError, Scaffolder, gradle_snippet
    from .platforms.android import resolve_ndk

    libs = lib_dir or paths.dist_dir("android-arm64-v8a")
    try:
        result = Scaffolder(libs, project_dir, package_name, module).run()
    except (ScaffoldError, OSError) as err:
        console.print(f"Scaffold failed: {err}", style="red", markup=False)
        raise typer.Exit(1) from err

    console.print(f"Wrote {len(result.written)} files into {result.module_dir}", style="green", markup=False)
    if result.unchanged:
        console.print(f"{len(result.unchanged)} files were already up to date")
    if result.kept:
        console.print(
            f"Left {len(result.kept)} existing files that differ untouched; delete them and rerun to replace them:",
            style="yellow",
        )
        for path in result.kept:
            console.print(f"  {path.relative_to(result.module_dir)}", markup=False, highlight=False)

    found = resolve_ndk(ndk).ndk
    version = ".".join(map(str, found.version)) if found else None
    console.print(f"\nAdd this to {module}/build.gradle.kts (mnn-cli does not edit Gradle files):\n")
    console.print(gradle_snippet(version), markup=False, highlight=False, soft_wrap=True)
