"""Command line entry: the window by default, plus setup and test commands."""
import argparse
import os
import sys
import time

from . import __version__, paths


def _ensure_output():
    """A windowed .exe has no console; keep messages in a log file."""
    if sys.stdout is None or sys.stderr is None:
        log = open(paths.sub_dir("logs") / "swaraj.log", "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _already_running() -> bool:
    if os.name != "nt":
        return False
    import ctypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW(None, False, "SwarajOfflineAssistant")
    return ctypes.get_last_error() == 183  # ERROR_ALREADY_EXISTS


def setup(everything: bool, assume_yes: bool) -> int:
    from . import catalog, downloader
    items = [i for i in catalog.items() if (everything or i.get("required")) and not catalog.installed(i)]
    if not items:
        print("All required models are already downloaded.")
        return 0
    print("Missing files:")
    for item in items:
        print(f"  {item['name']}: {catalog.size(item) / 1024 ** 2:.0f} MB  ({item['license']})")
    print(f"Total download: {downloader.missing_bytes(items) / 1024 ** 3:.2f} GB into {paths.models_dir()}")
    if not assume_yes and input("Download now? [y/N] ").strip().lower() != "y":
        return 1
    last = [0.0]

    def report(done, total, name):
        if time.monotonic() - last[0] > 3 or done == total:
            last[0] = time.monotonic()
            print(f"  {100 * done / total:5.1f}%  {name}", flush=True)
    try:
        downloader.download(items, report)
    except downloader.DownloadError as error:
        print(error)
        return 2
    print("Done. Swaraj can now work offline.")
    return 0


def main(argv=None) -> int:
    _ensure_output()
    parser = argparse.ArgumentParser(prog="swaraj", description="Swaraj offline voice assistant")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--info", action="store_true", help="show this computer's hardware")
    parser.add_argument("--setup-cli", action="store_true", help="download missing models")
    parser.add_argument("--all", action="store_true", help="with --setup-cli: include optional models")
    parser.add_argument("--yes", action="store_true", help="with --setup-cli: do not ask")
    parser.add_argument("--benchmark", action="store_true", help="measure this PC and write a report")
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--out", help="with --benchmark: report file")
    args = parser.parse_args(argv)

    if args.info:
        from . import hardware
        print(hardware.describe(hardware.inspect()))
        return 0
    if args.setup_cli:
        return setup(args.all, args.yes)
    if args.benchmark:
        from pathlib import Path

        from . import benchmark, config
        result = benchmark.run(config.load(), turns=args.turns, out=Path(args.out) if args.out else None)
        print(f"Report: {result.path}")
        return 1 if result.failures else 0
    if _already_running():
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, "Swaraj is already open.", "Swaraj", 0x40)
        return 0
    from .ui.main import run
    return run()
