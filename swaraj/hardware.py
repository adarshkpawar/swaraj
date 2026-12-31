"""Inspect the real computer Swaraj is running on."""
import os
import platform
import re
import subprocess

import psutil


def cpu_name() -> str:
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    else:
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def cpu_generation(name: str):
    match = re.search(r"i[3579]-(\d{4,5})(?:[A-Z]|G\d)*", name)
    if not match:
        return None
    digits = match.group(1)
    if len(digits) == 5:
        return int(digits[:2])
    if digits.startswith(("10", "11")) and re.search(r"i[3579]-1[01]\d\dG\d", name):
        return int(digits[:2])
    return int(digits[0])


def has_avx2():
    if os.name == "nt":
        import ctypes
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            return " avx2 " in handle.read()
    except OSError:
        return None


def gpus() -> list:
    if os.name != "nt":
        return []
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_VideoController).Name"],
            capture_output=True, text=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
        return [line.strip() for line in out.stdout.splitlines() if line.strip()]
    except (OSError, subprocess.TimeoutExpired):
        return []


def physical_cores() -> int:
    return psutil.cpu_count(logical=False) or os.cpu_count() or 2


def default_threads() -> int:
    return max(1, min(physical_cores(), 4))


def available_gb() -> float:
    return psutil.virtual_memory().available / 1024 ** 3


def inspect(include_gpu: bool = True) -> dict:
    from . import paths
    name = cpu_name()
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(str(paths.data_dir()))
    return {
        "os": platform.platform(),
        "cpu": name,
        "cpu_generation": cpu_generation(name),
        "physical_cores": physical_cores(),
        "logical_cores": psutil.cpu_count() or physical_cores(),
        "avx2": has_avx2(),
        "ram_total_gb": round(memory.total / 1024 ** 3, 1),
        "ram_available_gb": round(memory.available / 1024 ** 3, 1),
        "disk_free_gb": round(disk.free / 1024 ** 3, 1),
        "data_folder": str(paths.data_dir()),
        "gpu": gpus() if include_gpu else [],
    }


def describe(info: dict) -> str:
    generation = f", generation {info['cpu_generation']}" if info["cpu_generation"] else ""
    return "\n".join([
        f"Operating system: {info['os']}",
        f"Processor: {info['cpu']}{generation}",
        f"Cores: {info['physical_cores']} physical, {info['logical_cores']} logical",
        f"AVX2: {'yes' if info['avx2'] else 'no' if info['avx2'] is not None else 'unknown'}",
        f"RAM: {info['ram_total_gb']} GB total, {info['ram_available_gb']} GB available",
        f"Free disk space (data drive): {info['disk_free_gb']} GB",
        f"Graphics: {', '.join(info['gpu']) or 'not detected'} (Swaraj uses the CPU only)",
    ])
