"""Resumable, checksum-verified downloads. The only code that uses the internet."""
import hashlib
import shutil
import urllib.error
import urllib.request

from . import catalog


class DownloadError(Exception):
    pass


def _sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def missing_bytes(items: list) -> int:
    return sum(f["size"] for item in items for f in item["files"]
               if not catalog.file_path(f).is_file() or catalog.file_path(f).stat().st_size != f["size"])


def download(items: list, progress=lambda done, total, name: None, cancel=None) -> None:
    total = sum(catalog.size(item) for item in items)
    done = 0
    free = shutil.disk_usage(str(catalog.paths.models_dir())).free
    if free < missing_bytes(items) + 200 * 1024 ** 2:
        raise DownloadError("There is not enough free disk space for these downloads.")
    for item in items:
        for entry in item["files"]:
            target = catalog.file_path(entry)
            if target.is_file() and target.stat().st_size == entry["size"]:
                done += entry["size"]
                progress(done, total, item["name"])
                continue
            _fetch(entry, target, lambda n: progress(done + n, total, item["name"]), cancel)
            done += entry["size"]


def _fetch(entry, target, progress, cancel):
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in range(4):
        have = part.stat().st_size if part.exists() else 0
        if have > entry["size"]:
            part.unlink()
            have = 0
        try:
            if have < entry["size"]:
                headers = {"User-Agent": "Swaraj-setup"}
                if have:
                    headers["Range"] = f"bytes={have}-"
                request = urllib.request.Request(entry["url"], headers=headers)
                with urllib.request.urlopen(request, timeout=60) as response:
                    if have and response.status != 206:
                        have = 0
                    with open(part, "ab" if have else "wb") as handle:
                        while True:
                            if cancel is not None:
                                cancel.check()
                            block = response.read(1 << 18)
                            if not block:
                                break
                            handle.write(block)
                            have += len(block)
                            progress(have)
            if have == entry["size"]:
                if _sha256(part) != entry["sha256"]:
                    part.unlink()
                    raise DownloadError(f"{target.name} was damaged during download (checksum mismatch).")
                part.replace(target)
                return
            raise DownloadError(f"{target.name} downloaded only partly.")
        except (OSError, urllib.error.URLError, DownloadError) as error:
            if attempt == 3:
                raise DownloadError(f"Download failed for {target.name}: {error}\n"
                                    "Check the internet connection and press Download again; "
                                    "it continues where it stopped.") from None
