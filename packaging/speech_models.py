"""Makes the Marathi and Hindi speech models in .\\speech from pinned full-precision downloads.

Only the matrix multiplications are compressed to 8 bits. On a two-core PC this is about eight times
faster than the ready-made fully compressed files, equally accurate, and uses about 220 MB per language.
"""
import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

HOST = "https://huggingface.co/OpenVoiceOS-Model-Exports"
CONFIG = "4bfb1d53736f8b675b784d6ece61f5b8e7ae73ca2c0ed4c232e9135ac44ab909"
GRAPH = "3ed6bfab7afc58a7b6924c6f45c060c75e7d45172dd624e51c38482f882514cc"
MODELS = {
    "mr": ("b738dbf822f12c57ae8d9ea46c9fa9a52f977060", {
        "model.onnx": GRAPH, "config.json": CONFIG,
        "model.onnx_data": "cf1608bcb39e99d388f12e777e549ae3a92b1176cac416dd805c8f661e7395fa",
        "vocab.txt": "1fa2b1c57360011169a4c47d987b41662ab1187c11fcbfa2af2bd827560b2f65"}),
    "hi": ("8960b8611af5b8c375d442d52907360176410c8b", {
        "model.onnx": GRAPH, "config.json": CONFIG,
        "model.onnx_data": "a0338251d4a7d7e6e2add39ddaff009c7cc97d9f569ae3df4cc31bc31aab40fb",
        "vocab.txt": "152e58dc9469feb8f74fb006245616ad7cd91b3f7a5ace72ec53f970db10c981"}),
}
OUT = Path(__file__).resolve().parent.parent / "speech"


def sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    for language, (revision, files) in MODELS.items():
        folder = OUT / f"indic-{language}"
        if (folder / "model.mixed.onnx").exists():
            print(f"{folder.name}: already made")
            continue
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            for name, want in files.items():
                urllib.request.urlretrieve(
                    f"{HOST}/ai4bharat-indicconformer-{language}-onnx/resolve/{revision}/{name}", work / name)
                if sha256(work / name) != want:
                    raise SystemExit(f"{language} {name}: checksum does not match")
            # Unsigned weights: signed ones can overflow on processors without VNNI, such as older i3s.
            quantize_dynamic(work / "model.onnx", work / "model.mixed.onnx",
                             op_types_to_quantize=["MatMul"], weight_type=QuantType.QUInt8)
            folder.mkdir(parents=True, exist_ok=True)
            for name in ("vocab.txt", "config.json", "model.mixed.onnx"):  # the model last: it marks "done"
                shutil.copyfile(work / name, folder / name)
        print(f"{folder.name}: {(folder / 'model.mixed.onnx').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
