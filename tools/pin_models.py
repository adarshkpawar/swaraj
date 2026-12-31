"""Maintainer tool: writes swaraj/models.json with exact revisions, sizes and checksums."""
import hashlib
import json
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
OLLAMA = "https://registry.ollama.ai/v2/library"
VOICES = "rhasspy/piper-voices"


def get(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def hf_files(repo, folder, names, target):
    revision = json.loads(get(f"{HF}/api/models/{repo}"))["sha"]
    where = f"/{folder}" if folder else ""
    listing = {f["path"]: f for f in json.loads(get(f"{HF}/api/models/{repo}/tree/{revision}{where}"))}
    files = []
    for name in names:
        path = f"{folder}/{name}" if folder else name
        url = f"{HF}/{repo}/resolve/{revision}/{path}"
        entry = listing[path]
        digest = entry["lfs"]["oid"] if "lfs" in entry else hashlib.sha256(get(url)).hexdigest()
        files.append({"name": f"{target}/{name}", "url": url, "size": entry["size"], "sha256": digest})
    return files


def ollama_model(name, tag):
    """The language weights of an official Ollama tag, without its image projector."""
    layers = json.loads(get(f"{OLLAMA}/{name}/manifests/{tag}"))["layers"]
    layer = next(x for x in layers if x["mediaType"].endswith("image.model"))
    return [{"name": f"llm/{name}-{tag}.gguf", "url": f"{OLLAMA}/{name}/blobs/{layer['digest']}",
             "size": layer["size"], "sha256": layer["digest"].split(":")[1]}]


def voice(language, locale, name, title, licence, required=False, speakers=1):
    base = f"{locale}-{name}-medium.onnx"
    return {"id": f"{language}-{name}", "kind": "tts", "language": language, "name": title,
            "required": required, "license": licence, "speakers": speakers,
            "files": hf_files(VOICES, f"{language}/{locale}/{name}/medium", [base, base + ".json"], "tts")}


def indic(language, title):
    repo = f"OpenVoiceOS-Model-Exports/ai4bharat-indicconformer-{language}-onnx"
    return {"id": f"indic-{language}", "kind": "stt", "language": language, "name": title, "required": True,
            "license": "MIT", "files": hf_files(repo, "", ["model.int8.onnx", "vocab.txt", "config.json"],
                                                f"stt/indic-{language}")}


def main():
    items = [
        {"id": "qwen3.5-2b", "kind": "llm", "name": "Qwen 3.5 2B Q4_K_M (language model)", "required": True,
         "license": "Apache-2.0", "files": ollama_model("qwen3.5", "2b-q4_K_M")},
        {"id": "gemma3-4b", "kind": "llm", "name": "Gemma 3 4B (much better Marathi, slower, more RAM)",
         "license": "Gemma Terms of Use", "files": ollama_model("gemma3", "4b")},
        {"id": "qwen3.5-0.8b", "kind": "llm", "name": "Qwen 3.5 0.8B (low-memory fallback)",
         "license": "Apache-2.0",
         "files": hf_files("unsloth/Qwen3.5-0.8B-GGUF", "", ["Qwen3.5-0.8B-Q4_K_M.gguf"], "llm")},
        {"id": "qwen3-1.7b", "kind": "llm", "name": "Qwen 3 1.7B (fallback)", "license": "Apache-2.0",
         "files": hf_files("unsloth/Qwen3-1.7B-GGUF", "", ["Qwen3-1.7B-Q4_K_M.gguf"], "llm")},
        {"id": "whisper-base", "kind": "stt", "name": "Whisper Base (speech recognition)", "required": True,
         "license": "MIT", "files": hf_files("ggerganov/whisper.cpp", "", ["ggml-base-q5_1.bin"], "stt")},
        {"id": "whisper-tiny", "kind": "stt", "name": "Whisper Tiny (faster, less accurate)", "license": "MIT",
         "files": hf_files("ggerganov/whisper.cpp", "", ["ggml-tiny-q5_1.bin"], "stt")},
        {"id": "whisper-small", "kind": "stt", "name": "Whisper Small (slower, more accurate)",
         "license": "MIT", "files": hf_files("ggerganov/whisper.cpp", "", ["ggml-small-q5_1.bin"], "stt")},
        indic("mr", "Marathi speech recognition (IndicConformer)"),
        indic("hi", "Hindi speech recognition (IndicConformer)"),
        voice("mr", "mr_IN", "google", "Marathi voices (9 speakers)", "CC BY-SA 4.0", True, 9),
        voice("hi", "hi_IN", "rasa_female", "Hindi voice, female", "CC BY 4.0", True),
        voice("hi", "hi_IN", "rasa_male", "Hindi voice, male", "CC BY 4.0"),
        voice("en", "en_US", "kristin", "English voice, female", "public domain", True),
        voice("en", "en_US", "john", "English voice, male", "public domain"),
    ]
    out = Path(__file__).resolve().parent.parent / "swaraj" / "models.json"
    out.write_text(json.dumps({"items": items}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for item in items:
        print(f"{item['id']:16} {sum(f['size'] for f in item['files']) / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()
