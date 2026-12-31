"""Language model backends: the bundled llama.cpp engine, or an existing Ollama."""
import http.client
import json
import os
import secrets

from .cancel import Cancelled
from .engine import EngineError, EngineServer, abort_on_cancel

OLLAMA_HOST, OLLAMA_PORT = "127.0.0.1", 11434


class LLMError(EngineError):
    pass


class ContextTooLong(LLMError):
    pass


def _stream(port, path, body, headers, cancel):
    """POST JSON to a loopback server and yield the response line by line."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        if cancel is not None:
            abort_on_cancel(connection, cancel)
        connection.request("POST", path, json.dumps(body).encode("utf-8"),
                           {"Content-Type": "application/json", **headers})
        response = connection.getresponse()
        if response.status != 200:
            detail = response.read().decode("utf-8", "replace")[:500]
            if "context" in detail.lower() and response.status in (400, 413, 500):
                raise ContextTooLong(detail)
            raise LLMError(f"The language model returned an error ({response.status}): {detail}")
        while True:
            line = response.readline()
            if cancel is not None and cancel.cancelled:
                raise Cancelled()
            if not line:
                return
            yield line.decode("utf-8", "replace").strip()
    except (OSError, http.client.HTTPException) as error:
        if cancel is not None and cancel.cancelled:
            raise Cancelled() from None
        raise LLMError(f"Lost the connection to the language model: {error}") from None
    finally:
        connection.close()


class BuiltinBackend:
    """llama.cpp's llama-server, private to this run of Swaraj."""

    def __init__(self):
        self.server = EngineServer("llama", "llama-server")
        self.api_key = secrets.token_hex(16)

    def load(self, model_path, context: int, threads: int, cancel=None) -> None:
        args = ["--model", str(model_path), "--ctx-size", str(context), "--threads", str(threads),
                "--threads-batch", str(threads), "--parallel", "1", "--cache-ram", "0",
                "--ctx-checkpoints", "2", "--jinja", "--reasoning", "off", "--no-ui",
                # Without this the weights sit in memory twice (measured: 2.6 GB instead of 1.8 GB).
                "--load-mode", "none"]
        env = dict(os.environ, LLAMA_API_KEY=self.api_key)
        self.server.ensure(args, cancel, env=env)

    def chat(self, messages, max_tokens: int, temperature: float, cancel=None):
        body = {"messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                "top_p": 0.9, "repeat_penalty": 1.0,  # a penalty garbles Devanagari
                "stream": True, "cache_prompt": True,
                # Discourage repeating whole phrases (six or more tokens), not single words.
                "dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 6, "dry_penalty_last_n": 256,
                "chat_template_kwargs": {"enable_thinking": False}}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        for line in _stream(self.server.port, "/v1/chat/completions", body, headers, cancel):
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            chunk = json.loads(data)
            if "error" in chunk:
                raise LLMError(str(chunk["error"]))
            for choice in chunk.get("choices", []):
                text = (choice.get("delta") or {}).get("content")
                if text:
                    yield text

    def unload(self) -> None:
        self.server.stop()

    @property
    def loaded(self) -> bool:
        return self.server.running


class OllamaBackend:
    """Uses an Ollama already installed on this PC, on 127.0.0.1 only."""

    def __init__(self):
        self.model = None
        self.keep_alive = "10m"

    @staticmethod
    def _request(method, path, body=None, timeout=5):
        connection = http.client.HTTPConnection(OLLAMA_HOST, OLLAMA_PORT, timeout=timeout)
        try:
            connection.request(method, path, None if body is None else json.dumps(body),
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, response.read().decode("utf-8", "replace")
        finally:
            connection.close()

    @classmethod
    def installed_models(cls) -> list:
        try:
            status, payload = cls._request("GET", "/api/tags")
        except (OSError, http.client.HTTPException):
            raise LLMError("Ollama is not running on this PC. Start Ollama, or switch the "
                           "engine to 'Built-in' in Settings.") from None
        if status != 200:
            raise LLMError("Ollama did not answer correctly.")
        return [m["name"] for m in json.loads(payload).get("models", [])]

    @staticmethod
    def _refuse_cloud(model: str) -> None:
        if model.endswith("cloud") or "-cloud" in model:
            raise LLMError("Cloud models are not allowed: Swaraj works offline only.")

    def pull(self, model: str, progress=lambda done, total: None, cancel=None) -> None:
        """Download a model into Ollama. Only adds; never removes existing models."""
        self._refuse_cloud(model)
        for line in _stream(OLLAMA_PORT, "/api/pull", {"model": model, "stream": True}, {}, cancel):
            if not line:
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise LLMError(chunk["error"])
            if chunk.get("total"):
                progress(chunk.get("completed", 0), chunk["total"])

    def load(self, model: str, context: int, keep_alive_minutes: int, cancel=None) -> None:
        self._refuse_cloud(model)
        if model not in self.installed_models():
            raise LLMError(f"Ollama does not have the model '{model}'. Open Setup to download it, "
                           f"or run: ollama pull {model}")
        self.model, self.context = model, context
        self.keep_alive = f"{keep_alive_minutes}m" if keep_alive_minutes else "30m"

    def chat(self, messages, max_tokens: int, temperature: float, cancel=None):
        body = {"model": self.model, "messages": messages, "stream": True, "think": False,
                "keep_alive": self.keep_alive,
                "options": {"num_ctx": self.context, "num_predict": max_tokens,
                            "temperature": temperature, "repeat_penalty": 1.0}}
        for line in _stream(OLLAMA_PORT, "/api/chat", body, {}, cancel):
            if not line:
                continue
            chunk = json.loads(line)
            if "error" in chunk:
                raise LLMError(chunk["error"])
            text = (chunk.get("message") or {}).get("content")
            if text:
                yield text
            if chunk.get("done"):
                return

    def unload(self) -> None:
        if self.model:
            try:
                self._request("POST", "/api/generate", {"model": self.model, "keep_alive": 0})
            except (OSError, http.client.HTTPException):
                pass
            self.model = None

    @property
    def loaded(self) -> bool:
        return self.model is not None
