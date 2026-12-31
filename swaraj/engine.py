"""A bundled engine run as a private HTTP server on the loopback interface."""
import http.client
import socket
import threading
import time

from . import paths, procutil
from .cancel import Cancelled


class EngineError(Exception):
    pass


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class EngineServer:
    """Starts an engine on demand, keeps it loaded between turns, stops it when asked."""

    START_TIMEOUT = 240

    def __init__(self, engine: str, executable: str):
        self.engine, self.executable = engine, executable
        self.proc = None
        self.port = 0
        self._signature = None
        self._log = None
        self._lock = threading.RLock()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ensure(self, args: list, cancel=None, env=None) -> None:
        with self._lock:
            if self.running and self._signature == args:
                return
            self.stop()
            exe = paths.engine_exe(self.engine, self.executable)
            if not exe.exists():
                raise EngineError(f"The {self.executable} engine is missing ({exe}). Reinstall Swaraj.")
            self.port = free_port()
            log_file = paths.sub_dir("logs") / f"{self.executable}.log"
            self._log = open(log_file, "wb")
            self.proc = procutil.popen(
                [exe, "--host", "127.0.0.1", "--port", self.port, *args],
                stdout=self._log, stderr=self._log, cwd=str(exe.parent), env=env)
            self._signature = list(args)
            deadline = time.monotonic() + self.START_TIMEOUT
            while True:
                if cancel is not None and cancel.cancelled:
                    self.stop()
                    raise Cancelled()
                if not self.running:
                    tail = log_file.read_bytes()[-600:].decode("utf-8", "replace")
                    self.stop()
                    raise EngineError(f"{self.executable} could not start. Last messages:\n{tail}")
                if self._healthy():
                    return
                if time.monotonic() > deadline:
                    self.stop()
                    raise EngineError(f"{self.executable} did not become ready in time.")
                time.sleep(0.2)

    def _healthy(self) -> bool:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            connection.request("GET", "/health")
            return connection.getresponse().status == 200
        except (OSError, http.client.HTTPException):
            return False
        finally:
            connection.close()

    def stop(self) -> None:
        with self._lock:
            procutil.stop(self.proc)
            self.proc = None
            self._signature = None
            if self._log:
                self._log.close()
                self._log = None


def abort_on_cancel(connection: http.client.HTTPConnection, cancel) -> None:
    """Make a blocked read return as soon as the user presses Stop."""
    def abort():
        if connection.sock is not None:
            try:
                connection.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
    cancel.on_cancel(abort)
