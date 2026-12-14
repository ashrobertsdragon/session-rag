"""Managed local llama.cpp embedding server provider.

Connects to or spawns `llama-server --embeddings`.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from session_rag.config import AppConfig, LlamaCppConfig
from session_rag.embeddings.base import (
    EmbeddingConfigError,
    EmbeddingConnectionError,
)
from session_rag.embeddings.openai_compat import OpenAICompatibleEmbedder
from session_rag.store import chmod_private_file, ensure_private_dir

logger = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(tz=UTC).isoformat().replace("+00:00", "Z")


def _process_identity(pid: int) -> str | None:
    """Read a live process's kernel start identity."""
    if pid <= 0:
        return None
    try:
        if sys.platform == "linux":


            proc_stat = Path(f"/proc/{pid}/stat").read_text()
            fields = proc_stat.rsplit(")", 1)[1].split()
            if fields[0] in {"Z", "X"}:
                return None
            boot_id = (
                Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            )
            return f"{boot_id}:{fields[19]}"
        result = subprocess.run(
            ["/bin/ps", "-p", str(pid), "-o", "stat=", "-o", "lstart="],
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
            env={**os.environ, "LC_ALL": "C", "TZ": "UTC"},
        )
        state, start = result.stdout.strip().split(maxsplit=1)
        return start if not state.startswith("Z") else None
    except (
        OSError,
        IndexError,
        UnicodeError,
        ValueError,
        subprocess.SubprocessError,
    ):
        return None


def _signal_managed_process(
    pid: int, identity: str, sig: signal.Signals
) -> bool:
    """Send a signal only to the identified process."""
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            return False
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.ENODEV):
                raise
        else:
            try:
                if _process_identity(pid) != identity:
                    return False
                signal.pidfd_send_signal(fd, sig)
                return True
            except ProcessLookupError:
                return False
            finally:
                os.close(fd)
    try:
        if _process_identity(pid) != identity:
            return False
        os.kill(pid, sig)
        return True
    except ProcessLookupError:
        return False


class LlamaCppServerManager:
    """Lifecycle manager for a local `llama-server --embeddings` process."""

    def __init__(
        self,
        llama_cfg: LlamaCppConfig,
        runtime_dir: Path,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Store the server config, paths, and transport."""
        self.cfg = llama_cfg
        self.runtime_dir = runtime_dir
        self._transport = transport
        self.state_path = runtime_dir / "llama-server.json"
        self.log_path = runtime_dir / "llama-server.log"
        self.lock_path = runtime_dir / ".llama-server.lock"

    @property
    def base_url(self) -> str:
        """Return the base URL of the llama-server."""
        return f"http://{self.cfg.host}:{self.cfg.port}"

    @property
    def openai_base_url(self) -> str:
        """Return the OpenAI-compatible base URL."""
        return f"{self.base_url}/v1"

    @contextlib.contextmanager
    def _lock(self) -> Generator[None, None, None]:
        ensure_private_dir(self.runtime_dir)
        with self.lock_path.open("a+", encoding="utf-8") as lock_f:
            chmod_private_file(self.lock_path)
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)

    def _read_state(self) -> dict[str, Any] | None:
        if not self.state_path.is_file():
            return None
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def _write_state(self, state: dict[str, Any]) -> None:
        ensure_private_dir(self.runtime_dir)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        chmod_private_file(tmp)
        os.replace(tmp, self.state_path)

    def _remove_state(self) -> None:
        with contextlib.suppress(OSError):
            self.state_path.unlink()

    def _read_log_tail(self, lines: int = 20) -> str:
        if not self.log_path.is_file():
            return ""
        try:
            content = self.log_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
            return "\n".join(content[-lines:])
        except OSError:
            return ""

    def build_command(self) -> list[str]:
        """Build the validated llama-server argv list."""
        binary = self.cfg.binary
        if not binary:
            raise EmbeddingConfigError(
                "llama-server binary not found. Set "
                "embeddings.llama_cpp.binary or install llama.cpp."
            )
        bin_path = Path(binary)
        if not (bin_path.is_file() and os.access(bin_path, os.X_OK)):
            raise EmbeddingConfigError(
                f"llama-server binary is not executable: {binary}"
            )

        if self.cfg.model_path is not None:
            if not self.cfg.model_path.is_file():
                raise EmbeddingConfigError(
                    "Configured embeddings.llama_cpp.model_path does "
                    f"not exist: {self.cfg.model_path}"
                )
            model_args = ["-m", str(self.cfg.model_path)]
        elif self.cfg.hf_repo:
            model_args = ["-hf", self.cfg.hf_repo]
        else:
            raise EmbeddingConfigError(
                "Configure either embeddings.llama_cpp.model_path or "
                "embeddings.llama_cpp.hf_repo."
            )

        cmd = [
            str(bin_path),
            "--embeddings",
            "--host",
            self.cfg.host,
            "--port",
            str(self.cfg.port),
            "--ctx-size",
            str(self.cfg.ctx_size),
            "--batch-size",
            str(self.cfg.batch_size),
            "--ubatch-size",
            str(self.cfg.ubatch_size),
            *model_args,
        ]
        if self.cfg.pooling:
            cmd.extend(["--pooling", self.cfg.pooling])
        if self.cfg.gpu_layers is not None:
            cmd.extend(["-ngl", str(self.cfg.gpu_layers)])
        if self.cfg.threads is not None:
            cmd.extend(["-t", str(self.cfg.threads)])
        if self.cfg.extra_args:
            cmd.extend(self.cfg.extra_args)
        return cmd

    def health(self, timeout: float = 2.0) -> dict[str, Any]:
        """Probe GET /health on the configured llama-server URL."""
        health_url = f"{self.base_url}/health"
        try:
            with httpx.Client(
                timeout=timeout, transport=self._transport
            ) as client:
                resp = client.get(health_url)
            if resp.status_code == 200:
                status_val = "ok"
                with contextlib.suppress(ValueError):
                    data = resp.json()
                    if isinstance(data, dict) and data.get("status"):
                        status_val = str(data["status"])
                return {"running": True, "ready": True, "status": status_val}
            if resp.status_code == 503:
                return {"running": True, "ready": False, "status": "loading"}
            return {
                "running": True,
                "ready": False,
                "status": f"http_{resp.status_code}",
            }
        except httpx.HTTPError:
            return {"running": False, "ready": False, "status": "unreachable"}

    def status(self) -> dict[str, Any]:
        """Return managed process state combined with live /health check."""
        state = self._read_state()
        pid = int(state["pid"]) if state and state.get("pid") else None
        identity = state.get("process_identity") if state else None
        managed_alive = bool(
            pid and identity and _process_identity(pid) == identity
        )
        health = self.health()
        return {
            "base_url": self.base_url,
            "binary": self.cfg.binary,
            "model_path": str(self.cfg.model_path)
            if self.cfg.model_path
            else None,
            "hf_repo": self.cfg.hf_repo,
            "managed_pid": pid if managed_alive else None,
            "managed_alive": managed_alive,
            "state_path": str(self.state_path),
            "log_path": str(self.log_path),
            **health,
        }

    def start(self, *, wait: bool = True) -> dict[str, Any]:
        """Start a detached llama-server unless already running.

        Waits until the server reports ready when asked.
        """
        with self._lock():
            current = self.health()
            if current["ready"]:
                return {**self.status(), "already_running": True}

            cmd = self.build_command()
            ensure_private_dir(self.runtime_dir)
            with self.log_path.open("a", encoding="utf-8") as log_f:
                chmod_private_file(self.log_path)
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    close_fds=True,
                )

            identity = _process_identity(proc.pid)
            self._write_state(
                {
                    "pid": proc.pid,
                    "process_identity": identity,
                    "host": self.cfg.host,
                    "port": self.cfg.port,
                    "command": cmd,
                    "started_at": _utc_now(),
                }
            )

            if not wait:
                return {**self.status(), "already_running": False}

            deadline = time.monotonic() + max(
                1.0, self.cfg.startup_timeout_seconds
            )
            while time.monotonic() < deadline:
                rc = proc.poll()
                if rc is not None:
                    tail = self._read_log_tail()
                    self._remove_state()
                    raise EmbeddingConnectionError(
                        (
                            "llama-server exited prematurely with "
                            f"code {rc}.\n{tail}"
                        ).strip()
                    )
                h = self.health(timeout=1.5)
                if h["ready"]:
                    return {**self.status(), "already_running": False}
                time.sleep(0.25)

            tail = self._read_log_tail()
            if identity is not None:
                self._terminate_pid(proc.pid, identity)
            self._remove_state()
            raise EmbeddingConnectionError(
                f"Timed out waiting for llama-server at "
                f"{self.base_url}/health after "
                f"{self.cfg.startup_timeout_seconds}s.\n{tail}".strip()
            )

    def ensure_running(self) -> bool:
        """Ensure llama-server is ready, starting it if needed.

        Returns True when this call spawns the server.
        """
        if self.health()["ready"]:
            return False
        if not self.cfg.auto_start:
            raise EmbeddingConnectionError(
                f"llama-server is not reachable at {self.base_url} "
                "and auto_start=false. "
                "Start it via `session-rag embed-server start` or "
                "enable auto_start."
            )
        res = self.start(wait=True)
        return not bool(res.get("already_running", False))

    @staticmethod
    def _terminate_pid(
        pid: int, identity: str, timeout_seconds: float = 10.0
    ) -> bool:
        if not _signal_managed_process(pid, identity, signal.SIGTERM):
            return False
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            if _process_identity(pid) != identity:
                return True
            time.sleep(0.1)
        _signal_managed_process(pid, identity, signal.SIGKILL)
        return True

    def stop(self) -> dict[str, Any]:
        """Stop the managed llama-server process if its identity matches."""
        with self._lock():
            state = self._read_state()
            pid = int(state["pid"]) if state and state.get("pid") else None
            identity = state.get("process_identity") if state else None
            stopped = bool(
                pid
                and isinstance(identity, str)
                and identity
                and self._terminate_pid(pid, identity)
            )
            self._remove_state()
            if stopped:
                return {"stopped": True, "pid": pid}
            if pid:
                return {"stopped": False, "pid": pid, "reason": "stale_state"}
            return {"stopped": False, "reason": "not_managed"}


class LlamaCppEmbedder:
    """Embedding provider backed by llama-server.

    Uses a local or managed `llama-server --embeddings` process.
    """

    def __init__(
        self,
        cfg: AppConfig,
        *,
        for_query: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Store the app config and build the embedding client."""
        self.cfg = cfg
        self.llama_cfg = cfg.embeddings.llama_cpp
        self.manager = LlamaCppServerManager(
            self.llama_cfg,
            cfg.runtime_dir(),
            transport=transport,
        )
        base_url = cfg.embeddings.base_url or self.manager.openai_base_url
        self._client = OpenAICompatibleEmbedder(
            cfg.embeddings,
            base_url=base_url,
            require_api_key=False,
            for_query=for_query,
            transport=transport,
        )
        self._checked_server = False
        self._spawned_server = False

    def _ensure_ready(self) -> None:
        if not self._checked_server:
            self._spawned_server = self.manager.ensure_running()
            self._checked_server = True

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents."""
        if not texts:
            return []
        self._ensure_ready()
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        self._ensure_ready()
        return self._client.embed_query(text)

    def health_check(self) -> dict[str, Any]:
        """Report server status plus embedding health."""
        st = self.manager.status()
        if st["ready"]:
            client_health = self._client.health_check()
            return {**st, **client_health, "ok": True}
        return {**st, "ok": False}

    def close(self) -> None:
        """Close the client, stopping a spawned server."""
        self._client.close()
        if self._spawned_server and not self.llama_cfg.keep_alive:
            self.manager.stop()
            self._spawned_server = False

    def __enter__(self) -> LlamaCppEmbedder:
        """Return this embedder for use as a context manager."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Close the embedder when leaving the context."""
        self.close()
