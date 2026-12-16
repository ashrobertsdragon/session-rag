"""Docker lifecycle helpers for the local Qdrant vector database."""

from __future__ import annotations

import ipaddress
import json
import subprocess
import time
from typing import Any
from urllib.parse import urlparse

import httpx

from session_rag.config import AppConfig
from session_rag.store import ensure_private_dir


def _parse_host_port(url: str) -> tuple[str, int]:
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    if host == "localhost":
        host = "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 6335)
    return host, port


def is_loopback_host(host: str) -> bool:
    """Return True when a hostname is provably loopback.

    Unknown hostnames fail closed (non-loopback) so a DNS name that
    later resolves to a LAN address is never treated as safe.
    """
    if host.strip().lower().rstrip(".") == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def require_private_qdrant_binding(cfg: AppConfig, host: str) -> None:
    """Refuse to publish Qdrant on a non-loopback interface without auth.

    The managed container runs without authentication by default, so a
    non-loopback bind would silently expose every project's vectors.
    """
    if is_loopback_host(host):
        return
    if cfg.qdrant.resolve_api_key():
        return
    raise RuntimeError(
        f"Refusing to publish Qdrant on non-loopback host '{host}' "
        "without an API key: the managed container has no "
        "authentication by default and would be exposed to the network. "
        "Set qdrant.url to a loopback address "
        "(e.g. http://127.0.0.1:6335) or configure qdrant.api_key_env "
        "with a matching QDRANT__SERVICE__API_KEY on the server."
    )


def _wait_for_readyz(url: str, timeout_seconds: float = 30.0) -> bool:
    ready_url = f"{url.rstrip('/')}/readyz"
    deadline = time.monotonic() + max(0.5, timeout_seconds)
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(ready_url, timeout=2.0)
            if resp.status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    return False


def _run_docker(
    args: list[str], *, timeout: float = 30.0
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["docker", *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("`docker` executable not found on PATH.") from exc


def qdrant_up(cfg: AppConfig, timeout_seconds: float = 30.0) -> dict[str, Any]:
    """Ensure the dedicated Qdrant container is running and passes /readyz."""
    host, port = _parse_host_port(cfg.qdrant.url)
    require_private_qdrant_binding(cfg, host)
    storage_dir = cfg.qdrant_storage_dir()
    ensure_private_dir(storage_dir)
    name = cfg.qdrant.container_name

    inspect = _run_docker(["inspect", "--format", "{{.State.Running}}", name])
    if inspect.returncode == 0:
        if inspect.stdout.strip().lower() == "true":
            action = "already_running"
        else:
            start = _run_docker(["start", name])
            if start.returncode != 0:
                raise RuntimeError(
                    f"Failed to start Qdrant container '{name}': "
                    f"{start.stderr.strip() or start.stdout.strip()}"
                )
            action = "started"
    else:
        run_args = [
            "run",
            "-d",
            "--pull=missing",
            "--name",
            name,
            "--restart",
            "unless-stopped",
            "-p",
            f"{host}:{port}:6333",
            "-p",
            f"{host}:{cfg.qdrant.grpc_port}:6334",
            "-v",
            f"{storage_dir}:/qdrant/storage",
            "-e",
            "QDRANT__TELEMETRY_DISABLED=true",
            cfg.qdrant.image,
        ]
        create = _run_docker(run_args, timeout=60.0)
        if create.returncode != 0:
            raise RuntimeError(
                f"Failed to create Qdrant container '{name}': "
                f"{create.stderr.strip() or create.stdout.strip()}"
            )
        action = "created"

    ready = _wait_for_readyz(cfg.qdrant.url, timeout_seconds=timeout_seconds)
    if not ready:
        logs = qdrant_logs(cfg, tail=50)
        raise RuntimeError(
            f"Qdrant container '{name}' did not become ready "
            f"at {cfg.qdrant.url}/readyz within {timeout_seconds}s.\n{logs}"
        )

    return {
        "container_name": name,
        "image": cfg.qdrant.image,
        "url": cfg.qdrant.url,
        "grpc_port": cfg.qdrant.grpc_port,
        "storage_dir": str(storage_dir),
        "running": True,
        "ready": True,
        "action": action,
    }


def qdrant_down(cfg: AppConfig) -> dict[str, Any]:
    """Stop and remove the Qdrant container, keeping host storage."""
    name = cfg.qdrant.container_name
    storage_dir = cfg.qdrant_storage_dir()
    inspect = _run_docker(["inspect", name])
    if inspect.returncode != 0:
        return {
            "container_name": name,
            "removed": False,
            "status": "absent",
            "storage_dir": str(storage_dir),
        }

    rm = _run_docker(["rm", "-f", name])
    if rm.returncode != 0:
        raise RuntimeError(
            f"Failed to remove Qdrant container '{name}': "
            f"{rm.stderr.strip() or rm.stdout.strip()}"
        )
    return {
        "container_name": name,
        "removed": True,
        "status": "removed",
        "storage_dir": str(storage_dir),
    }


def qdrant_status(cfg: AppConfig) -> dict[str, Any]:
    """Report Qdrant container status plus the HTTP /readyz state."""
    name = cfg.qdrant.container_name
    storage_dir = cfg.qdrant_storage_dir()
    status_info: dict[str, Any] = {
        "container_name": name,
        "image": cfg.qdrant.image,
        "url": cfg.qdrant.url,
        "grpc_port": cfg.qdrant.grpc_port,
        "storage_dir": str(storage_dir),
        "docker_available": True,
        "exists": False,
        "running": False,
        "state": "absent",
        "ports": {},
        "ready": False,
    }

    try:
        inspect = _run_docker(["inspect", name])
    except RuntimeError as exc:
        status_info["docker_available"] = False
        status_info["error"] = str(exc)
    else:
        if inspect.returncode == 0:
            try:
                parsed = json.loads(inspect.stdout)
                if isinstance(parsed, list) and parsed:
                    cinfo = parsed[0]
                    state = cinfo.get("State") or {}
                    status_info["exists"] = True
                    status_info["running"] = bool(state.get("Running", False))
                    status_info["state"] = str(state.get("Status") or "unknown")
                    status_info["image"] = str(
                        (cinfo.get("Config") or {}).get("Image")
                        or cfg.qdrant.image
                    )
                    status_info["ports"] = (
                        cinfo.get("NetworkSettings") or {}
                    ).get("Ports") or {}
            except json.JSONDecodeError:
                pass

    try:
        resp = httpx.get(f"{cfg.qdrant.url.rstrip('/')}/readyz", timeout=2.0)
        status_info["ready"] = resp.status_code == 200
    except httpx.HTTPError:
        status_info["ready"] = False

    return status_info


def qdrant_logs(cfg: AppConfig, tail: int = 100) -> str:
    """Return recent logs from the dedicated Qdrant container."""
    name = cfg.qdrant.container_name
    proc = _run_docker(["logs", "--tail", str(max(1, tail)), name])
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to read logs for '{name}': "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    parts = [p for p in (proc.stdout, proc.stderr) if p]
    return "\n".join(parts).strip()
