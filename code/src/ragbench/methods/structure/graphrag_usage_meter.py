"""HTTP-level usage accounting for GraphRAG's internal LiteLLM calls."""

from __future__ import annotations

import contextlib
import http.server
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator


def _empty_stats() -> dict[str, int | float]:
    return {
        "call_count": 0,
        "successful_call_count": 0,
        "failed_call_count": 0,
        "usage_call_count": 0,
        "usage_missing": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_ms": 0.0,
        "wall_ms": 0.0,
    }


def _usage_value(usage: Any, *names: str) -> int:
    if not isinstance(usage, dict):
        return 0
    for name in names:
        if usage.get(name) is not None:
            return int(usage[name] or 0)
    return 0


class GraphRAGUsageMeter:
    """Proxy completion traffic and aggregate usage by lifecycle phase."""

    def __init__(self, upstream: str, request_log_dir: str | Path | None = None) -> None:
        self.upstream = upstream.rstrip("/")
        self.phase = "setup"
        self._lock = threading.RLock()
        self._stats: dict[str, dict[str, int | float]] = {}
        self._request_log_dir = Path(request_log_dir) if request_log_dir else None
        if self._request_log_dir is not None:
            self._request_log_dir.mkdir(parents=True, exist_ok=True)
        meter = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return None

            def do_POST(self) -> None:  # noqa: N802
                started = time.perf_counter()
                phase = meter.phase
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                status = 502
                content_type = "application/json"
                try:
                    request_data = json.loads(body)
                except (TypeError, ValueError):
                    request_data = {}
                if request_data.get("stream"):
                    request_data["stream_options"] = {
                        **request_data.get("stream_options", {}),
                        "include_usage": True,
                    }
                    body = json.dumps(request_data).encode()
                try:
                    upstream_url = meter.upstream + self.path
                    # OpenAI-compatible clients commonly send /v1/... while
                    # the configured base URL already ends in /v1.  The
                    # reference runner passes the endpoint root; support
                    # either form so the adapter can use the LLM client's
                    # configured base URL directly.
                    if meter.upstream.endswith("/v1") and self.path.startswith("/v1/"):
                        upstream_url = meter.upstream + self.path[3:]
                    request = urllib.request.Request(
                        upstream_url,
                        data=body,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": self.headers.get(
                                "Authorization", "Bearer EMPTY"
                            ),
                        },
                    )
                    with urllib.request.urlopen(request, timeout=600) as response:
                        payload = response.read()
                        status = response.status
                        content_type = response.headers.get("Content-Type", content_type)
                except urllib.error.HTTPError as error:
                    status = error.code
                    payload = error.read()
                except Exception as error:  # pragma: no cover - endpoint dependent
                    payload = json.dumps({"error": str(error)}).encode()

                usage = meter._extract_usage(payload)
                meter._record(phase, status, usage, (time.perf_counter() - started) * 1000.0)
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"

    @staticmethod
    def _extract_usage(payload: bytes) -> dict[str, Any] | None:
        try:
            decoded = json.loads(payload)
            usage = decoded.get("usage") if isinstance(decoded, dict) else None
            return usage if isinstance(usage, dict) else None
        except (TypeError, ValueError, AttributeError):
            pass
        usage = None
        for line in payload.decode(errors="replace").splitlines():
            if not line.startswith("data: "):
                continue
            try:
                chunk = json.loads(line[6:])
            except ValueError:
                continue
            if isinstance(chunk, dict) and isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
        return usage

    def _record(self, phase: str, status: int, usage: dict[str, Any] | None, latency_ms: float) -> None:
        with self._lock:
            stats = self._stats.setdefault(phase, _empty_stats())
            stats["call_count"] += 1
            stats["successful_call_count"] += int(status == 200)
            stats["failed_call_count"] += int(status != 200)
            stats["usage_call_count"] += int(isinstance(usage, dict))
            stats["usage_missing"] += int(not isinstance(usage, dict))
            stats["prompt_tokens"] += _usage_value(usage, "prompt_tokens", "input_tokens")
            stats["completion_tokens"] += _usage_value(usage, "completion_tokens", "output_tokens")
            stats["latency_ms"] += latency_ms
            if self._request_log_dir is not None:
                with (self._request_log_dir / f"{phase}.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({
                        "phase": phase, "elapsed_ms": latency_ms,
                        "status": status, "usage": usage,
                    }, ensure_ascii=False) + "\n")

    @contextlib.contextmanager
    def stage(self, name: str) -> Iterator[None]:
        previous = self.phase
        self.phase = name
        started = time.perf_counter()
        try:
            yield
        finally:
            with self._lock:
                stats = self._stats.setdefault(name, _empty_stats())
                stats["wall_ms"] += (time.perf_counter() - started) * 1000.0
            self.phase = previous

    def snapshot(self, phase: str) -> dict[str, int | float]:
        with self._lock:
            return dict(self._stats.get(phase, _empty_stats()))

    @staticmethod
    def delta(before: dict[str, int | float], after: dict[str, int | float]) -> dict[str, int | float]:
        return {key: after.get(key, 0) - before.get(key, 0) for key in _empty_stats()}

    def report(self) -> dict[str, dict[str, int | float]]:
        with self._lock:
            return {phase: dict(stats) for phase, stats in self._stats.items()}

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
