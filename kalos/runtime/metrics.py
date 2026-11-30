"""Lightweight, thread-safe, zero-dependency Prometheus metrics for Kalos Engine.

Tracks HTTP request volume by `(method, status_class)`, explicit counters for
key operational refusal statuses (`401`, `429`, `503`), and an analysis fit
duration summary (`_count`, `_sum`), rendered in Prometheus text exposition
format (`text/plain; version=0.0.4`).
"""
from __future__ import annotations

import math
import threading
from collections import Counter
from typing import Any

_KNOWN_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})


def _status_class(status_code: int) -> str:
    if 100 <= status_code < 600:
        return f"{status_code // 100}xx"
    return "other"


def _normalize_method(method: str) -> str:
    upper = method.strip().upper()
    return upper if upper in _KNOWN_METHODS else "OTHER"


class MetricsRegistry:
    """Thread-safe in-process metrics store with Prometheus text rendering."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._http_requests: Counter[tuple[str, str]] = Counter()
        self._status_401: int = 0
        self._status_429: int = 0
        self._status_503: int = 0
        self._fit_count: int = 0
        self._fit_duration_sum: float = 0.0

    def record_http_request(self, method: str, status_code: int) -> None:
        """Record one completed HTTP response."""
        norm_method = _normalize_method(method)
        cls = _status_class(int(status_code))
        with self._lock:
            self._http_requests[(norm_method, cls)] += 1
            if status_code == 401:
                self._status_401 += 1
            elif status_code == 429:
                self._status_429 += 1
            elif status_code == 503:
                self._status_503 += 1

    def record_fit_duration(self, duration_seconds: float) -> None:
        """Record the wall-clock duration (in seconds) of an analysis fit."""
        if not math.isfinite(duration_seconds) or duration_seconds < 0.0:
            return
        with self._lock:
            self._fit_count += 1
            self._fit_duration_sum += float(duration_seconds)

    def snapshot(self) -> dict[str, Any]:
        """Return a consistent point-in-time copy of all counters."""
        with self._lock:
            return {
                "http_requests": dict(self._http_requests),
                "status_401": self._status_401,
                "status_429": self._status_429,
                "status_503": self._status_503,
                "fit_count": self._fit_count,
                "fit_duration_sum": self._fit_duration_sum,
            }

    def reset(self) -> None:
        """Clear all counters (intended for unit tests)."""
        with self._lock:
            self._http_requests.clear()
            self._status_401 = 0
            self._status_429 = 0
            self._status_503 = 0
            self._fit_count = 0
            self._fit_duration_sum = 0.0

    def render_prometheus(self) -> str:
        """Render all metrics in Prometheus text exposition format (0.0.4)."""
        snap = self.snapshot()
        lines: list[str] = [
            "# HELP kalos_http_requests_total Total HTTP requests by method and status class.",
            "# TYPE kalos_http_requests_total counter",
        ]
        for (method, status_cls), count in sorted(snap["http_requests"].items()):
            lines.append(
                f'kalos_http_requests_total{{method="{method}",status_class="{status_cls}"}} {count}'
            )
        lines.extend([
            "# HELP kalos_http_responses_401_total Total HTTP 401 Unauthenticated responses.",
            "# TYPE kalos_http_responses_401_total counter",
            f"kalos_http_responses_401_total {snap['status_401']}",
            "# HELP kalos_http_responses_429_total Total HTTP 429 Quota/Rate-Limit responses.",
            "# TYPE kalos_http_responses_429_total counter",
            f"kalos_http_responses_429_total {snap['status_429']}",
            "# HELP kalos_http_responses_503_total Total HTTP 503 Service Unavailable responses.",
            "# TYPE kalos_http_responses_503_total counter",
            f"kalos_http_responses_503_total {snap['status_503']}",
            "# HELP kalos_analysis_fit_duration_seconds Duration of analysis fits in seconds.",
            "# TYPE kalos_analysis_fit_duration_seconds summary",
            f"kalos_analysis_fit_duration_seconds_sum {snap['fit_duration_sum']:.6f}",
            f"kalos_analysis_fit_duration_seconds_count {snap['fit_count']}",
        ])
        return "\n".join(lines) + "\n"


METRICS = MetricsRegistry()


def record_http_request(method: str, status_code: int) -> None:
    """Record one HTTP response on the default process registry."""
    METRICS.record_http_request(method, status_code)


def record_fit_duration(duration_seconds: float) -> None:
    """Record one analysis fit duration on the default process registry."""
    METRICS.record_fit_duration(duration_seconds)


def render_prometheus() -> str:
    """Render the default process registry in Prometheus text exposition format."""
    return METRICS.render_prometheus()


def reset_metrics() -> None:
    """Reset the default process registry (for tests)."""
    METRICS.reset()


__all__ = [
    "METRICS",
    "MetricsRegistry",
    "record_fit_duration",
    "record_http_request",
    "render_prometheus",
    "reset_metrics",
]
