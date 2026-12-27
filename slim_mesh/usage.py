"""Proactive CLI quota polling and cached reserve checks (non-blocking)."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _parse_rfc3339(value: Any) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.timestamp()


@dataclass(frozen=True)
class UsageSnapshot:
    """Point-in-time usage readout for a worker's subscription quota."""

    worker: str
    five_hour_pct: float | None = None
    weekly_pct: float | None = None
    five_hour_reset_at: float | None = None
    weekly_reset_at: float | None = None
    blocked_until: float | None = None
    stop_reason: str = ""
    fetched_at: float = 0.0
    source: str = ""
    error: str = ""

    def evaluate_reserve(
        self,
        *,
        reserve_percent: float = 0.0,
        weekly_reserve_percent: float = 0.0,
        now: float | None = None,
    ) -> tuple[bool, float | None, str]:
        """Return `(is_reserved, until_ts, reason)` based on active thresholds."""
        ts = time.time() if now is None else now
        if self.blocked_until is not None and self.blocked_until > ts:
            return (
                True,
                self.blocked_until,
                self.stop_reason or f"{self.worker} stop hook active",
            )

        if self.five_hour_pct is not None and reserve_percent > 0:
            expired = (
                self.five_hour_reset_at is not None and self.five_hour_reset_at <= ts
            )
            if not expired and self.five_hour_pct <= reserve_percent:
                until = (
                    self.five_hour_reset_at
                    if self.five_hour_reset_at and self.five_hour_reset_at > ts
                    else ts + 300.0
                )
                return (
                    True,
                    until,
                    (
                        f"{self.worker} 5h quota {self.five_hour_pct:.1f}% "
                        f"<= reserve {reserve_percent:.1f}%"
                    ),
                )

        if self.weekly_pct is not None and weekly_reserve_percent > 0:
            expired = (
                self.weekly_reset_at is not None and self.weekly_reset_at <= ts
            )
            if not expired and self.weekly_pct <= weekly_reserve_percent:
                until = (
                    self.weekly_reset_at
                    if self.weekly_reset_at and self.weekly_reset_at > ts
                    else ts + 300.0
                )
                return (
                    True,
                    until,
                    (
                        f"{self.worker} weekly quota {self.weekly_pct:.1f}% "
                        f"<= reserve {weekly_reserve_percent:.1f}%"
                    ),
                )

        return False, None, ""

    def is_near_limit(
        self, save_at_percent: float = 1.0, now: float | None = None
    ) -> bool:
        """Return True when any active window is at or below `save_at_percent`."""
        if save_at_percent <= 0:
            return False
        ts = time.time() if now is None else now
        for pct, reset_at in (
            (self.five_hour_pct, self.five_hour_reset_at),
            (self.weekly_pct, self.weekly_reset_at),
        ):
            if pct is None:
                continue
            if reset_at is not None and reset_at <= ts:
                continue
            if pct <= save_at_percent:
                return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "worker": self.worker,
            "five_hour_pct": self.five_hour_pct,
            "weekly_pct": self.weekly_pct,
            "five_hour_reset_at": self.five_hour_reset_at,
            "weekly_reset_at": self.weekly_reset_at,
            "blocked_until": self.blocked_until,
            "stop_reason": self.stop_reason,
            "fetched_at": self.fetched_at,
            "source": self.source,
            "error": self.error,
        }


def _parse_bucket(
    bucket: dict[str, Any], now: float
) -> tuple[float, float | None, bool] | None:
    frac = bucket.get("remaining_fraction")
    if not isinstance(frac, (int, float)):
        return None
    pct = max(0.0, min(1.0, float(frac))) * 100.0
    reset_at = _parse_rfc3339(bucket.get("reset_time"))
    expired = reset_at is not None and reset_at <= now
    return pct, reset_at, expired


def _select_agy_group(
    groups: list[dict[str, Any]], model: str | None, now: float
) -> dict[str, Any] | None:
    if not groups:
        return None
    if model:
        needle = model.lower()
        for group in groups:
            haystack = " ".join(
                str(group.get(k) or "") for k in ("name", "description")
            ).lower()
            if needle in haystack:
                return group
    best_group: dict[str, Any] | None = None
    best_min = float("inf")
    for group in groups:
        buckets = group.get("buckets")
        if not isinstance(buckets, list):
            continue
        group_min = float("inf")
        for b in buckets:
            if not isinstance(b, dict):
                continue
            parsed = _parse_bucket(b, now)
            if parsed is not None:
                pct, _reset, _expired = parsed
                group_min = min(group_min, pct)
        if best_group is None or group_min < best_min:
            best_group = group
            best_min = group_min
    return best_group or groups[0]


def parse_agy_usage_json(
    raw_text: str,
    *,
    worker: str = "antigravity",
    model: str | None = None,
    now: float | None = None,
) -> UsageSnapshot | None:
    """Parse `agy usage --json` output into a UsageSnapshot, or None if invalid."""
    ts = time.time() if now is None else now
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    status = payload.get("status")
    if status is not None and str(status).upper() != "SUCCESS":
        return None

    command = payload.get("command")
    data = command.get("data") if isinstance(command, dict) else None
    groups = data.get("groups") if isinstance(data, dict) else None
    if not isinstance(groups, list) or not groups:
        return None

    dict_groups = [g for g in groups if isinstance(g, dict)]
    group = _select_agy_group(dict_groups, model=model, now=ts)
    if group is None:
        return None
    buckets = group.get("buckets")
    if not isinstance(buckets, list):
        return None

    five_pct: float | None = None
    five_reset: float | None = None
    weekly_pct: float | None = None
    weekly_reset: float | None = None
    blocked_until: float | None = None

    for bucket in buckets:
        if not isinstance(bucket, dict):
            continue
        window = str(bucket.get("window") or "").lower()
        parsed = _parse_bucket(bucket, ts)
        if parsed is None:
            continue
        pct, reset_at, expired = parsed
        active_reset = reset_at if (reset_at is not None and not expired) else None
        if window == "5h":
            five_pct = pct
            five_reset = active_reset
        elif window == "weekly":
            weekly_pct = pct
            weekly_reset = active_reset
        if not expired and pct <= 0.0 and active_reset is not None:
            blocked_until = (
                active_reset
                if blocked_until is None
                else max(blocked_until, active_reset)
            )

    return UsageSnapshot(
        worker=worker,
        five_hour_pct=five_pct,
        weekly_pct=weekly_pct,
        five_hour_reset_at=five_reset,
        weekly_reset_at=weekly_reset,
        blocked_until=blocked_until,
        fetched_at=ts,
        source="agy usage --json",
    )


def probe_agy_usage(
    binary: str,
    *,
    model: str | None = None,
    timeout_seconds: float = 30.0,
    now: float | None = None,
) -> UsageSnapshot:
    """Invoke `agy usage --json` once (run from background thread, not hot loop)."""
    ts = time.time() if now is None else now
    try:
        proc = subprocess.run(
            [binary, "usage", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    except Exception as exc:
        return UsageSnapshot(
            worker="antigravity",
            fetched_at=ts,
            source="agy usage --json",
            error=f"agy usage failed: {exc}",
        )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:200]
        return UsageSnapshot(
            worker="antigravity",
            fetched_at=ts,
            source="agy usage --json",
            error=f"agy usage exited {proc.returncode}: {detail}",
        )
    snap = parse_agy_usage_json(proc.stdout, model=model, now=ts)
    if snap is None:
        return UsageSnapshot(
            worker="antigravity",
            fetched_at=ts,
            source="agy usage --json",
            error="agy usage returned unrecognized JSON",
        )
    return snap


def _expand_hook_argv(command: tuple[str, ...] | list[str]) -> list[str]:
    expanded: list[str] = []
    for part in command:
        text = str(part)
        if text.startswith("~"):
            text = os.path.expanduser(text)
        expanded.append(text)
    return expanded


def run_stop_hook(
    worker: str,
    command: tuple[str, ...] | list[str],
    *,
    timeout_seconds: float = 10.0,
    now: float | None = None,
) -> UsageSnapshot:
    """Run an external JSON stop hook (`{\"stop\": bool, \"recheck_at\": \"...\"}`).

    Fail-safe: on error, timeout, or invalid JSON the worker is held back for 5m
    instead of silently burning quota.
    """
    ts = time.time() if now is None else now
    argv = _expand_hook_argv(command)
    if not argv:
        return UsageSnapshot(
            worker=worker,
            fetched_at=ts,
            source="stop_hook",
            error="empty stop_command",
        )
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
    except Exception as exc:
        return UsageSnapshot(
            worker=worker,
            blocked_until=ts + 300.0,
            stop_reason=f"{worker} stop hook failed: {exc}",
            fetched_at=ts,
            source="stop_hook",
            error=str(exc),
        )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:200]
        return UsageSnapshot(
            worker=worker,
            blocked_until=ts + 300.0,
            stop_reason=f"{worker} stop hook exited {proc.returncode}: {detail}",
            fetched_at=ts,
            source="stop_hook",
            error=detail,
        )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return UsageSnapshot(
            worker=worker,
            blocked_until=ts + 300.0,
            stop_reason=f"{worker} stop hook returned invalid JSON",
            fetched_at=ts,
            source="stop_hook",
            error=str(exc),
        )
    if not isinstance(payload, dict) or not isinstance(payload.get("stop"), bool):
        return UsageSnapshot(
            worker=worker,
            blocked_until=ts + 300.0,
            stop_reason=f"{worker} stop hook JSON missing boolean 'stop'",
            fetched_at=ts,
            source="stop_hook",
            error="missing boolean 'stop'",
        )
    recheck_at = _parse_rfc3339(payload.get("recheck_at"))
    if payload["stop"]:
        until = recheck_at if (recheck_at is not None and recheck_at > ts) else ts + 300.0
        return UsageSnapshot(
            worker=worker,
            blocked_until=until,
            stop_reason=str(payload.get("reason") or f"{worker} stop hook requested pause"),
            fetched_at=ts,
            source="stop_hook",
        )
    return UsageSnapshot(
        worker=worker,
        blocked_until=None,
        fetched_at=ts,
        source="stop_hook",
    )


class QuotaCache:
    """Thread-safe non-blocking cache for slow CLI quota probes."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._probes: dict[str, tuple[Callable[[], UsageSnapshot], float]] = {}
        self._snapshots: dict[str, UsageSnapshot] = {}
        self._inflight: set[str] = set()

    def register(
        self,
        worker: str,
        fetcher: Callable[[], UsageSnapshot],
        *,
        ttl_seconds: float = 180.0,
    ) -> None:
        with self._lock:
            self._probes[worker] = (fetcher, max(5.0, float(ttl_seconds)))

    def has_probe(self, worker: str) -> bool:
        with self._lock:
            return worker in self._probes

    def set_snapshot(self, snapshot: UsageSnapshot) -> None:
        with self._lock:
            self._snapshots[snapshot.worker] = snapshot

    def get(
        self,
        worker: str,
        *,
        refresh_if_stale: bool = True,
    ) -> UsageSnapshot | None:
        """Return cached snapshot immediately; kick off async refresh if stale."""
        now = self._clock()
        should_refresh = False
        fetcher: Callable[[], UsageSnapshot] | None = None
        with self._lock:
            snap = self._snapshots.get(worker)
            probe = self._probes.get(worker)
            if refresh_if_stale and probe is not None and worker not in self._inflight:
                probe_fn, ttl = probe
                if snap is None or (now - snap.fetched_at) >= ttl:
                    self._inflight.add(worker)
                    fetcher = probe_fn
                    should_refresh = True
        if should_refresh and fetcher is not None:
            threading.Thread(
                target=self._run_refresh,
                args=(worker, fetcher),
                name=f"slim-mesh-quota-{worker}",
                daemon=True,
            ).start()
        return snap

    def _run_refresh(
        self, worker: str, fetcher: Callable[[], UsageSnapshot]
    ) -> None:
        try:
            snap = fetcher()
        except Exception as exc:
            snap = UsageSnapshot(
                worker=worker,
                fetched_at=self._clock(),
                source="probe",
                error=str(exc),
            )
        finally:
            with self._lock:
                self._inflight.discard(worker)
        with self._lock:
            # Keep previous valid percentages if a transient probe errored.
            prev = self._snapshots.get(worker)
            if (
                snap.error
                and snap.five_hour_pct is None
                and snap.weekly_pct is None
                and snap.blocked_until is None
                and prev is not None
            ):
                self._snapshots[worker] = UsageSnapshot(
                    worker=prev.worker,
                    five_hour_pct=prev.five_hour_pct,
                    weekly_pct=prev.weekly_pct,
                    five_hour_reset_at=prev.five_hour_reset_at,
                    weekly_reset_at=prev.weekly_reset_at,
                    blocked_until=prev.blocked_until,
                    stop_reason=prev.stop_reason,
                    fetched_at=snap.fetched_at,
                    source=prev.source,
                    error=snap.error,
                )
            else:
                self._snapshots[worker] = snap

    def force_refresh(self, worker: str) -> UsageSnapshot | None:
        """Synchronously refresh one registered worker (for CLI/tests)."""
        with self._lock:
            probe = self._probes.get(worker)
        if probe is None:
            return None
        fetcher, _ttl = probe
        snap = fetcher()
        self.set_snapshot(snap)
        return snap

    def snapshot_all(self, *, refresh_if_stale: bool = True) -> dict[str, dict[str, Any]]:
        with self._lock:
            workers = sorted(set(self._probes) | set(self._snapshots))
        out: dict[str, dict[str, Any]] = {}
        for worker in workers:
            snap = self.get(worker, refresh_if_stale=refresh_if_stale)
            if snap is not None:
                out[worker] = snap.to_dict()
        return out
