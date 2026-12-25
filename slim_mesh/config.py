"""Typed configuration loader for Slim Mesh (no secrets stored here)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_MODELS: tuple[dict[str, Any], ...] = (
    {"id": "opencode/deepseek-v4.1-flash-free", "free": True},
    {"id": "opencode/big-pickle", "free": True},
    {"id": "opencode/flint-v1.1-free", "free": True},
    {"id": "opencode/mimo-v2.6-flash-free", "free": True},
    {"id": "opencode/nemotron-3.5-lightning-free", "free": True},
    {"id": "opencode/hy4-flash-free", "free": True},
    {"id": "opencode/iceman-free", "free": True},
    {"id": "opencode/muse-ember-1.1-free", "free": True},
    {"id": "opencode/subq-savant-1.4-free", "free": True},
)


@dataclass(frozen=True)
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765


@dataclass(frozen=True)
class SchedulerConfig:
    poll_seconds: float = 10.0
    max_retries: int = 2
    max_concurrency: int = 3
    task_timeout_seconds: int = 600
    idle_timeout_seconds: int = 120
    timeout_cooldown_seconds: int = 120
    test_timeout_seconds: int = 120
    cooldown_base_seconds: int = 300
    cooldown_max_seconds: int = 21600


@dataclass(frozen=True)
class ModelSpec:
    id: str
    free: bool = True


@dataclass(frozen=True)
class OpenCodeConfig:
    binary: str = "opencode"
    models: tuple[ModelSpec, ...] = field(
        default_factory=lambda: tuple(
            ModelSpec(id=m["id"], free=bool(m["free"])) for m in DEFAULT_MODELS
        )
    )


@dataclass(frozen=True)
class MeshConfig:
    db_path: Path = Path("slim_mesh.db")
    server: ServerConfig = field(default_factory=ServerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    opencode: OpenCodeConfig = field(default_factory=OpenCodeConfig)
    source_path: Path | None = None


def _parse_int(value: Any, name: str, minimum: int = 1) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


def _parse_float(value: Any, name: str, minimum: float = 0.05) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {parsed}")
    return parsed


def _parse_models(raw_models: Any) -> tuple[ModelSpec, ...]:
    if raw_models is None:
        return OpenCodeConfig().models
    if not isinstance(raw_models, list) or not raw_models:
        raise ValueError("opencode.models must be a non-empty list")
    specs: list[ModelSpec] = []
    for idx, entry in enumerate(raw_models):
        if isinstance(entry, str):
            model_id = entry.strip()
            is_free = True
        elif isinstance(entry, dict):
            model_id = str(entry.get("id", "")).strip()
            is_free = bool(entry.get("free", True))
        else:
            raise TypeError(f"opencode.models[{idx}] must be a string or mapping")
        if not model_id:
            raise ValueError(f"opencode.models[{idx}].id cannot be empty")
        specs.append(ModelSpec(id=model_id, free=is_free))
    return tuple(specs)


def load_config(config_path: Path | str | None = None) -> MeshConfig:
    """Load MeshConfig from explicit path, SLIM_MESH_CONFIG, or local defaults."""
    resolved_file: Path | None = None
    if config_path is not None:
        resolved_file = Path(config_path).expanduser().resolve()
        if not resolved_file.exists():
            raise FileNotFoundError(f"Config file not found: {resolved_file}")
    else:
        env_cfg = os.getenv("SLIM_MESH_CONFIG", "").strip()
        if env_cfg:
            candidate = Path(env_cfg).expanduser().resolve()
            if not candidate.exists():
                raise FileNotFoundError(
                    f"SLIM_MESH_CONFIG points to missing file: {candidate}"
                )
            resolved_file = candidate
        else:
            for name in ("slim_mesh.yaml", "slim_mesh.yaml.example"):
                candidate = (Path.cwd() / name).resolve()
                if candidate.exists():
                    resolved_file = candidate
                    break

    raw: dict[str, Any] = {}
    if resolved_file is not None:
        loaded = yaml.safe_load(resolved_file.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(
                f"Config file must contain a YAML mapping: {resolved_file}"
            )
        raw = loaded

    base_dir = resolved_file.parent if resolved_file is not None else Path.cwd()
    env_db = os.getenv("SLIM_MESH_DB", "").strip()
    if env_db:
        db_path = Path(env_db).expanduser().resolve()
    else:
        raw_db = Path(str(raw.get("db_path", "slim_mesh.db"))).expanduser()
        db_path = raw_db if raw_db.is_absolute() else (base_dir / raw_db).resolve()

    srv_raw = raw.get("server") or {}
    port = _parse_int(srv_raw.get("port", 8765), "server.port", minimum=1)
    if port > 65535:
        raise ValueError(f"server.port must be <= 65535, got {port}")
    server = ServerConfig(
        host=str(srv_raw.get("host", "127.0.0.1")).strip() or "127.0.0.1",
        port=port,
    )

    sch_raw = raw.get("scheduler") or {}
    cooldown_base = _parse_int(
        sch_raw.get("cooldown_base_seconds", 300),
        "scheduler.cooldown_base_seconds",
        minimum=1,
    )
    cooldown_max = _parse_int(
        sch_raw.get("cooldown_max_seconds", 21600),
        "scheduler.cooldown_max_seconds",
        minimum=cooldown_base,
    )
    scheduler = SchedulerConfig(
        poll_seconds=_parse_float(
            sch_raw.get("poll_seconds", 10.0), "scheduler.poll_seconds", minimum=0.05
        ),
        max_retries=_parse_int(
            sch_raw.get("max_retries", 2), "scheduler.max_retries", minimum=0
        ),
        max_concurrency=_parse_int(
            sch_raw.get("max_concurrency", 3),
            "scheduler.max_concurrency",
            minimum=1,
        ),
        task_timeout_seconds=_parse_int(
            sch_raw.get("task_timeout_seconds", 600),
            "scheduler.task_timeout_seconds",
            minimum=1,
        ),
        idle_timeout_seconds=_parse_int(
            sch_raw.get("idle_timeout_seconds", 120),
            "scheduler.idle_timeout_seconds",
            minimum=0,
        ),
        timeout_cooldown_seconds=_parse_int(
            sch_raw.get("timeout_cooldown_seconds", 120),
            "scheduler.timeout_cooldown_seconds",
            minimum=1,
        ),
        test_timeout_seconds=_parse_int(
            sch_raw.get("test_timeout_seconds", 120),
            "scheduler.test_timeout_seconds",
            minimum=1,
        ),
        cooldown_base_seconds=cooldown_base,
        cooldown_max_seconds=cooldown_max,
    )

    oc_raw = raw.get("opencode") or {}
    binary = str(oc_raw.get("binary", "opencode")).strip() or "opencode"
    opencode = OpenCodeConfig(
        binary=binary,
        models=_parse_models(oc_raw.get("models")),
    )

    return MeshConfig(
        db_path=db_path,
        server=server,
        scheduler=scheduler,
        opencode=opencode,
        source_path=resolved_file,
    )
