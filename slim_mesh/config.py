"""Typed configuration loader for Slim Mesh (no secrets stored here)."""

from __future__ import annotations

import os
import shutil
import sys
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
)


DEFAULT_ANTIGRAVITY_MODELS: tuple[dict[str, Any], ...] = (
    {"id": "gemini-helium-high", "free": True},
    {"id": "gemini-4-hydrogen-high", "free": True},
    {"id": "gemini-helium-medium", "free": True},
    {"id": "gemini-4-hydrogen-medium", "free": True},
)

DEFAULT_GITHUB_COPILOT_MODELS: tuple[dict[str, Any], ...] = (
    {"id": "fusion", "free": False},
)

DEFAULT_CODEX_MODELS: tuple[dict[str, Any], ...] = (
    {"id": "gpt-6.2-sol", "free": False},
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
    checkpoint_interval_seconds: int = 900
    keep_awake: bool = False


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
    stop_command: tuple[str, ...] = ()


@dataclass(frozen=True)
class AntigravityConfig:
    enabled: bool = True
    binary: str = "agy"
    sandbox: bool = False
    reserve_percent: float = 5.0
    weekly_reserve_percent: float = 5.0
    save_at_percent: float = 1.0
    usage_poll_seconds: int = 180
    stop_command: tuple[str, ...] = ()
    models: tuple[ModelSpec, ...] = field(
        default_factory=lambda: tuple(
            ModelSpec(id=m["id"], free=bool(m["free"]))
            for m in DEFAULT_ANTIGRAVITY_MODELS
        )
    )


@dataclass(frozen=True)
class GitHubCopilotConfig:
    enabled: bool = True
    binary: str = "copilot"
    models: tuple[ModelSpec, ...] = field(
        default_factory=lambda: tuple(
            ModelSpec(id=m["id"], free=bool(m["free"]))
            for m in DEFAULT_GITHUB_COPILOT_MODELS
        )
    )


@dataclass(frozen=True)
class CodexConfig:
    enabled: bool = True
    binary: str = "codex"
    models: tuple[ModelSpec, ...] = field(
        default_factory=lambda: tuple(
            ModelSpec(id=m["id"], free=bool(m["free"])) for m in DEFAULT_CODEX_MODELS
        )
    )


@dataclass(frozen=True)
class MeshConfig:
    db_path: Path = Path("slim_mesh.db")
    server: ServerConfig = field(default_factory=ServerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    opencode: OpenCodeConfig = field(default_factory=OpenCodeConfig)
    antigravity: AntigravityConfig = field(default_factory=AntigravityConfig)
    github_copilot: GitHubCopilotConfig = field(default_factory=GitHubCopilotConfig)
    codex: CodexConfig = field(default_factory=CodexConfig)
    rotation: tuple[str, ...] = ()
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


def _parse_percent(value: Any, name: str) -> float:
    parsed = _parse_float(value, name, minimum=0.0)
    if parsed > 100.0:
        raise ValueError(f"{name} must be <= 100.0, got {parsed}")
    return parsed


def _parse_stop_command(raw_cmd: Any, field_name: str) -> tuple[str, ...]:
    if raw_cmd is None:
        return ()
    if not isinstance(raw_cmd, list) or not all(
        isinstance(item, str) and item.strip() for item in raw_cmd
    ):
        raise ValueError(f"{field_name} must be a list of non-empty strings")
    return tuple(item.strip() for item in raw_cmd)


def _parse_models(
    raw_models: Any,
    default_models: tuple[ModelSpec, ...] | None = None,
    field_name: str = "opencode.models",
) -> tuple[ModelSpec, ...]:
    if raw_models is None:
        return default_models if default_models is not None else OpenCodeConfig().models
    if not isinstance(raw_models, list) or not raw_models:
        raise ValueError(f"{field_name} must be a non-empty list")
    specs: list[ModelSpec] = []
    for idx, entry in enumerate(raw_models):
        if isinstance(entry, str):
            model_id = entry.strip()
            is_free = True
        elif isinstance(entry, dict):
            model_id = str(entry.get("id", "")).strip()
            is_free = bool(entry.get("free", True))
        else:
            raise TypeError(f"{field_name}[{idx}] must be a string or mapping")
        if not model_id:
            raise ValueError(f"{field_name}[{idx}].id cannot be empty")
        specs.append(ModelSpec(id=model_id, free=is_free))
    return tuple(specs)


def _parse_rotation(raw_rotation: Any) -> tuple[str, ...]:
    if raw_rotation is None:
        return ()
    if not isinstance(raw_rotation, list):
        raise TypeError("rotation must be a list of 'worker/model' strings")
    entries: list[str] = []
    for idx, item in enumerate(raw_rotation):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"rotation[{idx}] must be a non-empty string")
        entries.append(item.strip())
    return tuple(entries)


def _interleave_models(
    by_worker: dict[str, tuple[ModelSpec, ...]],
) -> list[tuple[str, str, bool]]:
    """Interleave OpenCode and Antigravity models cleanly for balanced failover."""
    workers = list(by_worker.keys())
    if len(workers) <= 1 or not (
        "opencode" in by_worker and "antigravity" in by_worker
    ):
        return [
            (worker, m.id, m.free)
            for worker, models in by_worker.items()
            for m in models
        ]

    primary = list(by_worker["opencode"])
    secondary = list(by_worker["antigravity"])
    merged: list[tuple[str, str, bool]] = []
    p_idx = 0
    s_idx = 0
    if primary:
        merged.append(("opencode", primary[0].id, primary[0].free))
        p_idx = 1
    if secondary:
        merged.append(("antigravity", secondary[0].id, secondary[0].free))
        s_idx = 1
    while p_idx < len(primary) or s_idx < len(secondary):
        for _ in range(2):
            if p_idx < len(primary):
                merged.append(("opencode", primary[p_idx].id, primary[p_idx].free))
                p_idx += 1
        if s_idx < len(secondary):
            merged.append(("antigravity", secondary[s_idx].id, secondary[s_idx].free))
            s_idx += 1

    for worker, models in by_worker.items():
        if worker in ("opencode", "antigravity"):
            continue
        for m in models:
            merged.append((worker, m.id, m.free))
    return merged


def _worker_model_key(worker: str, model_id: str) -> str:
    prefix = f"{worker}/"
    return model_id if model_id.startswith(prefix) else f"{prefix}{model_id}"


def worker_model_specs(
    config: MeshConfig,
    worker_names: list[str] | None = None,
) -> list[tuple[str, str, bool]]:
    """Return ordered `(worker, model_id, free)` entries across active adapters."""
    by_worker: dict[str, tuple[ModelSpec, ...]] = {}
    if worker_names is None:
        by_worker["opencode"] = config.opencode.models
        if config.antigravity.enabled:
            by_worker["antigravity"] = config.antigravity.models
        if config.github_copilot.enabled:
            by_worker["github_copilot"] = config.github_copilot.models
        if config.codex.enabled:
            by_worker["codex"] = config.codex.models
    else:
        for name in worker_names:
            if name == "opencode":
                by_worker[name] = config.opencode.models
            elif name == "antigravity" and config.antigravity.enabled:
                by_worker[name] = config.antigravity.models
            elif name == "github_copilot" and config.github_copilot.enabled:
                by_worker[name] = config.github_copilot.models
            elif name == "codex" and config.codex.enabled:
                by_worker[name] = config.codex.models
            elif name not in ("antigravity", "github_copilot", "codex"):
                # Custom/test adapters continue to inherit opencode.models.
                by_worker[name] = config.opencode.models

    default_order = _interleave_models(by_worker)
    if not config.rotation:
        return default_order

    lookup: dict[str, tuple[str, str, bool]] = {}
    for item in default_order:
        worker, model_id, _free = item
        lookup[_worker_model_key(worker, model_id)] = item
        lookup[f"{worker}/{model_id}"] = item

    ordered: list[tuple[str, str, bool]] = []
    seen: set[tuple[str, str]] = set()
    for raw_key in config.rotation:
        entry = lookup.get(raw_key)
        if entry is None:
            continue
        pair = (entry[0], entry[1])
        if pair in seen:
            continue
        seen.add(pair)
        ordered.append(entry)
    for entry in default_order:
        pair = (entry[0], entry[1])
        if pair not in seen:
            seen.add(pair)
            ordered.append(entry)
    return ordered


def is_frozen() -> bool:
    """Return True when running from a PyInstaller-frozen executable."""
    return bool(getattr(sys, "frozen", False))


def get_app_data_dir() -> Path:
    """Return per-user Windows AppData directory for Agent Quota Relay."""
    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data).expanduser() / "AgentQuotaRelay"
    return Path.home() / "AppData" / "Local" / "AgentQuotaRelay"


def get_bundle_dir() -> Path:
    """Return bundled PyInstaller _MEIPASS directory, or repo root in source mode."""
    meipass = getattr(sys, "_MEIPASS", None)
    if is_frozen() and meipass:
        return Path(meipass)
    return Path(__file__).resolve().parent.parent


def get_resource_path(relative_path: str | Path) -> Path:
    """Resolve a bundled read-only asset relative to bundle/repo root."""
    return (get_bundle_dir() / relative_path).resolve()


def load_config(config_path: Path | str | None = None) -> MeshConfig:
    """Load MeshConfig from explicit path, SLIM_MESH_CONFIG, or local defaults."""
    frozen = is_frozen()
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
        elif frozen:
            exe_cfg = Path(sys.executable).resolve().parent / "slim_mesh.yaml"
            if exe_cfg.is_file():
                resolved_file = exe_cfg
            else:
                app_data_dir = get_app_data_dir()
                app_cfg = app_data_dir / "slim_mesh.yaml"
                if app_cfg.is_file():
                    resolved_file = app_cfg
                else:
                    bundled_example = get_resource_path("slim_mesh.yaml.example")
                    if bundled_example.is_file():
                        app_data_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(bundled_example, app_cfg)
                        resolved_file = app_cfg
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

    if resolved_file is not None:
        base_dir = resolved_file.parent
    elif frozen:
        base_dir = get_app_data_dir()
    else:
        base_dir = Path.cwd()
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
        checkpoint_interval_seconds=_parse_int(
            sch_raw.get("checkpoint_interval_seconds", 900),
            "scheduler.checkpoint_interval_seconds",
            minimum=0,
        ),
        keep_awake=bool(sch_raw.get("keep_awake", False)),
    )

    oc_raw = raw.get("opencode") or {}
    binary = str(oc_raw.get("binary", "opencode")).strip() or "opencode"
    opencode = OpenCodeConfig(
        binary=binary,
        models=_parse_models(
            oc_raw.get("models"),
            default_models=OpenCodeConfig().models,
            field_name="opencode.models",
        ),
        stop_command=_parse_stop_command(
            oc_raw.get("stop_command"), "opencode.stop_command"
        ),
    )

    ag_raw = raw.get("antigravity") or {}
    if not isinstance(ag_raw, dict):
        raise TypeError("antigravity must be a YAML mapping")
    ag_enabled = bool(ag_raw.get("enabled", True))
    ag_binary = str(ag_raw.get("binary", "agy")).strip() or "agy"
    antigravity = AntigravityConfig(
        enabled=ag_enabled,
        binary=ag_binary,
        sandbox=bool(ag_raw.get("sandbox", False)),
        reserve_percent=_parse_percent(
            ag_raw.get("reserve_percent", 5.0), "antigravity.reserve_percent"
        ),
        weekly_reserve_percent=_parse_percent(
            ag_raw.get("weekly_reserve_percent", 5.0),
            "antigravity.weekly_reserve_percent",
        ),
        save_at_percent=_parse_percent(
            ag_raw.get("save_at_percent", 1.0), "antigravity.save_at_percent"
        ),
        usage_poll_seconds=_parse_int(
            ag_raw.get("usage_poll_seconds", 180),
            "antigravity.usage_poll_seconds",
            minimum=10,
        ),
        stop_command=_parse_stop_command(
            ag_raw.get("stop_command"), "antigravity.stop_command"
        ),
        models=_parse_models(
            ag_raw.get("models"),
            default_models=AntigravityConfig().models,
            field_name="antigravity.models",
        ),
    )
    copilot_raw = raw.get("github_copilot") or {}
    if not isinstance(copilot_raw, dict):
        raise TypeError("github_copilot must be a YAML mapping")
    github_copilot = GitHubCopilotConfig(
        enabled=bool(copilot_raw.get("enabled", True)),
        binary=str(copilot_raw.get("binary", "copilot")).strip() or "copilot",
        models=_parse_models(
            copilot_raw.get("models"),
            default_models=GitHubCopilotConfig().models,
            field_name="github_copilot.models",
        ),
    )

    codex_raw = raw.get("codex") or {}
    if not isinstance(codex_raw, dict):
        raise TypeError("codex must be a YAML mapping")
    codex = CodexConfig(
        enabled=bool(codex_raw.get("enabled", True)),
        binary=str(codex_raw.get("binary", "codex")).strip() or "codex",
        models=_parse_models(
            codex_raw.get("models"),
            default_models=CodexConfig().models,
            field_name="codex.models",
        ),
    )
    rotation = _parse_rotation(raw.get("rotation"))

    return MeshConfig(
        db_path=db_path,
        server=server,
        scheduler=scheduler,
        opencode=opencode,
        antigravity=antigravity,
        github_copilot=github_copilot,
        codex=codex,
        rotation=rotation,
        source_path=resolved_file,
    )
