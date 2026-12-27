"""Lightweight FastAPI + SSE server powering the Slim Mesh live dashboard."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from slim_mesh.config import MeshConfig, get_resource_path, worker_model_specs
from slim_mesh.db import IdempotencyConflictError, MeshDB
from slim_mesh.scheduler import MeshScheduler
from slim_mesh.worktree import discard_task_worktree, get_task_diff, merge_task_branch

_INDEX_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def _get_index_html_path() -> Path:
    return get_resource_path("slim_mesh/static/index.html")


class CreateTaskRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    prompt: str = Field(..., min_length=1, max_length=20000)
    repo_path: str = Field(..., min_length=1, max_length=1000)
    base_branch: str = Field(default="", max_length=200)
    test_cmd: str = Field(default="", max_length=500)
    priority: str = Field(default="normal")
    allow_free_models: bool = True
    auto_merge: bool = False
    run_after: str | float | None = None
    max_retries: int | None = None
    idempotency_key: str = Field(default="", max_length=200)


class CancelTaskRequest(BaseModel):
    instance_id: str = Field(default="", max_length=120)
    turn_token: str = Field(default="", max_length=120)


class ClearCooldownRequest(BaseModel):
    worker: str | None = None
    model: str | None = None


class ModelToggleRequest(BaseModel):
    worker: str = Field(..., min_length=1, max_length=100)
    model: str = Field(..., min_length=1, max_length=200)
    disabled: bool


class ModelDemoteRequest(BaseModel):
    worker: str = Field(..., min_length=1, max_length=100)
    model: str = Field(..., min_length=1, max_length=200)


class ResetRotationRequest(BaseModel):
    clear_disabled: bool = False


class SubtaskSpec(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    prompt: str = Field(..., min_length=1, max_length=20000)


class CreateSplitTaskRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    prompt: str = Field(default="", max_length=20000)
    repo_path: str = Field(..., min_length=1, max_length=1000)
    subtasks: list[SubtaskSpec] = Field(..., min_length=2, max_length=8)
    base_branch: str = Field(default="", max_length=200)
    test_cmd: str = Field(default="", max_length=500)
    priority: str = Field(default="normal")
    allow_free_models: bool = True
    auto_merge: bool = False
    max_retries: int | None = None


class PlanSplitRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    prompt: str = Field(..., min_length=1, max_length=20000)
    repo_path: str = Field(..., min_length=1, max_length=1000)
    allow_free_models: bool = True


def _verify_auth(
    authorization: str | None = Header(default=None),
    token: str | None = Query(default=None),
) -> None:
    expected = os.getenv("SLIM_MESH_TOKEN", "").strip()
    if not expected:
        return
    provided = ""
    if authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    elif token:
        provided = token.strip()
    if not secrets.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401, detail="Invalid or missing SLIM_MESH_TOKEN"
        )


def _worker_model_specs(
    scheduler: MeshScheduler, config: MeshConfig
) -> list[tuple[str, str, bool]]:
    return worker_model_specs(config, [adapter.name for adapter in scheduler.adapters])


def _build_snapshot(
    db: MeshDB, scheduler: MeshScheduler, config: MeshConfig
) -> dict[str, Any]:
    specs = _worker_model_specs(scheduler, config)
    return {
        "version": db.get_state_version(),
        "server_time": time.time(),
        "counts": db.task_counts(),
        "active_task_id": scheduler.active_task_id,
        "active_task_ids": scheduler.active_task_ids,
        "reserved_models": {
            tid: f"{w}/{m}" for tid, (w, m) in scheduler.reserved_models.items()
        },
        "last_cycle_at": scheduler.last_cycle_at,
        "tasks": db.list_tasks(limit=200),
        "cooldowns": db.list_cooldowns(),
        "worker_quota": scheduler.quota_snapshot(),
        "models": [
            {"worker": w, "id": m_id, "free": is_free} for w, m_id, is_free in specs
        ],
        "model_stats": db.list_models_with_stats(specs),
    }


def create_app(
    *,
    config: MeshConfig,
    db: MeshDB | None = None,
    scheduler: MeshScheduler | None = None,
    start_scheduler: bool = True,
) -> FastAPI:
    mesh_db = db or MeshDB(config.db_path)
    mesh_scheduler = scheduler or MeshScheduler(db=mesh_db, config=config)
    stop_event = threading.Event()
    worker_thread: threading.Thread | None = None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal worker_thread
        if start_scheduler:
            worker_thread = threading.Thread(
                target=mesh_scheduler.run_forever,
                args=(stop_event,),
                name="slim-mesh-scheduler",
                daemon=True,
            )
            worker_thread.start()
        try:
            yield
        finally:
            stop_event.set()
            mesh_scheduler.wake()
            if worker_thread is not None:
                worker_thread.join(timeout=3)

    app = FastAPI(title="Slim Mesh", version="1.0.0", lifespan=lifespan)
    app.state.db = mesh_db
    app.state.scheduler = mesh_scheduler
    app.state.config = config

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        index_path = _get_index_html_path()
        if not index_path.exists():
            return HTMLResponse("<h1>Slim Mesh UI missing</h1>", status_code=500)
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        adapter_statuses: list[dict[str, Any]] = []
        for adapter in mesh_scheduler.adapters:
            ok, detail = adapter.is_available()
            adapter_statuses.append(
                {"name": adapter.name, "available": ok, "detail": detail}
            )
        return {
            "status": "ok",
            "db_ok": mesh_db.integrity_check(),
            "db_path": str(mesh_db.db_path),
            "active_task_id": mesh_scheduler.active_task_id,
            "active_task_ids": mesh_scheduler.active_task_ids,
            "max_concurrency": config.scheduler.max_concurrency,
            "last_cycle_at": mesh_scheduler.last_cycle_at,
            "adapters": adapter_statuses,
        }

    @app.get("/api/tasks", dependencies=[Depends(_verify_auth)])
    def list_tasks(status: str | None = None) -> dict[str, Any]:
        return {
            "counts": mesh_db.task_counts(),
            "active_task_id": mesh_scheduler.active_task_id,
            "tasks": mesh_db.list_tasks(status=status, limit=200),
        }

    @app.post("/api/tasks", dependencies=[Depends(_verify_auth)], status_code=201)
    def create_task(payload: CreateTaskRequest) -> JSONResponse:
        try:
            task, reused = mesh_db.add_task_with_status(
                title=payload.title,
                prompt=payload.prompt,
                repo_path=payload.repo_path,
                base_branch=payload.base_branch,
                test_cmd=payload.test_cmd,
                priority=payload.priority,
                allow_free_models=payload.allow_free_models,
                auto_merge=payload.auto_merge,
                run_after=payload.run_after,
                max_retries=(
                    config.scheduler.max_retries
                    if payload.max_retries is None
                    else payload.max_retries
                ),
                idempotency_key=payload.idempotency_key,
            )
        except IdempotencyConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not reused:
            mesh_scheduler.wake()
        return JSONResponse(
            content={**task, "reused": reused},
            status_code=200 if reused else 201,
        )

    @app.post("/api/tasks/split", dependencies=[Depends(_verify_auth)], status_code=201)
    def create_split_task(payload: CreateSplitTaskRequest) -> dict[str, Any]:
        try:
            created = mesh_db.add_split_task(
                title=payload.title,
                prompt=payload.prompt,
                repo_path=payload.repo_path,
                subtasks=[s.model_dump() for s in payload.subtasks],
                base_branch=payload.base_branch,
                test_cmd=payload.test_cmd,
                priority=payload.priority,
                allow_free_models=payload.allow_free_models,
                auto_merge=payload.auto_merge,
                max_retries=(
                    config.scheduler.max_retries
                    if payload.max_retries is None
                    else payload.max_retries
                ),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        mesh_scheduler.wake()
        return created

    @app.post("/api/tasks/plan", dependencies=[Depends(_verify_auth)])
    def plan_split_task(payload: PlanSplitRequest) -> dict[str, Any]:
        try:
            return mesh_scheduler.plan_subtasks(
                title=payload.title,
                prompt=payload.prompt,
                repo_path=payload.repo_path,
                allow_free_models=payload.allow_free_models,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/tasks/{task_id}", dependencies=[Depends(_verify_auth)])
    def get_task_detail(task_id: str) -> dict[str, Any]:
        task = mesh_db.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        return {"task": task, "events": mesh_db.list_events(task_id, limit=500)}

    @app.get("/api/tasks/{task_id}/diff", dependencies=[Depends(_verify_auth)])
    def task_diff(task_id: str) -> dict[str, Any]:
        task = mesh_db.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        try:
            diff_text = get_task_diff(
                repo_path=task["repo_path"],
                branch_name=str(task.get("branch_name") or ""),
                base_branch=str(task.get("base_branch") or ""),
                worktree_path=task.get("worktree_path") or None,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "task_id": task_id,
            "branch_name": task.get("branch_name") or "",
            "diff_stat": task.get("diff_stat") or "",
            "diff": diff_text,
        }

    @app.post("/api/tasks/{task_id}/merge", dependencies=[Depends(_verify_auth)])
    def merge_task(task_id: str) -> dict[str, Any]:
        task = mesh_db.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        if task["status"] != "REVIEW":
            raise HTTPException(
                status_code=400, detail=f"Cannot merge task in status {task['status']}"
            )
        result = merge_task_branch(
            repo_path=task["repo_path"],
            branch_name=str(task.get("branch_name") or ""),
            worktree_path=task.get("worktree_path") or None,
            base_branch=str(task.get("base_branch") or ""),
        )
        if not result.merged:
            mesh_db.add_event(task_id, "MERGE_BLOCKED", result.message, level="warn")
            raise HTTPException(status_code=409, detail=result.message)
        mesh_db.add_event(task_id, "MERGED", result.message)
        updated = mesh_db.update_task(
            task_id, status="MERGED", worktree_path="", last_error=""
        )
        return {"merged": True, "message": result.message, "task": updated}

    @app.post("/api/tasks/{task_id}/discard", dependencies=[Depends(_verify_auth)])
    def discard_task(task_id: str) -> dict[str, Any]:
        task = mesh_db.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        if task["status"] == "RUNNING":
            raise HTTPException(
                status_code=409, detail="Cannot discard a currently running task"
            )
        discard_task_worktree(
            repo_path=task["repo_path"],
            branch_name=str(task.get("branch_name") or ""),
            worktree_path=task.get("worktree_path") or None,
        )
        mesh_db.add_event(
            task_id, "CANCELLED", "Discarded task worktree and branch.", level="warn"
        )
        updated = mesh_db.update_task(
            task_id,
            status="CANCELLED",
            worktree_path="",
            branch_name="",
            has_changes=False,
        )
        return {"discarded": True, "task": updated}

    @app.post("/api/tasks/{task_id}/retry", dependencies=[Depends(_verify_auth)])
    def retry_task(task_id: str) -> dict[str, Any]:
        task = mesh_db.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        if task["status"] == "RUNNING":
            raise HTTPException(status_code=409, detail="Task is already running")
        mesh_db.add_event(task_id, "QUEUED", "Manually re-queued for retry.")
        updated = mesh_db.update_task(
            task_id,
            status="QUEUED",
            retry_count=0,
            next_retry_at=None,
            last_error="",
            finished_at=None,
        )
        mesh_scheduler.wake()
        return {"task": updated}

    @app.post("/api/tasks/{task_id}/cancel", dependencies=[Depends(_verify_auth)])
    def cancel_task(
        task_id: str,
        payload: CancelTaskRequest | None = None,
    ) -> dict[str, Any]:
        req = payload or CancelTaskRequest()
        result = mesh_scheduler.cancel_active_task(
            task_id,
            instance_id=req.instance_id,
            turn_token=req.turn_token,
        )
        if result.get("outcome") == "not_found":
            raise HTTPException(status_code=404, detail="Task not found")
        return result

    @app.get("/api/cooldowns", dependencies=[Depends(_verify_auth)])
    def get_cooldowns() -> dict[str, Any]:
        specs = _worker_model_specs(mesh_scheduler, config)
        return {
            "cooldowns": mesh_db.list_cooldowns(),
            "worker_quota": mesh_scheduler.quota_snapshot(),
            "models": [
                {"worker": w, "id": m_id, "free": is_free} for w, m_id, is_free in specs
            ],
        }

    @app.get("/api/models", dependencies=[Depends(_verify_auth)])
    def get_models() -> dict[str, Any]:
        specs = _worker_model_specs(mesh_scheduler, config)
        return {
            "models": mesh_db.list_models_with_stats(specs),
            "reserved_models": {
                tid: f"{w}/{m}"
                for tid, (w, m) in mesh_scheduler.reserved_models.items()
            },
            "max_concurrency": config.scheduler.max_concurrency,
        }

    @app.post("/api/models/toggle", dependencies=[Depends(_verify_auth)])
    def toggle_model(payload: ModelToggleRequest) -> dict[str, Any]:
        updated = mesh_db.set_model_disabled(
            worker=payload.worker,
            model=payload.model,
            disabled=payload.disabled,
        )
        mesh_scheduler.wake()
        return updated

    @app.post("/api/models/demote", dependencies=[Depends(_verify_auth)])
    def demote_model(payload: ModelDemoteRequest) -> dict[str, Any]:
        new_pos = mesh_db.demote_model_to_back(
            worker=payload.worker,
            model=payload.model,
        )
        mesh_scheduler.wake()
        return {
            "worker": payload.worker,
            "model": payload.model,
            "queue_order": new_pos,
        }

    @app.post("/api/models/rotation/reset", dependencies=[Depends(_verify_auth)])
    def reset_rotation(payload: ResetRotationRequest | None = None) -> dict[str, Any]:
        req = payload or ResetRotationRequest()
        pairs = [
            (w, m_id) for w, m_id, _free in _worker_model_specs(mesh_scheduler, config)
        ]
        mesh_db.reset_model_rotation(pairs, clear_disabled=req.clear_disabled)
        mesh_scheduler.wake()
        return {"reset": True, "count": len(pairs)}

    @app.post("/api/cooldowns/clear", dependencies=[Depends(_verify_auth)])
    def clear_cooldowns(payload: ClearCooldownRequest | None = None) -> dict[str, Any]:
        req = payload or ClearCooldownRequest()
        cleared = mesh_db.clear_model_cooldown(worker=req.worker, model=req.model)
        mesh_scheduler.wake()
        return {"cleared": cleared}

    @app.post("/api/runner/trigger", dependencies=[Depends(_verify_auth)])
    def trigger_runner() -> dict[str, Any]:
        mesh_scheduler.wake()
        return mesh_scheduler.run_once()

    @app.get("/api/lessons", dependencies=[Depends(_verify_auth)])
    def search_lessons(q: str = "", limit: int = 10) -> dict[str, Any]:
        return {"lessons": mesh_db.search_lessons(q, limit=min(max(limit, 1), 50))}

    @app.get("/api/stream", dependencies=[Depends(_verify_auth)])
    async def stream_updates(once: bool = False) -> StreamingResponse:
        async def event_gen() -> AsyncIterator[str]:
            last_version = -1
            while True:
                current = mesh_db.get_state_version()
                if current != last_version:
                    last_version = current
                    snap = _build_snapshot(mesh_db, mesh_scheduler, config)
                    yield f"event: snapshot\ndata: {json.dumps(snap)}\n\n"
                    if once:
                        break
                else:
                    yield ": keepalive\n\n"
                await asyncio.sleep(1.0)

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app
