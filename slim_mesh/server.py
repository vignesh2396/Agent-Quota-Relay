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
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from slim_mesh.config import MeshConfig
from slim_mesh.db import MeshDB
from slim_mesh.scheduler import MeshScheduler
from slim_mesh.worktree import discard_task_worktree, get_task_diff, merge_task_branch

_INDEX_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"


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


class ClearCooldownRequest(BaseModel):
    worker: str | None = None
    model: str | None = None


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


def _build_snapshot(
    db: MeshDB, scheduler: MeshScheduler, config: MeshConfig
) -> dict[str, Any]:
    return {
        "version": db.get_state_version(),
        "server_time": time.time(),
        "counts": db.task_counts(),
        "active_task_id": scheduler.active_task_id,
        "last_cycle_at": scheduler.last_cycle_at,
        "tasks": db.list_tasks(limit=200),
        "cooldowns": db.list_cooldowns(),
        "models": [{"id": m.id, "free": m.free} for m in config.opencode.models],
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
        if not _INDEX_HTML_PATH.exists():
            return HTMLResponse("<h1>Slim Mesh UI missing</h1>", status_code=500)
        return HTMLResponse(_INDEX_HTML_PATH.read_text(encoding="utf-8"))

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
    def create_task(payload: CreateTaskRequest) -> dict[str, Any]:
        try:
            task = mesh_db.add_task(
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
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        mesh_scheduler.wake()
        return task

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
    def cancel_task(task_id: str) -> dict[str, Any]:
        task = mesh_db.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        if task["status"] == "RUNNING":
            raise HTTPException(status_code=409, detail="Task is currently running")
        mesh_db.add_event(task_id, "CANCELLED", "Cancelled by user.", level="warn")
        updated = mesh_db.update_task(
            task_id, status="CANCELLED", next_retry_at=None, finished_at=time.time()
        )
        return {"task": updated}

    @app.get("/api/cooldowns", dependencies=[Depends(_verify_auth)])
    def get_cooldowns() -> dict[str, Any]:
        return {
            "cooldowns": mesh_db.list_cooldowns(),
            "models": [{"id": m.id, "free": m.free} for m in config.opencode.models],
        }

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
