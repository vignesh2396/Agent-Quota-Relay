"""End-to-end API, SSE, and CLI tests for Slim Mesh."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from slim_mesh.cli import main as cli_main
from slim_mesh.config import MeshConfig
from slim_mesh.db import MeshDB
from slim_mesh.scheduler import MeshScheduler
from slim_mesh.server import create_app
from slim_mesh.workers import RunResult
from tests.conftest import FakeCall, FakeClock, FakeWorkerAdapter


def test_full_api_lifecycle_and_sse(
    mesh_config: MeshConfig,
    mesh_db: MeshDB,
    fake_clock: FakeClock,
    git_repo: Path,
    allow_subprocess,
) -> None:
    allow_subprocess([sys.executable])

    def _edit(call: FakeCall) -> RunResult:
        (call.worktree_path / "hello.txt").write_text("api updated\n", encoding="utf-8")
        return RunResult(status="ok", output="ok", model=call.model, worker="opencode")

    sched = MeshScheduler(
        db=mesh_db,
        config=mesh_config,
        adapters=[FakeWorkerAdapter(on_run=_edit)],
        clock=fake_clock,
    )
    app = create_app(
        config=mesh_config, db=mesh_db, scheduler=sched, start_scheduler=False
    )
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["db_ok"] is True

    create = client.post(
        "/api/tasks",
        json={
            "title": "API lifecycle task",
            "prompt": "Update hello.txt",
            "repo_path": str(git_repo),
            "test_cmd": f'"{sys.executable}" -c "assert True"',
        },
    )
    assert create.status_code == 201
    task_id = create.json()["task_id"]

    run_res = client.post("/api/runner/trigger")
    assert run_res.status_code == 200
    assert run_res.json()["status"] == "REVIEW"

    detail = client.get(f"/api/tasks/{task_id}").json()
    assert detail["task"]["test_passed"] is True
    assert len(detail["events"]) >= 4

    diff_res = client.get(f"/api/tasks/{task_id}/diff").json()
    assert "+api updated" in diff_res["diff"]

    # SSE snapshot endpoint emits valid JSON frame.
    with client.stream("GET", "/api/stream?once=true") as resp:
        assert resp.status_code == 200
        text = "".join(resp.iter_text())
    assert "event: snapshot" in text
    data_line = next(line for line in text.splitlines() if line.startswith("data: "))
    snap = json.loads(data_line[6:])
    assert snap["counts"]["REVIEW"] == 1

    merge_res = client.post(f"/api/tasks/{task_id}/merge")
    assert merge_res.status_code == 200
    assert merge_res.json()["merged"] is True
    assert (git_repo / "hello.txt").read_text(encoding="utf-8") == "api updated\n"


def test_api_token_guard_and_lessons_search(
    mesh_config: MeshConfig,
    mesh_db: MeshDB,
    monkeypatch,
) -> None:
    monkeypatch.setenv("SLIM_MESH_TOKEN", "top-secret-token")
    mesh_db.save_lesson("t_1", "Timeout fix", "Added retry", "opencode")
    app = create_app(config=mesh_config, db=mesh_db, start_scheduler=False)
    client = TestClient(app)

    assert client.get("/api/tasks").status_code == 401
    assert (
        client.get(
            "/api/lessons?q=retry",
            headers={"Authorization": "Bearer top-secret-token"},
        ).json()["lessons"][0]["task_id"]
        == "t_1"
    )


def test_cli_add_list_status_doctor(
    tmp_path: Path, monkeypatch, capsys, allow_subprocess
) -> None:
    git_exe = shutil.which("git")
    allow_subprocess(["git"])
    if git_exe:
        allow_subprocess([git_exe])
    db_file = tmp_path / "cli.db"
    monkeypatch.setenv("SLIM_MESH_DB", str(db_file))

    assert (
        cli_main(
            ["add", "--title", "CLI task", "--prompt", "do it", "--repo", str(tmp_path)]
        )
        == 0
    )
    created = json.loads(capsys.readouterr().out)
    assert created["status"] == "QUEUED"

    assert cli_main(["list", "--json"]) == 0
    items = json.loads(capsys.readouterr().out)
    assert len(items) == 1

    assert cli_main(["status"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["counts"]["QUEUED"] == 1

    assert cli_main(["doctor"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["db_ok"] is True


def test_models_rotation_and_split_plan_api(
    mesh_config: MeshConfig,
    mesh_db: MeshDB,
    fake_clock: FakeClock,
    git_repo: Path,
) -> None:
    def _planner(call: FakeCall) -> RunResult:
        return RunResult(
            status="ok",
            output=json.dumps(
                [
                    {"title": "Part A", "prompt": "Write a.txt"},
                    {"title": "Part B", "prompt": "Write b.txt"},
                ]
            ),
            model=call.model,
            worker="opencode",
        )

    sched = MeshScheduler(
        db=mesh_db,
        config=mesh_config,
        adapters=[FakeWorkerAdapter(on_run=_planner)],
        clock=fake_clock,
    )
    app = create_app(
        config=mesh_config, db=mesh_db, scheduler=sched, start_scheduler=False
    )
    client = TestClient(app)

    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    items = models_res.json()["models"]
    assert [m["model"] for m in items] == ["opencode/model-a", "opencode/model-b"]

    demote = client.post(
        "/api/models/demote",
        json={"worker": "opencode", "model": "opencode/model-a"},
    )
    assert demote.status_code == 200
    assert [m["model"] for m in client.get("/api/models").json()["models"]] == [
        "opencode/model-b",
        "opencode/model-a",
    ]

    tog = client.post(
        "/api/models/toggle",
        json={"worker": "opencode", "model": "opencode/model-b", "disabled": True},
    )
    assert tog.status_code == 200 and tog.json()["disabled"] is True

    rst = client.post("/api/models/rotation/reset", json={"clear_disabled": True})
    assert rst.status_code == 200
    after = client.get("/api/models").json()["models"]
    assert [m["model"] for m in after] == ["opencode/model-a", "opencode/model-b"]
    assert all(not m["disabled"] for m in after)

    plan_res = client.post(
        "/api/tasks/plan",
        json={
            "title": "Two parts",
            "prompt": "Create a.txt and b.txt",
            "repo_path": str(git_repo),
        },
    )
    assert plan_res.status_code == 200
    subtasks = plan_res.json()["subtasks"]
    assert len(subtasks) == 2

    split_res = client.post(
        "/api/tasks/split",
        json={
            "title": "Two parts",
            "prompt": "Combine a and b",
            "repo_path": str(git_repo),
            "subtasks": subtasks,
        },
    )
    assert split_res.status_code == 201
    body = split_res.json()
    assert len(body["subtasks"]) == 2
    assert body["combine_task"]["task_kind"] == "combine"
    assert set(body["combine_task"]["depends_on"]) == {
        s["task_id"] for s in body["subtasks"]
    }
