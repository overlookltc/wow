"""Stage 5 regressions: lazy CLI, argparse parsing, wizard robustness, smoke script."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import h11
import pytest

from ai_novel.cli import LLMNotConfiguredError, MissingLLM, main as cli_main
from ai_novel.cli_wizard import InitWizard
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler


REPO_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
VENV_CLI = REPO_ROOT / ".venv" / "bin" / "ai-novel"


def _cli_env(workspace: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["AI_NOVEL_WORKSPACE"] = str(workspace)
    env["DEEPSEEK_API_KEY"] = ""
    env.pop("AI_NOVEL_FAKE_LLM", None)
    env.pop("DEEPSEEK_MODEL", None)
    if extra:
        env.update(extra)
    return env


def _run_cli(
    workspace: Path,
    args: list[str],
    *,
    stdin_text: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(VENV_CLI), *args],
        cwd=str(REPO_ROOT),
        env=_cli_env(workspace, extra_env),
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _write_manifest(
    project_dir: Path,
    project_id: str | None = None,
    *,
    status: str = "init",
    title: str = "Test Novel",
    preferred_time_window: str | None = None,
    max_chapters_per_day: int = 1,
    current_chapter: int = 0,
) -> Path:
    project_dir.mkdir(parents=True, exist_ok=True)
    pid = project_id if project_id is not None else project_dir.name
    data = {
        "project_id": pid,
        "status": status,
        "title": title,
        "genre": "悬疑",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "schedule": {
            "frequency_hours": 24,
            "preferred_time_window": preferred_time_window,
            "max_chapters_per_day": max_chapters_per_day,
        },
        "progress": {"current_chapter": current_chapter, "total_published_words": 0},
        "quality_gate": {},
    }
    path = project_dir / "manifest.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _write_psycho(project_dir: Path, protagonist_name: str | None = "林舟") -> None:
    l2 = project_dir / "l2_nusg"
    l2.mkdir(parents=True, exist_ok=True)
    payload = {"protagonist": {"name": protagonist_name, "role": "主角"} if protagonist_name else {}, "supporting": []}
    (l2 / "Psycho_Matrix.json").write_text(
        json.dumps({
            "ams_version": "1.0",
            "agent_id": "character-psychologist",
            "module_name": "Psycho_Matrix",
            "module_type": "L2_GLOBAL_STATE",
            "updated_by": "init",
            "payload": payload,
        }, ensure_ascii=False),
        encoding="utf-8",
    )


def _all_relative_files(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


# ── P1-11: read-only CLI commands must not create workspace/DBs or require LLM ──


def test_status_on_nonexistent_workspace_exits_zero_without_creating_it(tmp_path):
    workspace = tmp_path / "missing_ws"
    proc = _run_cli(workspace, ["status"])
    assert proc.returncode == 0, proc.stderr
    assert not workspace.exists()


def test_non_llm_commands_do_not_fail_on_missing_llm_key_or_create_workspace(tmp_path):
    workspace = tmp_path / "missing_ws"
    commands = [
        ["status"],
        ["delete", "ghost", "--force"],
        ["confirm", "ghost"],
        ["config", "ghost"],
        ["maintain", "ghost"],
        ["maintain", "--all"],
        ["interact", "choices", "ghost"],
        ["user", "interactions", "u1"],
    ]
    for args in commands:
        proc = _run_cli(workspace, args)
        assert "LLMNotConfiguredError" not in (proc.stdout + proc.stderr), args
        assert "Traceback" not in (proc.stdout + proc.stderr), args
        assert not workspace.exists(), (args, proc.stdout, proc.stderr)


def test_serve_does_not_require_llm_or_create_workspace(tmp_path, monkeypatch):
    workspace = tmp_path / "missing_ws"
    captured: list[dict] = []

    def fake_run(*_args, **kwargs):
        captured.append(kwargs)

    monkeypatch.setattr("uvicorn.run", fake_run)
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("AI_NOVEL_FAKE_LLM", raising=False)
    monkeypatch.setattr(sys, "argv", ["ai-novel", "serve"])
    cli_main()
    assert captured and captured[0]["port"] == 8001
    assert captured[0]["host"] == "127.0.0.1"
    assert not workspace.exists()


@pytest.mark.parametrize(
    "args",
    [
        ["interact", "choices", "p1"],
        ["interact", "polls", "p1"],
        ["interact", "heat", "p1"],
    ],
)
def test_interact_readonly_commands_return_empty_without_creating_dbs(tmp_path, args):
    workspace = tmp_path / "ws"
    _write_manifest(workspace / "p1", "p1", status="serializing")
    before = _all_relative_files(workspace)
    proc = _run_cli(workspace, args)
    assert proc.returncode == 0, proc.stderr
    if args[1] == "heat":
        assert json.loads(proc.stdout) == {"ranking": []}
    else:
        assert json.loads(proc.stdout) == []
    assert _all_relative_files(workspace) == before
    assert not (workspace / "p1" / "novel.db").exists()
    assert not (workspace / "platform.db").exists()
    assert not list(workspace.rglob("*.init.lock"))


def test_user_interactions_returns_empty_without_creating_platform_db(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    proc = _run_cli(workspace, ["user", "interactions", "u1"])
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == []
    assert not (workspace / "platform.db").exists()
    assert not list(workspace.rglob("*.init.lock"))

    missing_ws = tmp_path / "missing"
    proc2 = _run_cli(missing_ws, ["user", "interactions", "u1"])
    assert proc2.returncode == 0, proc2.stderr
    assert json.loads(proc2.stdout) == []
    assert not missing_ws.exists()


# ── P1-12: argparse parsing, exit codes, poll create, interactive errors ──


def test_argparse_supports_equals_and_force_before_pid(tmp_path):
    workspace = tmp_path / "ws"
    _write_manifest(workspace / "p1", "p1", status="init")
    proc1 = _run_cli(
        workspace,
        ["confirm", "p1", "--window=02:00-06:00", "--max-chapters=3"],
    )
    assert proc1.returncode == 0, proc1.stderr
    manifest = json.loads((workspace / "p1" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schedule"]["preferred_time_window"] == "02:00-06:00"
    assert manifest["schedule"]["max_chapters_per_day"] == 3

    ws2 = tmp_path / "ws2"
    _write_manifest(ws2 / "p0", "p0", status="serializing", preferred_time_window="02:00-06:00")
    _write_manifest(ws2 / "p1", "p1", status="init")
    proc2 = _run_cli(ws2, ["confirm", "--force", "p1", "--window", "02:00-06:00"])
    assert proc2.returncode == 0, proc2.stderr
    assert json.loads((ws2 / "p1" / "manifest.json").read_text(encoding="utf-8"))["status"] == "serializing"

    ws3 = tmp_path / "ws3"
    _write_manifest(ws3 / "p1", "p1", status="init")
    proc3 = _run_cli(ws3, ["delete", "--force", "p1"])
    assert proc3.returncode == 0, proc3.stderr
    assert not (ws3 / "p1").exists()


def test_serve_accepts_equals_port_and_reload_flag(tmp_path, monkeypatch):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    captured: list[dict] = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **kw: captured.append(kw))
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.setattr(sys, "argv", ["ai-novel", "serve", "--port=9000", "--reload"])
    cli_main()
    assert captured[0]["port"] == 9000
    assert captured[0]["reload"] is True


@pytest.mark.parametrize(
    "args",
    [
        ["foo"],
        ["run", "p1"],
        ["user", "badsub"],
        ["interact", "badsub"],
        ["interact", "poll"],
        ["confirm", "p1", "--win", "02:00-06:00"],
        ["status", "--bogus"],
        ["confirm", "p1", "--max-chapters", "notint"],
    ],
)
def test_unknown_commands_flags_and_missing_args_fail_on_stderr(tmp_path, args):
    workspace = tmp_path / "ws"
    _write_manifest(workspace / "p1", "p1", status="init")
    proc = _run_cli(workspace, args)
    assert proc.returncode != 0, (args, proc.stdout, proc.stderr)
    assert proc.stderr.strip(), (args, proc.stdout, proc.stderr)
    assert "Traceback" not in proc.stderr


def test_poll_create_without_psycho_matrix_exits_nonzero_without_success_message(tmp_path):
    workspace = tmp_path / "ws"
    _write_manifest(workspace / "p1", "p1", status="serializing")
    proc = _run_cli(workspace, ["interact", "poll", "create", "p1"])
    assert proc.returncode == 1
    assert "Character poll created" not in proc.stdout
    assert proc.stderr.strip()
    polls = _run_cli(workspace, ["interact", "polls", "p1"])
    assert polls.returncode == 0
    assert json.loads(polls.stdout) == []


def test_poll_create_with_no_named_characters_exits_nonzero(tmp_path):
    workspace = tmp_path / "ws"
    _write_manifest(workspace / "p1", "p1", status="serializing")
    _write_psycho(workspace / "p1", None)
    proc = _run_cli(workspace, ["interact", "poll", "create", "p1"])
    assert proc.returncode == 1
    assert "Character poll created" not in proc.stdout
    assert proc.stderr.strip()


def test_interactive_invalid_selection_exits_one(tmp_path):
    workspace = tmp_path / "ws"
    _write_manifest(workspace / "p1", "p1", status="init")
    proc = _run_cli(workspace, ["confirm"], stdin_text="not-a-number\n")
    assert proc.returncode == 1
    assert proc.stderr.strip()
    assert "Traceback" not in proc.stderr

    proc2 = _run_cli(workspace, ["confirm"], stdin_text="99\n")
    assert proc2.returncode == 1
    assert proc2.stderr.strip()
    assert json.loads((workspace / "p1" / "manifest.json").read_text(encoding="utf-8"))["status"] == "init"


def test_config_interactive_non_integer_chapter_count_exits_one_without_change(tmp_path):
    workspace = tmp_path / "ws"
    _write_manifest(workspace / "p1", "p1", status="serializing", title="Before")
    proc = _run_cli(workspace, ["config", "p1"], stdin_text="\nabc\nNew Title\n")
    assert proc.returncode == 1
    assert proc.stderr.strip()
    manifest = json.loads((workspace / "p1" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["title"] == "Before"


def test_numeric_project_id_1984_is_selectable_by_all_subcommands(tmp_path):
    workspace = tmp_path / "ws"
    _write_manifest(workspace / "aaa", "aaa", status="init", title="AAA")
    _write_manifest(workspace / "1984", "1984", status="init", title="Old Title")

    # confirm
    proc = _run_cli(workspace, ["confirm", "1984"])
    assert proc.returncode == 0, proc.stderr
    assert json.loads((workspace / "1984" / "manifest.json").read_text(encoding="utf-8"))["status"] == "serializing"

    # config
    proc = _run_cli(workspace, ["config", "1984", "--title", "New Title"])
    assert proc.returncode == 0, proc.stderr
    assert json.loads((workspace / "1984" / "manifest.json").read_text(encoding="utf-8"))["title"] == "New Title"

    # continue (daily cap already reached so it selects the project without generating)
    queue = QueueRepository(workspace / "1984" / "novel.db")
    queue.upsert("1984", datetime.now(timezone.utc))
    sched = TimeSlottedScheduler(workspace)
    day = sched.local_day()
    import sqlite3

    conn = sqlite3.connect(workspace / "1984" / "novel.db")
    conn.execute(
        "UPDATE publishing_queue SET chapters_today = 1, today_date = ? WHERE project_id = ?",
        (day, "1984"),
    )
    conn.commit()
    conn.close()
    proc = _run_cli(workspace, ["continue", "1984"])
    assert proc.returncode == 0, proc.stderr
    assert "Invalid index" not in (proc.stdout + proc.stderr)
    assert "1984" in proc.stdout

    # maintain
    proc = _run_cli(workspace, ["maintain", "1984"])
    assert proc.returncode == 0, proc.stderr
    assert "Running maintenance for: 1984" in proc.stdout

    # interact poll create
    _write_psycho(workspace / "1984")
    proc = _run_cli(workspace, ["interact", "poll", "create", "1984"])
    assert proc.returncode == 0, proc.stderr
    assert "Character poll created for: 1984" in proc.stdout


# ── P1-13: wizard robustness + Ctrl+C/EOF/[q]/[s] handling ──


def test_wizard_suggest_filters_non_strings_and_falls_back_completely(tmp_path):
    llm = lambda _prompt: json.dumps(
        {"options": [{"label": "悬疑"}, "", 123, "科幻", "自行输入", "科幻"]},
        ensure_ascii=False,
    )
    wiz = InitWizard(llm)
    wiz.profile.story_seed = "测试故事"
    assert wiz._suggest("genre", "一级类型", ["悬疑推理", "自行输入"]) == ["科幻", "自行输入"]

    wiz2 = InitWizard(lambda _prompt: json.dumps({"options": [{"label": "悬疑"}, ""]}))
    wiz2.profile.story_seed = "测试故事"
    assert wiz2._suggest("genre", "一级类型", ["悬疑推理", "科幻", "自行输入"]) == [
        "悬疑推理", "科幻", "自行输入",
    ]

    wiz3 = InitWizard(lambda _prompt: json.dumps({"options": []}))
    wiz3.profile.story_seed = "测试故事"
    assert wiz3._suggest("genre", "一级类型", ["悬疑推理", "科幻", "自行输入"]) == [
        "悬疑推理", "科幻", "自行输入",
    ]

    # Stage 2 must not crash on non-string options from the LLM.
    wiz4 = InitWizard(lambda _prompt: json.dumps({"options": [{"label": "悬疑"}]}, ensure_ascii=False))
    wiz4.profile.story_seed = "测试故事"
    inputs = iter(["1", "s", "s", "s", "s"])
    with patch("builtins.input", side_effect=lambda _prompt="": next(inputs)):
        wiz4._stage_2_genre()
    assert wiz4.profile.genre == "悬疑推理"


def test_init_wizard_without_api_key_fails_before_stage_1(tmp_path):
    workspace = tmp_path / "ws"
    proc = _run_cli(workspace, ["init"], stdin_text="should never be consumed\n")
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "DEEPSEEK_API_KEY" in proc.stderr
    assert "Stage 1" not in proc.stdout
    assert not workspace.exists()


def test_derive_character_roles_falls_back_instead_of_dropping_input():
    class BrokenLLM:
        def invoke(self, _prompt: str) -> str:
            raise RuntimeError("temporary outage")

        __call__ = invoke

    wiz = InitWizard(BrokenLLM())
    wiz.profile.story_seed = "独立记者顾深"
    wiz.profile.protagonist_concept = "追查失踪案的记者"
    wiz._derive_character_roles()
    assert wiz.profile.story_seed == "独立记者顾深"
    assert wiz.profile.protagonist_concept == "追查失踪案的记者"
    assert wiz.profile.character_suggestions
    assert all(isinstance(s, dict) and s.get("type") for s in wiz.profile.character_suggestions)


def test_main_catches_eof_and_keyboard_interrupt_without_traceback(tmp_path, monkeypatch, capsys):
    from ai_novel import cli

    workspace = tmp_path / "ws"
    _write_manifest(workspace / "p1", "p1", status="serializing")
    monkeypatch.setenv("AI_NOVEL_WORKSPACE", str(workspace))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("AI_NOVEL_FAKE_LLM", raising=False)

    # EOF while stdin is closed (/dev/null equivalent)
    proc = _run_cli(workspace, ["config", "p1"], stdin_text="")
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "Error" in proc.stderr

    # echo "" | ai-novel config 1: blank window line, then EOF on max chapters
    proc2 = _run_cli(workspace, ["config", "1"], stdin_text="\n")
    assert proc2.returncode == 1
    assert "Traceback" not in proc2.stderr
    assert "Error" in proc2.stderr

    # KeyboardInterrupt is reported cleanly with exit code 130.
    monkeypatch.setattr("sys.argv", ["ai-novel", "confirm"])
    with patch("builtins.input", side_effect=KeyboardInterrupt):
        with pytest.raises(SystemExit) as exc:
            cli.main()
    assert exc.value.code == 130
    captured = capsys.readouterr()
    assert "Traceback" not in (captured.out + captured.err)
    assert captured.err.strip()


def test_wizard_q_and_s_control_flow(tmp_path):
    wiz = InitWizard(lambda _p: "{}")
    with patch("builtins.input", side_effect=lambda _p="": "q"):
        assert wiz._multiline_input("→ ") is None
    assert wiz._quit_requested
    with patch("builtins.input", side_effect=lambda _p="": "q"):
        wiz2 = InitWizard(lambda _p: "{}")
        with pytest.raises(SystemExit):
            wiz2._stage_1_story_seed()
        assert wiz2.profile.story_seed == ""

    wiz3 = InitWizard(lambda _p: "{}")
    with patch("builtins.input", side_effect=lambda _p="": "q"):
        assert wiz3._prompt_free_input("主角概念") is None
    with patch("builtins.input", side_effect=lambda _p="": "s"):
        assert wiz3._prompt_free_input("主角概念") is None
    with patch("builtins.input", side_effect=lambda _p="": "q"):
        assert wiz3._prompt_number("卷数", "", 1, 10, 3) is None
    with patch("builtins.input", side_effect=lambda _p="": "s"):
        assert wiz3._prompt_number("卷数", "", 1, 10, 3) is None

    # Full wizard run with q at Stage 1 exits instead of saving "q" as story_seed.
    wiz4 = InitWizard(lambda _p: "{}")
    inputs = iter(["q"])
    with patch("builtins.input", side_effect=lambda _p="": next(inputs)):
        with pytest.raises(SystemExit):
            wiz4.run()
    assert wiz4.profile.story_seed == ""


# ── S6-7: smoke script Chinese PROJECT_ID URL encoding + JSON escaping ──


def _extract_smoke_variables(script: Path) -> list[str]:
    return [line.strip() for line in script.read_text(encoding="utf-8").splitlines()]


def test_smoke_script_syntax_and_uses_quote_and_json_dumps():
    smoke = REPO_ROOT / "scripts" / "run_local_prod_smoke.sh"
    assert subprocess.run(["bash", "-n", str(smoke)], check=False).returncode == 0
    text = smoke.read_text(encoding="utf-8")
    assert 'PROFILE="$BASE_URL/api/novels/$PROJECT_ID/profile"' not in text
    assert "urllib.parse.quote" in text
    assert "json.dumps" in text
    assert "$PROJECT_ID" in text


def test_h11_rejects_raw_chinese_project_id_but_accepts_percent_encoded():
    project_id = '独立记者顾深 "A/B"'
    encoded = urllib.parse.quote(project_id, safe="")
    assert encoded != project_id
    assert "/" not in encoded

    raw_request = f"GET /api/novels/{project_id}/profile HTTP/1.1\r\nHost: 127.0.0.1:8001\r\n\r\n".encode("utf-8")
    raw_conn = h11.Connection(h11.SERVER)
    raw_conn.receive_data(raw_request)
    with pytest.raises(h11.RemoteProtocolError):
        raw_conn.next_event()

    ok_request = f"GET /api/novels/{encoded}/profile HTTP/1.1\r\nHost: 127.0.0.1:8001\r\n\r\n".encode("utf-8")
    ok_conn = h11.Connection(h11.SERVER)
    ok_conn.receive_data(ok_request)
    event = ok_conn.next_event()
    assert isinstance(event, h11.Request)
    assert event.target.decode("ascii") == f"/api/novels/{encoded}/profile"


def test_smoke_script_executes_with_chinese_project_id_using_real_curl_arguments(tmp_path):
    smoke = REPO_ROOT / "scripts" / "run_local_prod_smoke.sh"
    project_id = '独立记者顾深 "A/B"'
    capture = tmp_path / "curl_calls.jsonl"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_curl = bin_dir / "curl"
    fake_curl.write_text(
        """#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
with open(os.environ["CAPTURE_FILE"], "a", encoding="utf-8") as fh:
    fh.write(json.dumps(args, ensure_ascii=False) + "\\n")
if any(a.startswith("http") and a.endswith("/api/users") for a in args) and "-X" in args:
    print(json.dumps({"data": {"user_id": "user_1", "api_token": "token_1"}}))
else:
    print(json.dumps({"code": 0}))
""",
        encoding="utf-8",
    )
    fake_curl.chmod(fake_curl.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    env = os.environ.copy()
    env["PATH"] = f"{bin_dir}:{env['PATH']}"
    env["CAPTURE_FILE"] = str(capture)
    env["BASE_URL"] = "http://127.0.0.1:8001"
    env["PROJECT_ID"] = project_id
    proc = subprocess.run(
        ["bash", str(smoke)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    calls = [json.loads(line) for line in capture.read_text(encoding="utf-8").splitlines() if line.strip()]
    encoded = urllib.parse.quote(project_id, safe="")
    urls = [arg for call in calls for arg in call if arg.startswith("http")]
    assert any(f"/api/novels/{encoded}/profile" in url for url in urls)
    assert all(project_id not in url for url in urls)
    assert all(f"/api/novels/{project_id}" not in url for url in urls)

    bodies = []
    for call in calls:
        if "-d" in call:
            bodies.append(json.loads(call[call.index("-d") + 1]))
    progress_bodies = [b for b in bodies if isinstance(b, dict) and "project_id" in b]
    assert progress_bodies and progress_bodies[0]["project_id"] == project_id
