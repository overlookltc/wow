"""Stage 5 regressions (PG-backed): lazy CLI, argparse parsing, wizard robustness, smoke script."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import urllib.parse
from pathlib import Path
from unittest.mock import patch

import h11
import pytest

from ai_novel.cli import main as cli_main
from ai_novel.cli_wizard import InitWizard
from ai_novel.db.project_repo import ProjectRepository
from ai_novel.db.queue_repo import QueueRepository
from ai_novel.memory.l2_store import L2Store
from ai_novel.models import AMSDocument
from ai_novel.orchestrator.scheduler import TimeSlottedScheduler
from tests._pg_helpers import create_project

REPO_ROOT = Path(__file__).resolve().parents[1]
VENV_CLI = REPO_ROOT / ".venv" / "bin" / "ai-novel"


def _cli_env(pg_url: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["DATABASE_URL"] = pg_url
    env["DEEPSEEK_API_KEY"] = ""
    env.pop("AI_NOVEL_FAKE_LLM", None)
    env.pop("DEEPSEEK_MODEL", None)
    if extra:
        env.update(extra)
    return env


def _run_cli(pg_url: str, args: list[str], *, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(VENV_CLI), *args],
        cwd=str(REPO_ROOT),
        env=_cli_env(pg_url),
        input=stdin_text,
        capture_output=True,
        text=True,
        timeout=60,
    )


def _seed_psycho(project_id: str, protagonist_name: str | None = "林舟") -> None:
    payload = {"protagonist": {"name": protagonist_name, "role": "主角"} if protagonist_name else {}, "supporting": []}
    L2Store(project_id).write(AMSDocument(
        agent_id="character-psychologist",
        module_name="Psycho_Matrix",
        module_type="L2_GLOBAL_STATE",
        updated_by="init",
        payload=payload,
    ))


def test_non_llm_commands_do_not_fail_on_missing_llm_key(pg_pool, pg_test_url):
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
        proc = _run_cli(pg_test_url, args)
        assert "LLMNotConfiguredError" not in (proc.stdout + proc.stderr), args
        assert "Traceback" not in (proc.stdout + proc.stderr), args


def test_serve_does_not_require_llm(monkeypatch):
    captured: list[dict] = []
    monkeypatch.setattr("uvicorn.run", lambda *_a, **kwargs: captured.append(kwargs))
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("AI_NOVEL_FAKE_LLM", raising=False)
    monkeypatch.setattr(sys, "argv", ["ai-novel", "serve"])
    cli_main()
    assert captured and captured[0]["port"] == 8001
    assert captured[0]["host"] == "127.0.0.1"


@pytest.mark.parametrize(
    "args",
    [
        ["interact", "choices", "p1"],
        ["interact", "polls", "p1"],
        ["interact", "heat", "p1"],
    ],
)
def test_interact_readonly_commands_return_empty(pg_pool, pg_test_url, args):
    create_project("p1", status="serializing")
    proc = _run_cli(pg_test_url, args)
    assert proc.returncode == 0, proc.stderr
    if args[1] == "heat":
        assert json.loads(proc.stdout) == {"ranking": []}
    else:
        assert json.loads(proc.stdout) == []


def test_user_interactions_returns_empty_for_unknown_user(pg_pool, pg_test_url):
    proc = _run_cli(pg_test_url, ["user", "interactions", "u1"])
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout) == []


def test_argparse_supports_equals_and_force_before_pid(pg_pool, pg_test_url):
    create_project("p1", status="init")
    proc1 = _run_cli(pg_test_url, ["confirm", "p1", "--window=02:00-06:00", "--max-chapters=3"])
    assert proc1.returncode == 0, proc1.stderr
    m = ProjectRepository().get("p1")
    assert m.schedule["preferred_time_window"] == "02:00-06:00"
    assert m.schedule["max_chapters_per_day"] == 3

    create_project("p2", status="init")
    proc2 = _run_cli(pg_test_url, ["confirm", "--force", "p2", "--window", "02:00-06:00"])
    assert proc2.returncode == 0, proc2.stderr
    assert ProjectRepository().get("p2").status == "serializing"

    proc3 = _run_cli(pg_test_url, ["delete", "--force", "p1"])
    assert proc3.returncode == 0, proc3.stderr
    assert ProjectRepository().get("p1") is None


def test_serve_accepts_equals_port_and_reload_flag(monkeypatch):
    captured: list[dict] = []
    monkeypatch.setattr("uvicorn.run", lambda *_a, **kw: captured.append(kw))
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
def test_unknown_commands_flags_and_missing_args_fail_on_stderr(pg_pool, pg_test_url, args):
    create_project("p1", status="init")
    proc = _run_cli(pg_test_url, args)
    assert proc.returncode != 0, (args, proc.stdout, proc.stderr)
    assert proc.stderr.strip(), (args, proc.stdout, proc.stderr)
    assert "Traceback" not in proc.stderr


def test_poll_create_without_psycho_matrix_exits_nonzero(pg_pool, pg_test_url):
    create_project("p1", status="serializing")
    proc = _run_cli(pg_test_url, ["interact", "poll", "create", "p1"])
    assert proc.returncode == 1
    assert "Character poll created" not in proc.stdout
    assert proc.stderr.strip()


def test_poll_create_with_no_named_characters_exits_nonzero(pg_pool, pg_test_url):
    create_project("p1", status="serializing")
    _seed_psycho("p1", None)
    proc = _run_cli(pg_test_url, ["interact", "poll", "create", "p1"])
    assert proc.returncode == 1
    assert "Character poll created" not in proc.stdout
    assert proc.stderr.strip()


def test_interactive_invalid_selection_exits_one(pg_pool, pg_test_url):
    create_project("p1", status="init")
    proc = _run_cli(pg_test_url, ["confirm"], stdin_text="not-a-number\n")
    assert proc.returncode == 1
    assert proc.stderr.strip()
    assert "Traceback" not in proc.stderr

    proc2 = _run_cli(pg_test_url, ["confirm"], stdin_text="99\n")
    assert proc2.returncode == 1
    assert ProjectRepository().get("p1").status == "init"


def test_config_interactive_non_integer_chapter_count_exits_one_without_change(pg_pool, pg_test_url):
    create_project("p1", status="serializing", title="Before")
    proc = _run_cli(pg_test_url, ["config", "p1"], stdin_text="\nabc\nNew Title\n")
    assert proc.returncode == 1
    assert proc.stderr.strip()
    assert ProjectRepository().get("p1").title == "Before"


def test_numeric_project_id_1984_is_selectable_by_all_subcommands(pg_pool, pg_test_url):
    create_project("aaa", status="init", title="AAA")
    create_project("1984", status="init", title="Old Title")

    assert _run_cli(pg_test_url, ["confirm", "1984"]).returncode == 0
    assert ProjectRepository().get("1984").status == "serializing"

    assert _run_cli(pg_test_url, ["config", "1984", "--title", "New Title"]).returncode == 0
    assert ProjectRepository().get("1984").title == "New Title"

    day = TimeSlottedScheduler().local_day()
    with pg_pool.transaction() as conn:
        conn.execute(
            "UPDATE publishing_queue SET chapters_today = 1, today_date = %s WHERE project_id = '1984'",
            (day,),
        )
    proc = _run_cli(pg_test_url, ["continue", "1984"])
    assert proc.returncode == 0, proc.stderr
    assert "Invalid index" not in (proc.stdout + proc.stderr)

    proc = _run_cli(pg_test_url, ["maintain", "1984"])
    assert proc.returncode == 0, proc.stderr
    assert "Running maintenance for: 1984" in proc.stdout

    _seed_psycho("1984")
    proc = _run_cli(pg_test_url, ["interact", "poll", "create", "1984"])
    assert proc.returncode == 0, proc.stderr
    assert "Character poll created for: 1984" in proc.stdout


def test_wizard_suggest_filters_non_strings_and_falls_back_completely():
    llm = lambda _prompt: json.dumps(
        {"options": [{"label": "悬疑"}, "", 123, "科幻", "Type my own", "科幻"]},
        ensure_ascii=False,
    )
    wiz = InitWizard(llm)
    wiz.profile.story_seed = "测试故事"
    assert wiz._suggest("genre", "一级类型", ["悬疑推理", "Type my own"]) == ["科幻", "Type my own"]

    wiz2 = InitWizard(lambda _prompt: json.dumps({"options": [{"label": "悬疑"}, ""]}))
    wiz2.profile.story_seed = "测试故事"
    assert wiz2._suggest("genre", "一级类型", ["悬疑推理", "科幻", "Type my own"]) == [
        "悬疑推理", "科幻", "Type my own",
    ]

    wiz3 = InitWizard(lambda _prompt: json.dumps({"options": []}))
    wiz3.profile.story_seed = "测试故事"
    assert wiz3._suggest("genre", "一级类型", ["悬疑推理", "科幻", "Type my own"]) == [
        "悬疑推理", "科幻", "Type my own",
    ]

    wiz4 = InitWizard(lambda _prompt: json.dumps({"options": [{"label": "悬疑"}]}, ensure_ascii=False))
    wiz4.profile.story_seed = "测试故事"
    inputs = iter(["1", "s", "s", "s", "s"])
    with patch("builtins.input", side_effect=lambda _prompt="": next(inputs)):
        wiz4._stage_2_genre()
    assert wiz4.profile.genre == "Mystery"


def test_init_wizard_without_api_key_fails_before_stage_1(pg_pool, pg_test_url):
    proc = _run_cli(pg_test_url, ["init"], stdin_text="should never be consumed\n")
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "DEEPSEEK_API_KEY" in proc.stderr
    assert "Stage 1" not in proc.stdout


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


def test_main_catches_eof_and_keyboard_interrupt_without_traceback(pg_pool, pg_test_url, monkeypatch, capsys):
    create_project("p1", status="serializing")
    proc = _run_cli(pg_test_url, ["config", "p1"], stdin_text="")
    assert proc.returncode == 1
    assert "Traceback" not in proc.stderr
    assert "Error" in proc.stderr

    proc2 = _run_cli(pg_test_url, ["config", "1"], stdin_text="\n")
    assert proc2.returncode == 1
    assert "Traceback" not in proc2.stderr
    assert "Error" in proc2.stderr

    monkeypatch.setattr("sys.argv", ["ai-novel", "confirm"])
    with patch("builtins.input", side_effect=KeyboardInterrupt):
        with pytest.raises(SystemExit) as exc:
            cli_main()
    assert exc.value.code == 130
    captured = capsys.readouterr()
    assert "Traceback" not in (captured.out + captured.err)
    assert captured.err.strip()


def test_wizard_q_and_s_control_flow():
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

    wiz4 = InitWizard(lambda _p: "{}")
    inputs = iter(["q"])
    with patch("builtins.input", side_effect=lambda _p="": next(inputs)):
        with pytest.raises(SystemExit):
            wiz4.run()
    assert wiz4.profile.story_seed == ""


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
