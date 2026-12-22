"""The LLM service, model, and output limit come from the environment."""
from __future__ import annotations

import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from ai_novel import cli
from ai_novel.db.pg_pool import parse_database_name
from tests.test_pg_final_review_p3_fixes import _run_setup, _sourced


# ── LLM service ───────────────────────────────────────────────────────

@pytest.fixture
def llm_server():
    """A local OpenAI-compatible endpoint that records requests."""
    seen: list[tuple[str, dict]] = []
    reply = {"finish_reason": "stop", "content": "done"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = json.dumps({
                "id": "1", "object": "chat.completion", "created": 1, "model": "m",
                "choices": [{"index": 0, "finish_reason": reply["finish_reason"],
                             "message": {"role": "assistant", "content": reply["content"]}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }).encode()
            blank = b"\n" * 20 if reply.get("keep_alive") else b""
            self.send_response(reply.get("status", 200))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body) + len(blank)))
            self.end_headers()
            try:
                for _ in blank:
                    self.wfile.write(b"\n")
                    self.wfile.flush()
                    time.sleep(reply["delay"] / len(blank))
                self.wfile.write(body)
            except OSError:
                pass  # the client stopped waiting

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", seen, reply
    finally:
        server.shutdown()
        server.server_close()


def _use_service(monkeypatch, url: str) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "any-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", url)
    monkeypatch.setenv("DEEPSEEK_MODEL", "other-model")


def test_requests_go_to_the_configured_service_with_an_output_limit(monkeypatch, llm_server):
    url, seen, _ = llm_server
    monkeypatch.setenv("DEEPSEEK_API_KEY", "any-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", url)
    monkeypatch.setenv("DEEPSEEK_MODEL", "other-model")
    assert cli._build_llm().invoke("hi") == "done"
    [(path, body)] = seen
    assert path == "/v1/chat/completions"
    assert (body["model"], body["max_tokens"]) == ("other-model", 96000)
    assert "max_completion_tokens" not in body


def test_truncated_output_is_an_error(monkeypatch, llm_server):
    url, _, reply = llm_server
    reply.update(finish_reason="length", content="half a chap")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "any-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", url)
    monkeypatch.setenv("DEEPSEEK_MODEL", "other-model")
    with pytest.raises(cli.LLMOutputTruncatedError, match="max_tokens=96000"):
        cli._build_llm().invoke("hi")


@pytest.mark.parametrize("reason", ["insufficient_system_resource", "aborted", "content_filter"])
def test_interrupted_output_is_an_error(monkeypatch, llm_server, reason):
    url, _, reply = llm_server
    reply.update(finish_reason=reason, content="half a chap")
    _use_service(monkeypatch, url)
    with pytest.raises(cli.LLMOutputTruncatedError, match=reason):
        cli._build_llm().invoke("hi")


@pytest.mark.parametrize("reason", [None, "", "eos", "STOP", "end_turn", "stop_sequence"])
def test_every_normal_ending_is_accepted(monkeypatch, llm_server, reason):
    url, _, reply = llm_server
    reply.update(finish_reason=reason)
    _use_service(monkeypatch, url)
    assert cli._build_llm().invoke("hi") == "done"


def test_stalled_service_does_not_hold_the_run_forever(monkeypatch, llm_server):
    url, _, reply = llm_server
    _use_service(monkeypatch, url)
    limits = cli._build_llm().chat.root_client.timeout
    assert tuple(limits)[:2] == (30.0, 1200.0)

    # The server keeps the connection busy, so only a limit on the whole call can end it.
    reply.update(delay=2, keep_alive=True)
    monkeypatch.setattr(cli, "_LLM_TIMEOUT_SECONDS", 0.5)
    started = time.monotonic()
    with pytest.raises(cli.LLMServiceError, match="did not finish within 0.5 s"):
        cli._build_llm().invoke("hi")
    assert time.monotonic() - started < 1.5


def test_service_error_is_reported_without_a_traceback(monkeypatch, llm_server, capsys):
    url, _, reply = llm_server
    _use_service(monkeypatch, url)
    reply.update(status=400)
    with pytest.raises(cli.LLMServiceError, match="The LLM service failed") as failure:
        cli._build_llm().invoke("hi")

    def fail() -> None:
        raise failure.value

    monkeypatch.setattr(cli, "_main", fail)
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 1 and "The LLM service failed" in capsys.readouterr().err


def test_output_limit_can_be_lowered(monkeypatch, llm_server):
    url, seen, _ = llm_server
    _use_service(monkeypatch, url)
    monkeypatch.setenv("DEEPSEEK_MAX_TOKENS", " 8000 ")
    cli._build_llm().invoke("hi")
    assert seen[0][1]["max_tokens"] == 8000


@pytest.mark.parametrize("value", ["0", "-5", "999", "1e5", "nan", "many", "10000000"])
def test_unusable_output_limit_is_refused(monkeypatch, value):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "any-key")
    monkeypatch.setenv("DEEPSEEK_MAX_TOKENS", value)
    with pytest.raises(cli.LLMNotConfiguredError, match="DEEPSEEK_MAX_TOKENS"):
        cli._build_llm()


@pytest.mark.parametrize(
    ("base_url", "model", "expected"),
    [
        ("", "", ("https://api.deepseek.com", "deepseek-flash")),
        ("https://api.deepseek.com/v1", "", ("https://api.deepseek.com/v1", "deepseek-flash")),
        (" https://llm.example.com/v1 ", "m", ("https://llm.example.com/v1", "m")),
    ],
    ids=["default", "deepseek_v1", "other_service"],
)
def test_endpoint_defaults(monkeypatch, base_url, model, expected):
    monkeypatch.setenv("DEEPSEEK_BASE_URL", base_url)
    monkeypatch.setenv("DEEPSEEK_MODEL", model)
    assert cli._llm_endpoint() == expected


@pytest.mark.parametrize(
    ("base_url", "message"),
    [
        ("https://llm.example.com/v1", "DEEPSEEK_MODEL is not set"),
        ("llm.example.com/v1", "full URL"),
        ("ftp://llm.example.com", "full URL"),
        ("http://[bad", "full URL"),
    ],
    ids=["model_missing", "no_scheme", "wrong_scheme", "malformed"],
)
def test_unusable_endpoint_is_refused(monkeypatch, base_url, message):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "any-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", base_url)
    with pytest.raises(cli.LLMNotConfiguredError, match=message):
        cli._build_llm()


# ── setup_local_prod_env.sh ───────────────────────────────────────────

def test_setup_script_copies_the_base_url(tmp_path):
    url = "https://llm.example.com/v1?a=1&b=$x"
    (tmp_path / ".env").write_text(f"DEEPSEEK_API_KEY=key-1\nDEEPSEEK_MODEL=m\nDEEPSEEK_BASE_URL={url}\n", encoding="utf-8")
    _run_setup(tmp_path)
    assert _sourced(tmp_path, "DEEPSEEK_BASE_URL") == url
    assert _sourced(tmp_path, "DEEPSEEK_MODEL") == "m"


@pytest.mark.parametrize(("base_url", "model"), [("https://llm.example.com/v1", ""), ("", "deepseek-flash")])
def test_setup_script_defaults_the_model_only_for_deepseek(tmp_path, base_url, model):
    (tmp_path / ".env").write_text(f"DEEPSEEK_API_KEY=key-1\nDEEPSEEK_BASE_URL={base_url}\n", encoding="utf-8")
    output = _run_setup(tmp_path)
    assert _sourced(tmp_path, "DEEPSEEK_MODEL") == model
    assert ("DEEPSEEK_MODEL" in output) is bool(base_url)


@pytest.mark.parametrize("line", ["DEEPSEEK_API_KEY=abc.123", 'DEEPSEEK_API_KEY="abc.123"', "export DEEPSEEK_API_KEY=abc.123"])
def test_setup_script_keeps_a_file_whose_key_has_another_format(tmp_path, line):
    env_file = tmp_path / ".env.prod.local"
    original = f"{line}\nDEEPSEEK_BASE_URL=\nCUSTOM=1\nDATABASE_URL=postgresql://u:p@db/novel\n"
    env_file.write_text(original, encoding="utf-8")
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=sk-dev\n", encoding="utf-8")
    _run_setup(tmp_path)
    assert env_file.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("line", ["DEEPSEEK_API_KEY=", 'DEEPSEEK_API_KEY=""', "DEEPSEEK_API_KEY= # add later"])
def test_setup_script_still_fills_in_a_missing_key(tmp_path, line):
    (tmp_path / ".env.prod.local").write_text(f"{line}\n", encoding="utf-8")
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=sk-dev\n", encoding="utf-8")
    _run_setup(tmp_path)
    assert _sourced(tmp_path, "DEEPSEEK_API_KEY") == "sk-dev"


@pytest.mark.parametrize("model", ["", "DEEPSEEK_MODEL=\n", "DEEPSEEK_MODEL=deepseek-flash\n", "export DEEPSEEK_MODEL='deepseek-flash' # fast\n"])
def test_older_file_does_not_borrow_the_address_of_another_service(tmp_path, model):
    env_file = tmp_path / ".env.prod.local"
    original = f"DEEPSEEK_API_KEY=sk-prod\n{model}DATABASE_URL=postgresql://u:p@db/novel"
    env_file.write_text(original, encoding="utf-8")
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=k\nDEEPSEEK_BASE_URL=https://llm.example.com/v1\n", encoding="utf-8")
    _run_setup(tmp_path)
    added = "" if model else "DEEPSEEK_MODEL=deepseek-flash\n"
    assert env_file.read_text(encoding="utf-8") == original + "\nDEEPSEEK_BASE_URL=''\n" + added
    _run_setup(tmp_path)
    assert env_file.read_text(encoding="utf-8").count("DEEPSEEK_BASE_URL") == 1


@pytest.mark.parametrize("model", ["other-model", "deepseek/deepseek-chat", '"deepseek-ai/DeepSeek-V4" # router'])
def test_file_for_another_service_without_an_address_only_gets_a_warning(tmp_path, model):
    env_file = tmp_path / ".env.prod.local"
    original = f"DEEPSEEK_API_KEY=k\nDEEPSEEK_MODEL={model}\nDATABASE_URL=postgresql://u:p@db/novel\n"
    env_file.write_text(original, encoding="utf-8")
    assert "[WARN]" in _run_setup(tmp_path)
    assert env_file.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("postgresql://u:p@db/novel # local", "postgresql://u:p@db/novel"),
        ("postgresql://u:p@db/novel\t#local  ", "postgresql://u:p@db/novel"),
        ("'postgresql://u:p@db/novel' # local", "postgresql://u:p@db/novel"),
        ('"postgresql://u:p@db/novel#x" # local', "postgresql://u:p@db/novel#x"),
        ("postgresql://u:p#1@db/novel", "postgresql://u:p#1@db/novel"),
        ("# fill in later", "postgresql://ai_novel:ai_novel@127.0.0.1:5432/ai_novel_en"),
    ],
)
def test_comment_after_a_url_is_not_part_of_it(tmp_path, line, expected):
    (tmp_path / ".env").write_text(f"DEEPSEEK_API_KEY=k\nDATABASE_URL={line}\n", encoding="utf-8")
    _run_setup(tmp_path)
    assert _sourced(tmp_path, "DATABASE_URL") == expected


def test_setup_script_copies_the_output_limit(tmp_path):
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=k\nDEEPSEEK_MAX_TOKENS=8000\n", encoding="utf-8")
    _run_setup(tmp_path)
    assert _sourced(tmp_path, "DEEPSEEK_MAX_TOKENS") == "8000"


def test_default_database_is_the_same_everywhere_and_not_the_legacy_one(tmp_path):
    root = Path(__file__).resolve().parents[1]
    example = dict(re.findall(r"^(\w+)=(.*)$", (root / ".env.example").read_text(encoding="utf-8"), re.M))
    _run_setup(tmp_path)
    names = [parse_database_name(example["DATABASE_URL"]), parse_database_name(_sourced(tmp_path, "DATABASE_URL"))]
    for docker_file in ("docker-compose.yml", "docker/initdb/01-init-dbs.sh"):
        names += re.findall(r"POSTGRES_DB:-(\w+)", (root / docker_file).read_text(encoding="utf-8"))
    assert len(names) == 5 and set(names) == {"ai_novel_en"}
    assert parse_database_name(example["TEST_DATABASE_URL"]) == "ai_novel_test"
