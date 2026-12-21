"""The LLM service, model, and output limit come from the environment."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ai_novel import cli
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
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", seen, reply
    finally:
        server.shutdown()
        server.server_close()


def test_requests_go_to_the_configured_service_with_an_output_limit(monkeypatch, llm_server):
    url, seen, _ = llm_server
    monkeypatch.setenv("DEEPSEEK_API_KEY", "any-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", url)
    monkeypatch.setenv("DEEPSEEK_MODEL", "other-model")
    assert cli._build_llm().invoke("hi") == "done"
    [(path, body)] = seen
    assert path == "/v1/chat/completions"
    assert (body["model"], body["max_tokens"]) == ("other-model", 16000)
    assert "max_completion_tokens" not in body


def test_truncated_output_is_an_error(monkeypatch, llm_server):
    url, _, reply = llm_server
    reply.update(finish_reason="length", content="half a chap")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "any-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", url)
    monkeypatch.setenv("DEEPSEEK_MODEL", "other-model")
    with pytest.raises(cli.LLMOutputTruncatedError, match="max_tokens=16000"):
        cli._build_llm().invoke("hi")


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
    original = f"{line}\nCUSTOM=1\nDATABASE_URL=postgresql://u:p@db/novel\n"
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
