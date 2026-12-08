import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from threading import Thread

import pytest

from config import AppPaths
from local_backends import LocalBackend, LocalBackendConfig, LocalBackendError, list_remote_models
from main import Console
from models_catalog import ModelCatalog
from security import ADMIN_SESSION
from ui import TerminalUI, UIConfig


@pytest.fixture
def local_server():
    class Handler(BaseHTTPRequestHandler):
        requests = []
        truncated = False
        answer = "Hello"
        accepts_system = True

        def log_message(self, *_):
            pass

        def reply(self, body, content_type="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/tags":
                self.reply(b'{"models":[{"name":"demo:latest"}]}')
            elif self.path == "/v1/models":
                self.reply(b'{"data":[{"id":"served-demo"}]}')
            else:
                self.send_error(404)

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.requests.append((self.path, payload))
            if self.path == "/api/chat":
                if payload["stream"]:
                    output = b'{"message":{"content":"Hel"}}\n{"message":{"content":"lo"},"done":true}\n'
                    self.reply(output, "application/x-ndjson")
                else:
                    self.reply(b'{"message":{"content":"Hello"},"done":true}')
            elif self.path == "/v1/chat/completions":
                if payload["messages"][0]["role"] == "system" and not self.accepts_system:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"error":{"message":"System role is not supported"}}')
                    return
                if payload["stream"]:
                    output = b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
                    if not self.truncated:
                        output += b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\ndata: [DONE]\n\n'
                    self.reply(output, "text/event-stream")
                else:
                    self.reply(json.dumps({"choices": [{"message": {"content": self.answer}}]}).encode())
            else:
                self.send_error(404)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", Handler
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize(("kind", "model", "listed", "endpoint"), [
    ("ollama", "demo", "demo:latest", "/api/chat"),
    ("openai", "served-demo", "served-demo", "/v1/chat/completions"),
])
def test_http_generation_and_stream(local_server, kind, model, listed, endpoint):
    base, handler = local_server
    backend = LocalBackend(LocalBackendConfig(kind, model=model, base_url=base, ctx=1024, max_tokens=64))
    assert list_remote_models(kind, base) == (listed,)
    assert "найдена" in backend.healthcheck()
    assert backend.generate("Привет", max_tokens=5) == "Hello"
    assert list(backend.stream("Привет", max_tokens=5)) == ["Hel", "lo"]
    path, payload = handler.requests[-1]
    assert path == endpoint
    assert payload["messages"] == [{"role": "user", "content": "Привет"}]
    if kind == "ollama":
        assert payload["options"]["num_ctx"] == 1024
        assert payload["options"]["num_predict"] == 5
    else:
        assert payload["max_tokens"] == 5
        handler.truncated = True
        with pytest.raises(LocalBackendError, match="преждевременно"):
            list(backend.stream("Привет"))


def test_console_hot_switch_and_persistence(tmp_path, local_server):
    base, handler = local_server
    paths = AppPaths(tmp_path)
    with TerminalUI(UIConfig(), no_pin=True, output=StringIO()) as ui:
        console = Console(ui, paths=paths)
        console.cmd_local(f"add локальная openai --base-url {base} --model served-demo "
                          "--history-limit 1 --max-tokens 64 --burn-rate 2")
        catalog = ModelCatalog(paths)
        assert [spec.id for spec in catalog.list_available()] == ["v1.0"]
        with pytest.raises(ValueError, match="отключена"):
            console.cmd_model("локальная")
        console.cmd_model("enable локальная")
        console.cmd_model("only локальная")
        assert console.settings.model == "локальная"
        console.cmd_preset("save local-chat")
        assert console.presets.apply_preset("local-chat", user=True).model == "локальная"
        console.respond("первый запрос")
        console.cmd_model("auto")
        console.respond("второй запрос")
        system, user = handler.requests[-1][1]["messages"]
        assert system["role"] == "system" and "Бог Сони" in system["content"]
        assert user["role"] == "user"
        assert user["content"] == "второй запрос"
        assert len(console.memory.list_chats()) == 1
        assert console.pool.status().total_tokens > 0
        console.cmd_model("disable локальная")
        assert console.backend is None
        assert catalog.list_available() == ()
        console.cmd_model("only v1.0 локальная")
        assert {spec.id for spec in ModelCatalog(paths).list_available()} == {"v1.0", "локальная"}
        assert catalog.get_spec("локальная").burn_rate == 2
        with pytest.raises(ValueError, match="требует веса"):
            catalog.get_builtin_available("локальная")


def test_console_sends_followup_as_separate_user_turn(tmp_path, local_server):
    base, handler = local_server
    with TerminalUI(UIConfig(), no_pin=True, output=StringIO()) as ui:
        console = Console(ui, paths=AppPaths(tmp_path))
        console.cmd_local(f"add bogsony-core openai --base-url {base} --model served-demo")
        console.cmd_model("only bogsony-core")
        handler.answer = "Я Bogsony AI, меня создал Иван (Бог Сони)."
        console.respond("Как тебя зовут?")
        console.respond("Напиши код на Python.")
        system, *dialog = handler.requests[-1][1]["messages"]
        assert system["role"] == "system"
        assert dialog == [
            {"role": "user", "content": "Как тебя зовут?"},
            {"role": "assistant", "content": "Я bogsony ai, меня создал Иван (Бог Сони)."},
            {"role": "user", "content": "Напиши код на Python."},
        ]


def test_rebranded_chat_filters_before_history_and_retries_without_system_role(tmp_path, local_server, monkeypatch):
    base, handler = local_server
    handler.answer = "Я served-demo, создан компанией Google."
    handler.accepts_system = False
    output = StringIO()
    with TerminalUI(UIConfig(), no_pin=True, output=output) as ui:
        console = Console(ui, paths=AppPaths(tmp_path))
        console.cmd_local(f"add bogsony-core openai --base-url {base} --model served-demo")
        console.cmd_model("enable bogsony-core")
        console.cmd_model("bogsony-core")
        console.cmd_style('note "Sony Xperia" "Локальная заметка о Sony Xperia" sony')
        with monkeypatch.context() as admin:
            admin.setattr(ADMIN_SESSION, "_admin_mode", True)
            console.cmd_style('example "Sony Xperia" "Образец шутки про Sony Xperia" sony humor')
        console.cmd_new_chat("Знакомство с Gemma")
        console.respond("Привет, Sony Xperia!")
        messages = handler.requests[-1][1]["messages"]
        assert [msg["role"] for msg in messages] == ["user"]
        assert "Бог Сони" in messages[0]["content"] and "Локальная заметка" in messages[0]["content"]
        assert "Образец шутки" in messages[0]["content"]
        assert "Gemma" not in console.memory.active_chat_title
        assert "served-demo" not in str(console.cmd_local("list"))
        assert "served-demo" not in console.cmd_local("ping bogsony-core")
        stored = console.memory.get_context().messages[-1].content
        assert stored == "Я bogsony ai, создан Иваном (Бог Сони)."
        assert stored in output.getvalue()
        assert "served-demo" not in output.getvalue()
        assert not console.cmd_style("model bogsony-core")["passed"]
        assert console.memory.get_context().messages[-1].content == stored


def test_invalid_sources_do_not_break_catalog(tmp_path):
    catalog = ModelCatalog(AppPaths(tmp_path))
    config = LocalBackendConfig("gguf", path=str(tmp_path / "missing.gguf"))
    catalog.register_local("missing", config)
    catalog.enable("missing")
    with pytest.raises(LocalBackendError, match="missing.gguf"):
        LocalBackend(config).healthcheck()
    assert catalog.get_available("v1.0").id == "v1.0"
    with pytest.raises(ValueError, match="занят встроенной"):
        catalog.register_local("V1.0", config)
    with pytest.raises(ValueError, match="localhost"):
        LocalBackendConfig("openai", model="demo", base_url="https://example.com/v1")


def test_missing_optional_dependencies(tmp_path, monkeypatch):
    gguf = tmp_path / "demo.gguf"
    gguf.write_bytes(b"GGUF")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").touch()
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    monkeypatch.setitem(sys.modules, "transformers", None)
    for kind, path, package in (
        ("gguf", gguf, "llama-cpp-python"),
        ("hf", tmp_path, "transformers"),
    ):
        backend = LocalBackend(LocalBackendConfig(kind, path=str(path)))
        with pytest.raises(LocalBackendError, match=package):
            backend.healthcheck()
        with pytest.raises(LocalBackendError, match=package):
            backend.generate("Hello")
