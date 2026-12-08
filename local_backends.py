"""Подключение локальных текстовых моделей и хранение их конфигурации."""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from config import PATHS, AppPaths, file_lock, read_config_object


HTTP_BACKENDS = {"ollama", "openai"}
BACKEND_KINDS = ("ollama", "openai", "gguf", "hf")
CHAT_OVERHEAD = 32
DEFAULT_OLLAMA_URL = "http://localhost:11434"
_RESERVED_IDS = {"auto", "enable", "disable", "only", "eval"}
_HF_WEIGHT_FILES = (
    "model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json",
)


class LocalBackendError(RuntimeError):
    """Ошибка конфигурации, модели или локального сервера."""


class _SystemRoleUnsupported(LocalBackendError):
    pass


def chat_input_cost(prompt: str, system: str, history: Sequence[tuple[str, str]] = ()) -> int:
    """Консервативная оценка входа для ограничения окна и учёта квоты."""
    earlier = sum(len(content.encode("utf-8")) + len(role) + 3 for role, content in history)
    return len(prompt.encode("utf-8")) + len(system.encode("utf-8")) + earlier + CHAT_OVERHEAD


def _fold_system(messages: list[dict]) -> list[dict]:
    user = {**messages[1], "content": messages[0]["content"] + "\n\n" + messages[1]["content"]}
    return [user, *messages[2:]]


def validate_hf_files(path: Path, *, adapter: bool = False) -> None:
    config = "adapter_config.json" if adapter else "config.json"
    weights = ("adapter_model.safetensors", "adapter_model.bin") if adapter else _HF_WEIGHT_FILES
    if not (path / config).is_file() or not any((path / name).is_file() for name in weights):
        label = "PEFT с конфигурацией и весами адаптера" if adapter else "Hugging Face с config.json и весами"
        raise LocalBackendError(f"Укажите локальную папку {label}: {path}")


def render_hf_chat(tokenizer, messages: list[dict], *, generation: bool) -> str:
    if getattr(tokenizer, "chat_template", None):
        from jinja2 import TemplateError

        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation)
        except TemplateError:
            if len(messages) < 2 or messages[0]["role"] != "system":
                raise
            # В некоторых шаблонах первой допустима только роль user.
            return tokenizer.apply_chat_template(_fold_system(messages), tokenize=False,
                                                 add_generation_prompt=generation)
    rendered = "\n".join(f"{row['role']}: {row['content']}" for row in messages)
    return rendered + ("\nassistant: " if generation else tokenizer.eos_token or "")


def validate_alias(alias: str) -> None:
    if not isinstance(alias, str) or not re.fullmatch(r"\w[\w.-]{0,63}", alias):
        raise ValueError("ID должен содержать 1–64 буквы, цифры, точки, дефисы или подчёркивания.")
    if alias.casefold() in _RESERVED_IDS:
        raise ValueError(f"ID {alias!r} занят командой bogsony ai.")


def _http_base(kind: str, base_url: str | None) -> str:
    if base_url is None and kind == "ollama":
        base_url = DEFAULT_OLLAMA_URL
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("Укажите --base-url локального сервера.")
    url = base_url.strip().rstrip("/")
    invalid_url = "Укажите HTTP(S)-адрес localhost, 127.0.0.1 или [::1] без параметров и логина."
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
        loopback = host == "localhost" or ipaddress.ip_address(host or "").is_loopback
    except ValueError as error:
        raise ValueError(invalid_url) from error
    if (not loopback or parts.scheme not in ("http", "https") or parts.username is not None
            or "?" in url or "#" in url or port == 0 or any(c.isspace() for c in url)):
        raise ValueError(invalid_url)
    if kind == "openai" and not parts.path:
        url += "/v1"
    return url


@dataclass(frozen=True, slots=True)
class LocalBackendConfig:
    kind: str
    model: str | None = None
    base_url: str | None = None
    path: str | None = None
    ctx: int = 4096
    max_tokens: int = 512
    history_limit: int = 32
    burn_rate: float = 1.0
    timeout: float = 120.0
    api_key_env: str | None = None
    adapter_path: str | None = None
    origin_terms: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in BACKEND_KINDS:
            raise ValueError(f"Тип бэкенда: {', '.join(BACKEND_KINDS)}.")
        if not isinstance(self.origin_terms, (tuple, list)) or not all(
            isinstance(term, str) and term.strip() for term in self.origin_terms
        ):
            raise ValueError("origin_terms должен содержать список непустых названий.")
        object.__setattr__(self, "origin_terms", tuple(dict.fromkeys(term.strip() for term in self.origin_terms)))
        if self.adapter_path is not None:
            if self.kind != "hf" or not isinstance(self.adapter_path, str) or not self.adapter_path.strip():
                raise ValueError("adapter_path принимает путь к адаптеру PEFT для бэкенда hf.")
            object.__setattr__(self, "adapter_path", str(Path(self.adapter_path).expanduser().resolve()))
        for field in ("ctx", "max_tokens", "history_limit"):
            value = getattr(self, field)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} должен быть положительным целым числом.")
        if self.max_tokens + CHAT_OVERHEAD >= self.ctx:
            raise ValueError(f"ctx должен быть больше max_tokens + {CHAT_OVERHEAD}.")
        for field in ("burn_rate", "timeout"):
            value = getattr(self, field)
            if type(value) not in (int, float) or not 0 < value < math.inf:
                raise ValueError(f"{field} должен быть конечным положительным числом.")
        if self.kind in HTTP_BACKENDS:
            if self.path is not None:
                raise ValueError("Для HTTP-бэкенда укажите модель и URL сервера.")
            if not isinstance(self.model, str) or not self.model.strip():
                raise ValueError("Укажите имя или тег модели через --model.")
            if self.api_key_env is not None and (
                not isinstance(self.api_key_env, str)
                or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", self.api_key_env)
            ):
                raise ValueError("--api-key-env принимает имя переменной окружения.")
            object.__setattr__(self, "model", self.model.strip())
            object.__setattr__(self, "base_url", _http_base(self.kind, self.base_url))
        else:
            if any(value is not None for value in (self.model, self.base_url, self.api_key_env)):
                raise ValueError("Для файлового бэкенда укажите только --path в качестве источника.")
            if not isinstance(self.path, str) or not self.path.strip():
                raise ValueError("Укажите путь через --path.")
            object.__setattr__(self, "path", str(Path(self.path).expanduser().resolve()))


class LocalBackendStore:
    """Реестр записей в local_backends.json с атомарным сохранением."""

    def __init__(self, paths: AppPaths = PATHS) -> None:
        self.path = paths.local_backends_file
        self.lock = paths.root / ".local_backends.lock"

    def list(self) -> dict[str, LocalBackendConfig]:
        if not self.path.exists():
            return {}
        with file_lock(self.lock):
            return self._read()

    def _read(self) -> dict[str, LocalBackendConfig]:
        try:
            entries = read_config_object(self.path)
        except (OSError, ValueError) as error:
            raise LocalBackendError(f"Ошибка чтения {self.path}: {error}") from error
        configs = {}
        for alias, entry in entries.items():
            try:
                validate_alias(alias)
                configs[alias] = LocalBackendConfig(**entry)
            except (TypeError, ValueError, OSError, RuntimeError) as error:
                raise LocalBackendError(f"Ошибка в {self.path}, запись {alias!r}: {error}") from error
        return configs

    def register(self, alias: str, config: LocalBackendConfig, *, replace: bool = False) -> None:
        validate_alias(alias)
        with file_lock(self.lock):
            entries = self._read()
            if alias in entries and not replace:
                raise ValueError(f"Модель {alias!r} уже зарегистрирована. Для обновления добавьте --replace.")
            entries[alias] = config
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                    suffix=".tmp", delete=False) as output:
                temporary = Path(output.name)
                try:
                    json.dump({key: asdict(value) for key, value in entries.items()}, output,
                              ensure_ascii=False, indent=2)
                    output.write("\n")
                    output.close()
                    os.replace(temporary, self.path)
                finally:
                    output.close()
                    temporary.unlink(missing_ok=True)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _json_object(raw: bytes) -> dict:
    try:
        result = json.loads(raw)
    except ValueError as error:
        raise LocalBackendError("Сервер вернул некорректный JSON.") from error
    if not isinstance(result, dict):
        raise LocalBackendError("Сервер вернул неожиданный формат JSON.")
    if result.get("error"):
        error = result["error"]
        if isinstance(error, dict):
            error = error.get("message", error)
        raise LocalBackendError(f"Ошибка локального сервера: {str(error)[:500]}")
    return result


@contextmanager
def _http(url: str, timeout: float, *, payload: dict | None = None, api_key_env: str | None = None):
    headers = {}
    if api_key_env:
        key = os.environ.get(api_key_env)
        if not key:
            raise LocalBackendError(f"Задайте ключ локального сервера в переменной {api_key_env}.")
        headers["Authorization"] = f"Bearer {key}"
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    try:
        opener = build_opener(ProxyHandler({}), _NoRedirect())
        with opener.open(Request(url, data=data, headers=headers), timeout=timeout) as response:
            yield response
    except HTTPError as error:
        with error:
            if error.code in (400, 422):
                detail = error.read(4096).decode("utf-8", errors="replace").casefold()
                if "system" in detail and ("not support" in detail or "alternat" in detail):
                    raise _SystemRoleUnsupported("Сервер отклонил роль system.") from error
        raise LocalBackendError(f"{url} вернул HTTP {error.code}. Проверьте URL, модель и настройки сервера.") from error
    except (OSError, HTTPException, OverflowError) as error:
        raise LocalBackendError(f"Локальный сервер {url} недоступен или оборвал ответ: {error}") from error


def list_remote_models(kind: str, base_url: str | None = None, *, timeout: float = 5.0,
                       api_key_env: str | None = None) -> tuple[str, ...]:
    """Список установленных тегов Ollama или ID OpenAI-совместимого сервера."""
    if kind not in HTTP_BACKENDS:
        raise ValueError("Для списка серверных моделей укажите ollama или openai.")
    base = _http_base(kind, base_url)
    endpoint, field = ("/api/tags", "models") if kind == "ollama" else ("/models", "data")
    with _http(base + endpoint, timeout, api_key_env=api_key_env) as response:
        rows = _json_object(response.read()).get(field)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise LocalBackendError(f"В ответе сервера отсутствует список {field!r}.")
    if kind == "ollama":
        names = (row.get("name") or row.get("model") for row in rows)
    else:
        names = (row.get("id") for row in rows)
    return tuple(dict.fromkeys(name for name in names if isinstance(name, str) and name))


def _choice(data: dict) -> dict:
    choices = data.get("choices")
    if isinstance(choices, list) and (not choices or isinstance(choices[0], dict)):
        return choices[0] if choices else {}
    raise LocalBackendError("Ответ бэкенда не содержит корректного поля choices.")


def _content(data: dict, field: str) -> str:
    message = data.get(field)
    content = message.get("content") if isinstance(message, dict) else None
    return content if isinstance(content, str) else ""


def _ollama_stream(response) -> Iterator[str]:
    for line in response:
        if line.strip():
            data = _json_object(line)
            yield _content(data, "message")
            if data.get("done") is True:
                return
    raise LocalBackendError("Поток Ollama завершился без сообщения done.")


def _openai_stream(response) -> Iterator[str]:
    event = []
    finished = False
    for line in response:
        line = line.rstrip(b"\r\n")
        if line.startswith(b"data:"):
            event.append(line[5:].lstrip(b" "))
        elif not line and event:
            raw = b"\n".join(event)
            event.clear()
            if raw == b"[DONE]":
                return
            choice = _choice(_json_object(raw))
            yield _content(choice, "delta")
            finished = finished or bool(choice.get("finish_reason"))
    if not finished:
        raise LocalBackendError("Поток OpenAI-совместимого сервера завершился преждевременно.")


class LocalBackend:
    """Единый текстовый интерфейс. Загрузка файловых моделей отложена до генерации."""

    def __init__(self, config: LocalBackendConfig, *, device: str = "cpu") -> None:
        self.config = config
        self.device = device
        self._lock = RLock()
        self._runtime = None

    def healthcheck(self) -> str:
        """Проверяет доступность сервера и модели или локальные файлы и импорты."""
        cfg = self.config
        if cfg.kind in HTTP_BACKENDS:
            names = list_remote_models(cfg.kind, cfg.base_url, timeout=min(cfg.timeout, 5),
                                       api_key_env=cfg.api_key_env)
            model = cfg.model
            if model not in names and not (cfg.kind == "ollama" and f"{model}:latest" in names):
                raise LocalBackendError("В списке доступного сервера нет настроенной модели.")
            return "Сервер доступен, модель найдена."
        self._file_dependencies()
        return "Путь и зависимости доступны. Веса будут загружены при первом запросе."

    def _file_dependencies(self):
        cfg = self.config
        path = Path(cfg.path)
        if cfg.kind == "gguf":
            if path.suffix.lower() != ".gguf" or not path.is_file():
                raise LocalBackendError(f"Проверьте путь к файлу .gguf: {path}")
            with path.open("rb") as source:
                if source.read(4) != b"GGUF":
                    raise LocalBackendError(f"Файл без заголовка GGUF: {path}")
            try:
                from llama_cpp import Llama
            except Exception as error:
                raise LocalBackendError(
                    "Не удалось импортировать llama-cpp-python. Установите пакет в это окружение "
                    "(python -m pip install llama-cpp-python) или запустите llama-server и выберите openai."
                ) from error
            return (Llama,)
        validate_hf_files(path)
        if cfg.adapter_path:
            validate_hf_files(Path(cfg.adapter_path), adapter=True)
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as error:
            raise LocalBackendError(
                "Не удалось импортировать torch или transformers. Установите их в это окружение "
                "(python -m pip install torch transformers)."
            ) from error
        peft_model = None
        if cfg.adapter_path:
            try:
                from peft import PeftModel
                peft_model = PeftModel
            except Exception as error:
                raise LocalBackendError("Для загрузки адаптера установите PEFT (python -m pip install peft).") from error
        return torch, AutoModelForCausalLM, AutoTokenizer, peft_model

    def generate(self, prompt: str, *, max_tokens: int | None = None, temperature: float = 0.7,
                 system: str = "", history: Sequence[tuple[str, str]] = ()) -> str:
        """Возвращает готовый ответ."""
        return "".join(self._pieces(prompt, max_tokens, temperature, stream=False, system=system, history=history))

    def stream(self, prompt: str, *, max_tokens: int | None = None, temperature: float = 0.7,
               system: str = "", history: Sequence[tuple[str, str]] = ()) -> Iterator[str]:
        """Выдаёт фрагменты ответа. HF возвращает один фрагмент после генерации."""
        return self._pieces(prompt, max_tokens, temperature, stream=True, system=system, history=history)

    def _pieces(self, prompt: str, max_tokens: int | None, temperature: float, *,
                stream: bool, system: str, history: Sequence[tuple[str, str]]) -> Iterator[str]:
        cfg = self.config
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Введите непустой текст запроса.")
        limit = cfg.max_tokens if max_tokens is None else max_tokens
        if type(limit) is not int or not 1 <= limit <= cfg.max_tokens:
            raise ValueError(f"max_tokens должен лежать в диапазоне 1–{cfg.max_tokens}.")
        if type(temperature) not in (int, float) or not 0 <= temperature < math.inf:
            raise ValueError("temperature должна быть конечной и неотрицательной.")
        if chat_input_cost(prompt, system, history) + limit > cfg.ctx:
            raise LocalBackendError("Запрос и лимит ответа превышают настроенное окно ctx.")
        messages = [{"role": "system", "content": system}] if system else []
        messages.extend({"role": role, "content": content} for role, content in history)
        messages.append({"role": "user", "content": prompt})
        produced = False
        try:
            if cfg.kind in HTTP_BACKENDS:
                pieces = self._http_pieces(messages, limit, temperature, stream)
            else:
                pieces = self._from_file(messages, limit, temperature, stream)
            for piece in pieces:
                if piece:
                    produced = True
                    yield piece
        except LocalBackendError:
            raise
        except Exception as error:
            raise LocalBackendError(f"Ошибка генерации {cfg.kind}: {error}") from error
        if not produced:
            raise LocalBackendError("Модель вернула пустой текст. Проверьте модель и лимит max_tokens.")

    def _http_pieces(self, messages: list[dict], limit: int, temperature: float, stream: bool) -> Iterator[str]:
        try:
            yield from self._from_http(messages, limit, temperature, stream)
        except _SystemRoleUnsupported:
            if messages[0]["role"] != "system":
                raise
            yield from self._from_http(_fold_system(messages), limit, temperature, stream)

    def _from_http(self, messages: list[dict], limit: int, temperature: float, stream: bool) -> Iterator[str]:
        cfg = self.config
        payload = {"model": cfg.model, "messages": messages, "stream": stream}
        ollama = cfg.kind == "ollama"
        if ollama:
            url = cfg.base_url + "/api/chat"
            payload["options"] = {"num_ctx": cfg.ctx, "num_predict": limit, "temperature": temperature}
        else:
            url = cfg.base_url + "/chat/completions"
            payload.update(max_tokens=limit, temperature=temperature)
        with _http(url, cfg.timeout, payload=payload, api_key_env=cfg.api_key_env) as response:
            if stream:
                yield from (_ollama_stream(response) if ollama else _openai_stream(response))
            else:
                data = _json_object(response.read())
                yield _content(data if ollama else _choice(data), "message")

    def _from_file(self, messages: list[dict], limit: int, temperature: float, stream: bool) -> Iterator[str]:
        cfg = self.config
        with self._lock:
            if cfg.kind == "gguf":
                if self._runtime is None:
                    (llama,) = self._file_dependencies()
                    self._runtime = llama(model_path=cfg.path, n_ctx=cfg.ctx, verbose=False)
                result = self._runtime.create_chat_completion(
                    messages=messages, max_tokens=limit, temperature=temperature, stream=stream,
                )
                if stream:
                    for chunk in result:
                        yield _content(_choice(chunk), "delta")
                else:
                    yield _content(_choice(result), "message")
                return

            if self._runtime is None:
                torch, auto_model, auto_tokenizer, peft_model = self._file_dependencies()
                options = {"local_files_only": True, "trust_remote_code": False}
                tokenizer = auto_tokenizer.from_pretrained(cfg.path, **options)
                model = auto_model.from_pretrained(cfg.path, **options).to(self.device)
                if peft_model is not None:
                    model = peft_model.from_pretrained(model, cfg.adapter_path, local_files_only=True)
                self._runtime = torch, tokenizer, model.eval()
            torch, tokenizer, model = self._runtime
            has_template = bool(getattr(tokenizer, "chat_template", None))
            prompt = (render_hf_chat(tokenizer, messages, generation=True)
                      if has_template or len(messages) > 1 else messages[0]["content"])
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=not has_template)
            size = inputs["input_ids"].shape[-1]
            model_ctx = getattr(model.config, "max_position_embeddings", None)
            ctx = min(cfg.ctx, model_ctx) if isinstance(model_ctx, int) and model_ctx > 0 else cfg.ctx
            if size + limit > ctx:
                raise LocalBackendError(f"Окно модели вмещает {ctx} токенов. Уменьшите ctx или лимит ответа.")
            sampling = {"temperature": temperature} if temperature else {}
            with torch.inference_mode():
                output = model.generate(**inputs.to(self.device), max_new_tokens=limit,
                                        return_dict_in_generate=False, do_sample=bool(temperature), **sampling)
            yield tokenizer.decode(output[0, size:], skip_special_tokens=True)

    def close(self) -> None:
        """Освобождает экземпляр файловой модели."""
        with self._lock:
            runtime, self._runtime = self._runtime, None
            if runtime is not None and self.config.kind == "gguf":
                runtime.close()
