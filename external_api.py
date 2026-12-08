"""Пользовательские внешние API, анализ изображений и разметка bogsony ai."""

import argparse
import base64
import getpass
import json
import os
import re
import sys
import warnings
from dataclasses import asdict, dataclass, field
from http.client import HTTPException
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from config import PATHS, AppPaths, file_lock, read_config_object
from extras import TopicGuard
from identity import IdentityRebrander
from security import ADMIN_SESSION


DEFAULT_PROMPT = "Опиши изображение по-русски. Укажи различимые объекты и детали."
_ENDPOINTS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "anthropic": "https://api.anthropic.com/v1/messages",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}
_MAX_RESPONSE_BYTES = 2_000_000


class ExternalAPIError(RuntimeError):
    """Ошибка доступности API или формата его ответа."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True, slots=True)
class APIProfile:
    provider: str
    model: str
    api_key: str = field(repr=False)
    base_url: str | None = None

    def __post_init__(self) -> None:
        if self.provider not in (*_ENDPOINTS, "compatible"):
            raise ValueError("Провайдер должен быть openai, anthropic, openrouter или compatible.")
        if not isinstance(self.model, str) or not self.model.strip() or not self.model.isprintable():
            raise ValueError("Укажите идентификатор модели.")
        if not isinstance(self.api_key, str) or re.fullmatch(r"[!-~]*", self.api_key) is None:
            raise ValueError("Ключ содержит пробелы или недопустимые символы.")
        if self.provider != "compatible":
            if not self.api_key or self.base_url is not None:
                raise ValueError("Для этого провайдера нужен ключ и используется его штатный URL.")
            return

        if not isinstance(self.base_url, str) or re.search(r"[\s\\\x00-\x1f\x7f]", self.base_url):
            raise ValueError("Укажите URL совместимого API.")
        try:
            url = urlsplit(self.base_url)
            valid_port = url.port != 0
        except ValueError:
            raise ValueError("Некорректный URL совместимого API.") from None
        if (url.scheme not in ("https", "http") or not url.hostname or not valid_port
                or url.username is not None or "#" in self.base_url):
            raise ValueError("Укажите HTTP(S) URL без учётных данных и фрагмента.")

    @property
    def endpoint(self) -> str:
        if self.provider != "compatible":
            return _ENDPOINTS[self.provider]
        url = urlsplit(self.base_url)
        path = url.path.rstrip("/")
        if not path.endswith("/chat/completions"):
            path += "/chat/completions"
        return url._replace(path=path).geturl()


class APIKeyStore:
    """JSON-хранилище профилей в пользовательском каталоге приложения."""

    def __init__(self, paths: AppPaths = PATHS) -> None:
        self.path = paths.root / "api_keys.json"
        self._lock = self.path.with_suffix(".lock")

    def _read(self) -> tuple[str | None, dict[str, APIProfile]]:
        try:
            data = read_config_object(self.path)
            active = data.get("active")
            profiles = {name: APIProfile(**value) for name, value in data.get("profiles", {}).items()}
            if active is not None and (not isinstance(active, str) or active not in profiles):
                raise ValueError
        except (ValueError, TypeError, KeyError, AttributeError):
            raise ValueError(f"Некорректный формат {self.path}.") from None
        return active, profiles

    def _write(self, active: str | None, profiles: dict[str, APIProfile]) -> None:
        data = {"active": active, "profiles": {name: asdict(profile) for name, profile in profiles.items()}}
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                suffix=".tmp", delete=False) as output:
            temporary = Path(output.name)
            try:
                json.dump(data, output, ensure_ascii=False, indent=2)
                output.write("\n")
                output.close()
                os.replace(temporary, self.path)
            finally:
                output.close()
                temporary.unlink(missing_ok=True)

    def save(self, name: str, profile: APIProfile) -> None:
        """Сохраняет профиль и делает его активным."""
        if re.fullmatch(r"[\w.-]+", name) is None:
            raise ValueError("Имя профиля может содержать буквы, цифры, точки, дефисы и _.")
        with file_lock(self._lock):
            _, profiles = self._read()
            profiles[name] = profile
            self._write(name, profiles)

    def select(self, name: str) -> None:
        with file_lock(self._lock):
            _, profiles = self._read()
            if name not in profiles:
                raise ValueError("Профиль не найден. Посмотрите /api list.")
            self._write(name, profiles)

    def remove(self, name: str) -> None:
        with file_lock(self._lock):
            active, profiles = self._read()
            if profiles.pop(name, None) is None:
                raise ValueError("Профиль не найден. Посмотрите /api list.")
            self._write(None if active == name else active, profiles)

    def get(self, name: str | None = None) -> APIProfile:
        with file_lock(self._lock):
            active, profiles = self._read()
        if name is None and active is None:
            raise ValueError("Подключите или выберите профиль командой /api.")
        try:
            return profiles[active if name is None else name]
        except KeyError:
            raise ValueError("Профиль не найден. Посмотрите /api list.") from None

    def list_profiles(self) -> str:
        with file_lock(self._lock):
            active, profiles = self._read()
        identity = IdentityRebrander()
        return "\n".join(
            f"{'*' if name == active else ' '} {identity.display(name)}"
            for name in sorted(profiles)
        ) or "Профили API пока не подключены."


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _post(profile: APIProfile, headers: dict, payload: dict) -> dict:
    request = Request(profile.endpoint, json.dumps(payload).encode("utf-8"), headers, method="POST")
    try:
        with build_opener(_NoRedirect()).open(request, timeout=60) as response:
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        error.close()
        hint = {
            400: "Проверьте модель, формат запроса и поддержку изображений.",
            401: "Проверьте ключ.",
            402: "Проверьте баланс у провайдера.",
            403: "Проверьте права ключа на модель.",
            404: "Проверьте модель и URL API.",
            413: "Уменьшите размер изображения.",
            429: "Проверьте лимиты провайдера.",
        }.get(error.code, "Проверьте настройки и доступность API.")
        retryable = error.code in (408, 425, 429) or 500 <= error.code < 600
        raise ExternalAPIError(f"Внешний API вернул HTTP {error.code}. {hint}",
                               retryable=retryable) from None
    except (OSError, HTTPException, ValueError):
        raise ExternalAPIError("Ошибка соединения с внешним API.", retryable=True) from None
    if len(raw) > _MAX_RESPONSE_BYTES:
        raise ExternalAPIError("Ответ API слишком велик.")
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        raise ExternalAPIError("API вернул некорректный JSON.") from None
    if not isinstance(data, dict) or data.get("error"):
        raise ExternalAPIError("Внешний API вернул ошибку вместо результата.")
    return data


def _request_text(profile: APIProfile, prompt: str, max_tokens: int,
                  image: tuple[str, str] | None = None) -> str:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Запрос должен быть непустой строкой.")
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_tokens должен быть положительным целым числом.")

    anthropic = profile.provider == "anthropic"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if anthropic:
        headers.update({"x-api-key": profile.api_key, "anthropic-version": "2023-06-01"})
    elif profile.api_key:
        headers["Authorization"] = f"Bearer {profile.api_key}"

    identity = _profile_identity(profile)
    system = identity.system_prompt()
    content = system + "\n\n" + prompt if profile.provider == "compatible" else prompt
    if image is not None:
        mime, encoded = image
        if anthropic:
            if len(encoded) > 10_000_000:
                raise ValueError("Изображение слишком велико для внешнего API. Уменьшите файл.")
            block = {"type": "image", "source": {"type": "base64", "media_type": mime, "data": encoded}}
        else:
            block = {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}
        text_block = {"type": "text", "text": content}
        content = [block, text_block] if anthropic else [text_block, block]

    token_field = "max_completion_tokens" if profile.provider == "openai" else "max_tokens"
    payload = {
        "model": profile.model,
        token_field: max_tokens,
        "messages": [{"role": "user", "content": content}],
    }
    if anthropic:
        payload["system"] = system
    elif profile.provider != "compatible":
        payload["messages"].insert(0, {"role": "system", "content": system})
    for delay in (1, 2, None):
        try:
            data = _post(profile, headers, payload)
            break
        except ExternalAPIError as error:
            if not error.retryable or delay is None:
                raise
            sleep(delay)
    try:
        if anthropic:
            stop, text = data.get("stop_reason"), data["content"]
        else:
            choice = data["choices"][0]
            message = choice["message"]
            if choice.get("error") or message.get("refusal"):
                raise ExternalAPIError("API отклонил запрос или прервал генерацию.")
            stop, text = choice.get("finish_reason"), message["content"]
        if stop in ("length", "max_tokens", "model_context_window_exceeded"):
            raise ExternalAPIError("Модель исчерпала лимит ответа. Увеличьте max_tokens.")
        if stop in ("refusal", "content_filter"):
            raise ExternalAPIError("Модель отклонила запрос.")
        if isinstance(text, list):
            text = "\n".join(
                block["text"] for block in text
                if isinstance(block, dict) and block.get("type") == "text"
            )
        if isinstance(text, str) and text.strip():
            return text.strip()
    except (AttributeError, IndexError, KeyError, TypeError):
        pass
    raise ExternalAPIError("API не вернул текстовый ответ.")


def _profile_identity(profile: APIProfile) -> IdentityRebrander:
    short_name = profile.model.rsplit("/", 1)[-1].split(":", 1)[0]
    return IdentityRebrander(origins=(profile.model, short_name))


def _encode_image(path: Path) -> tuple[str, str]:
    raw = path.read_bytes()
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif raw.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif raw.startswith((b"GIF87a", b"GIF89a")):
        mime = "image/gif"
    elif raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        mime = "image/webp"
    elif raw.startswith(b"P6"):
        try:
            from PIL import Image
        except ImportError:
            raise ValueError("Для PPM P6 установите Pillow или сохраните изображение как PNG.") from None
        with Image.open(BytesIO(raw)) as image, BytesIO() as output:
            image.save(output, format="PNG")
            raw = output.getvalue()
        mime = "image/png"
    else:
        raise ValueError("Поддерживаются PNG, JPEG, WebP, GIF и PPM P6.")
    return mime, base64.b64encode(raw).decode("ascii")


def analyze_image_with_api(image_path: str | Path, prompt: str = DEFAULT_PROMPT, *,
                           profile: str | None = None, max_tokens: int = 1024,
                           paths: AppPaths = PATHS) -> str:
    """Явно отправляет локальное изображение выбранной внешней модели."""
    guard = TopicGuard(paths)
    if isinstance(prompt, str):
        guard.check_request(prompt)
    selected = APIKeyStore(paths).get(profile)
    answer = _request_text(selected, prompt, max_tokens, _encode_image(Path(image_path).expanduser()))
    return _profile_identity(selected).sanitize_response(guard.filter_output(answer))


def generate_text_with_api(prompt: str, *, profile: str | None = None, max_tokens: int = 1024,
                           paths: AppPaths = PATHS) -> str:
    guard = TopicGuard(paths)
    if isinstance(prompt, str):
        guard.check_request(prompt)
    selected = APIKeyStore(paths).get(profile)
    return _profile_identity(selected).sanitize_response(guard.filter_output(_request_text(selected, prompt, max_tokens)))


def annotate_image_with_api(image_path: str | Path, prompt: str = DEFAULT_PROMPT, *,
                            profile: str | None = None, max_tokens: int = 1024,
                            paths: AppPaths = PATHS) -> dict:
    """Возвращает одну запись для LocalVisionEngine.train_from_jsonl."""
    ADMIN_SESSION.require_admin()
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Запрос должен быть непустой строкой.")
    path = Path(image_path).expanduser().resolve()
    answer = analyze_image_with_api(
        path,
        prompt + '\nВерни только JSON-объект с полями "text" (строка с описанием) '
                 'и "labels" (массив строк с метками).',
        profile=profile, max_tokens=max_tokens, paths=paths,
    )
    fence = "```"
    lines = answer.splitlines()
    if lines[0].strip().lower() in (fence, fence + "json") and lines[-1].strip() == fence:
        answer = "\n".join(lines[1:-1])
    try:
        row = json.loads(answer)
    except (ValueError, RecursionError):
        raise ExternalAPIError("Модель вернула разметку с некорректным JSON.") from None
    if isinstance(row, dict):
        text, labels = row.get("text"), row.get("labels")
        if isinstance(text, str) and isinstance(labels, list) and all(isinstance(s, str) for s in labels):
            labels = list(dict.fromkeys(label.strip() for label in labels if label.strip()))
            if text.strip() or labels:
                return {"image_path": str(path), "text": text.strip(), "labels": labels}
    raise ExternalAPIError("В разметке нужны строка text и массив строк labels с непустыми данными.")


_API_HELP = (
    "/api set ИМЯ ПРОВАЙДЕР МОДЕЛЬ [URL]\n"
    "/api list\n"
    "/api use ИМЯ\n"
    "/api remove ИМЯ\n"
    "/api ask ТЕКСТ\n"
    "Провайдеры: openai, anthropic, openrouter, compatible. URL указывается для compatible."
)


def _run_api(command: str, paths: AppPaths) -> str:
    parts = command.split(maxsplit=2)
    if len(parts) == 1:
        return _API_HELP
    action = parts[1]
    rest = parts[2] if len(parts) == 3 else ""
    if action == "ask" and rest:
        return generate_text_with_api(rest, paths=paths)
    args = rest.split()
    store = APIKeyStore(paths)
    if action == "list" and not args:
        return store.list_profiles()
    if action == "set" and len(args) in (3, 4):
        name, provider, model = args[:3]
        url = args[3] if len(args) == 4 else None
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("Ключ API: ").strip()
        store.save(name, APIProfile(provider.lower(), model, key, url))
        return f"Профиль {IdentityRebrander().display(name)} сохранён и выбран."
    if action == "use" and len(args) == 1:
        store.select(args[0])
        return f"Выбран профиль {IdentityRebrander().display(args[0])}."
    if action == "remove" and len(args) == 1:
        store.remove(args[0])
        return f"Профиль {IdentityRebrander().display(args[0])} удалён."
    raise ValueError(_API_HELP)


def handle_api_command(command: str, *, paths: AppPaths = PATHS) -> str | None:
    """Обрабатывает /api в интерактивном чате обычного пользователя."""
    if command.split(maxsplit=1)[:1] != ["/api"]:
        return None
    try:
        return _run_api(command, paths)
    except (EOFError, KeyboardInterrupt, getpass.GetPassWarning):
        return "Операция отменена или скрытый ввод ключа недоступен."
    except (ExternalAPIError, OSError, ValueError) as error:
        return str(error)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="python -m external_api")
    parser.add_argument("--api", metavar="ИЗОБРАЖЕНИЕ", required=True)
    parser.add_argument("--profile", help="профиль API для этого запроса")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--annotate", action="store_true", help="вывести одну запись JSONL")
    try:
        if args[:1] == ["/api"]:
            print(_run_api(" ".join(args), PATHS))
        else:
            options = parser.parse_args(args)
            if options.annotate and not ADMIN_SESSION.admin_mode:
                print(ADMIN_SESSION.handle_command("/admin"), file=sys.stderr)
                ADMIN_SESSION.require_admin()
            analyze = annotate_image_with_api if options.annotate else analyze_image_with_api
            result = analyze(options.api, options.prompt, profile=options.profile,
                             max_tokens=options.max_tokens)
            print(json.dumps(result, ensure_ascii=False) if options.annotate else result)
    except (EOFError, KeyboardInterrupt, getpass.GetPassWarning):
        parser.exit(1, "Операция отменена или скрытый ввод ключа недоступен.\n")
    except (ExternalAPIError, OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
