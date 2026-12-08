"""Память чатов и проекты bogsony ai.

Для локальной модели: reply = Memory().generate_reply(model, prompt).
Для собственного цикла: add_message(), get_context() и memory_status().
owner_id задаётся интерфейсом для текущего локального пользователя.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING
from uuid import uuid4

from config import DEFAULT_MODEL_ID, HISTORY_SUMMARY_CHARS, PATHS, AppPaths, file_lock, read_config_object
from extras import TopicGuard
from identity import IdentityRebrander
from local_backends import CHAT_OVERHEAD
from models_catalog import HistoryMessage, HistoryWindow, ModelCatalog, ModelSpec
from models_catalog.spec import HistorySummarizer
from security import ADMIN_SESSION, AdminSession

if TYPE_CHECKING:
    from engine import BogsonyGPT


_ID = re.compile(r"[a-f0-9]{32}")
_ROLES = {"user", "assistant", "system"}
_WORD = re.compile(r"\w+")
_SKIP_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "__pycache__", "node_modules",
    ".bogsonyai", ".mypy_cache", ".pytest_cache",
}
_MAX_INDEX_BYTES = 1024 * 1024
_EXTERNAL_CONTEXT_BYTES = 16 * 1024
_EXTERNAL_HISTORY_LIMIT = 32
_CHAT_FIELDS = ("id", "title", "owner_id", "system", "hidden", "project_id", "updated_at")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as source:
            data = json.load(source)
    except FileNotFoundError:
        return {}
    except (ValueError, UnicodeError) as error:
        raise ValueError(f"Некорректный JSON в {path}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Ожидался JSON-объект в {path}")
    return data


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False,
    ) as output:
        temporary = Path(output.name)
        try:
            json.dump(data, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.close()
            os.replace(temporary, path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)


def _record_path(directory: Path, identifier: str) -> Path:
    if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
        raise ValueError("Некорректный идентификатор.")
    return directory / f"{identifier}.json"


def _load_record(directory: Path, identifier: str) -> dict:
    path = _record_path(directory, identifier)
    record = _read(path) if not path.is_symlink() else {}
    if not record:
        raise FileNotFoundError(path)
    if record.get("id") != identifier:
        raise ValueError(f"Некорректный идентификатор в {path}")
    return record


def _records(directory: Path):
    for path in directory.glob("*.json"):
        if _ID.fullmatch(path.stem) and not path.is_symlink():
            yield _load_record(directory, path.stem)


def _tokens(text: str) -> int:
    return len(text.encode("utf-8"))


def _tail(text: str, tokens: int) -> str:
    if tokens <= 0:
        return ""
    return text.encode("utf-8")[-tokens:].decode("utf-8", errors="ignore")


@dataclass(frozen=True, slots=True)
class _Context:
    window: HistoryWindow
    prompt: str
    budget: int


class Memory:
    def __init__(
        self,
        model: ModelSpec | str = DEFAULT_MODEL_ID,
        *,
        paths: AppPaths = PATHS,
        owner_id: str = "local",
        context_tokens: int | None = None,
        admin_session: AdminSession = ADMIN_SESSION,
        summarizer: HistorySummarizer | None = None,
    ) -> None:
        if not isinstance(owner_id, str) or not owner_id.strip():
            raise ValueError("Нужен непустой идентификатор пользователя.")
        self.paths = paths
        self.owner_id = owner_id
        self._admin = admin_session
        self._summarizer = summarizer
        self._lock = paths.root / ".memory.lock"
        self._selection_file = paths.root / ".memory_state.json"
        self._long_memory_file = paths.root / "long_memory.json"
        self._projects = paths.root / "projects"
        self._index: tuple[Path | None, dict[str, tuple[os.stat_result, str]]] = (None, {})
        self.set_model(model, context_tokens=context_tokens)

    def set_model(self, model: ModelSpec | str, *, context_tokens: int | None = None) -> None:
        """Устанавливает спецификацию и при необходимости потолок локального декодера."""
        spec = ModelCatalog(self.paths).get_spec(model) if isinstance(model, str) else model
        if context_tokens is not None and (type(context_tokens) is not int or context_tokens < 1):
            raise ValueError("Размер окна должен быть положительным целым числом.")
        if spec.history_limit < 1 or spec.context_tokens < 1:
            raise ValueError("Спецификация модели должна содержать положительные лимиты.")
        size = spec.context_tokens if context_tokens is None else min(context_tokens, spec.context_tokens)
        self._model = (spec, size)

    def _selection(self) -> dict:
        selection = read_config_object(self._selection_file).get(self.owner_id, {})
        if not isinstance(selection, dict):
            raise ValueError(f"Некорректный выбор чата и проекта в {self._selection_file.name}.")
        return selection

    def _select(self, *, chat_id: str | None, project_id: str | None) -> None:
        state = read_config_object(self._selection_file)
        state[self.owner_id] = {"chat_id": chat_id, "project_id": project_id}
        _write(self._selection_file, state)

    def _new_chat(self, title: str, *, system: bool = False, draft: bool = False) -> dict:
        title = title.strip()
        if not title:
            raise ValueError("Название чата не может быть пустым.")
        chat = {
            "id": uuid4().hex,
            "title": title,
            "owner_id": None if system else self.owner_id,
            "system": system,
            "hidden": False,
            "project_id": None if system else self._selection().get("project_id"),
            "messages": [],
            "forgotten": 0,
            "head_offset": 0,
            "summary": "",
            "revision": 0,
            "created_at": _now(),
        }
        if not draft:
            self._save_chat(chat)
            self._select(chat_id=chat["id"], project_id=chat["project_id"])
        return chat

    def _save_chat(self, chat: dict, *, touch: bool = True) -> None:
        chat["revision"] += 1
        if touch:
            chat["updated_at"] = _now()
        _write(_record_path(self.paths.chats_dir, chat["id"]), chat)

    def _chat(self, chat_id: str | None = None, *, write: bool = False) -> dict:
        identifier = self._selection().get("chat_id") if chat_id is None else chat_id
        if identifier is None:
            raise FileNotFoundError("Нет активного чата.")
        chat = _load_record(self.paths.chats_dir, identifier)
        if chat["hidden"]:
            raise FileNotFoundError("Чат скрыт.")
        if chat["system"]:
            if write and not self._admin.admin_mode:
                raise PermissionError("Системный чат доступен только для чтения.")
        elif chat["owner_id"] != self.owner_id:
            raise PermissionError("Чат принадлежит другому пользователю.")
        return chat

    def create_chat(self, title: str = "Новый чат", *, system: bool = False) -> str:
        with file_lock(self._lock):
            if system and not self._admin.admin_mode:
                raise PermissionError("Создание системного чата требует режима администратора.")
            return self._new_chat(title, system=system)["id"]

    def list_chats(self, *, include_hidden: bool = False) -> list[dict]:
        """Показывает свои и системные чаты. Скрытые видны администратору по запросу."""
        with file_lock(self._lock):
            if include_hidden and not self._admin.admin_mode:
                raise PermissionError("Просмотр скрытых чатов требует режима администратора.")
            chats = [
                {key: chat[key] for key in _CHAT_FIELDS}
                for chat in _records(self.paths.chats_dir)
                if (chat["owner_id"] == self.owner_id or chat["system"] or include_hidden)
                and (include_hidden or not chat["hidden"])
            ]
        return sorted(chats, key=lambda chat: chat["updated_at"], reverse=True)

    @property
    def active_chat_id(self) -> str | None:
        with file_lock(self._lock):
            try:
                return self._chat()["id"]
            except FileNotFoundError:
                return None

    @property
    def active_chat_title(self) -> str | None:
        with file_lock(self._lock):
            try:
                return self._chat()["title"]
            except FileNotFoundError:
                return None

    def switch_chat(self, chat_id: str) -> str:
        with file_lock(self._lock):
            chat = self._chat(chat_id)
            self._select(chat_id=chat_id, project_id=chat["project_id"])
            return chat_id

    def rename_chat(self, chat_id: str, title: str) -> None:
        title = title.strip()
        if not title:
            raise ValueError("Название чата не может быть пустым.")
        with file_lock(self._lock):
            chat = self._chat(chat_id, write=True)
            chat["title"] = title
            self._save_chat(chat)

    def clear_chat(self, chat_id: str | None = None) -> None:
        with file_lock(self._lock):
            chat = self._chat(chat_id, write=True)
            chat.update(messages=[], forgotten=0, head_offset=0, summary="")
            self._save_chat(chat)

    def delete_chat(self, chat_id: str, *, physical: bool = False) -> None:
        with file_lock(self._lock):
            if physical and not self._admin.admin_mode:
                raise PermissionError("Физическое удаление требует режима администратора.")
            chat = _load_record(self.paths.chats_dir, chat_id)
            if physical:
                _record_path(self.paths.chats_dir, chat_id).unlink()
            else:
                if chat["system"] or chat["owner_id"] != self.owner_id:
                    raise PermissionError("Скрыть можно только собственный пользовательский чат.")
                if not chat["hidden"]:
                    chat["hidden"] = True
                    self._save_chat(chat)
            selection = self._selection()
            if selection.get("chat_id") == chat_id:
                self._select(chat_id=None, project_id=selection.get("project_id"))

    def _append_target(self, chat_id: str | None, *, draft: bool = False) -> dict:
        try:
            return self._chat(chat_id, write=True)
        except FileNotFoundError:
            if chat_id is not None:
                raise
            return self._new_chat("Новый чат", draft=draft)

    def add_message(self, role: str, content: str, *, chat_id: str | None = None) -> None:
        if role not in _ROLES or not isinstance(content, str):
            raise ValueError("Ожидалось текстовое сообщение с ролью user, assistant или system.")
        with file_lock(self._lock):
            chat = self._append_target(chat_id)
            chat["messages"].append({"role": role, "content": content})
            self._fit(chat, self._model)
            self._save_chat(chat)

    def _fit(
        self, chat: dict, model: tuple[ModelSpec, int], *, reserve: int = 0, suffix: str = "",
    ) -> _Context:
        spec, size = model
        budget = size - 1 - reserve - _tokens(suffix)  # BOS кодируется движком.
        old_count, old_offset = chat["forgotten"], chat["head_offset"]
        active = [HistoryMessage(**row) for row in chat["messages"][old_count:]]
        if old_offset:
            active[0] = replace(active[0], content=active[0].content[old_offset:])

        free = budget
        lines: list[str] = []
        short_content = None
        for message in reversed(active[-spec.history_limit:]):
            label = f"{message.role}: "
            line = f"{label}{message.content}\n"
            cost = _tokens(line)
            if cost <= free:
                lines.append(line)
                free -= cost
                continue
            if not lines and free > 0:
                label_cost = _tokens(label) + 1
                with_label = free > label_cost
                short_content = _tail(message.content, free - label_cost if with_label else free)
                if with_label and not short_content:
                    with_label = False
                    short_content = _tail(message.content, free)
                if short_content:
                    line = f"{label}{short_content}\n" if with_label else short_content
                    lines.append(line)
                    free -= _tokens(line)
            break

        count = len(lines)
        limited = replace(spec, history_limit=count).limit_history(
            active, previous_summary=chat["summary"], summarizer=self._summarizer,
        )
        messages = limited.messages
        forgotten = len(chat["messages"]) - count
        offset = old_offset if count and forgotten == old_count else 0
        if count and short_content is not None:
            offset += len(messages[0].content) - len(short_content)
            messages = (replace(messages[0], content=short_content),)

        chat.update(forgotten=forgotten, head_offset=offset, summary=limited.summary)
        prefix = "Сводка раннего диалога:\n"
        summary = _tail(limited.summary, free - _tokens(prefix) - 2)
        beginning = f"{prefix}{summary}\n\n" if summary else ""
        prompt = beginning + "".join(reversed(lines)) + suffix
        return _Context(HistoryWindow(messages, summary), prompt, budget)

    def _snapshot(self, chat_id: str | None, *, persist: bool = True) -> tuple[dict, _Context, tuple[ModelSpec, int]]:
        model = self._model
        try:
            chat = self._chat(chat_id)
        except FileNotFoundError:
            if chat_id is not None:
                raise
            chat = {"messages": [], "forgotten": 0, "head_offset": 0, "summary": ""}
        keys = ("forgotten", "head_offset", "summary")
        previous = tuple(chat[key] for key in keys)
        context = self._fit(chat, model)
        if persist and "id" in chat and (not chat["system"] or self._admin.admin_mode):
            if previous != tuple(chat[key] for key in keys):
                self._save_chat(chat, touch=False)
        return chat, context, model

    def get_context(self, chat_id: str | None = None) -> HistoryWindow:
        """Возвращает только сообщения и сводку, помещающиеся в активное окно."""
        with file_lock(self._lock):
            _, context, _ = self._snapshot(chat_id)
            return context.window

    def memory_status(self, chat_id: str | None = None, *, persist: bool = True) -> dict:
        """Возвращает статистику. remaining_messages оценивается по пустым сообщениям."""
        with file_lock(self._lock):
            chat, context, (spec, size) = self._snapshot(chat_id, persist=persist)
        remembered = len(context.window.messages)
        forgotten = chat["forgotten"]
        used = _tokens(context.prompt)
        token_pct = used * 100 // max(1, context.budget)
        fill = max(token_pct, remembered * 100 // spec.history_limit)
        remaining = max(0, min(spec.history_limit - remembered, (context.budget - used) // _tokens("user: \n")))
        status = f"память чата: {fill}%"
        if forgotten:
            status += f" · забыто {forgotten} ранних сообщ."
        else:
            status += f" · до начала забывания максимум {remaining} сообщ."
        if chat["head_offset"]:
            status += " · начало сообщения обрезано"
        return {
            "fill_pct": fill, "remembered": remembered, "forgotten": forgotten,
            "remaining_messages": None if forgotten else remaining,
            "history_limit": spec.history_limit, "context_tokens": size,
            "used_tokens": used + 1 if used else 0, "truncated": bool(chat["head_offset"]),
            "summary": chat["summary"], "status": status, "chat_title": chat.get("title"),
        }

    def generate_reply(
        self, model: BogsonyGPT, prompt: str, *, chat_id: str | None = None,
        max_new_tokens: int | None = None, temperature: float = 1.0, top_k: int | None = None,
        generate: Callable[[str], str] | None = None, instruction: str = "", collect: bool = True,
    ) -> str:
        """Передаёт движку активное окно и сохраняет пару сообщений после успеха."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Введите непустое сообщение.")
        spec = model.spec
        size = min(model.config.block_size, spec.context_tokens)
        current_model = (spec, size)
        if max_new_tokens is None:
            max_new_tokens = min(32, spec.max_tokens, max(1, size // 4))
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= spec.max_tokens:
            raise ValueError(f"max_new_tokens должен лежать в диапазоне 1–{spec.max_tokens}.")
        # Оставляем место для продолжения, при длинном ответе движок сдвигает окно.
        reserve = min(max_new_tokens - 1, size // 4)
        suffix = "assistant: " if size - reserve - 1 > _tokens("user: \nassistant: ") else ""
        if instruction:
            with_instruction = f"\n{instruction}\n{suffix}"
            available = size - 1 - _tokens(with_instruction) - _tokens("user: \n")
            if available >= min(_tokens(prompt), 16):
                reserve = min(reserve, available - min(_tokens(prompt), 16))
                suffix = with_instruction

        if generate is None:
            def generate(context: str) -> str:
                return model.generate(
                    context, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k,
                )
        return self._exchange(prompt, lambda context: generate(context.prompt), current_model,
                              chat_id=chat_id, reserve=reserve,
                              suffix=suffix, collect=collect)

    def generate_external_reply(
        self, prompt: str, generate: Callable[[str], str], *, instruction: str = "", collect: bool = True,
    ) -> str:
        """Применяет окно памяти к внешнему ответу с теми же правилами сохранения пары."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Введите непустое сообщение.")
        spec = replace(self._model[0], context_tokens=_EXTERNAL_CONTEXT_BYTES, history_limit=_EXTERNAL_HISTORY_LIMIT)
        suffix = "\n" + instruction + "\nassistant: " if instruction else "assistant: "
        if spec.context_tokens - _tokens(suffix) < min(_tokens(prompt), 16) + _tokens("user: \n") + 1:
            raise ValueError("Инструкция агента не помещается в окно внешнего диалога.")
        return self._exchange(prompt, lambda context: generate(context.prompt), (spec, spec.context_tokens),
                              chat_id=None, reserve=0,
                              suffix=suffix, collect=collect)

    def generate_local_backend_reply(
        self, spec: ModelSpec, prompt: str, generate: Callable[[HistoryWindow], str], *,
        system: str = "", collect: bool = True,
    ) -> str:
        """Передаёт бэкенду окно сообщений с ролями и сохраняет успешный обмен."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Введите непустое сообщение.")
        reserve = spec.max_tokens + CHAT_OVERHEAD + _tokens(system)
        if spec.context_tokens - reserve - 1 < min(_tokens(prompt), 16):
            raise ValueError("Запрос или инструкция не помещается в ctx. Увеличьте ctx или уменьшите max_tokens.")
        return self._exchange(prompt, lambda context: generate(context.window), (spec, spec.context_tokens),
                              chat_id=None, reserve=reserve, suffix="", collect=collect)

    def _exchange(
        self, prompt: str, generate: Callable[[_Context], str], current_model: tuple[ModelSpec, int],
        *, chat_id: str | None, reserve: int, suffix: str, collect: bool,
    ) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Введите непустое сообщение.")
        guard = TopicGuard(self.paths)
        guard.check_request(prompt)
        with file_lock(self._lock):
            selection = self._selection()
            chat = self._append_target(chat_id, draft=True)
            revision = chat["revision"]
            chat["messages"].append({"role": "user", "content": prompt})
            prepared = self._fit(chat, current_model, reserve=reserve, suffix=suffix)

        collect = collect and ADMIN_SESSION.admin_mode and self._admin.admin_mode
        answer = guard.filter_output(generate(prepared))
        answer = IdentityRebrander().sanitize_response(answer)
        with file_lock(self._lock):
            if revision:
                unchanged = self._chat(chat["id"], write=True)["revision"] == revision
            else:
                unchanged = self._selection() == selection
            if not unchanged:
                raise RuntimeError("Чат изменился во время генерации. Повторите запрос.")
            chat["messages"].append({"role": "assistant", "content": answer})
            self._fit(chat, current_model)
            self._save_chat(chat)
            if not revision:
                self._select(chat_id=chat["id"], project_id=chat["project_id"])
            self._model = current_model
        if collect and ADMIN_SESSION.admin_mode and self._admin.admin_mode and answer.strip():
            from self_learn import stage_chat

            try:
                stage_chat(prompt, answer, paths=self.paths)
            except (OSError, ValueError) as error:
                logging.getLogger(__name__).warning("Пара чата не добавлена в очередь: %s", error)
        return answer

    def remember(self, key: str, value: str) -> None:
        """Записывает или обновляет именованную запись долговременной памяти."""
        key = key.strip()
        if not key or not isinstance(value, str):
            raise ValueError("Ожидались непустой ключ и текстовое значение.")
        with file_lock(self._lock):
            state = _read(self._long_memory_file)
            state.setdefault(self.owner_id, {})[key] = value
            _write(self._long_memory_file, state)

    def recall(self, query: str = "", *, limit: int = 10) -> dict[str, str]:
        """Ищет по ключам и значениям, начиная с точного совпадения ключа."""
        if type(limit) is not int or limit < 1:
            raise ValueError("limit должен быть положительным целым числом.")
        query = query.strip().casefold()
        terms = _WORD.findall(query) or ([query] if query else [])
        with file_lock(self._lock):
            entries = _read(self._long_memory_file).get(self.owner_id, {})
        matches = [
            (key, value) for key, value in entries.items()
            if all(term in f"{key}\n{value}".casefold() for term in terms)
        ]
        matches.sort(key=lambda item: (item[0].casefold() != query, item[0].casefold()))
        return dict(matches[:limit])

    def _project(self, project_id: str | None = None) -> dict:
        identifier = self._selection().get("project_id") if project_id is None else project_id
        if identifier is None:
            raise FileNotFoundError("Нет активного проекта.")
        project = _load_record(self._projects, identifier)
        if project["owner_id"] != self.owner_id:
            raise PermissionError("Проект принадлежит другому пользователю.")
        return project

    def create_project(self, name: str, root_dir: str | Path, *, goal: str = "") -> str:
        root = Path(root_dir).expanduser().resolve(strict=True)
        name, goal = name.strip(), goal.strip()
        if not name or not root.is_dir():
            raise ValueError("Ожидались название и существующая папка проекта.")
        project = {
            "id": uuid4().hex, "owner_id": self.owner_id, "name": name, "root_dir": str(root),
            "goal": goal, "stack": [], "key_files": {}, "decisions": [], "tasks": [],
            "summary": "", "updated_at": _now(),
        }
        with file_lock(self._lock):
            _write(_record_path(self._projects, project["id"]), project)
            self._select(chat_id=None, project_id=project["id"])
        return project["id"]

    def list_projects(self) -> list[dict]:
        with file_lock(self._lock):
            projects = [item for item in _records(self._projects) if item["owner_id"] == self.owner_id]
        return sorted(projects, key=lambda item: item["updated_at"], reverse=True)

    @property
    def active_project_id(self) -> str | None:
        with file_lock(self._lock):
            return self._selection().get("project_id")

    def get_project(self, project_id: str | None = None) -> dict:
        with file_lock(self._lock):
            return self._project(project_id)

    def switch_project(self, project_id: str | None) -> None:
        """Выбирает проект; None возвращает к чатам вне проекта."""
        with file_lock(self._lock):
            if project_id is not None:
                self._project(project_id)
            if project_id != self._selection().get("project_id"):
                chats = [
                    chat for chat in _records(self.paths.chats_dir)
                    if chat["owner_id"] == self.owner_id and chat["project_id"] == project_id
                    and not chat["hidden"]
                ]
                recent = max(chats, key=lambda chat: chat["updated_at"], default=None)
                self._select(chat_id=recent["id"] if recent else None, project_id=project_id)

    def update_project(self, project_id: str | None = None, **changes) -> dict:
        """Заменяет переданные поля карты, сохраняя остальные."""
        with file_lock(self._lock):
            project = self._project(project_id)
            for key, value in changes.items():
                if key in {"name", "goal", "summary"} and isinstance(value, str):
                    if key == "name" and not value.strip():
                        raise ValueError("Название проекта не может быть пустым.")
                    value = value.strip()
                    if key == "summary":
                        value = value[:HISTORY_SUMMARY_CHARS]
                elif key in {"stack", "decisions", "tasks"} and _string_list(value):
                    pass
                elif key == "key_files" and isinstance(value, dict) and all(
                    isinstance(path, str) and _string_list(symbols) for path, symbols in value.items()
                ):
                    pass
                else:
                    raise ValueError(f"Неизвестное поле карты или неверный тип: {key}")
                project[key] = value
            project["updated_at"] = _now()
            _write(_record_path(self._projects, project["id"]), project)
            return project

    def sync_project(self, project_id: str | None = None) -> dict:
        project = self.get_project(project_id)
        indexed = self._refresh_index(Path(project["root_dir"]).resolve(strict=True))
        return {"id": project["id"], "name": project["name"], "indexed_files": len(indexed)}

    def search_project(
        self, root_dir: str | Path | None, query: str, *, limit: int = 20,
    ) -> list[dict]:
        """Ищет по путям и строкам текстовых файлов; None означает активный проект."""
        if type(limit) is not int or limit < 1:
            raise ValueError("limit должен быть положительным целым числом.")
        query = query.strip().casefold()
        if not query:
            return []
        terms = _WORD.findall(query) or [query]
        root = Path(self.get_project()["root_dir"] if root_dir is None else root_dir)
        root = root.expanduser().resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(root)
        index = self._refresh_index(root)
        matches = []
        for path, (_, content) in index.items():
            folded_path = path.casefold()
            if all(term in folded_path for term in terms):
                matches.append((3 if query in folded_path else 1, path, 0, path))
            for number, line in enumerate(content.splitlines(), start=1):
                folded_line = line.casefold()
                if any(term in folded_line for term in terms) and all(
                    term in folded_line or term in folded_path for term in terms
                ):
                    matches.append((4 if query in folded_line else 2, path, number, line.strip()))
        matches.sort(key=lambda hit: (-hit[0], hit[1].casefold(), hit[2]))
        return [
            {"path": path, "line": line or None, "snippet": snippet[:240]}
            for _, path, line, snippet in matches[:limit]
        ]

    def _refresh_index(self, root: Path) -> dict[str, tuple[os.stat_result, str]]:
        indexed_root, cached_files = self._index
        previous = cached_files if root == indexed_root else {}
        index = {}
        for directory, folders, files in os.walk(root):
            parent = Path(directory)
            folders[:] = [
                name for name in folders if name.casefold() not in _SKIP_DIRS
                and not (parent / name).is_symlink()
                and not getattr(parent / name, "is_junction", lambda: False)()
            ]
            for name in files:
                path = parent / name
                if name.casefold() == ".env" or name.casefold().startswith(".env.") or path.is_symlink():
                    continue
                relative = path.relative_to(root).as_posix()
                try:
                    stat = path.stat()
                    if stat.st_size > _MAX_INDEX_BYTES or not path.is_file():
                        continue
                    cached = previous.get(relative)
                    if cached and cached[0].st_mtime_ns == stat.st_mtime_ns and cached[0] == stat:
                        index[relative] = cached
                        continue
                    with path.open("rb") as source:
                        raw = source.read(_MAX_INDEX_BYTES + 1)
                    if len(raw) <= _MAX_INDEX_BYTES and b"\0" not in raw:
                        index[relative] = (stat, raw.decode("utf-8-sig"))
                except (OSError, UnicodeError):
                    continue
        self._index = (root, index)
        return index


def _string_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)
