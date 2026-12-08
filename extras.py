"""Пресеты, фильтры сбора, трассировка и правила тем для bogsony ai."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shlex
import unicodedata
from collections import Counter, deque
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from config import DEFAULT_MODEL_ID, DEFAULT_THINKING_MODE, PATHS, THINKING_MODES, AppPaths, file_lock, read_config_object, utc_timestamp
from limits import TokenUsage
from models_catalog import ModelCatalog
from security import ADMIN_SESSION


TONES = {
    "balanced": "",
    "strict": "Ответь строго, точно и без отступлений.",
    "playful": "Ответь легко и с уместным юмором.",
    "sony": "Ответь энергично и по делу, в стиле bogsony ai.",
}
PERMISSION_MODES = ("ask", "auto", "full")


def _write_object(path: Path, value: dict, *, admin: bool = False) -> None:
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(value, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
            output.close()
            if admin:
                ADMIN_SESSION.require_admin()
            temporary.replace(path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class Preset:
    model: str = DEFAULT_MODEL_ID
    thinking_mode: int | str = DEFAULT_THINKING_MODE
    permission_mode: str = "ask"
    tone: str = "balanced"
    auto_route: bool = False
    code: bool = False
    deep: bool = False
    collect: bool = True
    trace: bool = False
    admin_pt_diagnostics: bool = False
    _paths: AppPaths = field(default=PATHS, repr=False, compare=False, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.model, str):
            raise ValueError("model должен содержать ID каталога или auto.")
        if self.model != "auto":
            ModelCatalog(self._paths).get_spec(self.model)
        if self.thinking_mode != "auto" and (
            type(self.thinking_mode) is not int or self.thinking_mode not in THINKING_MODES
        ):
            raise ValueError("thinking_mode должен быть целым числом от 1 до 7 или auto.")
        if self.permission_mode not in PERMISSION_MODES:
            raise ValueError("permission_mode должен быть ask, auto или full.")
        if not isinstance(self.tone, str) or self.tone not in TONES:
            raise ValueError("tone должен быть balanced, strict, playful или sony.")
        for field in fields(self):
            if type(field.default) is bool and type(getattr(self, field.name)) is not bool:
                raise ValueError(f"{field.name} должен быть true или false.")

    def settings(self) -> dict:
        return {item.name: getattr(self, item.name) for item in fields(self) if item.name != "_paths"}


class PresetManager:
    """Возвращает копии настроек для текущего сеанса и хранит два набора пресетов."""

    def __init__(self, paths: AppPaths = PATHS) -> None:
        self.paths = paths
        self.system_path = paths.root / "presets.json"
        self.user_path = paths.root / "user_presets.json"

    @staticmethod
    def _name(name: str) -> str:
        if not isinstance(name, str) or not re.fullmatch(r"[\w.-]{1,64}", name):
            raise ValueError("Имя пресета должно содержать 1–64 буквы, цифры или символы _ . -")
        return name

    def list_presets(self, *, user: bool = False) -> dict[str, Preset]:
        path = self.user_path if user else self.system_path
        presets = {} if user else {"default": Preset(_paths=self.paths)}
        for name, row in read_config_object(path).items():
            try:
                presets[self._name(name)] = Preset(_paths=self.paths, **row)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Некорректный пресет {name!r} в {path.name}.") from error
        return dict(sorted(presets.items()))

    def apply_preset(self, name: str, *, user: bool = False) -> Preset:
        self._name(name)
        try:
            return self.list_presets(user=user)[name]
        except KeyError:
            raise ValueError(f"Пресет {name!r} отсутствует.") from None

    def save_preset(self, name: str, preset: Preset, *, user: bool = False) -> None:
        if not user:
            ADMIN_SESSION.require_admin()
        self._name(name)
        if not isinstance(preset, Preset):
            raise TypeError("Ожидается объект Preset.")
        path = self.user_path if user else self.system_path
        with file_lock(path.with_suffix(".lock")):
            rows = read_config_object(path)
            rows[name] = preset.settings()
            _write_object(path, rows, admin=not user)

    def delete_user_preset(self, name: str) -> None:
        self._name(name)
        with file_lock(self.user_path.with_suffix(".lock")):
            rows = read_config_object(self.user_path)
            if name not in rows:
                raise ValueError(f"Личный пресет {name!r} отсутствует.")
            del rows[name]
            _write_object(self.user_path, rows)

    def handle_command(self, command: str, current: Preset) -> str | Preset | None:
        parts = command.split(maxsplit=1)
        if not parts or parts[0] not in ("/presets", "/user-presets"):
            return None
        group = parts[0]
        user = group == "/user-presets"
        help_text = f"{group} list | apply NAME | save NAME [KEY=VALUE ...]"
        if user:
            help_text += " | delete NAME"
        args = shlex.split(parts[1]) if len(parts) == 2 else []
        if not args or args in (["help"], ["--help"]):
            return help_text
        if args == ["list"]:
            return json.dumps({k: v.settings() for k, v in self.list_presets(user=user).items()},
                              ensure_ascii=False, indent=2)
        action, *rest = args
        if action == "apply" and len(rest) == 1:
            return self.apply_preset(rest[0], user=user)
        if user and action == "delete" and len(rest) == 1:
            self.delete_user_preset(rest[0])
            return "Личный пресет удалён."
        if action == "save" and rest:
            if not user:
                ADMIN_SESSION.require_admin()
            name, *options = rest
            available = current.settings()
            changes = {}
            for option in options:
                key, separator, value = option.partition("=")
                if not separator or key not in available or key in changes:
                    raise ValueError("Укажите известные поля пресета в формате KEY=VALUE без повторов.")
                original = available[key]
                if type(original) is bool:
                    if value not in ("true", "false"):
                        raise ValueError(f"{key} должен быть true или false.")
                    value = value == "true"
                elif key == "thinking_mode" and value != "auto":
                    value = int(value)
                changes[key] = value
            self.save_preset(name, replace(current, **changes), user=user)
            return "Пресет сохранён."
        raise ValueError(help_text)


_SECRET = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    r"|(?<![\w-])(?:sk-(?:proj-|ant-|or-v1-)?[A-Za-z0-9_-]{16,}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{12,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"AIza[0-9A-Za-z_-]{35}|eyJ[\w-]+\.[\w-]+\.[\w-]+)"
    r"|\bBearer\s+(?!YOUR[_-]|REPLACE[_-])[A-Za-z0-9._~+/-]{12,}"
    r"|\b(?:api[_ -]?key|access[_ -]?token|refresh[_ -]?token|client[_ -]?secret|password|token)"
    r"""["']?\s*[:=]\s*(?:"""
    r"""(?P<quote>["'])(?!YOUR[_-]|REPLACE[_-]|CHANGEME\b|EXAMPLE[_-]|DUMMY[_-])[A-Za-z0-9._~+/-]{8,}(?P=quote)"""
    r"|(?=[A-Za-z0-9_.~+/-]*\d)(?=[A-Za-z0-9_.~+/-]*[A-Z])[A-Za-z0-9_.~+/-]{8,}(?=$|\s|[,;]))",
    re.IGNORECASE,
)
_CODE = re.compile(
    r"```|(?m:^\s*(?:def |class |import |from \S+ import |function |const |SELECT\s+\S+\s+FROM ))"
    r"|\b(?:print|console\.log)\([^\n]*\)|(?:^|\n)\s*\w+\s*=(?!=)\s*\S",
)
_SONY = re.compile(r"\b(?:bogsony\s*ai|vsony[\w-]*|богсони|сони[- ]лор)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class QualityResult:
    accepted: bool
    tags: tuple[str, ...]
    reasons: tuple[str, ...]


class QualityJudge:
    """Проверяет кандидата целиком. Причины описывают свойства без цитат."""

    def check(self, *texts: str) -> QualityResult:
        tags: set[str] = set()
        reasons: set[str] = set()
        for value in texts or ("",):
            if not isinstance(value, str) or not value.strip():
                reasons.add("empty")
                continue
            text = unicodedata.normalize("NFKC", value).strip()
            code = bool(_CODE.search(text))
            if code:
                tags.add("code")
            if _SONY.search(text):
                tags.add("sony-lore")
            if len(text) < 80:
                tags.add("short")
            if _SECRET.search(text):
                reasons.add("secret")
            fences = re.findall(r"(?m)^[ \t]*(`{3,}|~{3,}).*$", text)
            if len(fences) % 2 or text.endswith(("...", "…", "\ufffd")):
                reasons.add("truncated")
            visible = [char for char in text if not char.isspace()]
            if (
                not visible or any(unicodedata.category(char) in ("Cc", "Cs") for char in visible)
                or not any(char.isalnum() for char in visible)
                or not code and len(visible) >= 8 and sum(char.isalnum() for char in visible) < len(visible) * 0.35
                or text.count("\ufffd") > len(text) * 0.02
                or len(visible) >= 12 and len(set(text.casefold()) - {" "}) <= 2
                or re.fullmatch(r"(?i)(?:n/?a|undefined|lorem ipsum(?: dolor sit amet)?)[.!]?", text)
                or re.search(r"(?i)(\b[^\W_]+\b)(?:\s+\1){5,}", text)
            ):
                reasons.add("noise")
        if reasons:
            tags.add("suspicious")
        return QualityResult(not reasons, tuple(sorted(tags)), tuple(sorted(reasons)))

    def require(self, *texts: str) -> list[str]:
        result = self.check(*texts)
        if not result.accepted:
            raise ValueError("Кандидат отклонён проверкой качества (" + ", ".join(result.reasons) + ").")
        return list(result.tags)


class TopicBlocked(ValueError):
    """Текст совпал с активным правилом TopicGuard."""


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


class TopicGuard:
    """Правила сохраняются на диске и перечитываются при проверке текста."""

    def __init__(self, paths: AppPaths = PATHS) -> None:
        self.path = paths.root / "topic_guard.json"

    @staticmethod
    def _pattern(kind: str, value: str) -> re.Pattern:
        if kind not in ("literal", "regex") or not isinstance(value, str) or not _normalized(value):
            raise ValueError("Укажите непустое правило literal или regex.")
        try:
            pattern = re.compile(re.escape(_normalized(value)) if kind == "literal" else value, re.IGNORECASE)
        except (re.error, OverflowError, RecursionError) as error:
            raise ValueError(f"Некорректное регулярное выражение: {error}.") from error
        if pattern.search(""):
            raise ValueError("Правило не должно совпадать с пустой строкой.")
        return pattern

    def _state(self) -> dict:
        raw = read_config_object(self.path)
        enabled, rules = raw.get("enabled", True), raw.get("rules", {})
        if type(enabled) is not bool or not isinstance(rules, dict) or any(
            not isinstance(rule, dict) or set(rule) != {"kind", "value"} for rule in rules.values()
        ):
            raise ValueError(f"Некорректные настройки в {self.path.name}.")
        return {"enabled": enabled, "rules": rules}

    def settings(self) -> dict:
        ADMIN_SESSION.require_admin()
        return self._state()

    def set_enabled(self, enabled: bool) -> None:
        ADMIN_SESSION.require_admin()
        if type(enabled) is not bool:
            raise TypeError("enabled должен быть true или false.")
        with file_lock(self.path.with_suffix(".lock")):
            state = self._state()
            state["enabled"] = enabled
            _write_object(self.path, state, admin=True)

    def add_rule(self, value: str, *, kind: str = "literal") -> str:
        ADMIN_SESSION.require_admin()
        self._pattern(kind, value)
        with file_lock(self.path.with_suffix(".lock")):
            state = self._state()
            rules = state["rules"]
            rule = {"kind": kind, "value": value}
            existing = next((key for key, row in rules.items() if row == rule), None)
            if existing is not None:
                return existing
            identifier = uuid4().hex
            rules[identifier] = rule
            _write_object(self.path, state, admin=True)
            return identifier

    def remove_rule(self, identifier: str) -> None:
        ADMIN_SESSION.require_admin()
        with file_lock(self.path.with_suffix(".lock")):
            state = self._state()
            if identifier not in state["rules"]:
                raise ValueError("Правило с таким ID отсутствует.")
            del state["rules"][identifier]
            _write_object(self.path, state, admin=True)

    def update_rule(self, identifier: str, value: str, *, kind: str = "literal") -> None:
        ADMIN_SESSION.require_admin()
        self._pattern(kind, value)
        with file_lock(self.path.with_suffix(".lock")):
            state = self._state()
            if identifier not in state["rules"]:
                raise ValueError("Правило с таким ID отсутствует.")
            state["rules"][identifier] = {"kind": kind, "value": value}
            _write_object(self.path, state, admin=True)

    def allows(self, *texts: str) -> bool:
        state = self._state()
        if not state["enabled"] or not state["rules"]:
            return True
        normalized = tuple(_normalized(text) for text in texts)
        return not any(self._pattern(**rule).search(text) for rule in state["rules"].values() for text in normalized)

    def check_request(self, text: str) -> None:
        if not self.allows(text):
            raise TopicBlocked("Запрос заблокирован правилами тем.")

    def filter_output(self, text: str) -> str:
        if not self.allows(text):
            raise TopicBlocked("Ответ скрыт правилами тем.")
        return text

    def handle_command(self, command: str) -> str | None:
        parts = command.split(maxsplit=2)
        if not parts or parts[0] != "/guard":
            return None
        ADMIN_SESSION.require_admin()
        args = parts[1:]
        if not args or args in (["help"], ["--help"]):
            return "/guard list | toggle | on | off | add literal|regex PATTERN | edit ID literal|regex PATTERN | del ID"
        if args == ["list"]:
            return json.dumps(self.settings(), ensure_ascii=False, indent=2)
        if args == ["toggle"]:
            with file_lock(self.path.with_suffix(".lock")):
                state = self._state()
                state["enabled"] = not state["enabled"]
                _write_object(self.path, state, admin=True)
            return "Правила тем включены." if state["enabled"] else "Правила тем выключены."
        if args in (["on"], ["off"]):
            self.set_enabled(args[0] == "on")
            return "Правила тем включены." if args[0] == "on" else "Правила тем выключены."
        if len(args) == 2:
            action, rest = args
            if action == "add" and len(rule := rest.split(maxsplit=1)) == 2:
                kind, pattern = rule
                return "ID правила " + self.add_rule(pattern, kind=kind)
            if action == "edit" and len(rule := rest.split(maxsplit=2)) == 3:
                identifier, kind, pattern = rule
                self.update_rule(identifier, pattern, kind=kind)
                return "Правило изменено."
            if action in ("remove", "del") and len(rest.split()) == 1:
                self.remove_rule(rest.strip())
                return "Правило удалено."
        raise ValueError("Используйте /guard help.")


class TraceLogger:
    """Пишет структурированные метаданные без запросов, ответов и содержимого правок."""

    def __init__(self, paths: AppPaths = PATHS, *, admin_pt_diagnostics: bool = False) -> None:
        self.paths = paths
        self.path = paths.root / "traces.jsonl"
        self.lock = paths.root / ".traces.lock"
        if type(admin_pt_diagnostics) is not bool:
            raise TypeError("admin_pt_diagnostics должен быть true или false.")
        self.admin_pt_diagnostics = admin_pt_diagnostics

    def log(self, step: str, *, model: str | None = None, auto_route: str | None = None,
            tone: str = "balanced", duration: float | None = None, tokens: TokenUsage | None = None,
            edits: int = 0, snapshot: str | None = None, retries: int = 0, status: str = "ok") -> None:
        if duration is not None and (not math.isfinite(duration) or duration < 0):
            raise ValueError("Длительность должна быть конечной и неотрицательной.")
        if any(type(count) is not int or count < 0 for count in (edits, retries)):
            raise ValueError("Число правок и ретраев должно быть неотрицательным целым.")
        row = {
            "id": uuid4().hex, "time": utc_timestamp(), "step": step, "model": model,
            "auto_route": auto_route, "tone": tone, "duration": duration,
            "tokens": asdict(tokens) if tokens is not None else None,
            "edits": edits, "snapshot": snapshot, "retries": retries, "status": status,
        }
        for key in ("step", "model", "auto_route", "tone", "snapshot", "status"):
            if isinstance(row[key], str) and _SECRET.search(row[key]):
                row[key] = "[скрыто]"
        data = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        with file_lock(self.lock):
            with self.path.open("a+b") as output:
                if output.tell():
                    output.seek(-1, os.SEEK_END)
                    if output.read(1) != b"\n":
                        data = b"\n" + data
                output.write(data)

    def try_log(self, step: str, **details) -> None:
        try:
            self.log(step, **details)
        except OSError as error:
            logging.getLogger(__name__).warning("Не удалось записать трассировку: %s", error)

    def summary(self, limit: int = 20) -> dict:
        if type(limit) is not int or limit < 1:
            raise ValueError("limit должен быть положительным целым числом.")
        rows: deque[dict] = deque(maxlen=limit)
        with file_lock(self.lock):
            try:
                source = self.path.open("rb")
            except FileNotFoundError:
                source = None
            if source is not None:
                with source:
                    for line in source:
                        try:
                            row = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(row, dict) and isinstance(row.get("step"), str):
                            rows.append(row)
        token_fields = ("input_tokens", "output_tokens", "thinking_tokens")
        totals = {key: sum((row.get("tokens") or {}).get(key, 0) for row in rows) for key in token_fields}
        return {
            "events": len(rows), "steps": dict(Counter(row["step"] for row in rows)),
            "models": dict(Counter(row["model"] for row in rows if row.get("model"))),
            "duration": round(sum(row.get("duration") or 0 for row in rows), 3),
            "tokens": totals, "total_tokens": sum(totals.values()),
            "edits": sum(row.get("edits", 0) for row in rows),
            "retries": sum(row.get("retries", 0) for row in rows),
        }

    def pt_diagnostics(self, model: str, *, training_steps: int | None = None) -> dict:
        if not self.admin_pt_diagnostics or not ADMIN_SESSION.admin_mode:
            return {}
        identifier = ModelCatalog(self.paths).get_spec(model).id
        try:
            size = (self.paths.models_dir / f"{identifier}.pt").stat().st_size
        except FileNotFoundError:
            size = None
        return {"pt_bytes": size, "training_steps": training_steps}
