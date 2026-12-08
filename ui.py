"""Настраиваемый терминальный интерфейс bogsony ai."""

from __future__ import annotations

import os
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import timedelta
from string import Formatter
from typing import TextIO
from unicodedata import category, east_asian_width

try:
    from wcwidth import iter_graphemes, wcswidth
except ImportError:
    def iter_graphemes(text: str):
        cluster = ""
        for char in text:
            if cluster and not (category(char).startswith("M") or char == "\u200d" or cluster.endswith("\u200d")):
                yield cluster
                cluster = ""
            cluster += char
        if cluster:
            yield cluster

    def wcswidth(text: str) -> int:
        return sum(
            max((2 if east_asian_width(char) in ("W", "F") else 1
                 for char in cluster if category(char) not in ("Mn", "Me", "Cf")), default=0)
            for cluster in iter_graphemes(text)
        )

from config import APP_NAME, PATHS, AppPaths, file_lock, read_config_object
from extras import _write_object
from limits import UsageStatus
from security import ADMIN_SESSION


_ANSI = re.compile(
    r"(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
    r"|(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c)"
    r"|(?:\x1b[PX^_]|\x90|\x98|\x9e|\x9f)[^\x1b\x9c]*(?:\x1b\\|\x9c)"
    r"|\x1b[ -/]*[0-~]"
)
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_RESET = "\x1b[0m"
_SAVE = "\x1b7"
_RESTORE = "\x1b8"
ABOUT = f"{APP_NAME} · Лор Sony · Создатель — Иван (Бог Сони)."


def _plain(text: str) -> str:
    return _CONTROL.sub("", _ANSI.sub("", text))


def vlen(text: str) -> int:
    """Ширина одной строки в колонках терминала без ANSI-последовательностей."""
    return wcswidth(_plain(text))


def clip(text: str, width: int, *, ellipsis: str = "") -> str:
    """Обрезает строку по колонкам, сохраняя целые графемы и ANSI-последовательности."""
    if width <= 0:
        return ""
    visible = _plain(text)
    if wcswidth(visible) <= width:
        return text
    ellipsis = _plain(ellipsis)
    remaining = width - wcswidth(ellipsis)
    if remaining < 0:
        return ""
    count = 0
    for cluster in iter_graphemes(visible):
        remaining -= wcswidth(cluster)
        if remaining < 0:
            break
        count += len(cluster)
    if not count:
        return ellipsis
    parts = re.split(f"({_ANSI.pattern}|{_CONTROL.pattern})", text)
    prefix = []
    for part in parts:
        if not count:
            break
        if _ANSI.fullmatch(part):
            prefix.append(part)
        elif not _CONTROL.fullmatch(part):
            prefix.append(part[:count])
            count -= min(count, len(part))
    result = "".join(prefix)
    if "\x1b]8;" in result or "\x9d8;" in result:
        result += "\x1b]8;;\x1b\\"
    if _ANSI.search(result):
        result += _RESET
    return result + ellipsis


_COLORS = {
    "background": "#101C38", "text": "#FFFFFF", "accent": "#8DB2FF",
    "secondary": "#42C1FF", "muted": "#B9C9E6", "border": "#54739E",
    "bar_fill": "#42C1FF", "bar_track": "#6F89B3",
    "success": "#FFFFFF", "warning": "#B9C9E6", "critical": "#FFFFFF",
}
_THEMES = {
    "white-blue": _COLORS,
    "terminal": {
        "background": "default", "text": "default", "accent": 173, "secondary": 81,
        "muted": 8, "border": 173, "bar_fill": 173, "bar_track": 8,
        "success": 10, "warning": 11, "critical": 9,
    },
}
_MARK = ("|--)-o ", "|--<--o", "|__)   ")
_TOP_ROWS = (("logo", "model"), ("chat", "agent"), ("thinking", "tone", "cwd"))
_TOP_GROUP = {key: index for index, row in enumerate(_TOP_ROWS) for key in row}
_TOP = tuple(_TOP_GROUP)
_BOTTOM = ("limit_5h", "limit_week", "memory", "diagnostics", "commands")
_COMMANDS = ("/help", "/model", "/eval", "/limits", "/chats", "/exit")
_FORMATS = {
    "logo": "{name} {ai}", "model": "модель {model} · {trained}", "cwd": "папка {cwd}",
    "thinking": "режим {mode}", "tone": "тон {tone}", "agent": "агент {agent}", "chat": "чат   {chat}",
    "limit_5h": "5 ч    {bar}  {percent}  {hint}", "limit_week": "7 д    {bar}  {percent}  {hint}",
    "memory": "Память {bar}  {percent}  {hint}",
    "footer_title": "{name} · {model}",
    "diagnostics": ".pt {size} байт · шагов {steps}", "commands": "{commands}",
    "quota_reset": "сброс через {remaining}", "quota_idle": "окно ещё не началось",
    "memory_remaining": "до забывания ≤ {remaining} сообщ.",
    "memory_forgotten": "забыто {forgotten} сообщ.", "memory_truncated": "начало обрезано",
    "memory_next": "следующее сообщение начнёт вытеснение",
    "memory_unavailable": "окно модели ещё не загружено", "prompt": "  ❯ ",
}
_FULL = {
    "thinking": "мышление {mode} · {profile}",
    "limit_5h": "5 часов     {bar}  {percent}  {hint}",
    "limit_week": "Неделя      {bar}  {percent}  {hint}", "memory": "Память чата {bar}  {percent}  {hint}",
}
_FIELDS = {
    key: {field for _, field, _, _ in Formatter().parse(template) if field}
    for key, template in _FORMATS.items()
}
_FIELDS["thinking"].add("profile")
_FIELDS["memory"].update(("remembered", "forgotten"))
_FIELDS["limit_5h"].update(("remaining", "reset_at"))
_FIELDS["limit_week"].update(("remaining", "reset_at"))


def _merge(base: dict, overrides: dict) -> dict:
    merged = dict(base)
    for key, value in overrides.items():
        previous = merged.get(key)
        merged[key] = _merge(previous, value) if isinstance(previous, dict) and isinstance(value, dict) else value
    return merged


def _color(value: str | int, *, background: bool = False) -> str:
    channel = 48 if background else 38
    if isinstance(value, str) and re.fullmatch(r"#[a-fA-F0-9]{6}", value):
        red, green, blue = bytes.fromhex(value[1:])
        return f"\x1b[{channel};2;{red};{green};{blue}m"
    if isinstance(value, str) and re.fullmatch(r"ansi:[0-9]{1,3}", value):
        value = int(value[5:])
    if type(value) is int and 0 <= value <= 255:
        return f"\x1b[{channel};5;{value}m"
    if value == "default":
        return f"\x1b[{49 if background else 39}m"
    raise ValueError("Цвет должен быть #RRGGBB, числом ANSI 0–255, ansi:НОМЕР или default.")


class UIConfig:
    top_blocks = _TOP
    bottom_blocks = _BOTTOM
    builtin_themes = tuple(_THEMES)

    def __init__(self, data: dict | None = None) -> None:
        data = data if data is not None else {}
        self.mode = data.get("mode", "compact")
        self.top = self._blocks(data.get("top", _TOP), _TOP, "top")
        self.bottom = self._blocks(data.get("bottom", _BOTTOM), _BOTTOM, "bottom")
        self.bar_width = data.get("bar_width", 24)
        self.frame_width = data.get("frame_width", 120)
        self.border = data.get("border", True)
        self.admin_pt_diagnostics = data.get("admin_pt_diagnostics", False)
        self.quick_commands = data.get("quick_commands", _COMMANDS)
        self.separator = self._text(data.get("separator", " · "), "separator")
        self.command_separator = self._text(data.get("command_separator", " · "), "command_separator")
        if self.mode not in ("compact", "full"):
            raise ValueError("ui.mode должен быть compact или full.")
        if type(self.bar_width) is not int or self.bar_width < 1:
            raise ValueError("ui.bar_width должен быть положительным целым числом.")
        if self.frame_width is not None and (type(self.frame_width) is not int or self.frame_width < 1):
            raise ValueError("ui.frame_width должен быть положительным целым числом или null.")
        if type(self.border) is not bool or type(self.admin_pt_diagnostics) is not bool:
            raise ValueError("ui.border и admin_pt_diagnostics должны быть true или false.")
        if not isinstance(self.quick_commands, (list, tuple)):
            raise ValueError("ui.quick_commands должен быть списком строк.")
        self.quick_commands = tuple(self._text(item, "quick_commands") for item in self.quick_commands)

        theme = data.get("theme", "white-blue")
        themes, colors = data.get("themes", {}), data.get("colors", {})
        if not isinstance(theme, str) or not isinstance(themes, dict) or not isinstance(colors, dict):
            raise ValueError("ui.theme должен быть строкой, ui.themes и ui.colors — объектами.")
        selected = themes.get(theme, {} if theme in _THEMES else None)
        if not isinstance(selected, dict) or (selected.keys() | colors.keys()) - _COLORS.keys():
            raise ValueError("Неизвестная тема или цветовая роль интерфейса.")
        self.colors = {
            key: _color(value, background=key == "background")
            for key, value in (_COLORS | _THEMES.get(theme, {}) | selected | colors).items()
        }

        formats = data.get("formats", {})
        if not isinstance(formats, dict) or formats.keys() - {"compact", "full"}:
            raise ValueError("ui.formats должен содержать объекты compact и/или full.")
        self.formats = _FORMATS | (_FULL if self.mode == "full" else {})
        for mode, templates in formats.items():
            if not isinstance(templates, dict) or templates.keys() - _FORMATS.keys():
                raise ValueError(f"Неизвестный формат строки в ui.formats.{mode}.")
            for key, template in templates.items():
                template = self._text(template, key)
                for _, field, spec, conversion in Formatter().parse(template):
                    if field is not None and (field not in _FIELDS[key] or spec or conversion):
                        raise ValueError(f"Недопустимый шаблон в ui.formats.{mode}.{key}.")
                if mode == self.mode:
                    self.formats[key] = template

    @classmethod
    def load(cls, paths: AppPaths = PATHS) -> UIConfig:
        return cls(cls.load_data(paths))

    @staticmethod
    def _combined(paths: AppPaths, overrides: dict) -> dict:
        if overrides.get("use_defaults") is True:
            return {key: value for key, value in overrides.items() if key != "use_defaults"}
        settings = read_config_object(paths.settings_file)
        ui = settings.get("ui", {})
        if not isinstance(ui, dict):
            raise ValueError("Поле ui в settings.json должно быть объектом.")
        defaults = {key: settings[key] for key in ("admin_pt_diagnostics",) if key in settings}
        data = _merge(defaults | ui, overrides)
        if overrides.get("colors") == {}:
            data["colors"] = {}
        return data

    @classmethod
    def load_data(cls, paths: AppPaths = PATHS) -> dict:
        return cls._combined(paths, read_config_object(paths.root / "ui_config.json"))

    @classmethod
    def update(cls, changes: dict, *, reset: bool = False, paths: AppPaths = PATHS) -> UIConfig:
        path = paths.root / "ui_config.json"
        with file_lock(path.with_suffix(".lock")):
            overrides = {"use_defaults": True} if reset else read_config_object(path)
            overrides.update(changes)
            config = cls(cls._combined(paths, overrides))
            _write_object(path, overrides)
        return config

    @staticmethod
    def _text(value: object, key: str) -> str:
        if not isinstance(value, str) or _plain(value) != value:
            raise ValueError(f"ui.{key} должен содержать однострочный текст.")
        return value

    @staticmethod
    def _blocks(value: object, allowed: tuple[str, ...], key: str) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)) or any(item not in allowed for item in value):
            raise ValueError(f"Недопустимые блоки в ui.{key}. Доступны {', '.join(allowed)}.")
        return tuple(dict.fromkeys(value))


@dataclass(frozen=True)
class UIState:
    model: str
    trained: str
    cwd: str
    mode: str
    profile: str
    tone: str
    agent: str = "—"
    chat: str = "—"
    usage: UsageStatus | None = None
    memory: dict | None = None
    diagnostics: dict | None = None
    admin_pt_diagnostics: bool | None = None


def _duration(remaining: timedelta) -> str:
    minutes = max(0, -int(remaining // -timedelta(minutes=1)))
    if minutes <= 1:
        return "< 1 мин" if remaining < timedelta(minutes=1) else "1 мин"
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    return " ".join(f"{n} {unit}" for n, unit in ((days, "д"), (hours, "ч"), (minutes, "мин")) if n)


def _percent(value: float) -> str:
    if value <= 0:
        return "0%"
    if value < 0.1:
        return "<0,1%"
    return (f"{value:.1f}%" if value < 10 else f"{value:.0f}%").replace(".", ",")


class TerminalUI:
    def __init__(self, config: UIConfig, *, no_pin: bool = False, output: TextIO | None = None) -> None:
        self.config = config
        self.output = sys.stdout if output is None else output
        self.no_pin = no_pin
        self.color = False
        self._vt = False
        self._console_mode = None
        self._region = None
        self._last_inline = None
        self._progress_line = False

    def __enter__(self) -> TerminalUI:
        self._vt = self.output.isatty() and os.environ.get("TERM") != "dumb"
        if self._vt and os.name == "nt":
            import ctypes
            import msvcrt
            from ctypes import wintypes

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = wintypes.HANDLE(msvcrt.get_osfhandle(self.output.fileno()))
            mode = wintypes.DWORD()
            self._vt = bool(kernel.GetConsoleMode(handle, ctypes.byref(mode))
                            and kernel.SetConsoleMode(handle, wintypes.DWORD(mode.value | 0x0005)))
            if self._vt:
                self._console_mode = kernel, handle, mode
        self.color = self._vt and "NO_COLOR" not in os.environ
        return self

    def __exit__(self, *_error) -> None:
        try:
            self._unpin()
        finally:
            if self._console_mode is not None:
                kernel, handle, mode = self._console_mode
                kernel.SetConsoleMode(handle, mode)

    def _style(self, text: str, role: str, *, bold: bool = False) -> str:
        if not self.color or not text:
            return text
        if bold:
            text = f"\x1b[1m{text}\x1b[22m"
        return f"{self.config.colors[role]}{text}{self.config.colors['text']}"

    def _line(self, text: str, width: int) -> str:
        text = clip(text, width, ellipsis="…")
        if not self.color:
            return text
        colors = self.config.colors
        # A clipped style may have reset the background before the ellipsis.
        foreground = colors["background"] + colors["text"]
        text = text.replace(_RESET, foreground)
        return f"{foreground}{text}{' ' * (width - vlen(text))}{_RESET}"

    def _rule(self, width: int) -> str:
        indent = min(2, width - 1)
        return " " * indent + self._style("─" * (width - indent), "muted")

    def _header(self, blocks: dict[str, str], width: int) -> list[str]:
        keys = tuple(key for key in self.config.top if blocks[key])
        if not keys:
            return []
        indent = min(2, width - 1)
        mark = "logo" in keys and width >= 32
        gutter = len(_MARK[0]) + 3 if mark else 0
        room = width - indent - gutter
        separator = self._style(self.config.separator, "muted")
        grouped = keys == tuple(key for key in _TOP if key in keys)
        rows: list[str] = []
        previous = None
        mark_start = 0
        for key in keys:
            block = clip(blocks[key], room, ellipsis="…")
            group = _TOP_GROUP[key]
            if not rows or (grouped and group != previous) or vlen(rows[-1] + separator + block) > room:
                rows.append(block)
            else:
                rows[-1] += separator + block
            previous = group
            if key == "logo":
                mark_start = len(rows) - 1

        if mark:
            rows.extend([""] * (mark_start + len(_MARK) - len(rows)))
            for index, row in enumerate(rows):
                mark_row = index - mark_start
                prefix = " " * gutter
                if 0 <= mark_row < len(_MARK):
                    role = "text" if mark_row == len(_MARK) - 1 else "secondary"
                    prefix = self._style(_MARK[mark_row], role) + "   "
                rows[index] = prefix + row
        rows = [" " * indent + row for row in rows]
        if self.config.border:
            rows.append(self._rule(width))
        return [self._line(row, width) for row in rows]

    def _footer(self, rows: list[str], title: str, width: int) -> list[str]:
        rows = [row for row in rows if row]
        if rows and self.config.border and width >= 6:
            title = clip(title, width - 5, ellipsis="…")
            if title:
                tail = " " + "─" * (width - 5 - vlen(title)) + "┐"
                cap = (self._style("┌─ ", "border") + self._style(title, "border", bold=True)
                       + self._style(tail, "border"))
            else:
                cap = self._style("┌" + "─" * (width - 2) + "┐", "border")
            room = width - 4
            content = [clip(row, room, ellipsis="…") for row in rows]
            rows = [
                cap,
                *(self._style("│ ", "border") + row + " " * (room - vlen(row)) + self._style(" │", "border")
                  for row in content),
                self._style("└" + "─" * (width - 2) + "┘", "border"),
            ]
        return [self._line(row, width) for row in rows]

    def render(self, state: UIState, width: int) -> tuple[list[str], list[str]]:
        cfg = self.config
        width = max(1, min(width, cfg.frame_width or width))
        admin = ADMIN_SESSION.admin_mode
        diagnostics_enabled = (cfg.admin_pt_diagnostics if state.admin_pt_diagnostics is None
                               else state.admin_pt_diagnostics)

        def template(key: str, **fields: str | int) -> str:
            return cfg.formats[key].format_map(fields)

        def styled(value: str, role: str = "text") -> str:
            return self._style(_plain(value), role)

        name, accent = APP_NAME.rsplit(maxsplit=1)
        training_color = {"обучена": "success", "не обучена": "warning"}.get(state.trained, "muted")
        model = _plain(state.model)
        top = {
            "logo": template("logo", name=self._style(name, "text", bold=True), ai=styled(accent, "secondary")),
            "model": template("model", model=self._style(model, "accent", bold=True),
                              trained=styled(state.trained, training_color)),
            "cwd": template("cwd", cwd=styled(state.cwd)),
            "thinking": template("thinking", mode=styled(state.mode, "secondary"),
                                 profile=styled(state.profile, "secondary")),
            "tone": template("tone", tone=styled(state.tone)),
            "agent": template("agent", agent=styled(state.agent)),
            "chat": template("chat", chat=styled(state.chat)),
        }

        def meter(percent: float) -> tuple[str, str]:
            size = min(cfg.bar_width, max(1, width - 36))
            filled = round(size * percent / 100)
            role = "critical" if percent >= 90 else "warning" if percent >= 70 else "bar_fill"
            bar = self._style("█" * filled, role) + self._style("░" * (size - filled), "bar_track")
            return bar, self._style(_percent(percent).rjust(5), role)

        commands = self._style(cfg.command_separator.join(cfg.quick_commands), "muted")
        bottom = {"commands": template("commands", commands=commands)}
        if not admin and state.usage:
            for key, window in zip(("limit_5h", "limit_week"), state.usage.windows):
                percent = min(100, max(0, float(window.fill_percent)))
                bar, label = meter(percent)
                remaining = _duration(window.remaining) if window.remaining is not None else ""
                hint = template("quota_reset", remaining=remaining) if remaining else template("quota_idle")
                bottom[key] = template(key, bar=bar, percent=label,
                                       hint=self._style(hint, "muted"), remaining=remaining,
                                       reset_at=window.reset_at.isoformat() if window.reset_at else "—")
        memory = state.memory
        if memory is not None:
            forgotten = memory["forgotten"]
            if forgotten:
                hint = template("memory_forgotten", forgotten=forgotten)
                if memory["truncated"]:
                    hint += cfg.separator + template("memory_truncated")
            elif memory["truncated"]:
                hint = template("memory_truncated")
            elif not memory["remaining_messages"]:
                hint = template("memory_next")
            else:
                hint = template("memory_remaining", remaining=memory["remaining_messages"])
            percent = min(100, max(0, memory["fill_pct"]))
            bar, label = meter(percent)
            bottom["memory"] = template("memory", bar=bar, percent=label,
                                        hint=self._style(hint, "muted"), remembered=memory["remembered"],
                                        forgotten=forgotten)
        else:
            bar, _ = meter(0)
            bottom["memory"] = template("memory", bar=bar, percent="    —",
                                        hint=template("memory_unavailable"), remembered="—", forgotten="—")
        if admin and diagnostics_enabled and state.diagnostics:
            size = state.diagnostics.get("pt_bytes")
            steps = state.diagnostics.get("training_steps")
            bottom["diagnostics"] = template("diagnostics", size=size if size is not None else "—",
                                              steps=steps if steps is not None else "—")
        title = template("footer_title", name=APP_NAME, model=model if "model" in cfg.top and top["model"] else "")
        header = self._header({key: self._style(value, "muted") for key, value in top.items()}, width)
        return header, self._footer([bottom[key] for key in cfg.bottom if key in bottom], title.strip(" ·"), width)

    def _size(self) -> os.terminal_size:
        if self.output.isatty():
            try:
                return os.get_terminal_size(self.output.fileno())
            except (OSError, ValueError):
                pass
        return shutil.get_terminal_size(fallback=(100, 30))

    def _clear_panels(self, height: int) -> str:
        old_height, top, bottom = self._region
        rows = (*range(1, top + 1), *range(old_height - bottom + 1, old_height + 1))
        return "".join(f"\x1b[{row};1H\x1b[2K" for row in rows if row <= height)

    def _unpin(self) -> None:
        if self._region is None:
            return
        self.output.write(_SAVE + "\x1b[r" + self._clear_panels(self._size().lines) + _RESTORE)
        self.output.flush()
        self._region = None

    def show(self, state: UIState) -> None:
        width, height = self._size()
        header, footer = self.render(state, width - 1)
        top, bottom = len(header), len(footer)
        if (self.no_pin or not self._vt or not sys.stdin.isatty() or not (top or bottom)
                or height - top - bottom < 4):
            self._unpin()
            lines = tuple(header + footer)
            if lines and lines != self._last_inline:
                print(*lines, sep="\n", file=self.output, flush=True)
            self._last_inline = lines
            return

        region = height, top, bottom
        self._last_inline = None
        end = height - bottom
        restore = _RESTORE
        update = _SAVE
        if region != self._region:
            if self._region is None:
                update = "\n" * height
            else:
                old_height, _, old_bottom = self._region
                shift = f"\x1b[{bottom - old_bottom}S" if old_height == height and bottom > old_bottom else ""
                update = shift + "\x1b[r" + self._clear_panels(height)
            update += f"\x1b[{top + 1};{end}r"
            restore = f"\x1b[{end};1H"
            self._region = region
        for first, lines in ((1, header), (end + 1, footer)):
            update += "".join(f"\x1b[{row};1H\x1b[2K{line}" for row, line in enumerate(lines, first))
        self.output.write(update + restore)
        self.output.flush()

    def read(self) -> str:
        prompt = self.config.formats["prompt"]
        if self.color:
            prompt = self.config.colors["background"] + self.config.colors["accent"] + prompt + _RESET
        if self._vt and sys.stdin.isatty() and self.config.border:
            width = max(1, self._size().columns - 1)
            rule = self._rule(min(width, self.config.frame_width or width))
            print(rule, file=self.output)
            try:
                return input(prompt)
            finally:
                print(rule, file=self.output)
        return input(prompt)

    def write(self, text: str, *, reply: bool = False) -> None:
        if self._progress_line:
            print(file=self.output)
            self._progress_line = False
        safe = _ANSI.sub("", text)
        safe = "\n".join(_CONTROL.sub("", line.expandtabs(4)) for line in safe.split("\n"))
        if reply:
            body = safe.strip().replace("\n", "\n  ") or "(пустой ответ)"
            marker = self._style("● ", "accent") + (_RESET if self.color else "")
            safe = marker + body
        print(safe, file=self.output)

    def reconfigure(self, config: UIConfig) -> None:
        self._unpin()
        self.config = config
        self._last_inline = None

    def write_table(self, headings: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
        """Печатает таблицу в стандартной бело-синей палитре."""
        palette = UIConfig().colors
        records = [tuple(_plain(cell) for cell in row) for row in (headings, *rows)]
        widths = [max(map(vlen, column)) for column in zip(*records)]
        for index, row in enumerate(records):
            line = " │ ".join(cell + " " * (width - vlen(cell)) for cell, width in zip(row, widths))
            if self.color:
                foreground = palette["accent"] if index == 0 else palette["text"]
                line = f"{palette['background']}{foreground}{line}{_RESET}"
            print(line, file=self.output)

    def training_progress(self, step: int, total: int | None, loss: float) -> None:
        if total is None:
            line = f"Шаг {step} · loss {loss:.5f}"
        else:
            width = min(24, max(1, self._size().columns - 34))
            done = width * step // total
            white_blue = UIConfig().colors
            blue, white = (white_blue["bar_fill"], white_blue["text"]) if self.color else ("", "")
            reset = _RESET if self.color else ""
            bar = blue + "█" * done + white + "░" * (width - done)
            line = f"{bar} {step}/{total} · loss {loss:.5f}{reset}"
        if self._vt:
            print("\r\x1b[2K" + line, end="\n" if step == total else "", file=self.output, flush=True)
            self._progress_line = step != total
        else:
            print(line, file=self.output, flush=True)
