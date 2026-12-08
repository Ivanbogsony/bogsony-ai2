"""Единый пул расхода для всех моделей в каталоге данных приложения."""

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import NamedTemporaryFile

from config import PATHS, AppPaths, file_lock, read_config_object
from models_catalog import ModelSpec
from security import ADMIN_SESSION, AdminSession


DEFAULT_FIVE_HOUR_LIMIT = 100_000
DEFAULT_WEEKLY_LIMIT = 1_000_000
_WINDOWS = (
    ("5h", "5 часов", timedelta(hours=5)),
    ("7d", "7 дней", timedelta(days=7)),
)
_ZERO = Decimal(0)


class QuotaExceeded(RuntimeError):
    """В одном из окон недостаточно остатка для запроса."""


@dataclass(frozen=True, slots=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0

    def __post_init__(self) -> None:
        for value in (self.input_tokens, self.output_tokens, self.thinking_tokens):
            if type(value) is not int or value < 0:
                raise ValueError("Число токенов должно быть неотрицательным целым числом.")

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.thinking_tokens

    def effective_cost(self, spec: ModelSpec) -> Decimal:
        burn_rate = Decimal(str(spec.burn_rate))
        if not burn_rate.is_finite() or burn_rate <= 0:
            raise ValueError("Коэффициент burn_rate должен быть конечным и положительным.")
        weighted = self.input_tokens + 4 * (self.output_tokens + self.thinking_tokens)
        return weighted * burn_rate


@dataclass(frozen=True, slots=True)
class WindowStatus:
    label: str
    capacity: int
    used: Decimal
    reset_at: datetime | None
    remaining: timedelta | None

    @property
    def fill_percent(self) -> Decimal:
        return self.used * 100 / self.capacity


@dataclass(frozen=True, slots=True)
class UsageStatus:
    total_tokens: int
    windows: tuple[WindowStatus, ...] = ()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class UsagePool:
    def __init__(
        self,
        paths: AppPaths = PATHS,
        *,
        five_hour_limit: int = DEFAULT_FIVE_HOUR_LIMIT,
        weekly_limit: int = DEFAULT_WEEKLY_LIMIT,
        admin_session: AdminSession = ADMIN_SESSION,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        for capacity in (five_hour_limit, weekly_limit):
            if type(capacity) is not int or capacity <= 0:
                raise ValueError("Ёмкость окна должна быть положительным целым числом.")
        self._capacities = (five_hour_limit, weekly_limit)
        self._admin_session = admin_session
        self._clock = clock
        self._path = paths.usage_file
        self._lock = paths.root / ".usage.lock"

    def status(self) -> UsageStatus:
        with file_lock(self._lock):
            state = self._read()
            if self._admin_session.admin_mode:
                return UsageStatus(state["total_tokens"])

            now = self._clock()
            windows = []
            for (key, label, _), capacity in zip(_WINDOWS, self._capacities):
                used, reset = self._window(state, key, now)
                windows.append(WindowStatus(label, capacity, used, reset, reset - now if reset else None))
            return UsageStatus(state["total_tokens"], tuple(windows))

    def record_usage(self, spec: ModelSpec, usage: TokenUsage) -> None:
        """Атомарно учитывает известный расход в обоих окнах и общем счётчике."""
        cost = _ZERO if self._admin_session.admin_mode else usage.effective_cost(spec)
        self._debit(cost, usage.total_tokens)

    def reset_windows(self) -> None:
        """Сбрасывает окна расхода, сохраняя общий счётчик токенов."""
        self._admin_session.require_admin()
        with file_lock(self._lock):
            self._admin_session.require_admin()
            state = self._read()
            state["windows"] = {}
            self._write(state)

    @contextmanager
    def reserve(self, spec: ModelSpec, maximum: TokenUsage) -> Iterator[Callable[[TokenUsage], None]]:
        """Резервирует верхнюю оценку и возвращает остаток после учёта факта.

        Передайте фактический расход полученной функции, в том числе при
        частично выполненном запросе. Расход относится к окнам начала запроса.
        """
        admin_mode = self._admin_session.admin_mode
        reserved = _ZERO if admin_mode else maximum.effective_cost(spec)
        resets = self._debit(reserved, 0)
        actual_cost = _ZERO
        total_tokens = 0

        def record(usage: TokenUsage) -> None:
            nonlocal actual_cost, total_tokens
            cost = _ZERO if admin_mode else usage.effective_cost(spec)
            if cost > reserved:
                raise ValueError("Фактический расход выше резерва запроса.")
            actual_cost = cost
            total_tokens = usage.total_tokens

        try:
            yield record
        finally:
            refund = reserved - actual_cost
            if refund or total_tokens:
                with file_lock(self._lock):
                    state = self._read()
                    now = self._clock()
                    for key, original_reset in resets.items():
                        used, reset = self._window(state, key, now)
                        if reset == original_reset and refund:
                            if used == refund:
                                del state["windows"][key]
                            else:
                                state["windows"][key]["used"] = str(used - refund)
                    state["total_tokens"] += total_tokens
                    self._write(state)

    def _debit(self, cost: Decimal, total_tokens: int) -> dict[str, datetime]:
        resets = {}
        if not (cost or total_tokens):
            return resets

        with file_lock(self._lock):
            state = self._read()
            if cost:
                now = self._clock()
                for (key, label, duration), capacity in zip(_WINDOWS, self._capacities):
                    used, reset = self._window(state, key, now)
                    if used + cost > capacity:
                        raise QuotaExceeded(f"В общем пуле недостаточно остатка на запрос ({label}).")
                    reset = reset or now + duration
                    state["windows"][key] = {"used": str(used + cost), "reset_at": reset.isoformat()}
                    resets[key] = reset
            state["total_tokens"] += total_tokens
            self._write(state)
        return resets

    @staticmethod
    def _window(state: dict, key: str, now: datetime) -> tuple[Decimal, datetime | None]:
        if key not in state["windows"]:
            return _ZERO, None
        window = state["windows"][key]
        try:
            used = Decimal(window["used"])
            reset = datetime.fromisoformat(window["reset_at"])
            if not used.is_finite() or used < 0 or reset.utcoffset() != timedelta(0):
                raise ValueError
        except (InvalidOperation, KeyError, TypeError, ValueError) as error:
            raise ValueError("Повреждены данные учёта расхода в usage.json.") from error
        if reset <= now:
            return _ZERO, None
        return used, reset

    def _read(self) -> dict:
        state = read_config_object(self._path)
        if not state:
            return {"total_tokens": 0, "windows": {}}
        if (
            not isinstance(state, dict)
            or type(state.get("total_tokens")) is not int
            or state["total_tokens"] < 0
            or not isinstance(state.get("windows"), dict)
        ):
            raise ValueError("Повреждены данные учёта расхода в usage.json.")
        return state

    def _write(self, state: dict) -> None:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self._path.parent, suffix=".tmp", delete=False,
        ) as output:
            temporary_path = Path(output.name)
            try:
                json.dump(state, output, ensure_ascii=False, indent=2)
                output.write("\n")
                output.close()
                os.replace(temporary_path, self._path)
            finally:
                output.close()
                temporary_path.unlink(missing_ok=True)
