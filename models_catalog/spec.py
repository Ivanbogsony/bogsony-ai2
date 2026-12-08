"""Спецификации каталога и окно истории сообщений."""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from config import HISTORY_SUMMARY_CHARS


@dataclass(frozen=True, slots=True)
class Generation:
    number: int | None
    label: str


@dataclass(frozen=True, slots=True)
class HistoryMessage:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class HistoryWindow:
    messages: tuple[HistoryMessage, ...]
    summary: str = ""


HistorySummarizer = Callable[[str, Sequence[HistoryMessage]], str]


@dataclass(frozen=True, slots=True)
class ModelSpec:
    id: str
    generation: Generation
    parameters: str
    context_tokens: int
    history_limit: int
    max_tokens: int
    burn_rate: float
    description: str
    context_min_tokens: int | None = None
    context_open_ended: bool = False
    history_open_ended: bool = False
    auto_compress_history: bool = False
    is_flagship: bool = False

    def limit_history(
        self,
        messages: Sequence[HistoryMessage],
        *,
        previous_summary: str = "",
        summarizer: HistorySummarizer | None = None,
    ) -> HistoryWindow:
        """Оставляет последние сообщения и при необходимости обновляет сводку.

        Для следующего вызова передайте messages из окна вместе с новыми
        сообщениями, а summary передайте как previous_summary.
        """
        overflow = max(0, len(messages) - self.history_limit)
        recent = tuple(messages[overflow:])
        if not self.auto_compress_history:
            return HistoryWindow(recent)
        summary = previous_summary
        if overflow:
            compress = summarizer or _extract_summary
            summary = compress(previous_summary, messages[:overflow])
        return HistoryWindow(recent, summary[-HISTORY_SUMMARY_CHARS:])


def _extract_summary(previous: str, expired: Sequence[HistoryMessage]) -> str:
    """Хранит роли и короткие фрагменты последних вытесненных сообщений."""
    lines = deque(previous[-HISTORY_SUMMARY_CHARS:].splitlines())
    length = sum(len(line) + 1 for line in lines)
    for message in expired:
        snippet = " ".join(message.content[:240].split())
        if len(message.content) > 240:
            snippet += "…"
        line = f"{message.role[:32]}: {snippet}"
        lines.append(line)
        length += len(line) + 1
        while length > HISTORY_SUMMARY_CHARS + 1:
            length -= len(lines.popleft()) + 1
    return "\n".join(lines)
