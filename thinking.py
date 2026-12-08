"""Профили локального мышления и автоматический выбор модели."""

from __future__ import annotations

import os
import re
from bisect import bisect_right
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from threading import RLock
from types import MappingProxyType
from typing import TYPE_CHECKING

from config import DEFAULT_THINKING_MODE, THINKING_MODES
from limits import QuotaExceeded, TokenUsage
from models_catalog import ModelCatalog, ModelSpec

if TYPE_CHECKING:
    import torch

    from engine import BogsonyGPT


@dataclass(frozen=True, slots=True)
class ThinkingProfile:
    token_limit: int | None
    draft_percent: int
    cpu_percent: int


PROFILES = MappingProxyType({
    1: ThinkingProfile(16, 0, 25),
    2: ThinkingProfile(24, 0, 40),
    3: ThinkingProfile(32, 0, 55),
    4: ThinkingProfile(128, 15, 70),
    5: ThinkingProfile(512, 20, 85),
    6: ThinkingProfile(2048, 25, 95),
    7: ThinkingProfile(None, 35, 100),
})

_FULL_EFFORT = re.compile(
    r"\bultra\s*\(\s*fast\s*\)|максимум\s+(?:мощности|вычислений)|"
    r"всю\s+(?:доступную\s+)?(?:вычислительную\s+)?мощность|"
    r"максимально\s+(?:глубоко|подробно)|\b(?:full compute|maximum effort)\b",
    re.IGNORECASE,
)
_TASK_SIGNALS = tuple(re.compile(pattern, re.IGNORECASE) for pattern in (
    r"\b(?:сравн\w*|сопостав\w*|альтернатив\w*|compar\w*|alternatives?)\b",
    r"\b(?:анализ\w*|проанализ\w*|исслед\w*|analy[sz]\w*|research)\b",
    r"\b(?:докаж\w*|доказательств\w*|гипотез\w*|proof|prove|hypothes\w*)\b",
    r"\b(?:спроектиру\w*|архитектур\w*|миграци\w*|рефактор\w*|architect\w*|migrat\w*|refactor\w*)\b",
    r"\b(?:реализуй|реализаци\w*|напиши\s+код|implement\w*|write\s+(?:the\s+)?code)\b",
    r"\b(?:проверь|тест\w*|регресси\w*|провер\w*|verify|tests?|regressions?)\b",
    r"\b(?:ограничени\w*|компромисс\w*|крайн\w*\s+случа\w*|constraints?|trade-?offs?|edge cases?)\b",
    r"\b(?:пошаг\w*|обосну\w*|детальн\w*|подробн\w*|step[ -]by[ -]step|justify|detailed)\b",
))
_GENERATION_TARGETS = (1, 2, 3, 5, 7, 9, 10)
_ROUTING_REPLY_TOKENS = (16, 24, 32, 128, 512, 2048, 4096)
_RESOURCE_LOCK = RLock()


def auto_think(prompt: str) -> int:
    """Оценивает объём, структуру и сложность русских и английских запросов."""
    if not isinstance(prompt, str):
        raise TypeError("Запрос должен быть строкой.")
    prompt = prompt.strip()
    if not prompt:
        return DEFAULT_THINKING_MODE
    if _FULL_EFFORT.search(prompt):
        return 7

    score = bisect_right((48, 180, 600, 1800, 6500, 20000), len(prompt))
    score += sum(bool(pattern.search(prompt)) for pattern in _TASK_SIGNALS)
    score += 2 if "```" in prompt else 0
    score += min(2, len(re.findall(r"(?m)^\s*(?:[-*]|\d+[.)])\s+\S", prompt)) // 2)
    return 1 + bisect_right((1, 2, 3, 5, 7, 10), score)


def auto_route(prompt: str, enabled_models: Iterable[str | ModelSpec], *, minimum_mode: int = 1) -> str:
    """Выбирает ID из переданных моделей каталога. Пустой список считается ошибкой."""
    if type(minimum_mode) is not int or minimum_mode not in PROFILES:
        raise ValueError("minimum_mode должен быть целым числом от 1 до 7.")
    mode = max(auto_think(prompt), minimum_mode)
    catalog = ModelCatalog()
    if isinstance(enabled_models, str):
        enabled_models = (enabled_models,)
    specs = [catalog.get_spec(item) if isinstance(item, str) else item for item in enabled_models]
    if not specs:
        raise ValueError("Для автоподбора нужна хотя бы одна подключённая модель.")

    input_tokens = len(prompt.encode("utf-8")) + 1
    reply_tokens = _ROUTING_REPLY_TOKENS[mode - 1]
    target_generation = _GENERATION_TARGETS[mode - 1]

    def rank(spec: ModelSpec) -> tuple:
        generation = 11 if spec.is_flagship else (spec.generation.number or 0)
        input_deficit = 0 if spec.context_open_ended else max(0, input_tokens - spec.context_tokens)
        reply_deficit = max(0, reply_tokens - spec.max_tokens)
        return (
            input_deficit, reply_deficit, max(0, target_generation - generation),
            -generation if mode == 7 else spec.burn_rate,
            -spec.burn_rate if mode == 7 else generation, spec.id,
        )

    return min(specs, key=rank).id


def thinking_device(mode: int, device: str | torch.device | None = None) -> torch.device:
    """Выбирает CUDA для режима 7 при её доступности либо указанное устройство."""
    import torch

    if device is None:
        device = "cuda" if mode == 7 and torch.cuda.is_available() else "cpu"
    return torch.device(device)


def generate_with_thinking(
    model: BogsonyGPT, prompt: str, mode: int | str = "auto", *,
    device: str | torch.device | None = None,
    on_usage: Callable[[TokenUsage], None] | None = None,
) -> str:
    """Генерирует ответ с выбранным профилем, используя бюджет движка и общего пула."""
    import torch

    if mode == "auto":
        mode = auto_think(prompt)
    if type(mode) is not int or mode not in PROFILES:
        raise ValueError("Режим мышления должен быть целым числом 1–7 или 'auto'.")
    profile = PROFILES[mode]
    available_cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    with _RESOURCE_LOCK:
        # Настройка PyTorch действует на весь процесс. Восстанавливаем её после запроса.
        previous_threads = torch.get_num_threads()
        original_device = model.device
        target = thinking_device(mode, device) if device is not None or mode == 7 else original_device
        threads = max(1, (available_cpus * profile.cpu_percent + 99) // 100)
        if mode != 7:
            threads = min(threads, previous_threads)

        max_tokens = model.spec.max_tokens
        if profile.token_limit is not None:
            max_tokens = min(max_tokens, profile.token_limit)
        input_cost = TokenUsage(len(model.tokenizer.encode(prompt, bos=True))).effective_cost(model.spec)
        step_cost = TokenUsage(output_tokens=1).effective_cost(model.spec)
        for window in model._usage_pool.status().windows:
            max_tokens = min(max_tokens, int((window.capacity - window.used - input_cost) // step_cost))
        if max_tokens < 1:
            raise QuotaExceeded("В общем пуле недостаточно остатка на вход и ответ.")
        try:
            if threads != previous_threads:
                torch.set_num_threads(threads)
            if target != original_device:
                model.to(target)
            options = {"on_usage": on_usage} if on_usage is not None else {}
            return model.generate(
                prompt, max_new_tokens=max_tokens, draft_tokens=max_tokens * profile.draft_percent // 100, **options,
            )
        finally:
            try:
                if model.device != original_device:
                    model.to(original_device)
            finally:
                if threads != previous_threads:
                    torch.set_num_threads(previous_threads)
