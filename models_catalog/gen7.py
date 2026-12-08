"""Модели семейства «Мидл»."""

from config import K

from .spec import Generation, ModelSpec


GENERATION = Generation(7, "Мидл")

MODELS = (
    ModelSpec(
        id="v7.0-lite",
        generation=GENERATION,
        parameters="~30B",
        context_tokens=64 * K,
        history_limit=12,
        max_tokens=4 * K,
        burn_rate=3.0,
        description="Быстро обобщает крупные документы и связывает основные выводы.",
        context_min_tokens=32 * K,
    ),
    ModelSpec(
        id="v7.0",
        generation=GENERATION,
        parameters="~32B",
        context_tokens=64 * K,
        history_limit=12,
        max_tokens=8 * K,
        burn_rate=3.4,
        description="Планирует реализацию сложных задач и оценивает технические компромиссы.",
    ),
    ModelSpec(
        id="v7.1",
        generation=GENERATION,
        parameters="~32B–35B",
        context_tokens=64 * K,
        history_limit=12,
        max_tokens=8 * K,
        burn_rate=3.8,
        description="Сопоставляет требования, реализацию и покрытие проверками.",
    ),
    ModelSpec(
        id="v7.5",
        generation=GENERATION,
        parameters="~35B–40B",
        context_tokens=64 * K,
        history_limit=15,
        max_tokens=8 * K,
        burn_rate=4.2,
        description="Проводит ревью нескольких компонентов и удерживает решения из предыдущих обсуждений.",
    ),
    ModelSpec(
        id="v7.8",
        generation=GENERATION,
        parameters="~40B",
        context_tokens=64 * K,
        history_limit=15,
        max_tokens=8 * K,
        burn_rate=4.6,
        description="Проектирует рефакторинги и выявляет системные зависимости.",
    ),
)
