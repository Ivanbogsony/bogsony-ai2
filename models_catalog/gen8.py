"""Модели семейства «Старший мидл»."""

from config import K

from .spec import Generation, ModelSpec


GENERATION = Generation(8, "Старший мидл")

MODELS = (
    ModelSpec(
        id="v8.0-lite",
        generation=GENERATION,
        parameters="~70B",
        context_tokens=128 * K,
        history_limit=15,
        max_tokens=8 * K,
        burn_rate=5.0,
        description="Сжимает большой исходный материал в обзор с приоритетными выводами.",
        context_min_tokens=64 * K,
    ),
    ModelSpec(
        id="v8.0",
        generation=GENERATION,
        parameters="70B+",
        context_tokens=128 * K,
        history_limit=15,
        max_tokens=16 * K,
        burn_rate=5.6,
        description="Ведёт длинный анализ и связывает требования с архитектурными решениями.",
    ),
    ModelSpec(
        id="v8.1",
        generation=GENERATION,
        parameters="70B+",
        context_tokens=128 * K,
        history_limit=15,
        max_tokens=16 * K,
        burn_rate=6.2,
        description="Согласует рекомендации между документами и компонентами системы.",
    ),
    ModelSpec(
        id="v8.5",
        generation=GENERATION,
        parameters="крупный Mid/MoE",
        context_tokens=128 * K,
        history_limit=20,
        max_tokens=16 * K,
        burn_rate=7.0,
        description="Поддерживает многотемные задачи с большим числом взаимосвязанных условий.",
    ),
    ModelSpec(
        id="v8.8",
        generation=GENERATION,
        parameters="крупный Mid/MoE",
        context_tokens=128 * K,
        history_limit=20,
        max_tokens=16 * K,
        burn_rate=7.8,
        description="Разбирает сложные системы и выявляет несогласованные предположения.",
    ),
)
