"""Модели семейства «Стажёр»."""

from config import K

from .spec import Generation, ModelSpec


GENERATION = Generation(4, "Стажёр")

MODELS = (
    ModelSpec(
        id="v4.0-lite",
        generation=GENERATION,
        parameters="4B",
        context_tokens=8 * K,
        history_limit=6,
        max_tokens=K,
        burn_rate=0.8,
        description="Извлекает информацию из нескольких фрагментов и даёт короткие сводки.",
        context_min_tokens=4 * K,
    ),
    ModelSpec(
        id="v4.0",
        generation=GENERATION,
        parameters="4B–5B",
        context_tokens=8 * K,
        history_limit=6,
        max_tokens=K,
        burn_rate=0.9,
        description="Пишет небольшие функции и объясняет типовые ошибки в коде.",
    ),
    ModelSpec(
        id="v4.1",
        generation=GENERATION,
        parameters="5B",
        context_tokens=8 * K,
        history_limit=6,
        max_tokens=K,
        burn_rate=1.0,
        description="Последовательно выполняет инструкции с несколькими ограничениями.",
    ),
    ModelSpec(
        id="v4.5",
        generation=GENERATION,
        parameters="5B–6B",
        context_tokens=8 * K,
        history_limit=6,
        max_tokens=3 * K // 2,
        burn_rate=1.1,
        description="Анализирует связанные фрагменты кода и предлагает локальные исправления.",
    ),
    ModelSpec(
        id="v4.8",
        generation=GENERATION,
        parameters="6B–7B",
        context_tokens=8 * K,
        history_limit=6,
        max_tokens=2 * K,
        burn_rate=1.2,
        description="Сопоставляет несколько реализаций и описывает граничные случаи.",
    ),
)
