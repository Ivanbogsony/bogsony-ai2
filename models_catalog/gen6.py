"""Модели семейства «Уверенный джун»."""

from config import K

from .spec import Generation, ModelSpec


GENERATION = Generation(6, "Уверенный джун")

MODELS = (
    ModelSpec(
        id="v6.0-mini",
        generation=GENERATION,
        parameters="14B",
        context_tokens=32 * K,
        history_limit=10,
        max_tokens=2 * K,
        burn_rate=2.0,
        description="Быстро ориентируется в документации и связанных участках кода.",
        context_min_tokens=16 * K,
    ),
    ModelSpec(
        id="v6.0",
        generation=GENERATION,
        parameters="14B–16B",
        context_tokens=32 * K,
        history_limit=10,
        max_tokens=4 * K,
        burn_rate=2.2,
        description="Планирует многошаговые изменения с учётом зависимостей.",
    ),
    ModelSpec(
        id="v6.1",
        generation=GENERATION,
        parameters="16B",
        context_tokens=32 * K,
        history_limit=10,
        max_tokens=4 * K,
        burn_rate=2.4,
        description="Поддерживает последовательную диагностику и проверяет итоговые условия.",
    ),
    ModelSpec(
        id="v6.5",
        generation=GENERATION,
        parameters="16B–20B",
        context_tokens=32 * K,
        history_limit=10,
        max_tokens=4 * K,
        burn_rate=2.6,
        description="Разбирает многофайловые задачи и обосновывает проектные решения.",
    ),
    ModelSpec(
        id="v6.8",
        generation=GENERATION,
        parameters="20B–24B",
        context_tokens=32 * K,
        history_limit=10,
        max_tokens=4 * K,
        burn_rate=2.8,
        description="Учитывает взаимодействия модулей и предлагает проверки на регрессии.",
    ),
)
