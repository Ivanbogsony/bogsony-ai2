"""Модели семейства «Джун»."""

from config import K

from .spec import Generation, ModelSpec


GENERATION = Generation(5, "Джун")

MODELS = (
    ModelSpec(
        id="v5.0-mini",
        generation=GENERATION,
        parameters="7B",
        context_tokens=16 * K,
        history_limit=8,
        max_tokens=2 * K,
        burn_rate=1.3,
        description="Решает типовые задачи разработки и составляет краткие планы.",
        context_min_tokens=8 * K,
    ),
    ModelSpec(
        id="v5.0",
        generation=GENERATION,
        parameters="7B–8B",
        context_tokens=16 * K,
        history_limit=8,
        max_tokens=2 * K,
        burn_rate=1.4,
        description="Разбирает функции и небольшие модули в контексте проекта.",
    ),
    ModelSpec(
        id="v5.1",
        generation=GENERATION,
        parameters="8B",
        context_tokens=16 * K,
        history_limit=8,
        max_tokens=2 * K,
        burn_rate=1.5,
        description="Составляет проверки для типовых сценариев и объясняет диагностику.",
    ),
    ModelSpec(
        id="v5.5",
        generation=GENERATION,
        parameters="8B–10B",
        context_tokens=16 * K,
        history_limit=8,
        max_tokens=3 * K,
        burn_rate=1.65,
        description="Поддерживает многошаговый разбор задач и структурированные отчёты.",
    ),
    ModelSpec(
        id="v5.8",
        generation=GENERATION,
        parameters="10B–12B",
        context_tokens=16 * K,
        history_limit=8,
        max_tokens=4 * K,
        burn_rate=1.8,
        description="Сопоставляет несколько файлов и описывает согласованные изменения.",
    ),
)
