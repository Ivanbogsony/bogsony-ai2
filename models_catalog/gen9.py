"""Модели семейства «Пред-сеньор»."""

from config import K

from .spec import Generation, ModelSpec


GENERATION = Generation(9, "Пред-сеньор")

MODELS = (
    ModelSpec(
        id="v9.0-pro",
        generation=GENERATION,
        parameters="сотни млрд MoE",
        context_tokens=200 * K,
        history_limit=25,
        max_tokens=16 * K,
        burn_rate=9.0,
        description="Ориентирован на системное проектирование и анализ длинных документов.",
    ),
    ModelSpec(
        id="v9.0-think",
        generation=GENERATION,
        parameters="сотни млрд MoE",
        context_tokens=200 * K,
        history_limit=25,
        max_tokens=16 * K,
        burn_rate=10.0,
        description="Ориентирован на многошаговое рассуждение и проверку сложных гипотез.",
    ),
    ModelSpec(
        id="v9.1",
        generation=GENERATION,
        parameters="сотни млрд MoE",
        context_tokens=256 * K,
        history_limit=25,
        max_tokens=16 * K,
        burn_rate=11.0,
        description="Сопоставляет источники в длинном контексте и формирует целостные выводы.",
    ),
    ModelSpec(
        id="v9.5",
        generation=GENERATION,
        parameters="сотни млрд MoE",
        context_tokens=500 * K,
        history_limit=40,
        max_tokens=16 * K,
        burn_rate=12.5,
        description="Поддерживает длительную работу над системой со сводкой прошлых решений.",
        auto_compress_history=True,
    ),
    ModelSpec(
        id="v9.8-max",
        generation=GENERATION,
        parameters="сотни млрд MoE",
        context_tokens=500 * K,
        history_limit=50,
        max_tokens=32 * K,
        burn_rate=14.0,
        description="Разбирает комплексные сценарии и составляет расширенные планы изменений.",
        auto_compress_history=True,
    ),
)
