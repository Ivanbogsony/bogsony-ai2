"""Модели семейства «Картошка»."""

from .spec import Generation, ModelSpec


GENERATION = Generation(1, "Картошка")

MODELS = (
    ModelSpec(
        id="v1.0-trash",
        generation=GENERATION,
        parameters="1M–10M",
        context_tokens=64,
        history_limit=2,
        max_tokens=64,
        burn_rate=0.1,
        description="Распознаёт короткие шаблоны и продолжает простые фразы.",
    ),
    ModelSpec(
        id="v1.0",
        generation=GENERATION,
        parameters="10M–30M",
        context_tokens=128,
        history_limit=2,
        max_tokens=128,
        burn_rate=0.15,
        description="Отвечает кратко на простые запросы и завершает фразы.",
    ),
    ModelSpec(
        id="v1.5",
        generation=GENERATION,
        parameters="30M–50M",
        context_tokens=256,
        history_limit=2,
        max_tokens=128,
        burn_rate=0.2,
        description="Удерживает тему короткого диалога и перефразирует простые высказывания.",
    ),
)
