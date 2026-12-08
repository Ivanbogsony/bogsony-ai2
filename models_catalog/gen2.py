"""Модели семейства «Троечник»."""

from config import K

from .spec import Generation, ModelSpec


GENERATION = Generation(2, "Троечник")

MODELS = (
    ModelSpec(
        id="v2.0-trash",
        generation=GENERATION,
        parameters="300M–500M",
        context_tokens=K,
        history_limit=3,
        max_tokens=256,
        burn_rate=0.25,
        description="Извлекает явные факты из короткого текста и выполняет одношаговые команды.",
    ),
    ModelSpec(
        id="v2.0",
        generation=GENERATION,
        parameters="500M–1B",
        context_tokens=K,
        history_limit=4,
        max_tokens=256,
        burn_rate=0.3,
        description="Обрабатывает короткие инструкции и даёт простые пояснения.",
    ),
    ModelSpec(
        id="v2.1",
        generation=GENERATION,
        parameters="700M–1B",
        context_tokens=K,
        history_limit=4,
        max_tokens=256,
        burn_rate=0.35,
        description="Устойчивее соблюдает формат ответа при небольшом числе условий.",
    ),
    ModelSpec(
        id="v2.5",
        generation=GENERATION,
        parameters="1B–1.2B",
        context_tokens=2 * K,
        history_limit=4,
        max_tokens=384,
        burn_rate=0.4,
        description="Пишет связные абзацы и обобщает небольшие фрагменты текста.",
    ),
    ModelSpec(
        id="v2.8",
        generation=GENERATION,
        parameters="1.2B–1.5B",
        context_tokens=2 * K,
        history_limit=4,
        max_tokens=512,
        burn_rate=0.45,
        description="Следует нескольким последовательным шагам в простых задачах.",
    ),
)
