"""Модели семейства «Текущий ультрафлагман»."""

from config import FLAGSHIP_MODEL_ID, K, M

from .spec import Generation, ModelSpec


GENERATION = Generation(None, "Текущий ультрафлагман")

MODELS = (
    ModelSpec(
        id=FLAGSHIP_MODEL_ID,
        generation=GENERATION,
        parameters="~1 квадриллион (1Q)",
        context_tokens=10 * M,
        history_limit=512,
        max_tokens=128 * K,
        burn_rate=32.0,
        description="Текущий ультрафлагман линейки. Рассчитан на крайне длинные задачи, глубокое рассуждение и сохранение сводки длительного диалога.",
        context_open_ended=True,
        history_open_ended=True,
        auto_compress_history=True,
        is_flagship=True,
    ),
)
