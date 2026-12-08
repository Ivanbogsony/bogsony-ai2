"""Модели семейства «Босс / Frontier»."""

from config import K, M

from .spec import Generation, ModelSpec


GENERATION = Generation(10, "Босс / Frontier")

MODELS = (
    ModelSpec(
        id="vX-pro",
        generation=GENERATION,
        parameters="триллионный MoE",
        context_tokens=M,
        history_limit=64,
        max_tokens=32 * K,
        burn_rate=16.0,
        description="Ориентирован на анализ больших систем и практические решения в длинных сессиях.",
        context_open_ended=True,
        auto_compress_history=True,
    ),
    ModelSpec(
        id="vX-think",
        generation=GENERATION,
        parameters="триллионный MoE+RL",
        context_tokens=M,
        history_limit=100,
        max_tokens=32 * K,
        burn_rate=20.0,
        description="Ориентирован на глубокую проверку гипотез, ограничений и альтернатив.",
        context_open_ended=True,
        auto_compress_history=True,
    ),
    ModelSpec(
        id="vX-ultra",
        generation=GENERATION,
        parameters="триллионный MoE+RL",
        context_tokens=M,
        history_limit=128,
        max_tokens=32 * K,
        burn_rate=24.0,
        description="Ориентирован на самые сложные проекты Frontier и продолжительное многошаговое рассуждение.",
        context_open_ended=True,
        auto_compress_history=True,
    ),
)
