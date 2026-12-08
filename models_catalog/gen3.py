"""Модели семейства «Первокурсник»."""

from config import K

from .spec import Generation, ModelSpec


GENERATION = Generation(3, "Первокурсник")

MODELS = (
    ModelSpec(
        id="v3.0-lite",
        generation=GENERATION,
        parameters="1.5B",
        context_tokens=2 * K,
        history_limit=4,
        max_tokens=512,
        burn_rate=0.5,
        description="Подходит для быстрых сводок и преобразований с заданным форматом.",
    ),
    ModelSpec(
        id="v3.0",
        generation=GENERATION,
        parameters="1.5B–2B",
        context_tokens=2 * K,
        history_limit=4,
        max_tokens=512,
        burn_rate=0.55,
        description="Объясняет базовые понятия и генерирует небольшие примеры.",
    ),
    ModelSpec(
        id="v3.1",
        generation=GENERATION,
        parameters="1.8B–2B",
        context_tokens=2 * K,
        history_limit=5,
        max_tokens=512,
        burn_rate=0.6,
        description="Лучше сохраняет ограничения задачи между репликами.",
    ),
    ModelSpec(
        id="v3.5",
        generation=GENERATION,
        parameters="2B–2.5B",
        context_tokens=4 * K,
        history_limit=5,
        max_tokens=768,
        burn_rate=0.65,
        description="Разбирает короткие фрагменты кода и сопоставляет небольшие тексты.",
    ),
    ModelSpec(
        id="v3.8",
        generation=GENERATION,
        parameters="2.5B–3B",
        context_tokens=4 * K,
        history_limit=6,
        max_tokens=K,
        burn_rate=0.7,
        description="Структурирует ответы по нескольким критериям и пишет развёрнутые примеры.",
    ),
)
