"""Ручная модерация диалогов, A/B-выбор и дообучение локальных весов."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from config import PATHS, AppPaths, append_training_jsonl, file_lock, read_jsonl, utc_timestamp
from extras import QualityJudge, TopicGuard
from models_catalog import ModelCatalog
from security import ADMIN_SESSION
from web_tools import WebTools

if TYPE_CHECKING:
    import torch
    from torch import Tensor

    from engine import BogsonyGPT


_CHAT_QUEUE = "chat_staging.jsonl"
_CHAT_DATA = "user_experience.jsonl"
_AB_QUEUE = "ab_staging.jsonl"
_PREFERENCES = "preferences.jsonl"
_ACCEPTED = ("approved", "edited")
DEFAULT_LR = 1e-5
MAX_LR = 1e-4


def _lock(paths: AppPaths) -> Path:
    return paths.root / ".self_learn.lock"


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} должен содержать непустой текст.")
    return value


def _edited_pair(value) -> tuple[str, str]:
    if isinstance(value, dict):
        return _text(value.get("prompt"), "prompt"), _text(value.get("answer"), "answer")
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return _text(value[0], "prompt"), _text(value[1], "answer")
    raise ValueError("Для edit передайте (prompt, answer) или объект с полями prompt и answer.")


def stage_chat(prompt: str, answer: str, *, paths: AppPaths = PATHS) -> dict:
    """Ставит одну пару сообщений в очередь ручной проверки."""
    ADMIN_SESSION.require_admin()
    prompt, answer = _text(prompt, "prompt"), _text(answer, "answer")
    guard = TopicGuard(paths)
    if not guard.allows(prompt, answer):
        raise ValueError("Пара чата заблокирована правилами тем.")
    tags = QualityJudge().require(prompt, answer)
    record = {
        "id": uuid4().hex, "status": "pending", "created_at": utc_timestamp(),
        "prompt": prompt, "answer": answer, "tags": tags,
    }
    with file_lock(_lock(paths)):
        ADMIN_SESSION.require_admin()
        append_training_jsonl(paths.root / _CHAT_QUEUE, [record])
    return record


def _pending(paths: AppPaths) -> list[dict]:
    closed = {row["id"] for row in read_jsonl(paths.root / _CHAT_DATA)}
    pending = {}
    for row in read_jsonl(paths.root / _CHAT_QUEUE):
        identifier = row["id"]
        if row.get("status") == "rejected":
            closed.add(identifier)
            pending.pop(identifier, None)
        elif row.get("status") == "pending" and identifier not in closed:
            pending[identifier] = row
    return [{**row, "index": index} for index, row in enumerate(pending.values())]


def list_pending(limit: int | None = 10, *, paths: AppPaths = PATHS) -> list[dict]:
    """Показывает очередь в порядке поступления с индексами от нуля."""
    ADMIN_SESSION.require_admin()
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("limit должен быть неотрицательным целым числом.")
    guard = TopicGuard(paths)
    with file_lock(_lock(paths)):
        return [row for row in _pending(paths) if guard.allows(row["prompt"], row["answer"])][:limit]


def _decide_many(
    indices: Iterable[int | str], action: str, replacement: tuple[str, str] | None, paths: AppPaths,
) -> list[dict]:
    with file_lock(_lock(paths)):
        ADMIN_SESSION.require_admin()
        pending = _pending(paths)
        by_id = {row["id"]: row for row in pending}
        selected = {}
        for key in indices:
            if type(key) is int and 0 <= key < len(pending):
                row = pending[key]
            elif isinstance(key, str):
                row = by_id.get(key)
            else:
                row = None
            if row is None:
                raise ValueError(f"В очереди нет записи {key!r}.")
            selected[row["id"]] = row

        status = {"approve": "approved", "reject": "rejected", "edit": "edited"}[action]
        decided_at = utc_timestamp()
        decisions = []
        guard = TopicGuard(paths)
        judge = QualityJudge()
        for row in selected.values():
            row.pop("index")
            row.update(status=status, decided_at=decided_at)
            if replacement is not None:
                row["prompt"], row["answer"] = replacement
            allowed = guard.allows(row["prompt"], row["answer"])
            if action != "reject":
                if not allowed:
                    raise ValueError("Пара чата заблокирована правилами тем.")
                row["tags"] = judge.require(row["prompt"], row["answer"])
            elif not allowed:
                row = {key: row[key] for key in ("id", "status", "decided_at")}
            decisions.append(row)

        ADMIN_SESSION.require_admin()
        if action == "reject":
            append_training_jsonl(paths.root / _CHAT_QUEUE, [
                {"id": row["id"], "status": status, "decided_at": decided_at} for row in decisions
            ])
        else:
            append_training_jsonl(paths.root / _CHAT_DATA, decisions)
        return decisions


def decide(index_or_id: int | str, action: str, edited_pair=None, *, paths: AppPaths = PATHS) -> dict:
    """Одобряет, отклоняет или одобряет исправленную пару."""
    ADMIN_SESSION.require_admin()
    if action not in ("approve", "reject", "edit"):
        raise ValueError("Выберите approve, reject или edit.")
    if action != "edit" and edited_pair is not None:
        raise ValueError("Исправленная пара передаётся только для edit.")
    replacement = _edited_pair(edited_pair) if action == "edit" else None
    return _decide_many([index_or_id], action, replacement, paths)[0]


def bulk_decide(indices: Iterable[int | str], action: str, *, paths: AppPaths = PATHS) -> list[dict]:
    """Применяет approve или reject к индексам и ID одного снимка очереди."""
    ADMIN_SESSION.require_admin()
    if action not in ("approve", "reject"):
        raise ValueError("Для пакетного решения выберите approve или reject.")
    if isinstance(indices, (str, bytes)):
        raise ValueError("Передайте список индексов или ID.")
    return _decide_many(indices, action, None, paths)


def generate_ab_pair(
    model_name: str, prompt: str, *, max_new_tokens: int = 32,
    device: str | torch.device = "cpu", paths: AppPaths = PATHS,
) -> dict:
    """Генерирует два разных ответа. ID пары можно использовать в другом сеансе."""
    ADMIN_SESSION.require_admin()
    from engine import load_model

    prompt = _text(prompt, "prompt")
    TopicGuard(paths).check_request(prompt)
    model = load_model(model_name, device=device, paths=paths)
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= model.spec.max_tokens:
        raise ValueError(f"max_new_tokens должен лежать в диапазоне 1–{model.spec.max_tokens}.")

    answers = []
    for temperature in (0.8, 1.15):
        for _ in range(3):
            ADMIN_SESSION.require_admin()
            candidate = model.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature)
            if candidate.strip() and all(candidate.strip() != answer.strip() for answer in answers):
                answers.append(candidate)
                break
        else:
            raise RuntimeError("Модель не смогла сгенерировать два разных непустых ответа.")

    pair = {
        "id": uuid4().hex, "status": "pending", "created_at": utc_timestamp(),
        "model_id": model.spec.id, "prompt": prompt, "A": answers[0], "B": answers[1],
    }
    with file_lock(_lock(paths)):
        ADMIN_SESSION.require_admin()
        append_training_jsonl(paths.root / _AB_QUEUE, [pair])
    return pair


def choose_pair(pair_id: str, choice: str, *, paths: AppPaths = PATHS) -> dict:
    """Фиксирует выбор A, B или reject. Повтор того же решения безопасен."""
    ADMIN_SESSION.require_admin()
    pair_id = _text(pair_id, "pair_id")
    choice = _text(choice, "choice").strip().upper()
    if choice not in ("A", "B", "REJECT"):
        raise ValueError("Выберите A, B или reject.")
    if choice == "REJECT":
        choice = "reject"

    guard = TopicGuard(paths)
    with file_lock(_lock(paths)):
        target = paths.root / _PREFERENCES
        for previous in read_jsonl(target):
            if previous["id"] == pair_id:
                if previous.get("choice") == choice:
                    if guard.allows(previous["prompt"], previous["A"], previous["B"]):
                        return previous
                    return {key: previous[key] for key in ("id", "status", "choice")}
                raise ValueError("Решение по этой паре уже сохранено.")
        pair = next((row for row in read_jsonl(paths.root / _AB_QUEUE) if row["id"] == pair_id), None)
        if pair is None:
            raise ValueError(f"Пара {pair_id!r} отсутствует в очереди A/B.")
        allowed = guard.allows(pair["prompt"], pair["A"], pair["B"])
        if not allowed and choice != "reject":
            raise ValueError("Пара A/B заблокирована правилами тем.")
        decision = {
            **pair, "choice": choice, "decided_at": utc_timestamp(),
            "status": "rejected" if choice == "reject" else "approved",
        }
        ADMIN_SESSION.require_admin()
        if not allowed:
            decision = {key: decision[key] for key in ("id", "status", "choice", "decided_at")}
        append_training_jsonl(target, [decision])
        return decision


def _examples(source: str, paths: AppPaths) -> list:
    if source == "web":
        return WebTools(paths).approved_texts()
    path = paths.root / (_CHAT_DATA if source == "chat" else _PREFERENCES)
    with file_lock(_lock(paths)):
        rows = [row for row in read_jsonl(path) if row.get("status") in _ACCEPTED]
    guard = TopicGuard(paths)
    if source == "chat":
        pairs = [_edited_pair(row) for row in rows]
        return [pair for pair in pairs if guard.allows(*pair)]
    examples = []
    for row in rows:
        choice = row.get("choice")
        if choice not in ("A", "B"):
            raise ValueError(f"Некорректный выбор A/B в записи {row['id']}.")
        other = "B" if choice == "A" else "A"
        example = (_text(row.get("prompt"), "prompt"), _text(row.get(choice), choice),
                   _text(row.get(other), other))
        if guard.allows(*example):
            examples.append(example)
    return examples


def approved_sft_pairs(paths: AppPaths = PATHS) -> list[tuple[str, str]]:
    """Возвращает прошедшие модерацию диалоги и победителей A/B для SFT."""
    ADMIN_SESSION.require_admin()
    return _examples("chat", paths) + [(prompt, chosen) for prompt, chosen, _ in _examples("ab", paths)]


def _answer_batches(model: BogsonyGPT, pairs, batch_size: int):
    """Передаёт запрос как контекст и маскирует его в целевых токенах."""
    import torch
    from torch.nn.utils.rnn import pad_sequence

    tokenizer = model.tokenizer
    block_size = model.config.block_size
    stride = max(1, block_size // 2)

    def windows():
        for prompt, answer in pairs:
            prefix = tokenizer.encode(prompt, bos=True)
            tokens = prefix + tokenizer.encode(answer, eos=True)
            for first in range(len(prefix), len(tokens), stride):
                end = min(first + stride, len(tokens))
                start = max(0, end - 1 - block_size)
                inputs = tokens[start:end - 1]
                targets = [tokenizer.pad_id] * (first - start - 1) + tokens[first:end]
                yield torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long), end - first

    stream = windows()
    while batch := list(islice(stream, batch_size)):
        inputs, targets, counts = zip(*batch)
        yield (
            pad_sequence(inputs, batch_first=True, padding_value=tokenizer.pad_id).to(model.device),
            pad_sequence(targets, batch_first=True, padding_value=tokenizer.pad_id).to(model.device),
            sum(counts),
        )


def _loss(model: BogsonyGPT, inputs: Tensor, targets: Tensor) -> Tensor:
    _, loss = model(inputs, targets)
    assert loss is not None
    return loss


def _answer_loss(model: BogsonyGPT, prompt: str, answer: str, batch_size: int) -> Tensor:
    total = model.token_embedding.weight.new_zeros(())
    count = 0
    for inputs, targets, tokens in _answer_batches(model, [(prompt, answer)], batch_size):
        total = total + _loss(model, inputs, targets) * tokens
        count += tokens
    return total / count


def _losses(model: BogsonyGPT, source: str, examples: list, batch_size: int):
    from torch.nn import functional as F

    if source == "web":
        for inputs, targets in model.training_batches(examples, batch_size=batch_size):
            yield _loss(model, inputs, targets)
    elif source == "chat":
        for inputs, targets, _ in _answer_batches(model, examples, batch_size):
            yield _loss(model, inputs, targets)
    else:
        for prompt, chosen, rejected in examples:
            preferred_loss = _answer_loss(model, prompt, chosen, batch_size)
            rejected_loss = _answer_loss(model, prompt, rejected, batch_size)
            yield preferred_loss + F.softplus(preferred_loss - rejected_loss)


def _file_examples(dataset: Path, guard: TopicGuard) -> tuple[str, list]:
    if dataset.suffix.lower() == ".txt":
        text = _text(dataset.read_text(encoding="utf-8-sig"), "Текст датасета")
        guard.check_request(text)
        return "web", [text]
    if dataset.suffix.lower() != ".jsonl":
        raise ValueError("Для файла датасета выберите .txt или .jsonl.")
    source = None
    examples = []
    with dataset.open(encoding="utf-8-sig") as file:
        for number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("Ожидался JSON-объект.")
                if "dialog" in row:
                    if set(row) != {"dialog"}:
                        raise ValueError("Для диалога ожидается один ключ dialog.")
                    kind = "chat"
                    line_examples = _dialog_examples(row["dialog"], guard)
                elif "prompt" in row or "answer" in row:
                    kind, example = "chat", _edited_pair(row)
                    for text in example:
                        guard.check_request(text)
                    line_examples = [example]
                else:
                    kind, example = "web", _text(row.get("text"), "text")
                    guard.check_request(example)
                    line_examples = [example]
                if source is not None and source != kind:
                    raise ValueError("Используйте один формат записей в файле.")
                source = kind
                examples.extend(line_examples)
            except ValueError as error:
                raise ValueError(f"{dataset.name}, строка {number}. {error}") from error
    return source or "web", examples


def _dialog_examples(value: object, guard: TopicGuard) -> list[tuple[str, str]]:
    if not isinstance(value, list) or not value or len(value) % 2:
        raise ValueError("dialog должен содержать одну или несколько пар запрос–ответ.")
    messages = [_text(message, f"dialog[{index}]") for index, message in enumerate(value)]
    for message in messages:
        guard.check_request(message)

    history = ""
    examples = []
    for index in range(0, len(messages), 2):
        question, answer = messages[index:index + 2]
        # Метки ролей совпадают с локальным контекстом, который собирает memory.py.
        prompt = f"{history}user: {question}\nassistant: "
        examples.append((prompt, answer))
        history = f"{prompt}{answer}\n"
    return examples


def _steps_per_epoch(model: BogsonyGPT, source: str, examples: list, batch_size: int) -> int:
    if source == "ab":
        return len(examples)
    window = model.config.block_size
    if source == "chat":
        window = max(1, window // 2)
        examples = [answer for _, answer in examples]
    # Цели каждого примера содержат байты текста и завершающий EOS.
    windows = sum((len(text.encode("utf-8")) + window) // window for text in examples)
    return (windows + batch_size - 1) // batch_size


def train_model(
    model_name: str, dataset: str | Path, *, epochs: int | None = None, steps: int | None = None,
    target_loss: float | None = None,
    lr: float = DEFAULT_LR, batch_size: int = 4, resume: bool = False, replace_existing: bool = False,
    preset: str | None = None, device: str | torch.device = "cpu", paths: AppPaths = PATHS,
    progress: Callable[[int, int | None, float], None] | None = None,
    epoch_progress: Callable[[int, float], None] | None = None,
) -> dict:
    ADMIN_SESSION.require_admin()
    if epochs is not None and steps is not None:
        raise ValueError("Укажите либо epochs, либо steps.")
    for name, value in (("steps", steps), ("epochs", epochs)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"{name} должен быть положительным целым числом.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size должен быть положительным целым числом.")
    if target_loss is not None:
        if type(target_loss) not in (int, float) or not 0 < target_loss < math.inf:
            raise ValueError("target_loss должен быть конечным числом больше нуля.")
    elif steps is None and epochs is None:
        epochs = 1
    if type(lr) not in (int, float) or not 0 < lr <= MAX_LR:
        raise ValueError(f"lr должен быть больше нуля и не выше {MAX_LR:g}.")
    spec = ModelCatalog(paths).get_builtin_available(model_name)
    model_id = spec.id
    if isinstance(dataset, str) and dataset in ("chat", "web", "ab"):
        source, examples = dataset, _examples(dataset, paths)
    else:
        source, examples = _file_examples(Path(dataset).expanduser(), TopicGuard(paths))
    if not examples:
        raise ValueError(f"Нет одобренных примеров для обучения из набора {source}.")

    import torch

    from engine import BogsonyGPT, load_model, local_preset

    with file_lock(paths.models_dir / f".finetune-{model_id}.lock"):
        ADMIN_SESSION.require_admin()
        checkpoint = paths.models_dir / f"{model_id}.pt"
        if not resume and not replace_existing and checkpoint.exists():
            raise FileExistsError("Веса уже есть. Используйте --resume или --replace для обучения с нуля.")
        config = local_preset(spec, preset) if preset else None
        optimizer_state = []
        if resume:
            model = load_model(model_id, config=config, device=device, paths=paths,
                               on_optimizer_state=optimizer_state.append)
        else:
            model = BogsonyGPT(spec, config, paths=paths).to(device)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
        if optimizer_state:
            optimizer.load_state_dict(optimizer_state.pop())
            for group in optimizer.param_groups:
                group["lr"] = lr
        per_epoch = _steps_per_epoch(model, source, examples, batch_size)
        total = epochs * per_epoch if epochs is not None else steps
        initial_steps = model.training_steps or 0
        overwrite = resume or replace_existing
        completed = 0
        epochs_run = 0
        target_reached = False
        while total is None or completed < total:
            ADMIN_SESSION.require_admin()
            epochs_run += 1
            epoch_loss = 0.0
            epoch_steps = 0
            for loss in _losses(model, source, examples, batch_size):
                ADMIN_SESSION.require_admin()
                loss_value = loss.detach().item()
                if not math.isfinite(loss_value):
                    raise RuntimeError("Обучение вернуло неконечное значение функции потерь.")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                ADMIN_SESSION.require_admin()
                optimizer.step()
                epoch_steps += 1
                epoch_loss += loss_value
                completed += 1
                if progress is not None:
                    progress(completed, total, loss_value)
                if completed == total:
                    break
            if not epoch_steps:
                raise RuntimeError("Датасет не сформировал ни одного батча.")
            mean_loss = epoch_loss / epoch_steps
            full_epoch = epoch_steps == per_epoch
            if target_loss is not None or completed == total:
                # Сохраняем продолжение после каждой эпохи при обучении с целевым loss.
                model.training_steps = initial_steps + completed
                checkpoint = model.save_checkpoint(paths=paths, overwrite=overwrite,
                                                   optimizer_state=optimizer.state_dict())
                overwrite = True
            if full_epoch:
                if epoch_progress is not None:
                    epoch_progress(epochs_run, mean_loss)
                if target_loss is not None and mean_loss <= target_loss:
                    target_reached = True
                    break

    result = {
        "model_id": model_id, "source": source, "samples": len(examples),
        "epochs": epochs_run, "steps": completed, "lr": lr, "loss": mean_loss,
        "checkpoint": str(checkpoint),
    }
    if target_loss is not None:
        result.update(target_loss=target_loss, target_reached=target_reached)
    return result


def train_from_chat(
    model_name: str, *, epochs: int = 1, lr: float = DEFAULT_LR, batch_size: int = 4,
    device: str | torch.device = "cpu", paths: AppPaths = PATHS,
) -> dict:
    """Дообучает текущие веса на ответах, одобренных в очереди чата."""
    return train_model(model_name, "chat", epochs=epochs, lr=lr, batch_size=batch_size,
                       device=device, paths=paths, resume=True)


def train_from_web(
    model_name: str, *, epochs: int = 1, lr: float = DEFAULT_LR, batch_size: int = 4,
    device: str | torch.device = "cpu", paths: AppPaths = PATHS,
) -> dict:
    """Дообучает текущие веса на одобренных текстах из веб-корпуса."""
    return train_model(model_name, "web", epochs=epochs, lr=lr, batch_size=batch_size,
                       device=device, paths=paths, resume=True)


def train_from_preferences(
    model_name: str, *, epochs: int = 1, lr: float = DEFAULT_LR, batch_size: int = 4,
    device: str | torch.device = "cpu", paths: AppPaths = PATHS,
) -> dict:
    """Повышает вероятность выбранных ответов и их оценку относительно альтернатив."""
    return train_model(model_name, "ab", epochs=epochs, lr=lr, batch_size=batch_size,
                       device=device, paths=paths, resume=True)


_HELP = """/learn pending [LIMIT]
/learn approve ID
/learn reject ID
/learn edit ID JSON_FILE
/learn bulk approve|reject ID [ID ...]
/learn ab MODEL_ID PROMPT
/learn choose ID A|B|reject
/learn train chat|web|ab MODEL_ID [EPOCHS]"""


def _index_or_id(value: str) -> int | str:
    # UUID содержит 32 символа и может состоять только из цифр.
    return int(value) if len(value) < 32 and value.isascii() and value.isdecimal() else value


def handle_learn_command(command: str, *, device: str | None = None, paths: AppPaths = PATHS
                         ) -> str | dict | list[dict] | None:
    """Выполняет команды /learn из интерактивного сеанса движка."""
    parts = command.split(maxsplit=2)
    if not parts or parts[0] != "/learn":
        return None
    if len(parts) == 1 or parts[1] in ("help", "--help"):
        return _HELP
    ADMIN_SESSION.require_admin()
    action = parts[1]
    rest = parts[2] if len(parts) == 3 else ""
    args = rest.split()
    if action == "pending" and len(args) <= 1:
        return list_pending(int(args[0]) if args else 10, paths=paths)

    if action in ("approve", "reject") and len(args) == 1:
        return decide(_index_or_id(args[0]), action, paths=paths)
    if action == "edit" and len(args) >= 2:
        identifier, filename = rest.split(maxsplit=1)
        path = Path(filename.strip('"')).expanduser()
        return decide(_index_or_id(identifier), "edit", json.loads(path.read_text(encoding="utf-8-sig")), paths=paths)
    if action == "bulk" and len(args) >= 2:
        return bulk_decide([_index_or_id(value) for value in args[1:]], args[0], paths=paths)
    if action == "ab" and len(args) >= 2:
        model_id, prompt = rest.split(maxsplit=1)
        return generate_ab_pair(model_id, prompt, device=device or "cpu", paths=paths)
    if action == "choose" and len(args) == 2:
        return choose_pair(*args, paths=paths)
    if action == "train" and len(args) in (2, 3):
        trainers = {"chat": train_from_chat, "web": train_from_web, "ab": train_from_preferences}
        trainer = trainers.get(args[0])
        if trainer is not None:
            return trainer(args[1], epochs=int(args[2]) if len(args) == 3 else 1, device=device or "cpu", paths=paths)
    raise ValueError(_HELP)
