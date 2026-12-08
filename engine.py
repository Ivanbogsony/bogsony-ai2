"""Локальный GPT-декодер, обучение и файлы весов bogsony ai."""

import argparse
import json
import math
import os
import pickle
import subprocess
import sys
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from config import APP_NAME, DEFAULT_MODEL_ID, LOCAL_PRESETS, PATHS, AppPaths, LocalModelConfig
from extras import TopicGuard
from identity import IdentityRebrander
from limits import TokenUsage, UsagePool
from models_catalog import ModelCatalog, ModelSpec
from security import ADMIN_SESSION


# Верхняя граница начального байта при бюджете от одного до четырёх байтов.
_UTF8_LEAD_STOP = (0xC2, 0xE0, 0xF0, 0xF5)
_UTF8_TRAIL = (0x80, 0xBF)
_UTF8_FIRST_TRAIL = {
    0xC2: (0xA0, 0xBF),  # Пропускаем управляющий диапазон U+0080–U+009F.
    0xE0: (0xA0, 0xBF),
    0xED: (0x80, 0x9F),
    0xF0: (0x90, 0xBF),
    0xF4: (0x80, 0x8F),
}


class ByteTokenizer:
    """Токенизирует UTF-8 побайтно и работает без внешнего словаря."""

    name = "utf8-bytes-v1"
    pad_id = 256
    bos_id = 257
    eos_id = 258
    vocab_size = 259

    def encode(self, text: str, *, bos: bool = False, eos: bool = False) -> list[int]:
        token_ids = [self.bos_id] if bos else []
        token_ids.extend(text.encode("utf-8"))
        if eos:
            token_ids.append(self.eos_id)
        return token_ids

    def decode(self, token_ids: Iterable[int]) -> str:
        data = bytearray()
        for token_id in token_ids:
            if token_id == self.eos_id:
                break
            if token_id not in (self.pad_id, self.bos_id):
                data.append(token_id)
        return data.decode("utf-8", errors="replace")


CHECKPOINT_VERSION = 1


def local_preset(spec: ModelSpec, name: str = "tiny") -> LocalModelConfig:
    """Подбирает локальный пресет с учётом контекста позиции каталога."""
    try:
        preset = LOCAL_PRESETS[name]
    except KeyError:
        raise ValueError(f"Неизвестный локальный пресет: {name!r}") from None
    return replace(preset, block_size=min(preset.block_size, spec.context_tokens))


class CausalSelfAttention(nn.Module):
    def __init__(self, config: LocalModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads
        self.dropout = config.dropout
        self.qkv = nn.Linear(config.embedding_dim, 3 * config.embedding_dim)
        self.projection = nn.Linear(config.embedding_dim, config.embedding_dim)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, channels = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(
            query, key, value,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        return self.projection(attended.transpose(1, 2).reshape(batch, length, channels))


class TransformerBlock(nn.Module):
    def __init__(self, config: LocalModelConfig) -> None:
        super().__init__()
        width = config.embedding_dim
        self.attention_norm = nn.LayerNorm(width)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.dropout(self.attention(self.attention_norm(x)))
        return x + self.dropout(self.feed_forward(self.feed_forward_norm(x)))


class BogsonyGPT(nn.Module):
    """Обучаемый авторегрессионный Transformer с локальным размером слоёв."""

    def __init__(
        self, spec: ModelSpec, config: LocalModelConfig | None = None, *, paths: AppPaths = PATHS,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.training_steps: int | None = 0
        self.config = config if config is not None else local_preset(spec)
        self._usage_pool = UsagePool(paths)
        self._topic_guard = TopicGuard(paths)
        self._identity = IdentityRebrander(spec.id)
        if self.config.block_size > spec.context_tokens and not spec.context_open_ended:
            raise ValueError(f"block_size превышает контекст модели {spec.id}.")

        width = self.config.embedding_dim
        self.tokenizer = ByteTokenizer()
        self.token_embedding = nn.Embedding(self.tokenizer.vocab_size, width)
        self.position_embedding = nn.Embedding(self.config.block_size, width)
        self.dropout = nn.Dropout(self.config.dropout)
        self.blocks = nn.Sequential(*(TransformerBlock(self.config) for _ in range(self.config.num_layers)))
        self.final_norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, self.tokenizer.vocab_size, bias=False)
        self.apply(self._init_weights)
        self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    @property
    def device(self) -> torch.device:
        return self.token_embedding.weight.device

    def forward(self, input_ids: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        if input_ids.ndim != 2 or not 1 <= input_ids.size(1) <= self.config.block_size:
            raise ValueError(f"Ожидался тензор [batch, length] с length от 1 до {self.config.block_size}.")
        if targets is not None and targets.shape != input_ids.shape:
            raise ValueError("Формы input_ids и targets должны совпадать.")
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        x = self.dropout(self.token_embedding(input_ids) + self.position_embedding(positions))
        logits = self.lm_head(self.final_norm(self.blocks(x)))
        if targets is None:
            return logits, None

        pad_id = self.tokenizer.pad_id
        loss = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=pad_id, reduction="sum")
        return logits, loss / targets.ne(pad_id).sum().clamp_min(1)

    def training_batches(
        self, texts: Iterable[str], *, batch_size: int = 1,
    ) -> Iterator[tuple[Tensor, Tensor]]:
        """Разбивает тексты на окна и возвращает входы и цели для next-token loss."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size должен быть положительным целым числом.")
        block_size = self.config.block_size
        windows: list[Tensor] = []
        for document in texts:
            token_ids = self.tokenizer.encode(document, bos=True, eos=True)
            for start in range(0, len(token_ids) - 1, block_size):
                window = token_ids[start:start + block_size + 1]
                windows.append(torch.tensor(window, dtype=torch.long))
                if len(windows) == batch_size:
                    yield self._pack_training_batch(windows)
                    windows.clear()
        if windows:
            yield self._pack_training_batch(windows)

    def _pack_training_batch(self, windows: list[Tensor]) -> tuple[Tensor, Tensor]:
        tokens = pad_sequence(windows, batch_first=True, padding_value=self.tokenizer.pad_id).to(self.device)
        return tokens[:, :-1], tokens[:, 1:]

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int | None = None,
        draft_tokens: int = 0,
        on_usage: Callable[[TokenUsage], None] | None = None,
    ) -> str:
        """Возвращает ответ. Черновой проход, если задан, входит в max_new_tokens."""
        if type(max_new_tokens) is not int or not 0 <= max_new_tokens <= self.spec.max_tokens:
            raise ValueError(f"max_new_tokens должен лежать в диапазоне 0–{self.spec.max_tokens}.")
        if type(draft_tokens) is not int or not 0 <= draft_tokens < max(1, max_new_tokens):
            raise ValueError("draft_tokens должен быть неотрицательным и оставлять место для ответа.")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature должна быть конечной и неотрицательной.")
        if top_k is not None and (type(top_k) is not int or not 1 <= top_k <= self.tokenizer.vocab_size - 2):
            raise ValueError("top_k должен быть целым числом от 1 до 257.")
        if max_new_tokens == 0:
            return ""
        self._topic_guard.check_request(prompt)

        # При экстремальных температурах оставляем множитель представимым в FP32.
        smallest = torch.finfo(torch.float32).tiny
        scale = min(max(temperature, smallest), 1 / smallest)
        prompt_ids = self.tokenizer.encode(prompt, bos=True)
        history = deque(prompt_ids, maxlen=self.config.block_size)
        input_tokens = len(prompt_ids)
        draft: list[int] = []
        continuation: list[int] = []
        was_training = self.training
        maximum = TokenUsage(input_tokens, max_new_tokens - draft_tokens, draft_tokens)
        with self._usage_pool.reserve(self.spec, maximum) as record:
            try:
                self.eval()
                analysis_label = self.tokenizer.encode("\nAnalysis: ")
                answer_label = self.tokenizer.encode("\nAnswer: ")
                context = self.config.block_size
                if draft_tokens and context > len(analysis_label) + len(answer_label) + 1:
                    history.extend(analysis_label)
                    self._sample(history, draft_tokens, draft, temperature, scale, top_k)
                    draft_text = draft[:-1] if draft[-1] == self.tokenizer.eos_id else draft
                    if draft_text:
                        room = context - len(analysis_label) - len(answer_label)
                        draft_context = draft_text[-(room // 2):]
                        history = deque(
                            prompt_ids[-(room - len(draft_context)):] + analysis_label + draft_context + answer_label,
                            maxlen=context,
                        )
                    else:
                        history = deque(prompt_ids, maxlen=context)
                self._sample(history, max_new_tokens - len(draft), continuation, temperature, scale, top_k)
            finally:
                self.train(was_training)
                usage = TokenUsage(input_tokens, len(continuation), len(draft))
                record(usage)
                if on_usage is not None:
                    on_usage(usage)
        answer = self._topic_guard.filter_output(self.tokenizer.decode(continuation))
        return self._identity.sanitize_response(answer)

    def _sample(
        self, history: deque[int], limit: int, sampled: list[int],
        temperature: float, scale: float, top_k: int | None,
    ) -> None:
        pending = 0
        low, high = _UTF8_TRAIL
        for remaining in range(limit, 0, -1):
            input_ids = torch.tensor([list(history)], dtype=torch.long, device=self.device)
            logits, _ = self(input_ids)
            scores = logits[0, -1].float()
            if pending:
                # EOS доступен только на границе символов.
                scores[:low] = -torch.inf
                scores[high + 1:] = -torch.inf
            else:
                # Разрешаем табуляцию и LF, а также символы, помещающиеся в оставшийся бюджет.
                scores[:0x09] = -torch.inf
                scores[0x0B:0x20] = -torch.inf
                scores[0x7F:0xC2] = -torch.inf
                stop = _UTF8_LEAD_STOP[min(remaining, 4) - 1]
                scores[stop:self.tokenizer.eos_id] = -torch.inf
            if temperature == 0:
                token_id = scores.argmax().item()
            elif top_k is not None:
                values, indices = scores.topk(top_k)
                probabilities = ((values - values.max()) / scale).softmax(dim=-1)
                token_id = indices[torch.multinomial(probabilities, 1)].item()
            else:
                probabilities = ((scores - scores.max()) / scale).softmax(dim=-1)
                token_id = torch.multinomial(probabilities, 1).item()
            sampled.append(token_id)
            if token_id == self.tokenizer.eos_id:
                break
            history.append(token_id)
            if pending:
                pending -= 1
                low, high = _UTF8_TRAIL
            elif token_id >= 0xC2:
                pending = 1 + (token_id >= 0xE0) + (token_id >= 0xF0)
                low, high = _UTF8_FIRST_TRAIL.get(token_id, _UTF8_TRAIL)

    def save_checkpoint(self, *, paths: AppPaths = PATHS, overwrite: bool = True,
                        optimizer_state: dict | None = None) -> Path:
        """Атомарно сохраняет веса и конфигурацию в models/<id>.pt."""
        if optimizer_state is not None:
            ADMIN_SESSION.require_admin()
        spec = ModelCatalog(paths).get_spec(self.spec.id)
        path = paths.models_dir / f"{spec.id}.pt"
        paths.models_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": CHECKPOINT_VERSION,
            "model_id": spec.id,
            "tokenizer": self.tokenizer.name,
            "config": asdict(self.config),
            "training_steps": self.training_steps,
            "state_dict": self.state_dict(),
        }
        if optimizer_state is not None:
            payload["optimizer_state"] = optimizer_state
        with NamedTemporaryFile(dir=paths.models_dir, suffix=".tmp", delete=False) as output:
            temporary_path = Path(output.name)
            try:
                torch.save(payload, output)
                output.close()
                if optimizer_state is not None:
                    ADMIN_SESSION.require_admin()
                if overwrite:
                    os.replace(temporary_path, path)
                elif os.name == "nt":
                    os.rename(temporary_path, path)
                else:
                    os.link(temporary_path, path)
            finally:
                output.close()
                temporary_path.unlink(missing_ok=True)
        return path


def _restore_checkpoint(
    path: Path, spec: ModelSpec, config: LocalModelConfig | None, device: torch.device, paths: AppPaths,
    on_optimizer_state: Callable[[dict], None] | None = None,
) -> BogsonyGPT:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"Неподдерживаемый формат весов в {path}.")
    if payload.get("model_id") != spec.id or payload.get("tokenizer") != ByteTokenizer.name:
        raise ValueError(f"Идентификатор модели или токенизатор в {path} не совпадает с ожидаемым.")
    try:
        saved_config = LocalModelConfig(**payload["config"])
        state_dict = payload["state_dict"]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Некорректная конфигурация весов в {path}.") from error
    if config is not None and saved_config != config:
        raise ValueError(f"Запрошенная локальная конфигурация отличается от сохранённой в {path}.")
    training_steps = payload.get("training_steps")
    if training_steps is not None and (type(training_steps) is not int or training_steps < 0):
        raise ValueError(f"Некорректное число шагов обучения в {path}.")
    model = BogsonyGPT(spec, saved_config, paths=paths)
    model.load_state_dict(state_dict, strict=True)
    model.training_steps = training_steps
    if on_optimizer_state is not None and "optimizer_state" in payload:
        state = payload["optimizer_state"]
        if not isinstance(state, dict):
            raise ValueError(f"Некорректное состояние оптимизатора в {path}.")
        on_optimizer_state(state)
    return model.to(device).eval()


def load_model(
    model_id: str = DEFAULT_MODEL_ID,
    *,
    instantiate: bool = False,
    config: LocalModelConfig | None = None,
    paths: AppPaths = PATHS,
    device: str | torch.device = "cpu",
    on_optimizer_state: Callable[[dict], None] | None = None,
) -> BogsonyGPT:
    """Загружает веса подключённой модели. instantiate создаёт их при отсутствии файла."""
    if on_optimizer_state is not None:
        ADMIN_SESSION.require_admin()
    spec = ModelCatalog(paths).get_builtin_available(model_id)
    checkpoint = paths.models_dir / f"{spec.id}.pt"
    target_device = torch.device(device)
    try:
        return _restore_checkpoint(checkpoint, spec, config, target_device, paths, on_optimizer_state)
    except FileNotFoundError as error:
        if not instantiate:
            raise FileNotFoundError(f"Файл {checkpoint} отсутствует. Используйте --instantiate.") from error

    model = BogsonyGPT(spec, config, paths=paths).to(target_device).eval()
    try:
        model.save_checkpoint(paths=paths, overwrite=False)
    except FileExistsError:
        return _restore_checkpoint(checkpoint, spec, config, target_device, paths, on_optimizer_state)
    return model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m engine", description=APP_NAME)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="показать подключённые модели")
    for action, help_text in (
        ("show", "показать характеристики позиции каталога"),
        ("enable", "подключить модель"),
        ("disable", "отключить модель"),
    ):
        commands.add_parser(action, help=help_text).add_argument("model_id")
    commands.add_parser("only", help="оставить подключёнными указанные модели").add_argument("model_ids", nargs="+")

    for action, help_text in (
        ("load", "загрузить .pt модели"),
        ("chat", "открыть интерактивный сеанс модели"),
    ):
        command = commands.add_parser(action, help=help_text)
        command.add_argument("model_id", nargs="?", default=DEFAULT_MODEL_ID)
        command.add_argument("--instantiate", action="store_true", help="создать .pt, если файл отсутствует")
        command.add_argument("--preset", choices=LOCAL_PRESETS)
        command.add_argument("--device", help="устройство PyTorch")
        if action == "chat":
            command.add_argument("--think", choices=("auto", *map(str, range(1, 8))))
            command.add_argument("--no-pin", action="store_true", help="показать статус без закрепления плашек")
    args = parser.parse_args(argv)
    catalog = ModelCatalog()
    identity = IdentityRebrander()

    try:
        if args.command == "models":
            for spec in catalog.list_available():
                print(identity.display(spec.id))
        elif args.command == "show":
            print(identity.display(json.dumps(asdict(catalog.get_spec(args.model_id)), ensure_ascii=False, indent=2)))
        elif args.command == "enable":
            catalog.enable(args.model_id)
        elif args.command == "disable":
            catalog.disable(args.model_id)
        elif args.command == "only":
            catalog.only(*args.model_ids)
        elif args.command == "chat":
            # Консоль зависит от движка. Передаём ей запуск через отдельную точку входа.
            command = [sys.executable, str(Path(__file__).with_name("main.py")), args.model_id]
            for name in ("preset", "device", "think"):
                if (value := getattr(args, name)) is not None:
                    command.extend((f"--{name}", value))
            if args.instantiate:
                command.append("--instantiate")
            if args.no_pin:
                command.append("--no-pin")
            try:
                status = subprocess.call(command)
            except KeyboardInterrupt:
                return
            if status:
                raise SystemExit(status)
        elif args.command == "load":
            spec = catalog.get_builtin_available(args.model_id)
            config = local_preset(spec, args.preset) if args.preset else None
            model = load_model(spec.id, instantiate=args.instantiate, config=config, device=args.device or "cpu")
            parameters = sum(parameter.numel() for parameter in model.parameters())
            print(f"{spec.id} · {parameters:,} локальных параметров · контекст {model.config.block_size} · {model.device}")
            print(PATHS.models_dir / f"{spec.id}.pt")
    except (OSError, RuntimeError, TypeError, ValueError, pickle.UnpicklingError, EOFError) as error:
        parser.exit(1, f"{identity.display(str(error))}\n")


if __name__ == "__main__":
    main()
