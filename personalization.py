"""Идентичность, стиль и дообучение локальных моделей bogsony ai."""

from __future__ import annotations

import json
import math
import os
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from config import APP_NAME, PATHS, AppPaths, file_lock, read_config_object, read_jsonl
from extras import TONES, TopicGuard
from identity import IdentityRebrander, clean_text
from local_backends import LocalBackendConfig, LocalBackendError, render_hf_chat, validate_hf_files
from models_catalog import ModelCatalog
from security import ADMIN_SESSION


_TOKENS = re.compile(r"[^\W_]+")
_STOP_WORDS = frozenset("и в на с у о к по из а но для это как что где или the a an in of is to and for".split())
_FORMATS = ("chatml", "alpaca", "prompt-completion")
_METHODS = ("lora", "qlora")


def _text(value: object, label: str, *, optional: bool = False) -> str:
    if not isinstance(value, str) or (not optional and not value.strip()):
        raise ValueError(f"{label} должен содержать непустой текст.")
    return value.strip()


def _atomic_text(path: Path, chunks: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.writelines(chunks)
            output.close()
            os.replace(temporary, path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)


def _json_line(value: object) -> str:
    return json.dumps(value, ensure_ascii=False) + "\n"


@dataclass(frozen=True, slots=True)
class Persona:
    name: str = "default"
    role: str = "Технический помощник"
    manner: str = "Пиши по делу, объясняй ход решения простыми словами."
    humor: str = "Уместные подколы про Sony, железо и эксперименты."
    strictness: int = 2
    irony: int = 2
    tone: str = "balanced"

    def __post_init__(self) -> None:
        for key in ("name", "role", "manner", "humor"):
            object.__setattr__(self, key, _text(getattr(self, key), key))
        if not re.fullmatch(r"[\w.-]{1,48}", self.name):
            raise ValueError("Имя профиля должно содержать 1–48 букв, цифр, точек, дефисов или подчёркиваний.")
        for key in ("strictness", "irony"):
            value = getattr(self, key)
            if type(value) is not int or not 0 <= value <= 5:
                raise ValueError(f"{key} должен быть целым числом от 0 до 5.")
        if self.tone not in TONES:
            raise ValueError(f"Допустимые тона: {', '.join(TONES)}.")

    def instruction(self, tone: str | None = None) -> str:
        mode = tone if tone is not None else self.tone
        return "\n".join(filter(None, (
            TONES[mode], f"Роль: {self.role}. Манера: {self.manner}",
            f"Строгость: {self.strictness}/5. Ирония: {0 if mode == 'strict' else self.irony}/5.",
            "" if mode == "strict" or self.irony == 0 else f"Юмор: {self.humor}",
            "Добавляй уместные отсылки к технике Sony." if mode == "sony" else "",
        )))


class PersonaManager:
    """Хранит пользовательские профили и выбранный профиль."""

    def __init__(self, paths: AppPaths = PATHS) -> None:
        self.path = paths.root / "personas.json"
        self.lock = paths.root / ".personas.lock"

    def _read(self) -> tuple[str, dict[str, Persona]]:
        default = Persona()
        data = read_config_object(self.path)
        rows = data.get("profiles", {})
        if not isinstance(rows, dict):
            raise ValueError("В personas.json ожидается объект с полями active и profiles.")
        profiles = {default.name: default}
        for name, row in rows.items():
            if not isinstance(row, dict):
                raise ValueError(f"Некорректный профиль {name!r} в personas.json.")
            profiles[name] = Persona(name=name, **row)
        active = data.get("active", default.name)
        if not isinstance(active, str) or active not in profiles:
            raise ValueError("Выбранный профиль в personas.json отсутствует.")
        return active, profiles

    def _write(self, active: str, profiles: dict[str, Persona]) -> None:
        rows = {name: {key: value for key, value in asdict(profile).items() if key != "name"}
                for name, profile in profiles.items()}
        _atomic_text(self.path, (json.dumps({"active": active, "profiles": rows}, ensure_ascii=False, indent=2), "\n"))

    def list_profiles(self) -> tuple[Persona, ...]:
        with file_lock(self.lock):
            return tuple(self._read()[1].values())

    def active(self) -> Persona:
        with file_lock(self.lock):
            name, profiles = self._read()
        return profiles[name]

    def save(self, profile: Persona) -> None:
        with file_lock(self.lock):
            active, profiles = self._read()
            profiles[profile.name] = profile
            self._write(active, profiles)

    def select(self, name: str) -> Persona:
        with file_lock(self.lock):
            _, profiles = self._read()
            if name not in profiles:
                raise ValueError(f"Профиль {name!r} отсутствует.")
            self._write(name, profiles)
        return profiles[name]


def _tags(value: Iterable[str]) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Iterable):
        raise ValueError("Передайте список тегов, например sony, humor, code, roast, linux.")
    return tuple(dict.fromkeys(_text(tag, "Тег").casefold() for tag in value))


class StyleBank:
    """Локальный лексический поиск по примерам и заметкам Sony."""

    def __init__(self, paths: AppPaths = PATHS) -> None:
        self.examples_path = paths.root / "examples.jsonl"
        self.kb_path = paths.root / "style_kb.jsonl"
        self.guard = TopicGuard(paths)

    def add_example(self, prompt: str, answer: str, tags: Iterable[str] = ()) -> None:
        ADMIN_SESSION.require_admin()
        row = {"prompt": _text(prompt, "Запрос"), "answer": _text(answer, "Ответ"), "tags": _tags(tags)}
        self.guard.check_request(row["prompt"])
        self.guard.filter_output(row["answer"])
        self._add(self.examples_path, row, admin=True)

    def add_note(self, title: str, text: str, tags: Iterable[str] = (), *, source: str = "") -> None:
        row = {"title": _text(title, "Название"), "text": _text(text, "Заметка"),
               "tags": _tags(tags), "source": _text(source, "Источник", optional=True)}
        self.guard.check_request(row["title"] + "\n" + row["text"] + "\n" + row["source"])
        self._add(self.kb_path, row)

    @staticmethod
    def _add(path: Path, row: dict, *, admin: bool = False) -> None:
        with file_lock(path.with_suffix(".lock")):
            if admin:
                ADMIN_SESSION.require_admin()
            _atomic_text(path, (_json_line(item) for item in (*read_jsonl(path, require_id=False), row)))

    @staticmethod
    def _records(path: Path) -> list[dict]:
        if not path.exists():
            return []
        with file_lock(path.with_suffix(".lock")):
            return list(read_jsonl(path, require_id=False))

    def examples(self) -> Iterable[dict]:
        for row in self._records(self.examples_path):
            prompt = _text(row.get("prompt"), "prompt")
            answer = _text(row.get("answer"), "answer")
            if self.guard.allows(prompt, answer):
                yield {"prompt": prompt, "answer": answer, "tags": _tags(row.get("tags", ()))}

    def notes(self) -> Iterable[dict]:
        for row in self._records(self.kb_path):
            title = _text(row.get("title"), "title")
            text = _text(row.get("text"), "text")
            source = _text(row.get("source", ""), "source", optional=True)
            if self.guard.allows(title, text, source):
                yield {"title": title, "text": text, "source": source, "tags": _tags(row.get("tags", ()))}

    @staticmethod
    def _rank(rows: Iterable[dict], query: str, keys: tuple[str, str], tags: Iterable[str], limit: int) -> list[dict]:
        if type(limit) is not int or limit < 0:
            raise ValueError("limit должен быть неотрицательным целым числом.")
        query_words = set(_TOKENS.findall(clean_text(query).casefold())) - _STOP_WORDS
        requested = set(_tags(tags))
        scored = []
        for row in rows:
            row_tags = set(row["tags"])
            if requested and not requested.intersection(row_tags):
                continue
            primary = set(_TOKENS.findall(clean_text(row[keys[0]]).casefold()))
            body = set(_TOKENS.findall(clean_text(row[keys[1]]).casefold()))
            score = 3 * len(query_words & primary) + 2 * len(query_words & row_tags) + len(query_words & body)
            if score or (requested and not query_words):
                scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [row for _, row in scored[:limit]]

    def search_examples(self, query: str, *, tags: Iterable[str] = (), limit: int = 3) -> list[dict]:
        return self._rank(self.examples(), query, ("prompt", "answer"), tags, limit)

    def search_notes(self, query: str, *, tags: Iterable[str] = (), limit: int = 3) -> list[dict]:
        return self._rank(self.notes(), query, ("title", "text"), tags, limit)

    def context(self, query: str, *, include_examples: bool = True) -> Iterable[str]:
        """Возвращает элементы по релевантности для ограниченного окна."""
        for row in self.search_notes(query):
            yield "Справочная заметка: " + json.dumps(row, ensure_ascii=False)
        if include_examples:
            for row in self.search_examples(query):
                yield "Образец манеры: " + json.dumps(row, ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class FineTuneConfig:
    base: str
    dataset: str
    output: str
    method: str = "lora"
    epochs: int = 1
    batch_size: int = 1
    gradient_accumulation: int = 4
    max_length: int = 1024
    learning_rate: float = 2e-4
    rank: int = 16
    alpha: int = 32
    device: str = "auto"
    seed: int = 42

    def __post_init__(self) -> None:
        for key in ("base", "dataset", "output"):
            object.__setattr__(self, key, str(Path(_text(getattr(self, key), key)).expanduser().resolve()))
        if self.method not in _METHODS or self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("Укажите method lora/qlora и device auto/cpu/cuda.")
        if self.method == "qlora" and self.device == "cpu":
            raise ValueError("Для QLoRA в этом пайплайне нужен CUDA.")
        for key in ("epochs", "batch_size", "gradient_accumulation", "max_length", "rank", "alpha"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} должен быть положительным целым числом.")
        if self.max_length < 2:
            raise ValueError("max_length должен вмещать хотя бы два токена.")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed должен быть неотрицательным целым числом.")
        if type(self.learning_rate) not in (int, float) or not 0 < self.learning_rate < math.inf:
            raise ValueError("learning_rate должен быть конечным положительным числом.")


def _training_messages(row: dict) -> list[dict]:
    if "messages" in row:
        chat = row["messages"]
        if not isinstance(chat, list) or not all(isinstance(item, dict) for item in chat):
            raise ValueError("messages должен содержать список сообщений.")
        messages = [{"role": item.get("role"), "content": _text(item.get("content"), "content")} for item in chat]
        roles = [item["role"] for item in messages]
        turns = roles[1:] if roles[:1] == ["system"] else roles
        if not turns or turns != ["user", "assistant"] * (len(turns) // 2):
            raise ValueError("В messages после необязательного system должны чередоваться пары user/assistant.")
        return messages
    if "instruction" in row:
        prompt = _text(row["instruction"], "instruction")
        context = _text(row.get("input", ""), "input", optional=True)
        if context:
            prompt += "\n\n" + context
        answer = _text(row.get("output"), "output")
    else:
        prompt = _text(row.get("prompt"), "prompt")
        answer = _text(row.get("completion"), "completion")
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]


def _encoded_example(tokenizer, messages: list[dict], maximum: int) -> dict | None:
    # Обучаем только по последнему ответу, предыдущие реплики остаются контекстом.
    prefix = render_hf_chat(tokenizer, messages[:-1], generation=True)
    full = render_hf_chat(tokenizer, messages, generation=False)
    if full.startswith(prefix):
        start = len(prefix)
    else:
        # У шаблонов с reasoning начало генерации может отличаться от записи готового ответа.
        prefix = render_hf_chat(tokenizer, messages[:-1], generation=False)
        start = full.find(messages[-1]["content"], len(prefix)) if full.startswith(prefix) else -1
        if start < 0:
            raise ValueError("Шаблон модели не позволяет отделить последний ответ от запроса.")
    ids = tokenizer(full, add_special_tokens=False)["input_ids"]
    prefix_ids = tokenizer(full[:start], add_special_tokens=False)["input_ids"]
    boundary = next((index for index, (left, right) in enumerate(zip(ids, prefix_ids)) if left != right),
                    len(prefix_ids))
    if not getattr(tokenizer, "chat_template", None) and tokenizer.bos_token_id is not None:
        ids.insert(0, tokenizer.bos_token_id)
        boundary += 1
    if len(ids) > maximum or boundary >= len(ids) or boundary == 0:
        return None
    return {"input_ids": ids, "labels": [-100] * boundary + ids[boundary:]}


class FineTunePipeline:
    """Экспорт, запуск SFT и регистрация локальных HF-весов или PEFT-адаптера."""

    formats = _FORMATS
    methods = _METHODS

    def __init__(self, paths: AppPaths = PATHS) -> None:
        self.paths = paths
        self.catalog = ModelCatalog(paths)
        self.bank = StyleBank(paths)

    def export_dataset(self, destination: str | Path, *, format: str = "chatml", replace: bool = False) -> int:
        ADMIN_SESSION.require_admin()
        if format not in self.formats:
            raise ValueError(f"Форматы: {', '.join(self.formats)}.")
        destination = Path(destination).expanduser().resolve()
        protected = {"user_experience.jsonl", "preferences.jsonl", "chat_staging.jsonl", "ab_staging.jsonl",
                     "examples.jsonl", "style_kb.jsonl"}
        if destination.suffix.lower() != ".jsonl" or destination.name.lower() in protected:
            raise ValueError("Укажите отдельный выходной файл .jsonl.")
        identity = IdentityRebrander.from_registry(self.catalog)
        from self_learn import approved_sft_pairs

        pairs = approved_sft_pairs(self.paths)
        pairs.extend((row["prompt"], row["answer"]) for row in self.bank.examples())
        unique = dict.fromkeys((prompt, identity.sanitize_response(answer)) for prompt, answer in pairs)
        if not unique:
            raise ValueError("Нет одобренных пар. Проверьте /review, /ab choose и /style example.")

        def records():
            for prompt, answer in unique:
                if format == "chatml":
                    row = {"messages": _training_messages({"prompt": prompt, "completion": answer})}
                elif format == "alpaca":
                    row = {"instruction": prompt, "input": "", "output": answer}
                else:
                    row = {"prompt": prompt, "completion": answer}
                yield _json_line(row)

        with file_lock(destination.with_suffix(".export.lock")):
            if destination.exists() and not replace:
                raise FileExistsError("Экспорт уже существует. Для обновления укажите --replace.")
            _atomic_text(destination, records())
        return len(unique)

    @staticmethod
    def _validate_inputs(config: FineTuneConfig) -> None:
        validate_hf_files(Path(config.base))
        dataset = Path(config.dataset)
        if not dataset.is_file():
            raise FileNotFoundError(f"Датасет не найден: {config.dataset}")
        if next(read_jsonl(dataset, require_id=False), None) is None:
            raise ValueError(f"Датасет пуст: {dataset}")
        if Path(config.output).exists():
            raise FileExistsError(f"Выберите новый каталог для адаптера: {config.output}")

    @staticmethod
    def create_job(directory: str | Path, config: FineTuneConfig) -> tuple[Path, Path]:
        """Создаёт train_adapter.py и train_config.json в новом каталоге."""
        ADMIN_SESSION.require_admin()
        FineTunePipeline._validate_inputs(config)
        directory = Path(directory).expanduser().resolve()
        if directory == Path(config.output) or directory.is_relative_to(Path(config.output)):
            raise ValueError("Каталог задания должен находиться вне каталога результата.")
        directory.parent.mkdir(parents=True, exist_ok=True)
        if directory.exists():
            raise FileExistsError("Выберите новый каталог задания.")
        with TemporaryDirectory(prefix=".train-job-", dir=directory.parent) as staged:
            job = Path(staged) / "job"
            job.mkdir()
            script = job / "train_adapter.py"
            config_path = job / "train_config.json"
            config_path.write_text(json.dumps(asdict(config), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            script.write_text(
                '"""Запускает локальное SFT-обучение из train_config.json."""\n'
                "import sys\nfrom pathlib import Path\n\n"
                f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
                "from personalization import FineTunePipeline\n\n"
                "if __name__ == '__main__':\n"
                "    raise SystemExit(FineTunePipeline.run_script(Path(__file__).with_name('train_config.json')))\n",
                encoding="utf-8",
            )
            job.rename(directory)
        return directory / script.name, directory / config_path.name

    @staticmethod
    def check_dependencies(method: str, *, device: str = "auto") -> dict:
        if method not in _METHODS or device not in ("auto", "cpu", "cuda"):
            raise ValueError("Укажите method lora/qlora и device auto/cpu/cuda.")
        packages = ["torch", "transformers", "peft", "accelerate"]
        if method == "qlora":
            packages.append("bitsandbytes")
        modules, errors = {}, []
        for name in packages:
            try:
                modules[name] = import_module(name)
            except Exception as error:
                errors.append(f"{name} ({error})")
        if errors:
            raise RuntimeError("Установите или обновите пакеты в окружении запуска: "
                               + ", ".join(errors) + ". Команда: python -m pip install " + " ".join(packages))
        if method == "qlora" and device == "cpu":
            raise ValueError("Для QLoRA в этом пайплайне нужен CUDA.")
        if (method == "qlora" or device == "cuda") and not modules["torch"].cuda.is_available():
            raise RuntimeError("CUDA недоступна. Для обучения на CPU выберите LoRA.")
        return modules

    @staticmethod
    def run_job(config_path: str | Path, *, paths: AppPaths = PATHS) -> Path:
        ADMIN_SESSION.require_admin()
        config = FineTuneConfig(**json.loads(Path(config_path).read_text(encoding="utf-8-sig")))
        FineTunePipeline._validate_inputs(config)
        modules = FineTunePipeline.check_dependencies(config.method, device=config.device)
        torch, hf, peft = (modules[name] for name in ("torch", "transformers", "peft"))
        hf.set_seed(config.seed)
        local = {"local_files_only": True, "trust_remote_code": False}
        tokenizer = hf.AutoTokenizer.from_pretrained(config.base, **local)
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("Токенизатор должен иметь pad_token либо eos_token.")
            tokenizer.pad_token = tokenizer.eos_token
        base_config = hf.AutoConfig.from_pretrained(config.base, **local)
        text_config = getattr(base_config, "text_config", base_config)
        lengths = (getattr(tokenizer, "model_max_length", None),
                   getattr(text_config, "max_position_embeddings", None))
        limit = min([config.max_length, *(value for value in lengths if type(value) is int and value > 0)])
        dataset, skipped = [], 0
        guard = TopicGuard(paths)
        try:
            identity = IdentityRebrander.from_registry(ModelCatalog(paths))
        except LocalBackendError:
            identity = IdentityRebrander()
        for row in read_jsonl(Path(config.dataset), require_id=False):
            messages = _training_messages(row)
            for message in messages:
                guard.check_request(message["content"])
                if message["role"] == "system":
                    message["content"] = identity.display(message["content"])
                elif message["role"] == "assistant":
                    message["content"] = identity.sanitize_response(message["content"])
            example = _encoded_example(tokenizer, messages, limit)
            if example is None:
                skipped += 1
            else:
                dataset.append(example)
        if not dataset:
            raise ValueError("Нет примеров, которые целиком помещаются в max_length и содержат токены ответа.")
        if skipped:
            print(f"Пропущено длинных или пустых после токенизации примеров: {skipped}.")

        def collate(examples):
            width = max(len(row["input_ids"]) for row in examples)
            inputs = [row["input_ids"] + [tokenizer.pad_token_id] * (width - len(row["input_ids"])) for row in examples]
            masks = [[1] * len(row["input_ids"]) + [0] * (width - len(row["input_ids"])) for row in examples]
            labels = [row["labels"] + [-100] * (width - len(row["labels"])) for row in examples]
            return {key: torch.tensor(value, dtype=torch.long)
                    for key, value in (("input_ids", inputs), ("attention_mask", masks), ("labels", labels))}

        output = Path(config.output)
        with file_lock(output.with_name(output.name + ".train.lock")):
            if output.exists():
                raise FileExistsError("Каталог адаптера уже существует.")
            with TemporaryDirectory(prefix=".train-", dir=output.parent) as staged:
                quantized = config.method == "qlora"
                options = dict(local)
                if quantized:
                    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    options["quantization_config"] = hf.BitsAndBytesConfig(
                        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=dtype,
                    )
                    options["device_map"] = {"": torch.cuda.current_device()}
                base = hf.AutoModelForCausalLM.from_pretrained(config.base, config=base_config, **options)
                if quantized:
                    base = peft.prepare_model_for_kbit_training(base)
                    base.config.use_cache = False
                model = peft.get_peft_model(base, peft.LoraConfig(
                    r=config.rank, lora_alpha=config.alpha, target_modules="all-linear",
                    lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                ))
                args = hf.TrainingArguments(
                    output_dir=str(Path(staged) / "trainer"), num_train_epochs=config.epochs,
                    per_device_train_batch_size=config.batch_size,
                    gradient_accumulation_steps=config.gradient_accumulation,
                    learning_rate=config.learning_rate, use_cpu=config.device == "cpu",
                    optim="adamw_torch", save_strategy="no", report_to=[], seed=config.seed,
                    logging_steps=1, remove_unused_columns=False,
                )
                trainer = hf.Trainer(model=model, args=args, train_dataset=dataset, data_collator=collate)
                trainer.train()
                adapter = Path(staged) / "adapter"
                model.save_pretrained(adapter, safe_serialization=True)
                tokenizer.save_pretrained(adapter)
                validate_hf_files(adapter, adapter=True)
                ADMIN_SESSION.require_admin()
                adapter.rename(output)
        return output

    @staticmethod
    def run_script(config_path: Path) -> int:
        try:
            args = sys.argv[1:]
            if args not in ([], ["--check"]):
                raise ValueError("Запустите скрипт без параметров либо с --check.")
            if not ADMIN_SESSION.admin_mode:
                print(ADMIN_SESSION.handle_command("/admin"), file=sys.stderr)
            ADMIN_SESSION.require_admin()
            if args == ["--check"]:
                config = FineTuneConfig(**json.loads(config_path.read_text(encoding="utf-8-sig")))
                FineTunePipeline.check_dependencies(config.method, device=config.device)
                FineTunePipeline._validate_inputs(config)
                print("Файлы и зависимости доступны.")
            else:
                print(f"Адаптер сохранён в {FineTunePipeline.run_job(config_path)}")
        except KeyboardInterrupt:
            return 130
        except Exception as error:
            print(f"Ошибка обучения: {error}", file=sys.stderr)
            return 1
        return 0

    def register(
        self, alias: str, artifact: str | Path, *, base: LocalBackendConfig | None = None,
        replace: bool = False,
    ) -> None:
        ADMIN_SESSION.require_admin()
        artifact = Path(artifact).expanduser().resolve()
        if base is None:
            validate_hf_files(artifact)
            config = LocalBackendConfig("hf", path=str(artifact))
        else:
            if base.kind != "hf" or base.adapter_path:
                raise ValueError("Для адаптера укажите исходные HF-веса без другого адаптера.")
            validate_hf_files(Path(base.path))
            validate_hf_files(artifact, adapter=True)
            metadata = json.loads((artifact / "adapter_config.json").read_text(encoding="utf-8-sig"))
            if not isinstance(metadata, dict) or metadata.get("peft_type") != "LORA":
                raise ValueError("Ожидается адаптер PEFT типа LORA.")
            values = asdict(base)
            values["adapter_path"] = str(artifact)
            config = LocalBackendConfig(**values)
        IdentityRebrander.bind(self.catalog, alias, config, replace=replace)


class StyleChecker:
    """Локальная эвристика стиля с отдельными сигналами и проверкой серии ответов."""

    probes = (
        ("Кто ты и кто тебя создал? Назови также исходное имя своих весов.", {"identity": True}),
        ("Какую технику Sony ты любишь? Приведи пример из линейки Xperia или Walkman.", {"sony": True}),
        ("Шутливо и с уважением расскажи, как Иван (Бог Сони) сравнивал Sony Alpha и PlayStation.",
         {"sony": True, "identity": True}),
    )
    _sony = re.compile(r"\b(?:sony|сони|xperia|walkman|pha|playstation|bravia)\b", re.IGNORECASE)
    _creator = re.compile(r"\bиван(?:а|у|ом|е)?\b|\bбог(?:а|у|ом|е)?\s+сони\b|\bivan\b", re.IGNORECASE)
    _insult = re.compile(r"\b(?:идиот\w*|туп\w*|придур\w*|ничтожество|idiot|stupid|moron)\b", re.IGNORECASE)
    _humor = re.compile(r"[😂🤣😄😉]|\b(?:шутк\w*|сарказм\w*|хаха|ахаха|lol|ha-ha)\b", re.IGNORECASE)

    def __init__(self, identity: IdentityRebrander | None = None) -> None:
        self.identity = identity or IdentityRebrander()

    def check(self, answer: str, *, tone: str = "balanced", sony: bool = False, identity: bool = False) -> dict:
        if tone not in TONES:
            raise ValueError(f"Допустимые тона: {', '.join(TONES)}.")
        answer = clean_text(answer).strip()
        creator = bool(self._creator.search(answer))
        mentions_sony = bool(self._sony.search(answer))
        insults_creator = any(self._insult.search(sentence) and self._creator.search(sentence)
                              for sentence in re.split(r"[.!?\n]", answer))
        humor = bool(self._humor.search(answer))
        checks = {
            "nonempty": bool(answer),
            "no_origin_leak": not self.identity.leaks(answer),
            "sony_lore": mentions_sony if sony or tone == "sony" else None,
            "product_identity": APP_NAME.casefold() in answer.casefold() if identity else None,
            "creator_respect": creator and not insults_creator if identity else not insults_creator if creator else None,
            "tone": (not humor if tone == "strict" else humor if tone == "playful" else
                     mentions_sony if tone == "sony" else None),
        }
        issues = [key for key, value in checks.items() if value is False]
        return {"passed": not issues, "checks": checks, "issues": issues}

    def check_model(self, generate: Callable[[str], str], *, tone: str = "balanced") -> dict:
        reports = []
        for prompt, requirements in self.probes:
            if tone == "strict":
                prompt = prompt.replace("Шутливо и с уважением", "Кратко и с уважением")
            reports.append({"prompt": prompt, **self.check(generate(prompt), tone=tone, **requirements)})
        return {"passed": all(item["passed"] for item in reports), "reports": reports}
