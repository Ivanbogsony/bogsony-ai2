"""Общие настройки и расположение пользовательских данных bogsony ai."""

import json
import os
import shutil
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import MappingProxyType

from security import ADMIN_SESSION


APP_NAME = "bogsony ai"
DATA_DIR = Path(os.environ.get("BOGSONY_HOME") or Path.home() / ".bogsonyai").expanduser()
K = 1024
M = 1_000_000
DEFAULT_MODEL_ID = "v1.0"
FLAGSHIP_MODEL_ID = "vSONY-ultra"
HISTORY_SUMMARY_CHARS = 4096


@dataclass(frozen=True, slots=True)
class AppPaths:
    root: Path = DATA_DIR

    @property
    def models_dir(self) -> Path:
        return self.root / "models"

    @property
    def chats_dir(self) -> Path:
        return self.root / "chats"

    @property
    def agents_dir(self) -> Path:
        return self.root / "agents"

    @property
    def benchmarks_dir(self) -> Path:
        return self.root / "benchmarks"

    @property
    def settings_file(self) -> Path:
        return self.root / "settings.json"

    @property
    def usage_file(self) -> Path:
        return self.root / "usage.json"

    @property
    def local_backends_file(self) -> Path:
        return self.root / "local_backends.json"

    def ensure_directories(self) -> None:
        for directory in (self.models_dir, self.chats_dir, self.agents_dir, self.benchmarks_dir):
            directory.mkdir(parents=True, exist_ok=True)


PATHS = AppPaths()
MODELS_DIR = PATHS.models_dir
CHATS_DIR = PATHS.chats_dir
AGENTS_DIR = PATHS.agents_dir
SETTINGS_FILE = PATHS.settings_file
USAGE_FILE = PATHS.usage_file

THINKING_MODES = MappingProxyType({
    1: "ultra fast",
    2: "fast",
    3: "normal",
    4: "deep",
    5: "max",
    6: "ultra",
    7: "ultra(fast)",
})
DEFAULT_THINKING_MODE = 3


@dataclass(frozen=True, slots=True)
class LocalModelConfig:
    block_size: int = 128
    embedding_dim: int = 64
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.0

    def __post_init__(self) -> None:
        for name in ("block_size", "embedding_dim", "num_layers", "num_heads"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} должен быть положительным целым числом.")
        if self.embedding_dim % self.num_heads:
            raise ValueError("embedding_dim должен делиться на num_heads.")
        if not isinstance(self.dropout, (int, float)) or not 0 <= self.dropout < 1:
            raise ValueError("dropout должен лежать в диапазоне [0, 1).")


LOCAL_PRESETS = MappingProxyType({
    "tiny": LocalModelConfig(),
    "small": LocalModelConfig(block_size=256, embedding_dim=128, num_layers=4),
    "medium": LocalModelConfig(block_size=512, embedding_dim=256, num_layers=6, num_heads=8),
})


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Синхронизирует доступ к файлу данных между потоками и процессами."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_config_object(path: Path) -> dict:
    """Читает JSON-настройки, включая пустой файл и UTF-8 с BOM."""
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    try:
        data = json.loads(raw) if raw.strip() else {}
    except ValueError as error:
        raise ValueError(f"Некорректный JSON в {path.name}.") from error
    if not isinstance(data, dict):
        raise ValueError(f"В {path.name} ожидается JSON-объект.")
    return data


def read_jsonl(path: Path, *, require_id: bool = True) -> Iterator[dict]:
    try:
        source = path.open(encoding="utf-8-sig")
    except FileNotFoundError:
        return
    with source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict) or (require_id and not isinstance(record.get("id"), str)):
                    raise ValueError
            except ValueError as error:
                raise ValueError(f"Некорректная запись в {path.name}, строка {number}.") from error
            yield record


def append_training_jsonl(path: Path, records: Iterable[dict]) -> None:
    """Атомарно добавляет учебные записи под блокировкой вызывающего кода."""
    ADMIN_SESSION.require_admin()
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode("utf-8")
    if not data:
        return
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as output:
        temporary = Path(output.name)
        try:
            if path.exists():
                with path.open("rb") as source:
                    shutil.copyfileobj(source, output)
                    if source.tell():
                        source.seek(-1, os.SEEK_END)
                        if source.read(1) != b"\n":
                            output.write(b"\n")
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
            output.close()
            ADMIN_SESSION.require_admin()
            os.replace(temporary, path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)
