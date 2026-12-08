"""Каталог спецификаций и независимое подключение моделей."""

import json
import os
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile

from config import DEFAULT_MODEL_ID, PATHS, AppPaths, file_lock, read_config_object
from local_backends import LocalBackendConfig, LocalBackendError, LocalBackendStore, validate_alias

from . import gen1, gen2, gen3, gen4, gen5, gen6, gen7, gen8, gen9, gen10, vsony_ultra
from .spec import Generation, HistoryMessage, HistoryWindow, ModelSpec


__all__ = ["HistoryMessage", "HistoryWindow", "ModelCatalog", "ModelSpec"]

_SPECS = {
    spec.id: spec
    for module in (gen1, gen2, gen3, gen4, gen5, gen6, gen7, gen8, gen9, gen10, vsony_ultra)
    for spec in module.MODELS
}
_ENABLED_KEY = "enabled_models"


class ModelCatalog:
    def __init__(self, paths: AppPaths = PATHS) -> None:
        self.paths = paths
        self.local_backends = LocalBackendStore(paths)

    @staticmethod
    def is_builtin(model_id: str) -> bool:
        return model_id in _SPECS

    def local_configs(self) -> dict[str, LocalBackendConfig]:
        configs = self.local_backends.list()
        builtin_names = {model_id.casefold() for model_id in _SPECS}
        for alias in configs:
            if alias.casefold() in builtin_names:
                raise LocalBackendError(f"Локальный ID {alias!r} занят встроенной моделью.")
        return configs

    def register_local(self, alias: str, config: LocalBackendConfig, *, replace: bool = False) -> None:
        validate_alias(alias)
        if any(alias.casefold() == model_id.casefold() for model_id in _SPECS):
            raise ValueError(f"ID {alias!r} занят встроенной моделью.")
        self.local_backends.register(alias, config, replace=replace)

    @staticmethod
    def _local_spec(alias: str, config: LocalBackendConfig) -> ModelSpec:
        return ModelSpec(alias, Generation(None, "локальная сборка bogsony ai"), "не указано",
                         config.ctx, config.history_limit, config.max_tokens, config.burn_rate,
                         f"bogsony ai · {alias}")

    def list_specs(self) -> tuple[ModelSpec, ...]:
        """Возвращает справочник, включая отключённые позиции."""
        return (*_SPECS.values(), *(self._local_spec(alias, cfg) for alias, cfg in self.local_configs().items()))

    def get_spec(self, model_id: str) -> ModelSpec:
        if model_id in _SPECS:
            return _SPECS[model_id]
        if (cfg := self.local_configs().get(model_id)) is not None:
            return self._local_spec(model_id, cfg)
        raise ValueError(f"Неизвестная модель: {model_id!r}")

    def list_available(self) -> tuple[ModelSpec, ...]:
        """Возвращает только модели, подключённые в текущих настройках."""
        enabled = self._get_enabled_ids()
        return tuple(spec for spec in self.list_specs() if spec.id in enabled)

    def get_available(self, model_id: str) -> ModelSpec:
        spec = self.get_spec(model_id)
        if model_id not in self._get_enabled_ids():
            raise ValueError(f"Модель {model_id} отключена. Подключите её через enable или only.")
        return spec

    def get_builtin_available(self, model_id: str) -> ModelSpec:
        spec = self.get_available(model_id)
        if not self.is_builtin(spec.id):
            raise ValueError(f"Модель {model_id} подключена для чата. Эта команда требует веса .pt bogsony ai.")
        return spec

    def get_local_available(self, alias: str) -> tuple[ModelSpec, LocalBackendConfig]:
        config = self.local_configs().get(alias)
        if config is None:
            raise ValueError(f"Неизвестный локальный бэкенд: {alias!r}")
        if alias not in self._get_enabled_ids():
            raise ValueError(f"Модель {alias} отключена. Подключите её через enable или only.")
        return self._local_spec(alias, config), config

    def enable(self, model_id: str) -> None:
        spec = self.get_spec(model_id)
        self._change_enabled(lambda enabled: enabled | {spec.id})

    def disable(self, model_id: str) -> None:
        spec = self.get_spec(model_id)
        self._change_enabled(lambda enabled: enabled - {spec.id})

    def only(self, *model_ids: str) -> None:
        selected = {self.get_spec(model_id).id for model_id in model_ids}
        self._change_enabled(lambda _: selected)

    def _get_enabled_ids(self) -> set[str]:
        with file_lock(self.paths.root / ".settings.lock"):
            return self._enabled_ids(self._read_settings())

    def _read_settings(self) -> dict:
        return read_config_object(self.paths.settings_file)

    @staticmethod
    def _enabled_ids(settings: dict) -> set[str]:
        ids = settings.get(_ENABLED_KEY, [DEFAULT_MODEL_ID])
        if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
            raise ValueError(f"Поле {_ENABLED_KEY} должно содержать список идентификаторов моделей.")
        return set(ids)

    def _change_enabled(self, change: Callable[[set[str]], set[str]]) -> None:
        with file_lock(self.paths.root / ".settings.lock"):
            settings = self._read_settings()
            enabled = change(self._enabled_ids(settings))
            settings[_ENABLED_KEY] = [model_id for model_id in _SPECS if model_id in enabled] + sorted(
                enabled - _SPECS.keys()
            )
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.paths.root, suffix=".tmp", delete=False,
            ) as output:
                temporary_path = Path(output.name)
                try:
                    json.dump(settings, output, ensure_ascii=False, indent=2)
                    output.write("\n")
                    output.close()
                    os.replace(temporary_path, self.paths.settings_file)
                finally:
                    output.close()
                    temporary_path.unlink(missing_ok=True)
