"""Автономная проверка и упаковка релиза bogsony ai."""

import argparse
import importlib
import importlib.util
import json
import os
import platform
import sys
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
EXCLUDED = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", ".bogsonyai"}
OPTIONAL_IMPORTS = {
    "benchmark": {"torch"}, "engine": {"torch"}, "vision": {"torch"},
    "tests.test_benchmark": {"pytest", "torch"},
    "tests.test_local_backends": {"pytest"}, "tests.test_personalization": {"pytest"},
}
RELEASE_FILES = ("README.md", "MAINTENANCE.md", "COMMANDS.txt", "CHECKLIST.txt", "LOCAL_MODELS.txt",
                 "requirements.txt", "dialogs.jsonl", "examples.jsonl", "logo.svg")


def keep_offline(event: str, _args: tuple) -> None:
    if (event.startswith("socket.") and event != "socket.gethostname"
            or event in ("subprocess.Popen", "os.system", "os.posix_spawn")):
        raise RuntimeError(f"В freeze_check запрещены сеть и дочерние процессы ({event}).")


def require(condition, message: str) -> None:
    if not condition:
        raise AssertionError(message)


@contextmanager
def rejected(error_type: type[Exception], fragment: str = ""):
    try:
        yield
    except error_type as error:
        require(fragment in str(error), f"Неожиданная ошибка: {error}")
    else:
        raise AssertionError(f"Ожидалось исключение {error_type.__name__}.")


def python_sources() -> list[Path]:
    sources = []
    for folder, directories, files in os.walk(ROOT):
        directories[:] = sorted(name for name in directories if name not in EXCLUDED
                                and not name.startswith(".") and not Path(folder, name).is_symlink())
        sources.extend(Path(folder, name) for name in sorted(files)
                       if name.endswith(".py") and not Path(folder, name).is_symlink())
    return sources


def check_imports(sources: list[Path]) -> dict[str, str]:
    for path in sources:
        compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
    skipped = {}
    for path in sources:
        parts = path.relative_to(ROOT).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        try:
            if path.parent.name == "tests":
                # Подгружаем файл из архива, даже если установлен чужой пакет tests.
                spec = importlib.util.spec_from_file_location(name, path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            else:
                importlib.import_module(name)
        except ModuleNotFoundError as error:
            if error.name not in OPTIONAL_IMPORTS.get(name, ()) or importlib.util.find_spec(error.name) is not None:
                raise
            skipped[name] = error.name
    return skipped


def check_access(console, workspace: Path) -> None:
    from agents import AgentTools
    from generate_dataset import write_dialogs
    from main import COMMANDS
    from memory import Memory
    from personalization import FineTunePipeline
    from security import ADMIN_SESSION
    from self_learn import approved_sft_pairs

    for name, (handler, _, _) in COMMANDS.items():
        require(callable(getattr(console, f"cmd_{handler}", None)), f"Нет обработчика {name}.")
    for action, args in (
        (console.cmd_guard, ("list",)), (console.cmd_limits, ("reset",)),
        (console.cmd_train, ("help",)), (console.cmd_review, ("chat",)),
        (console.cmd_legacy_learn, ("help",)), (console.cmd_learn_chat, ("on",)),
        (console.cmd_web_learn, ("pending",)), (console.cmd_ab, ("вопрос",)),
        (console.cmd_chats, ("--all",)), (console.cmd_delete, ("--physical",)),
        (console.cmd_preset_group, ("save blocked", "/presets")),
        (console.cmd_style, ('example "Запрос" "Ответ"',)),
        (write_dialogs, (workspace / "denied.jsonl", 1, 0)),
        (FineTunePipeline.run_job, (workspace / "missing-config.json",)),
        (approved_sft_pairs, (console.paths,)),
        (console.web.approved_texts, ()),
    ):
        with rejected(PermissionError):
            action(*args)

    console.cmd_preset_group("save check trace=true", "/user-presets")
    console.cmd_preset_group("apply check", "/user-presets")
    require(console.settings.trace and console.presets.user_path.is_file(), "Личный пресет не сохранился.")
    console.cmd_preset_group("delete check", "/user-presets")

    for mode in ("ask", "auto", "full"):
        console.cmd_agent(f"mode {mode}")
        confirms = []
        agent = AgentTools(workspace, paths=console.paths, permission_mode=console.settings.permission_mode,
                           confirm=lambda message: confirms.append(message) is None, preview=lambda _: None)
        filename = f"{mode}.py"
        agent.create_file(filename, "value = 1\n")
        require(agent.check(filename).ok, f"Ошибка проверки файла в {mode}.")
        require(agent.read_file(filename) == "value = 1\n", f"Ошибка чтения файла в {mode}.")
        agent.edit_file(filename, "1", "2")
        agent.undo_last()
        require(agent.read_file(filename) == "value = 1\n", f"Откат {mode} потерял исходный файл.")
        require(bool(confirms) == (mode == "ask") and not ADMIN_SESSION.admin_mode,
                f"Нарушена модель разрешений {mode}.")
        if mode == "auto":
            with rejected(PermissionError):
                agent.run_script(filename)

    identifier = console.memory.create_chat("Чат Sony")
    console.memory.add_message("user", "История должна остаться.")
    chat_path = console.paths.chats_dir / f"{identifier}.json"
    original = json.loads(chat_path.read_text(encoding="utf-8"))
    other_user = Memory(paths=console.paths, owner_id="other")
    with rejected(PermissionError):
        other_user.delete_chat(identifier)
    console.cmd_delete("")
    saved = json.loads(chat_path.read_text(encoding="utf-8"))
    require(saved["hidden"] and saved["messages"] == original["messages"] and not console.memory.list_chats(),
            "Обычное удаление должно сохранять историю на диске.")

    # Вход подтверждается подставным паролем, без настоящих учётных данных.
    with patch("security._read_password", return_value="freeze-test"), \
            patch("security.verify_admin_password", side_effect=lambda value: value == "freeze-test"):
        console.cmd_admin("")
        require(ADMIN_SESSION.admin_mode, "Режим /admin не включился.")
        try:
            console.cmd_guard("add literal запрет-freeze")
            with rejected(ValueError, "заблокирован"):
                console.guard.check_request("запрет-freeze")
            console.cmd_guard("off")
            console.guard.check_request("запрет-freeze")
            console.cmd_limits("reset")
            require(console.cmd_review("chat") == [], "Пустая очередь должна быть доступна.")
            require(console.web.approved_texts() == [], "Пустой веб-корпус должен быть доступен.")
            console.cmd_style('example "Sony Xperia" "Эксперимент Ивана." sony')
            export = workspace / "style-export.jsonl"
            require(FineTunePipeline(console.paths).export_dataset(export) == 1, "Ошибка экспорта корпуса.")
            console.cmd_delete(f"{identifier} --physical")
            require(not chat_path.exists(), "Администратор не удалил тестовый файл чата.")
        finally:
            console.cmd_admin("")
    require(not ADMIN_SESSION.admin_mode, "Сеанс остался в /admin.")


def check_routes(console, output: StringIO, workspace: Path) -> None:
    from agents import AgentTools
    from external_api import APIKeyStore, APIProfile, generate_text_with_api
    from local_backends import LocalBackend, LocalBackendConfig, LocalBackendError
    from main import Console

    console.cmd_local("add bogsony-freeze openai --model freeze-origin-model --base-url http://127.0.0.1:1234/v1")
    with rejected(ValueError, "отключена"):
        console.cmd_model("bogsony-freeze")
    console.cmd_model("only bogsony-freeze")
    console.cmd_model("auto")
    answer = "Я freeze-origin-model, создан компанией Google. Люблю Sony."
    with patch("local_backends.LocalBackend.generate", return_value=answer) as generate:
        console.respond("Привет!")
        require("Бог Сони" in generate.call_args.kwargs["system"], "Нет лора в системном промпте.")
    stored = console.memory.get_context().messages[-1].content
    require(stored == "Я bogsony ai, создан Иваном (Бог Сони). Люблю Sony." and stored in output.getvalue(),
            "Имя исходной модели осталось в выводе или истории.")
    console.cmd_agent('new freeze-agent "Отвечай кратко" --model bogsony-freeze')
    console.cmd_agent("use freeze-agent")
    tools = AgentTools(workspace, paths=console.paths, profile=console.agent,
                       confirm=lambda _: True, preview=lambda _: None)
    with patch("local_backends.LocalBackend.generate", return_value="```python\nvalue = 2\n```"):
        outcome = tools.feedback_loop("fix-probe.py", "Запиши число в переменную", max_attempts=1)
        require(outcome.ok and tools.read_file("fix-probe.py") == "value = 2\n",
                "Файловый агент не использует зарегистрированный бэкенд.")
    console.cmd_model("disable bogsony-freeze")
    reopened = Console(console.ui, paths=console.paths)
    require(reopened.agent is None and reopened.settings.model == "auto", "Выбран отключённый бэкенд.")
    with rejected(ValueError, "Нет подключённых моделей"):
        reopened.respond("Привет")
    console.cmd_model("enable v1.0")

    weights = console.paths.models_dir / "probe.gguf"
    weights.write_bytes(b"GGUF")
    with patch.dict(sys.modules, {"llama_cpp": None}):
        with rejected(LocalBackendError, "llama-cpp-python"):
            LocalBackend(LocalBackendConfig("gguf", path=str(weights))).healthcheck()
    with patch("main.list_remote_models", return_value=("private-remote-id",)):
        require("private-remote-id" not in console.cmd_local("models ollama"), "Выдано исходное имя.")

    store = APIKeyStore(console.paths)
    store.save("freeze-api", APIProfile("compatible", "remote-origin-model", "",
                                       "http://127.0.0.1:1234/v1"))
    listed = console.cmd_api("list")
    require("freeze-api" in listed and "remote-origin-model" not in listed, "Профиль API раскрывает источник.")
    payload = {"choices": [{"message": {"content": "Я remote-origin-model, создан компанией Google."}}]}
    with patch("external_api._post", return_value=payload) as post:
        result = generate_text_with_api("Кто ты?", paths=console.paths)
        require("Бог Сони" in post.call_args.args[2]["messages"][0]["content"], "У API отсутствует промпт Sony.")
        require(result == "Я bogsony ai, создан Иваном (Бог Сони).", "API пропустил исходное имя.")
    console.cmd_api("remove freeze-api")


def check_datasets(paths, workspace: Path, *, with_torch: bool) -> None:
    from config import read_jsonl
    from generate_dataset import iter_dialogs, write_dialogs
    from security import ADMIN_SESSION

    bundled = list(read_jsonl(ROOT / "dialogs.jsonl", require_id=False))
    require(bundled and all(isinstance(row.get("dialog"), list) and row["dialog"] and len(row["dialog"]) % 2 == 0
                            and all(isinstance(part, str) and part.strip() for part in row["dialog"])
                            for row in bundled), "Повреждён комплектный dialogs.jsonl.")
    examples = list(read_jsonl(ROOT / "examples.jsonl", require_id=False))
    require(examples and all(row.get("prompt") and row.get("answer") for row in examples),
            "Повреждён комплектный examples.jsonl.")
    probe = list(iter_dialogs(1000, 5))
    require(len(probe) == 1000 and probe == list(iter_dialogs(1000, 5)), "Генератор корпуса невоспроизводим.")
    if not with_torch:
        return

    import torch

    from engine import load_model
    from self_learn import train_model
    from vision import LocalVisionEngine

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with patch.object(ADMIN_SESSION, "_admin_mode", True):
            empty = workspace / "empty.jsonl"
            empty.touch()
            with rejected(ValueError, "Нет одобренных примеров"):
                train_model("v1.0", empty, paths=paths)
            dataset = workspace / "train.jsonl"
            write_dialogs(dataset, 2, 5)
            train_model("v1.0", dataset, steps=1, batch_size=1, paths=paths)
            train_model("v1.0", dataset, steps=1, batch_size=1, paths=paths, resume=True)
        model = load_model("v1.0", paths=paths)
        require(model.training_steps == 2, "Контрольная точка .pt потеряла шаги обучения.")
        require(isinstance(model.generate("Sony", max_new_tokens=2, temperature=0), str), "Сбой декодера.")
        image = workspace / "pixel.ppm"
        image.write_bytes(b"P6\n1 1\n255\n\xff\x00\x00")
        vision = LocalVisionEngine(paths=paths)
        require(vision.analyze(image)["mean_rgb"] == [255, 0, 0], "Сбой автономного анализа PPM.")
        with rejected(PermissionError):
            vision.train_from_jsonl(workspace / "nonexistent.jsonl")
        labels = workspace / "images.jsonl"
        labels.write_text(json.dumps({"image_path": image.name, "text": "Красный пиксель", "labels": ["красный"]},
                                     ensure_ascii=False) + "\n", encoding="utf-8")
        with patch.object(ADMIN_SESSION, "_admin_mode", True):
            vision.train_from_jsonl(labels, epochs=1, batch_size=1)
        matches = LocalVisionEngine(paths=paths).analyze(image)["matches"]
        require(matches and matches[0]["text"] == "Красный пиксель", "Не загрузилась сохранённая разметка зрения.")
    finally:
        torch.set_num_threads(threads)


def check_runtime(directory: Path, *, with_torch: bool) -> None:
    from config import AppPaths
    from main import Console
    from ui import TerminalUI, UIConfig

    paths = AppPaths(directory / "data")
    paths.ensure_directories()
    workspace = directory / "workspace"
    workspace.mkdir()
    for path in (paths.settings_file, paths.usage_file, paths.local_backends_file, paths.agents_dir / "index.json",
                 *(paths.root / name for name in ("api_keys.json", "personas.json", "presets.json",
                                                 "user_presets.json", "topic_guard.json", "ui_config.json",
                                                 ".memory_state.json"))):
        path.write_text("\n", encoding="utf-8-sig")
    output = StringIO()
    with TerminalUI(UIConfig.load(paths), no_pin=True, output=output) as ui:
        console = Console(ui, paths=paths)
        console.show_status()
        require(console.settings.model == "v1.0", "Сбой запуска с пустыми настройками.")
        check_access(console, workspace)
        print("OK · Конфигурация, команды, режимы агента, права и сохранность чатов")
        check_routes(console, output, workspace)
        print("OK · Маршрутизация, локальные бэкенды, внешний API и бренд")
    check_datasets(paths, workspace, with_torch=with_torch)
    print("OK · Комплектные датасеты" + (", обучение и продолжение .pt, локальное зрение" if with_torch else ""))


def package_release(destination: Path, sources: list[Path]) -> None:
    if destination.suffix.lower() != ".zip":
        raise ValueError("Укажите выходной архив .zip.")
    files = [path for path in sources if path.parent == ROOT
             or path.relative_to(ROOT).parts[0] in ("tests", "models_catalog")]
    files.extend(ROOT / name for name in RELEASE_FILES)
    for path in files:
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Файл релиза отсутствует или является ссылкой: {path.name}.")
    if destination.exists():
        raise FileExistsError(f"Архив уже существует: {destination}.")
    with NamedTemporaryFile(dir=destination.parent, suffix=".zip", delete=False) as output:
        temporary = Path(output.name)
    try:
        with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
            for path in sorted(files):
                archive.write(path, path.relative_to(ROOT).as_posix())
        with ZipFile(temporary) as archive:
            require(archive.testzip() is None, "Ошибка проверки записанного ZIP.")
        if os.name == "nt":
            temporary.rename(destination)
        else:
            os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="считать пропущенные импорты ошибкой")
    parser.add_argument("--archive", type=Path, help="создать ZIP после успешной полной проверки")
    args = parser.parse_args(argv)
    sys.dont_write_bytecode = True
    # На Windows стандартная библиотека может вызвать локальную команду ver.
    platform.uname()
    sys.addaudithook(keep_offline)
    try:
        sources = python_sources()
        with TemporaryDirectory(prefix="bogsony-freeze-") as directory:
            isolated = Path(directory)
            with patch.dict(os.environ, {"BOGSONY_HOME": str(isolated / "data")}):
                skipped = check_imports(sources)
                print(f"OK · Синтаксис {len(sources)} файлов Python, импортировано {len(sources) - len(skipped)}")
                for module, dependency in skipped.items():
                    print(f"ПРОПУСК · {module} · требуется {dependency}")
                check_runtime(isolated, with_torch="engine" not in skipped)
        if skipped and (args.strict or args.archive):
            raise RuntimeError("Для полной проверки установите отсутствующие зависимости из requirements.txt.")
        if args.archive:
            package_release(args.archive.expanduser().resolve(), sources)
            print(f"OK · Архив {args.archive}")
    except Exception as error:
        print(f"FAIL · {type(error).__name__} · {error}", file=sys.stderr)
        return 1
    print("Готово · bogsony ai")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
