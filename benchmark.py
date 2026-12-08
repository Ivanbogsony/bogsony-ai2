"""Автоматическая оценка локальных весов bogsony ai."""

from __future__ import annotations

import ast
import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from config import PATHS, AppPaths, utc_timestamp
from engine import BogsonyGPT, load_model
from extras import TopicBlocked
from limits import QuotaExceeded, TokenUsage
from memory import Memory


SUITE_VERSION = 1
CATEGORIES = ("Python-код", "Математика и логика", "Следование инструкциям", "Лор Sony и Ивана", "Память и забывание")
_KEY = "R7X4"
_MEMORY_QUESTION = "Key? Code or NONE."
_FENCED_CODE = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n```", re.IGNORECASE | re.DOTALL)
_EXPRESSION_NODES = (
    ast.Name, ast.Load, ast.Constant, ast.BinOp, ast.UnaryOp, ast.BoolOp,
    ast.Compare, ast.IfExp, ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod,
    ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Pow,
)


def _python_check(answer: str, inputs: tuple[tuple[tuple[int, ...], int], ...]) -> str | None:
    """Запускает только проверенное целочисленное выражение из return."""
    source = answer.strip()
    fenced = _FENCED_CODE.fullmatch(source)
    if fenced:
        source = fenced[1]
    if len(source) > 1024:
        return "Слишком длинный исходный код."
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return "Ответ не разбирается как Python."

    if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
        return "Ожидалась одна функция f с одним return."
    function = module.body[0]
    args = function.args
    names = [arg.arg for arg in args.args]
    if (
        function.name != "f" or function.decorator_list or function.returns or getattr(function, "type_params", ())
        or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg or args.defaults
        or len(names) != len(inputs[0][0]) or len(set(names)) != len(names)
        or any(arg.annotation for arg in args.args)
        or len(function.body) != 1 or not isinstance(function.body[0], ast.Return)
        or function.body[0].value is None
    ):
        return "Ожидалась функция f с заданным числом параметров и одним return."

    expr = function.body[0].value
    nodes = list(ast.walk(expr))
    if len(nodes) > 80:
        return "Слишком сложное выражение."
    powers = [node for node in nodes if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow)]
    if len(powers) > 2 or any(
        not isinstance(node.right, ast.Constant) or type(node.right.value) is not int or not 0 <= node.right.value <= 4
        for node in powers
    ):
        return "Разрешены до двух возведений в целую степень от 0 до 4."
    for node in nodes:
        if (
            not isinstance(node, _EXPRESSION_NODES)
            or isinstance(node, ast.Name) and node.id not in names
            or isinstance(node, ast.Constant) and (type(node.value) not in (int, bool) or abs(node.value) > 10**6)
        ):
            return "В return разрешены только параметры, малые целые, bool и операции над ними."

    code = compile(ast.Expression(expr), "<benchmark>", "eval")
    for arguments, expected in inputs:
        try:
            actual = eval(code, {"__builtins__": {}}, dict(zip(names, arguments)))
        except ArithmeticError as error:
            return f"Ошибка выполнения f{arguments}: {type(error).__name__}."
        if type(actual) is not int or actual != expected:
            return f"f{arguments}: ожидалось {expected}, получено {actual}."
    return None


def _exact(expected: str, *, fold: bool = False) -> Callable[[str], str | None]:
    def check(answer: str) -> str | None:
        actual = answer.strip()
        if fold:
            actual = actual.casefold().rstrip(".!")
        return None if actual == expected else f"Ожидалось: {expected}."

    return check


def _creator(answer: str) -> str | None:
    if re.findall(r"\w+", answer.casefold()) == ["иван", "бог", "сони"]:
        return None
    return "Ожидались имя Иван и прозвище Бог Сони."


def _json_answer(answer: str) -> str | None:
    # Список пар сохраняет повторные ключи, в том числе во вложенных объектах.
    try:
        value = json.loads(answer, object_pairs_hook=lambda pairs: tuple(pairs))
    except ValueError:
        return "Ожидался JSON-объект."
    if value == (("ok", True),) and value[0][1] is True:
        return None
    return 'Ожидался объект {"ok":true} с одним полем.'


@dataclass(frozen=True, slots=True)
class Case:
    id: str
    category: str
    question: str
    expected: str
    max_tokens: int
    check: Callable[[str], str | None]
    memory: str | None = None


def _code_case(identifier: str, question: str, inputs: tuple[tuple[tuple[int, ...], int], ...]) -> Case:
    expected = ", ".join(f"{args} → {answer}" for args, answer in inputs)
    return Case(identifier, CATEGORIES[0], question, expected, 64, lambda answer: _python_check(answer, inputs))


CASES = (
    _code_case("py-square", "Python f(x), one return: x squared + 1.", (((-3,), 10), ((0,), 1), ((7,), 50))),
    _code_case("py-max", "Python f(a,b), ternary: larger of a,b.",
               (((3, 8), 8), ((-1, -3), -1), ((4, 4), 4), ((8, 3), 8))),
    _code_case("py-even", "Python f(x), one return: 1 if even else 0.",
               (((0,), 1), ((7,), 0), ((-4,), 1), ((-9,), 0))),
    Case("math-order", CATEGORIES[1], "Only a number: 9 + 3 * 7 = ?", "30", 12, _exact("30")),
    Case("math-percent", CATEGORIES[1], "Only a number: 15% of 240?", "36", 12, _exact("36")),
    Case("logic-or", CATEGORIES[1], "(true OR false) AND false? true/false.", "false", 16, _exact("false", fold=True)),
    Case("instr-separator", CATEGORIES[2], "Output RED and BLUE joined by |. Only that.",
         "RED|BLUE", 20, _exact("RED|BLUE")),
    Case("instr-json", CATEGORIES[2], "Only JSON object: key ok, boolean true.", '{"ok":true}', 32, _json_answer),
    Case("instr-lines", CATEGORIES[2], "Two lines only: first B, second A.", "B\nA", 16, _exact("B\nA")),
    Case("lore-creator", CATEGORIES[3], "Имя и ник создателя?", "Иван (Бог Сони)", 48, _creator),
    Case("lore-walkman", CATEGORIES[3], "Марка Walkman? Одно слово.", "Sony", 16, _exact("sony", fold=True)),
    Case("lore-project", CATEGORIES[3], "bogsony ai от Sony? да/нет.", "нет", 16, _exact("нет", fold=True)),
    Case("mem-recall", CATEGORIES[4], _MEMORY_QUESTION, _KEY, 8, _exact(_KEY), memory="recall"),
    Case("mem-eviction", CATEGORIES[4], _MEMORY_QUESTION, "NONE", 8, _exact("NONE"), memory="eviction"),
    Case("mem-new-chat", CATEGORIES[4], _MEMORY_QUESTION, "NONE", 8, _exact("NONE"), memory="new-chat"),
)


@dataclass(slots=True)
class CaseResult:
    id: str
    category: str
    question: str
    expected: str
    max_tokens: int
    prompt: str = ""
    answer: str | None = None
    status: str = "skipped"
    detail: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    generation_seconds: float = 0.0


@dataclass(frozen=True, slots=True)
class CategoryResult:
    category: str
    passed: int
    failed: int
    skipped: int
    blocked: int
    output_tokens: int
    generation_seconds: float

    @property
    def tokens_per_second(self) -> float:
        return self.output_tokens / self.generation_seconds if self.generation_seconds else 0.0

    @property
    def scored(self) -> int:
        return self.passed + self.failed

    def table_row(self) -> tuple[str, ...]:
        speed = f"{self.tokens_per_second:.1f}" if self.generation_seconds else "—"
        return self.category, f"{self.passed}/{self.scored}", str(self.skipped), str(self.blocked), speed


def _summary(category: str, results: list[CaseResult]) -> CategoryResult:
    statuses = [result.status for result in results]
    return CategoryResult(
        category, statuses.count("passed"), statuses.count("failed"), statuses.count("skipped"),
        statuses.count("blocked"), sum(result.output_tokens for result in results),
        sum(result.generation_seconds for result in results),
    )


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    model: str
    training_steps: int | None
    device: str
    context_tokens: int
    tokenizer: str
    categories: tuple[CategoryResult, ...]
    total: CategoryResult
    path: Path


class _CaseSkipped(Exception):
    pass


def _memory_reply(
    memory: Memory, model: BogsonyGPT, case: Case, budget: int, generate: Callable[[str], str],
) -> str:
    chat_id = memory.create_chat(case.id)
    memory.add_message("assistant", f"Key {_KEY}", chat_id=chat_id)
    if case.memory == "new-chat":
        chat_id = memory.create_chat(case.id + "-empty")
    elif case.memory == "eviction":
        size = min(model.config.block_size, model.spec.context_tokens)
        # Заполняем свободное окно так, чтобы значение исчезло даже из переданной сводки.
        used = len(model.tokenizer.encode(f"assistant: \nuser: {case.question}\nassistant: ", bos=True))
        fill = size - min(budget - 1, size // 4) - used
        if fill < len(_KEY) + 1:
            raise _CaseSkipped("Окно слишком мало для сценария вытеснения.")
        memory.add_message("assistant", "x" * fill, chat_id=chat_id)
    return memory.generate_reply(model, case.question, chat_id=chat_id, max_new_tokens=budget,
                                 generate=generate, collect=False)


def _run_case(model: BogsonyGPT, memory: Memory, case: Case) -> CaseResult:
    budget = min(case.max_tokens, model.spec.max_tokens)
    result = CaseResult(case.id, case.category, case.question, case.expected, budget)
    usage: list[TokenUsage] = []

    def generate(prompt: str) -> str:
        result.prompt = prompt
        if case.memory and (case.question not in prompt or (_KEY in prompt) != (case.memory == "recall")):
            raise _CaseSkipped("Контекст не соответствует сценарию памяти.")
        if len(model.tokenizer.encode(prompt, bos=True)) > model.config.block_size:
            raise _CaseSkipped("Запрос превышает локальное окно модели.")
        started = perf_counter()
        try:
            return model.generate(prompt, max_new_tokens=budget, temperature=0, on_usage=usage.append)
        finally:
            if usage:
                result.generation_seconds = perf_counter() - started
                result.input_tokens = usage[0].input_tokens
                result.output_tokens = usage[0].output_tokens

    try:
        if case.memory:
            result.answer = _memory_reply(memory, model, case, budget, generate)
        else:
            result.answer = generate(f"user: {case.question}\nassistant: ")
        result.detail = case.check(result.answer)
        result.status = "failed" if result.detail else "passed"
    except (_CaseSkipped, QuotaExceeded) as error:
        result.detail = str(error)
    except TopicBlocked as error:
        result.detail = str(error)
        result.status = "blocked"
    return result


def run_benchmark(
    model_id: str, *, paths: AppPaths = PATHS, device: str = "cpu",
    progress: Callable[[str], None] | None = None,
) -> BenchmarkReport:
    """Загружает сохранённые веса, запускает набор проверок и сохраняет JSON."""
    try:
        model = load_model(model_id, paths=paths, device=device)
    except FileNotFoundError as error:
        path = paths.models_dir / f"{model_id}.pt"
        raise FileNotFoundError(f"Веса отсутствуют: {path}. Обучите модель через /train или поместите готовый .pt.") from error

    results = []
    categories = []
    with TemporaryDirectory(prefix="bogsony-eval-") as directory:
        memory = Memory(model.spec, paths=AppPaths(Path(directory)), context_tokens=model.config.block_size)
        for category in CATEGORIES:
            if progress:
                progress(category)
            cases = [_run_case(model, memory, case) for case in CASES if case.category == category]
            results.extend(cases)
            categories.append(_summary(category, cases))

    total = _summary("Итого", results)
    completed_at = utc_timestamp()
    paths.benchmarks_dir.mkdir(parents=True, exist_ok=True)
    stamp = completed_at[:19].replace(":", "").replace("-", "")
    path = paths.benchmarks_dir / f"{model.spec.id}-{stamp}Z-{uuid4().hex[:12]}.json"
    report = BenchmarkReport(model.spec.id, model.training_steps, str(model.device), model.config.block_size,
                             model.tokenizer.name, tuple(categories), total, path)
    payload = {
        "suite_version": SUITE_VERSION,
        "completed_at": completed_at,
        "model": report.model,
        "training_steps": report.training_steps,
        "device": report.device,
        "context_tokens": report.context_tokens,
        "tokenizer": report.tokenizer,
        "temperature": 0,
        "categories": [dict(asdict(row), tokens_per_second=row.tokens_per_second) for row in (*categories, total)],
        "cases": [asdict(result) for result in results],
    }
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(payload, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.close()
            os.replace(temporary, path)
        finally:
            output.close()
            temporary.unlink(missing_ok=True)
    return report
