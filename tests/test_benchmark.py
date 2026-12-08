import json
from types import SimpleNamespace

import pytest

import benchmark
from config import AppPaths
from engine import ByteTokenizer
from limits import TokenUsage
from models_catalog import ModelCatalog


SOLUTIONS = {
    "py-square": "def f(x): return x**2 + 1",
    "py-max": "def f(a,b): return a if a > b else b",
    "py-even": "def f(x): return 1 if x % 2 == 0 else 0",
}


@pytest.mark.parametrize("source", [
    "import os\ndef f(x): return 1",
    "def f(x): return x.__class__",
    "def f(x): return open('owned', 'w')",
    "def f(x=print('executed')): return 1",
    "def f(x): return 10**(10**8)",
    "def f(x): return (1,)*1000000",
    "def f(x): return 1//0",
    "def f(x): return 1",
])
def test_python_check_rejects_unsupported_or_wrong_code(source):
    assert benchmark.CASES[0].check(source)


@pytest.mark.parametrize("case_id,source", list(SOLUTIONS.items()))
def test_python_check_runs_valid_expressions(case_id, source):
    case = next(case for case in benchmark.CASES if case.id == case_id)
    fenced = chr(96) * 3
    assert case.check(f"{fenced}python\n{source}\n{fenced}") is None


def test_json_check_is_strict():
    case = next(case for case in benchmark.CASES if case.id == "instr-json")
    assert case.check('{"ok": true}') is None
    for wrong in ('{"ok": 1}', '{"ok": false, "ok": true}', '[["ok", true]]', '{"ok": true}\nDone.'):
        assert case.check(wrong)


@pytest.mark.parametrize("model_id,window", [("v1.0-trash", 64), ("v1.0", 128), ("vSONY-ultra", 512)])
def test_benchmark_report_and_memory(tmp_path, monkeypatch, model_id, window):
    paths = AppPaths(tmp_path)
    tokenizer = ByteTokenizer()
    single_turn = {
        case.question: SOLUTIONS.get(case.id, case.expected)
        for case in benchmark.CASES if not case.memory
    }

    def generate(prompt, *, max_new_tokens, temperature, on_usage):
        assert temperature == 0
        if benchmark._MEMORY_QUESTION in prompt:
            answer = benchmark._KEY if benchmark._KEY in prompt else "NONE"
        else:
            answer = single_turn[prompt.removeprefix("user: ").removesuffix("\nassistant: ")]
        output_count = len(tokenizer.encode(answer, eos=True))
        assert output_count <= max_new_tokens
        on_usage(TokenUsage(len(tokenizer.encode(prompt, bos=True)), output_count))
        return answer

    model = SimpleNamespace(spec=ModelCatalog(paths).get_spec(model_id), tokenizer=tokenizer,
                            device="cpu", config=SimpleNamespace(block_size=window), training_steps=7,
                            generate=generate)
    monkeypatch.setattr(benchmark, "load_model", lambda *args, **kwargs: model)

    report = benchmark.run_benchmark(model_id, paths=paths)
    data = json.loads(report.path.read_text(encoding="utf-8"))
    assert report.path.parent == paths.benchmarks_dir
    assert report.training_steps == 7
    assert report.total.passed == len(benchmark.CASES) == len(data["cases"])
    assert report.total.tokens_per_second > 0
    assert not paths.chats_dir.exists()
    memory = {case["id"]: case["prompt"] for case in data["cases"] if case["id"].startswith("mem-")}
    assert benchmark._KEY in memory["mem-recall"]
    assert benchmark._KEY not in memory["mem-eviction"]
    assert benchmark._KEY not in memory["mem-new-chat"]
