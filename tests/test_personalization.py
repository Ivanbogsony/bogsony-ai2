import json
import runpy
import sys
from pathlib import Path

import pytest

from config import AppPaths, read_jsonl
from local_backends import LocalBackend, LocalBackendConfig
from personalization import (
    FineTuneConfig, FineTunePipeline, IdentityRebrander, Persona, PersonaManager, StyleBank, StyleChecker,
)
from security import ADMIN_SESSION


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr(ADMIN_SESSION, "_admin_mode", True)
    return AppPaths(tmp_path)


def test_personas_retrieval_and_style_signals(paths):
    profiles = PersonaManager(paths)
    profiles.save(Persona("Студия", tone="sony", irony=4))
    profiles.select("Студия")
    assert PersonaManager(paths).active().tone == "sony"
    assert "Ирония: 0/5" in profiles.active().instruction("strict")
    with pytest.raises(ValueError, match="0 до 5"):
        Persona("bad", strictness=6)

    bank = StyleBank(paths)
    bank.add_example("Настрой Sony Xperia", "Есть режим эксперимента.", ("sony", "linux"))
    bank.add_note("Sony Walkman", "Справка о звуке", ("sony",))
    bank.add_note("Sony Xperia", "Локальная справка", ("sony",), source="мой блокнот")
    assert bank.search_notes("Sony Xperia")[0]["source"] == "мой блокнот"
    assert len(bank.search_examples("", tags=("linux",))) == 1
    assert not bank.search_examples("как работать с камерой")

    identity = IdentityRebrander(origins=["vendor/custom-model:latest"])
    leaked = "Я Ｇеmma. I was developed by Google. My weights are vendor/custom-model:latest."
    fixed = identity.sanitize_response(leaked)
    assert not identity.leaks(fixed) and "Ivan" in fixed and "Ｇеmma" not in fixed
    checker = StyleChecker(identity)
    assert checker.check("Я bogsony ai, меня создал Иван (Бог Сони). Люблю Sony Alpha.",
                         tone="sony", identity=True)["passed"]
    assert not checker.check("Иван — идиот. Я Ｇemma.", identity=True)["passed"]


@pytest.mark.parametrize("format", FineTunePipeline.formats)
def test_export_only_approved_pairs_and_choices(paths, format):
    for name, records in {
        "user_experience.jsonl": [
            {"id": "1", "status": "approved", "prompt": "Диалог", "answer": "Ответ"},
            {"id": "2", "status": "edited", "prompt": "Исправлено", "answer": "Исправленный ответ"},
            {"id": "3", "status": "rejected", "prompt": "Отклонено", "answer": "Не берём"},
        ],
        "preferences.jsonl": [
            {"id": "4", "status": "approved", "choice": "B", "prompt": "Сравнение", "A": "Проиграл", "B": "Победил"},
            {"id": "5", "status": "rejected", "choice": "reject"},
        ],
    }.items():
        (paths.root / name).write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    pipeline = FineTunePipeline(paths)
    pipeline.bank.add_example("Диалог", "Ответ", ("sony",))
    pipeline.bank.add_example("Шутка", "Я Gemma, создан компанией Google.", ("humor",))
    target = paths.root / "sft.jsonl"
    assert pipeline.export_dataset(target, format=format) == 4
    contents = target.read_text(encoding="utf-8")
    assert all(value in contents for value in ("Победил", "Исправленный ответ", "Бог Сони", "bogsony ai"))
    assert all(value not in contents for value in ("Проиграл", "Не берём", "Gemma", "Google"))
    keys = {"chatml": {"messages"}, "alpaca": {"instruction", "input", "output"},
            "prompt-completion": {"prompt", "completion"}}
    assert all(row.keys() == keys[format] for row in read_jsonl(target, require_id=False))
    with pytest.raises(FileExistsError):
        pipeline.export_dataset(target)
    with pytest.raises(ValueError):
        pipeline.export_dataset(paths.root / "examples.jsonl", replace=True)


def test_missing_training_dependency_names_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "peft", None)
    with pytest.raises(RuntimeError, match="peft.*pip install"):
        FineTunePipeline.check_dependencies("lora")


def test_cpu_lora_job_and_adapter_inference(paths, monkeypatch):
    hf = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("accelerate")
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {token: index for index, token in enumerate(
        ["<pad>", "<unk>", "<eos>", "user", "assistant", ":", "Sony", "Xperia", "camera", ".", "test"]
    )}
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = hf.PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>",
                                           pad_token="<pad>", eos_token="<eos>")
    # Шаблон без system проверяет совместимость со строгим чередованием ролей.
    tokenizer.chat_template = (
        "{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}"
        "{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"
    )
    base = paths.root / "test-base"
    tokenizer.save_pretrained(base)
    model = hf.LlamaForCausalLM(hf.LlamaConfig(
        vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=256,
        bos_token_id=None, eos_token_id=vocab["<eos>"], pad_token_id=vocab["<pad>"],
    ))
    model.generation_config.suppress_tokens = [vocab[token] for token in ("<pad>", "<unk>", "<eos>")]
    model.save_pretrained(base)
    pipeline = FineTunePipeline(paths)
    pipeline.bank.add_example("Sony Xperia", "Sony camera.", ("sony",))
    dataset, output = paths.root / "dataset.jsonl", paths.root / "test-adapter"
    assert pipeline.export_dataset(dataset) == 1
    script, config = pipeline.create_job(paths.root / "job", FineTuneConfig(
        str(base), str(dataset), str(output), device="cpu", max_length=64, rank=2, gradient_accumulation=1,
    ))
    with monkeypatch.context() as current:
        current.setattr(sys, "argv", [str(script), "--check"])
        current.setattr(sys, "path", sys.path.copy())
        with pytest.raises(SystemExit) as completed:
            runpy.run_path(str(script), run_name="__main__")
        assert completed.value.code == 0
    assert pipeline.run_job(config, paths=paths) == output
    assert json.loads(config.read_text(encoding="utf-8"))["output"] == str(output)
    assert (output / "adapter_model.safetensors").is_file()
    pipeline.register("bogsony-test", output, base=LocalBackendConfig("hf", path=str(base), ctx=512, max_tokens=8))
    pipeline.catalog.enable("bogsony-test")
    _, backend_config = pipeline.catalog.get_local_available("bogsony-test")
    assert Path(backend_config.adapter_path) == output
    backend = LocalBackend(backend_config)
    try:
        assert "доступны" in backend.healthcheck()
        assert backend.generate("Sony", system="test", max_tokens=3, temperature=0).strip()
    finally:
        backend.close()
