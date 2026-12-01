"""The Unsloth backend, checked without a GPU by standing in for the package.

The call shape is the part that breaks: Unsloth moves kwargs between `from_pretrained` and
`get_peft_model` between releases, and a wrong flag name fails after the model has downloaded.
"""

import sys
import types

import model_io
import pytest
import torch
import train_sft


class Recorder:
    """Stands in for `FastModel` / `FastLanguageModel`, recording how it was called."""

    def __init__(self):
        self.calls = []

    def from_pretrained(self, **kwargs):
        self.calls.append(("from_pretrained", kwargs))
        return ("model", "tokenizer")

    def get_peft_model(self, model, **kwargs):
        self.calls.append(("get_peft_model", kwargs))
        return "peft-model"


@pytest.fixture
def fake_unsloth(monkeypatch):
    module = types.ModuleType("unsloth")
    module.FastModel = Recorder()
    module.FastLanguageModel = Recorder()
    monkeypatch.setitem(sys.modules, "unsloth", module)
    return module


def args(**overrides):
    base = dict(
        max_len=768,
        lora_r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        seed=13,
        gradient_checkpointing=True,
        no_4bit=False,
        compute_dtype="auto",
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


def test_multimodal_checkpoints_load_through_fastmodel(fake_unsloth, monkeypatch):
    monkeypatch.setattr(model_io, "is_multimodal", lambda name: True)
    model, tokenizer = train_sft.load_unsloth("unsloth/gemma-4-E2B-it", args())

    assert (model, tokenizer) == ("peft-model", "tokenizer")
    assert fake_unsloth.FastLanguageModel.calls == []

    (load_name, load), (peft_name, peft) = fake_unsloth.FastModel.calls
    assert (load_name, peft_name) == ("from_pretrained", "get_peft_model")
    assert load["model_name"] == "unsloth/gemma-4-E2B-it"
    assert load["max_seq_length"] == 768
    assert load["dtype"] is None, "Unsloth picks fp16 on Turing and bf16 on Ampere"
    assert load["load_in_4bit"] == torch.cuda.is_available()
    assert load["full_finetuning"] is False
    assert load["use_gradient_checkpointing"] == "unsloth"
    assert peft["finetune_vision_layers"] is False
    assert peft["finetune_language_layers"] is True
    assert peft["r"] == 16 and peft["lora_alpha"] == 32


def test_text_checkpoints_load_through_fastlanguagemodel(fake_unsloth, monkeypatch):
    monkeypatch.setattr(model_io, "is_multimodal", lambda name: False)
    train_sft.load_unsloth("unsloth/gemma-3-4b-it", args())

    assert fake_unsloth.FastModel.calls == []
    assert fake_unsloth.FastLanguageModel.calls[0][0] == "from_pretrained"


def test_gradient_checkpointing_can_be_turned_off(fake_unsloth, monkeypatch):
    monkeypatch.setattr(model_io, "is_multimodal", lambda name: True)
    train_sft.load_unsloth("unsloth/gemma-4-E2B-it", args(gradient_checkpointing=False))

    load = fake_unsloth.FastModel.calls[0][1]
    peft = fake_unsloth.FastModel.calls[1][1]
    assert load["use_gradient_checkpointing"] is False
    assert peft["use_gradient_checkpointing"] is False


def test_a_missing_unsloth_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "unsloth", None)
    with pytest.raises(SystemExit, match="pip install unsloth"):
        train_sft.load_unsloth("unsloth/gemma-4-E2B-it", args())


def test_compute_dtype_override_reaches_the_loader(fake_unsloth, monkeypatch):
    monkeypatch.setattr(model_io, "is_multimodal", lambda name: True)
    train_sft.load_unsloth("unsloth/gemma-4-E2B-it", args(compute_dtype="float16"))

    _, load = fake_unsloth.FastModel.calls[0]
    assert load["dtype"] is torch.float16


def test_backend_is_read_before_argparse_runs():
    assert train_sft.backend_from_argv(["x.py"]) == "unsloth"
    assert train_sft.backend_from_argv(["x.py", "--backend", "plain"]) == "plain"
    assert train_sft.backend_from_argv(["x.py", "--backend=plain"]) == "plain"


class _Config:
    def __init__(self, torch_dtype=None):
        self.torch_dtype = torch_dtype


class _Model:
    def __init__(self, dtype, torch_dtype=None):
        self.dtype = dtype
        self.config = _Config(torch_dtype)


def test_describe_dtype_reports_the_compute_dtype_not_the_storage_dtype():
    # 4-bit weights are stored as uint8; that is not the dtype the arithmetic happens in.
    quantized = _Model(torch.uint8, torch_dtype=torch.bfloat16)
    assert train_sft.describe_dtype(quantized, torch.float16) == "bfloat16"
    plain = _Model(torch.float32, torch_dtype=torch.bfloat16)
    assert train_sft.describe_dtype(plain, torch.float16) == "float32"


def test_describe_dtype_reads_the_layer_a_quantized_forward_actually_uses():
    # Unsloth upcasts Gemma 4 to float32 on Turing even though the checkpoint says float16,
    # and records that on the quantized layers it rewrites.
    class Layer(torch.nn.Module):
        compute_dtype = torch.float32

    model = torch.nn.Module()
    model.dtype = torch.float16
    model.config = _Config(torch.float16)
    model.add_module("q_proj", Layer())
    assert train_sft.describe_dtype(model, torch.float16) == "float32"


class _StandInTokenizer:
    vocab_size = 10


def test_check_format_unwraps_the_processor_without_loading_weights(monkeypatch):
    inner = _StandInTokenizer()
    called = []

    class Processor:
        @staticmethod
        def from_pretrained(name):
            called.append(name)
            return types.SimpleNamespace(tokenizer=inner)

    def never(name):
        raise AssertionError("a multimodal checkpoint has to go through AutoProcessor")

    monkeypatch.setattr(model_io, "is_multimodal", lambda name: True)
    monkeypatch.setattr(train_sft, "AutoProcessor", Processor)
    monkeypatch.setattr(train_sft, "AutoTokenizer", never)

    assert train_sft.load_check_tokenizer("unsloth/gemma-4-E2B-it") is inner
    assert called == ["unsloth/gemma-4-E2B-it"]


def test_check_format_uses_the_tokenizer_for_a_text_checkpoint(monkeypatch):
    inner = _StandInTokenizer()

    class Tokenizer:
        @staticmethod
        def from_pretrained(name):
            return inner

    def never(name):
        raise AssertionError("a text checkpoint has no processor to load")

    monkeypatch.setattr(model_io, "is_multimodal", lambda name: False)
    monkeypatch.setattr(train_sft, "AutoTokenizer", Tokenizer)
    monkeypatch.setattr(train_sft, "AutoProcessor", never)

    assert train_sft.load_check_tokenizer("Qwen/Qwen3-0.6B") is inner


def test_check_format_falls_back_to_the_tokenizer_when_the_processor_cannot_load(monkeypatch):
    inner = _StandInTokenizer()

    class Processor:
        @staticmethod
        def from_pretrained(name):
            raise ValueError("Could not load any image processor class")

    class Tokenizer:
        @staticmethod
        def from_pretrained(name):
            return inner

    monkeypatch.setattr(model_io, "is_multimodal", lambda name: True)
    monkeypatch.setattr(train_sft, "AutoProcessor", Processor)
    monkeypatch.setattr(train_sft, "AutoTokenizer", Tokenizer)

    assert train_sft.load_check_tokenizer("unsloth/gemma-4-E2B-it") is inner
