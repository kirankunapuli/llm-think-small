"""Loading class selection: Gemma 4 is not a causal LM and must not be loaded as one."""

import json
from pathlib import Path

import model_io
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText


def write_config(root: Path, architectures: list[str]) -> Path:
    config = {"model_type": "llama", "architectures": architectures, "hidden_size": 32}
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return root


def test_a_text_checkpoint_loads_through_the_causal_lm_class(tmp_path):
    root = write_config(tmp_path, ["LlamaForCausalLM"])
    assert not model_io.is_multimodal(str(root))
    assert model_io.auto_class(str(root)) is AutoModelForCausalLM


def test_a_conditional_generation_checkpoint_loads_through_image_text_to_text(tmp_path):
    """`google/gemma-4-E2B-it` and `E4B` declare `Gemma4ForConditionalGeneration`.

    `AutoModelForCausalLM` raises on them, and the resulting error names a class the caller
    never asked for, which is how a fine-tune ends before the first step.
    """
    root = write_config(tmp_path, ["Gemma4ForConditionalGeneration"])
    assert model_io.is_multimodal(str(root))
    assert model_io.auto_class(str(root)) is AutoModelForImageTextToText


def test_architectures_are_read_from_the_checkpoint_config(tmp_path):
    root = write_config(tmp_path, ["Gemma4ForConditionalGeneration"])
    assert model_io.architectures(str(root)) == ["Gemma4ForConditionalGeneration"]
