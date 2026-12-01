"""Pick the transformers class a checkpoint actually needs.

Gemma 4 E2B/E4B ship as ``Gemma4ForConditionalGeneration``, not as a causal LM. Loading
them with ``AutoModelForCausalLM`` raises, and the error names a class the user never
asked for, so the class is chosen from ``config.architectures`` once and reused by the
trainer, the scorer, and the merge.

Kept separate from the training script so the scorer does not import Unsloth just to learn
which class to load.
"""

from __future__ import annotations

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
)

# Architectures the text-only loader cannot build: the checkpoint carries a vision/audio
# tower and a multimodal wrapper even when only text is ever passed through it.
_MULTIMODAL_SUFFIX = "ForConditionalGeneration"


def architectures(model_name: str) -> list[str]:
    config = AutoConfig.from_pretrained(model_name)
    return list(config.architectures or [])


def is_multimodal(model_name: str) -> bool:
    return any(_MULTIMODAL_SUFFIX in arch for arch in architectures(model_name))


def auto_class(model_name: str):
    """The ``Auto*`` class to load ``model_name`` with.

    ``AutoModelForImageTextToText`` builds a multimodal checkpoint whose text path is what a
    text-only fine-tune trains. Everything else stays on the causal LM path.
    """
    return AutoModelForImageTextToText if is_multimodal(model_name) else AutoModelForCausalLM
