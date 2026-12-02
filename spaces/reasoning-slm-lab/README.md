---
title: "Think Small: Building an SLM for Reasoning"
colorFrom: indigo
colorTo: purple
sdk: static
app_file: index.html
short_description: Gemma 4 E2B fine-tuning and evaluation on a Kaggle T4
---

# Think Small: Building an SLM for Reasoning

Kiran Kunapuli's independent project on fine-tuning Gemma 4 E2B with solver-generated arithmetic traces. The page covers response-only QLoRA training, paired evaluation, and a separate quantization smoke test.

Browse four captured Q8_0 outputs and compare them with solver references. The static Space checks submitted values in the browser. For new generations, download the GGUF.

[Source](https://github.com/kirankunapuli/llm-think-small) · [Weights](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small) · [Original dataset](https://huggingface.co/datasets/kirankunapuli/verified-reasoning-traces)
