---
title: Reasoning SLM Lab
colorFrom: indigo
colorTo: purple
sdk: static
app_file: index.html
short_description: Building a reasoning SLM with verified arithmetic traces
---

# `<think>` small : Building a Reasoning SLM

Kiran Kunapuli's independent project on fine-tuning Gemma 4 E2B with solver-generated arithmetic traces. The page covers response-only QLoRA training, paired evaluation, and a separate quantization smoke test.

The study compares Gemma 4 E2B with and without the reasoning adapter on 200 held-out synthetic problems. Browse one captured example per domain and compare both responses with the solver reference. The static Space checks submitted values in the browser.

[Source](https://github.com/kirankunapuli/llm-think-small) · [Weights](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small) · [Reproduction recipe](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small-lora/tree/main/repro)
