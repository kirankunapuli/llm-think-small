---
title: Reasoning SLM Lab
colorFrom: indigo
colorTo: purple
sdk: static
app_file: index.html
short_description: Building a reasoning SLM with verified arithmetic traces
---

# `<think>` small : Building a Reasoning SLM

**152/200 correct values in the requested format.** I fine-tuned Gemma 4 E2B on 6,000 solver-generated worked solutions using response-only QLoRA.

**222 versus 458 average generated tokens at the same 27/40 strict score.** These figures come from the same 40 questions with built-in thinking off and on. The Space includes the full comparison and lets you inspect saved responses beside the frozen solver references.

[Source](https://github.com/kirankunapuli/llm-think-small) · [Merged weights and Q8_0](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small) · [LoRA adapter](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small-lora) · [Exact dataset](https://huggingface.co/datasets/kirankunapuli/verified-reasoning-traces/tree/336097ddd7ecf2f8ea0f1c5a3764572c3b068acd)
