---
license: apache-2.0
base_model: {{BASE_MODEL}}
tags:
  - reasoning
  - qlora
  - sft
  - gemma
  - quantitative-reasoning
language:
  - en
pipeline_tag: text-generation
---

# Think Small · Gemma 4 E2B fine-tune

Gemma 4 E2B fine-tuned on {{TRAIN_ROWS}} solver-generated examples. Each target contains a worked trace and a final answer. The training objective predicts assistant tokens. The dataset generator can replay the reference arithmetic from each row's specification.

[Experiment write-up](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab) · [Source](https://github.com/kirankunapuli/llm-think-small)

## Evaluation

{{N_TEST}} held-out synthetic items. Domain counts: {{EVAL_DOMAINS}}.

Strict accuracy requires the two output blocks in order and a matching final value. The scorer does not check the correctness of generated intermediate steps. Use format compliance and tagged-answer metrics in the run outputs to diagnose the result.

| Arm | Strict accuracy | 95% Wilson interval |
| --- | --- | --- |
| Base | {{ACC_BASE}}% | {{BASE_CI}}% |
| Base with adapter | {{ACC_TUNED}}% | {{TUNED_CI}}% |

Paired change: **{{DELTA_POINTS}} percentage points** (95% bootstrap interval {{DELTA_LOW}} to {{DELTA_HIGH}}). Tuned-only successes: {{TUNED_WINS}}. Base-only successes: {{BASE_WINS}}. Exact McNemar p = {{MCNEMAR_P}}.

## Training

| Setting | Value |
| --- | --- |
| Base recorded by adapter | `{{BASE_MODEL}}` |
| Dataset repository | `{{DATASET_REPO}}` |
| Optimization steps | {{COMPLETED_STEPS}} |
| Wall time | {{WALL_MINUTES}} min |
| Peak allocated CUDA memory | {{PEAK_VRAM}} GiB |
| LoRA | r={{LORA_R}}, α={{LORA_ALPHA}}, dropout {{LORA_DROPOUT}} |
| Sequence budget | {{MAX_LEN}} tokens |
| Trainable parameters | {{TRAINABLE_M}}M |
| Backend | {{BACKEND}} |

## Run text inference

For a merged Gemma 4 checkpoint, load the model with `AutoModelForImageTextToText` and the tokenizer with `AutoTokenizer`. For adapter-only weights, load the recorded base first and attach the adapter with PEFT. Use the system prompt from the source revision for your run.

```python
from transformers import AutoModelForImageTextToText, AutoTokenizer

model_id = "your-namespace/your-merged-model"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype="auto", device_map="auto")
messages = [
    {"role": "system", "content": (
        "You answer quantitative questions exactly. Work through the problem inside "
        "<reasoning></reasoning>, showing every arithmetic step with its numbers. Then give the "
        "final value inside <answer></answer>, as a number or YYYY-MM-DD for dates. "
        "Omit currency symbols, thousands separators and units."
    )},
    {"role": "user", "content": (
        "Convert 2.5 km as follows: km to mi at 0.621371, then mi to ft at 5280. "
        "Keep four decimals on each conversion. Then price the result at 3.9 per ft and add "
        "a fixed fee of 40. Round money to two decimals. Use half-up rounding throughout. "
        "What is the total cost?"
    )},
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
output = model.generate(**inputs, max_new_tokens=384, do_sample=False)
print(tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Scope

The tests use four synthetic problem templates. Similar templates occur in training and test. Generated arithmetic can be wrong even when the response matches the requested format. Use a deterministic solver for calculations where correctness matters. This run covers text prompts.

## License

Gemma 4 is released under Apache 2.0. These weights modify the upstream model through supervised fine-tuning. [Upstream model card](https://huggingface.co/google/gemma-4-E2B-it) · [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)
