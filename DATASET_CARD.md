---
license: mit
language:
  - en
task_categories:
  - text-generation
tags:
  - reasoning
  - synthetic
  - quantitative-reasoning
---

# Solver-generated quantitative reasoning traces

Each example includes a question, a worked trace, and its final value. A Python solver computes the answer while writing the steps. Replaying the same implementation catches changes to stored answers or traces. Shared bugs in the solver require independent checks.

[Generator and verification code](https://github.com/kirankunapuli/llm-think-small/blob/main/build/reason_data.py) · [Experiment write-up](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab)

| Field | Meaning |
| --- | --- |
| `domain` | Pricing, unit conversion, business days, or weighted allocation |
| `seed` | Seed used to draw the specification within the domain |
| `question` | Prompt shown to the model |
| `steps` | Reference solver trace |
| `answer` | Decimal string or an ISO date |
| `spec` | Structured solver inputs |
| `schema_version` | `3` for current generated rows. Version 2 used earlier calendar and allocation traces. The original release omitted this field. |

## Current generator

The standard recipe creates 6,000 training rows, 240 validation rows, and 600 test rows, evenly divided among the four domains. It puts equivalent item orderings and weight permutations in the same split by deduplicating canonical specs. Pricing and allocation prompts state the calculation rules. The 2026 closure dates are a fixed list supplied in each calendar question.

Calendar traces show the working days counted in each full or partial week, with a running total. Allocation traces express each exact share as a fraction of cents and show the floor before distributing leftover cents.

```bash
python build/reason_data.py --out data --n 6000 --valid 240 --test 600
```

## Original Kaggle dataset

The [original dataset revision](https://huggingface.co/datasets/kirankunapuli/verified-reasoning-traces/tree/82085bdf8166a5ef2b25674d8c655a6fa12977bc) used exact question-text deduplication. The original training and test files share no identical question strings, but 57 of the 150 allocation test rows have an equivalent set of weights and total in training when permutation order is ignored. The original pricing questions indicate that a tier applies and omit its multiplier. The historical 200-item Kaggle evaluation covers pricing and unit conversion.

Both versions share problem templates across splits. They are intended for studying post-training and evaluation on synthetic tasks.
