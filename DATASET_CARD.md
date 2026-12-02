---
license: mit
language:
  - en
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.jsonl
      - split: validation
        path: valid.jsonl
      - split: test
        path: test.jsonl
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

## Released experiment files

These are the exact splits used for the published reasoning adapter and its held-out evaluation.

| File | Split | Rows | Trace schema | SHA-256 |
| --- | --- | ---: | ---: | --- |
| [train.jsonl](https://huggingface.co/datasets/kirankunapuli/verified-reasoning-traces/blob/main/train.jsonl) | Train | 6,000 | 3 | `c762e543beff1f8b60a36034609a122c89de2fc1bf98c21cfbe89fb227a94941` |
| [valid.jsonl](https://huggingface.co/datasets/kirankunapuli/verified-reasoning-traces/blob/main/valid.jsonl) | Validation | 240 | 3 | `273ca7f75ae1927b34391d6c0d94d15b56d415a0ece857f536fb435568f1db96` |
| [test.jsonl](https://huggingface.co/datasets/kirankunapuli/verified-reasoning-traces/blob/main/test.jsonl) | Held-out benchmark | 200 | 2 | `54c082dfed4acf850cf4e77b99c9c255ebe1841843c8571040de274e15aea2f1` |

Each split is balanced across the four domains. Equivalent specifications are kept within one split.
Schema 3 adds weekly running workday totals and exact fractions of cents to the reference traces.
The held-out file retains its frozen schema-2 traces. The evaluation reads its questions and final
values. The [Space sandbox](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab#sandbox)
displays the stored test references.

The [generic generator](build/reason_data.py) can create new splits. For the released run,
download the files above or use the [pinned split recipes](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small-lora/tree/main/repro).
These synthetic examples share four task templates across splits.
