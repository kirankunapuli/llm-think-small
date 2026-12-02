# Fine-tuning Gemma 4 E2B on a Kaggle T4

I fine-tuned Gemma 4 E2B to return worked arithmetic and a final answer. A Python solver generates both from a structured problem specification. I used 4-bit QLoRA through Unsloth and trained for one epoch on one Kaggle T4.

[Interactive write-up](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab) · [Model and GGUFs](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small) · [LoRA adapter and training summary](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small-lora) · [Original dataset](https://huggingface.co/datasets/kirankunapuli/verified-reasoning-traces)

## What I trained

The generator samples a spec, writes a question, and emits a trace as it computes the answer. Replay checks that the same solver produces the stored trace and answer. An independent check of the math would require a second implementation or hand-checked cases.

| Domain | Task |
| --- | --- |
| Tiered pricing | Adjust unit prices, calculate line totals, then apply discount and tax |
| Unit conversion | Follow one or two conversion steps, apply a unit price, and add a fee |
| Business days | Advance a date using weekends and the supplied holiday list |
| Weighted allocation | Floor each share to cents and distribute the remainder by weight |

For example, start with 2.5 km. At 0.621371 mi/km, half-up rounding to four decimals gives 1.5534 mi. At 5,280 ft/mi that is 8,201.952 ft. At 3.90 per ft, the rounded cost is 31,987.61. Add the 40.00 fee to get **32,027.61**.

In supervised fine-tuning (SFT), the model learns to predict the reference trace, answer, and turn terminator. The prompt gives context and its tokens carry no loss. LoRA trains small low-rank updates. QLoRA keeps the base weights frozen in 4-bit form while training those updates. The run used 24,158,208 trainable parameters, 6,000 rows, 375 steps, a 768-token budget, and a microbatch of 1 with 16 accumulation steps. It took 54.2 minutes and peaked at 10.77 GiB of CUDA memory allocated by PyTorch.

## What the Kaggle run measured

| Arm | Strict success | 95% Wilson interval |
| --- | --- | --- |
| Base | 0/200 (0.0%) | 0.0–1.9% |
| Base with LoRA adapter | 157/200 (78.5%) | 72.3–83.6% |

Strict success required a reasoning block followed by an answer block and a matching final value. The paired change was **+78.5 percentage points** with a 95% bootstrap interval of **+72.5 to +84.0**.

The evaluator read the first 200 rows of a domain-ordered file. That selected **150 pricing and 50 unit-conversion questions**. The pricing prompts omitted the tier multipliers, so some answers depended on learning the generator's implicit rules. The aggregate alone cannot explain whether the base model missed the format, the value, or both. This run measured success on the original synthetic trace-and-answer task. It left intermediate-step correctness and transfer to new problem families unmeasured.

The [run evidence](evidence/kaggle-t4.json) links the published adapter summary and dataset revision. The current pipeline samples across all four domains, reports format compliance and tagged-answer correctness alongside strict success, and fails comparisons when the question sets or gold answers disagree.

## Run the current pipeline

1. Open the [Kaggle notebook](notebooks/kaggle_train.ipynb) with internet and GPU T4 x2 enabled, or open the [Colab notebook](notebooks/colab_train.ipynb) with a T4 runtime. Kaggle training uses one of its two GPUs.
2. Run the cells through evaluation. The public clone needs no GitHub credentials. To publish a new run, set `HF_NAMESPACE` to your account or organization and supply an `HF_TOKEN` secret with write access. Leave the namespace blank for local-only results.
3. Save `results/base.json`, `results/tuned.json`, `results/comparison.json` and `out/tuned/train_summary.json` with your run outputs.

Current data generation states tier multipliers, rounding, and remainder rules in the questions and groups equivalent reordered specs before splitting. It shares the same solver with the original run. Use the pinned original dataset and [pre-audit source](https://github.com/kirankunapuli/llm-think-small/tree/9a0e0b9) to inspect that experiment.

```bash
python build/reason_data.py --out data --n 6000 --valid 240 --test 600
python build/evaluate.py --model unsloth/gemma-4-E2B-it --data data/test.jsonl --limit 200 --out results/base.json
python build/evaluate.py --model unsloth/gemma-4-E2B-it --adapter out/tuned --data data/test.jsonl --limit 200 --out results/tuned.json
python build/evaluate.py --compare results/base.json results/tuned.json --out results/comparison.json
```

The 200-item sample contains 50 rows per domain. Omit `--limit` to score the entire split. Install the notebook's Unsloth stack for training. For local checks, use `pip install -r requirements.txt pytest ruff` and `python -m pytest`.

## Try the released model

The two GGUF downloads are **4.95 GB** for Q8_0 and **3.43 GB** for Q4_K_M. In the original 24-item GGUF check, six questions per domain, F16 and Q8_0 each passed 17 items and Q4_K_M passed 13. This was a small smoke test. The [Space](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab#sandbox) shows four captured Q8_0 completions from a separate local check.

```bash
ollama run hf.co/kirankunapuli/gemma-4-e2b-think-small:q8_0
```

For Transformers inference, see the [published model card](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small). Use the training system prompt and render the model's chat template with thinking disabled. Avoid adding another BOS to the rendered prompt.

## What I would test next

- Compare base and tuned with answers requested in both a tagged and a plain format. This would help separate arithmetic gains from gains in following the output contract.
- Hold out generator rules or task compositions and write an independent step checker. This would test transfer and find traces that reach the right answer through an incorrect intermediate value.
- A deterministic solver can supply a reward for a future reinforcement learning experiment. This run used SFT with QLoRA.

Project code is MIT. Gemma 4 weights are based on the [Apache-2.0 upstream model](https://huggingface.co/google/gemma-4-E2B-it).
