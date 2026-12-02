# Think Small · Building a Reasoning SLM

This project is part of a series where I learn by building. How can a small language model learn to work through a problem before giving an answer?

**152/200 held-out answers were correct and properly formatted.** I fine-tuned Gemma 4 E2B on 6,000 worked solutions from a Python solver, with Gemma’s built-in thinking disabled.

**222 vs. 458 average generated tokens at the same 27/40 strict score.** On a balanced 40-question subset, the tuned model used **52% fewer generated tokens** with built-in thinking off.

[Interactive experiment](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab) · [Merged model and Q8_0 GGUF](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small) · [LoRA adapter](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small-lora)

## How it works

1. **Generate worked solutions.** The [solver](build/reason_data.py) draws a problem spec and writes the question, worked steps, and exact answer. Equivalent specs stay in the same split.
2. **Train on assistant tokens.** The [training script](build/train_sft.py) masks the prompt from the loss. QLoRA trains 24.2M adapter parameters against a frozen 4-bit base for 375 steps.
3. **Score both models on the same prompts.** The [evaluator](build/evaluate.py) checks the output structure and exact final value. The model generates its own solution during evaluation.

## Held-out results

Both models used greedy decoding, thinking off, and a 384-token cap. The test was frozen before training, with 50 questions per domain.

| Metric | Base | Tuned |
| --- | ---: | ---: |
| Tiered pricing | 0/50 | 40/50 |
| Unit conversion | 0/50 | 43/50 |
| Business days | 0/50 | 24/50 |
| Weighted allocation | 0/50 | 45/50 |
| **Correct value and valid trace** | **0/200** | **152/200** |
| Valid trace | 0/200 | 199/200 |
| Hit the generation cap | 195/200 | 1/200 |

## What these four domains are

The arithmetic is not a workbook exercise. Each domain is a shape a bank, a lender or a
marketplace produces all day, and the failure that matters is a wrong number in a
customer-facing figure.

| Domain | In a bank or a lender | In a marketplace |
| --- | --- | --- |
| Tiered pricing | a corporate quote: volume tiers, a negotiated discount, then tax | an order total with seller tiers and a coupon |
| Unit conversion | a charge quoted in one currency and billed in another, with a markup | a weight or dimension conversion feeding a shipping fee |
| Business days | a dispute SLA, a settlement date, the end of a grace period | a return window |
| Weighted allocation | a fee split across products, or a settlement whose remainder cents have to land somewhere | a refund split across payment methods |

That mapping is why the model is scored on exact values rather than on plausibility. A trace
that reads well and lands two days early on a due date is not a rounding quibble; it is a
missed deadline.

## Built-in thinking and token use

Same 40 questions, two batches of 20, with **768 total generated tokens per response** available in every setting. Token counts include the thinking channel. Scores use the visible response.

| Model | Thinking | Avg. tokens | Correct value and valid trace | Hit cap | Generation time |
| --- | --- | ---: | ---: | ---: | ---: |
| Base | Off | 722 | 1/40 | 30/40 | 115s |
| Base | On | 768 | 0/40 | 40/40 | 111s |
| Tuned | Off | **222** | **27/40** | 0/40 | **74s** |
| Tuned | On | 458 | 27/40 | 1/40 | 176s |

**On 35/40 questions, the thinking-enabled base was still in the thinking channel at cutoff.** This comparison measures performance within the budget. [Inference scorecard](spaces/reasoning-slm-lab/evidence/thinking-check.json)

## Where the model gets it right and wrong

- **Weighted allocation passed.** The model floored the three shares and assigned the leftover cent to the highest-weight line, returning **583.34**.
- **Business-day counting failed.** The model called a Friday a Sunday and counted the weekend, returning **June 29 instead of July 1**. The tags passed, but the date was wrong.

The [worked examples](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab#failures) show the exact outputs beside the solver references. The score checks format and final values. The intermediate steps can be inspected separately.

## Where this sits in December 2026

Fine-tuning a small model to write out its reasoning is no longer the hard part. LoRA
([2106.09685](https://arxiv.org/abs/2106.09685)) and QLoRA
([2305.14314](https://arxiv.org/abs/2305.14314)) made the compute routine; the R1 lineage
([2501.12948](https://arxiv.org/abs/2501.12948)) and Tulu 3
([2411.15124](https://arxiv.org/abs/2411.15124)) published the recipes; s1
([2501.19393](https://arxiv.org/abs/2501.19393)) showed a thousand examples and a budget can
move a reasoning score. The loop below is a weekend exercise.

What is still scarce is the part that decides whether a number can be trusted.

- **Labels that can be checked.** A distilled trace is accepted on a final-answer match, and
  process supervision ([2305.20050](https://arxiv.org/abs/2305.20050)) exists precisely
  because the steps can be wrong while the answer is right. Here the label is emitted by the
  solver, and `verify_row()` re-derives it before a row is used.
- **A budget stated with the score.** A thinking mode makes "correct" meaningless without "in
  how many tokens". The 222-versus-458 table above is that measurement, and it is a result,
  not a footnote.
- **The honest negative.** SFT taught the shape, not the computation: the same 27/40 at half
  the tokens says so, and `business_days` at 24/50 says where the shape runs out.

That ordering — verifier first, budget second, score third — is the part worth copying, and
it is what the next two projects depend on.

## Reproduce and run

- [Exact released dataset](https://huggingface.co/datasets/kirankunapuli/verified-reasoning-traces/tree/336097ddd7ecf2f8ea0f1c5a3764572c3b068acd) · 6,000 training, 240 validation, and 200 frozen test rows
- [Split recipes, hashes, and package versions](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small-lora/tree/main/repro)
- [Training settings and measured run](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small-lora/blob/main/train_summary.json)
- [Held-out evaluation evidence](spaces/reasoning-slm-lab/evidence/evaluation.json) and [tuned outputs](spaces/reasoning-slm-lab/evidence/balanced-candidate.json)

Reproduce the four-arm thinking check with the [inference script](build/evaluate_thinking.py). The defaults use the published 40-question sample, its 768-token cap, and batches of 20.

```bash
hf download kirankunapuli/verified-reasoning-traces test.jsonl --repo-type dataset \
  --revision 336097ddd7ecf2f8ea0f1c5a3764572c3b068acd --local-dir data/release
hf download kirankunapuli/gemma-4-e2b-think-small-lora adapter_config.json adapter_model.safetensors --local-dir out/released-adapter
python build/evaluate_thinking.py --adapter out/released-adapter --data data/release/test.jsonl
```

```bash
ollama run hf.co/kirankunapuli/gemma-4-e2b-think-small:q8_0
```

Project code is MIT. [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) is released under Apache 2.0.
