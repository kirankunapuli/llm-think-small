# Think Small · Building a Reasoning SLM

This project is part of a series where I learn by building. Here I wanted to find out how a small language model could learn to work through a problem before giving an answer.

I took Gemma 4 E2B, disabled its built-in thinking mode, and fine-tuned it to write worked arithmetic before giving a final answer. On 200 held-out questions, the tuned model returned **152 correct answers in the requested format**.

[Interactive experiment](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab) · [Merged model and Q8_0 GGUF](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small) · [LoRA adapter and reproduction recipe](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small-lora)

## What I built

1. **Write a solver.** Generate pricing, unit-conversion, business-day, and weighted-allocation problems. A structured specification drives the question, worked trace, and exact answer. Calendar traces count workdays week by week. Allocation traces show the exact fraction of cents before flooring.
2. **Separate equivalent problems.** Canonicalize specifications so reordering equivalent inputs cannot put the same problem in training and evaluation. The experiment used 6,000 training examples, 240 for validation, and a frozen 200-question test with 50 questions per domain.
3. **Train on the worked answer.** Keep the 4-bit base weights frozen and train a 24.2M-parameter LoRA adapter for one epoch. Only the assistant trace, answer, and turn terminator contribute to the loss. I used rank 16, BF16 compute, a 768-token training sequence limit, and 375 optimizer steps.
4. **Check what it learned.** Give both models the same questions and decode greedily. Check the response structure and compare the final value with the solver.

## Results

| Held-out questions | Gemma 4 E2B | With the reasoning adapter |
| --- | ---: | ---: |
| Tiered pricing | 0/50 | 40/50 |
| Unit conversion | 0/50 | 43/50 |
| Business days | 0/50 | 24/50 |
| Weighted allocation | 0/50 | 45/50 |
| **Correct value in the requested format** | **0/200** | **152/200** |
| Valid trace format | 0/200 | 199/200 |
| Reached the 384-token generation limit | 195/200 | 1/200 |

Strict success requires a reasoning block followed by an answer block with the correct final value. The scorer leaves the intermediate steps for inspection. Both models ran with thinking mode disabled and the same 384-token generation budget.

## What I learned

- **A score depends on what you ask the model to produce.** On the same 40 questions, doubling the generation budget to 768 tokens increased the base model’s correct tagged values from 1 to 8. Its strict score rose from 0 to 1. The tuned model stayed at 27 strict successes, finishing every response within either budget.
- **Readable working makes mistakes easier to find.** The model returned well-formed traces on 199 of 200 questions and still got 48 final answers wrong. Business-day counting was the weakest domain. The Space lets you inspect a wrong answer against the solver.
- **Demonstrations can teach a procedure within a task family.** These examples share four synthetic templates. Holding out new rules and checking individual steps would be the next tests of transfer.

## Reproduce or run it

The [adapter repository](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small-lora/tree/main/repro) includes the exact split recipes, seed provenance, hashes, and package versions. The [Space](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab#results) links the paired results and generated outputs. The [training script](build/train_sft.py), [evaluator](build/evaluate.py), and [solver](build/reason_data.py) are in this repository.

The [merged model card](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small) has a Transformers example. For Ollama:

```bash
ollama run hf.co/kirankunapuli/gemma-4-e2b-think-small:q8_0
```

Project code is MIT. The model builds on [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it), released under Apache 2.0.
