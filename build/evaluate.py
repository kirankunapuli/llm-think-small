#!/usr/bin/env python3
"""Score a model on the held-out split, and compare two arms on the same items.

Two numbers matter and they answer different questions:

* format compliance: did the output contain a closed reasoning block followed by an answer
  block? A model that reasons but never closes the block scores zero on accuracy even when
  the reasoning is right, because nothing can parse it.
* accuracy: does the parsed answer match the gold value, compared as a number rather than a
  string.

The comparison mode is the one to quote. It aligns the two arms by question, bootstraps the
per-item difference, and reports the exact McNemar p-value over discordant pairs, so a gain
of a few points on 200 items is stated with the interval it actually has.

Run:

    python build/evaluate.py --model unsloth/gemma-4-E2B-it \\
        --data data/test.jsonl --out results/base.json --limit 200

    python build/evaluate.py --model unsloth/gemma-4-E2B-it \\
        --adapter out/gemma4-e2b-reasoning \\
        --data data/test.jsonl --out results/tuned.json --limit 200

    python build/evaluate.py --compare results/base.json results/tuned.json \\
        --out results/comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_io  # noqa: E402
import reasoning_format as fmt  # noqa: E402
from metrics import exact_mcnemar, paired_bootstrap, rate  # noqa: E402
from train_sft import pick_dtype, read_jsonl  # noqa: E402


def load_model(model_name: str, adapter: str, quantize: bool):
    """Reload a clean base for every arm.

    Wrapping the model a trainer already put an adapter on would silently stack adapters and
    change what "tuned" means, so the base is always loaded fresh and the adapter attached
    once. The class comes from the checkpoint's own ``architectures``: Gemma 4 is a
    ``ForConditionalGeneration`` model and does not load through ``AutoModelForCausalLM``.

    Scoring deliberately stays on plain transformers even when training used Unsloth. The
    measurement is the claim, and loading it through a different implementation than the one
    that produced the adapter is the cheapest way to notice that an adapter is malformed.
    """
    auto = model_io.auto_class(model_name)
    dtype = pick_dtype()
    kwargs = {"dtype": dtype}
    if quantize and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}
    try:
        model = auto.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs["torch_dtype"] = kwargs.pop("dtype")
        model = auto.from_pretrained(model_name, **kwargs)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model


def needs_special_tokens(tokenizer, prompts: list[str]) -> bool:
    """Whether the tokenizer still has to add a BOS.

    A chat template that opens with the BOS token produces text that already carries one.
    Adding a second would evaluate on a prompt shape the model never trained on: Unsloth
    strips the duplicate while training, so the tuned model only ever saw one.
    """
    bos = getattr(tokenizer, "bos_token", None)
    if not bos:
        return True
    return not all(prompt.startswith(bos) for prompt in prompts)


def generate(model, tokenizer, prompts: list[str], max_new_tokens: int, batch_size: int) -> list[str]:
    device = next(model.parameters()).device
    special = needs_special_tokens(tokenizer, prompts)
    outputs = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=special,
        ).to(device)
        with torch.inference_mode():
            ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        new = ids[:, enc["input_ids"].shape[1] :]
        outputs.extend(tokenizer.batch_decode(new, skip_special_tokens=True))
        done = min(start + batch_size, len(prompts))
        if (start // batch_size) % 5 == 0:
            print(f"  generated {done}/{len(prompts)}", flush=True)
    return outputs


def score_row(row: dict, text: str) -> dict:
    ok, reason = fmt.format_ok(text)
    reasoning, answer = fmt.parse_completion(text)
    correct = bool(answer is not None and fmt.answers_match(answer, row["answer"]))
    return {
        "domain": row["domain"],
        "seed": row.get("seed"),
        "question": row["question"],
        "gold": row["answer"],
        "completion": text,
        "reasoning": reasoning,
        "parsed_answer": answer,
        "format_ok": ok,
        "format_reason": reason,
        "correct": correct,
        "strict_correct": bool(ok and correct),
        "generated_tokens": len(text.split()),
    }


def by_domain(items: list[dict], key: str) -> dict:
    groups = defaultdict(list)
    for item in items:
        groups[item["domain"]].append(item)
    return {
        domain: rate(sum(1 for i in rows if i[key]), len(rows))
        for domain, rows in sorted(groups.items())
    }


def evaluate(args) -> dict:
    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    print(f"{len(rows)} held-out rows from {args.data}")

    tokenizer = fmt.text_tokenizer(AutoTokenizer.from_pretrained(args.model))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = load_model(args.model, args.adapter, quantize=not args.no_4bit)

    delims = fmt.template_delimiters(tokenizer)
    prompts = [
        tokenizer.apply_chat_template(
            [
                {"role": "system", "content": fmt.SYSTEM_PROMPT},
                {"role": "user", "content": row["question"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for row in rows
    ]

    started = time.monotonic()
    completions = generate(model, tokenizer, prompts, args.max_new_tokens, args.batch_size)
    wall = time.monotonic() - started

    items = [score_row(row, text) for row, text in zip(rows, completions, strict=True)]
    n = len(items)
    result = {
        "model": args.model,
        "adapter": args.adapter,
        "data": args.data,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "max_new_tokens": args.max_new_tokens,
        "padding": delims.generation_prefix[-40:],
        "n": n,
        "seconds": round(wall, 1),
        "seconds_per_item": round(wall / n, 2) if n else 0.0,
        "format_ok": rate(sum(1 for i in items if i["format_ok"]), n),
        "answer_correct": rate(sum(1 for i in items if i["correct"]), n),
        "strict_correct": rate(sum(1 for i in items if i["strict_correct"]), n),
        "mean_completion_words": round(
            sum(i["generated_tokens"] for i in items) / n, 1
        )
        if n
        else 0.0,
        "by_domain_strict": by_domain(items, "strict_correct"),
        "items": items,
    }
    return result


def compare(args) -> dict:
    left = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
    right = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))

    left_by_q = {item["question"]: item for item in left["items"]}
    right_by_q = {item["question"]: item for item in right["items"]}
    shared = [q for q in left_by_q if q in right_by_q]
    if not shared:
        raise SystemExit("the two result files share no questions; were they run on the same split?")
    missing = len(left_by_q) - len(shared)
    if missing:
        print(f"note: {missing} base items have no tuned counterpart; comparing the {len(shared)} shared")

    base = [left_by_q[q]["strict_correct"] for q in shared]
    tuned = [right_by_q[q]["strict_correct"] for q in shared]
    delta = paired_bootstrap(base, tuned, seed=args.seed)

    per_domain = {}
    for domain in sorted({left_by_q[q]["domain"] for q in shared}):
        idx = [i for i, q in enumerate(shared) if left_by_q[q]["domain"] == domain]
        per_domain[domain] = paired_bootstrap(
            [base[i] for i in idx], [tuned[i] for i in idx], seed=args.seed
        )

    result = {
        "base": {"model": left["model"], "adapter": left["adapter"], "n": left["n"]},
        "tuned": {"model": right["model"], "adapter": right["adapter"], "n": right["n"]},
        "n_shared": len(shared),
        "delta": delta,
        "mcnemar_p": exact_mcnemar(base, tuned),
        "by_domain": per_domain,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }

    print()
    print("| arm | strict accuracy | 95% CI |")
    print("| --- | --- | --- |")
    print(
        f"| base | {delta['base_rate']:.3f} | "
        f"{left['strict_correct']['ci_low']:.3f}-{left['strict_correct']['ci_high']:.3f} |"
    )
    print(
        f"| tuned | {delta['tuned_rate']:.3f} | "
        f"{right['strict_correct']['ci_low']:.3f}-{right['strict_correct']['ci_high']:.3f} |"
    )
    print(
        f"\npaired delta {delta['delta']:+.3f} "
        f"(95% CI {delta['ci_low']:+.3f} to {delta['ci_high']:+.3f}, "
        f"{delta['tuned_wins']} tuned-only wins vs {delta['base_wins']} base-only, "
        f"{delta['ties']} ties), exact McNemar p={result['mcnemar_p']:.4f}"
    )
    for domain, stats in per_domain.items():
        print(
            f"  {domain:<16} {stats['base_rate']:.3f} -> {stats['tuned_rate']:.3f} "
            f"({stats['delta']:+.3f}, CI {stats['ci_low']:+.3f} to {stats['ci_high']:+.3f})"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate or compare arms on verified reasoning.")
    parser.add_argument("--model", default="unsloth/gemma-4-E2B-it")
    parser.add_argument("--adapter", default="")
    parser.add_argument("--data", default="data/test.jsonl")
    parser.add_argument("--out", default="results/eval.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=8 if torch.cuda.is_available() else 1)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASE_JSON", "TUNED_JSON"),
        help="compare two result files instead of evaluating",
    )
    args = parser.parse_args()

    result = compare(args) if args.compare else evaluate(args)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
