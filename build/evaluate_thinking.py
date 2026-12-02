#!/usr/bin/env python3
"""Reproduce the four-arm Gemma 4 thinking-mode inference check."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

import reasoning_format as fmt
from evaluate import load_model, needs_special_tokens, score_row, select_rows
from reason_data import read_jsonl

def split_channels(tokens, channel_start, channel_end):
    """Return visible tokens, thinking-channel token count, and cutoff state."""
    visible = []
    hidden = 0
    in_channel = False
    for token in tokens:
        if token == channel_start:
            in_channel = True
        elif token == channel_end:
            in_channel = False
        elif in_channel:
            hidden += 1
        else:
            visible.append(token)
    return visible, hidden, in_channel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="unsloth/gemma-4-E2B-it")
    parser.add_argument("--adapter", required=True, help="local adapter directory")
    parser.add_argument("--data", required=True, help="frozen benchmark JSONL")
    parser.add_argument("--out", type=Path, default=Path("results/thinking"))
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()
    if min(args.limit, args.max_new_tokens, args.batch_size) < 1:
        parser.error("limit, max-new-tokens and batch-size must be positive")
    if not torch.cuda.is_available():
        parser.error("a CUDA device is required for this 4-bit experiment")
    rows = select_rows(read_jsonl(args.data), args.limit, args.seed)
    if len(rows) != args.limit:
        parser.error(f"requested {args.limit} questions, found {len(rows)}")
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    start_marker, end_marker = "<|channel>", "<channel|>"
    channel_start = tokenizer.convert_tokens_to_ids(start_marker)
    channel_end = tokenizer.convert_tokens_to_ids(end_marker)
    for token, marker in ((channel_start, start_marker), (channel_end, end_marker)):
        if token is None or tokenizer.decode([token], skip_special_tokens=False) != marker:
            parser.error("the model tokenizer must support Gemma's channel markers")

    def render(row, enabled):
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": fmt.SYSTEM_PROMPT}, {"role": "user", "content": row["question"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=enabled,
        )
        if ("<|think|>" in prompt) != enabled:
            raise ValueError("the chat template did not apply the requested thinking setting")
        return prompt

    for arm in ("base", "tuned"):
        adapter = args.adapter if arm == "tuned" else ""
        model = load_model(args.model, adapter, quantize=True)
        eos = model.generation_config.eos_token_id
        stop = set(eos if isinstance(eos, (list, tuple)) else [eos])
        device = next(model.parameters()).device
        for enabled in (False, True):
            name = f"{arm}-{'on' if enabled else 'off'}"
            prompts = [render(row, enabled) for row in rows]
            items = []
            durations = []
            for start in range(0, len(rows), args.batch_size):
                end_of_batch = start + args.batch_size
                chunk = prompts[start:end_of_batch]
                enc = tokenizer(
                    chunk, return_tensors="pt", padding=True,
                    add_special_tokens=needs_special_tokens(tokenizer, chunk),
                ).to(device)
                torch.cuda.synchronize()
                began = time.perf_counter()
                with torch.inference_mode():
                    result = model.generate(
                        **enc, max_new_tokens=args.max_new_tokens, do_sample=False, num_beams=1,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                torch.cuda.synchronize()
                durations.append(time.perf_counter() - began)
                generated = result[:, enc["input_ids"].shape[1]:].tolist()
                for row, sequence in zip(rows[start:end_of_batch], generated, strict=True):
                    end = next((i for i, tok in enumerate(sequence) if tok in stop), None)
                    actual = sequence if end is None else sequence[:end + 1]
                    visible, hidden, pending = split_channels(actual, channel_start, channel_end)
                    text = tokenizer.decode(visible, skip_special_tokens=True)
                    item = score_row(row, text)
                    item.update(
                        raw_completion=tokenizer.decode(actual, skip_special_tokens=False),
                        generated_tokens=len(actual), channel_content_tokens=hidden,
                        emitted_thinking_channel=channel_start in actual,
                        ended_inside_channel=pending,
                        generation_limit_hit=end is None and len(actual) == args.max_new_tokens,
                    )
                    items.append(item)
                print(name, len(items), "/", len(rows), f"{durations[-1]:.1f}s", flush=True)
            summary = {
                "name": name, "thinking": enabled, "model": args.model, "adapter": adapter,
                "n": len(items), "seed": args.seed, "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size,
                "exact_tagged_answer": sum(x["correct"] for x in items),
                "valid_trace_format": sum(x["format_ok"] for x in items),
                "strict_success": sum(x["strict_correct"] for x in items),
                "hit_limit": sum(x["generation_limit_hit"] for x in items),
                "emitted_channel": sum(x["emitted_thinking_channel"] for x in items),
                "ended_inside_channel": sum(x["ended_inside_channel"] for x in items),
                "mean_tokens": round(statistics.mean(x["generated_tokens"] for x in items), 1),
                "mean_channel_tokens": round(statistics.mean(x["channel_content_tokens"] for x in items), 1),
                "generation_seconds": round(sum(durations), 1),
                "batch_seconds": [round(x, 2) for x in durations],
            }
            (args.out / f"{name}.json").write_text(json.dumps(summary | {"items": items}, indent=2) + "\n")
            print(json.dumps(summary), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
