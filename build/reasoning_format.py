"""The reasoning format, and the masking that makes training it work.

A reasoning model is not a different architecture. It is the same model, trained on
targets that contain the working before the answer. Three things decide whether that
works:

1. the markers, which must tokenize to a small, stable number of tokens;
2. the boundary between prompt and target, which decides what carries loss;
3. the turn terminator, which decides whether the model ever learns to stop.

This module owns all three and is deliberately tiny, because each of the three is a
place where a fine-tune fails silently.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

REASONING_OPEN = "<reasoning>"
REASONING_CLOSE = "</reasoning>"
ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"

SYSTEM_PROMPT = (
    "You answer quantitative questions exactly. Work through the problem inside "
    "<reasoning></reasoning>, showing every arithmetic step with its numbers. Then give the "
    "final value inside <answer></answer>, as a number or YYYY-MM-DD for dates. "
    "Omit currency symbols, thousands separators and units."
)

_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL)
_REASONING_RE = re.compile(r"<reasoning>\s*(.*?)\s*</reasoning>", re.DOTALL)
_TAGS_RE = re.compile(r"</?(?:reasoning|answer)>")


@dataclass(frozen=True)
class Delimiters:
    """The pieces a chat template contributes around an assistant turn."""

    generation_prefix: str  # everything up to and including the assistant header
    terminator: str  # the token text that ends the assistant turn


def text_tokenizer(tok):
    """The text tokenizer inside a multimodal processor.

    Gemma 4 ships as a processor, and calling a processor with a bare string routes through
    ``prepare_inputs_layout``, which reads the string as an image source and dies in base64:
    "Got <bos><|turn>system ... Failed with Incorrect padding". Training only ever passes
    text, so the processor is unwrapped once here rather than at every call site.
    """
    inner = getattr(tok, "tokenizer", None)
    if inner is not None and not hasattr(tok, "vocab_size"):
        return inner
    return tok


def template_delimiters(tokenizer, system: str = SYSTEM_PROMPT) -> Delimiters:
    """Recover the assistant header and turn terminator from a chat template.

    Reading them out of the template instead of hard-coding them is what lets the same
    training code run on models whose templates disagree. Getting the terminator wrong is
    the classic silent failure: the loss looks healthy and the model never emits a stop.

    A marker string that cannot appear in the template is appended to the assistant turn and
    then diffed out, which is cheaper and more robust than parsing Jinja.
    """
    tokenizer = text_tokenizer(tokenizer)
    probe = "ZQXJKV"
    two = [
        {"role": "system", "content": system},
        {"role": "user", "content": "question"},
    ]
    three = two + [{"role": "assistant", "content": probe}]

    prefix = tokenizer.apply_chat_template(two, tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(three, tokenize=False, add_generation_prompt=False)

    start = full.find(probe)
    if start < 0:
        return Delimiters(generation_prefix=prefix, terminator=tokenizer.eos_token or "")

    head = full[:start]
    if not prefix.startswith(head[: len(prefix)]):
        # Template is not a simple concatenation; fall back to the EOS token.
        return Delimiters(generation_prefix=prefix, terminator=tokenizer.eos_token or "")

    generation_prefix = head if len(head) >= len(prefix) else prefix
    terminator = full[start + len(probe) :]
    return Delimiters(generation_prefix=generation_prefix, terminator=terminator)


def render_target(steps: list[str], answer: str) -> str:
    """The assistant turn: working first, then the value, in that order."""
    body = "\n".join(steps)
    return (
        f"{REASONING_OPEN}\n{body}\n{REASONING_CLOSE}\n"
        f"{ANSWER_OPEN}\n{answer}\n{ANSWER_CLOSE}"
    )


def render_prompt(tokenizer, question: str, system: str = SYSTEM_PROMPT) -> str:
    """The chat-template text the model sees before it starts its own turn."""
    tokenizer = text_tokenizer(tokenizer)
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def render_example(
    tokenizer,
    question: str,
    steps: list[str],
    answer: str,
    delimiters: Delimiters | None = None,
) -> str:
    """The whole conversation as one string: prompt, assistant turn, terminator.

    Unsloth's `train_on_responses_only` masks the prompt out of an already tokenised row,
    so that path needs text rather than pre-masked ids. Rendering it here keeps the format
    identical to the masked path instead of duplicating the template call at the trainer.
    """
    delims = delimiters or template_delimiters(tokenizer)
    return render_prompt(tokenizer, question) + render_target(steps, answer) + delims.terminator


def build_example(
    tokenizer,
    question: str,
    steps: list[str],
    answer: str,
    max_len: int = 1024,
    delimiters: Delimiters | None = None,
) -> dict:
    """Tokenise one training row with labels that cover only the assistant turn.

    Prompt positions get -100 so the loss ignores them. Training on the prompt teaches the
    model to imitate the question, which spends capacity on text it will never have to
    generate.

    Prompt and target are tokenised separately and concatenated. Tokenising the joined
    string and assuming the first `len(prompt)` ids are the prompt is only true when no BPE
    merge crosses the boundary; when one does, the label mask starts a token early or late
    and the loss quietly trains on the wrong span.

    An over-long target raises. Truncating it would cut the `<answer>` block, which deletes
    the label and leaves a row that trains the model to ramble and stop.
    """
    tokenizer = text_tokenizer(tokenizer)
    delims = delimiters or template_delimiters(tokenizer)
    prompt = render_prompt(tokenizer, question)
    target = render_target(steps, answer) + delims.terminator

    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]

    budget = max_len - len(prompt_ids)
    if budget <= 0:
        raise ValueError(
            f"prompt alone is {len(prompt_ids)} tokens, which does not fit max_len={max_len}"
        )
    if len(target_ids) > budget:
        raise ValueError(
            f"target needs {len(target_ids)} tokens but only {budget} of max_len={max_len} "
            f"remain after a {len(prompt_ids)}-token prompt; raise max_len instead of truncating"
        )

    return {
        "input_ids": prompt_ids + target_ids,
        "labels": [-100] * len(prompt_ids) + target_ids,
        "attention_mask": [1] * (len(prompt_ids) + len(target_ids)),
    }


def build_dataset(
    tokenizer,
    rows: list[dict],
    max_len: int = 1024,
    max_skip_frac: float = 0.02,
    verbose: bool = True,
) -> tuple[list[dict], list[dict]]:
    """Encode every row, reporting what could not fit instead of dropping it silently.

    A handful of over-long rows is normal and safe to skip; a large fraction means the
    length budget or the prompt shape is wrong, so this raises rather than training on a
    biased subset.
    """
    delims = template_delimiters(tokenizer)
    encoded, skipped = [], []
    for row in rows:
        try:
            encoded.append(
                build_example(
                    tokenizer, row["question"], row["steps"], row["answer"],
                    max_len=max_len, delimiters=delims,
                )
            )
        except ValueError as exc:
            skipped.append({"question": row["question"], "reason": str(exc)})

    frac = len(skipped) / max(len(rows), 1)
    if verbose:
        print(f"encoded {len(encoded)} rows, skipped {len(skipped)} ({frac:.2%})")
        for item in skipped[:3]:
            print("  skip:", item["reason"][:160])
    if frac > max_skip_frac:
        raise SystemExit(
            f"{frac:.1%} of rows do not fit max_len; fix the length budget instead of training "
            f"on the {1 - frac:.1%} that happen to fit"
        )
    if not encoded:
        raise SystemExit("no rows encoded; check the tokenizer and chat template")
    return encoded, skipped


def build_text_dataset(
    tokenizer,
    rows: list[dict],
    max_len: int = 1024,
    max_skip_frac: float = 0.02,
    verbose: bool = True,
) -> tuple[list[dict], list[dict]]:
    """Encode rows as ``{"text": ...}`` for trainers that mask the prompt themselves.

    Unsloth's ``train_on_responses_only`` locates the turn markers in the tokenised row and
    sets the prompt to -100, so its dataset carries text instead of pre-masked ids. The
    length check stays here: the trainer truncates an over-long row without a word, which
    cuts the answer block and trains the model to stop before it gives one.
    """
    tokenizer = text_tokenizer(tokenizer)
    delims = template_delimiters(tokenizer)
    encoded, skipped = [], []
    for row in rows:
        text = render_example(
            tokenizer, row["question"], row["steps"], row["answer"], delimiters=delims
        )
        n_tokens = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if n_tokens > max_len:
            skipped.append(
                {
                    "question": row["question"],
                    "reason": f"{n_tokens} tokens > max_len={max_len}; raise max_len",
                }
            )
            continue
        encoded.append({"text": text})

    frac = len(skipped) / max(len(rows), 1)
    if verbose:
        print(f"encoded {len(encoded)} rows as text, skipped {len(skipped)} ({frac:.2%})")
        for item in skipped[:3]:
            print("  skip:", item["reason"][:160])
    if frac > max_skip_frac:
        raise SystemExit(
            f"{frac:.1%} of rows do not fit max_len; fix the length budget instead of training "
            f"on the {1 - frac:.1%} that happen to fit"
        )
    if not encoded:
        raise SystemExit("no rows encoded; check the tokenizer and chat template")
    return encoded, skipped


def parse_completion(text: str) -> tuple[str | None, str | None]:
    """Extract (reasoning, answer). Either can be None when the model never closed a block."""
    reasoning = _REASONING_RE.search(text)
    answer = _ANSWER_RE.search(text)
    return (
        reasoning.group(1).strip() if reasoning else None,
        answer.group(1).strip() if answer else None,
    )


def format_ok(text: str) -> tuple[bool, str]:
    """Check the two blocks exist, are closed, and appear in the right order.

    Order matters. A model that emits the answer first and the working afterwards has
    learned the format as a bag of tags, and at inference time the working cannot inform
    the answer because it does not exist yet.
    """
    open_r = text.find(REASONING_OPEN)
    close_r = text.find(REASONING_CLOSE)
    open_a = text.find(ANSWER_OPEN)
    close_a = text.find(ANSWER_CLOSE)
    if open_r < 0:
        return False, "no_reasoning_block"
    if close_r < 0:
        return False, "unclosed_reasoning"
    if open_a < 0:
        return False, "no_answer_block"
    if close_a < 0:
        return False, "unclosed_answer"
    if not open_r < close_r < open_a < close_a:
        return False, "blocks_out_of_order"
    if not text[open_r + len(REASONING_OPEN):close_r].strip():
        return False, "empty_reasoning"
    if not text[open_a + len(ANSWER_OPEN):close_a].strip():
        return False, "empty_answer"
    if len(_TAGS_RE.findall(text)) != 4:
        return False, "extra_tags"
    if (text[:open_r].strip() or text[close_r + len(REASONING_CLOSE):open_a].strip()
            or text[close_a + len(ANSWER_CLOSE):].strip()):
        return False, "extra_text"
    return True, "ok"


_NUMBER_PATTERN = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
_NUMBER_RE = re.compile(_NUMBER_PATTERN)
_DECORATED_NUMBER_RE = re.compile(
    r"\$?\s*" + _NUMBER_PATTERN + r"(?:\s+USD)?",
    re.IGNORECASE,
)


def normalise_answer(text: str) -> str:
    """Strip allowed display decorations from a single decimal. Keep other text intact."""
    text = text.strip()
    if _DECORATED_NUMBER_RE.fullmatch(text):
        return re.sub(r"^\$\s*|\s+USD$|,", "", text, flags=re.IGNORECASE)
    return text


def format_value_ok(text: str, expected: str) -> bool:
    """A direct response must be one unadorned number or an ISO-format date."""
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", expected):
        return re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text) is not None
    return "," not in text and _NUMBER_RE.fullmatch(text) is not None


def answers_match(predicted: str | None, expected: str) -> bool:
    """Match date strings exactly or compare single decimals without float tolerance."""
    if predicted is None:
        return False
    if predicted.strip() == expected.strip():
        return True
    number = normalise_answer(predicted)
    if not (_NUMBER_RE.fullmatch(number) and _NUMBER_RE.fullmatch(expected.strip())):
        return False
    return Decimal(number.replace(",", "")) == Decimal(expected.strip().replace(",", ""))
