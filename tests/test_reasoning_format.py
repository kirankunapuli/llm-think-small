"""The format module owns the three places a fine-tune fails silently, so test all three."""

import pytest
import reasoning_format as fmt


class FakeTokenizer:
    """Whitespace tokenizer with a chat template and one BPE-style merge at the boundary.

    The merge is the point. Tokenising `prompt + target` as one string loses a token when
    `<model>` meets `<reasoning>`, which is exactly the bug the separate tokenisation avoids,
    and it is invisible unless a test can tell the two paths apart.
    """

    eos_token = "<end>"

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def _id(self, token: str) -> int:
        return self.vocab.setdefault(token, len(self.vocab) + 1)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        parts = []
        for message in messages:
            role, content = message["role"], message["content"]
            if role == "system":
                parts.append(f"<sys>{content}</sys>")
            elif role == "user":
                parts.append(f"<user>{content}</user>")
            else:
                parts.append(f"<model>{content}")
        parts.append("<model>" if add_generation_prompt else "<end>")
        return "".join(parts)

    def __call__(self, text, add_special_tokens=False):
        tokens: list[str] = []
        for token in text.split():
            if tokens and tokens[-1] == "<model>" and token.startswith(fmt.REASONING_OPEN):
                tokens[-1] = f"{fmt.REASONING_OPEN}<merged>"
                continue
            tokens.append(token)
        return {"input_ids": [self._id(token) for token in tokens]}


@pytest.fixture
def tok():
    return FakeTokenizer()


@pytest.fixture
def delims(tok):
    return fmt.template_delimiters(tok)


def test_template_delimiters_reads_the_template(tok, delims):
    assert delims.generation_prefix.endswith("<model>")
    assert delims.terminator == "<end>"


def test_labels_mask_only_the_target(tok, delims):
    example = fmt.build_example(
        tok, "how much?", ["step one", "step two"], "42", max_len=512, delimiters=delims
    )
    prompt_text = tok.apply_chat_template(
        [
            {"role": "system", "content": fmt.SYSTEM_PROMPT},
            {"role": "user", "content": "how much?"},
        ],
        add_generation_prompt=True,
    )
    n_prompt = len(tok(prompt_text)["input_ids"])

    assert example["input_ids"][:n_prompt] == tok(prompt_text)["input_ids"]
    assert all(label == -100 for label in example["labels"][:n_prompt])
    assert example["labels"][n_prompt:] == example["input_ids"][n_prompt:]
    assert all(label != -100 for label in example["labels"][n_prompt:])
    assert len(example["attention_mask"]) == len(example["input_ids"])


def test_joint_tokenisation_would_lose_a_token_but_we_do_not(tok, delims):
    question, steps, answer = "how much?", ["step one"], "42"
    prompt = tok.apply_chat_template(
        [
            {"role": "system", "content": fmt.SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        add_generation_prompt=True,
    )
    target = fmt.render_target(steps, answer) + delims.terminator
    joint = tok(prompt + target)["input_ids"]
    separate = tok(prompt)["input_ids"] + tok(target)["input_ids"]

    assert len(joint) == len(separate) - 1, "fixture no longer exercises a boundary merge"
    example = fmt.build_example(tok, question, steps, answer, max_len=512, delimiters=delims)
    assert len(example["input_ids"]) == len(separate)


def test_long_target_raises_instead_of_truncating(tok, delims):
    prompt_len = len(
        tok(
            tok.apply_chat_template(
                [
                    {"role": "system", "content": fmt.SYSTEM_PROMPT},
                    {"role": "user", "content": "q"},
                ],
                add_generation_prompt=True,
            )
        )["input_ids"]
    )
    with pytest.raises(ValueError, match="raise max_len instead of truncating"):
        fmt.build_example(tok, "q", ["a " * 50], "1", max_len=prompt_len + 5, delimiters=delims)


def test_prompt_that_does_not_fit_raises(tok, delims):
    with pytest.raises(ValueError, match="does not fit max_len"):
        fmt.build_example(tok, "q", ["step"], "1", max_len=4, delimiters=delims)


def test_build_dataset_reports_skips_and_refuses_a_biased_subset(tok):
    rows = [
        {"question": "q1", "steps": ["step"], "answer": "1"},
        {"question": "q2", "steps": ["step"], "answer": "2"},
        {"question": "q3", "steps": ["word " * 400], "answer": "3"},
    ]
    encoded, skipped = fmt.build_dataset(tok, rows, max_len=256, max_skip_frac=0.5, verbose=False)
    assert (len(encoded), len(skipped)) == (2, 1)
    assert "raise max_len" in skipped[0]["reason"]

    with pytest.raises(SystemExit, match="do not fit max_len"):
        fmt.build_dataset(tok, rows, max_len=256, max_skip_frac=0.1, verbose=False)


def test_format_ok_accepts_a_rendered_target():
    ok, why = fmt.format_ok(fmt.render_target(["1 + 1 = 2"], "2"))
    assert (ok, why) == (True, "ok")


@pytest.mark.parametrize(
    "text,reason",
    [
        ("<answer>2</answer>", "no_reasoning_block"),
        ("<reasoning>1 + 1 = 2<answer>2</answer>", "unclosed_reasoning"),
        ("<reasoning>1 + 1 = 2</reasoning>", "no_answer_block"),
        ("<reasoning>1 + 1 = 2</reasoning><answer>2", "unclosed_answer"),
        ("<answer>2</answer><reasoning>1 + 1 = 2</reasoning>", "blocks_out_of_order"),
        ("<reasoning></reasoning><answer>2</answer>", "empty_reasoning"),
        ("<reasoning>1 + 1 = 2</reasoning><answer></answer>", "empty_answer"),
    ],
)
def test_format_ok_rejects_broken_output(text, reason):
    ok, why = fmt.format_ok(text)
    assert (ok, why) == (False, reason)


def test_parse_completion_round_trips():
    text = fmt.render_target(["40 * 2 = 80", "80 + 5 = 85"], "85")
    reasoning, answer = fmt.parse_completion(text)
    assert answer == "85"
    assert reasoning.splitlines() == ["40 * 2 = 80", "80 + 5 = 85"]


@pytest.mark.parametrize(
    "predicted,expected,expected_match",
    [
        ("3750.0", "3750.00", True),
        ("$13,398.97", "13398.97", True),
        ("13398.97 USD", "13398.97", True),
        ("0.3", "0.30", True),
        ("1 2", "12", False),
        ("12 apples", "12", False),
        ("12%", "12", False),
        ("1,2", "12", False),
        ("1000000.001", "1000000", False),
        ("2026-03-10", "2026-03-10", True),
        ("2026-03-11", "2026-03-10", False),
        ("13399", "13398.97", False),
        (None, "1", False),
        ("", "1", False),
    ],
)
def test_answers_match(predicted, expected, expected_match):
    assert fmt.answers_match(predicted, expected) is expected_match


def test_answers_match_keeps_dates_that_differ_only_in_separator():
    assert not fmt.answers_match("2026/03/10", "2026-03-10")


def test_format_rejects_whitespace_only_and_duplicate_blocks():
    assert fmt.format_ok("<reasoning> \n </reasoning><answer>2</answer>") == (
        False, "empty_reasoning"
    )
    assert fmt.format_ok("<reasoning>work</reasoning><answer>2</answer><answer>3</answer>") == (
        False, "extra_tags"
    )


def test_render_example_is_the_prompt_plus_the_target_plus_the_terminator(tok, delims):
    """The text path and the masked path must render the same conversation.

    Unsloth masks an already-tokenised row, so a drifted renderer would train on a different
    prompt shape than the one the scorer sends at inference time.
    """
    text = fmt.render_example(tok, "2 + 2?", ["2 + 2 = 4"], "4", delimiters=delims)
    assert text.startswith(fmt.render_prompt(tok, "2 + 2?"))
    assert text.endswith(fmt.render_target(["2 + 2 = 4"], "4") + delims.terminator)
    example = fmt.build_example(tok, "2 + 2?", ["2 + 2 = 4"], "4", max_len=64, delimiters=delims)
    # The fake tokenizer merges `<model>` with `<reasoning>`, so the joined string is one
    # token shorter than the separately tokenised prompt and target. That gap is why the
    # masked path cannot be scored by slicing the joined ids.
    joined = tok(text, add_special_tokens=False)["input_ids"]
    assert len(joined) == len(example["input_ids"]) - 1


def test_build_text_dataset_reports_over_long_rows_instead_of_truncating(tok):
    rows = [{"question": "2 + 2?", "steps": ["2 + 2 = 4"], "answer": "4"}]
    encoded, skipped = fmt.build_text_dataset(tok, rows, max_len=1024, verbose=False)
    assert len(encoded) == 1 and not skipped
    assert set(encoded[0]) == {"text"}

    with pytest.raises(SystemExit, match="do not fit max_len"):
        fmt.build_text_dataset(tok, rows, max_len=8, verbose=False)

    two = rows + [{"question": "3 + 3?", "steps": ["3 + 3 = 6"] * 200, "answer": "6"}]
    encoded, skipped = fmt.build_text_dataset(
        tok, two, max_len=80, max_skip_frac=0.6, verbose=False
    )
    assert len(encoded) == 1
    assert "max_len=80" in skipped[0]["reason"]


class FakeProcessor:
    """What `FastModel` returns for Gemma 4: a wrapper that reads strings as images.

    Calling it with text raises exactly what transformers raises, which is what makes this
    a regression test for the Kaggle run instead of a restatement of the wrapper.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, *args, **kwargs):
        raise ValueError(
            "Incorrect image source. Must be a valid URL ... Failed with Incorrect padding"
        )

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, **kwargs)


def test_text_tokenizer_unwraps_a_multimodal_processor(tok):
    assert fmt.text_tokenizer(FakeProcessor(tok)) is tok


def test_text_tokenizer_leaves_a_tokenizer_alone(tok):
    assert fmt.text_tokenizer(tok) is tok


def test_build_text_dataset_accepts_a_processor(tok):
    rows = [{"question": "what is 1 + 1", "steps": ["1 + 1 = 2"], "answer": "2"}]

    encoded, skipped = fmt.build_text_dataset(
        FakeProcessor(tok), rows, max_len=512, verbose=False
    )

    assert not skipped
    assert encoded[0]["text"].startswith("<sys>")
