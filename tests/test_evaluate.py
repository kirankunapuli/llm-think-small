"""Prompt construction and paired evaluation."""

import json
from types import SimpleNamespace

import evaluate
import pytest
import torch


class _Tokenizer:
    def __init__(self, bos_token):
        self.bos_token = bos_token


def test_a_template_that_already_opens_with_bos_adds_nothing():
    tok = _Tokenizer("<bos>")
    assert evaluate.needs_special_tokens(tok, ["<bos>hello", "<bos>world"]) is False


def test_a_template_without_bos_still_gets_one():
    tok = _Tokenizer("<bos>")
    assert evaluate.needs_special_tokens(tok, ["hello", "world"]) is True


def test_a_tokenizer_without_a_bos_token_leaves_it_to_the_tokenizer():
    assert evaluate.needs_special_tokens(_Tokenizer(None), ["hello"]) is True


def test_limited_eval_samples_every_domain_in_a_domain_ordered_file():
    rows = [{"domain": domain, "question": str(i)} for domain in "abcd" for i in range(150)]
    sample = evaluate.select_rows(rows, 200, seed=13)
    assert sample == evaluate.select_rows(rows, 200, seed=13)
    assert all(sum(row["domain"] == domain for row in sample) == 50 for domain in "abcd")


def test_generation_cap_excludes_rows_that_emitted_either_stop_token():
    class TokenBatch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        bos_token = "<bos>"
        pad_token_id = 0

        def __call__(self, prompts, **kwargs):
            return TokenBatch(input_ids=torch.tensor([[1], [1], [1]]))

        def batch_decode(self, tokens, *, skip_special_tokens):
            return ["stopped early", "hit limit", "stopped at limit"]

    model = SimpleNamespace(
        parameters=lambda: iter([torch.empty(0)]),
        generation_config=SimpleNamespace(eos_token_id=[2, 3]),
        generate=lambda **kwargs: torch.tensor([[1, 4, 2, 0], [1, 4, 5, 6], [1, 4, 5, 3]]),
    )
    assert evaluate.generate(model, Tokenizer(), ["a", "b", "c"], 3, 3) == [
        ("stopped early", False),
        ("hit limit", True),
        ("stopped at limit", False),
    ]


@pytest.mark.parametrize(
    ("prediction", "gold", "format_ok", "strict_correct"),
    [
        ("120.00\n", "120", True, True),
        ("119.99", "120", True, False),
        ("$120", "120", False, False),
        ("Final answer: 120", "120", False, False),
        ("2026-02-17", "2026-02-17", True, True),
    ],
)
def test_direct_answer_scores_single_values(prediction, gold, format_ok, strict_correct):
    row = {"domain": "example", "question": "question", "answer": gold}
    scored = evaluate.score_row(row, prediction, prompt_style="direct")
    assert scored["format_ok"] is format_ok
    assert scored["strict_correct"] is strict_correct


@pytest.mark.parametrize("change", [{"question": "different"}, {"gold": "2"}, {"domain": "other"}])
def test_compare_rejects_inconsistent_pairs(tmp_path, change):
    row = {"question": "q", "gold": "1", "domain": "pricing"}
    paths = [tmp_path / arm for arm in ("base.json", "tuned.json")]
    for path, item in zip(paths, [row, row | change], strict=True):
        path.write_text(json.dumps({"items": [item]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="paired evaluation"):
        evaluate.compare(SimpleNamespace(compare=paths, seed=13))
