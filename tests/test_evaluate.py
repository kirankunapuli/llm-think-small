"""The prompt shape has to match the shape the model was trained on."""

import evaluate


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
