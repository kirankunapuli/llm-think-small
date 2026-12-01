"""The card is generated, so a placeholder without a value is a silent blank in a published artifact."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import publish

ROOT = Path(__file__).resolve().parents[1]


def test_every_model_card_placeholder_has_a_value(tmp_path):
    comparison = tmp_path / "comparison.json"
    comparison.write_text(
        json.dumps(
            {
                "n_shared": 200,
                "mcnemar_p": 0.0012,
                "delta": {
                    "base_rate": 0.41,
                    "tuned_rate": 0.78,
                    "delta": 0.37,
                    "ci_low": 0.29,
                    "ci_high": 0.45,
                    "tuned_wins": 80,
                    "base_wins": 6,
                },
            }
        ),
        encoding="utf-8",
    )
    summary = tmp_path / "train_summary.json"
    summary.write_text(
        json.dumps(
            {
                "train_rows": 6000,
                "completed_steps": 375,
                "wall_seconds": 1500,
                "trainable_params": 40_000_000,
                "peak_vram_gb": 9.4,
                "max_len": 768,
                "lora": {"r": 16},
            }
        ),
        encoding="utf-8",
    )

    args = SimpleNamespace(
        model="google/gemma-3-4b-it",
        comparison=str(comparison),
        train_summary=str(summary),
    )
    context = publish.build_context(args)

    card = (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
    placeholders = set(re.findall(r"\{\{(\w+)\}\}", card))
    assert placeholders, "card has no placeholders; did the template change?"
    assert placeholders - set(context) == set()

    assert context["ACC_TUNED"] == "78.0"
    assert context["DELTA_POINTS"] == "+37.0"
    assert context["TRAIN_ROWS"] == "6,000"
    assert context["BASE_CI"].count("-") == 1


def test_merge_keeps_the_upstream_slow_tokenizer(tmp_path):
    """Regression: without tokenizer.model, llama.cpp took the GPT-2 path and asserted."""
    base = tmp_path / "base"
    base.mkdir()
    for name in ("tokenizer.model", "tokenizer.json", "special_tokens_map.json"):
        (base / name).write_text("{}", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()

    copied = publish.copy_tokenizer_files(str(base), out)

    assert set(copied) == {"tokenizer.model", "tokenizer.json", "special_tokens_map.json"}
    assert (out / "tokenizer.model").read_text(encoding="utf-8") == "{}"
    assert not (out / "vocab.json").exists()
