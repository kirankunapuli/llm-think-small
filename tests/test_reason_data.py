"""The generator's contract: a trace that verifies is a trace that cannot disagree with its maths."""

import json
import sys

import pytest
import reason_data as rd


@pytest.mark.parametrize("domain", sorted(rd.DOMAINS))
def test_every_domain_fills_the_requested_count(domain):
    """Regression: unit_chain used to have 320 unique questions and build_split spun forever."""
    rows = rd.build_split(domain, 600, seed_base=17)
    assert len(rows) == 600
    assert len({row["question"] for row in rows}) == 600
    for row in rows[:25]:
        ok, why = rd.verify_row(row)
        assert ok, why


def test_generation_is_deterministic():
    first = rd.make_row("tiered_pricing", 4242)
    second = rd.make_row("tiered_pricing", 4242)
    assert first == second


def test_tampered_answer_fails_verification():
    row = rd.make_row("rate_allocation", 99)
    row["answer"] = "0.00"
    ok, why = rd.verify_row(row)
    assert not ok
    assert "answer_drift" in why


def test_tampered_step_fails_verification():
    row = rd.make_row("business_days", 7)
    row["steps"] = row["steps"][:-1]
    ok, why = rd.verify_row(row)
    assert not ok
    assert why == "steps_drift"


def test_calendar_trace_counts_partial_weeks_and_weekday_holidays():
    spec = {"start": "2026-04-02", "days": 3, "holidays": ["2026-04-03"]}
    steps, answer = rd.solve_days(spec, detailed_trace=True)
    assert answer == "2026-04-08"
    assert steps[1:3] == [
        "2026-04-03 to 2026-04-05: 0 workdays, 2 weekend days, 1 weekday holidays. Counted 0 of 3 workdays.",
        "2026-04-06 to 2026-04-08: 3 workdays, 0 weekend days, 0 weekday holidays. Counted 3 of 3 workdays.",
    ]


def test_allocation_trace_keeps_the_exact_fraction_before_flooring():
    spec = {"total": "1000", "weights": [2, 2, 2]}
    steps, answer = rd.solve_alloc(spec, detailed_trace=True)
    assert "200000/6 cents, floor to 33333 cents" in steps[1]
    assert answer == "333.34"


@pytest.mark.parametrize("domain", ["business_days", "rate_allocation"])
def test_previous_trace_schema_remains_verifiable(domain):
    old = rd.make_row(domain, 99, schema_version=2)
    revised = rd.make_row(domain, 99)
    assert old["steps"] != revised["steps"]
    assert old["answer"] == revised["answer"]
    assert rd.verify_row(old) == rd.verify_row(revised) == (True, "ok")


def test_pricing_contains_tiers_and_question_drift_is_detected():
    row = rd.make_row("tiered_pricing", 17)
    for item in row["spec"]["items"]:
        assert f"price multiplier of {item['tier_factor']}" in row["question"]
    row["question"] = "different prompt"
    assert rd.verify_row(row) == (False, "question_drift")


def test_answer_is_digits_only():
    for domain in rd.DOMAINS:
        row = rd.make_row(domain, 123)
        answer = row["answer"]
        assert answer, "empty answer"
        if domain == "business_days":
            assert answer.count("-") == 2, f"date answers are YYYY-MM-DD, got {answer}"
        else:
            assert answer.replace(".", "", 1).isdigit(), f"{domain} answer is {answer!r}"


def test_unknown_domain_is_reported_not_raised():
    ok, why = rd.verify_row({"domain": "nope", "spec": {}, "steps": [], "answer": ""})
    assert (ok, why) == (False, "unknown_domain")


def test_splits_do_not_share_questions(tmp_path, monkeypatch):
    """Regression: disjoint seed ranges alone left 183 of 600 test questions in training."""
    monkeypatch.setattr(
        sys,
        "argv",
        ["reason_data.py", "--out", str(tmp_path), "--n", "400", "--valid", "40", "--test", "40"],
    )
    rd.main()

    splits = {
        split: [json.loads(line) for line in (tmp_path / f"{split}.jsonl").read_text().splitlines()]
        for split in ("train", "valid", "test")
    }
    questions = {split: {row["question"] for row in rows} for split, rows in splits.items()}
    assert [len(rows) for rows in splits.values()] == [400, 40, 40]
    assert not questions["train"] & questions["valid"]
    assert not questions["train"] & questions["test"]
    assert not questions["valid"] & questions["test"]
    specs = {split: {rd.split_key(row) for row in rows} for split, rows in splits.items()}
    assert not specs["train"] & specs["valid"]
    assert not specs["train"] & specs["test"]
    assert not specs["valid"] & specs["test"]
