"""Generate quantitative questions and solver traces from structured specifications.

`verify_row()` checks that replay reproduces the recorded trace and answer. Generator
and verifier use the same solver, so a shared arithmetic bug can survive replay.

Four domains, all quantitative, all with an exact answer:

    tiered_pricing    line items, a discount, a tax rate, money rounded at every step
    unit_chain        a value converted through one to three units, then priced
    business_days     a date advanced by working days, skipping weekends and holidays
    rate_allocation   an amount split by weights, with the rounding remainder assigned

Run:  python build/reason_data.py --out data --n 2400
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

CENT = Decimal("0.01")
FOUR = Decimal("0.0001")

PRODUCTS = [
    ("PROD-SEATS", Decimal("24.00")),
    ("PROD-API", Decimal("0.018")),
    ("PROD-STORAGE", Decimal("3.75")),
    ("PROD-SUPPORT", Decimal("185.00")),
    ("PROD-SANDBOX", Decimal("49.50")),
]

UNITS = {
    "kg": ("lb", Decimal("2.20462")),
    "lb": ("oz", Decimal("16")),
    "km": ("mi", Decimal("0.621371")),
    "mi": ("ft", Decimal("5280")),
    "L": ("gal", Decimal("0.264172")),
    "gal": ("qt", Decimal("4")),
    "m": ("ft", Decimal("3.28084")),
}


def money(value: Decimal) -> str:
    """Two decimals, half-up, no separators. The answer format has to match this exactly."""
    return str(value.quantize(CENT, rounding=ROUND_HALF_UP))


def plain(value: Decimal) -> str:
    """Trim trailing zeros so a step reads like arithmetic and not like a spreadsheet."""
    text = format(value.normalize(), "f")
    return text if "." not in text else text.rstrip("0").rstrip(".")


# ---------------------------------------------------------------- tiered pricing

def spec_tiered(rng: random.Random) -> dict:
    count = rng.randint(2, 4)
    picks = rng.sample(PRODUCTS, count)
    items = []
    for name, unit in picks:
        qty = rng.choice([12, 25, 40, 60, 100, 250, 400, 750, 1200])
        tier = Decimal("1") if qty < 100 else (Decimal("0.92") if qty < 500 else Decimal("0.85"))
        items.append({
            "product": name,
            "qty": qty,
            "list_price": str(unit),
            "tier_factor": str(tier),
        })
    return {
        "domain": "tiered_pricing",
        "items": items,
        "discount_pct": str(rng.choice([0, 5, 8, 12, 15, 18, 22])),
        "tax_pct": str(rng.choice([0, 7.5, 12, 18, 20])),
    }


def solve_tiered(spec: dict) -> tuple[list[str], str]:
    steps: list[str] = []
    subtotal = Decimal("0")
    for index, item in enumerate(spec["items"], start=1):
        qty = Decimal(item["qty"])
        listed = Decimal(item["list_price"])
        tier = Decimal(item["tier_factor"])
        unit = (listed * tier).quantize(FOUR, rounding=ROUND_HALF_UP)
        line = (qty * unit).quantize(CENT, rounding=ROUND_HALF_UP)
        subtotal += line
        if tier == Decimal("1"):
            steps.append(f"Line {index}: {item['qty']} x {plain(listed)} = {money(line)}")
        else:
            steps.append(
                f"Line {index}: {item['qty']} x {plain(listed)} x {plain(tier)} tier "
                f"= {item['qty']} x {plain(unit)} = {money(line)}"
            )
    steps.append(f"Subtotal = {money(subtotal)}")

    discount_pct = Decimal(spec["discount_pct"])
    discount = (subtotal * discount_pct / 100).quantize(CENT, rounding=ROUND_HALF_UP)
    net = subtotal - discount
    steps.append(f"Discount {plain(discount_pct)}% of {money(subtotal)} = {money(discount)}")
    steps.append(f"Net after discount = {money(subtotal)} - {money(discount)} = {money(net)}")

    tax_pct = Decimal(spec["tax_pct"])
    tax = (net * tax_pct / 100).quantize(CENT, rounding=ROUND_HALF_UP)
    steps.append(f"Tax {plain(tax_pct)}% of {money(net)} = {money(tax)}")

    total = net + tax
    steps.append(f"Total = {money(net)} + {money(tax)} = {money(total)}")
    return steps, money(total)


def ask_tiered(spec: dict) -> str:
    lines = [
        f"{item['qty']} x {item['product']} at a list price of {plain(Decimal(item['list_price']))}"
        f" and a price multiplier of {item['tier_factor']}"
        for item in spec["items"]
    ]
    parts = "; ".join(lines)
    return (
        f"A quote has {len(spec['items'])} lines: {parts}. "
        f"A {plain(Decimal(spec['discount_pct']))}% discount applies to the subtotal, and "
        f"{plain(Decimal(spec['tax_pct']))}% tax applies to the discounted amount. "
        "Round the adjusted unit prices to four decimals. Round line totals, "
        "the discount and the tax to cents. Use half-up rounding throughout. "
        "What is the final total?"
    )


# ---------------------------------------------------------------- unit chain

def spec_units(rng: random.Random) -> dict:
    # Every unit with a successor is a legal start, and the chain length is capped by
    # how many hops that unit actually has. Starting only from the four chain heads
    # made the question space smaller than the requested row count, so build_split
    # spun forever looking for unique questions that did not exist.
    start = rng.choice([u for u in UNITS if u in ("kg", "lb", "km", "mi", "L", "gal", "m")])
    chain = []
    current = start
    for _ in range(rng.randint(1, 3)):
        if current not in UNITS:
            break
        nxt, factor = UNITS[current]
        chain.append({"from": current, "to": nxt, "factor": str(factor)})
        current = nxt
    return {
        "domain": "unit_chain",
        "value": str(rng.choice([
            Decimal("2.5"), Decimal("4.75"), Decimal("7"), Decimal("9.5"), Decimal("12"),
            Decimal("18.4"), Decimal("22"), Decimal("35"), Decimal("60"),
        ])),
        "chain": chain,
        "unit_cost": str(rng.choice([
            Decimal("0.35"), Decimal("0.85"), Decimal("1.4"), Decimal("2.75"), Decimal("3.9"), Decimal("6.2"),
        ])),
        "fixed_fee": str(rng.choice([
            Decimal("0"), Decimal("7.25"), Decimal("12.50"), Decimal("40"), Decimal("125"), Decimal("250"),
        ])),
    }


def solve_units(spec: dict) -> tuple[list[str], str]:
    value = Decimal(spec["value"])
    steps = [f"Start with {plain(value)} {spec['chain'][0]['from']}"]
    current = value
    for hop in spec["chain"]:
        nxt = (current * Decimal(hop["factor"])).quantize(FOUR, rounding=ROUND_HALF_UP)
        steps.append(
            f"{plain(current)} {hop['from']} x {plain(Decimal(hop['factor']))} "
            f"= {plain(nxt)} {hop['to']}"
        )
        current = nxt
    final_unit = spec["chain"][-1]["to"]
    cost = (current * Decimal(spec["unit_cost"])).quantize(CENT, rounding=ROUND_HALF_UP)
    steps.append(
        f"{plain(current)} {final_unit} x {plain(Decimal(spec['unit_cost']))} per {final_unit} "
        f"= {money(cost)}"
    )
    fee = Decimal(spec["fixed_fee"])
    total = cost + fee
    steps.append(f"Add the fixed fee {money(fee)}: {money(cost)} + {money(fee)} = {money(total)}")
    return steps, money(total)


def ask_units(spec: dict) -> str:
    hops = ", then ".join(f"{h['from']} to {h['to']} at {plain(Decimal(h['factor']))}" for h in spec["chain"])
    return (
        f"Convert {plain(Decimal(spec['value']))} {spec['chain'][0]['from']} as follows: {hops}. "
        f"Keep four decimals on each conversion. Then price the result at "
        f"{plain(Decimal(spec['unit_cost']))} per {spec['chain'][-1]['to']} and add a fixed fee of "
        f"{plain(Decimal(spec['fixed_fee']))}. Round money to two decimals. "
        "Use half-up rounding throughout. What is the total cost?"
    )


# ---------------------------------------------------------------- business days

HOLIDAYS = [
    "2026-01-01", "2026-01-26", "2026-03-04", "2026-04-03", "2026-05-01",
    "2026-08-15", "2026-10-02", "2026-11-12", "2026-12-25",
]


def spec_days(rng: random.Random) -> dict:
    start = date(2026, rng.randint(1, 11), rng.randint(1, 28))
    return {
        "domain": "business_days",
        "start": start.isoformat(),
        "days": rng.choice([3, 5, 7, 10, 12, 15, 20, 25]),
        "holidays": HOLIDAYS,
    }


def solve_days(spec: dict, *, detailed_trace: bool = False) -> tuple[list[str], str]:
    holiday_set = {date.fromisoformat(h) for h in spec["holidays"]}
    current = date.fromisoformat(spec["start"])
    steps = [f"Start {current.isoformat()}, a {current.strftime('%A')}"]
    remaining = spec["days"]
    skipped: list[str] = []
    week_start = current + timedelta(days=1)
    workdays = weekends = holidays = 0
    while remaining > 0:
        current += timedelta(days=1)
        if current.weekday() >= 5:
            skipped.append(f"{current.isoformat()} {current.strftime('%A')} weekend")
            weekends += 1
        elif current in holiday_set:
            skipped.append(f"{current.isoformat()} holiday")
            holidays += 1
        else:
            remaining -= 1
            workdays += 1
        if detailed_trace and (current.weekday() == 6 or not remaining):
            steps.append(
                f"{week_start.isoformat()} to {current.isoformat()}: "
                f"{workdays} workdays, {weekends} weekend days, {holidays} weekday holidays. "
                f"Counted {spec['days'] - remaining} of {spec['days']} workdays."
            )
            week_start = current + timedelta(days=1)
            workdays = weekends = holidays = 0
    if skipped and not detailed_trace:
        shown = "; ".join(skipped[:6])
        more = "" if len(skipped) <= 6 else f"; and {len(skipped) - 6} more"
        steps.append(f"Skipped {len(skipped)} non-working days: {shown}{more}")
    steps.append(
        f"Advanced {spec['days']} working days from {spec['start']} to {current.isoformat()}"
    )
    return steps, current.isoformat()


def ask_days(spec: dict) -> str:
    return (
        f"A review is due {spec['days']} working days after {spec['start']}. Weekends do not "
        f"count, and neither do these holidays in 2026: {', '.join(spec['holidays'])}. "
        f"What is the due date? Answer as YYYY-MM-DD."
    )


# ---------------------------------------------------------------- rate allocation

def spec_alloc(rng: random.Random) -> dict:
    count = rng.randint(3, 4)
    weights = [rng.randint(2, 9) for _ in range(count)]
    total = Decimal(rng.choice([1000, 1250, 2500, 4200, 7777, 10000, 12345]))
    return {
        "domain": "rate_allocation",
        "total": str(total),
        "weights": weights,
    }


def solve_alloc(spec: dict, *, detailed_trace: bool = False) -> tuple[list[str], str]:
    total = Decimal(spec["total"])
    weights = spec["weights"]
    denominator = sum(weights)
    steps = [f"Total to allocate {money(total)} across weights {weights}, sum {denominator}"]

    exact = [(total * Decimal(w) / Decimal(denominator)) for w in weights]
    floored = [value.quantize(CENT, rounding="ROUND_FLOOR") for value in exact]
    for index, (w, value, floor) in enumerate(zip(weights, exact, floored, strict=True), start=1):
        if detailed_trace:
            numerator = int(total / CENT) * w
            steps.append(
                f"Share {index}: {numerator}/{denominator} cents, "
                f"floor to {int(floor / CENT)} cents = {money(floor)}."
            )
        else:
            steps.append(
                f"Share {index}: {money(total)} x {w}/{denominator} = {money(value)}, floor {money(floor)}"
            )

    remainder_cents = int(((total - sum(floored)) / CENT).to_integral_value(rounding=ROUND_HALF_UP))
    steps.append(f"Unallocated after flooring = {money(total - sum(floored))}, {remainder_cents} cents")

    order = sorted(range(len(weights)), key=lambda i: (-weights[i], i))
    allocated = list(floored)
    for k in range(remainder_cents):
        allocated[order[k % len(order)]] += CENT
    steps.append(
        "Assign remaining cents to the largest weight first: "
        + ", ".join(money(a) for a in allocated)
    )

    target = order[0]
    steps.append(f"The largest weight is {weights[target]} at index {target + 1}, allocated {money(allocated[target])}")
    return steps, money(allocated[target])


def ask_alloc(spec: dict) -> str:
    return (
        f"Allocate {money(Decimal(spec['total']))} across {len(spec['weights'])} lines with weights "
        f"{spec['weights']}. Compute each share exactly and floor to cents. "
        "Distribute leftover cents one per line in descending weight order, breaking ties by "
        "earlier line. What amount does the first line with the largest weight receive?"
    )


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# ---------------------------------------------------------------- registry

DOMAINS = {
    "tiered_pricing": (spec_tiered, solve_tiered, ask_tiered),
    "unit_chain": (spec_units, solve_units, ask_units),
    "business_days": (spec_days, solve_days, ask_days),
    "rate_allocation": (spec_alloc, solve_alloc, ask_alloc),
}


def solve_spec(domain: str, spec: dict, schema_version: int) -> tuple[list[str], str]:
    _, solve, _ = DOMAINS[domain]
    if schema_version == 3 and domain in ("business_days", "rate_allocation"):
        return solve(spec, detailed_trace=True)
    return solve(spec)


def make_row(domain: str, seed: int, *, schema_version: int = 3) -> dict:
    spec_fn, _, ask_fn = DOMAINS[domain]
    rng = random.Random(seed)
    spec = spec_fn(rng)
    steps, answer = solve_spec(domain, spec, schema_version)
    return {
        "domain": domain,
        "schema_version": schema_version,
        "seed": seed,
        "question": ask_fn(spec),
        "steps": steps,
        "answer": answer,
        "spec": spec,
    }


def verify_row(row: dict) -> tuple[bool, str]:
    """Re-solve from the stored specification and compare with the recorded trace.

    This is the check that makes the dataset trustworthy: it proves the prose in `steps`
    still agrees with the arithmetic, so a refactor of a solver cannot silently leave old
    rows behind.
    """
    domain = row["domain"]
    if domain not in DOMAINS:
        return False, "unknown_domain"
    _, _, ask_fn = DOMAINS[domain]
    if row["spec"].get("domain") != domain:
        return False, "spec_domain_mismatch"
    schema_version = row.get("schema_version", 1)
    if schema_version not in (1, 2, 3):
        return False, "unknown_schema_version"
    if schema_version >= 2 and row.get("question") != ask_fn(row["spec"]):
        return False, "question_drift"
    steps, answer = solve_spec(domain, row["spec"], schema_version)
    if answer != row["answer"]:
        return False, f"answer_drift {row['answer']} vs {answer}"
    if steps != row["steps"]:
        return False, "steps_drift"
    return True, "ok"


def split_key(row: dict) -> str:
    """Group equivalent inputs when line order does not change the requested value."""
    spec = row["spec"].copy()
    if row["domain"] == "tiered_pricing":
        spec["items"] = sorted(spec["items"], key=lambda item: item["product"])
    if row["domain"] == "rate_allocation":
        spec["weights"] = sorted(spec["weights"])
    return json.dumps(spec, sort_keys=True)


def build_split(
    domain: str, count: int, seed_base: int, exclude: set[str] | None = None, *, schema_version: int = 3
) -> list[dict]:
    """Collect `count` distinct questions, or fail instead of spinning forever.

    Distinctness is by canonical spec, so a domain whose spec space is smaller than the
    requested count can never satisfy this. Without the guard that mismatch looks like a
    hang rather than a schema bug.

    `exclude` is the canonical specs already used by another split. Disjoint seed ranges are not
    enough on their own: a domain with a few thousand possible questions will collide by
    chance, and a test question that also appears in training reports a score the model did
    not earn.
    """
    rows, seen = [], set(exclude or ())
    seed = seed_base
    limit = max(10_000, count * 100)
    while len(rows) < count:
        if seed - seed_base > limit:
            raise SystemExit(
                f"{domain}: only {len(rows)} of {count} unique questions after {limit} seeds; "
                f"widen the spec space in spec_{domain.split('_')[0]}()"
            )
        row = make_row(domain, seed, schema_version=schema_version)
        seed += 1
        key = split_key(row)
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate verified reasoning traces.")
    parser.add_argument("--out", default="data")
    parser.add_argument("--n", type=int, default=2400, help="training rows across all domains")
    parser.add_argument("--valid", type=int, default=120)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    domains = list(DOMAINS)
    if args.n <= 0 or min(args.valid, args.test) < 0:
        parser.error("training size must be positive and validation/test sizes nonnegative")
    if any(size % len(domains) for size in (args.n, args.valid, args.test)):
        parser.error(f"split sizes must be multiples of {len(domains)} for equal domain counts")
    per_domain = args.n // len(domains)

    splits = {
        "train": {d: per_domain for d in domains},
        "valid": {d: args.valid // len(domains) for d in domains},
        "test": {d: args.test // len(domains) for d in domains},
    }
    offsets = {"train": 0, "valid": 500_000, "test": 900_000}

    summary = {}
    used: set[str] = set()
    for split, plan in splits.items():
        rows = []
        for index, domain in enumerate(domains):
            rows.extend(
                build_split(
                    domain,
                    plan[domain],
                    args.seed + offsets[split] + index * 1000,
                    exclude=used,
                )
            )
        for row in rows:
            ok, reason = verify_row(row)
            if not ok:
                raise SystemExit(f"verification failed on {row['domain']}: {reason}")
        path = out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        used.update(split_key(row) for row in rows)
        summary[split] = len(rows)

    first = splits["train"]
    print(f"train {summary['train']}  valid {summary['valid']}  test {summary['test']}")
    print(f"domains: {', '.join(f'{d}={first[d]}' for d in domains)}")
    sample = make_row("tiered_pricing", args.seed)
    print("\nsample question:\n ", sample["question"])
    print("sample target:\n ", "\n  ".join(sample["steps"]))
    print("  answer:", sample["answer"])


if __name__ == "__main__":
    main()
