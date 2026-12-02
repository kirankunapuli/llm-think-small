(() => {
  const root = document.documentElement;
  const system = window.matchMedia("(prefers-color-scheme: dark)");
  const button = document.getElementById("theme");
  const icon = document.getElementById("theme-icon");
  const label = document.getElementById("theme-label");

  function currentTheme() {
    return root.dataset.theme || (system.matches ? "dark" : "light");
  }

  function updateToggle() {
    const dark = currentTheme() === "dark";
    icon.textContent = dark ? "\u2600" : "\u263e";
    label.textContent = dark ? "Light mode" : "Dark mode";
  }

  button.addEventListener("click", () => {
    root.dataset.theme = currentTheme() === "dark" ? "light" : "dark";
    try {
      localStorage.setItem("reasoning-slm-theme", root.dataset.theme);
    } catch {}
    updateToggle();
  });
  system.addEventListener("change", updateToggle);
  updateToggle();
  button.hidden = false;
})();
(() => {
  const top = document.querySelector(".totop");
  if (!top) return;
  const onScroll = () => {
    top.dataset.show = window.scrollY > 700 ? "true" : "false";
  };
  top.addEventListener("click", (event) => {
    event.preventDefault();
    document.getElementById("main").focus({ preventScroll: true });
    window.scrollTo({ top: 0, behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth" });
  });
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
})();

(() => {
  const ROWS = [
    {
      "domain": "tiered_pricing",
      "seed": 900017,
      "question": "A quote has 4 lines: 750 x PROD-STORAGE at a list price of 3.75 with the quantity tier applied; 40 x PROD-SANDBOX at a list price of 49.5; 750 x PROD-SUPPORT at a list price of 185 with the quantity tier applied; 100 x PROD-API at a list price of 0.018 with the quantity tier applied. A 5% discount applies to the subtotal, and 7.5% tax applies to the discounted amount. Round every money amount to two decimals. What is the final total?",
      "answer": "124908.87",
      "trace": "Line 1: 750 x 3.75 x 0.85 tier = 750 x 3.1875 = 2390.63\nLine 2: 40 x 49.5 = 1980.00\nLine 3: 750 x 185 x 0.85 tier = 750 x 157.25 = 117937.50\nLine 4: 100 x 0.018 x 0.92 tier = 100 x 0.0166 = 1.66\nSubtotal = 122309.79\nDiscount 5% of 122309.79 = 6115.49\nNet after discount = 122309.79 - 6115.49 = 116194.30\nTax 7.5% of 116194.30 = 8714.57\nTotal = 116194.30 + 8714.57 = 124908.87",
      "label": "Tiered pricing",
      "completion": "<reasoning>\nLine 1: 750 x 3.75 x 0.85 tier = 750 x 3.1875 = 2390.63\nLine 2: 40 x 49.5 = 1980.00\nLine 3: 750 x 185 x 0.85 tier = 750 x 157.25 = 117937.50\nLine 4: 100 x 0.018 x 0.92 tier = 100 x 0.0166 = 1.66\nSubtotal = 122309.79\nDiscount 5% of 122309.79 = 6115.49\nNet after discount = 122309.79 - 6115.49 = 116194.30\nTax 7.5% of 116194.30 = 8714.57\nTotal = 116194.30 + 8714.57 = 124908.87\n</reasoning>\n<answer>\n124908.87\n</answer>"
    },
    {
      "domain": "unit_chain",
      "seed": 901017,
      "question": "Convert 2.5 km as follows: km to mi at 0.621371, then mi to ft at 5280. Keep four decimals on each conversion. Then price the result at 3.9 per ft and add a fixed fee of 40. Round money to two decimals. What is the total cost?",
      "answer": "32027.61",
      "trace": "Start with 2.5 km\n2.5 km x 0.621371 = 1.5534 mi\n1.5534 mi x 5280 = 8201.952 ft\n8201.952 ft x 3.9 per ft = 31987.61\nAdd the fixed fee 40.00: 31987.61 + 40.00 = 32027.61",
      "label": "Unit conversion",
      "completion": "<reasoning>\nStart with 2.5 km\n2.5 km x 0.621371 = 1.5534 mi\n1.5534 mi x 5280 = 8208.832 ft\n8208.832 ft x 3.9 per ft = 31914.44\nAdd the fixed fee 40.00: 31914.44 + 40.00 = 31954.44\n</reasoning>\n<answer>\n31954.44\n</answer>"
    },
    {
      "domain": "business_days",
      "seed": 902017,
      "question": "A review is due 15 working days after 2026-03-14. Weekends do not count, and neither do these holidays in 2026: 2026-01-01, 2026-01-26, 2026-03-04, 2026-04-03, 2026-05-01, 2026-08-15, 2026-10-02, 2026-11-12, 2026-12-25. What is the due date? Answer as YYYY-MM-DD.",
      "answer": "2026-04-06",
      "trace": "Start 2026-03-14, a Saturday\nSkipped 8 non-working days: 2026-03-15 Sunday weekend; 2026-03-21 Saturday weekend; 2026-03-22 Sunday weekend; 2026-03-28 Saturday weekend; 2026-03-29 Sunday weekend; 2026-04-03 holiday; and 2 more\nAdvanced 15 working days from 2026-03-14 to 2026-04-06",
      "label": "Business days",
      "completion": "<reasoning>\nStart 2026-03-14, a Saturday\nSkipped 6 non-working days: 2026-03-15 Sunday weekend; 2026-03-21 Saturday weekend; 2026-03-22 Sunday weekend; 2026-03-28 Saturday weekend; 2026-03-29 Sunday weekend; 2026-04-03 holiday\nAdvanced 15 working days from 2026-03-14 to 2026-04-06\n</reasoning>\n<answer>\n2026-04-06\n</answer>"
    },
    {
      "domain": "rate_allocation",
      "seed": 903017,
      "question": "Allocate 1000.00 across 4 lines with weights [3, 6, 3, 9]. Compute each share exactly, floor to cents, then give the leftover cents to the largest weight first (ties go to the earlier line). What amount does the largest weight receive?",
      "answer": "428.58",
      "trace": "Total to allocate 1000.00 across weights [3, 6, 3, 9], sum 21\nShare 1: 1000.00 x 3/21 = 142.86, floor 142.85\nShare 2: 1000.00 x 6/21 = 285.71, floor 285.71\nShare 3: 1000.00 x 3/21 = 142.86, floor 142.85\nShare 4: 1000.00 x 9/21 = 428.57, floor 428.57\nUnallocated after flooring = 0.02, 2 cents\nAssign remaining cents to the largest weight first: 142.85, 285.72, 142.85, 428.58\nThe largest weight is 9 at index 4, allocated 428.58",
      "label": "Weighted allocation",
      "completion": "<reasoning>\nTotal to allocate 1000.00 across weights [3, 6, 3, 9], sum 21\nShare 1: 1000.00 x 3/21 = 142.86, floor 142.85\nShare 2: 1000.00 x 6/21 = 285.71, floor 285.71\nShare 3: 1000.00 x 3/21 = 142.86, floor 142.85\nShare 4: 1000.00 x 9/21 = 428.57, floor 428.57\nUnallocated after flooring = 0.02, 2 cents\nAssign remaining cents to the largest weight first: 142.85, 285.72, 142.85, 428.58\nThe largest weight is 9 at index 4, allocated 428.58\n</reasoning>\n<answer>\n428.58\n</answer>"
    }
  ];

  const select = document.getElementById("row");
  const question = document.getElementById("question");
  const trace = document.getElementById("trace");
  const completion = document.getElementById("completion");
  const answer = document.getElementById("answer");
  const form = document.getElementById("scorer");
  const bar = document.getElementById("verdict-bar");
  const out = document.getElementById("verdict-out");
  const text = document.getElementById("verdict-text");

  for (const [index, row] of ROWS.entries()) {
    select.add(new Option(row.label, String(index)));
  }
  select.value = "1";

  function decimalValue(text) {
    const match = /^\$?\s*([+-]?)(?:([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.([0-9]+))?|\.([0-9]+))(?:\s+USD)?$/i.exec(text.trim());
    if (!match) return null;
    const integer = (match[2] || "").replace(/[,]/g, "").replace(/^0+/, "") || "0";
    const fraction = (match[3] || match[4] || "").replace(/0+$/, "");
    const sign = match[1] === "-" && (integer !== "0" || fraction) ? "-" : "";
    return sign + integer + (fraction ? "." + fraction : "");
  }

  function showResult(state, label, message) {
    bar.dataset.state = state;
    out.textContent = label;
    text.textContent = message;
  }

  function render() {
    const row = ROWS[Number(select.value)];
    question.textContent = row.question;
    trace.textContent = row.trace + "\n\nAnswer: " + row.answer;
    completion.textContent = row.completion;
    answer.value = "";
    showResult("hold", "Ready", "Enter a final value to check it.");
  }

  function score(event) {
    event.preventDefault();
    const row = ROWS[Number(select.value)];
    const submitted = answer.value.trim();
    if (!submitted) {
      showResult("hold", "Empty", "Enter a number or a date.");
      return;
    }
    const want = decimalValue(row.answer);
    const matches = want === null ? submitted === row.answer : decimalValue(submitted) === want;
    showResult(matches ? "commit" : "reject", matches ? "Match" : "Mismatch",
      `Submitted ${submitted}. Reference ${row.answer}.`);
  }

  select.addEventListener("change", render);
  form.addEventListener("submit", score);
  render();
})();
