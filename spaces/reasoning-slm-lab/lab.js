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
    "label": "Tiered pricing",
    "question": "A quote has 3 lines: 40 x PROD-SUPPORT at a list price of 185 and a price multiplier of 1; 12 x PROD-SEATS at a list price of 24 and a price multiplier of 1; 400 x PROD-SANDBOX at a list price of 49.5 and a price multiplier of 0.92. A 22% discount applies to the subtotal, and 20% tax applies to the discounted amount. Round the adjusted unit prices to four decimals. Round line totals, the discount and the tax to cents. Use half-up rounding throughout. What is the final total?",
    "answer": "24246.14",
    "trace": "Line 1: 40 x 185 = 7400.00\nLine 2: 12 x 24 = 288.00\nLine 3: 400 x 49.5 x 0.92 tier = 400 x 45.54 = 18216.00\nSubtotal = 25904.00\nDiscount 22% of 25904.00 = 5698.88\nNet after discount = 25904.00 - 5698.88 = 20205.12\nTax 20% of 20205.12 = 4041.02\nTotal = 20205.12 + 4041.02 = 24246.14",
    "outputs": {
      "base": "<reasoning>\nFirst, calculate the subtotal for each product type.\n1. PROD-SUPPORT: Quantity = 40, List Price = 185, Multiplier = 1.\n   Cost per unit = $185 \\times 1 = 185$\n   Total cost for PROD-SUPPORT = $40 \\times 185 = 7400$\n\n2. PROD-SEATS: Quantity = 12, List Price = 24, Multiplier = 1.\n   Cost per unit = $24 \\times 1 = 24$\n   Total cost for PROD-SEATS = $12 \\times 24 = 288$\n\n3. PROD-SANDBOX: Quantity = 400, List Price = 49.5, Multiplier = 0.92.\n   Cost per unit = $49.5 \\times 0.92 = 45.54$\n   Total cost for PROD-SANDBOX = $400 \\times 45.54 = 18216$\n\nCalculate the subtotal before discount:\nSubtotal (PROD-SUPPORT) = 7400\nSubtotal (PROD-SEATS) = 288\nSubtotal (PROD-SANDBOX) = 18216\nInitial Subtotal = $7400 + 288 + 18216 = 25904$\n\nCalculate the discount (22%):\nDiscount amount = $25904 \\times 0.22$\nDiscount amount = $25904 \\times 0.22 = 5",
      "candidate": "<reasoning>\nLine 1: 40 x 185 = 7400.00\nLine 2: 12 x 24 = 288.00\nLine 3: 400 x 49.5 x 0.92 tier = 400 x 45.54 = 18216.00\nSubtotal = 25904.00\nDiscount 22% of 25904.00 = 5698.88\nNet after discount = 25904.00 - 5698.88 = 20205.12\nTax 20% of 20205.12 = 4041.02\nTotal = 20205.12 + 4041.02 = 24246.14\n</reasoning>\n<answer>\n24246.14\n</answer>"
    }
  },
  {
    "label": "Unit conversion",
    "question": "Convert 12 mi as follows: mi to ft at 5280. Keep four decimals on each conversion. Then price the result at 1.4 per ft and add a fixed fee of 250. Round money to two decimals. Use half-up rounding throughout. What is the total cost?",
    "answer": "88954.00",
    "trace": "Start with 12 mi\n12 mi x 5280 = 63360 ft\n63360 ft x 1.4 per ft = 88704.00\nAdd the fixed fee 250.00: 88704.00 + 250.00 = 88954.00",
    "outputs": {
      "base": "<reasoning>\nThe user wants to perform a multi-step calculation:\n1. Convert 12 miles to feet, using the conversion factor 1 mi = 5280 ft.\n2. Calculate the cost of the distance at a rate of 1.4 per foot.\n3. Add a fixed fee of 250.\n4. Round the monetary result to two decimal places using half-up rounding.\n\nStep 1: Convert miles to feet.\nDistance in miles = 12 mi\nConversion factor = 5280 ft/mi\nDistance in feet = $12 \\times 5280$\n$12 \\times 5280 = 63360$ ft.\nThe requirement is to keep four decimals on each conversion. Since 63360 is an exact integer, we write it as 63360.0000.\n\nStep 2: Calculate the cost of the distance.\nCost per foot = 1.4\nTotal cost of distance = $63360 \\times 1.4$\n$63360 \\times 1.4 = 63360 \\times (1 + 0.4) = 63360 + (63360 \\times 0.4)$\n$63360 \\times 0.4 = 25344$\n$63360 + 25344 = 88704$\nCost of distance = 88704.00\n\nStep 3: Add the fixed fee.\nFixed fee = 250\nTotal cost before rounding = $88704 + 250$",
      "candidate": "<reasoning>\nStart with 12 mi\n12 mi x 5280 = 63360 ft\n63360 ft x 1.4 per ft = 88704.00\nAdd the fixed fee 250.00: 88704.00 + 250.00 = 88954.00\n</reasoning>\n<answer>\n88954.00\n</answer>"
    }
  },
  {
    "label": "Business days",
    "question": "A review is due 12 working days after 2026-05-07. Weekends do not count, and neither do these holidays in 2026: 2026-01-01, 2026-01-26, 2026-03-04, 2026-04-03, 2026-05-01, 2026-08-15, 2026-10-02, 2026-11-12, 2026-12-25. What is the due date? Answer as YYYY-MM-DD.",
    "answer": "2026-05-25",
    "trace": "Start 2026-05-07, a Thursday\n2026-05-08 to 2026-05-10: 1 workdays, 2 weekend days, 0 weekday holidays. Counted 1 of 12 workdays.\n2026-05-11 to 2026-05-17: 5 workdays, 2 weekend days, 0 weekday holidays. Counted 6 of 12 workdays.\n2026-05-18 to 2026-05-24: 5 workdays, 2 weekend days, 0 weekday holidays. Counted 11 of 12 workdays.\n2026-05-25 to 2026-05-25: 1 workdays, 0 weekend days, 0 weekday holidays. Counted 12 of 12 workdays.\nAdvanced 12 working days from 2026-05-07 to 2026-05-25",
    "outputs": {
      "base": "<reasoning>\nThe start date is 2026-05-07.\nWe need to find the date that is 12 working days after this date.\nWorking days are Monday to Friday.\nHolidays in 2026 are: 2026-01-01, 2026-01-26, 2026-03-04, 2026-04-03, 2026-05-01, 2026-08-15, 2026-10-02, 2026-11-12, 2026-12-25.\n\nStart Date: 2026-05-07 (A Monday)\n\nWe count 12 working days starting from the day after 2026-05-07.\n\nDay 1: 2026-05-08 (Tuesday)\nDay 2: 2026-05-09 (Wednesday)\nDay 3: 2026-05-10 (Thursday)\nDay 4: 2026-05-11 (Friday)\nDay 5: 2026-05-12 (Saturday - Weekend, skip)\nDay 6: 2026-05-13 (Sunday - Weekend, skip)\nDay 7: 2026-05-14 (Monday)\nDay 8: 2026-05-15 (Tuesday)\nDay 9: 2026-05",
      "candidate": "<reasoning>\nStart 2026-05-07, a Saturday\n2026-05-08 to 2026-05-10: 3 workdays, 0 weekend days, 0 weekday holidays. Counted 3 of 12 workdays.\n2026-05-11 to 2026-05-17: 5 workdays, 2 weekend days, 0 weekday holidays. Counted 8 of 12 workdays.\n2026-05-18 to 2026-05-21: 4 workdays, 0 weekend days, 0 weekday holidays. Counted 12 of 12 workdays.\nAdvanced 12 working days from 2026-05-07 to 2026-05-21\n</reasoning>\n<answer>\n2026-05-21\n</answer>"
    }
  },
  {
    "label": "Weighted allocation",
    "question": "Allocate 1250.00 across 4 lines with weights [5, 9, 9, 7]. Compute each share exactly and floor to cents. Distribute leftover cents one per line in descending weight order, breaking ties by earlier line. What amount does the first line with the largest weight receive?",
    "answer": "375.01",
    "trace": "Total to allocate 1250.00 across weights [5, 9, 9, 7], sum 30\nShare 1: 625000/30 cents, floor to 20833 cents = 208.33.\nShare 2: 1125000/30 cents, floor to 37500 cents = 375.00.\nShare 3: 1125000/30 cents, floor to 37500 cents = 375.00.\nShare 4: 875000/30 cents, floor to 29166 cents = 291.66.\nUnallocated after flooring = 0.01, 1 cents\nAssign remaining cents to the largest weight first: 208.33, 375.01, 375.00, 291.66\nThe largest weight is 9 at index 2, allocated 375.01",
    "outputs": {
      "base": "<reasoning>\nThe total amount to allocate is $1250.00$.\nThe weights are $w_1 = 5$, $w_2 = 9$, $w_3 = 9$, $w_4 = 7$.\nThe sum of the weights is $W = 5 + 9 + 9 + 7 = 30$.\n\nStep 1: Calculate the share for each line based on the proportion of the total weight.\nThe share for line $i$ is $S_i = \\frac{w_i}{W} \\times \\text{Total Amount}$.\n\nLine 1 (weight 5):\n$S_1 = \\frac{5}{30} \\times 1250 = \\frac{1}{6} \\times 1250 = \\frac{1250}{6} = 208.3333...$\n\nLine 2 (weight 9):\n$S_2 = \\frac{9}{30} \\times 1250 = \\frac{3}{10} \\times 1250 = 0.3 \\times 1250 = 375.00$\n\nLine 3 (weight 9):\n$S_3 = \\frac{9}{30} \\times 1250 = 375.00$\n\nLine 4 (weight 7):\n$S_4 = \\frac{7}{30} \\times 1250 = \\frac{7}{30} \\times 1250 = \\frac{8750}{30} = \\frac{875}{3} = 291.666",
      "candidate": "<reasoning>\nTotal to allocate 1250.00 across weights [5, 9, 9, 7], sum 30\nShare 1: 625000/30 cents, floor to 20833 cents = 208.33.\nShare 2: 1125000/30 cents, floor to 37500 cents = 375.00.\nShare 3: 1125000/30 cents, floor to 37500 cents = 375.00.\nShare 4: 875000/30 cents, floor to 29166 cents = 291.66.\nUnallocated after flooring = 0.01, 1 cents\nAssign remaining cents to the largest weight first: 208.33, 375.01, 375.00, 291.66\nThe largest weight is 9 at index 2, allocated 375.01\n</reasoning>\n<answer>\n375.01\n</answer>"
    }
  }
];

  const select = document.getElementById("row");
  const question = document.getElementById("question");
  const trace = document.getElementById("trace");
  const completion = document.getElementById("completion");
  const modelSelect = document.getElementById("model-output");
  const answer = document.getElementById("answer");
  const form = document.getElementById("scorer");
  const bar = document.getElementById("verdict-bar");
  const out = document.getElementById("verdict-out");
  const text = document.getElementById("verdict-text");

  for (const [index, row] of ROWS.entries()) {
    select.add(new Option(row.label, String(index)));
  }
  select.value = "0";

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
    renderCompletion();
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

  function renderCompletion() {
    completion.textContent = ROWS[Number(select.value)].outputs[modelSelect.value];
  }

  select.addEventListener("change", render);
  modelSelect.addEventListener("change", renderCompletion);
  form.addEventListener("submit", score);
  render();
})();
