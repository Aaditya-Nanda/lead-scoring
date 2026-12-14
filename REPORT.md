# Model Report: Lead Scoring for Coaching Institute Enquiries

Numbers come from `reports/metrics.json` (written by `python -m src.train`) and
`reports/evaluation_report.md` (written by `python -m eval.run_eval`).

## 1. The problem in one line

Counsellors cannot call every enquiry today. Rank enquiries so the ones most likely
to join are called first, and say *why* and *what to do next*.

## 2. Data

2,000 synthetic enquiries (`data/enquiries.csv`), 22.8% joined. See README → "How the dataset was generated".
Split: 1,600 train / 400 test, stratified by outcome, fixed seed (42).

## 3. Models compared (5-fold cross-validation on the 1,600 training rows)

| Model | CV ROC-AUC | Why consider it |
|---|---|---|
| **Logistic Regression (chosen)** | **0.793** | Simple and fast; every reason is exact math, not an approximation |
| Gradient Boosting (HistGradientBoosting) | 0.767 | Learns interactions automatically |

Logistic Regression had higher cross-validation ROC-AUC (0.793 vs 0.767), and the two tie
on the test set (0.776 each), so the simpler, explainable LR was chosen.
With only 2,000 rows a flexible model has little extra signal to find and overfits more easily.

## 4. Precision and recall (held-out test set, 400 enquiries)

A lead counts as "likely to join" when its score is **≥ 27.4**. This threshold maximised F1 on
cross-validated training predictions. The test set was never used to pick anything.

| Metric | Value |
|---|---|
| **Precision** | **0.419**: of the leads flagged, 41.9% joined (vs 22.8% if you call at random) |
| **Recall** | **0.626**: we flag 62.6% of everyone who eventually joined |
| F1 | 0.502 |
| **Held-out test set accuracy** (threshold = 27.4) | **0.718 (71.8%)**: share of binary join/no-join predictions that are right |
| ROC-AUC | 0.776 |
| Brier score | 0.142 |
| Precision in the top 10% of scores | **0.675**, about **3× better** than random order (0.228) |
| Precision in the top 20% of scores | 0.550 |

Confusion matrix (at threshold 27.4): TP 57 · FP 79 · FN 34 · TN 230.

**Is the score meaningful?** Actual join rate by band on the test set:

| Band | Score | Enquiries | Actual join rate |
|---|---|---|---|
| High | 60–100 | 27 | 77.8% |
| Medium | 30–59 | 96 | 35.4% |
| Low | 0–29 | 277 | 13.0% |

A score of 70 means roughly a 70% chance, though the 30–41 score decile predicted 34.7% vs
actual 25.0% (`n = 40`, within sampling noise), so the model is **approximately calibrated**
(Brier score 0.142).

**Majority-class baseline and why accuracy alone is misleading.** On the 400-row test split,
91/400 = 22.8% (0.2275) joined, so a trivial "predict nobody joins" baseline gets
`1 - 0.2275 = 0.773` (**77.3%**) accuracy. Our model's held-out accuracy at threshold 27.4
(**71.8%**) is below that majority-class baseline because the F1-maximising threshold trades
some false positives for 62.6% recall. That is why precision, recall, ROC-AUC (0.776), Brier
score (**0.142** vs baseline Brier `p*(1-p) = 0.176`), and top-10% lift (**0.675** vs 0.228)
are the main evaluation metrics.

**Small-sample caveat.** The top-10% slice contains 40 test rows and the High band contains 27
test rows, so those empirical join rates carry sampling uncertainty. For top-10% precision
(27/40 = 0.675), the approximate 95% confidence interval is `0.675 ± 0.145` (**[0.530, 0.820]**).

**Choosing the threshold is a business decision.** Calling a lead that won't join costs a few
minutes; missing a lead that would have joined costs a whole fee. So we prefer **higher recall**.
The institute can move the threshold: lower it to catch more joiners (more calls), or raise it
for fewer, better calls.

**Exact math behind the top-3 reasons (`src/scorer.py`):**
For logistic regression, the log-odds are `logit = intercept + Σ coef[j] * row[j]`, and the
0–100 score is `round(sigmoid(logit) * 100)`. Each transformed feature column's log-odds
contribution relative to the training-set average is `coef[j] * (row[j] - means[j])`.
Columns belonging to the same raw input field (for example, all one-hot columns for `course`
or `source`) are summed into a single field contribution `c`. The top 3 fields by `|c|` are
selected, and each reason's `impact_points` is computed directly in score space as
`round((sigmoid(logit) - sigmoid(logit - c)) * 100)` — the exact change in the 0–100 score
if that field were set to the training-set average.

## 5. Did the model learn the truth? (only possible because the data is synthetic)

We know the real effects used to generate the data, so we can check the model against them.
Differences between two values of the same field (in log-odds):

| Comparison | True effect | Model learned | Verdict |
|---|---|---|---|
| Walk-in vs Instagram | +1.40 | +1.63 | ✅ close |
| Attended demo vs not | +1.30 | +0.94 | ✅ right direction, shrunk |
| Asked fees vs not | +0.75 | +0.90 | ✅ close |
| Local vs Other city | +1.45 | +1.33 | ✅ close |
| Referral vs Walk-in | +0.05 | −0.58 | ❌ referrals under-valued |
| 6+ follow-ups vs 1 follow-up | −1.05 | −0.40 | ❌ "chased too often" under-learned |
| Local vs Same city | +0.35 | −0.05 | ❌ can't tell them apart |

The ❌ rows are exactly the two misses in the evaluation set (S04: referral + demo scored
Medium instead of High; S16: walk-in chased 8 times scored Medium instead of Low).
Causes: only 2.65% (53/2,000) of rows have 6+ follow-ups, and the random noise in 1,600 training rows
is large enough to blur effects smaller than about 0.4. **More data fixes this. More model complexity does not.**

**Why referrals are under-valued.** In the synthetic generator (matching real coaching centres),
referral leads attend demos more often than average, so `source=Referral` and `attended_demo=True`
are positively correlated. With L2 regularisation (`alpha = 1.0`) on 1,600 training rows, the
model shrinks and shares credit across correlated features, shifting some of Referral's true
log-odds effect onto `attended_demo` and leaving `S04` just under the 60-point High threshold.

## 6. Evaluation set (30 hand-written cases)

**Hand-written evaluation set accuracy: 28/30 = 93%** (scoring **14/16 = 87.5%**, bad-input handling 9/9, LLM safety checks 5/5).
Because the 9 schema-robustness and 5 LLM-guardrail cases are deterministic unit/validation checks
that are easier by design, the **14/16 = 87.5%** scoring-only pass rate is the stricter measure of
ranking/action accuracy. Unlike the held-out test set accuracy above (0.718 on 400 rows at threshold 27.4),
this metric checks whether each scoring case gets the right priority band **and** next action, and
whether each validation or LLM guardrail case is correctly accepted or rejected.
Full table: `reports/evaluation_report.md`.

## 7. Cost

- Scoring: **$0 per 100 requests**. It runs locally, median **10.1 ms** (max 112.5 ms) per request in-process (varies by run).
- Optional LLM message (Groq `llama-3.1-8b-instant`): **≈ $0.0015 per 100 requests**
  (about 191 input + 70 output tokens each at $0.05/M input and $0.08/M output). Each response reports its exact `cost_usd`.

## 8. What would change with real data

1. **Messier inputs.** Real CRMs have missing response times, free-text sources ("insta dm",
   "friend"), duplicate enquiries and typos. We'd need imputation, a source-mapping table, and
   de-duplication by phone number before training.
2. **Leakage risk.** `num_follow_ups` keeps growing *after* the enquiry. A student who joined
   might have had fewer follow-ups simply because they joined early. In production, features
   must be taken as they were **at the moment of scoring** (snapshot features), or the model
   learns from the future.
3. **Outcome delay.** "Not joined" may just mean "not joined *yet*". Only label enquiries
   older than e.g. 45 days, otherwise the newest leads all look like failures.
4. **Unknown real effects.** Here we know the truth. With real data we'd validate on a
   **time-based split** (train on Jan–Aug, test on Sep–Nov) to mimic real use and catch seasonality
   (admissions peak after board results).
5. **Feedback loop.** Once counsellors call high scores first, low-score leads get less attention
   and join less. That "confirms" the model. Keep a small random slice (e.g. 5%) called in
   normal order to measure the true effect.
6. **Per-institute differences.** Instagram might work great for one centre and badly for another.
   Retrain per institute (or add `institute_id`) once each has a few hundred outcomes.
7. **Monitoring.** Track weekly: join rate per score band, share of inputs out of training range,
   and the source mix. Retrain monthly or when the High-band join rate drifts.
8. **Richer features** would help a lot: the student's class/marks, how they replied (WhatsApp
   read receipts, call duration), parent involvement, fee-instalment interest, and counsellor ID.
9. **Fairness and privacy.** Location can act as a proxy for income. Reasons should be reviewed
   so we never tell a counsellor to ignore a student *because of where they live*. Real
   phone numbers and names must never go to an external LLM.
