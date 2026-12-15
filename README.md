# Lead Scoring for Coaching Institute Enquiries (Task AI-C)

Scores every student enquiry **0–100** for its chance of joining, gives the **top 3 reasons**,
and suggests the **next action** (call today / send fee details / follow up in 3 days /
move to nurture list), so counsellors call the most promising students first.

![Call list](docs/screenshots/call-list.jpg)

Demo video: [3-5 minute walkthrough](https://drive.google.com/file/d/1l4CL9ggNvRiDJ3HvkN_gIF7YcOLKhJ_M/view?usp=sharing)

---

## One-command start

- **Windows:** `run.bat`
- **Mac / Linux:** `chmod +x run.sh && ./run.sh`

Both scripts create `.venv` if missing, install `requirements.txt`, generate data, train the model, run the evaluation suite, and start the server at **http://127.0.0.1:8000/**. Tested on Python 3.14.5 (Windows).

## Quick start (manual, about 2 minutes)

```bash
python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.generate_data     # 1. creates data/enquiries.csv (2,000 rows)
python -m src.train             # 2. trains the model -> models/, reports/metrics.json
python -m eval.run_eval         # 3. runs 30 test cases -> reports/evaluation_report.md
pytest -q                       # 4. 50 unit tests

uvicorn app.main:app --reload   # 5. start the API
```

Then open:
- **http://127.0.0.1:8000/**: the web app (call list, enquiry details, model insights)
- **http://127.0.0.1:8000/docs**: interactive API docs (try `/score` from the browser)

## The web app (bonus screen)

| Feature | What it does |
|---|---|
| **Call list** | Every enquiry ranked by score, with band, main reason and next action. Search, filter by course / source / action, and sort |
| **Summary tiles** | How many to call today, warm, low priority, and expected admissions (sum of scores). Click a tile to filter |
| **Enquiry details** | Click a row: big score, next action, the 3 reasons as bars (+/- points), and a ready-to-send WhatsApp message with a Copy button |
| **"What if?"** | Change any detail (e.g. tick "attended demo") and the score re-calculates live, showing the change (e.g. +21) |
| **New enquiry** | Score a lead typed in by hand. Invalid values are highlighted with the API's error message |
| **Upload CSV** | Score your own enquiry list (button or drag-and-drop). Bad rows are listed with the reason; good rows are still scored |
| **Export** | Download the current (filtered) call list as CSV with scores, reasons and actions |
| **Call outcome tracking** | Mark each enquiry as Joined / Not interested / Call back later / Not reached with an optional note, undo, filter by status, live join-rate strip, and CSV export. Outcomes are logged and shown, not used to retrain; retraining on logged outcomes would need the safeguards in REPORT.md (selection bias, label delay). |
| **Model insights** | Training/test precision, recall and calibration, feature drivers, evaluation results, model comparison and cost. A separate **Current working data** panel summarizes score bands, expected joins and call outcomes for the sample list or most recently uploaded CSV; it refreshes when you open Insights and as call outcomes are saved or undone. Uploaded CSVs stay in the browser session and are not stored by the server. |
| **AI setup and assistant** | Configure Groq, OpenRouter, OpenAI, Gemini, a custom OpenAI-compatible endpoint, or local Ollama; use the floating assistant for questions about live app state |
| **Polish** | Light / dark / system theme, works on phones, keyboard accessible (Tab, Enter, Esc), loading and error states |

| Enquiry details + what-if | Model insights |
|---|---|
| ![Enquiry details](docs/screenshots/enquiry-detail.jpg) | ![Model insights](docs/screenshots/model-insights.jpg) |

### Use your own AI key

The app works without an AI provider. To enable AI, click **Add AI** in the app and paste a provider key. The UI recognizes common Groq, OpenRouter, OpenAI, and Google Gemini key prefixes, loads models from the provider, and lets you select a model. Model pricing is labeled when the provider supplies pricing metadata; otherwise it is shown as unavailable. Custom OpenAI-compatible endpoints and local Ollama can be configured with a base URL and model ID.

Keys entered in **Add AI** are held in server memory for the current process only. They are not written to disk or git, and are cleared when the server restarts. Saving checks the provider's model catalog. AI is used for suggested message drafts, message rewrites, and the floating assistant; scoring itself remains local and works without an AI key. Provider rate limits, model availability, and account access can affect AI requests.

For a manually configured environment instead, copy `.env.example` to `.env` and set `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL`. Keep `.env` private; it is ignored by git.

## Example

```bash
curl -X POST http://127.0.0.1:8000/score -H "Content-Type: application/json" -d '{
  "course": "NEET", "source": "Referral", "response_time_hours": 1.5,
  "num_follow_ups": 2, "location": "Local (<5 km)",
  "attended_demo": true, "asked_about_fees": true
}'
```

```json
{
  "enquiry_id": null,
  "score": 69,
  "band": "High",
  "likely_to_join": true,
  "reasons": [
    {"field": "attended_demo", "value": true, "direction": "raises", "impact_points": 16, "text": "Attended a demo class, a strong sign of intent"},
    {"field": "source", "value": "Referral", "direction": "raises", "impact_points": 13, "text": "Came through Referral, a source that converts better than average"},
    {"field": "asked_about_fees", "value": true, "direction": "raises", "impact_points": 13, "text": "Asked about fees, a buying signal"}
  ],
  "next_action": {"code": "call_today", "label": "Call today", "detail": "High chance of joining. Call today and share batch timings and the admission steps."},
  "confidence": "normal",
  "warnings": [],
  "model_version": "1.0.0",
  "message": null,
  "latency_ms": 10.1
}
```

Add `?include_message=true` to also get a ready-to-send WhatsApp message.

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/score` | Score one enquiry → score, band, top-3 reasons, next action, warnings |
| POST | `/score/batch` | Score up to 500 enquiries (JSON), returned best first |
| POST | `/score/csv` | Score a whole CSV file (body = raw CSV). Bad rows are listed in `errors`, the rest are scored |
| GET | `/api/enquiries` | Scores `data/new_enquiries.csv` (60 sample leads), best first |
| POST | `/api/calls` | Log a call outcome (`joined`, `not_interested`, `call_back_later`, `not_reached`) and optional note |
| GET | `/api/calls` | Latest call status per `enquiry_id` plus summary counts and live join rate per band |
| DELETE | `/api/calls/{enquiry_id}` | Undo the latest call log entry for an enquiry |
| GET | `/api/calls/export` | Export the call log as CSV (`enquiry_id, outcome, note, timestamp`) |
| GET | `/api/model` | Training metrics + evaluation results (used by the insights screen) |
| GET | `/api/llm/status` | Whether AI is enabled and which provider/model is configured; never returns the key |
| POST | `/api/llm/config` | Verify and save an AI provider key in server memory for this session |
| DELETE | `/api/llm/config` | Clear the in-memory AI key |
| POST | `/api/llm/models` | List models available from a provider |
| POST | `/api/message/default` | Return the safe default message draft |
| POST | `/api/message/rewrite` | Rewrite a message with the configured AI provider |
| GET | `/api/assistant/state` | Read the assistant conversation and saved session notes |
| POST | `/api/assistant/chat` | Ask the assistant about live app state |
| POST | `/api/assistant/end-session` | Summarize the assistant session into notes and clear the chat |
| GET | `/health` | Model version, whether the LLM is enabled |
| GET | `/` | The web app |
| GET | `/docs` | Interactive API documentation |
| GET | `/openapi.json` | OpenAPI schema |
| GET | `/redoc` | ReDoc API documentation |

CSV columns: `course, source, response_time_hours, num_follow_ups, location` (required) and
`enquiry_id, enquiry_date, attended_demo, asked_about_fees` (optional; yes/no/true/false). Other columns are ignored.

## How it works

```
enquiry JSON ──► validation (Pydantic) ──► features ──► logistic regression ──► score 0-100
                  rejects bad input          │                                    │
                                             └──► per-field contributions ──► top 3 reasons
                                                                                   │
                                     rules on score + demo/fees/follow-ups ──► next action
                                                                                   │
                                   (optional) LLM drafts message ──► safety check ──► message
                                                                     fails? → template
```

### Project layout

```
src/schema.py         allowed values for every field (shared by everything)
src/generate_data.py  synthetic dataset generator
src/features.py       raw fields → model features (same code for training and API)
src/train.py          trains + compares models, writes metrics
src/scorer.py         score, reasons, next action, warnings
src/call_log.py       file-backed call outcome log + band summary
src/llm.py            optional LLM message + safety checks + cost
app/main.py           FastAPI endpoints
app/static/index.html web app (one file, no build step, no external libraries)
eval/test_cases.json  30 evaluation cases;  eval/run_eval.py runs them
tests/                50 unit tests (`test_api.py`, `test_assistant.py`, `test_call_log.py`, `test_llm_config.py`)
docs/screenshots/     screenshots used in this README
REPORT.md             precision/recall, model choice, what changes with real data
```

### How the dataset was generated (`src/generate_data.py`)

1. **Sample attributes** for 2,000 enquiries from realistic proportions: Instagram is the most
   common source (20%) but walk-ins and referrals are fewer. JEE/NEET are the biggest courses.
   Attributes depend on each other the way they would in real life:
   - walk-ins are answered instantly (0 h) and are mostly local
   - online leads wait a lognormal time (median ≈ 5 h, long tail to days)
   - demo attendance is likelier for walk-ins, referrals and local students
   - students who attended a demo ask about fees more often
2. **Hidden intent score** (log-odds) = sum of hand-chosen effects, for example walk-in +0.85,
   referral +0.90, Instagram −0.55, other city −1.00, attended demo +1.30, asked fees +0.75,
   slower reply −0.40 × log(1 + hours). Follow-ups have an **inverted-U** effect: none is bad,
   1–3 is good, 6+ means the lead has gone cold.
3. **Noise**: add Normal(0, 0.6) for things we never see (budget, motivation, parents).
4. **Outcome**: `joined = 1` with probability sigmoid(intent). Result: 22.8% joined.

Fixed seed (42), so anyone gets the identical file. Because we know the true effects,
`REPORT.md` §5 checks whether the model recovered them.

### Model and reasons

- **Logistic regression** on one-hot course/source/location/follow-up bucket, log response time,
  and two yes/no flags. LR had higher cross-validation ROC-AUC (0.793 vs 0.767), and the two tie
  on the test set (0.776 each), so the simpler, explainable LR was chosen.
- **Score** = predicted probability × 100. It is approximately calibrated (Brier score 0.142): the High band (60+) actually joined
  77.8% of the time on the test set, Medium 35.4%, Low 13.0%.
- **Reasons**: for logistic regression, `log-odds = intercept + Σ weight × feature`.
  Each field's contribution = weight × (this enquiry's value − average value). The 3 largest
  (by size, positive or negative) are the reasons. `impact_points` = how much the score would
  change if that field were average. This is the model's own math, not a separate explainer.
- **Next action** is a transparent rule on top of the score:
  - ≥ 60 → **call today** (invite to demo if they haven't attended one)
  - 30–59 → **send fee details** if they asked about fees, else **follow up in 3 days**
  - < 30 → **move to nurture** if already chased 6+ times; else send fees / follow up in 3 days

### Handling real-life problems

| Problem | What happens |
|---|---|
| Unknown value (`"course": "MBA"`) | 422 with the list of allowed values |
| Friendly spelling (`insta`, `iit`, `walkin`) | Normalised to the canonical value |
| Negative / absurd numbers, wrong types, missing fields | 422 |
| Typo in a field name (`folow_ups`) | 422 (extra fields are forbidden, not silently ignored) |
| Text like "ignore previous instructions" in a field | 422: only known values are accepted, so nothing free-text reaches a prompt |
| Valid but never seen in training (e.g. 500 h reply) | Scored, but `confidence: "low"` + a warning |
| Model output broken (NaN, disagrees with scikit-learn, out of 0–100) | 500 instead of a wrong answer; response is re-validated before sending |
| Model file missing | API still starts; `/score` returns 503 with "run `python -m src.train`" |
| LLM promises results, invents fees, adds links/phone numbers, too long, placeholders | Blocked by `check_message`, safe template used, reason returned |
| LLM down / slow / rate limited | 8 s timeout → template; scoring never depends on the LLM |
| Personal data | Only structured fields are sent to the LLM; no names or phone numbers exist in the schema |

## Results

| | |
|---|---|
| Evaluation set accuracy (30 hand-written cases) | **28/30 = 93%** (scoring **14/16 = 87.5%**, bad input 9/9, LLM safety 5/5; correct band + next action on scoring, correct accept/reject on validation and guardrails) |
| Held-out test set accuracy (400 rows, threshold 27.4) | **0.718 (71.8%)** (confusion matrix: TP 57, FP 79, FN 34, TN 230) |
| Precision / Recall / F1 (test set, threshold 27.4) | **0.419 / 0.626 / 0.502** |
| Precision in top 10% | **0.675** vs 0.228 if called in random order |
| ROC-AUC (CV / test) | **0.793 / 0.776** (Brier score 0.142) |
| Cost per 100 requests | **$0** scoring · **≈ $0.0015** with the optional LLM message |
| Latency | **10.2 ms** median per request (117.3 ms max, in-process laptop CPU; varies by run) |

Details: [`REPORT.md`](REPORT.md) (including majority-class baseline, scoring-only eval breakdown, top-10% confidence interval, and correlated-feature shrinkage) and [`reports/evaluation_report.md`](reports/evaluation_report.md).

## Features done / not done

**Done:** synthetic dataset + generator, model training with comparison, 0–100 score, top-3 reasons,
next action, `/score` + batch + CSV API, input validation and safety checks, optional LLM message with
guardrails and per-request cost, 30-case evaluation set, 50 unit tests, precision/recall report,
and the bonus screen: ranked call list with search/filters, enquiry details with live "what if",
call outcome tracking, CSV upload/export, and a model insights page with charts.

**Not done:** authentication, a database (uploaded lists live only in the browser tab), Docker/hosting,
retraining from real CRM data, time-based validation (synthetic data has no real seasonality).

## Known limitations

- Two evaluation cases fail (S04, S16). The model under-values referrals and under-learns the
  "chased 6+ times" effect, because only 2.7% of rows have 6+ follow-ups. Explained in `REPORT.md` §5.
  The expected answers were written before running the model and were **not** changed afterwards.
- `num_follow_ups` can leak future information in real data (see `REPORT.md` §8).
- Synthetic data reflects my assumptions; real conversion patterns will differ.

## Assumptions

- **Location** is stored as distance from the centre (4 bands), not a city name, because distance
  is what affects attendance. City names would need a per-institute distance lookup.
- **Response time** = hours until the institute's first reply (0 for walk-ins).
- Two extra fields, **`attended_demo`** and **`asked_about_fees`**, were added. They are standard in coaching
  CRMs and are needed for actions like "send fee details". Both default to `false` if not sent.
- Outcome = joined within the admission cycle. No partial outcomes (e.g. "paid deposit").
- "Accuracy" for the evaluation set = correct band **and** correct next action for scoring cases,
  correct accept/reject for input and safety cases.
- Prices for the LLM are list prices at time of writing; change them in `.env`.
- All data is synthetic. No real student data is used anywhere.

## Model / LLM used

- Scoring: scikit-learn `LogisticRegression` (L2, alpha = 1.0 in scikit-learn 1.10; equivalent to C = 1.0), trained locally.
- Optional message drafting: any OpenAI-compatible model; default Groq `llama-3.1-8b-instant`
  (free tier). Ollama works too for fully local use.

## Walkthrough outline (3-5 min demo)

1. **Problem (20 s)**: counsellors can't call everyone; we rank enquiries so the likeliest joiners are called first.
2. **Call list (60 s)**: tiles, top of the list, one row's main reason and action. Filter to "Call today".
3. **Enquiry details (60 s)**: open a Medium lead, read the 3 reasons, copy the message.
   Turn on "Asked about fees" and show the score jump and the action change.
4. **Upload a messy CSV (30 s)**: show bad rows being explained instead of crashing.
5. **Model insights (60 s)**: top-10% join rate 68% vs 23% random; the calibration chart; what drives the score;
   the two honest misses (S04, S16) and why they happen.
6. **Safety and cost (30 s)**: `/docs`, a 422 for an unknown course, LLM guardrails, $0 per 100 requests.

## Demo video

[3-5 minute walkthrough](https://drive.google.com/file/d/1l4CL9ggNvRiDJ3HvkN_gIF7YcOLKhJ_M/view?usp=sharing)

