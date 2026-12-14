"""Score one enquiry: 0-100 score, top-3 reasons, next action, warnings.

How the reasons are computed
----------------------------
The model is a logistic regression, so its raw output is a sum:

    log-odds = intercept + w1*x1 + w2*x2 + ...

For one enquiry we compare every feature with the AVERAGE enquiry in the
training data:  contribution_i = w_i * (x_i - average_x_i).
Adding those up gives exactly how far this enquiry is from an average one.
The three fields with the biggest contributions (positive or negative) are
the top-3 reasons. No guessing, no extra library -- it is the model's own math.

To make each reason readable we also convert it to "score points":
how much the score would drop/rise if that field were average instead.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import FEATURE_TO_FIELD, build_features

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT / "models" / "lead_scorer.joblib"

# (name, lowest score included, first score NOT included)
BANDS = [("High", 60, 101), ("Medium", 30, 60), ("Low", 0, 30)]

ACTIONS = {
    "call_today": "Call today",
    "send_fee_details": "Send fee details",
    "follow_up_in_3_days": "Follow up in 3 days",
    "move_to_nurture": "Move to low-priority nurture list",
}


class ScoringError(RuntimeError):
    """Raised when the model produces something we refuse to return."""


def _sigmoid(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-z)))


def band_for(score: int) -> str:
    for name, lo, hi in BANDS:
        if lo <= score < hi:
            return name
    raise ScoringError(f"score {score} outside 0-100")


def _reason_text(field: str, enquiry: dict, positive: bool) -> str:
    v = enquiry[field]
    if field == "source":
        return (f"Came through {v}, a source that converts better than average"
                if positive else f"Came through {v}, a source that converts worse than average")
    if field == "course":
        return (f"{v} enquiries join more often than average"
                if positive else f"{v} enquiries join less often than average")
    if field == "location":
        return (f"Lives close to the centre: {v}"
                if positive else f"Lives far from the centre: {v}")
    if field == "response_time_hours":
        return (f"We replied quickly ({v:g} h), while interest is still high"
                if positive else f"We replied slowly ({v:g} h); interest fades the longer a student waits")
    if field == "num_follow_ups":
        if v == 0:
            return "No follow-up done yet"
        if positive:
            return f"{v} follow-up(s) so far, showing healthy engagement"
        return f"{v} follow-ups without a decision, usually a sign of low interest"
    if field == "attended_demo":
        return ("Attended a demo class, a strong sign of intent"
                if v else "Has not attended a demo class yet")
    if field == "asked_about_fees":
        return ("Asked about fees, a buying signal"
                if v else "Has not asked about fees yet")
    return f"{field} = {v}"


def next_action(score: int, enquiry: dict) -> dict:
    demo = enquiry["attended_demo"]
    fees = enquiry["asked_about_fees"]
    if score >= 60:
        detail = ("High chance of joining. Call today and share batch timings and the admission steps."
                  if demo else "High chance of joining. Call today and invite them to a free demo class.")
        code = "call_today"
    elif score >= 30:
        if fees:
            code = "send_fee_details"
            detail = "Send the fee structure and instalment options today, then call to answer questions."
        else:
            code = "follow_up_in_3_days"
            detail = ("Follow up in 3 days to answer questions from the demo and suggest a suitable batch."
                      if demo else "Share course details now and follow up in 3 days with a demo-class invite.")
    else:
        if enquiry["num_follow_ups"] >= 6:
            code = "move_to_nurture"
            detail = "Low chance after many follow-ups. Stop calling and add them to the monthly newsletter."
        elif fees:
            code = "send_fee_details"
            detail = "Low priority. Send fee details by message; no call needed unless they reply."
        else:
            code = "follow_up_in_3_days"
            detail = "Low priority. Send a short message and follow up in 3 days if they reply."
    return {"code": code, "label": ACTIONS[code], "detail": detail}


class LeadScorer:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        b = joblib.load(model_path)
        self.model_version: str = b["model_version"]
        self.trained_at: str = b["trained_at"]
        self.pipeline = b["pipeline"]
        self.prep = self.pipeline.named_steps["prep"]
        self.coef = np.asarray(b["coef"])
        self.intercept = float(b["intercept"])
        self.means = np.asarray(b["column_means"])
        self.groups = list(b["column_groups"])
        self.threshold = float(b["threshold"])
        self.train_ranges = b["train_ranges"]

    def _warnings(self, e: dict) -> list[str]:
        w = []
        lo, hi = self.train_ranges["response_time_hours"]
        if e["response_time_hours"] > hi:
            w.append(f"response_time_hours={e['response_time_hours']:g} is above anything seen in training "
                     f"(max {hi:g}); the score is an extrapolation.")
        lo, hi = self.train_ranges["num_follow_ups"]
        if e["num_follow_ups"] > hi:
            w.append(f"num_follow_ups={e['num_follow_ups']} is above anything seen in training "
                     f"(max {hi}); the score is an extrapolation.")
        return w

    def score(self, enquiry: dict) -> dict:
        X = build_features(pd.DataFrame([enquiry]))
        row = self.prep.transform(X)
        row = np.asarray(row.toarray() if hasattr(row, "toarray") else row)[0]

        logit = self.intercept + float(self.coef @ row)
        proba = _sigmoid(logit)
        # Safety check: our hand computation must agree with scikit-learn.
        sk_proba = float(self.pipeline.predict_proba(X)[0, 1])
        if not np.isfinite(proba) or abs(proba - sk_proba) > 1e-6:
            raise ScoringError("model output failed the consistency check")

        score = int(round(min(max(proba, 0.0), 1.0) * 100))

        # Contribution of each raw field vs the average enquiry
        per_col = self.coef * (row - self.means)
        contrib: dict[str, float] = {}
        for g, c in zip(self.groups, per_col):
            field = FEATURE_TO_FIELD[g]
            contrib[field] = contrib.get(field, 0.0) + float(c)

        top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:3]
        reasons = []
        for field, c in top:
            points = round((proba - _sigmoid(logit - c)) * 100)
            reasons.append(
                {
                    "field": field,
                    "value": enquiry[field],
                    "direction": "raises" if c > 0 else "lowers",
                    "impact_points": int(points),
                    "text": _reason_text(field, enquiry, c > 0),
                }
            )

        warnings = self._warnings(enquiry)
        return {
            "score": score,
            "band": band_for(score),
            "likely_to_join": proba >= self.threshold,
            "reasons": reasons,
            "next_action": next_action(score, enquiry),
            "confidence": "low" if warnings else "normal",
            "warnings": warnings,
            "model_version": self.model_version,
        }
