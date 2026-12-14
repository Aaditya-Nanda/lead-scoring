"""Generate a realistic synthetic dataset of coaching-institute enquiries.

How it works (explained in detail in the README):
1. Sample each enquiry's attributes (course, source, location, ...) from
   distributions that look like a mid-sized Indian coaching institute.
   Some attributes depend on others (walk-ins are local and get answered
   instantly; demo attendance is more likely for walk-ins and referrals, ...).
2. Compute a hidden "intent" score (a log-odds) from those attributes using
   hand-chosen effects, e.g. referral +0.9, slow response -, attended demo +1.3.
3. Add random noise (things we never observe: family budget, motivation...).
4. Draw the outcome joined = 1 with probability sigmoid(intent).

Because step 4 is random, two identical-looking enquiries can have different
outcomes -- just like real life. That means no model can be 100% accurate.

Run:  python -m src.generate_data
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.schema import COURSES, LOCATIONS, SOURCES

SEED = 42
N_ROWS = 2000
N_NEW = 60  # unlabeled "new" enquiries for the demo screen

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# How common each value is (probabilities, same order as the lists in schema.py)
COURSE_P = [0.24, 0.22, 0.16, 0.14, 0.09, 0.07, 0.08]
SOURCE_P = [0.14, 0.12, 0.14, 0.13, 0.20, 0.10, 0.07, 0.10]
LOCATION_P = [0.35, 0.38, 0.18, 0.09]

# Hidden effects on the log-odds of joining (the "ground truth" a model must learn)
COURSE_EFFECT = {
    "JEE": 0.10, "NEET": 0.15, "Foundation (Class 8-10)": 0.25,
    "Board Exams (Class 11-12)": 0.20, "CA Foundation": -0.10,
    "UPSC": -0.45, "IELTS": -0.05,
}
SOURCE_EFFECT = {
    "Walk-in": 0.85, "Referral": 0.90, "Website Form": 0.05, "Google Ads": -0.15,
    "Instagram": -0.55, "Facebook": -0.45, "Education Fair": -0.25, "Phone Call": 0.30,
}
LOCATION_EFFECT = {
    "Local (<5 km)": 0.45, "Same city (5-20 km)": 0.10,
    "Outskirts (20-50 km)": -0.40, "Other city (>50 km)": -1.00,
}


def follow_up_effect(n: int) -> float:
    """Inverted U: a few follow-ups help, many follow-ups mean the lead is cold."""
    if n == 0:
        return -0.45
    if n <= 3:
        return 0.35
    if n <= 5:
        return 0.0
    return -0.70


def sample_response_time(source: str, rng: np.random.Generator) -> float:
    """Hours until the institute first replied to the enquiry."""
    if source == "Walk-in":
        return 0.0  # counsellor talks to them on the spot
    if source == "Phone Call":
        return round(float(rng.exponential(1.5)), 1)
    # Online sources: lognormal, median ~5 h, long tail up to several days
    hours = float(rng.lognormal(mean=1.6, sigma=1.1))
    return round(min(hours, 240.0), 1)


def generate(n: int, rng: np.random.Generator, with_outcome: bool = True) -> pd.DataFrame:
    rows = []
    start = np.datetime64("2026-01-05")
    for i in range(n):
        course = rng.choice(COURSES, p=COURSE_P)
        source = rng.choice(SOURCES, p=SOURCE_P)

        # Walk-ins are mostly local; online leads are spread out more.
        if source == "Walk-in":
            loc_p = [0.60, 0.33, 0.06, 0.01]
        elif source in ("Instagram", "Facebook", "Google Ads"):
            loc_p = [0.25, 0.37, 0.22, 0.16]
        else:
            loc_p = LOCATION_P
        location = rng.choice(LOCATIONS, p=loc_p)

        response_time = sample_response_time(source, rng)
        follow_ups = int(min(rng.poisson(2.2), 12))

        # Demo attendance is more likely for warm, nearby leads.
        demo_p = 0.18
        demo_p += 0.20 if source in ("Walk-in", "Referral") else 0.0
        demo_p += 0.10 if location == "Local (<5 km)" else 0.0
        demo_p -= 0.10 if location == "Other city (>50 km)" else 0.0
        attended_demo = bool(rng.random() < max(demo_p, 0.03))

        fee_p = 0.30 + (0.30 if attended_demo else 0.0)
        asked_about_fees = bool(rng.random() < fee_p)

        logit = (
            -1.95
            + COURSE_EFFECT[course]
            + SOURCE_EFFECT[source]
            + LOCATION_EFFECT[location]
            - 0.40 * np.log1p(response_time)  # slower reply -> lower intent
            + follow_up_effect(follow_ups)
            + (1.30 if attended_demo else 0.0)
            + (0.75 if asked_about_fees else 0.0)
            # interaction: an online lead from another city rarely converts
            + (-0.40 if source in ("Instagram", "Facebook") and location == "Other city (>50 km)" else 0.0)
            + rng.normal(0, 0.6)  # unobserved factors (budget, motivation...)
        )

        date = start + np.timedelta64(int(rng.integers(0, 330)), "D")
        row = {
            "enquiry_id": f"{'ENQ' if with_outcome else 'NEW'}-{i + 1:05d}",
            "enquiry_date": str(date),
            "course": course,
            "source": source,
            "response_time_hours": response_time,
            "num_follow_ups": follow_ups,
            "location": location,
            "attended_demo": attended_demo,
            "asked_about_fees": asked_about_fees,
        }
        if with_outcome:
            p_join = 1 / (1 + np.exp(-logit))
            row["joined"] = int(rng.random() < p_join)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(SEED)
    DATA_DIR.mkdir(exist_ok=True)

    df = generate(N_ROWS, rng, with_outcome=True)
    df.to_csv(DATA_DIR / "enquiries.csv", index=False)

    new = generate(N_NEW, rng, with_outcome=False)
    new.to_csv(DATA_DIR / "new_enquiries.csv", index=False)

    print(f"Wrote {len(df)} labeled enquiries -> data/enquiries.csv")
    print(f"Wrote {len(new)} unlabeled enquiries -> data/new_enquiries.csv")
    print(f"Join rate: {df['joined'].mean():.1%}")
    print("\nJoin rate by source:")
    print(df.groupby("source")["joined"].agg(["mean", "count"]).sort_values("mean", ascending=False).round(3))


if __name__ == "__main__":
    main()
