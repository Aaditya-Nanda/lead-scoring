"""Shared definitions: the allowed values for every field.

The data generator, the model and the API all import from here, so a value
that is valid in one place is valid everywhere.
"""

COURSES = [
    "JEE",
    "NEET",
    "Foundation (Class 8-10)",
    "Board Exams (Class 11-12)",
    "CA Foundation",
    "UPSC",
    "IELTS",
]

SOURCES = [
    "Walk-in",
    "Referral",
    "Website Form",
    "Google Ads",
    "Instagram",
    "Facebook",
    "Education Fair",
    "Phone Call",
]

# Location is stored as distance from the institute, because for a coaching
# centre "how far away does the student live" matters more than the city name.
LOCATIONS = [
    "Local (<5 km)",
    "Same city (5-20 km)",
    "Outskirts (20-50 km)",
    "Other city (>50 km)",
]

# Friendly spellings people type into a form -> the canonical value.
ALIASES = {
    "course": {
        "jee": "JEE", "iit": "JEE", "iit-jee": "JEE",
        "neet": "NEET", "medical": "NEET",
        "foundation": "Foundation (Class 8-10)",
        "boards": "Board Exams (Class 11-12)", "board": "Board Exams (Class 11-12)",
        "ca": "CA Foundation", "ca foundation": "CA Foundation",
        "upsc": "UPSC", "ias": "UPSC",
        "ielts": "IELTS",
    },
    "source": {
        "walk-in": "Walk-in", "walkin": "Walk-in", "walk in": "Walk-in",
        "referral": "Referral", "reference": "Referral",
        "website": "Website Form", "website form": "Website Form",
        "google": "Google Ads", "google ads": "Google Ads",
        "instagram": "Instagram", "insta": "Instagram", "ig": "Instagram",
        "facebook": "Facebook", "fb": "Facebook",
        "education fair": "Education Fair", "fair": "Education Fair",
        "phone": "Phone Call", "phone call": "Phone Call", "call": "Phone Call",
    },
    "location": {
        "local": "Local (<5 km)",
        "same city": "Same city (5-20 km)",
        "outskirts": "Outskirts (20-50 km)",
        "other city": "Other city (>50 km)", "outstation": "Other city (>50 km)",
    },
}

# Hard limits for input validation. Anything outside these is rejected by the API.
MAX_RESPONSE_TIME_HOURS = 720  # 30 days
MAX_FOLLOW_UPS = 30
