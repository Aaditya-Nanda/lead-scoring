"""OPTIONAL: draft a short WhatsApp message for the counsellor using an LLM.

The score and reasons NEVER depend on the LLM -- they come from the ML model.
The LLM only writes a friendly message to send, and only if LLM_API_KEY is set.

Safety ("wrong or unsafe output is caught"):
- Only structured fields are sent to the LLM (no names, phone numbers, emails).
- Every LLM reply is checked: length, no promises of results/ranks/discounts,
  no links, no phone numbers or emails, no made-up fee amounts.
- If the call fails, times out, or the reply fails a check, we fall back to a
  safe template message. The API response says which one was used and why.

Cost: tokens are read from the provider's "usage" field and multiplied by
the prices in .env, so every response carries its own cost.

Works with any OpenAI-compatible API (Groq, OpenRouter, Gemini's OpenAI
endpoint, or a local Ollama server).
"""

import json
import os
import re

import httpx
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You write short WhatsApp messages that a counsellor at a coaching institute sends to a student who made an enquiry.
Rules:
- 25 to 60 words, polite, simple English. Start with "Hi".
- Use only the facts given. Do NOT invent fees, dates, batch timings, discounts or numbers.
- Never promise results, ranks, selections, marks or job outcomes.
- No links, phone numbers or email addresses.
- Match the requested next action (e.g. invite to a demo, offer to share fee details, gentle follow-up).
Reply with the message text only."""

BANNED_PATTERNS = [
    r"guarant", r"\bassur", r"100\s*%", r"\bsure[- ]shot\b", r"\btop rank", r"\brank\s*\d",
    r"\bselection\b", r"\bdiscount", r"\b\d+\s*% off\b", r"\bfree laptop", r"\brefund",
]
URL_RE = re.compile(r"https?://|www\.|\.com\b|\.in\b", re.I)
PHONE_RE = re.compile(r"\+?\d[\d\s-]{8,}\d")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
MONEY_RE = re.compile(r"(₹|rs\.?|inr)\s*\d", re.I)

TEMPLATES = {
    "call_today": "Hi! Thanks for your interest in our {course} programme. Our counsellor will call you today to answer your questions and help you with the next steps.",
    "send_fee_details": "Hi! Thanks for asking about our {course} programme. We are sharing the fee structure and instalment options with you. Feel free to reply here with any questions.",
    "follow_up_in_3_days": "Hi! Thanks for your enquiry about our {course} programme. Would you like to attend a free demo class this week? Just reply here and we will book a slot for you.",
    "move_to_nurture": "Hi! Thanks for your interest in our {course} programme. We will keep you posted about new batches. Reply any time if you have questions.",
}


def llm_enabled() -> bool:
    return bool(os.getenv("LLM_API_KEY"))


def _price(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def check_message(text: str) -> str | None:
    """Return None if the message is safe, else the reason it was rejected."""
    words = len(text.split())
    if not text.strip():
        return "empty reply"
    if words > 80 or len(text) > 500:
        return f"too long ({words} words)"
    if words < 8:
        return f"too short ({words} words)"
    low = text.lower()
    for p in BANNED_PATTERNS:
        if re.search(p, low):
            return f"contains a banned promise (pattern '{p}')"
    if URL_RE.search(text):
        return "contains a link"
    if EMAIL_RE.search(text):
        return "contains an email address"
    if PHONE_RE.search(text):
        return "contains a phone number"
    if MONEY_RE.search(text):
        return "mentions a fee amount (could be made up)"
    if "[" in text or "{" in text:
        return "contains an unfilled placeholder"
    return None


TEMPLATE_AFTER_DEMO = ("Hi! Thanks for attending the demo class for our {course} programme. "
                       "Do you have any questions about the batches? Reply here and we will help you choose one.")


def template_message(enquiry: dict, action_code: str) -> str:
    if action_code == "follow_up_in_3_days" and enquiry.get("attended_demo"):
        return TEMPLATE_AFTER_DEMO.format(course=enquiry["course"])
    return TEMPLATES[action_code].format(course=enquiry["course"])


def draft_message(enquiry: dict, action_code: str, client: httpx.Client | None = None) -> dict:
    """Return {"text", "source": "llm"|"template", "rejected_reason", "cost_usd", "tokens"}."""
    fallback = {
        "text": template_message(enquiry, action_code),
        "source": "template",
        "rejected_reason": None,
        "cost_usd": 0.0,
        "tokens": {"input": 0, "output": 0},
    }
    if not llm_enabled():
        fallback["rejected_reason"] = "LLM disabled (no LLM_API_KEY)"
        return fallback

    facts = {
        "course": enquiry["course"],
        "source": enquiry["source"],
        "attended_demo": enquiry["attended_demo"],
        "asked_about_fees": enquiry["asked_about_fees"],
        "next_action": action_code,
    }
    body = {
        "model": os.getenv("LLM_MODEL", "llama-3.1-8b-instant"),
        "temperature": 0.3,
        "max_tokens": 150,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(facts)},
        ],
    }
    base = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
    try:
        own_client = client is None
        client = client or httpx.Client(timeout=float(os.getenv("LLM_TIMEOUT_SECONDS", "8")))
        try:
            r = client.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY')}"},
                json=body,
            )
            r.raise_for_status()
            data = r.json()
        finally:
            if own_client:
                client.close()
        text = data["choices"][0]["message"]["content"].strip().strip('"')
        usage = data.get("usage", {}) or {}
    except Exception as exc:  # network error, timeout, bad JSON, rate limit...
        fallback["rejected_reason"] = f"LLM call failed: {type(exc).__name__}"
        return fallback

    tin = int(usage.get("prompt_tokens", 0))
    tout = int(usage.get("completion_tokens", 0))
    cost = tin / 1e6 * _price("LLM_PRICE_INPUT_PER_M", 0.05) + tout / 1e6 * _price("LLM_PRICE_OUTPUT_PER_M", 0.08)

    reason = check_message(text)
    if reason:
        fallback.update(rejected_reason=f"LLM reply rejected: {reason}", cost_usd=round(cost, 8),
                        tokens={"input": tin, "output": tout})
        return fallback
    return {
        "text": text,
        "source": "llm",
        "rejected_reason": None,
        "cost_usd": round(cost, 8),
        "tokens": {"input": tin, "output": tout},
    }
