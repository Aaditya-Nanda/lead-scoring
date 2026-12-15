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
import threading

import httpx
from dotenv import load_dotenv

load_dotenv()

_RUNTIME_LOCK = threading.Lock()
_RUNTIME_CONFIG: dict[str, str | None] = {"api_key": None, "base_url": None, "model": None}
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "llama-3.1-8b-instant"

SYSTEM_PROMPT = """You write short WhatsApp messages that a counsellor at a coaching institute sends to a student who made an enquiry.
Rules:
- 15 to 35 words, polite, simple English. Start with "Hi".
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


def _effective_config() -> tuple[str | None, str, str, str]:
    """Return (api_key, base_url, model, source). Never expose api_key via HTTP."""
    with _RUNTIME_LOCK:
        rt_key = _RUNTIME_CONFIG["api_key"]
        rt_base = _RUNTIME_CONFIG["base_url"]
        rt_model = _RUNTIME_CONFIG["model"]
    env_key = os.getenv("LLM_API_KEY") or None
    if rt_key:
        api_key = rt_key
        source = "runtime"
    elif env_key:
        api_key = env_key
        source = "env"
    else:
        api_key = None
        source = "none"
    base_url = (rt_base or os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
    model = rt_model or os.getenv("LLM_MODEL") or DEFAULT_MODEL
    return api_key, base_url, model, source


def llm_enabled() -> bool:
    api_key, _, _, _ = _effective_config()
    return bool(api_key)


def _mask_key(api_key: str | None) -> str | None:
    if not api_key:
        return None
    if len(api_key) >= 8:
        return f"••••{api_key[-4:]}"
    return "••••"


def get_llm_status() -> dict:
    api_key, base_url, model, source = _effective_config()
    return {
        "enabled": bool(api_key),
        "source": source,
        "base_url": base_url,
        "model": model,
        "key_hint": _mask_key(api_key),
    }


def _validate_key_format(api_key: str, base_url: str) -> None:
    if any(ch.isspace() for ch in api_key):
        raise ValueError("API key format is not right (remove spaces or line breaks)")
    low_base = base_url.lower()
    if "localhost" in low_base or "127.0.0.1" in low_base:
        return
    if len(api_key) < 16:
        raise ValueError("API key format is not right (key is too short)")
    if "groq.com" in low_base and not api_key.startswith("gsk_"):
        raise ValueError("API key format is not right for Groq (expected key starting with 'gsk_')")
    if "openrouter.ai" in low_base and not api_key.startswith("sk-or-"):
        raise ValueError("API key format is not right for OpenRouter (expected key starting with 'sk-or-')")
    if "api.openai.com" in low_base and (not api_key.startswith("sk-") or api_key.startswith("sk-or-")):
        raise ValueError("API key format is not right for OpenAI (expected key starting with 'sk-')")
    if "generativelanguage.googleapis.com" in low_base and not api_key.startswith("AIza"):
        raise ValueError("API key format is not right for Google Gemini (expected key starting with 'AIza')")


def verify_llm_connection(
    api_key: str,
    base_url: str,
    model: str,
    client: httpx.Client | None = None,
) -> None:
    """Verify the API key, base URL, and model actually work before saving."""
    body = {
        "model": model,
        "max_tokens": 1,
        "messages": [{"role": "user", "content": "hi"}],
    }
    own_client = client is None
    client = client or httpx.Client(timeout=8.0)
    try:
        r = client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=body,
        )
        r.raise_for_status()
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        detail = ""
        try:
            err_json = exc.response.json()
            if isinstance(err_json, dict) and isinstance(err_json.get("error"), dict):
                msg = err_json["error"].get("message")
                if msg:
                    detail = f": {str(msg)[:140]}"
        except Exception:
            pass
        if code == 401:
            raise ValueError(f"API key is invalid or unauthorized (HTTP 401){detail}")
        if code == 403:
            raise ValueError(f"API key is not allowed for model '{model}' (HTTP 403){detail}")
        if code == 404:
            raise ValueError(f"Model '{model}' or Base URL not found (HTTP 404){detail}")
        if code == 429:
            raise ValueError(f"Provider rate limit hit (HTTP 429){detail}")
        raise ValueError(f"Provider rejected request (HTTP {code}){detail}")
    except Exception as exc:
        raise ValueError(f"Could not reach provider ({type(exc).__name__}: {exc})")
    finally:
        if own_client:
            client.close()


def set_runtime_config(
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    verify: bool = False,
    client: httpx.Client | None = None,
) -> dict:
    clean_key = api_key.strip() if api_key else ""
    clean_base = base_url.strip().rstrip("/") if base_url and base_url.strip() else None
    if clean_base and not (clean_base.startswith("https://") or clean_base.startswith("http://")):
        raise ValueError("Base URL must start with http:// or https://")
    clean_model = model.strip() if model and model.strip() else None

    with _RUNTIME_LOCK:
        effective_key = clean_key or _RUNTIME_CONFIG["api_key"]
        effective_base = clean_base or os.getenv("LLM_BASE_URL") or DEFAULT_BASE_URL
        effective_model = clean_model or os.getenv("LLM_MODEL") or DEFAULT_MODEL

    if not effective_key:
        raise ValueError("API key cannot be empty")
    _validate_key_format(effective_key, effective_base)
    if verify:
        # Verify credentials through the read-only model catalog. A tiny chat
        # completion can still be rate-limited (especially on free OpenRouter
        # models), preventing a valid key from being configured.
        try:
            fetch_provider_models(effective_key, effective_base.rstrip("/"), client=client)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 401:
                raise ValueError("API key is invalid or unauthorized (HTTP 401)")
            raise ValueError(f"Could not verify API key (HTTP {exc.response.status_code})")
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Could not verify API key ({type(exc).__name__})")

    with _RUNTIME_LOCK:
        _RUNTIME_CONFIG["api_key"] = effective_key
        _RUNTIME_CONFIG["base_url"] = clean_base
        _RUNTIME_CONFIG["model"] = clean_model
    return get_llm_status()


def clear_runtime_config() -> dict:
    with _RUNTIME_LOCK:
        _RUNTIME_CONFIG["api_key"] = None
        _RUNTIME_CONFIG["base_url"] = None
        _RUNTIME_CONFIG["model"] = None
    return get_llm_status()


def fetch_provider_models(
    api_key: str | None = None,
    base_url: str | None = None,
    client: httpx.Client | None = None,
) -> list[dict]:
    """Fetch available models from an OpenAI-compatible /models endpoint."""
    eff_key, eff_base, _, _ = _effective_config()
    key = (api_key or "").strip() or eff_key
    base = (base_url or "").strip().rstrip("/") or eff_base
    if not key:
        raise ValueError("Enter an API key first to load models")
    if not (base.startswith("https://") or base.startswith("http://")):
        raise ValueError("Base URL must start with http:// or https://")

    own_client = client is None
    client = client or httpx.Client(timeout=6.0)
    try:
        r = client.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"})
        r.raise_for_status()
        payload = r.json()
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code == 401:
            detail = ""
            try:
                payload = exc.response.json()
                error = payload.get("error", {}) if isinstance(payload, dict) else {}
                if isinstance(error, dict) and error.get("message"):
                    detail = f": {str(error['message'])[:140]}"
            except Exception:
                pass
            raise ValueError(f"API key is invalid or unauthorized (HTTP 401){detail}")
        if code == 429:
            raise ValueError("Provider rate limited model lookup (HTTP 429). Wait briefly and retry.")
        raise ValueError(f"Provider rejected model lookup (HTTP {code})")
    finally:
        if own_client:
            client.close()

    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return []

    out: list[dict] = []
    for m in items:
        if not isinstance(m, dict) or not m.get("id"):
            continue
        mid = str(m["id"])
        pricing = m.get("pricing") if isinstance(m.get("pricing"), dict) else {}
        # Providers such as OpenAI/Groq omit prices; do not mislabel those
        # models as paid when the API has not actually supplied pricing.
        prompt_price = pricing.get("prompt")
        completion_price = pricing.get("completion")
        if mid.endswith(":free") or (prompt_price is not None and completion_price is not None
                                     and str(prompt_price) == "0" and str(completion_price) == "0"):
            tier = "free"
        elif prompt_price is not None or completion_price is not None:
            tier = "paid"
        else:
            tier = "unknown"
        out.append({"id": mid, "name": str(m.get("name") or mid), "tier": tier})
    out.sort(key=lambda x: (0 if x["tier"] == "free" else 1, x["id"].lower()))
    return out[:150]


def _price(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _call_chat_with_retry(messages: list[dict], client: httpx.Client | None = None,
                          max_tokens: int = 700) -> tuple[str | None, dict, float, str | None]:
    """Retry once with a larger budget when a model spends its output on reasoning."""
    result = _call_chat(messages, client=client, max_tokens=max_tokens)
    if result[3] and "finish reason: length" in result[3]:
        return _call_chat(messages, client=client, max_tokens=max(max_tokens * 2, 1400))
    return result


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


def _call_chat(messages: list[dict], client: httpx.Client | None = None, max_tokens: int = 256) -> tuple[str | None, dict, float, str | None]:
    """Call OpenAI-compatible chat completions. Returns (text, tokens, cost_usd, error)."""
    api_key, base, model, _ = _effective_config()
    if not api_key:
        return None, {"input": 0, "output": 0}, 0.0, "LLM disabled (no LLM_API_KEY)"
    body = {
        "model": model,
        "temperature": 0.3,
        # Keep provider output limits modest for free and reasoning models.
        # Short WhatsApp drafts should not need a large completion budget.
        "max_tokens": max_tokens,
        "messages": messages,
    }
    try:
        own_client = client is None
        client = client or httpx.Client(timeout=float(os.getenv("LLM_TIMEOUT_SECONDS", "8")))
        try:
            r = client.post(
                f"{base}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=body,
            )
            r.raise_for_status()
            data = r.json()
        finally:
            if own_client:
                client.close()
        choices = data.get("choices") or []
        msg = choices[0].get("message") if choices and isinstance(choices[0], dict) else None
        raw_content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(raw_content, str):
            text = raw_content.strip().strip('"')
        elif isinstance(raw_content, list):
            # Some OpenRouter models return content as typed text blocks.
            text = "\n".join(str(part.get("text", "")) for part in raw_content
                              if isinstance(part, dict) and part.get("type") == "text").strip()
        else:
            text = ""
        usage = data.get("usage", {}) or {}
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        detail = ""
        try:
            err_json = exc.response.json()
            if isinstance(err_json, dict):
                err_obj = err_json.get("error")
                if isinstance(err_obj, dict) and err_obj.get("message"):
                    detail = f" — {str(err_obj['message'])[:120]}"
        except Exception:
            pass
        hint = {
            401: "check API key / base URL",
            403: "key not allowed for this model",
            404: f"model '{model}' not found at {base}",
            429: "rate limited",
        }.get(code, "provider error")
        return None, {"input": 0, "output": 0}, 0.0, f"LLM call failed: HTTP {code} ({hint}){detail}"
    except Exception as exc:  # network error, timeout, bad JSON...
        return None, {"input": 0, "output": 0}, 0.0, f"LLM call failed: {type(exc).__name__}"

    tin = int(usage.get("prompt_tokens", 0))
    tout = int(usage.get("completion_tokens", 0))
    cost = tin / 1e6 * _price("LLM_PRICE_INPUT_PER_M", 0.05) + tout / 1e6 * _price("LLM_PRICE_OUTPUT_PER_M", 0.08)
    tokens = {"input": tin, "output": tout}
    if not text:
        finish = choices[0].get("finish_reason") if choices and isinstance(choices[0], dict) else None
        reason = msg.get("refusal") if isinstance(msg, dict) else None
        detail = f" (finish reason: {finish})" if finish else ""
        if reason:
            detail += f" ({str(reason)[:100]})"
        return None, tokens, round(cost, 8), f"LLM returned no text{detail}; try another model"
    return text, tokens, round(cost, 8), None


def draft_message(enquiry: dict, action_code: str, client: httpx.Client | None = None) -> dict:
    """Return {"text", "source": "llm"|"template", "rejected_reason", "cost_usd", "tokens"}."""
    fallback = {
        "text": template_message(enquiry, action_code),
        "source": "template",
        "rejected_reason": None,
        "cost_usd": 0.0,
        "tokens": {"input": 0, "output": 0},
    }
    facts = {
        "course": enquiry["course"],
        "source": enquiry["source"],
        "attended_demo": enquiry["attended_demo"],
        "asked_about_fees": enquiry["asked_about_fees"],
        "next_action": action_code,
    }
    text, tokens, cost, err = _call_chat_with_retry(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(facts)},
        ],
        client=client,
    )
    if err or text is None:
        fallback["rejected_reason"] = err
        return fallback
    reason = check_message(text)
    if reason:
        fallback.update(rejected_reason=f"LLM reply rejected: {reason}", cost_usd=cost, tokens=tokens)
        return fallback
    return {"text": text, "source": "llm", "rejected_reason": None, "cost_usd": cost, "tokens": tokens}


def rewrite_message(
    enquiry: dict,
    action_code: str,
    current_text: str,
    instruction: str,
    client: httpx.Client | None = None,
) -> dict:
    """Rewrite current_text according to the counsellor's instruction, keeping all safety rules."""
    base_text = current_text.strip() or template_message(enquiry, action_code)
    user_content = json.dumps({
        "course": enquiry["course"],
        "source": enquiry["source"],
        "attended_demo": enquiry.get("attended_demo", False),
        "asked_about_fees": enquiry.get("asked_about_fees", False),
        "next_action": action_code,
        "current_message": base_text,
        "requested_change": instruction.strip(),
    })
    text, tokens, cost, err = _call_chat_with_retry(
        [
            {
                "role": "system",
                "content": SYSTEM_PROMPT + "\nRevise current_message to follow requested_change.",
            },
            {"role": "user", "content": user_content},
        ],
        client=client,
    )
    if err or text is None:
        return {"text": base_text, "source": "template", "rejected_reason": err, "cost_usd": 0.0, "tokens": tokens}
    reason = check_message(text)
    if reason:
        return {
            "text": base_text,
            "source": "template",
            "rejected_reason": f"LLM reply rejected: {reason}",
            "cost_usd": cost,
            "tokens": tokens,
        }
    return {"text": text, "source": "llm", "rejected_reason": None, "cost_usd": cost, "tokens": tokens}
