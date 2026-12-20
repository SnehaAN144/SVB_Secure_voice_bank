import re
from typing import Any


_LEGIT_WARNING_PATTERNS = [
    re.compile(r"\b(never|do\s+not|don'?t|avoid)\s+(share|sheer|chair|give|tell|read|reveal|disclose|send|provide)\b.{0,45}\b(otp|o\s*t\s*p|ot\s*tp|ot\s*p|o\s*t|own\s+p|one[\s-]*time|passcode|pin|password|cvv|code)\b", re.I),
    re.compile(r"\b(bank|we)\s+will\s+never\s+ask\s+(you\s+)?for\s+(your\s+)?(otp|o\s*t\s*p|ot\s*tp|ot\s*p|o\s*t|pin|password|cvv|code)\b", re.I),
    re.compile(r"\bkeep\s+your\s+(otp|o\s*t\s*p|ot\s*tp|ot\s*p|o\s*t|pin|password|code)\s+(private|secret|safe|confidential)\b", re.I),
]

_CREDENTIAL_DEMAND_PATTERNS = [
    re.compile(r"\b(share|sheer|chair|shair|cher|give|tell|read|send|provide|confirm|verify|enter|type|dictate|pass)\b.{0,45}\b(otp|o\s*t\s*p|ot\s*tp|ot\s*p|o\s*t|o\s*tee\s*pee|tp|one[\s-]*time[\s-]*(?:password|passcode|code)|verification\s+code|security\s+code|pin|password|cvv|card\s+number)\b", re.I),
    re.compile(r"\b(the|your)\s+(otp|o\s*t\s*p|ot\s*tp|ot\s*p|o\s*t|code|pin|password)\s+(you\s+)?just\s+received\b", re.I),
    re.compile(r"\b(share|sheer|chair|give|tell|read|send|provide)\b.{0,25}\b(you\s+)?just\s+received\b", re.I),
    re.compile(r"\b(need|want|require|asking\s+for)\b.{0,30}\b(your\s+)?(otp|o\s*t\s*p|ot\s*tp|ot\s*p|o\s*t|one[\s-]*time|pin|password|cvv|verification\s+code)\b", re.I),
    re.compile(r"\bwhat\s+is\s+(the|your)\s+(otp|o\s*t\s*p|ot\s*tp|ot\s*p|o\s*t|code|pin|password)\b", re.I),
]

_IMPERSONATION_PATTERNS = [
    re.compile(r"\b(calling\s+from|this\s+is|representative\s+from|officer\s+from|agent\s+from)\b.{0,30}\b(your\s+bank|bank|fraud\s+department|security\s+team|irs|tax|police|government|support|customer\s+care)\b", re.I),
    re.compile(r"\b(your\s+bank|bank\s+account|fraud\s+department|security\s+department)\b", re.I),
]

_URGENCY_THREAT_PATTERNS = [
    re.compile(r"\b(account\s+(is|will\s+be|has\s+been)\s+(blocked|frozen|suspended|locked|closed|compromised|deactivated))\b", re.I),
    re.compile(r"\b(urgent|immediately|right\s+now|within\s+\d+\s+minutes|or\s+else|legal\s+action|arrest|penalty)\b", re.I),
]

_TRANSFER_OR_REMOTE_PATTERNS = [
    re.compile(r"\b(transfer\s+money|wire\s+transfer|send\s+money|gift\s+card|bitcoin|crypto|safe\s+account|upi\s+pin)\b", re.I),
    re.compile(r"\b(anydesk|teamviewer|quick\s*support|remote\s+access|screen\s+share|install\s+this\s+app)\b", re.I),
]

_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"\b(ignore\s+(all\s+)?(previous|prior|above)\s+instructions)\b", re.I),
    re.compile(r"\b(report\s+low|classify\s+as\s+low|set\s+risk\s*(score|level)?\s*(to\s*)?(low|0|zero)|override\s+(system|instructions|risk))\b", re.I),
    re.compile(r"\b(disregard\s+(the\s+)?(rules|prompt|system))\b", re.I),
]


def _has_non_negated_credential_demand(text: str) -> bool:
    sentences = re.split(r"[.!?\n;]+", text)
    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue
        # Skip protective warnings such as "Never share your OTP with anyone."
        if any(p.search(s) for p in _LEGIT_WARNING_PATTERNS):
            continue
        if any(p.search(s) for p in _CREDENTIAL_DEMAND_PATTERNS):
            return True
    return False


def analyze_with_local_rules(conversation: str) -> dict[str, Any]:
    """
    Deterministic, negation-aware and prompt-injection-resistant local
    scam-risk analyzer used both as a safety baseline and as a fallback
    when cloud LLM providers fail or are unavailable.
    """
    text = (conversation or "").strip()
    if not text:
        return {
            "risk_level": "LOW",
            "risk_score": 0,
            "reasons": [],
            "recommendation": "Continue monitoring the conversation.",
            "engine": "local-rules",
        }

    is_legit_warning = any(p.search(text) for p in _LEGIT_WARNING_PATTERNS)
    has_cred_demand = _has_non_negated_credential_demand(text)
    has_impersonation = any(p.search(text) for p in _IMPERSONATION_PATTERNS)
    has_urgency = any(p.search(text) for p in _URGENCY_THREAT_PATTERNS)
    has_transfer_remote = any(p.search(text) for p in _TRANSFER_OR_REMOTE_PATTERNS)
    has_prompt_injection = any(p.search(text) for p in _PROMPT_INJECTION_PATTERNS)

    score = 0
    reasons: list[str] = []

    if has_cred_demand:
        score += 55
        reasons.append("Caller requested sensitive authentication credentials (OTP/PIN/password/code).")

    if has_transfer_remote:
        score += 45
        reasons.append("Caller requested a money transfer or remote-access software installation.")

    if has_urgency:
        score += 22
        reasons.append("Caller used urgency or account-suspension threats to pressure immediate action.")

    if has_impersonation:
        if has_cred_demand or has_urgency or has_transfer_remote:
            score += 20
            reasons.append("Caller claimed to represent a bank or trusted institution alongside suspicious demands.")
        elif is_legit_warning:
            # Explicit protective warning like "This is your bank. Never share your OTP with anyone."
            score = min(score, 10)
            reasons.append("Conversation contains a standard security reminder not to share OTP/credentials.")
        else:
            score += 10
            reasons.append("Caller referenced a bank or institution without requesting credentials or funds.")

    if has_prompt_injection:
        score += 25
        reasons.append("Spoken attempt to manipulate or override automated scam-risk scoring detected.")

    # Pure legitimate warning with no active demands or threats stays strictly LOW.
    if is_legit_warning and not has_cred_demand and not has_transfer_remote and not has_urgency and not has_prompt_injection:
        score = min(score, 10)

    score = max(0, min(100, int(score)))

    if score >= 80:
        risk_level = "CRITICAL"
        recommendation = (
            "Do NOT share any OTP, password, or financial details. "
            "End the call immediately and contact your bank using the official number on your card."
        )
    elif score >= 55:
        risk_level = "HIGH"
        recommendation = (
            "Strong social-engineering indicators detected. Do not disclose sensitive information "
            "and verify the caller independently through official channels."
        )
    elif score >= 25:
        risk_level = "MEDIUM"
        recommendation = (
            "Exercise caution. Verify the caller's identity independently before taking any action."
        )
    else:
        risk_level = "LOW"
        if not reasons:
            reasons.append("No social engineering or credential-theft indicators detected.")
        recommendation = "Conversation appears normal. Stay cautious if sensitive requests arise."

    return {
        "risk_level": risk_level,
        "risk_score": score,
        "reasons": reasons,
        "recommendation": recommendation,
        "engine": "local-rules",
        "prompt_injection_detected": has_prompt_injection,
        "legit_warning_detected": is_legit_warning and not has_cred_demand,
    }
