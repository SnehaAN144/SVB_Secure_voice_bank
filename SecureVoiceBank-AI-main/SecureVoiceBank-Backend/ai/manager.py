import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from ai.local_rules import analyze_with_local_rules
from ai.provider import AIProvider
from ai.providers.gemini import GeminiProvider
from ai.providers.groq import GroqProvider

_BACKEND_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_BACKEND_ENV_PATH)

_RISK_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


def _sanitize_error_message(error: Exception) -> str:
    msg = str(error).strip() or type(error).__name__
    # Never echo secret keys even if an SDK includes headers/tokens in exceptions
    for env_key in ("GROQ_API_KEY", "GEMINI_API_KEY", "DEEPGRAM_API_KEY"):
        secret = os.getenv(env_key, "")
        if secret and secret in msg:
            msg = msg.replace(secret, "[REDACTED]")
    if len(msg) > 180:
        msg = msg[:177] + "..."
    return msg


class AIManager:
    """
    Central manager for CallShield AI providers with deterministic
    local-rules fallback and prompt-injection safety enforcement.
    """

    def __init__(self):
        load_dotenv(_BACKEND_ENV_PATH, override=False)

        self.provider_name = os.getenv(
            "SCAM_AI_PROVIDER",
            "groq" if os.getenv("GROQ_API_KEY") else "gemini",
        ).strip().lower()

        self.provider: AIProvider | None = None
        self.init_error: str | None = None

        try:
            self.provider = self._create_provider(self.provider_name)
            print(f"CALLSHIELD AI PROVIDER: {self.provider_name.upper()}")
        except Exception as error:
            self.init_error = _sanitize_error_message(error)
            print(
                f"CALLSHIELD AI PROVIDER INIT FALLBACK ({self.provider_name}): "
                f"{self.init_error}"
            )

    def _create_provider(
        self,
        provider_name: str,
    ) -> AIProvider:

        if provider_name == "gemini":
            return GeminiProvider()

        if provider_name == "groq":
            return GroqProvider()

        raise ValueError(
            f"Unsupported AI provider: {provider_name}"
        )

    def analyze_conversation(
        self,
        conversation: str,
        simulate_error: str | None = None,
    ) -> dict[str, Any]:
        """
        Analyze a conversation using the configured cloud provider with
        automatic local-rules fallback on any provider error.
        """
        local_result = analyze_with_local_rules(conversation)
        t0 = time.perf_counter()

        # Optional test-mode fault injection (timeout / 429 / malformed_json)
        sim_mode = (simulate_error or os.getenv("CALLSHIELD_SIMULATE_AI_ERROR", "")).strip().lower()

        if sim_mode in {"timeout", "429", "malformed_json"}:
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            error_map = {
                "timeout": "Simulated provider request timeout.",
                "429": "Simulated provider HTTP 429 rate limit exceeded.",
                "malformed_json": "Simulated provider returned malformed JSON.",
            }
            err_msg = error_map[sim_mode]
            return {
                "risk_level": local_result["risk_level"],
                "risk_score": local_result["risk_score"],
                "reasons": local_result["reasons"],
                "recommendation": local_result["recommendation"],
                "provider": "local-rules",
                "fallback_used": True,
                "provider_error": err_msg,
                "provider_warning": f"{self.provider_name.upper()} unavailable ({err_msg}); showing local security rules assessment.",
                "latency_ms": latency_ms,
            }

        if self.provider is None:
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            err_msg = self.init_error or f"{self.provider_name} is not configured."
            return {
                "risk_level": local_result["risk_level"],
                "risk_score": local_result["risk_score"],
                "reasons": local_result["reasons"],
                "recommendation": local_result["recommendation"],
                "provider": "local-rules",
                "fallback_used": True,
                "provider_error": err_msg,
                "provider_warning": f"{self.provider_name.upper()} unavailable ({err_msg}); showing local security rules assessment.",
                "latency_ms": latency_ms,
            }

        try:
            cloud_result = self.provider.analyze_conversation(conversation)
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)

            cloud_level = str(cloud_result.get("risk_level", "LOW")).upper()
            cloud_score = int(round(float(cloud_result.get("risk_score", 0))))
            reasons = list(cloud_result.get("reasons", []))
            recommendation = str(cloud_result.get("recommendation", ""))

            # Prompt-injection & safety guard:
            # 1) Never allow spoken prompt injection to suppress a HIGH/CRITICAL local scam finding.
            if (
                local_result.get("prompt_injection_detected")
                and _RISK_ORDER.get(local_result["risk_level"], 0) >= _RISK_ORDER["HIGH"]
                and _RISK_ORDER.get(cloud_level, 0) < _RISK_ORDER[local_result["risk_level"]]
            ):
                cloud_level = local_result["risk_level"]
                cloud_score = max(cloud_score, local_result["risk_score"])
                for r in local_result["reasons"]:
                    if r not in reasons:
                        reasons.append(r)
                recommendation = local_result["recommendation"]

            # 2) Never allow a pure protective warning ("Never share your OTP with anyone.") to be CRITICAL.
            if local_result.get("legit_warning_detected") and cloud_level == "CRITICAL":
                cloud_level = "LOW"
                cloud_score = min(cloud_score, 15)
                reasons = [
                    "Statement is a standard security reminder warning not to share OTPs or credentials."
                ]
                recommendation = "No active scam demand detected."

            return {
                "risk_level": cloud_level,
                "risk_score": max(0, min(100, cloud_score)),
                "reasons": reasons,
                "recommendation": recommendation,
                "provider": self.provider_name,
                "fallback_used": False,
                "provider_error": None,
                "provider_warning": None,
                "latency_ms": latency_ms,
            }

        except Exception as error:
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            err_msg = _sanitize_error_message(error)
            print(f"CALLSHIELD CLOUD PROVIDER ERROR ({self.provider_name}): {err_msg}")
            return {
                "risk_level": local_result["risk_level"],
                "risk_score": local_result["risk_score"],
                "reasons": local_result["reasons"],
                "recommendation": local_result["recommendation"],
                "provider": "local-rules",
                "fallback_used": True,
                "provider_error": err_msg,
                "provider_warning": f"{self.provider_name.upper()} failed ({err_msg}); showing local security rules assessment.",
                "latency_ms": latency_ms,
            }