"""Conservative playback indicator. A quality warning is not proof of synthesis."""

from dataclasses import replace

from audio.decision import LABEL_HUMAN, LABEL_LISTENING, LABEL_UNCERTAIN

DEFAULT_RULE = dict(
    bandwidth_hz=4200,
    high_ratio=0.0015,
    echo=0.58,
    snr_db=12,
    cutoff=0.7,
    confidence_cap=0.5,
)


def likelihood(q, rule):
    rule = {**DEFAULT_RULE, **(rule or {})}
    band = (
        "BAND_LIMITED" in q.get("reason_codes", [])
        or q["bandwidth_hz"] <= rule["bandwidth_hz"]
        or q["high_freq_energy_ratio"] < rule["high_ratio"]
    )
    echo = q["echo_reverb_score"] / rule["echo"]
    weak = max(0, min(1, 1 - q["snr_db"] / rule["snr_db"]))
    return min(
        1.0, max(0.75 * band, 0.75 * echo, 0.36 * echo + 0.36 * band + 0.3 * weak)
    )


def protect(snap, risk, poor, rule, final):
    if snap.label == LABEL_LISTENING:
        return snap
    rule = {**DEFAULT_RULE, **(rule or {})}
    suspect = risk >= rule["cutoff"]
    ambiguous = snap.label == LABEL_HUMAN and snap.ai_probability >= rule.get(
        "human_caution_from", 1.0
    )
    single = final and snap.windows_scored < 2
    if not (suspect or poor or single or ambiguous):
        return snap
    reason = (
        "Possible speaker playback, lower confidence."
        if suspect
        else "Poor capture quality."
        if poor
        else "Score overlaps simulated speaker playback."
        if ambiguous
        else "Only one usable window."
    )
    reason += " Speak longer, move closer in a quiet room or upload the original audio."
    if (snap.label == LABEL_HUMAN and (suspect or poor)) or single:
        snap = replace(snap, label=LABEL_UNCERTAIN, verdict=LABEL_UNCERTAIN)
    return replace(
        snap,
        confidence=min(snap.confidence, rule["confidence_cap"]),
        reason=reason,
        quality_message=reason,
    )
