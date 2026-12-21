/**
 * Pure formatting, clamping, and summary helpers for the Live Voice Detection Timeline.
 * Kept framework-free so both React components and Node unit tests import the exact same code.
 */

export const MODEL_WINDOW_SECONDS = 4.0375;

/**
 * Clamp any numeric percentage strictly to [0, 100].
 * Returns null for null, undefined, empty string, NaN, or non-finite values.
 */
export function clampPercent(value) {
    if (value === null || value === undefined || value === "") {
        return null;
    }
    const num = Number(value);
    if (!Number.isFinite(num)) {
        return null;
    }
    return Math.min(100, Math.max(0, num));
}

/**
 * Format a percentage strictly inside [0, 100] (e.g. "60.03%").
 * Never renders a value below 0% or above 100%.
 */
export function formatScorePercent(value, decimals = 2, fallback = "—") {
    const clamped = clampPercent(value);
    if (clamped === null) {
        return fallback;
    }
    return `${clamped.toFixed(decimals)}%`;
}

/**
 * Format the exact audio span analysed by a window, e.g. "0.0-4.0s", "1.0-5.0s".
 */
export function formatWindowSpan(startSec, endSec) {
    const sRaw = Number(startSec);
    const s = Number.isFinite(sRaw) ? Math.max(0, sRaw) : 0;
    const eRaw = Number(endSec);
    const e =
        Number.isFinite(eRaw) && eRaw >= s
            ? eRaw
            : s + MODEL_WINDOW_SECONDS;
    return `${s.toFixed(1)}-${e.toFixed(1)}s`;
}

/**
 * Format the separate small window index label (e.g. "#1", "#14") so it can never
 * visually concatenate onto a percentage score.
 */
export function formatWindowNumber(windowNum) {
    const n = Math.max(1, Math.floor(Number(windowNum) || 1));
    return `#${n}`;
}

/**
 * Format the pre-window collection progress message: "Collecting audio (x.x / 4.0 s)".
 */
export function formatCollectingMessage(collectedSec, requiredSec = MODEL_WINDOW_SECONDS) {
    const reqDisplay = Math.max(0.1, Math.floor(Number(requiredSec) * 10) / 10);
    const cur = Number.isFinite(Number(collectedSec))
        ? Math.min(reqDisplay, Math.max(0, Number(collectedSec)))
        : 0;
    return `Collecting audio (${cur.toFixed(1)} / ${reqDisplay.toFixed(1)} s)`;
}

/**
 * Normalize a backend window entry (scored, skipped low-speech, or low-quality gated)
 * into a strictly validated timeline tile view-model.
 */
export function mapWindowToTile(rawWindow, thresholdPct = 31.2, fallbackIndex = 1) {
    const raw = rawWindow && typeof rawWindow === "object" ? rawWindow : {};
    const windowNumber = Math.max(1, Math.floor(Number(raw.window) || fallbackIndex));
    const start = Number.isFinite(Number(raw.start)) ? Math.max(0, Number(raw.start)) : 0;
    const end =
        Number.isFinite(Number(raw.end)) && Number(raw.end) > start
            ? Number(raw.end)
            : start + MODEL_WINDOW_SECONDS;

    const rawStatus = String(raw.status || "").toUpperCase();
    const skipped = Boolean(raw.skipped);
    const skipReason = raw.skip_reason ? String(raw.skip_reason).toUpperCase() : null;
    const qualityReason = raw.quality_reason ? String(raw.quality_reason).toUpperCase() : null;
    const threshold = clampPercent(thresholdPct) ?? 31.2;

    let status;
    let statusLabel;
    let clampedScore = null;

    if (
        rawStatus === "LOW_QUALITY" ||
        (skipped && skipReason && !["LOW_SPEECH", "NO_SPEECH"].includes(skipReason))
    ) {
        status = "LOW_QUALITY";
        statusLabel = "Low quality";
    } else if (
        rawStatus === "SILENCE" ||
        skipped ||
        raw.ai_probability === null ||
        raw.ai_probability === undefined
    ) {
        status = "SILENCE";
        statusLabel = "Silence";
    } else {
        clampedScore = clampPercent(raw.ai_probability);
        if (clampedScore === null) {
            status = "SILENCE";
            statusLabel = "Silence";
        } else if (rawStatus === "AI" || (rawStatus !== "GENUINE" && clampedScore >= threshold)) {
            status = "AI";
            statusLabel = "AI";
        } else {
            status = "GENUINE";
            statusLabel = "Genuine";
        }
    }

    const qualityWeight =
        raw.quality_weight !== undefined && raw.quality_weight !== null && Number.isFinite(Number(raw.quality_weight))
            ? Math.min(1, Math.max(0, Number(raw.quality_weight)))
            : status === "SILENCE" || status === "LOW_QUALITY"
                ? 0
                : 1;

    const downWeighted = Boolean(
        raw.down_weighted ||
            qualityWeight < 0.99 ||
            status === "LOW_QUALITY" ||
            (qualityReason && qualityReason !== "OK")
    );

    const reasonBadge =
        status === "LOW_QUALITY"
            ? qualityReason || skipReason || "LOW_QUALITY"
            : status === "SILENCE"
                ? skipReason === "LOW_SPEECH"
                    ? "LOW_SPEECH"
                    : qualityReason && qualityReason !== "OK"
                        ? qualityReason
                        : "NO_SPEECH"
                : downWeighted && qualityReason && qualityReason !== "OK"
                    ? qualityReason
                    : null;

    const contributedToVerdict = Boolean(
        (status === "AI" || status === "GENUINE") && raw.contributed_to_verdict !== false
    );
    const inActiveMedian = Boolean(
        contributedToVerdict && raw.in_active_median !== false && raw.in_active_median === true
    );

    return {
        windowNumber,
        windowLabel: formatWindowNumber(windowNumber),
        scoredWindow: raw.scored_window ?? (contributedToVerdict ? windowNumber : null),
        start,
        end,
        spanLabel: formatWindowSpan(start, end),
        status,
        statusLabel,
        clampedScore,
        scoreLabel: clampedScore !== null ? formatScorePercent(clampedScore, 2) : "—",
        aggregateScore: clampPercent(raw.aggregate_ai_probability),
        qualityScore: clampPercent(raw.quality_score),
        qualityWeight,
        qualityReason: qualityReason || (status === "SILENCE" ? "NO_SPEECH" : "OK"),
        reasonBadge,
        downWeighted,
        contributedToVerdict,
        inActiveMedian,
        voicedInWindow:
            raw.voiced_in_window !== undefined && raw.voiced_in_window !== null
                ? Number(raw.voiced_in_window)
                : null,
        snrDb: raw.snr_db !== undefined && raw.snr_db !== null ? Number(raw.snr_db) : null,
        realSamples: raw.real_samples ?? null,
        padded: Boolean(raw.padded),
    };
}

/**
 * Compute consistent header statistics across all mapped timeline tiles.
 * Guarantee: ai + genuine + skipped === total.
 */
export function computeTimelineStats(tiles) {
    const list = Array.isArray(tiles) ? tiles : [];
    let ai = 0;
    let genuine = 0;
    let silence = 0;
    let lowQuality = 0;
    const verdictDrivers = [];
    const activeMedianDrivers = [];

    for (const tile of list) {
        if (tile.status === "AI") {
            ai += 1;
        } else if (tile.status === "GENUINE") {
            genuine += 1;
        } else if (tile.status === "LOW_QUALITY") {
            lowQuality += 1;
        } else {
            silence += 1;
        }
        if (tile.contributedToVerdict) {
            verdictDrivers.push(tile.windowNumber);
            if (tile.inActiveMedian) {
                activeMedianDrivers.push(tile.windowNumber);
            }
        }
    }

    const skipped = silence + lowQuality;
    const activeList = activeMedianDrivers.length > 0 ? activeMedianDrivers : verdictDrivers;
    let verdictDriverSummary = "None yet";
    if (activeList.length === 1) {
        verdictDriverSummary = `#${activeList[0]}`;
    } else if (activeList.length > 1) {
        verdictDriverSummary = `#${activeList[0]}–#${activeList[activeList.length - 1]} (${verdictDrivers.length} scored)`;
    }

    return {
        total: list.length,
        ai,
        genuine,
        silence,
        lowQuality,
        skipped,
        verdictDriverCount: verdictDrivers.length,
        verdictDriverWindows: verdictDrivers,
        activeMedianWindows: activeMedianDrivers,
        verdictDriverSummary,
    };
}
