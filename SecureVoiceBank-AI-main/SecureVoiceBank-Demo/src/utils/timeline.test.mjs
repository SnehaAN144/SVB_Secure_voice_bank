import test from "node:test";
import assert from "node:assert/strict";

import {
    clampPercent,
    computeTimelineStats,
    formatCollectingMessage,
    formatScorePercent,
    formatWindowNumber,
    formatWindowSpan,
    mapWindowToTile,
} from "./timeline.js";

test("clampPercent and formatScorePercent strictly clamp to [0, 100] and reject invalid inputs", () => {
    assert.equal(clampPercent(60.03), 60.03);
    assert.equal(clampPercent(0), 0);
    assert.equal(clampPercent(100), 100);
    assert.equal(clampPercent(-12.5), 0);
    assert.equal(clampPercent(160.03), 100);
    assert.equal(clampPercent(1079.02), 100);
    assert.equal(clampPercent(1415.81), 100);
    assert.equal(clampPercent(NaN), null);
    assert.equal(clampPercent(Infinity), null);
    assert.equal(clampPercent(null), null);
    assert.equal(clampPercent(undefined), null);

    assert.equal(formatScorePercent(60.03), "60.03%");
    assert.equal(formatScorePercent(160.03), "100.00%");
    assert.equal(formatScorePercent(-5), "0.00%");
    assert.equal(formatScorePercent(null), "—");
    assert.equal(formatScorePercent(undefined), "—");
});

test("formatWindowSpan displays exact start-end audio spans like 0.0-4.0s and 1.0-5.0s", () => {
    assert.equal(formatWindowSpan(0.0, 4.0375), "0.0-4.0s");
    assert.equal(formatWindowSpan(1.0, 5.0375), "1.0-5.0s");
    assert.equal(formatWindowSpan(2.0, 6.0375), "2.0-6.0s");
    assert.equal(formatWindowSpan(13.0, 17.0375), "13.0-17.0s");
    assert.equal(formatWindowSpan(-1.0, 3.0), "0.0-3.0s");
});

test("mapWindowToTile keeps window index separate from score (prevents 160.03% / 1079.02% bug)", () => {
    const t1 = mapWindowToTile(
        {
            window: 1,
            start: 0.0,
            end: 4.04,
            ai_probability: 60.03,
            quality_score: 98.0,
            quality_weight: 1.0,
            quality_reason: "OK",
            contributed_to_verdict: true,
            in_active_median: true,
        },
        31.2
    );
    assert.equal(t1.windowLabel, "#1");
    assert.equal(t1.scoreLabel, "60.03%");
    assert.notEqual(t1.scoreLabel, "160.03%");
    assert.equal(t1.spanLabel, "0.0-4.0s");
    assert.equal(t1.status, "AI");
    assert.equal(t1.statusLabel, "AI");
    assert.equal(t1.reasonBadge, null);
    assert.equal(t1.contributedToVerdict, true);

    const t10 = mapWindowToTile(
        {
            window: 10,
            start: 9.0,
            end: 13.04,
            ai_probability: 79.02,
            quality_score: 64.0,
            quality_weight: 0.55,
            quality_reason: "NOISY",
            down_weighted: true,
            contributed_to_verdict: true,
            in_active_median: true,
        },
        31.2
    );
    assert.equal(t10.windowLabel, "#10");
    assert.equal(t10.scoreLabel, "79.02%");
    assert.notEqual(t10.scoreLabel, "1079.02%");
    assert.equal(t10.spanLabel, "9.0-13.0s");
    assert.equal(t10.downWeighted, true);
    assert.equal(t10.reasonBadge, "NOISY");

    const t14 = mapWindowToTile(
        {
            window: 14,
            start: 13.0,
            end: 17.04,
            ai_probability: 15.81,
            quality_score: 96.0,
            quality_weight: 1.0,
            quality_reason: "OK",
            contributed_to_verdict: true,
            in_active_median: true,
        },
        31.2
    );
    assert.equal(t14.windowLabel, "#14");
    assert.equal(t14.scoreLabel, "15.81%");
    assert.equal(t14.spanLabel, "13.0-17.0s");
    assert.equal(t14.status, "GENUINE");
    assert.equal(t14.statusLabel, "Genuine");

    // Out-of-bounds value from malformed payload still strictly clamped
    const tBad = mapWindowToTile({ window: 3, start: 2.0, end: 6.04, ai_probability: 271.54 }, 31.2);
    assert.equal(tBad.scoreLabel, "100.00%");
    assert.equal(tBad.clampedScore, 100);
});

test("mapWindowToTile handles Silence (low-speech) and Low quality (gated) skipped windows", () => {
    const tSil = mapWindowToTile(
        {
            window: 2,
            start: 1.0,
            end: 5.04,
            skipped: true,
            status: "SILENCE",
            skip_reason: "LOW_SPEECH",
            ai_probability: null,
            quality_reason: "NO_SPEECH",
            quality_weight: 0.0,
            contributed_to_verdict: false,
        },
        31.2
    );
    assert.equal(tSil.status, "SILENCE");
    assert.equal(tSil.statusLabel, "Silence");
    assert.equal(tSil.scoreLabel, "—");
    assert.equal(tSil.spanLabel, "1.0-5.0s");
    assert.equal(tSil.reasonBadge, "LOW_SPEECH");
    assert.equal(tSil.contributedToVerdict, false);

    const tLowQ = mapWindowToTile(
        {
            window: 3,
            start: 2.0,
            end: 6.04,
            skipped: true,
            status: "LOW_QUALITY",
            skip_reason: "CLIPPING",
            ai_probability: null,
            quality_reason: "CLIPPING",
            quality_weight: 0.0,
            contributed_to_verdict: false,
        },
        31.2
    );
    assert.equal(tLowQ.status, "LOW_QUALITY");
    assert.equal(tLowQ.statusLabel, "Low quality");
    assert.equal(tLowQ.scoreLabel, "—");
    assert.equal(tLowQ.reasonBadge, "CLIPPING");
    assert.equal(tLowQ.contributedToVerdict, false);
});

test("computeTimelineStats keeps total === ai + genuine + skipped and identifies verdict drivers", () => {
    const tiles = [
        mapWindowToTile({ window: 1, start: 0, end: 4.04, ai_probability: 12.5, contributed_to_verdict: true, in_active_median: true }, 31.2),
        mapWindowToTile({ window: 2, start: 1, end: 5.04, skipped: true, status: "SILENCE", skip_reason: "LOW_SPEECH", contributed_to_verdict: false }, 31.2),
        mapWindowToTile({ window: 3, start: 2, end: 6.04, skipped: true, status: "LOW_QUALITY", skip_reason: "CLIPPING", contributed_to_verdict: false }, 31.2),
        mapWindowToTile({ window: 4, start: 3, end: 7.04, ai_probability: 75.4, quality_reason: "NOISY", quality_weight: 0.6, contributed_to_verdict: true, in_active_median: true }, 31.2),
        mapWindowToTile({ window: 5, start: 4, end: 8.04, ai_probability: 18.0, contributed_to_verdict: true, in_active_median: true }, 31.2),
    ];
    const stats = computeTimelineStats(tiles);
    assert.equal(stats.total, 5);
    assert.equal(stats.ai, 1);
    assert.equal(stats.genuine, 2);
    assert.equal(stats.silence, 1);
    assert.equal(stats.lowQuality, 1);
    assert.equal(stats.skipped, 2);
    assert.equal(stats.ai + stats.genuine + stats.skipped, stats.total);
    assert.equal(stats.verdictDriverCount, 3);
    assert.deepEqual(stats.verdictDriverWindows, [1, 4, 5]);
    assert.equal(stats.verdictDriverSummary, "#1–#5 (3 scored)");
});

test("formatCollectingMessage and formatWindowNumber", () => {
    assert.equal(formatCollectingMessage(0.0), "Collecting audio (0.0 / 4.0 s)");
    assert.equal(formatCollectingMessage(2.46), "Collecting audio (2.5 / 4.0 s)");
    assert.equal(formatCollectingMessage(4.5), "Collecting audio (4.0 / 4.0 s)");
    assert.equal(formatWindowNumber(14), "#14");
});
