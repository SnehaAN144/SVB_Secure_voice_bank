import test from "node:test";
import assert from "node:assert/strict";

import {
    clearHistory,
    getHistory,
    isConfidenceVisible,
    isHistoryAutoSaveEnabled,
    saveHistory,
} from "./history.js";

function installMockWindow(initial = {}) {
    const map = new Map(Object.entries(initial));
    const events = [];
    globalThis.window = {
        localStorage: {
            getItem(k) {
                return map.has(k) ? map.get(k) : null;
            },
            setItem(k, v) {
                map.set(k, String(v));
            },
            removeItem(k) {
                map.delete(k);
            },
        },
        dispatchEvent(ev) {
            events.push(ev.type);
        },
    };
    return { map, events };
}

test("getHistory returns empty list when storage is empty, malformed JSON, or non-array", () => {
    installMockWindow();
    assert.deepEqual(getHistory(), []);

    installMockWindow({ securevoicebank_detection_history: "{not valid json" });
    assert.deepEqual(getHistory(), []);

    installMockWindow({ securevoicebank_detection_history: '{"not":"an array"}' });
    assert.deepEqual(getHistory(), []);

    installMockWindow({
        securevoicebank_detection_history: JSON.stringify([null, "bad", { id: 1, verdict: "AI" }]),
    });
    assert.equal(getHistory().length, 1);
});

test("saveHistory prepends entries, assigns id/timestamp, and dispatches update event", () => {
    const { events } = installMockWindow();
    const first = saveHistory({ source: "Audio Upload", verdict: "GENUINE", confidence: 92.4 });
    const second = saveHistory({ source: "Live Voice", verdict: "AI", confidence: 88.1 });

    assert.ok(first.id);
    assert.ok(first.timestamp);
    const items = getHistory();
    assert.equal(items.length, 2);
    assert.equal(items[0].verdict, second.verdict);
    assert.equal(items[1].verdict, first.verdict);
    assert.deepEqual(events, [
        "securevoicebank-history-updated",
        "securevoicebank-history-updated",
    ]);
});

test("clearHistory removes stored records and dispatches update event", () => {
    const { events } = installMockWindow();
    saveHistory({ source: "Live Voice", verdict: "GENUINE" });
    assert.equal(getHistory().length, 1);

    clearHistory();
    assert.deepEqual(getHistory(), []);
    assert.equal(events.at(-1), "securevoicebank-history-updated");
});

test("settings flags default to true and respect explicit false values", () => {
    installMockWindow();
    assert.equal(isHistoryAutoSaveEnabled(), true);
    assert.equal(isConfidenceVisible(), true);

    installMockWindow({
        securevoicebank_settings: JSON.stringify({
            autoSaveHistory: false,
            showConfidence: false,
        }),
    });
    assert.equal(isHistoryAutoSaveEnabled(), false);
    assert.equal(isConfidenceVisible(), false);

    // Corrupted settings fall back safely to true
    installMockWindow({ securevoicebank_settings: "corrupt-json" });
    assert.equal(isHistoryAutoSaveEnabled(), true);
    assert.equal(isConfidenceVisible(), true);
});
