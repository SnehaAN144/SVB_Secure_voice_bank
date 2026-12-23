import test from "node:test";
import assert from "node:assert/strict";

import { getApiUrl, getWsUrl } from "./api.js";

test("getApiUrl normalizes leading slashes cleanly", () => {
    assert.equal(getApiUrl("/api/health"), "/api/health");
    assert.equal(getApiUrl("api/detect"), "/api/detect");
});

test("getWsUrl selects ws: on http and wss: on https with normalized paths", () => {
    globalThis.window = {
        location: { protocol: "http:", host: "127.0.0.1:5173" },
    };
    assert.equal(
        getWsUrl("/ws/live-detect"),
        "ws://127.0.0.1:5173/ws/live-detect"
    );
    assert.equal(
        getWsUrl("ws/callshield"),
        "ws://127.0.0.1:5173/ws/callshield"
    );

    globalThis.window = {
        location: { protocol: "https:", host: "securevoicebank.example" },
    };
    assert.equal(
        getWsUrl("/ws/live-detect"),
        "wss://securevoicebank.example/ws/live-detect"
    );
});
