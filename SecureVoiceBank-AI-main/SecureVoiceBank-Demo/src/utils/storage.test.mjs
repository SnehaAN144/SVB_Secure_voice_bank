import test from "node:test";
import assert from "node:assert/strict";

import {
    getStorageItem,
    removeStorageItem,
    setStorageItem,
} from "./storage.js";

function createMemoryStorage(initial = {}) {
    const map = new Map(Object.entries(initial));
    return {
        getItem(key) {
            return map.has(key) ? map.get(key) : null;
        },
        setItem(key, value) {
            map.set(key, String(value));
        },
        removeItem(key) {
            map.delete(key);
        },
        _map: map,
    };
}

test("getStorageItem returns current key when present and ignores legacy key", () => {
    const store = createMemoryStorage({
        securevoicebank_auth: "true",
        vigil_auth: "false",
    });
    assert.equal(getStorageItem("securevoicebank_auth", store), "true");
});

test("getStorageItem migrates legacy vigil_* key into securevoicebank_* key", () => {
    const store = createMemoryStorage({
        vigil_user_email: "alice@example.com",
    });
    const value = getStorageItem("securevoicebank_user_email", store);
    assert.equal(value, "alice@example.com");
    assert.equal(store.getItem("securevoicebank_user_email"), "alice@example.com");
});

test("getStorageItem still returns legacy value when setItem throws quota error", () => {
    const store = {
        getItem(key) {
            return key === "vigil_settings" ? '{"autoSaveHistory":false}' : null;
        },
        setItem() {
            throw new Error("QuotaExceededError");
        },
        removeItem() {},
    };
    assert.equal(
        getStorageItem("securevoicebank_settings", store),
        '{"autoSaveHistory":false}'
    );
});

test("getStorageItem returns null for unknown or missing keys", () => {
    const store = createMemoryStorage();
    assert.equal(getStorageItem("nonexistent_key", store), null);
    assert.equal(getStorageItem("securevoicebank_account", store), null);
});

test("setStorageItem writes value and removeStorageItem removes both current and legacy keys", () => {
    const store = createMemoryStorage({
        vigil_detection_history: "[]",
    });
    setStorageItem("securevoicebank_detection_history", '[{"id":1}]', store);
    assert.equal(
        store.getItem("securevoicebank_detection_history"),
        '[{"id":1}]'
    );

    removeStorageItem("securevoicebank_detection_history", store);
    assert.equal(store.getItem("securevoicebank_detection_history"), null);
    assert.equal(store.getItem("vigil_detection_history"), null);
});
