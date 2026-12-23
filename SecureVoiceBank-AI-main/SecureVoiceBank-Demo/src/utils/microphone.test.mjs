import test from "node:test";
import assert from "node:assert/strict";

import {
    detectFeedbackRisk,
    formatMicrophoneError,
    getSavedMicDeviceId,
    getSavedNoiseFloorDbfs,
    inspectMicrophoneDSP,
    saveMicDeviceId,
    saveNoiseFloorDbfs,
} from "./microphone.js";

function installMockStorage() {
    const map = new Map();
    globalThis.window = {
        localStorage: {
            getItem: (k) => (map.has(k) ? map.get(k) : null),
            setItem: (k, v) => map.set(k, String(v)),
            removeItem: (k) => map.delete(k),
        },
    };
}

test("microphone device ID and calibrated noise floor persist cleanly", () => {
    installMockStorage();
    assert.equal(getSavedMicDeviceId(), "");
    saveMicDeviceId("usb-mic-1");
    assert.equal(getSavedMicDeviceId(), "usb-mic-1");
    saveMicDeviceId("");
    assert.equal(getSavedMicDeviceId(), "");

    assert.equal(getSavedNoiseFloorDbfs(), null);
    saveNoiseFloorDbfs(-52.376);
    assert.equal(getSavedNoiseFloorDbfs(), -52.38);
    saveNoiseFloorDbfs(null);
    assert.equal(getSavedNoiseFloorDbfs(), null);
});

test("inspectMicrophoneDSP flags unexpected active browser DSP and stays clean when all off", () => {
    const makeStream = (settings, label = "USB Mic") => ({
        getAudioTracks: () => [{ label, getSettings: () => settings }],
    });

    const clean = inspectMicrophoneDSP(
        makeStream({
            sampleRate: 48000,
            channelCount: 1,
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: false,
        })
    );
    assert.equal(clean.warning, null);
    assert.equal(clean.label, "USB Mic");

    const dirty = inspectMicrophoneDSP(
        makeStream({
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: false,
        })
    );
    assert.match(dirty.warning, /echoCancellation/);
    assert.match(dirty.warning, /noiseSuppression/);
});

test("detectFeedbackRisk warns when mic shares groupId with built-in speakers", () => {
    const stream = {
        getAudioTracks: () => [
            { getSettings: () => ({ groupId: "grp-laptop-1" }) },
        ],
    };
    const res = detectFeedbackRisk(stream, [
        { deviceId: "out-1", groupId: "grp-laptop-1", label: "Realtek Speakers" },
    ]);
    assert.match(res.sameDeviceWarning, /share the same audio device/i);

    const headphones = detectFeedbackRisk(stream, [
        { deviceId: "out-2", groupId: "grp-laptop-1", label: "USB Headset Headphones" },
    ]);
    assert.equal(headphones.sameDeviceWarning, null);
});

test("formatMicrophoneError maps standard DOMException names to actionable guidance", () => {
    const denied = formatMicrophoneError({
        name: "NotAllowedError",
        message: "Permission dismissed",
    });
    assert.match(denied.message, /Microphone blocked/i);
    assert.equal(denied.technicalDetails, "NotAllowedError: Permission dismissed");

    const notFound = formatMicrophoneError({ name: "NotFoundError" });
    assert.match(notFound.message, /No microphone found/i);

    const busy = formatMicrophoneError({ name: "NotReadableError" });
    assert.match(busy.message, /in use by another app/i);

    const over = formatMicrophoneError({ name: "OverconstrainedError" });
    assert.match(over.message, /does not support the requested audio settings/i);

    const fallback = formatMicrophoneError(null);
    assert.equal(fallback.errorName, "UnknownError");
    assert.match(fallback.message, /could not be started/i);
});
