export const PREFERRED_MIC_STORAGE_KEY = "svb_preferred_mic_device_id";
export const NOISE_FLOOR_STORAGE_KEY = "svb_calibrated_noise_floor_dbfs";

export const RAW_DETECTION_DSP_CONSTRAINTS = {
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false,
};

export const DEFAULT_AUDIO_CONSTRAINTS = {
    channelCount: { ideal: 1 },
    sampleRate: { ideal: 48000 },
    ...RAW_DETECTION_DSP_CONSTRAINTS,
};

export function getSavedMicDeviceId() {
    try {
        return window?.localStorage?.getItem(PREFERRED_MIC_STORAGE_KEY) || "";
    } catch {
        return "";
    }
}

export function saveMicDeviceId(deviceId) {
    try {
        if (!window?.localStorage) return;
        if (deviceId) {
            window.localStorage.setItem(PREFERRED_MIC_STORAGE_KEY, deviceId);
        } else {
            window.localStorage.removeItem(PREFERRED_MIC_STORAGE_KEY);
        }
    } catch {
        // Ignore storage errors
    }
}

export function getSavedNoiseFloorDbfs() {
    try {
        const raw = window?.localStorage?.getItem(NOISE_FLOOR_STORAGE_KEY);
        if (raw === null || raw === "") return null;
        const val = Number(raw);
        return Number.isFinite(val) ? val : null;
    } catch {
        return null;
    }
}

export function saveNoiseFloorDbfs(value) {
    try {
        if (!window?.localStorage) return;
        if (value === null || value === undefined || !Number.isFinite(Number(value))) {
            window.localStorage.removeItem(NOISE_FLOOR_STORAGE_KEY);
        } else {
            window.localStorage.setItem(NOISE_FLOOR_STORAGE_KEY, String(Number(value).toFixed(2)));
        }
    } catch {
        // Ignore storage errors
    }
}

export async function listAudioDevices() {
    if (!navigator?.mediaDevices?.enumerateDevices) {
        return { inputs: [], outputs: [] };
    }
    try {
        const all = await navigator.mediaDevices.enumerateDevices();
        const inputs = all
            .filter((d) => d.kind === "audioinput")
            .map((d, idx) => ({
                deviceId: d.deviceId,
                groupId: d.groupId || "",
                label: d.label || `Microphone ${idx + 1}`,
            }));
        const outputs = all
            .filter((d) => d.kind === "audiooutput")
            .map((d, idx) => ({
                deviceId: d.deviceId,
                groupId: d.groupId || "",
                label: d.label || `Speaker ${idx + 1}`,
            }));
        return { inputs, outputs };
    } catch {
        return { inputs: [], outputs: [] };
    }
}

/**
 * Request raw, high-sample-rate microphone capture while keeping DSP flags
 * explicitly disabled across OverconstrainedError fallbacks.
 */
export async function requestMicrophoneStream(options = {}) {
    if (!navigator?.mediaDevices?.getUserMedia) {
        const unsupported = new Error(
            "navigator.mediaDevices.getUserMedia is not available in this browser context."
        );
        unsupported.name = "NotSupportedError";
        throw unsupported;
    }

    // Backwards-compatible call signature: allow passing a raw constraints object directly
    let deviceId = "";
    let dsp = RAW_DETECTION_DSP_CONSTRAINTS;
    let customConstraints = null;

    if (
        options &&
        typeof options === "object" &&
        ("echoCancellation" in options || "channelCount" in options || "noiseSuppression" in options)
    ) {
        customConstraints = options;
        dsp = {
            echoCancellation: Boolean(options.echoCancellation ?? false),
            noiseSuppression: Boolean(options.noiseSuppression ?? false),
            autoGainControl: Boolean(options.autoGainControl ?? false),
        };
    } else if (options && typeof options === "object") {
        deviceId = options.deviceId || "";
        if (options.dsp && typeof options.dsp === "object") {
            dsp = {
                echoCancellation: Boolean(options.dsp.echoCancellation ?? false),
                noiseSuppression: Boolean(options.dsp.noiseSuppression ?? false),
                autoGainControl: Boolean(options.dsp.autoGainControl ?? false),
            };
        }
    }

    const primary = customConstraints || {
        channelCount: { ideal: 1 },
        sampleRate: { ideal: 48000 },
        ...dsp,
        ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
    };

    // Ordered fallback chain that NEVER silently turns on browser DSP unless every DSP-off attempt fails
    const attempts = [primary];
    if (deviceId) {
        attempts.push({ deviceId: { ideal: deviceId }, ...dsp });
    }
    attempts.push({ ...dsp });
    attempts.push(true);

    let lastError = null;
    for (let i = 0; i < attempts.length; i++) {
        try {
            return await navigator.mediaDevices.getUserMedia({
                audio: attempts[i],
                video: false,
            });
        } catch (err) {
            lastError = err;
            const isConstraintErr =
                err?.name === "OverconstrainedError" ||
                err?.name === "ConstraintNotSatisfiedError" ||
                (i === 0 && deviceId && err?.name === "NotFoundError");
            if (!isConstraintErr) {
                throw err;
            }
        }
    }
    throw lastError;
}

export function inspectMicrophoneDSP(stream, expectedDsp = RAW_DETECTION_DSP_CONSTRAINTS) {
    const track = stream?.getAudioTracks?.()[0];
    if (!track || typeof track.getSettings !== "function") {
        return { settings: null, label: "", warning: null };
    }
    const settings = track.getSettings();
    const enabledUnexpected = [];
    if (settings.echoCancellation === true && !expectedDsp.echoCancellation) {
        enabledUnexpected.push("echoCancellation");
    }
    if (settings.noiseSuppression === true && !expectedDsp.noiseSuppression) {
        enabledUnexpected.push("noiseSuppression");
    }
    if (settings.autoGainControl === true && !expectedDsp.autoGainControl) {
        enabledUnexpected.push("autoGainControl");
    }

    const warning =
        enabledUnexpected.length > 0
            ? `Browser/OS audio processing remained active (${enabledUnexpected.join(", ")}), which can degrade anti-spoofing accuracy.`
            : null;

    return { settings, label: track.label || "", warning };
}

/**
 * Detect acoustic feedback / speaker-bleed risks:
 *  1) Active page <audio>/<video> elements playing into the mic
 *  2) Input mic sharing the exact same hardware groupId as output speakers
 */
export function detectFeedbackRisk(stream, outputDevices = []) {
    const warnings = [];
    const track = stream?.getAudioTracks?.()[0];
    const settings = track?.getSettings?.() || {};
    const inGroup = settings.groupId || "";

    // Check if any media element on the current page is actively playing
    let pageAudioPausedCount = 0;
    try {
        const mediaEls = document.querySelectorAll("audio, video");
        mediaEls.forEach((el) => {
            if (!el.paused && !el.muted && el.volume > 0) {
                el.pause();
                pageAudioPausedCount += 1;
            }
        });
    } catch {
        // Ignore DOM query issues
    }
    if (pageAudioPausedCount > 0) {
        warnings.push("Paused active page audio playback to prevent microphone feedback loop.");
    }

    // Check same-chassis mic + speaker pairing via groupId
    if (inGroup && Array.isArray(outputDevices) && outputDevices.length > 0) {
        const matchedSpeaker = outputDevices.find(
            (d) =>
                d.groupId &&
                d.groupId === inGroup &&
                !/headphone|headset|earbud|airpod/i.test(d.label || "")
        );
        if (matchedSpeaker) {
            warnings.push(
                "Microphone and built-in speakers share the same audio device. Use headphones for human tests or moderate speaker volume for AI playback tests to avoid echo/feedback."
            );
        }
    }

    return {
        sameDeviceWarning: warnings.length > 0 ? warnings.join(" ") : null,
        pageAudioPausedCount,
    };
}

/**
 * Measure 2-second quiet room ambient noise floor on the selected microphone.
 */
export async function measureAmbientNoiseFloor(deviceId = "", durationMs = 2000) {
    const stream = await requestMicrophoneStream({ deviceId });
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ac = new AudioCtx();
    try {
        if (ac.state === "suspended") {
            await ac.resume();
        }
        const source = ac.createMediaStreamSource(stream);
        const analyser = ac.createAnalyser();
        analyser.fftSize = 2048;
        source.connect(analyser);

        const buf = new Float32Array(analyser.fftSize);
        let sumSq = 0;
        let peak = 0;
        let total = 0;
        let clipped = 0;

        const t0 = performance.now();
        while (performance.now() - t0 < durationMs) {
            analyser.getFloatTimeDomainData(buf);
            for (let i = 0; i < buf.length; i++) {
                const v = buf[i];
                sumSq += v * v;
                const a = Math.abs(v);
                if (a > peak) peak = a;
                if (a >= 0.985) clipped++;
            }
            total += buf.length;
            await new Promise((r) => setTimeout(r, 60));
        }

        const rms = Math.sqrt(sumSq / Math.max(1, total));
        const rmsDbfs = Math.max(-100, 20 * Math.log10(Math.max(rms, 1e-12)));
        const peakDbfs = Math.max(-100, 20 * Math.log10(Math.max(peak, 1e-12)));
        const status =
            rmsDbfs <= -48
                ? "Quiet room (ideal)"
                : rmsDbfs <= -36
                    ? "Moderate ambient noise"
                    : "Noisy room — move to a quieter space or closer to the mic";

        return {
            rmsDbfs: Number(rmsDbfs.toFixed(1)),
            peakDbfs: Number(peakDbfs.toFixed(1)),
            clippingRate: Number((clipped / Math.max(1, total)).toFixed(5)),
            status,
            settings: stream.getAudioTracks()[0]?.getSettings?.() || null,
        };
    } finally {
        stream.getTracks().forEach((t) => t.stop());
        ac.close().catch(() => {});
    }
}

export function formatMicrophoneError(error) {
    const errorName = error?.name || "UnknownError";
    const rawMessage = error?.message || "";
    const technicalDetails = rawMessage
        ? `${errorName}: ${rawMessage}`
        : errorName;

    switch (errorName) {
        case "NotFoundError":
        case "DevicesNotFoundError":
            return {
                message:
                    "No microphone found. Connect one or enable it in system sound settings, then Retry.",
                errorName,
                technicalDetails,
            };

        case "NotAllowedError":
        case "PermissionDeniedError":
            return {
                message:
                    "Microphone blocked. Allow it in the browser address-bar lock icon and system privacy settings, then Retry.",
                errorName,
                technicalDetails,
            };

        case "NotReadableError":
        case "TrackStartError":
            return {
                message:
                    "Microphone is in use by another app. Close it and Retry.",
                errorName,
                technicalDetails,
            };

        case "OverconstrainedError":
        case "ConstraintNotSatisfiedError":
            return {
                message:
                    "Microphone does not support the requested audio settings. Check your device and Retry.",
                errorName,
                technicalDetails,
            };

        default:
            return {
                message:
                    "Microphone could not be started. Check your audio device settings, then Retry.",
                errorName,
                technicalDetails,
            };
    }
}
