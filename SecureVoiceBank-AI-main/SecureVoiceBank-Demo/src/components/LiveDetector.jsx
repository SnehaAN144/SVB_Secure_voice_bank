import { useEffect, useRef, useState } from "react";
import {
    saveHistory,
    isHistoryAutoSaveEnabled,
    isConfidenceVisible,
} from "../utils/history";
import { getWsUrl } from "../utils/api";
import {
    RAW_DETECTION_DSP_CONSTRAINTS,
    requestMicrophoneStream,
    inspectMicrophoneDSP,
    detectFeedbackRisk,
    listAudioDevices,
    measureAmbientNoiseFloor,
    getSavedMicDeviceId,
    saveMicDeviceId,
    getSavedNoiseFloorDbfs,
    saveNoiseFloorDbfs,
    formatMicrophoneError,
} from "../utils/microphone";
import {
    clampPercent,
    computeTimelineStats,
    formatCollectingMessage,
    formatScorePercent,
    mapWindowToTile,
    MODEL_WINDOW_SECONDS,
} from "../utils/timeline";
import pcmWorkletUrl from "../pcm-recorder-worklet.js?url";
import {
    Mic,
    MicOff,
    Activity,
    ShieldCheck,
    ShieldAlert,
    LoaderCircle,
    SlidersHorizontal,
    Volume2,
    AlertTriangle,
} from "lucide-react";

const MAX_RECONNECT_ATTEMPTS = 5;
const WATCHDOG_PING_MS = 15000;
const MAX_PENDING_PCM_FRAMES = 40; // bounded ~10s frame buffer during brief WS reconnect

const SVB_HEADER_BYTES = 16;
const SVB_FLAG_FLUSHED = 0x01;

function packSvbPcmFrame(float32Samples, seq, sampleRate, channels, flushed = false) {
    const samples =
        float32Samples instanceof Float32Array
            ? float32Samples
            : new Float32Array(float32Samples);
    const out = new ArrayBuffer(SVB_HEADER_BYTES + samples.byteLength);
    const view = new DataView(out);
    // Magic "SVB1"
    view.setUint8(0, 0x53); // S
    view.setUint8(1, 0x56); // V
    view.setUint8(2, 0x42); // B
    view.setUint8(3, 0x31); // 1
    view.setUint32(4, seq >>> 0, true);
    view.setUint32(8, Math.round(sampleRate) >>> 0, true);
    view.setUint16(12, Math.max(1, channels) & 0xffff, true);
    view.setUint16(14, flushed ? SVB_FLAG_FLUSHED : 0, true);
    new Float32Array(out, SVB_HEADER_BYTES).set(samples);
    return out;
}

function dbfsToMeterPercent(dbfs) {
    if (!Number.isFinite(dbfs) || dbfs <= -60) return 0;
    return Math.min(100, Math.max(0, Math.round(((dbfs + 60) / 60) * 100)));
}

const QUALITY_BADGE_LABELS = {
    OK: "GOOD QUALITY",
    TOO_QUIET: "TOO QUIET",
    CLIPPING: "CLIPPING",
    NOISY: "TOO NOISY",
    NO_SPEECH: "NO SPEECH",
    MUSIC_OR_NON_SPEECH: "NON-SPEECH SOUND",
    ECHO: "ROOM ECHO",
    BAND_LIMITED: "BAND-LIMITED",
};

function LiveDetector({ embedded = false } = {}) {
    const [isRecording, setIsRecording] = useState(false);
    const [isAnalyzing, setIsAnalyzing] = useState(false);
    const [error, setError] = useState(null);
    const [errorDetails, setErrorDetails] = useState(null);
    const [notice, setNotice] = useState(null);
    const [feedbackWarning, setFeedbackWarning] = useState(null);

    // Calibrated real-time level metering (dBFS)
    const [levelDbfs, setLevelDbfs] = useState(-60);
    const [peakDbfs, setPeakDbfs] = useState(-60);
    const [isClippingNow, setIsClippingNow] = useState(false);

    // Microphone setup & calibration state
    const [inputDevices, setInputDevices] = useState([]);
    const [outputDevices, setOutputDevices] = useState([]);
    const [selectedDeviceId, setSelectedDeviceId] = useState(() => getSavedMicDeviceId());
    const [showSetup, setShowSetup] = useState(true);
    const [isMeasuringNoise, setIsMeasuringNoise] = useState(false);
    const [ambientNoiseDbfs, setAmbientNoiseDbfs] = useState(() => getSavedNoiseFloorDbfs());
    const [ambientNoiseStatus, setAmbientNoiseStatus] = useState(null);
    const [grantedSettings, setGrantedSettings] = useState(null);
    const [activeDeviceLabel, setActiveDeviceLabel] = useState("");

    // Live detection + backend capture quality telemetry
    const [detectionResult, setDetectionResult] = useState(null);
    const [detectionHistory, setDetectionHistory] = useState([]);
    const [voiceStatus, setVoiceStatus] = useState("standby"); // standby | listening | uncertain | speech | silence
    const [voicedSeconds, setVoicedSeconds] = useState(0);
    const [minVoicedSeconds, setMinVoicedSeconds] = useState(3.0);
    const [collectedSeconds, setCollectedSeconds] = useState(0);
    const [requiredSeconds, setRequiredSeconds] = useState(MODEL_WINDOW_SECONDS);
    const [liveHopSeconds, setLiveHopSeconds] = useState(1.0);
    const [listeningStage, setListeningStage] = useState("COLLECTING_AUDIO");
    const [liveQuality, setLiveQuality] = useState(null);
    const [transportStats, setTransportStats] = useState({ frames_received: 0, frames_dropped: 0, rejected_windows: 0, skipped_speech_windows: 0 });
    const [listeningReason, setListeningReason] = useState(null);

    const streamRef = useRef(null);
    const audioContextRef = useRef(null);
    const sourceNodeRef = useRef(null);
    const pcmWorkletRef = useRef(null);
    const silentGainRef = useRef(null);
    const analyserRef = useRef(null);
    const animationRef = useRef(null);

    const wsRef = useRef(null);
    const wsConfiguredRef = useRef(false);
    const pendingPcmRef = useRef([]);
    const reconnectTimerRef = useRef(null);
    const reconnectAttemptsRef = useRef(0);
    const watchdogTimerRef = useRef(null);
    const stopTimerRef = useRef(null);

    const timelineRef = useRef(null);
    const sessionStartRef = useRef(null);
    const sessionIdRef = useRef(0);
    const recordingActiveRef = useRef(false);
    const latestDetectionRef = useRef(null);
    const latestHistoryRef = useRef([]);
    const sessionSavedRef = useRef(false);
    const sampleRateRef = useRef(48000);
    const channelCountRef = useRef(1);
    const grantedSettingsRef = useRef(null);
    const deviceLabelRef = useRef("");
    const ambientNoiseRef = useRef(ambientNoiseDbfs);
    const selectedDeviceRef = useRef(selectedDeviceId);
    const outputDevicesRef = useRef([]);
    const expectedDspRef = useRef(RAW_DETECTION_DSP_CONSTRAINTS);

    useEffect(() => {
        ambientNoiseRef.current = ambientNoiseDbfs;
    }, [ambientNoiseDbfs]);

    useEffect(() => {
        selectedDeviceRef.current = selectedDeviceId;
    }, [selectedDeviceId]);

    const refreshDevices = async () => {
        const { inputs, outputs } = await listAudioDevices();
        setInputDevices(inputs);
        setOutputDevices(outputs);
        outputDevicesRef.current = outputs;

        // If saved device no longer exists, fall back cleanly to default
        if (
            selectedDeviceRef.current &&
            inputs.length > 0 &&
            !inputs.some((d) => d.deviceId === selectedDeviceRef.current)
        ) {
            setSelectedDeviceId("");
            saveMicDeviceId("");
        }
        return { inputs, outputs };
    };

    const handleDeviceSelect = (event) => {
        const id = event.target.value;
        setSelectedDeviceId(id);
        saveMicDeviceId(id);
        if (recordingActiveRef.current) {
            restartAudioInput(sessionIdRef.current, id);
        }
    };

    const handleMeasureNoiseFloor = async () => {
        if (isMeasuringNoise || isRecording) return;
        setIsMeasuringNoise(true);
        setError(null);
        setAmbientNoiseStatus("Stay quiet for 2 seconds...");
        try {
            const res = await measureAmbientNoiseFloor(selectedDeviceRef.current, 2000);
            setAmbientNoiseDbfs(res.rmsDbfs);
            saveNoiseFloorDbfs(res.rmsDbfs);
            setAmbientNoiseStatus(`${res.rmsDbfs} dBFS — ${res.status}`);
            if (res.settings) {
                setGrantedSettings(res.settings);
            }
            await refreshDevices();
        } catch (err) {
            const formatted = formatMicrophoneError(err);
            setError(formatted.message);
            setErrorDetails(formatted.technicalDetails);
            setAmbientNoiseStatus(null);
        } finally {
            setIsMeasuringNoise(false);
        }
    };

    const clearTimers = () => {
        if (reconnectTimerRef.current) {
            clearTimeout(reconnectTimerRef.current);
            reconnectTimerRef.current = null;
        }
        if (watchdogTimerRef.current) {
            clearInterval(watchdogTimerRef.current);
            watchdogTimerRef.current = null;
        }
        if (stopTimerRef.current) {
            clearTimeout(stopTimerRef.current);
            stopTimerRef.current = null;
        }
    };

    const teardownAudioGraph = () => {
        if (animationRef.current) {
            cancelAnimationFrame(animationRef.current);
            animationRef.current = null;
        }
        if (pcmWorkletRef.current) {
            try {
                pcmWorkletRef.current.port.onmessage = null;
                pcmWorkletRef.current.port.postMessage("reset");
                pcmWorkletRef.current.disconnect();
            } catch {
                // Ignore disconnect errors
            }
            pcmWorkletRef.current = null;
        }
        if (sourceNodeRef.current) {
            try {
                sourceNodeRef.current.disconnect();
            } catch {
                // Ignore
            }
            sourceNodeRef.current = null;
        }
        if (silentGainRef.current) {
            try {
                silentGainRef.current.disconnect();
            } catch {
                // Ignore
            }
            silentGainRef.current = null;
        }
        analyserRef.current = null;
        if (streamRef.current) {
            streamRef.current.getTracks().forEach((track) => {
                track.onended = null;
                track.stop();
            });
            streamRef.current = null;
        }
        if (audioContextRef.current) {
            const ac = audioContextRef.current;
            audioContextRef.current = null;
            ac.close().catch(() => {});
        }
    };

    const closeWebSocket = () => {
        if (wsRef.current) {
            const ws = wsRef.current;
            wsRef.current = null;
            wsConfiguredRef.current = false;
            try {
                ws.onopen = null;
                ws.onmessage = null;
                ws.onerror = null;
                ws.onclose = null;
                if (
                    ws.readyState === WebSocket.OPEN ||
                    ws.readyState === WebSocket.CONNECTING
                ) {
                    ws.close();
                }
            } catch {
                // Ignore
            }
        }
    };

    const finalizeSessionHistory = (finalDetection = null) => {
        if (sessionSavedRef.current) {
            return;
        }

        let det = finalDetection || latestDetectionRef.current;
        if (!finalDetection && det?.windows_analyzed > 0) {
            // A dropped final message must never turn a preview into a saved verdict.
            det = { ...det, label: "UNCERTAIN", verdict: "UNCERTAIN", confidence: 0,
                reason: "Final analysis was interrupted." };
        }
        const windows = latestHistoryRef.current;

        if (
            !det ||
            !["AI", "GENUINE", "UNCERTAIN"].includes(det.verdict) ||
            Number(det.windows_analyzed || 0) === 0
        ) {
            return;
        }

        const duration = sessionStartRef.current
            ? (Date.now() - sessionStartRef.current) / 1000
            : 0;

        const speechWindows = windows.filter(
            (w) => w.status === "AI" || w.status === "GENUINE"
        );
        const aiWindows = speechWindows.filter((w) => w.status === "AI").length;
        const genuineWindows = speechWindows.filter(
            (w) => w.status === "GENUINE"
        ).length;
        const silenceWindows = windows.filter(
            (w) => w.status === "SILENCE" || w.status === "LOW_QUALITY"
        ).length;

        if (isHistoryAutoSaveEnabled()) {
            saveHistory({
                source: "Live Voice",
                verdict: det.verdict,
                reason: det.reason,
                label: det.label,
                confidence: Number((clampPercent(det.confidence) ?? 0).toFixed(2)),
                averageAi: Number((clampPercent(det.ai_probability) ?? 0).toFixed(2)),
                genuineProbability: Number(
                    (clampPercent(det.genuine_probability) ?? 0).toFixed(2)
                ),
                peakAi: Number(
                    (clampPercent(det.maximum_ai_probability ?? det.ai_probability) ?? 0).toFixed(2)
                ),
                windowsAnalyzed: Number(det.windows_analyzed || speechWindows.length),
                speechWindows: Number(det.windows_analyzed || speechWindows.length),
                aiWindows,
                genuineWindows,
                silenceWindows,
                threshold: Number((clampPercent(det.threshold) ?? 31.2).toFixed(2)),
                duration: Number(duration.toFixed(1)),
                model: det.model || "DF-Arena 1B",
            });
        }

        sessionSavedRef.current = true;
    };

    const applyServerPayload = (data, activeSessionId) => {
        if (activeSessionId !== sessionIdRef.current) {
            return;
        }

        if (data.quality) {
            setLiveQuality(data.quality);
        }
        if (data.transport) {
            setTransportStats(data.transport);
        }

        const det = data.detection;
        if (!det) {
            return;
        }

        setVoicedSeconds(Number(data.voiced_seconds || det.voiced_seconds || 0));
        setCollectedSeconds(
            Number(data.collected_seconds ?? det.collected_seconds ?? data.total_stream_seconds ?? 0)
        );
        if (data.required_seconds || det.required_seconds || det.window_seconds) {
            setRequiredSeconds(Number(data.required_seconds || det.required_seconds || det.window_seconds));
        }
        if (det.hop_seconds) {
            setLiveHopSeconds(Number(det.hop_seconds));
        }
        if (det.min_voiced_seconds) {
            setMinVoicedSeconds(Number(det.min_voiced_seconds));
        }

        const stage = String(
            data.listening_stage || det.listening_stage || "COLLECTING_AUDIO"
        ).toUpperCase();
        setListeningStage(stage);

        const state = String(data.state || det.label || "LISTENING").toUpperCase();
        const rawTimeline =
            Array.isArray(det.timeline_windows) && det.timeline_windows.length > 0
                ? det.timeline_windows
                : Array.isArray(det.window_results)
                    ? det.window_results
                    : [];

        if (rawTimeline.length > 0) {
            const thresholdPct = clampPercent(det.threshold) ?? 31.2;
            const mapped = rawTimeline.map((w, idx) =>
                mapWindowToTile(w, thresholdPct, idx + 1)
            );
            latestHistoryRef.current = mapped;
            setDetectionHistory(mapped);
        }

        if (state === "LISTENING") {
            setIsAnalyzing(false);
            setListeningReason(det.reason || data.quality?.user_message || null);
            if (stage === "WAITING_FOR_SPEECH") {
                setVoiceStatus("silence");
            } else if (!data.speech_detected && Number(data.total_stream_seconds || 0) >= MODEL_WINDOW_SECONDS) {
                setVoiceStatus("silence");
            } else {
                setVoiceStatus("listening");
            }
            return;
        }

        setListeningReason(null);
        latestDetectionRef.current = det;
        setDetectionResult(det);
        setIsAnalyzing(false);

        if (state === "UNCERTAIN") {
            setVoiceStatus("uncertain");
        } else {
            setVoiceStatus("speech");
        }
    };

    const flushPendingFrames = (ws) => {
        if (!ws || ws.readyState !== WebSocket.OPEN || !wsConfiguredRef.current) {
            return;
        }
        while (pendingPcmRef.current.length > 0 && ws.readyState === WebSocket.OPEN) {
            const buf = pendingPcmRef.current.shift();
            try {
                ws.send(buf);
            } catch {
                break;
            }
        }
    };

    const sendWsConfig = (ws) => {
        if (!ws || ws.readyState !== WebSocket.OPEN) return;
        ws.send(
            JSON.stringify({
                type: "config",
                sample_rate: sampleRateRef.current,
                channels: channelCountRef.current,
                format: "f32",
                ambient_noise_dbfs: ambientNoiseRef.current,
                device_label: deviceLabelRef.current,
                track_settings: grantedSettingsRef.current,
            })
        );
    };

    const connectLiveWebSocket = (activeSessionId) => {
        if (activeSessionId !== sessionIdRef.current || !recordingActiveRef.current) {
            return;
        }

        closeWebSocket();

        const ws = new WebSocket(getWsUrl("/ws/live-detect"));
        ws.binaryType = "arraybuffer";
        wsRef.current = ws;
        wsConfiguredRef.current = false;

        ws.onopen = () => {
            if (activeSessionId !== sessionIdRef.current) {
                ws.close();
                return;
            }
            reconnectAttemptsRef.current = 0;
            setError(null);
            sendWsConfig(ws);
            wsConfiguredRef.current = true;
            flushPendingFrames(ws);

            if (watchdogTimerRef.current) {
                clearInterval(watchdogTimerRef.current);
            }
            watchdogTimerRef.current = setInterval(() => {
                if (ws.readyState === WebSocket.OPEN) {
                    try {
                        ws.send(JSON.stringify({ type: "ping", ts: Date.now() }));
                    } catch {
                        // Ignore send failure; onclose handles reconnect
                    }
                }
            }, WATCHDOG_PING_MS);
        };

        ws.onmessage = (event) => {
            if (activeSessionId !== sessionIdRef.current) {
                return;
            }
            try {
                const msg = JSON.parse(event.data);
                if (msg.type === "ready" || msg.type === "configured") {
                    if (msg.min_voiced_seconds) {
                        setMinVoicedSeconds(Number(msg.min_voiced_seconds));
                    }
                    if (msg.window_seconds) {
                        setRequiredSeconds(Number(msg.window_seconds));
                    }
                    if (msg.hop_seconds) {
                        setLiveHopSeconds(Number(msg.hop_seconds));
                    }
                    if (msg.browser_dsp && typeof msg.browser_dsp === "object") {
                        expectedDspRef.current = msg.browser_dsp;
                    }
                    return;
                }
                if (msg.type === "pong" || msg.type === "reset_ack") {
                    return;
                }
                if (msg.type === "warning") {
                    console.warn("Live detection warning:", msg.message);
                    return;
                }
                if (msg.type === "error") {
                    setError(msg.message || "Live detection stream error.");
                    if (msg.fatal) {
                        stopRecording();
                    }
                    return;
                }
                if (msg.type === "update") {
                    applyServerPayload(msg, activeSessionId);
                    return;
                }
                if (msg.type === "final") {
                    applyServerPayload(msg, activeSessionId);
                    finalizeSessionHistory(msg.detection);
                    closeWebSocket();
                    if (stopTimerRef.current) {
                        clearTimeout(stopTimerRef.current);
                        stopTimerRef.current = null;
                    }
                }
            } catch (err) {
                console.error("Invalid live WS message:", err);
            }
        };

        ws.onerror = () => {
            if (activeSessionId === sessionIdRef.current && recordingActiveRef.current) {
                setError("Live detection connection interrupted — attempting to reconnect...");
            }
        };

        ws.onclose = () => {
            wsConfiguredRef.current = false;
            if (wsRef.current === ws) {
                wsRef.current = null;
            }
            if (
                activeSessionId === sessionIdRef.current &&
                recordingActiveRef.current
            ) {
                if (reconnectAttemptsRef.current < MAX_RECONNECT_ATTEMPTS) {
                    const attempt = reconnectAttemptsRef.current + 1;
                    reconnectAttemptsRef.current = attempt;
                    const delayMs = Math.min(4000, 500 * Math.pow(2, attempt - 1));
                    setError(
                        `Live stream disconnected. Reconnecting (attempt ${attempt}/${MAX_RECONNECT_ATTEMPTS})...`
                    );
                    reconnectTimerRef.current = setTimeout(() => {
                        connectLiveWebSocket(activeSessionId);
                    }, delayMs);
                } else {
                    setError(
                        "Lost connection to live voice detection backend. Click Start Live Detection to restart."
                    );
                    stopRecording();
                }
            }
        };
    };

    const updateAudioLevel = () => {
        if (!analyserRef.current) {
            return;
        }
        const analyser = analyserRef.current;
        const timeBuf = new Float32Array(analyser.fftSize);
        analyser.getFloatTimeDomainData(timeBuf);

        let sumSq = 0;
        let peak = 0;
        let clipped = 0;
        for (let i = 0; i < timeBuf.length; i++) {
            const v = timeBuf[i];
            sumSq += v * v;
            const a = Math.abs(v);
            if (a > peak) peak = a;
            if (a >= 0.985) clipped++;
        }
        const rms = Math.sqrt(sumSq / Math.max(1, timeBuf.length));
        const rmsDb = Math.max(-60, 20 * Math.log10(Math.max(rms, 1e-12)));
        const pkDb = Math.max(-60, 20 * Math.log10(Math.max(peak, 1e-12)));
        setLevelDbfs(Number(rmsDb.toFixed(1)));
        setPeakDbfs(Number(pkDb.toFixed(1)));
        setIsClippingNow(clipped >= 3 || peak >= 0.985);

        animationRef.current = requestAnimationFrame(updateAudioLevel);
    };

    const startAudioCapture = async (activeSessionId, overrideDeviceId = null) => {
        const targetDeviceId =
            overrideDeviceId !== null ? overrideDeviceId : selectedDeviceRef.current;

        const stream = await requestMicrophoneStream({
            deviceId: targetDeviceId,
            dsp: expectedDspRef.current,
        });
        const { settings, label, warning } = inspectMicrophoneDSP(stream, expectedDspRef.current);
        console.log("SecureVoiceBank MIC GRANTED SETTINGS:", { label, settings });

        const { outputs } = await refreshDevices();
        const fb = detectFeedbackRisk(stream, outputs);

        if (activeSessionId !== sessionIdRef.current || !recordingActiveRef.current) {
            stream.getTracks().forEach((t) => t.stop());
            return;
        }

        grantedSettingsRef.current = settings;
        deviceLabelRef.current = label;
        setGrantedSettings(settings);
        setActiveDeviceLabel(label);
        setNotice(warning);
        setFeedbackWarning(fb.sameDeviceWarning);

        streamRef.current = stream;

        const audioTrack = stream.getAudioTracks()[0];
        if (audioTrack) {
            audioTrack.onended = () => {
                if (activeSessionId === sessionIdRef.current && recordingActiveRef.current) {
                    setError(
                        "Microphone disconnected or changed. Re-acquiring audio device..."
                    );
                    restartAudioInput(activeSessionId);
                }
            };
        }

        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        const audioContext = new AudioCtx();
        if (audioContext.state === "suspended") {
            await audioContext.resume();
        }
        audioContextRef.current = audioContext;
        sampleRateRef.current = audioContext.sampleRate;
        console.debug("Capture settings", { ...settings, deviceId: undefined, groupId: undefined, contextHz: audioContext.sampleRate });
        const grantedCh = Number(settings?.channelCount || 1);
        channelCountRef.current = grantedCh === 2 ? 2 : 1;

        await audioContext.audioWorklet.addModule(pcmWorkletUrl);

        if (activeSessionId !== sessionIdRef.current || !recordingActiveRef.current) {
            audioContext.close().catch(() => {});
            return;
        }

        const source = audioContext.createMediaStreamSource(stream);
        sourceNodeRef.current = source;

        const analyser = audioContext.createAnalyser();
        analyser.fftSize = 1024;
        analyser.smoothingTimeConstant = 0.7;
        analyserRef.current = analyser;

        const worklet = new AudioWorkletNode(audioContext, "pcm-recorder-processor", {
            numberOfInputs: 1,
            numberOfOutputs: 1,
            channelCountMode: "explicit",
            channelCount: channelCountRef.current,
        });
        pcmWorkletRef.current = worklet;

        const silentGain = audioContext.createGain();
        silentGain.gain.value = 0;
        silentGainRef.current = silentGain;

        source.connect(analyser);
        source.connect(worklet);
        worklet.connect(silentGain);
        silentGain.connect(audioContext.destination);

        worklet.port.onmessage = (event) => {
            if (activeSessionId !== sessionIdRef.current) {
                return;
            }
            if (!event.data || event.data.type !== "live_pcm") {
                return;
            }
            const samples = event.data.samples;
            if (!samples || !samples.length) {
                return;
            }

            const seq = Number(event.data.seq ?? 0);
            const ch = Number(event.data.channels ?? channelCountRef.current ?? 1);
            const sr = Number(event.data.sampleRate ?? sampleRateRef.current ?? 48000);
            const flushed = Boolean(event.data.flushed);

            const framedBuffer = packSvbPcmFrame(samples, seq, sr, ch, flushed);

            const ws = wsRef.current;
            if (ws && ws.readyState === WebSocket.OPEN && wsConfiguredRef.current) {
                try {
                    console.debug("Outgoing PCM queue ms", 1000 * ws.bufferedAmount / (4 * channelCountRef.current * sampleRateRef.current));
                    ws.send(framedBuffer);
                } catch {
                    if (pendingPcmRef.current.length >= MAX_PENDING_PCM_FRAMES) {
                        pendingPcmRef.current.shift();
                    }
                    pendingPcmRef.current.push(framedBuffer);
                }
            } else if (recordingActiveRef.current) {
                if (pendingPcmRef.current.length >= MAX_PENDING_PCM_FRAMES) {
                    pendingPcmRef.current.shift();
                }
                pendingPcmRef.current.push(framedBuffer);
            }
        };

        updateAudioLevel();
    };

    const restartAudioInput = async (activeSessionId, overrideDeviceId = null) => {
        try {
            teardownAudioGraph();
            await startAudioCapture(activeSessionId, overrideDeviceId);
            if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
                sendWsConfig(wsRef.current);
            }
            setError(null);
        } catch (err) {
            const formatted = formatMicrophoneError(err);
            setError(formatted.message);
            setErrorDetails(formatted.technicalDetails);
            stopRecording();
        }
    };

    const startRecording = async () => {
        try {
            clearTimers();
            closeWebSocket();
            teardownAudioGraph();

            const nextSession = sessionIdRef.current + 1;
            sessionIdRef.current = nextSession;

            setError(null);
            setErrorDetails(null);
            setNotice(null);
            setFeedbackWarning(null);
            setDetectionResult(null);
            setDetectionHistory([]);
            setLiveQuality(null);
            setListeningReason(null);
            setTransportStats({ frames_received: 0, frames_dropped: 0, rejected_windows: 0, skipped_speech_windows: 0 });
            setVoicedSeconds(0);
            setCollectedSeconds(0);
            setListeningStage("COLLECTING_AUDIO");
            setVoiceStatus("listening");
            setIsAnalyzing(false);

            sessionStartRef.current = Date.now();
            latestDetectionRef.current = null;
            latestHistoryRef.current = [];
            pendingPcmRef.current = [];
            sessionSavedRef.current = false;
            reconnectAttemptsRef.current = 0;
            recordingActiveRef.current = true;

            await startAudioCapture(nextSession);
            connectLiveWebSocket(nextSession);

            setIsRecording(true);
            console.log("Live microphone streaming started (WS /ws/live-detect, SVB1 framed PCM).");
        } catch (err) {
            console.error("Microphone error:", err);
            recordingActiveRef.current = false;
            teardownAudioGraph();
            closeWebSocket();
            setIsRecording(false);
            setVoiceStatus("standby");

            const formatted = formatMicrophoneError(err);
            setError(formatted.message);
            setErrorDetails(formatted.technicalDetails);
        }
    };

    const stopRecording = () => {
        console.log("Stopping live detection...");
        recordingActiveRef.current = false;
        clearTimers();

        if (pcmWorkletRef.current) {
            try {
                pcmWorkletRef.current.port.postMessage("flush");
            } catch {
                // Ignore
            }
        }

        const ws = wsRef.current;
        setLevelDbfs(-60);
        setPeakDbfs(-60);
        setIsClippingNow(false);
        setIsRecording(false);

        setTimeout(() => {
            teardownAudioGraph();
            if (ws && ws.readyState === WebSocket.OPEN) {
                try {
                    flushPendingFrames(ws);
                    ws.send(JSON.stringify({ type: "flush" }));
                    stopTimerRef.current = setTimeout(() => {
                        finalizeSessionHistory();
                        closeWebSocket();
                    }, 3000);
                    return;
                } catch {
                    // Fall through to immediate finalize
                }
            }
            finalizeSessionHistory();
            closeWebSocket();
        }, 120);
    };

    // Populate audio devices on mount and keep list synchronized on hot-plug
    useEffect(() => {
        refreshDevices();
        const mediaDevices = navigator?.mediaDevices;
        if (!mediaDevices || typeof mediaDevices.addEventListener !== "function") {
            return undefined;
        }
        const handleDeviceChange = () => {
            refreshDevices();
            if (!recordingActiveRef.current) {
                return;
            }
            const track = streamRef.current?.getAudioTracks?.()[0];
            if (!track || track.readyState !== "live") {
                restartAudioInput(sessionIdRef.current);
            }
        };
        mediaDevices.addEventListener("devicechange", handleDeviceChange);
        return () => {
            mediaDevices.removeEventListener("devicechange", handleDeviceChange);
        };
    }, []);

    // Cleanup on unmount
    useEffect(() => {
        return () => {
            recordingActiveRef.current = false;
            sessionIdRef.current += 1;
            clearTimers();
            teardownAudioGraph();
            closeWebSocket();
        };
    }, []);

    useEffect(() => {
        if (!timelineRef.current) {
            return;
        }
        timelineRef.current.scrollTo({
            left: timelineRef.current.scrollWidth,
            behavior: "smooth",
        });
    }, [detectionHistory]);

    // --------------------------------------------------
    // UI derived values
    // --------------------------------------------------

    const meterPercent = dbfsToMeterPercent(levelDbfs);
    const collectPercent = Math.min(
        100,
        Math.max(0, Math.round((collectedSeconds / Math.max(requiredSeconds, 0.1)) * 100))
    );
    const listeningPercent =
        listeningStage === "COLLECTING_AUDIO"
            ? collectPercent
            : Math.min(
                  100,
                  Math.max(0, Math.round((voicedSeconds / Math.max(minVoicedSeconds, 0.1)) * 100))
              );
    const collectingLabel = formatCollectingMessage(collectedSeconds, requiredSeconds);

    const isAI = detectionResult?.verdict === "AI";
    const isGenuine = detectionResult?.verdict === "GENUINE";
    const isUncertain =
        voiceStatus === "uncertain" || detectionResult?.verdict === "UNCERTAIN";
    const isListening = voiceStatus === "listening" && !detectionResult;
    const isSilence = voiceStatus === "silence" && !detectionResult;

    const qualityCode = liveQuality?.reason_code || detectionResult?.quality_reason || "OK";
    const qualityBadgeLabel = QUALITY_BADGE_LABELS[qualityCode] || qualityCode;
    const qualityTone =
        qualityCode === "OK"
            ? "good"
            : ["CLIPPING", "TOO_QUIET", "NO_SPEECH", "MUSIC_OR_NON_SPEECH"].includes(qualityCode)
                ? "bad"
                : "warn";

    const timelineStats = computeTimelineStats(detectionHistory);
    const totalWindows = timelineStats.total;
    const aiWindows = timelineStats.ai;
    const genuineWindows = timelineStats.genuine;
    const skippedWindows = timelineStats.skipped;

    return (
        <div className="live-detector">
            {/* HEADER */}
            <div className="live-header">
                <div>
                    <div className="section-eyebrow">
                        <Activity size={14} />
                        LIVE AUDIO ANALYSIS
                    </div>

                    {embedded ? (
                        <h2>Direct Voice Detection</h2>
                    ) : (
                        <h1>Direct Voice Detection</h1>
                    )}

                    <p>For direct audio, upload the original recording to avoid speaker and room distortion.</p>
                    <p>
                        Speak naturally into your microphone. SecureVoiceBank checks
                        capture quality on every window and converges on a smoothed verdict
                        after {`${minVoicedSeconds.toFixed(0)}s `}of clean voiced speech.
                    </p>
                </div>

                <div
                    className={`live-status ${isRecording ? "active" : "inactive"}`}
                >
                    <span className="status-dot" />
                    {isRecording ? "MICROPHONE ACTIVE" : "STANDBY"}
                </div>
            </div>

            {/* MICROPHONE SETUP & NOISE CALIBRATION CARD */}
            <div className="mic-setup-card">
                <div className="mic-setup-header">
                    <div className="mic-setup-title">
                        <SlidersHorizontal size={16} />
                        <span>Microphone Setup &amp; Room Noise Calibration</span>
                    </div>
                    <button
                        type="button"
                        className="mic-setup-toggle"
                        onClick={() => setShowSetup((v) => !v)}
                    >
                        {showSetup ? "Hide Setup" : "Show Setup"}
                    </button>
                </div>

                {showSetup && (
                    <div className="mic-setup-body">
                        <div className="mic-setup-controls">
                            <label className="mic-setup-field">
                                <span>INPUT MICROPHONE</span>
                                <select
                                    value={selectedDeviceId}
                                    onChange={handleDeviceSelect}
                                    disabled={isMeasuringNoise}
                                    data-testid="mic-device-select"
                                >
                                    <option value="">Default System Microphone</option>
                                    {inputDevices.map((dev) => (
                                        <option key={dev.deviceId} value={dev.deviceId}>
                                            {dev.label}
                                        </option>
                                    ))}
                                </select>
                            </label>

                            <div className="mic-setup-noise-box">
                                <span>ROOM NOISE FLOOR</span>
                                <div className="mic-noise-row">
                                    <button
                                        type="button"
                                        className="mic-calibrate-btn"
                                        onClick={handleMeasureNoiseFloor}
                                        disabled={isMeasuringNoise || isRecording}
                                        data-testid="measure-noise-btn"
                                    >
                                        <Volume2 size={15} />
                                        {isMeasuringNoise
                                            ? "Measuring (stay quiet 2s)..."
                                            : "Measure Room Noise (2s)"}
                                    </button>
                                    <span className="mic-noise-reading" data-testid="noise-floor-reading">
                                        {ambientNoiseStatus
                                            ? ambientNoiseStatus
                                            : ambientNoiseDbfs !== null
                                                ? `Calibrated: ${ambientNoiseDbfs} dBFS`
                                                : "Not measured yet"}
                                    </span>
                                </div>
                            </div>
                        </div>

                        {grantedSettings && (
                            <div className="mic-granted-bar" data-testid="mic-granted-settings">
                                <span>
                                    Granted: <strong>{activeDeviceLabel || "Active Mic"}</strong>
                                </span>
                                <span>{grantedSettings.sampleRate || 48000} Hz</span>
                                <span>{grantedSettings.channelCount || 1} ch</span>
                                <span>
                                    DSP: EC={String(Boolean(grantedSettings.echoCancellation))},
                                    NS={String(Boolean(grantedSettings.noiseSuppression))},
                                    AGC={String(Boolean(grantedSettings.autoGainControl))}
                                </span>
                            </div>
                        )}

                        <ul className="mic-setup-tips">
                            <li>Keep the microphone 15–30 cm away in a quiet room (avoid fans, typing, and TV).</li>
                            <li>Aim for input levels between -28 dBFS and -10 dBFS without triggering CLIP.</li>
                            <li>
                                For human voice tests, wear headphones if playing audio. For speaker-played AI
                                tests, keep speaker volume moderate so the mic does not clip or feed back.
                            </li>
                        </ul>
                    </div>
                )}
            </div>

            {/* MAIN CARD */}
            <div className="live-main-card">
                <div className="mic-visual">
                    <div className={`mic-ring ${isRecording ? "recording" : ""}`}>
                        <div className="mic-icon">
                            {isRecording ? <Mic size={42} /> : <MicOff size={42} />}
                        </div>
                    </div>
                </div>

                <div className="live-info">
                    <span className="small-label">INPUT SOURCE</span>

                    <h2>
                        {isRecording
                            ? isListening
                                ? listeningStage === "COLLECTING_AUDIO"
                                    ? collectingLabel
                                    : listeningStage === "WAITING_FOR_SPEECH"
                                        ? "Waiting for speech"
                                        : `Listening... (${voicedSeconds.toFixed(1)}s / ${minVoicedSeconds.toFixed(1)}s speech)`
                                : isSilence
                                    ? "Waiting for speech"
                                    : "Listening to microphone"
                            : "Microphone ready"}
                    </h2>

                    <p>
                        {isRecording
                            ? "Lossless sequence-numbered PCM stream with capture quality gating, Silero VAD, and quality-weighted temporal smoothing."
                            : "Select your microphone, optionally measure 2 s of room noise, then start live detection."}
                    </p>

                    {/* CALIBRATED INPUT LEVEL METER */}
                    <div className="activity-section">
                        <div className="activity-header">
                            <span>INPUT LEVEL (CALIBRATED dBFS)</span>
                            <span>
                                {isRecording ? `${levelDbfs} dBFS (peak ${peakDbfs} dBFS)` : "Standby"}
                                {isClippingNow && (
                                    <strong className="clip-indicator"> CLIP!</strong>
                                )}
                            </span>
                        </div>

                        <div className="activity-bar">
                            <div
                                className={`activity-fill ${isClippingNow ? "clipping" : ""}`}
                                style={{ width: `${meterPercent}%` }}
                            />
                        </div>
                    </div>

                    {/* LIVE CAPTURE QUALITY TELEMETRY STRIP */}
                    {liveQuality && (
                        <div className="live-quality-strip" data-testid="live-quality-panel">
                            <span className={`quality-pill quality-${qualityTone}`} data-testid="quality-reason-badge">
                                {qualityBadgeLabel} · {formatScorePercent(liveQuality.quality_percent, 1)}
                            </span>
                            <span>SNR: <strong>{liveQuality.snr_db} dB</strong></span>
                            <span>Noise: <strong>{liveQuality.noise_floor_dbfs} dBFS</strong></span>
                            <span>
                                Clip: <strong>{(Number(liveQuality.clipping_ratio || 0) * 100).toFixed(2)}%</strong>
                            </span>
                            <span>
                                Echo: <strong>{Math.round(Number(liveQuality.echo_reverb_score || 0) * 100)}%</strong>
                            </span>
                            {transportStats.frames_dropped > 0 && (
                                <span className="quality-drop-warn">
                                    Dropped: <strong>{transportStats.frames_dropped}</strong>
                                </span>
                            )}
                        </div>
                    )}

                    {/* BUTTON */}
                    {!isRecording ? (
                        <button
                            className="live-start-button"
                            onClick={startRecording}
                        >
                            <Mic size={19} />
                            Start Live Detection
                        </button>
                    ) : (
                        <button
                            className="live-stop-button"
                            onClick={stopRecording}
                        >
                            <MicOff size={19} />
                            Stop Detection
                        </button>
                    )}

                    {feedbackWarning && (
                        <div className="analysis-notice mic-warn-banner" role="status">
                            <AlertTriangle size={15} />
                            <span>{feedbackWarning}</span>
                        </div>
                    )}

                    {notice && (
                        <div className="analysis-notice" role="status">
                            <span>{notice}</span>
                        </div>
                    )}

                    {/* ERROR */}
                    {error && (
                        <div className="live-error" role="alert">
                            <ShieldAlert size={18} />
                            <div className="error-message-body">
                                <span>{error}</span>
                                {errorDetails && (
                                    <details
                                        className="error-technical-details"
                                        data-testid="live-error-details"
                                    >
                                        <summary>Technical details</summary>
                                        <code>{errorDetails}</code>
                                    </details>
                                )}
                            </div>
                        </div>
                    )}
                </div>
            </div>

            {/* DETECTION RESULT */}
            <div
                className={`live-result-card ${
                    isSilence || isListening || isUncertain
                        ? "result-silence"
                        : isAI
                            ? "result-ai"
                            : isGenuine
                                ? "result-genuine"
                                : ""
                }`}
            >
                <div className="result-icon">
                    {isAnalyzing || isListening ? (
                        <LoaderCircle size={24} className="spin" />
                    ) : isSilence || isUncertain ? (
                        <Activity size={24} />
                    ) : isAI ? (
                        <ShieldAlert size={24} />
                    ) : (
                        <ShieldCheck size={24} />
                    )}
                </div>

                <div className="result-content">
                    <span className="small-label">
                        SecureVoiceBank DETECTION STATUS
                    </span>

                    <h3>
                        {isListening
                            ? listeningStage === "COLLECTING_AUDIO"
                                ? collectingLabel
                                : listeningStage === "WAITING_FOR_SPEECH"
                                    ? "Waiting for speech"
                                    : liveQuality && !liveQuality.passed_gate && qualityCode !== "NO_SPEECH"
                                        ? `Listening... (${qualityBadgeLabel})`
                                        : `Listening... (${listeningPercent}%)`
                            : isSilence
                                ? liveQuality && qualityCode !== "NO_SPEECH" && qualityCode !== "OK"
                                    ? `Listening... (${qualityBadgeLabel})`
                                    : "Waiting for speech"
                                : isUncertain
                                    ? "UNCERTAIN — GATHERING CLEANER SPEECH"
                                    : isAI
                                        ? "AI / SPOOF VOICE DETECTED"
                                        : isGenuine
                                            ? "GENUINE HUMAN VOICE"
                                            : "Awaiting audio input"}
                    </h3>

                    <p>
                        {isListening
                            ? listeningReason ||
                              (listeningStage === "COLLECTING_AUDIO"
                                  ? `${collectingLabel} — waiting for a full 4.04 s contiguous window before scoring.`
                                  : `Waiting for speech (${voicedSeconds.toFixed(1)}s / ${minVoicedSeconds.toFixed(1)}s voiced speech required).`)
                            : isSilence
                                ? listeningReason ||
                                  liveQuality?.user_message ||
                                  "Waiting for speech — speak naturally into the microphone."
                                : isUncertain
                                    ? detectionResult?.reason ||
                                      "Score is near the decision boundary; continue speaking for a converged verdict."
                                    : isAI
                                        ? isConfidenceVisible()
                                            ? `Smoothed AI probability: ${formatScorePercent(detectionResult.ai_probability, 2)} · Confidence: ${formatScorePercent(detectionResult.confidence, 2)} (threshold ${formatScorePercent(detectionResult.threshold, 1)}, ${detectionResult.windows_analyzed} scored windows${qualityCode !== "OK" ? `, capture: ${qualityBadgeLabel}` : ""}).`
                                            : "Synthetic voice characteristics detected."
                                        : isGenuine
                                            ? isConfidenceVisible()
                                                ? `Smoothed AI probability: ${formatScorePercent(detectionResult.ai_probability, 2)} · Confidence: ${formatScorePercent(detectionResult.confidence, 2)} (threshold ${formatScorePercent(detectionResult.threshold, 1)}, ${detectionResult.windows_analyzed} scored windows${qualityCode !== "OK" ? `, capture: ${qualityBadgeLabel}` : ""}).`
                                                : "Voice appears genuine based on smoothed speech windows."
                                            : "Start live detection and speak normally."}
                    </p>
                </div>

                {!isUncertain && detectionResult?.confidence <= 50 && detectionResult?.reason && (
                    <p role="status">{detectionResult.reason}</p>
                )}
                {/* SCORE */}
                {detectionResult && isConfidenceVisible() && (
                    <div className="live-score">
                        <strong>{formatScorePercent(detectionResult.ai_probability, 2)}</strong>
                        <span>AI SCORE</span>
                    </div>
                )}
            </div>

            {/* FORENSIC TIMELINE */}
            {detectionHistory.length > 0 && (
                <div className="live-timeline-card">
                    <div className="timeline-header">
                        <div>
                            <span className="small-label">
                                LIVE FORENSIC ANALYSIS · FULL {requiredSeconds.toFixed(2)}S WINDOWS ({liveHopSeconds.toFixed(1)}S HOP)
                            </span>
                            <h3>Detection Timeline</h3>
                        </div>

                        <span className="timeline-count">
                            {totalWindows} WINDOWS · DRIVERS: {timelineStats.verdictDriverSummary}
                        </span>
                    </div>

                    <div className="timeline-stats">
                        <div className="timeline-stat">
                            <span>TOTAL WINDOWS</span>
                            <strong>{totalWindows}</strong>
                        </div>
                        <div className="timeline-stat">
                            <span>AI / SPOOF</span>
                            <strong>{aiWindows}</strong>
                        </div>
                        <div className="timeline-stat">
                            <span>GENUINE</span>
                            <strong>{genuineWindows}</strong>
                        </div>
                        <div className="timeline-stat">
                            <span>SKIPPED / LOW SPEECH</span>
                            <strong>{skippedWindows}</strong>
                        </div>
                        <div className="timeline-stat">
                            <span>VERDICT DRIVERS</span>
                            <strong>{timelineStats.verdictDriverSummary}</strong>
                        </div>
                    </div>

                    <div className="timeline-track" ref={timelineRef}>
                        {detectionHistory.map((item) => (
                            <div
                                key={`${item.windowNumber}-${item.spanLabel}`}
                                className={`timeline-window ${
                                    item.status === "AI"
                                        ? "timeline-ai"
                                        : item.status === "GENUINE"
                                            ? "timeline-genuine"
                                            : item.status === "LOW_QUALITY"
                                                ? "timeline-low-quality"
                                                : "timeline-silence"
                                } ${item.contributedToVerdict ? "timeline-driver" : "timeline-skipped"}`}
                                title={
                                    item.status === "SILENCE" || item.status === "LOW_QUALITY"
                                        ? `${item.windowLabel} (${item.spanLabel}): ${item.statusLabel}${item.reasonBadge ? ` (${item.reasonBadge})` : ""} — skipped from verdict`
                                        : isConfidenceVisible()
                                            ? `${item.windowLabel} (${item.spanLabel}): ${item.statusLabel} · score ${item.scoreLabel}, smoothed ${formatScorePercent(item.aggregateScore, 2)}, quality ${formatScorePercent(item.qualityScore, 1)}, SNR ${item.snrDb ?? "—"} dB${item.reasonBadge ? ` [${item.reasonBadge}]` : ""}${item.contributedToVerdict ? " · drove smoothed verdict" : ""}`
                                            : `${item.windowLabel} (${item.spanLabel}): ${item.statusLabel}`
                                }
                            >
                                <div className="timeline-window-top">
                                    <span className="timeline-window-num">{item.windowLabel}</span>
                                    {isConfidenceVisible() && (
                                        <span className="timeline-window-score">{item.scoreLabel}</span>
                                    )}
                                </div>

                                <div className="timeline-window-status">
                                    <span className="timeline-window-label">{item.statusLabel}</span>
                                    {item.contributedToVerdict && (
                                        <span
                                            className="timeline-driver-indicator"
                                            title="Included in smoothed verdict"
                                        >
                                            ●
                                        </span>
                                    )}
                                </div>

                                {item.reasonBadge && (
                                    <div className="timeline-reason-badge" title={`Quality reason: ${item.reasonBadge}`}>
                                        {item.reasonBadge}
                                    </div>
                                )}

                                <div
                                    className="timeline-window-bar"
                                    style={{
                                        opacity:
                                            item.clampedScore === null
                                                ? 0.3
                                                : Math.max(0.35, item.clampedScore / 100),
                                    }}
                                />

                                <div className="timeline-window-time">
                                    {item.spanLabel}
                                </div>
                            </div>
                        ))}
                    </div>

                    <div className="timeline-legend">
                        <span>
                            <i className="legend-dot legend-human" />
                            Genuine
                        </span>
                        <span>
                            <i className="legend-dot legend-ai" />
                            AI / Spoof
                        </span>
                        <span>
                            <i className="legend-dot legend-silence" />
                            Silence
                        </span>
                        <span>
                            <i className="legend-dot legend-low-quality" />
                            Low quality
                        </span>
                        <span>
                            <strong className="timeline-driver-indicator">●</strong> Drove smoothed verdict
                        </span>
                    </div>
                </div>
            )}
        </div>
    );
}

export default LiveDetector;
