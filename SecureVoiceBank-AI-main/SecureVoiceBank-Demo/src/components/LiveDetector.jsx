import { useEffect, useRef, useState } from "react";
import {
    saveHistory,
    isHistoryAutoSaveEnabled,
    isConfidenceVisible,
} from "../utils/history";
import { getWsUrl } from "../utils/api";
import {
    requestMicrophoneStream,
    inspectMicrophoneDSP,
    formatMicrophoneError,
} from "../utils/microphone";
import pcmWorkletUrl from "../pcm-recorder-worklet.js?url";
import {
    Mic,
    MicOff,
    Activity,
    ShieldCheck,
    ShieldAlert,
    LoaderCircle,
} from "lucide-react";

const MAX_RECONNECT_ATTEMPTS = 5;
const WATCHDOG_PING_MS = 15000;
const MAX_PENDING_PCM_FRAMES = 40; // bounded ~10s frame buffer during brief WS reconnect

function LiveDetector({ embedded = false } = {}) {
    const [isRecording, setIsRecording] = useState(false);
    const [isAnalyzing, setIsAnalyzing] = useState(false);
    const [error, setError] = useState(null);
    const [errorDetails, setErrorDetails] = useState(null);
    const [notice, setNotice] = useState(null);
    const [audioLevel, setAudioLevel] = useState(0);
    const [detectionResult, setDetectionResult] = useState(null);
    const [detectionHistory, setDetectionHistory] = useState([]);
    const [voiceStatus, setVoiceStatus] = useState("standby"); // standby | listening | uncertain | speech | silence
    const [voicedSeconds, setVoicedSeconds] = useState(0);
    const [minVoicedSeconds, setMinVoicedSeconds] = useState(3.0);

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

        const det = finalDetection || latestDetectionRef.current;
        const windows = latestHistoryRef.current;

        if (
            !det ||
            !["AI", "GENUINE"].includes(det.verdict) ||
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

        if (isHistoryAutoSaveEnabled()) {
            saveHistory({
                source: "Live Voice",
                verdict: det.verdict,
                label: det.label,
                confidence: Number(Number(det.confidence || 0).toFixed(2)),
                averageAi: Number(Number(det.ai_probability || 0).toFixed(2)),
                genuineProbability: Number(
                    Number(det.genuine_probability || 0).toFixed(2)
                ),
                peakAi: Number(
                    Number(det.maximum_ai_probability || det.ai_probability || 0).toFixed(2)
                ),
                windowsAnalyzed: Number(det.windows_analyzed || speechWindows.length),
                speechWindows: Number(det.windows_analyzed || speechWindows.length),
                aiWindows,
                genuineWindows,
                silenceWindows: 0,
                threshold: Number(det.threshold || 45),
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
        const det = data.detection;
        if (!det) {
            return;
        }

        setVoicedSeconds(Number(data.voiced_seconds || det.voiced_seconds || 0));
        if (det.min_voiced_seconds) {
            setMinVoicedSeconds(Number(det.min_voiced_seconds));
        }

        const state = String(data.state || det.label || "LISTENING").toUpperCase();

        if (Array.isArray(det.window_results) && det.window_results.length > 0) {
            const mapped = det.window_results.map((w) => ({
                window: w.window,
                start: Number(w.start || 0),
                end: Number(w.end || 0),
                status: w.ai_probability >= Number(det.threshold || 45) ? "AI" : "GENUINE",
                aiProbability: Number(w.ai_probability || 0),
                aggregateAi: Number(w.aggregate_ai_probability ?? det.ai_probability ?? 0),
            }));
            latestHistoryRef.current = mapped;
            setDetectionHistory(mapped);
        }

        if (state === "LISTENING") {
            setIsAnalyzing(false);
            if (!data.speech_detected && Number(data.total_stream_seconds || 0) >= 4.0) {
                setVoiceStatus("silence");
            } else {
                setVoiceStatus("listening");
            }
            return;
        }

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
            ws.send(
                JSON.stringify({
                    type: "config",
                    sample_rate: sampleRateRef.current,
                    channels: 1,
                    format: "f32",
                })
            );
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
        const data = new Uint8Array(analyser.frequencyBinCount);
        analyser.getByteFrequencyData(data);

        let sum = 0;
        for (let i = 0; i < data.length; i++) {
            sum += data[i];
        }
        setAudioLevel(sum / data.length);
        animationRef.current = requestAnimationFrame(updateAudioLevel);
    };

    const startAudioCapture = async (activeSessionId) => {
        const stream = await requestMicrophoneStream();
        const { settings, warning } = inspectMicrophoneDSP(stream);
        console.log("SecureVoiceBank MIC SETTINGS:", settings);
        setNotice(warning);

        if (activeSessionId !== sessionIdRef.current || !recordingActiveRef.current) {
            stream.getTracks().forEach((t) => t.stop());
            return;
        }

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

        const audioContext = new AudioContext();
        if (audioContext.state === "suspended") {
            await audioContext.resume();
        }
        audioContextRef.current = audioContext;
        sampleRateRef.current = audioContext.sampleRate;

        await audioContext.audioWorklet.addModule(pcmWorkletUrl);

        if (activeSessionId !== sessionIdRef.current || !recordingActiveRef.current) {
            audioContext.close().catch(() => {});
            return;
        }

        const source = audioContext.createMediaStreamSource(stream);
        sourceNodeRef.current = source;

        const analyser = audioContext.createAnalyser();
        analyser.fftSize = 256;
        analyser.smoothingTimeConstant = 0.8;
        analyserRef.current = analyser;

        const worklet = new AudioWorkletNode(audioContext, "pcm-recorder-processor");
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

            const float32Copy =
                samples instanceof Float32Array ? samples : new Float32Array(samples);
            const pcmBuffer = float32Copy.buffer;

            const ws = wsRef.current;
            if (ws && ws.readyState === WebSocket.OPEN && wsConfiguredRef.current) {
                try {
                    ws.send(pcmBuffer);
                } catch {
                    if (pendingPcmRef.current.length >= MAX_PENDING_PCM_FRAMES) {
                        pendingPcmRef.current.shift();
                    }
                    pendingPcmRef.current.push(pcmBuffer);
                }
            } else if (recordingActiveRef.current) {
                if (pendingPcmRef.current.length >= MAX_PENDING_PCM_FRAMES) {
                    pendingPcmRef.current.shift();
                }
                pendingPcmRef.current.push(pcmBuffer);
            }
        };

        updateAudioLevel();
    };

    const restartAudioInput = async (activeSessionId) => {
        try {
            teardownAudioGraph();
            await startAudioCapture(activeSessionId);
            if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
                wsRef.current.send(
                    JSON.stringify({
                        type: "config",
                        sample_rate: sampleRateRef.current,
                        channels: 1,
                        format: "f32",
                    })
                );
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
            setDetectionResult(null);
            setDetectionHistory([]);
            setVoicedSeconds(0);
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
            console.log("Live microphone streaming started (WS /ws/live-detect).");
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

        // Flush remaining buffered PCM from worklet before tearing down audio graph
        if (pcmWorkletRef.current) {
            try {
                pcmWorkletRef.current.port.postMessage("flush");
            } catch {
                // Ignore
            }
        }

        const ws = wsRef.current;
        setAudioLevel(0);
        setIsRecording(false);

        // Give the flushed worklet message 120 ms to transmit before sending WS flush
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

    // React to audio hardware hot-plug / Bluetooth mic switches mid-session
    useEffect(() => {
        const mediaDevices = navigator?.mediaDevices;
        if (!mediaDevices || typeof mediaDevices.addEventListener !== "function") {
            return undefined;
        }
        const handleDeviceChange = () => {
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
    // UI values
    // --------------------------------------------------

    const activityPercent = Math.min(100, Math.round((audioLevel / 128) * 100));
    const listeningPercent = Math.min(
        100,
        Math.round((voicedSeconds / Math.max(minVoicedSeconds, 0.1)) * 100)
    );

    const isAI = detectionResult?.verdict === "AI";
    const isGenuine = detectionResult?.verdict === "GENUINE";
    const isUncertain =
        voiceStatus === "uncertain" || detectionResult?.verdict === "UNCERTAIN";
    const isListening = voiceStatus === "listening" && !detectionResult;
    const isSilence = voiceStatus === "silence" && !detectionResult;

    const totalWindows = detectionHistory.length;
    const aiWindows = detectionHistory.filter((item) => item.status === "AI").length;
    const genuineWindows = detectionHistory.filter(
        (item) => item.status === "GENUINE"
    ).length;
    const silenceWindows = detectionHistory.filter(
        (item) => item.status === "SILENCE"
    ).length;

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

                    <p>
                        Speak naturally into your microphone. SecureVoiceBank streams
                        continuous PCM audio and converges on a smoothed verdict after
                        {` ${minVoicedSeconds.toFixed(0)}s `}of voiced speech.
                    </p>
                </div>

                <div
                    className={`live-status ${isRecording ? "active" : "inactive"}`}
                >
                    <span className="status-dot" />
                    {isRecording ? "MICROPHONE ACTIVE" : "STANDBY"}
                </div>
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
                                ? `Listening... (${voicedSeconds.toFixed(1)}s / ${minVoicedSeconds.toFixed(1)}s speech)`
                                : "Listening to microphone"
                            : "Microphone ready"}
                    </h2>

                    <p>
                        {isRecording
                            ? "Continuous raw PCM stream analyzed in overlapping 4s windows (1s hop) with Silero VAD and temporal smoothing."
                            : "Start the microphone to begin live voice analysis."}
                    </p>

                    {/* ACTIVITY */}
                    <div className="activity-section">
                        <div className="activity-header">
                            <span>MICROPHONE ACTIVITY</span>
                            <span>{activityPercent}%</span>
                        </div>

                        <div className="activity-bar">
                            <div
                                className="activity-fill"
                                style={{ width: `${activityPercent}%` }}
                            />
                        </div>
                    </div>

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
                            ? `Listening... (${listeningPercent}%)`
                            : isSilence
                                ? "SILENCE / NO SPEECH DETECTED"
                                : isUncertain
                                    ? "UNCERTAIN — GATHERING MORE SPEECH"
                                    : isAI
                                        ? "AI / SPOOF VOICE DETECTED"
                                        : isGenuine
                                            ? "GENUINE HUMAN VOICE"
                                            : "Awaiting audio input"}
                    </h3>

                    <p>
                        {isListening
                            ? `Collecting voiced speech (${voicedSeconds.toFixed(1)}s / ${minVoicedSeconds.toFixed(1)}s required before first verdict).`
                            : isSilence
                                ? "No speech detected yet. Speak naturally into the microphone."
                                : isUncertain
                                    ? detectionResult?.reason ||
                                      "Score is near the decision boundary; continue speaking for a converged verdict."
                                    : isAI
                                        ? isConfidenceVisible()
                                            ? `Smoothed AI probability: ${detectionResult.ai_probability}% (threshold ${detectionResult.threshold}%, ${detectionResult.windows_analyzed} windows).`
                                            : "Synthetic voice characteristics detected."
                                        : isGenuine
                                            ? isConfidenceVisible()
                                                ? `Smoothed AI probability: ${detectionResult.ai_probability}% (threshold ${detectionResult.threshold}%, ${detectionResult.windows_analyzed} windows).`
                                                : "Voice appears genuine based on smoothed speech windows."
                                            : "Start live detection and speak normally."}
                    </p>
                </div>

                {/* SCORE */}
                {detectionResult && isConfidenceVisible() && (
                    <div className="live-score">
                        <strong>{detectionResult.ai_probability}%</strong>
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
                                LIVE FORENSIC ANALYSIS
                            </span>
                            <h3>Detection Timeline</h3>
                        </div>

                        <span className="timeline-count">
                            {detectionHistory.length} WINDOWS
                        </span>
                    </div>

                    <div className="timeline-stats">
                        <div className="timeline-stat">
                            <span>WINDOWS</span>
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
                            <span>SILENCE</span>
                            <strong>{silenceWindows}</strong>
                        </div>
                    </div>

                    <div className="timeline-track" ref={timelineRef}>
                        {detectionHistory.map((item) => (
                            <div
                                key={item.window}
                                className={`timeline-window ${
                                    item.status === "AI"
                                        ? "timeline-ai"
                                        : item.status === "GENUINE"
                                            ? "timeline-genuine"
                                            : "timeline-silence"
                                }`}
                                title={
                                    item.status === "SILENCE"
                                        ? `${item.start.toFixed(1)}s – ${item.end.toFixed(1)}s: Silence`
                                        : isConfidenceVisible()
                                            ? `${item.start.toFixed(1)}s – ${item.end.toFixed(1)}s: ${item.status} (window ${item.aiProbability}%, smoothed ${item.aggregateAi}%)`
                                            : `${item.start.toFixed(1)}s – ${item.end.toFixed(1)}s: ${item.status}`
                                }
                            >
                                <div className="timeline-window-top">
                                    <span>{item.window}</span>
                                    {isConfidenceVisible() &&
                                        (item.status === "SILENCE" ? (
                                            <span>—</span>
                                        ) : (
                                            <span>{item.aiProbability}%</span>
                                        ))}
                                </div>

                                <div
                                    className="timeline-window-bar"
                                    style={{
                                        opacity:
                                            item.status === "SILENCE"
                                                ? 0.35
                                                : Math.max(
                                                      0.35,
                                                      item.aiProbability / 100
                                                  ),
                                    }}
                                />

                                <div className="timeline-window-time">
                                    {item.start.toFixed(1)}s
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
                    </div>
                </div>
            )}
        </div>
    );
}

export default LiveDetector;
