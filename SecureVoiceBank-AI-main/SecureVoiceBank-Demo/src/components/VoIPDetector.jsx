import { useEffect, useRef, useState } from "react";
import {
    saveHistory,
    isHistoryAutoSaveEnabled,
    isConfidenceVisible,
} from "../utils/history";
import { getApiUrl, getWsUrl } from "../utils/api";
import {
    requestMicrophoneStream,
    formatMicrophoneError,
} from "../utils/microphone";
import pcmWorkletUrl from "../pcm-recorder-worklet.js?url";
import {
    Phone,
    PhoneOff,
    Mic,
    MicOff,
    Wifi,
    Volume2,
    VolumeX,
    ShieldCheck,
    ShieldOff,
    ShieldAlert,
    Copy,
    Check,
    AlertTriangle,
    Lock,
    Activity,
} from "lucide-react";

const IS_DEV = Boolean(import.meta.env.DEV);

function generateRoomCode() {
    const chars = "abcdefghjkmnpqrstuvwxyz23456789";
    const randomBytes = new Uint8Array(12);
    window.crypto.getRandomValues(randomBytes);
    let code = "";
    for (let i = 0; i < randomBytes.length; i++) {
        code += chars[randomBytes[i] % chars.length];
    }
    return `svb-${code.slice(0, 4)}-${code.slice(4, 8)}-${code.slice(8, 12)}`;
}

function parseRoomInput(raw) {
    const trimmed = (raw || "").trim();
    if (!trimmed) {
        return "";
    }
    try {
        if (trimmed.includes("://") || trimmed.includes("?room=")) {
            const url = new URL(trimmed, window.location.origin);
            const param = url.searchParams.get("room");
            if (param) {
                return param.trim().replace(/[^a-zA-Z0-9_-]/g, "");
            }
        }
    } catch {
        // Treat as raw room ID
    }
    return trimmed.replace(/[^a-zA-Z0-9_-]/g, "");
}

function VoIPDetector() {
    const initialRoomFromUrl = (() => {
        try {
            const params = new URLSearchParams(window.location.search);
            return parseRoomInput(params.get("room") || "");
        } catch {
            return "";
        }
    })();

    const [roomInput, setRoomInput] = useState(initialRoomFromUrl);
    const [activeRoomId, setActiveRoomId] = useState(initialRoomFromUrl);
    const [copiedInvite, setCopiedInvite] = useState(false);

    // Privacy & consent gate before streaming audio/transcripts off-device
    const [hasPrivacyConsent, setHasPrivacyConsent] = useState(false);
    const hasPrivacyConsentRef = useRef(false);

    const [isConnected, setIsConnected] = useState(false);
    const [isConnecting, setIsConnecting] = useState(false);
    const [isMuted, setIsMuted] = useState(false);

    const [isIncomingMuted, setIsIncomingMuted] = useState(false);
    const [isDetectorEnabled, setIsDetectorEnabled] = useState(true);
    const [isCallShieldEnabled, setIsCallShieldEnabled] = useState(true);
    const callShieldEnabledRef = useRef(true);

    const [error, setError] = useState(null);
    const [errorDetails, setErrorDetails] = useState(null);

    const [connectionState, setConnectionState] = useState("offline");
    const [callRole, setCallRole] = useState("unknown");
    const [callDurationSeconds, setCallDurationSeconds] = useState(0);

    const [detectionResult, setDetectionResult] = useState(null);
    const [voiceStatus, setVoiceStatus] = useState("standby");
    const [analysisCount, setAnalysisCount] = useState(0);

    // CallShield conversation analysis
    const [callShieldTranscript, setCallShieldTranscript] = useState("");
    const [callShieldInterim, setCallShieldInterim] = useState("");
    const [callShieldAnalysis, setCallShieldAnalysis] = useState(null);
    const [callShieldStatus, setCallShieldStatus] = useState("standby");
    const [sttDegradedNotice, setSttDegradedNotice] = useState(null);
    const [providerWarning, setProviderWarning] = useState(null);
    const [showCallShieldPanel, setShowCallShieldPanel] = useState(false);
    const [showThreatAlert, setShowThreatAlert] = useState(false);
    const [threatTimeline, setThreatTimeline] = useState([]);
    const [callSummary, setCallSummary] = useState(null);

    // Dev-only diagnostics state
    const [diagnostics, setDiagnostics] = useState({
        iceState: "new",
        signalingState: "closed",
        remoteTrackCount: 0,
        audioContextState: "closed",
        audioContextSampleRate: 0,
        remoteAudioPlaying: false,
        lastWorkletRms: 0,
        nonSilentFrames: 0,
        windowsProduced: 0,
        windowsSent: 0,
        windowsAnswered: 0,
        windowsSkipped: 0,
        sttEngine: "standby",
        sttStatus: "standby",
        sttReconnects: 0,
        lastTranscriptTime: "—",
        aiProvider: "—",
        lastProviderLatencyMs: null,
        lastProviderError: "none",
    });

    const diagRef = useRef({
        windowsProduced: 0,
        windowsSent: 0,
        windowsAnswered: 0,
        windowsSkipped: 0,
        lastWorkletRms: 0,
        nonSilentFrames: 0,
        sttEngine: "standby",
        sttStatus: "standby",
        sttReconnects: 0,
        lastTranscriptTime: "—",
        aiProvider: "—",
        lastProviderLatencyMs: null,
        lastProviderError: "none",
    });

    const localStreamRef = useRef(null);
    const peerConnectionRef = useRef(null);
    const websocketRef = useRef(null);
    const remoteAudioRef = useRef(null);

    const callShieldWebSocketRef = useRef(null);
    const callShieldConfiguredRef = useRef(false);
    const callShieldAnalysisRef = useRef(null);
    const callShieldTranscriptRef = useRef("");
    const threatTimelineRef = useRef([]);

    const remoteStreamRef = useRef(null);
    const detectorEnabledRef = useRef(true);
    const remoteWindowNumberRef = useRef(0);

    // PCM remote-audio pipeline
    const remoteAudioContextRef = useRef(null);
    const remoteAudioSourceRef = useRef(null);
    const remotePcmWorkletRef = useRef(null);
    const remoteSilentGainRef = useRef(null);

    // Detection queue
    const remoteAnalysisQueueRef = useRef([]);
    const remoteProcessingRef = useRef(false);

    const pendingCandidatesRef = useRef([]);
    const callSessionRef = useRef(0);
    const endingCallRef = useRef(false);
    const remotePipelineStartedRef = useRef(false);

    const voipSessionResultsRef = useRef([]);
    const voipSessionStartRef = useRef(null);
    const voipHistorySavedRef = useRef(false);

    const voipProcessingRef = useRef(false);
    const voipFinalizeTimerRef = useRef(null);
    const durationTimerRef = useRef(null);
    const diagTimerRef = useRef(null);

    const syncDiagnosticsSnapshot = () => {
        if (!IS_DEV) {
            return;
        }
        const pc = peerConnectionRef.current;
        const ac = remoteAudioContextRef.current;
        const audioEl = remoteAudioRef.current;
        const remoteStream = remoteStreamRef.current;

        const remoteTrackCount = remoteStream
            ? remoteStream.getAudioTracks().filter((t) => t.readyState === "live").length
            : 0;
        const remoteAudioPlaying = Boolean(
            audioEl &&
            audioEl.srcObject &&
            !audioEl.paused &&
            !audioEl.muted &&
            audioEl.readyState >= 2
        );

        setDiagnostics({
            iceState: pc ? pc.iceConnectionState : "closed",
            signalingState: pc ? pc.signalingState : "closed",
            remoteTrackCount,
            audioContextState: ac ? ac.state : "closed",
            audioContextSampleRate: ac ? ac.sampleRate : 0,
            remoteAudioPlaying,
            lastWorkletRms: Number(diagRef.current.lastWorkletRms.toFixed(4)),
            nonSilentFrames: diagRef.current.nonSilentFrames,
            windowsProduced: diagRef.current.windowsProduced,
            windowsSent: diagRef.current.windowsSent,
            windowsAnswered: diagRef.current.windowsAnswered,
            windowsSkipped: diagRef.current.windowsSkipped,
            sttEngine: diagRef.current.sttEngine,
            sttStatus: diagRef.current.sttStatus,
            sttReconnects: diagRef.current.sttReconnects,
            lastTranscriptTime: diagRef.current.lastTranscriptTime,
            aiProvider: diagRef.current.aiProvider,
            lastProviderLatencyMs: diagRef.current.lastProviderLatencyMs,
            lastProviderError: diagRef.current.lastProviderError,
        });
    };

    const cleanup = ({ preserveError = false } = {}) => {
        endingCallRef.current = true;

        if (voipFinalizeTimerRef.current) {
            clearTimeout(voipFinalizeTimerRef.current);
            voipFinalizeTimerRef.current = null;
        }

        if (durationTimerRef.current) {
            clearInterval(durationTimerRef.current);
            durationTimerRef.current = null;
        }

        if (diagTimerRef.current) {
            clearInterval(diagTimerRef.current);
            diagTimerRef.current = null;
        }

        // Invalidate all pending detection requests
        callSessionRef.current += 1;
        remotePipelineStartedRef.current = false;

        if (remotePcmWorkletRef.current) {
            try {
                remotePcmWorkletRef.current.port.postMessage("reset");
                remotePcmWorkletRef.current.disconnect();
            } catch {
                // Ignore disconnect errors during teardown
            }
            remotePcmWorkletRef.current = null;
        }

        if (remoteAudioSourceRef.current) {
            try {
                remoteAudioSourceRef.current.disconnect();
            } catch {
                // Ignore
            }
            remoteAudioSourceRef.current = null;
        }

        if (remoteSilentGainRef.current) {
            try {
                remoteSilentGainRef.current.disconnect();
            } catch {
                // Ignore
            }
            remoteSilentGainRef.current = null;
        }

        if (remoteAudioContextRef.current) {
            const ac = remoteAudioContextRef.current;
            remoteAudioContextRef.current = null;
            ac.close().catch(() => {});
        }

        if (remoteStreamRef.current) {
            try {
                remoteStreamRef.current.getTracks().forEach((track) => track.stop());
            } catch {
                // Ignore
            }
            remoteStreamRef.current = null;
        }

        if (remoteAudioRef.current) {
            try {
                remoteAudioRef.current.pause();
                remoteAudioRef.current.srcObject = null;
            } catch {
                // Ignore
            }
        }

        remoteAnalysisQueueRef.current = [];
        remoteProcessingRef.current = false;
        voipProcessingRef.current = false;
        remoteWindowNumberRef.current = 0;

        if (peerConnectionRef.current) {
            try {
                peerConnectionRef.current.onicecandidate = null;
                peerConnectionRef.current.ontrack = null;
                peerConnectionRef.current.onconnectionstatechange = null;
                peerConnectionRef.current.oniceconnectionstatechange = null;
                peerConnectionRef.current.onsignalingstatechange = null;
                peerConnectionRef.current.close();
            } catch {
                // Ignore
            }
            peerConnectionRef.current = null;
        }

        if (websocketRef.current) {
            const ws = websocketRef.current;
            websocketRef.current = null;
            try {
                ws.onclose = null;
                ws.onerror = null;
                ws.onmessage = null;
                if (ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ type: "leave" }));
                }
                ws.close();
            } catch {
                // Ignore
            }
        }

        if (callShieldWebSocketRef.current) {
            const csWs = callShieldWebSocketRef.current;
            callShieldWebSocketRef.current = null;
            try {
                csWs.onclose = null;
                csWs.onerror = null;
                csWs.onmessage = null;
                csWs.close();
            } catch {
                // Ignore
            }
        }
        callShieldConfiguredRef.current = false;

        if (localStreamRef.current) {
            localStreamRef.current.getTracks().forEach((track) => track.stop());
            localStreamRef.current = null;
        }

        pendingCandidatesRef.current = [];

        setIsConnected(false);
        setIsConnecting(false);
        setIsMuted(false);
        setIsIncomingMuted(false);
        setCallDurationSeconds(0);
        setVoiceStatus("standby");

        setIsDetectorEnabled(true);
        detectorEnabledRef.current = true;

        setIsCallShieldEnabled(true);
        callShieldEnabledRef.current = true;

        setCallShieldStatus("standby");
        setCallShieldInterim("");
        setConnectionState("offline");
        setCallRole("unknown");

        if (!preserveError) {
            setError(null);
            setErrorDetails(null);
        }

        syncDiagnosticsSnapshot();
    };

    const startLocalMicrophone = async (peerConnection) => {
        if (localStreamRef.current) {
            const existingTrackIds = new Set(
                peerConnection
                    .getSenders()
                    .map((s) => s.track?.id)
                    .filter(Boolean)
            );
            localStreamRef.current.getTracks().forEach((track) => {
                if (!existingTrackIds.has(track.id)) {
                    peerConnection.addTrack(track, localStreamRef.current);
                }
            });
            return localStreamRef.current;
        }

        const stream = await requestMicrophoneStream();

        const audioTrack = stream.getAudioTracks()[0];
        console.log("SecureVoiceBank VOIP MIC SETTINGS:", audioTrack?.getSettings?.());
        console.log("SecureVoiceBank VOIP MIC CAPABILITIES:", audioTrack?.getCapabilities?.());

        localStreamRef.current = stream;

        stream.getTracks().forEach((track) => {
            peerConnection.addTrack(track, stream);
        });

        return stream;
    };

    const float32ToWavBlob = (samples, sampleRate) => {
        const buffer = new ArrayBuffer(44 + samples.length * 2);
        const view = new DataView(buffer);

        const writeString = (offset, string) => {
            for (let i = 0; i < string.length; i++) {
                view.setUint8(offset + i, string.charCodeAt(i));
            }
        };

        writeString(0, "RIFF");
        view.setUint32(4, 36 + samples.length * 2, true);
        writeString(8, "WAVE");
        writeString(12, "fmt ");
        view.setUint32(16, 16, true);
        view.setUint16(20, 1, true);
        view.setUint16(22, 1, true);
        view.setUint32(24, sampleRate, true);
        view.setUint32(28, sampleRate * 2, true);
        view.setUint16(32, 2, true);
        view.setUint16(34, 16, true);
        writeString(36, "data");
        view.setUint32(40, samples.length * 2, true);

        let offset = 44;
        for (let i = 0; i < samples.length; i++) {
            const sample = Math.max(-1, Math.min(1, samples[i]));
            const value = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
            view.setInt16(offset, value, true);
            offset += 2;
        }

        return new Blob([view], { type: "audio/wav" });
    };

    const float32ToInt16Buffer = (samples) => {
        const int16Samples = new Int16Array(samples.length);
        for (let i = 0; i < samples.length; i++) {
            const sample = Math.max(-1, Math.min(1, samples[i]));
            int16Samples[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
        }
        return int16Samples.buffer;
    };

    const connectCallShield = (sessionId) => {
        if (!hasPrivacyConsentRef.current || !callShieldEnabledRef.current) {
            return;
        }

        if (
            callShieldWebSocketRef.current &&
            (callShieldWebSocketRef.current.readyState === WebSocket.OPEN ||
                callShieldWebSocketRef.current.readyState === WebSocket.CONNECTING)
        ) {
            return;
        }

        const websocket = new WebSocket(getWsUrl("/ws/callshield"));
        callShieldWebSocketRef.current = websocket;
        callShieldConfiguredRef.current = false;

        websocket.onopen = () => {
            if (sessionId !== callSessionRef.current) {
                websocket.close();
                return;
            }
            console.log("CALLSHIELD WebSocket connected.");
            callShieldConfiguredRef.current = false;

            // Send config immediately if AudioContext is already live
            const ac = remoteAudioContextRef.current;
            if (ac && ac.sampleRate) {
                websocket.send(
                    JSON.stringify({
                        type: "config",
                        sample_rate: ac.sampleRate,
                    })
                );
                callShieldConfiguredRef.current = true;
            }
        };

        websocket.onmessage = (event) => {
            if (sessionId !== callSessionRef.current) {
                return;
            }
            try {
                const message = JSON.parse(event.data);

                if (message.type === "status") {
                    const nextStatus = message.status || "connected";
                    setCallShieldStatus(nextStatus);
                    if (message.stt_engine) {
                        diagRef.current.sttEngine = message.stt_engine;
                    }
                    diagRef.current.sttStatus = nextStatus;
                    if (typeof message.reconnect_count === "number") {
                        diagRef.current.sttReconnects = message.reconnect_count;
                    }

                    if (message.degraded || nextStatus === "degraded" || nextStatus === "reconnecting") {
                        setSttDegradedNotice(
                            message.notice ||
                                (message.stt_engine === "vosk"
                                    ? "Degraded mode: using local Vosk speech-to-text."
                                    : "Speech-to-text reconnecting...")
                        );
                    } else if (nextStatus === "connected") {
                        setSttDegradedNotice(null);
                    }
                    syncDiagnosticsSnapshot();
                    return;
                }

                if (message.type === "provider-warning") {
                    setProviderWarning(message.message || "AI provider degraded; using local security rules.");
                    diagRef.current.aiProvider = message.provider || "local-rules";
                    diagRef.current.lastProviderError = message.message || "provider unavailable";
                    syncDiagnosticsSnapshot();
                    return;
                }

                if (message.type === "transcript") {
                    if (message.stt_engine) {
                        diagRef.current.sttEngine = message.stt_engine;
                    }
                    diagRef.current.lastTranscriptTime = new Date().toLocaleTimeString([], {
                        hour: "2-digit",
                        minute: "2-digit",
                        second: "2-digit",
                    });

                    if (message.is_final && message.text) {
                        const updatedTranscript = callShieldTranscriptRef.current
                            ? `${callShieldTranscriptRef.current} ${message.text}`
                            : message.text;
                        callShieldTranscriptRef.current = updatedTranscript;
                        setCallShieldTranscript(updatedTranscript);
                        setCallShieldInterim("");
                    } else if (!message.is_final && message.text) {
                        // Interim replaces interim
                        setCallShieldInterim(message.text);
                    }
                    syncDiagnosticsSnapshot();
                    return;
                }

                if (message.type === "scam-analysis") {
                    const analysis = message.analysis || null;
                    callShieldAnalysisRef.current = analysis;

                    setCallShieldAnalysis(analysis);
                    setCallShieldStatus("analyzed");

                    if (message.provider) {
                        diagRef.current.aiProvider = message.provider;
                    }
                    if (typeof message.latency_ms === "number") {
                        diagRef.current.lastProviderLatencyMs = message.latency_ms;
                    }
                    if (message.fallback_used || message.provider_warning) {
                        setProviderWarning(
                            message.provider_warning ||
                                "Cloud AI provider unavailable; showing local security rules assessment."
                        );
                        diagRef.current.lastProviderError =
                            message.provider_error || message.provider_warning || "fallback used";
                    } else {
                        setProviderWarning(null);
                        diagRef.current.lastProviderError = "none";
                    }

                    if (analysis) {
                        const riskLevel = String(analysis.risk_level || "LOW").toUpperCase();
                        const riskScore = Number(analysis.risk_score) || 0;

                        const timelineEntry = {
                            id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
                            time: new Date().toLocaleTimeString([], {
                                hour: "2-digit",
                                minute: "2-digit",
                                second: "2-digit",
                            }),
                            riskLevel,
                            riskScore,
                            reasons: Array.isArray(analysis.reasons) ? analysis.reasons : [],
                        };

                        threatTimelineRef.current = [
                            ...threatTimelineRef.current,
                            timelineEntry,
                        ];
                        setThreatTimeline(threatTimelineRef.current);

                        if (["HIGH", "CRITICAL"].includes(riskLevel)) {
                            setShowThreatAlert(true);
                        }
                    }

                    syncDiagnosticsSnapshot();
                    return;
                }

                if (message.type === "scam-analysis-error") {
                    console.error("CALLSHIELD AI ANALYSIS ERROR:", message.message);
                    setProviderWarning(message.message || "Conversation analysis provider error.");
                    diagRef.current.lastProviderError = message.message || "analysis error";
                    syncDiagnosticsSnapshot();
                    return;
                }
            } catch (err) {
                console.error("Invalid CallShield message:", err);
            }
        };

        websocket.onerror = (event) => {
            console.error("CALLSHIELD WebSocket error:", event);
            if (sessionId === callSessionRef.current) {
                setProviderWarning("CallShield connection interrupted.");
                diagRef.current.lastProviderError = "CallShield WebSocket error";
                syncDiagnosticsSnapshot();
            }
        };

        websocket.onclose = () => {
            callShieldConfiguredRef.current = false;
            if (callShieldWebSocketRef.current === websocket) {
                callShieldWebSocketRef.current = null;
            }
        };
    };

    const analyzeRemoteAudioWindow = async (blob, windowNumber, sessionId) => {
        try {
            voipProcessingRef.current = true;

            if (sessionId !== callSessionRef.current) {
                return;
            }

            if (!detectorEnabledRef.current) {
                return;
            }

            setVoiceStatus("analyzing");
            diagRef.current.windowsSent += 1;
            syncDiagnosticsSnapshot();

            const formData = new FormData();
            formData.append("file", blob, `voip_window_${windowNumber}.wav`);

            const response = await fetch(getApiUrl("/api/live-detect"), {
                method: "POST",
                body: formData,
            });

            if (!response.ok) {
                let errDetail = `Detection server returned ${response.status}`;
                try {
                    const errJson = await response.json();
                    if (errJson.detail) errDetail = errJson.detail;
                } catch {
                    // Ignore
                }
                throw new Error(errDetail);
            }

            const data = await response.json();

            if (sessionId !== callSessionRef.current) {
                return;
            }

            diagRef.current.windowsAnswered += 1;
            syncDiagnosticsSnapshot();

            if (data.speech_detected === false) {
                setDetectionResult(null);
                setVoiceStatus("silence");
                return;
            }

            if (data.detection) {
                const result = data.detection;

                voipSessionResultsRef.current.push({
                    verdict: result.verdict,
                    confidence: Number(result.confidence) || 0,
                    aiProbability: Number(result.maximum_ai_probability) || 0,
                    aiProbabilityAverage: Number(result.ai_probability) || 0,
                    genuineProbability: Number(result.genuine_probability) || 0,
                    model: result.model || "DF-Arena 1B",
                });

                setDetectionResult(result);
                setVoiceStatus("speech");
                setAnalysisCount((previous) => previous + 1);
            }
        } catch (err) {
            console.error("VoIP audio analysis failed:", err);
            if (sessionId === callSessionRef.current) {
                setError(`Voice analysis unavailable: ${err.message}`);
                setVoiceStatus("standby");
            }
        } finally {
            voipProcessingRef.current = false;
        }
    };

    const processRemoteAnalysisQueue = async () => {
        if (remoteProcessingRef.current) {
            return;
        }

        remoteProcessingRef.current = true;
        try {
            while (remoteAnalysisQueueRef.current.length > 0) {
                const item = remoteAnalysisQueueRef.current.shift();
                if (!item) {
                    continue;
                }
                await analyzeRemoteAudioWindow(item.blob, item.windowNumber, item.sessionId);
            }
        } finally {
            remoteProcessingRef.current = false;
        }
    };

    const startRemotePCMRecording = async (stream, sessionId) => {
        if (!stream || remotePipelineStartedRef.current) {
            return;
        }

        if (!stream.getAudioTracks().length) {
            console.error("Remote stream has no audio tracks.");
            return;
        }

        remotePipelineStartedRef.current = true;

        try {
            const audioContext = new AudioContext();
            remoteAudioContextRef.current = audioContext;

            if (audioContext.state === "suspended") {
                await audioContext.resume();
            }

            if (sessionId !== callSessionRef.current) {
                audioContext.close().catch(() => {});
                return;
            }

            // Send CallShield config now that we know the true AudioContext sampleRate
            const csWs = callShieldWebSocketRef.current;
            if (
                csWs &&
                csWs.readyState === WebSocket.OPEN &&
                !callShieldConfiguredRef.current
            ) {
                csWs.send(
                    JSON.stringify({
                        type: "config",
                        sample_rate: audioContext.sampleRate,
                    })
                );
                callShieldConfiguredRef.current = true;
            }

            await audioContext.audioWorklet.addModule(pcmWorkletUrl);

            if (sessionId !== callSessionRef.current) {
                audioContext.close().catch(() => {});
                return;
            }

            const source = audioContext.createMediaStreamSource(stream);
            remoteAudioSourceRef.current = source;

            const worklet = new AudioWorkletNode(audioContext, "pcm-recorder-processor");
            remotePcmWorkletRef.current = worklet;

            const silentGain = audioContext.createGain();
            silentGain.gain.value = 0;
            remoteSilentGainRef.current = silentGain;

            source.connect(worklet);
            worklet.connect(silentGain);
            silentGain.connect(audioContext.destination);

            worklet.port.onmessage = (event) => {
                if (sessionId !== callSessionRef.current) {
                    return;
                }

                const msgType = event.data?.type;
                const samples = event.data?.samples;
                const sampleRate = event.data?.sampleRate;
                const rms = Number(event.data?.rms || 0);

                if (!samples || !samples.length) {
                    return;
                }

                diagRef.current.lastWorkletRms = rms;
                if (rms > 0.0005) {
                    diagRef.current.nonSilentFrames += 1;
                }

                // 1. Stream ~200ms PCM frames to CallShield STT (no double resampling)
                if (msgType === "stream") {
                    if (hasPrivacyConsentRef.current && callShieldEnabledRef.current) {
                        const callShieldWebSocket = callShieldWebSocketRef.current;
                        if (
                            callShieldWebSocket &&
                            callShieldWebSocket.readyState === WebSocket.OPEN
                        ) {
                            if (!callShieldConfiguredRef.current) {
                                callShieldWebSocket.send(
                                    JSON.stringify({
                                        type: "config",
                                        sample_rate: sampleRate,
                                    })
                                );
                                callShieldConfiguredRef.current = true;
                            }
                            const pcmBuffer = float32ToInt16Buffer(samples);
                            callShieldWebSocket.send(pcmBuffer);
                        }
                    }
                    return;
                }

                // 2. 4-second audio window for DF-Arena 1B
                if (msgType !== "audio") {
                    return;
                }

                diagRef.current.windowsProduced += 1;
                syncDiagnosticsSnapshot();

                if (!detectorEnabledRef.current) {
                    return;
                }

                const blob = float32ToWavBlob(samples, sampleRate);
                const windowNumber = remoteWindowNumberRef.current;
                remoteWindowNumberRef.current += 1;

                // Bound queue to prevent unbounded lag; track skipped windows cleanly
                if (remoteAnalysisQueueRef.current.length >= 2) {
                    remoteAnalysisQueueRef.current.shift();
                    diagRef.current.windowsSkipped += 1;
                    syncDiagnosticsSnapshot();
                }

                remoteAnalysisQueueRef.current.push({
                    blob,
                    windowNumber,
                    sessionId,
                });

                processRemoteAnalysisQueue();
            };

            worklet.port.onmessageerror = (err) => {
                console.error("Remote PCM worklet message error:", err);
            };

            worklet.onprocessorerror = (err) => {
                console.error("Remote PCM processor error:", err);
            };

            syncDiagnosticsSnapshot();
        } catch (err) {
            remotePipelineStartedRef.current = false;
            console.error("Failed to start remote PCM analysis:", err);
            setError(`Remote audio analysis failed: ${err.message}`);
        }
    };

    const createPeerConnection = (sessionId) => {
        const peerConnection = new RTCPeerConnection({
            iceServers: [
                {
                    urls: "stun:stun.l.google.com:19302",
                },
            ],
        });

        peerConnection.onicecandidate = (event) => {
            if (
                event.candidate &&
                websocketRef.current &&
                websocketRef.current.readyState === WebSocket.OPEN
            ) {
                websocketRef.current.send(
                    JSON.stringify({
                        type: "ice-candidate",
                        candidate: event.candidate,
                    })
                );
            }
        };

        peerConnection.oniceconnectionstatechange = () => {
            syncDiagnosticsSnapshot();
        };

        peerConnection.onsignalingstatechange = () => {
            syncDiagnosticsSnapshot();
        };

        peerConnection.ontrack = (event) => {
            if (sessionId !== callSessionRef.current) {
                return;
            }

            const remoteStream = event.streams[0] || new MediaStream([event.track]);
            remoteStreamRef.current = remoteStream;

            // Attach remote audio to an active playing <audio> element (required by Chrome so WebRTC audio decodes non-silent PCM)
            if (remoteAudioRef.current) {
                remoteAudioRef.current.srcObject = remoteStream;
                remoteAudioRef.current.muted = isIncomingMuted;
                remoteAudioRef.current.play().catch((err) => {
                    console.log("Autoplay waiting for user interaction:", err);
                });
            }

            if (hasPrivacyConsentRef.current) {
                setShowCallShieldPanel(true);
                connectCallShield(sessionId);
            }

            startRemotePCMRecording(remoteStream, sessionId);
            syncDiagnosticsSnapshot();
        };

        peerConnection.onconnectionstatechange = () => {
            if (sessionId !== callSessionRef.current) {
                return;
            }

            const state = peerConnection.connectionState;
            setConnectionState(state);

            if (state === "connected") {
                setIsConnected(true);
                setIsConnecting(false);
                if (!voipSessionStartRef.current) {
                    voipSessionStartRef.current = Date.now();
                }
                if (!durationTimerRef.current) {
                    durationTimerRef.current = setInterval(() => {
                        if (voipSessionStartRef.current) {
                            setCallDurationSeconds(
                                Math.floor((Date.now() - voipSessionStartRef.current) / 1000)
                            );
                        }
                    }, 1000);
                }
            }

            if (state === "failed" || state === "closed") {
                setIsConnected(false);
                setIsConnecting(false);
            }

            syncDiagnosticsSnapshot();
        };

        peerConnectionRef.current = peerConnection;
        return peerConnection;
    };

    const handleOffer = async (offer, sessionId) => {
        const peerConnection = peerConnectionRef.current;
        if (!peerConnection || sessionId !== callSessionRef.current) {
            return;
        }

        // Start local microphone BEFORE creating answer so call is bidirectional (two-way audio)
        await startLocalMicrophone(peerConnection);

        await peerConnection.setRemoteDescription(new RTCSessionDescription(offer));

        for (const candidate of pendingCandidatesRef.current) {
            try {
                await peerConnection.addIceCandidate(new RTCIceCandidate(candidate));
            } catch (err) {
                console.error("Failed to flush ICE candidate:", err);
            }
        }
        pendingCandidatesRef.current = [];

        const answer = await peerConnection.createAnswer();
        await peerConnection.setLocalDescription(answer);

        if (
            websocketRef.current &&
            websocketRef.current.readyState === WebSocket.OPEN
        ) {
            websocketRef.current.send(
                JSON.stringify({
                    type: "answer",
                    answer,
                })
            );
        }
    };

    const handleAnswer = async (answer, sessionId) => {
        const peerConnection = peerConnectionRef.current;
        if (!peerConnection || sessionId !== callSessionRef.current) {
            return;
        }

        await peerConnection.setRemoteDescription(new RTCSessionDescription(answer));

        for (const candidate of pendingCandidatesRef.current) {
            try {
                await peerConnection.addIceCandidate(new RTCIceCandidate(candidate));
            } catch (err) {
                console.error("Failed to flush ICE candidate:", err);
            }
        }
        pendingCandidatesRef.current = [];
    };

    const handleIceCandidate = async (candidate, sessionId) => {
        const peerConnection = peerConnectionRef.current;
        if (!peerConnection || sessionId !== callSessionRef.current) {
            return;
        }

        if (peerConnection.remoteDescription) {
            try {
                await peerConnection.addIceCandidate(new RTCIceCandidate(candidate));
            } catch (err) {
                console.error("Failed to add ICE candidate:", err);
            }
        } else {
            pendingCandidatesRef.current.push(candidate);
        }
    };

    const startCall = async (targetRoomId) => {
        const normalizedRoom = parseRoomInput(targetRoomId) || generateRoomCode();

        // Clear any leftover resources before starting a fresh call
        cleanup();
        endingCallRef.current = false;

        setActiveRoomId(normalizedRoom);
        setRoomInput(normalizedRoom);

        // Clear results from the previous call.
        setDetectionResult(null);
        setVoiceStatus("standby");
        setAnalysisCount(0);

        setCallShieldTranscript("");
        callShieldTranscriptRef.current = "";
        setCallShieldInterim("");
        setCallShieldAnalysis(null);
        setCallShieldStatus(hasPrivacyConsentRef.current ? "standby" : "disabled");
        setSttDegradedNotice(null);
        setProviderWarning(null);

        setIsCallShieldEnabled(hasPrivacyConsentRef.current);
        callShieldEnabledRef.current = hasPrivacyConsentRef.current;

        setShowCallShieldPanel(hasPrivacyConsentRef.current);
        setShowThreatAlert(false);
        setThreatTimeline([]);
        setCallSummary(null);
        callShieldAnalysisRef.current = null;
        threatTimelineRef.current = [];

        diagRef.current = {
            windowsProduced: 0,
            windowsSent: 0,
            windowsAnswered: 0,
            windowsSkipped: 0,
            lastWorkletRms: 0,
            nonSilentFrames: 0,
            sttEngine: hasPrivacyConsentRef.current ? "connecting" : "disabled",
            sttStatus: hasPrivacyConsentRef.current ? "connecting" : "disabled",
            sttReconnects: 0,
            lastTranscriptTime: "—",
            aiProvider: "—",
            lastProviderLatencyMs: null,
            lastProviderError: "none",
        };

        const sessionId = callSessionRef.current + 1;
        callSessionRef.current = sessionId;

        try {
            setError(null);
            setErrorDetails(null);
            setIsConnecting(true);
            setConnectionState("connecting");
            setCallRole("unknown");

            voipSessionResultsRef.current = [];
            voipSessionStartRef.current = null;
            voipHistorySavedRef.current = false;

            const peerConnection = createPeerConnection(sessionId);

            if (IS_DEV && !diagTimerRef.current) {
                diagTimerRef.current = setInterval(syncDiagnosticsSnapshot, 500);
            }

            const websocket = new WebSocket(getWsUrl(`/ws/${normalizedRoom}`));
            websocketRef.current = websocket;

            websocket.onopen = () => {
                if (sessionId !== callSessionRef.current) {
                    websocket.close();
                    return;
                }
                websocket.send(JSON.stringify({ type: "join" }));
            };

            websocket.onmessage = async (event) => {
                if (sessionId !== callSessionRef.current) {
                    return;
                }

                const message = JSON.parse(event.data);

                if (message.type === "room-full" || message.type === "room-limit") {
                    setError(message.message || "This call room is currently unavailable.");
                    cleanup({ preserveError: true });
                    return;
                }

                if (message.type === "waiting") {
                    setCallRole("caller");
                    setConnectionState("waiting");
                    setIsConnecting(true);
                    return;
                }

                if (message.type === "peer-present") {
                    setCallRole("participant");
                    setConnectionState("connecting");
                    setIsConnecting(true);
                    return;
                }

                if (message.type === "peer-joined") {
                    setCallRole("caller");
                    setConnectionState("connecting");

                    try {
                        await startLocalMicrophone(peerConnection);
                        if (sessionId !== callSessionRef.current) {
                            return;
                        }
                        const offer = await peerConnection.createOffer();
                        await peerConnection.setLocalDescription(offer);

                        if (websocket.readyState === WebSocket.OPEN) {
                            websocket.send(
                                JSON.stringify({
                                    type: "offer",
                                    offer,
                                })
                            );
                        }
                    } catch (microphoneError) {
                        console.error("Could not start caller microphone:", microphoneError);
                        const formatted = formatMicrophoneError(microphoneError);
                        setError(formatted.message);
                        setErrorDetails(formatted.technicalDetails);
                        cleanup({ preserveError: true });
                    }
                    return;
                }

                if (message.type === "offer") {
                    setCallRole("participant");
                    if (hasPrivacyConsentRef.current) {
                        setShowCallShieldPanel(true);
                    }
                    try {
                        await handleOffer(message.offer, sessionId);
                    } catch (offerErr) {
                        console.error("Failed to handle incoming offer:", offerErr);
                        const formatted = formatMicrophoneError(offerErr);
                        setError(formatted.message);
                        setErrorDetails(formatted.technicalDetails);
                        cleanup({ preserveError: true });
                    }
                    return;
                }

                if (message.type === "answer") {
                    await handleAnswer(message.answer, sessionId);
                    return;
                }

                if (message.type === "ice-candidate") {
                    await handleIceCandidate(message.candidate, sessionId);
                    return;
                }

                if (message.type === "peer-left") {
                    setError("The other participant ended the call.");
                    finalizeVoipSession({ preserveError: true });
                    return;
                }
            };

            websocket.onerror = () => {
                if (sessionId !== callSessionRef.current || endingCallRef.current) {
                    return;
                }
                setError("Could not connect to the signaling server. Please verify the backend is running.");
                cleanup({ preserveError: true });
            };

            websocket.onclose = () => {
                if (sessionId !== callSessionRef.current || endingCallRef.current) {
                    return;
                }
                setError("Connection to the backend server was lost. Call ended.");
                finalizeVoipSession({ skipWait: true, preserveError: true });
            };
        } catch (err) {
            console.error("Could not start VoIP session:", err);
            setError(err.message || "Could not start the VoIP session.");
            cleanup({ preserveError: true });
        }
    };

    const handleCreateCall = () => {
        const newRoom = generateRoomCode();
        startCall(newRoom);
    };

    const handleJoinCall = () => {
        const parsed = parseRoomInput(roomInput);
        if (!parsed) {
            setError("Enter a room code or paste an invite link to join a call.");
            return;
        }
        startCall(parsed);
    };

    const handleCopyInvite = async () => {
        const room = activeRoomId || parseRoomInput(roomInput);
        if (!room) {
            return;
        }
        const inviteUrl = `${window.location.origin}/?room=${room}`;
        try {
            if (navigator.clipboard?.writeText) {
                await navigator.clipboard.writeText(inviteUrl);
            }
        } catch {
            // Clipboard may be restricted in headless mode; still show room code
        }
        setCopiedInvite(true);
        setTimeout(() => setCopiedInvite(false), 2000);
    };

    const saveVoipSessionToHistory = () => {
        if (voipHistorySavedRef.current) {
            return;
        }

        const results = voipSessionResultsRef.current;
        const latestCallShield = callShieldAnalysisRef.current;

        const speechResults = (results || []).filter(
            (result) => result.verdict === "AI" || result.verdict === "GENUINE"
        );

        // Save if we completed at least one DF-Arena voice window OR a CallShield assessment
        if (speechResults.length === 0 && !latestCallShield) {
            return;
        }

        const totalWindows = Math.max(remoteWindowNumberRef.current, speechResults.length);
        const speechWindows = speechResults.length;
        const aiWindows = speechResults.filter((r) => r.verdict === "AI").length;
        const genuineWindows = speechResults.filter((r) => r.verdict === "GENUINE").length;
        const silenceWindows = Math.max(0, totalWindows - speechWindows);

        const averageAiProbability =
            speechWindows > 0
                ? speechResults.reduce((s, r) => s + Number(r.aiProbabilityAverage || 0), 0) /
                  speechWindows
                : 0;
        const averageGenuineProbability = speechWindows > 0 ? 100 - averageAiProbability : 0;
        const peakAiProbability =
            speechWindows > 0
                ? Math.max(...speechResults.map((r) => Number(r.aiProbability || 0)))
                : 0;

        const AI_THRESHOLD = 45;
        const isAI = speechWindows > 0 && averageAiProbability >= AI_THRESHOLD;
        const sessionConfidence = isAI ? averageAiProbability : averageGenuineProbability;

        const duration = voipSessionStartRef.current
            ? (Date.now() - voipSessionStartRef.current) / 1000
            : 0;

        if (isHistoryAutoSaveEnabled()) {
            saveHistory({
                source: "VoIP Monitor",
                verdict: isAI ? "AI" : "GENUINE",
                confidence: Number(sessionConfidence.toFixed(2)),
                averageAi: Number(averageAiProbability.toFixed(2)),
                genuineProbability: Number(averageGenuineProbability.toFixed(2)),
                peakAi: Number(peakAiProbability.toFixed(2)),
                windowsAnalyzed: totalWindows,
                speechWindows,
                aiWindows,
                genuineWindows,
                silenceWindows,
                threshold: AI_THRESHOLD,
                duration: Number(duration.toFixed(1)),
                model: speechResults[0]?.model || "DF-Arena 1B",

                ...(latestCallShield
                    ? {
                        callShieldRiskLevel: latestCallShield.risk_level || "LOW",
                        callShieldRiskScore: Number(latestCallShield.risk_score || 0),
                        callShieldReasons: Array.isArray(latestCallShield.reasons)
                            ? latestCallShield.reasons
                            : [],
                        callShieldRecommendation: latestCallShield.recommendation || "",
                        callShieldTranscript: callShieldTranscriptRef.current || "",
                    }
                    : {}),

                conversationRisk: latestCallShield?.risk_level || "UNKNOWN",
                conversationRiskScore: Number(latestCallShield?.risk_score) || 0,
                threatCount: threatTimelineRef.current.length,
                threatTimeline: threatTimelineRef.current.map((event) => ({
                    time: event.time,
                    riskLevel: event.riskLevel,
                    riskScore: event.riskScore,
                    reason: event.reasons?.[0] || "",
                })),
                threatReasons: Array.isArray(latestCallShield?.reasons)
                    ? latestCallShield.reasons.slice(0, 5)
                    : [],
                conversationRecommendation: latestCallShield?.recommendation || "",
            });
        }

        voipHistorySavedRef.current = true;
    };

    const finalizeVoipSession = ({ skipWait = false, preserveError = false } = {}) => {
        if (voipHistorySavedRef.current) {
            cleanup({ preserveError });
            return;
        }

        // Prevent duplicate calls while waiting
        endingCallRef.current = true;

        const analysisStillProcessing =
            !skipWait &&
            (voipProcessingRef.current ||
                remoteProcessingRef.current ||
                remoteAnalysisQueueRef.current.length > 0);

        if (analysisStillProcessing) {
            if (!voipFinalizeTimerRef.current) {
                voipFinalizeTimerRef.current = setTimeout(() => {
                    voipFinalizeTimerRef.current = null;
                    finalizeVoipSession({ skipWait: true, preserveError });
                }, 400);
            }
            return;
        }

        const results = voipSessionResultsRef.current;
        const totalWindows = results.length;
        const aiWindows = results.filter((r) => r.verdict === "AI").length;
        const genuineWindows = results.filter((r) => r.verdict === "GENUINE").length;

        const averageAiProbability =
            totalWindows > 0
                ? results.reduce((s, r) => s + Number(r.aiProbabilityAverage || 0), 0) /
                  totalWindows
                : 0;
        const averageGenuineProbability =
            totalWindows > 0
                ? results.reduce((s, r) => s + Number(r.genuineProbability || 0), 0) /
                  totalWindows
                : 0;
        const peakAiProbability =
            totalWindows > 0
                ? Math.max(...results.map((r) => Number(r.aiProbability || 0)))
                : 0;
        const duration = voipSessionStartRef.current
            ? (Date.now() - voipSessionStartRef.current) / 1000
            : 0;

        const latestCallShield = callShieldAnalysisRef.current;
        const latestThreatTimeline = threatTimelineRef.current;

        if (totalWindows > 0 || latestCallShield) {
            setCallSummary({
                duration,
                totalWindows,
                aiWindows,
                genuineWindows,
                averageAiProbability,
                averageGenuineProbability,
                peakAiProbability,
                riskLevel: latestCallShield?.risk_level || "UNKNOWN",
                riskScore: Number(latestCallShield?.risk_score) || 0,
                threatCount: latestThreatTimeline.length,
                reasons: Array.isArray(latestCallShield?.reasons)
                    ? latestCallShield.reasons
                    : [],
                recommendation:
                    latestCallShield?.recommendation || "No recommendation available.",
            });
        }

        saveVoipSessionToHistory();
        cleanup({ preserveError });
    };

    const endCall = () => {
        finalizeVoipSession();
    };

    const toggleMute = () => {
        if (!localStreamRef.current) {
            return;
        }
        const nextMuted = !isMuted;
        localStreamRef.current.getAudioTracks().forEach((track) => {
            track.enabled = !nextMuted;
        });
        setIsMuted(nextMuted);
    };

    const toggleIncomingMute = () => {
        if (!remoteAudioRef.current) {
            return;
        }
        const nextMuted = !remoteAudioRef.current.muted;
        remoteAudioRef.current.muted = nextMuted;
        setIsIncomingMuted(nextMuted);
        syncDiagnosticsSnapshot();
    };

    const toggleCallShield = () => {
        if (!isConnected) {
            return;
        }
        if (!hasPrivacyConsentRef.current) {
            setError("Please accept the CallShield privacy notice before enabling CallShield.");
            return;
        }

        const nextEnabled = !callShieldEnabledRef.current;
        callShieldEnabledRef.current = nextEnabled;
        setIsCallShieldEnabled(nextEnabled);

        if (!nextEnabled) {
            setCallShieldStatus("disabled");
            return;
        }

        setShowCallShieldPanel(true);
        setCallShieldStatus("standby");

        const websocket = callShieldWebSocketRef.current;
        if (!websocket || websocket.readyState !== WebSocket.OPEN) {
            connectCallShield(callSessionRef.current);
        }
    };

    const toggleDetector = () => {
        if (!isConnected) {
            return;
        }
        const nextEnabled = !detectorEnabledRef.current;
        detectorEnabledRef.current = nextEnabled;
        setIsDetectorEnabled(nextEnabled);

        if (!nextEnabled) {
            remoteAnalysisQueueRef.current = [];
            setVoiceStatus("standby");
        } else {
            setVoiceStatus("standby");
        }
    };

    // Dev-only debug helpers for automated Playwright failure drills
    useEffect(() => {
        if (!IS_DEV) {
            return undefined;
        }
        window.__svbVoipDebug = {
            killSttSocket: () => {
                const ws = callShieldWebSocketRef.current;
                if (ws && ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ type: "debug-kill-stt" }));
                    return true;
                }
                return false;
            },
            simulateAiError: (mode) => {
                const ws = callShieldWebSocketRef.current;
                if (ws && ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ type: "debug-simulate-ai-error", mode }));
                    return true;
                }
                return false;
            },
            getState: () => ({
                isConnected,
                isConnecting,
                connectionState,
                activeRoomId,
                diagnostics: diagRef.current,
                pcState: peerConnectionRef.current?.connectionState || "none",
                iceState: peerConnectionRef.current?.iceConnectionState || "none",
                signalingState: peerConnectionRef.current?.signalingState || "none",
                wsState: websocketRef.current?.readyState ?? -1,
                csWsState: callShieldWebSocketRef.current?.readyState ?? -1,
                acState: remoteAudioContextRef.current?.state || "closed",
                acSampleRate: remoteAudioContextRef.current?.sampleRate || 0,
                remoteTracks: remoteStreamRef.current?.getAudioTracks()?.length || 0,
                localTracks: localStreamRef.current?.getAudioTracks()?.length || 0,
                remoteAudioPaused: remoteAudioRef.current ? remoteAudioRef.current.paused : true,
                remoteAudioMuted: remoteAudioRef.current ? remoteAudioRef.current.muted : true,
                remoteAudioReadyState: remoteAudioRef.current ? remoteAudioRef.current.readyState : 0,
                transcriptFinal: callShieldTranscriptRef.current,
                analysis: callShieldAnalysisRef.current,
            }),
        };
        return () => {
            delete window.__svbVoipDebug;
        };
    }, [isConnected, isConnecting, connectionState, activeRoomId]);

    useEffect(() => {
        const handleBeforeUnload = () => {
            cleanup();
        };
        window.addEventListener("beforeunload", handleBeforeUnload);
        return () => {
            window.removeEventListener("beforeunload", handleBeforeUnload);
            cleanup();
        };
    }, []);

    const formatCallDuration = (seconds) => {
        const totalSeconds = Math.max(0, Math.round(seconds || 0));
        const minutes = Math.floor(totalSeconds / 60);
        const remainingSeconds = totalSeconds % 60;
        return `${String(minutes).padStart(2, "0")}:${String(remainingSeconds).padStart(2, "0")}`;
    };

    const inCallOrWaiting = isConnected || isConnecting;

    return (
        <div className="voip-detector">
            <div className="voip-card">
                {/* HEADER */}
                <div className="voip-header">
                    <div>
                        <span className="small-label">SECURE VOICE CHANNEL</span>
                        <h1 className="voip-page-title">VoIP Voice Analysis</h1>
                        <p>
                            Establish a peer-to-peer voice call where both participants analyze
                            incoming speech for synthetic voice patterns and real-time scam risk.
                        </p>
                    </div>

                    <div className="voip-header-right">
                        {callRole === "caller" && (
                            <div className="voip-role caller-role">HOST</div>
                        )}

                        {callRole === "participant" && (
                            <div className="voip-role monitor-role">PARTICIPANT</div>
                        )}

                        {isConnected && (
                            <div className="voip-role" data-testid="call-duration">
                                {formatCallDuration(callDurationSeconds)}
                            </div>
                        )}

                        <div className="voip-status">
                            <span
                                className={`status-dot ${isConnected ? "connected" : ""}`}
                            />
                            {isConnected
                                ? "CONNECTED"
                                : isConnecting
                                    ? "CONNECTING"
                                    : "OFFLINE"}
                        </div>
                    </div>
                </div>

                {/* PRIVACY & CONSENT NOTICE (shown before audio or transcripts leave the machine) */}
                {!inCallOrWaiting && (
                    <div className="voip-consent-box" data-testid="privacy-consent-notice">
                        <div className="voip-consent-header">
                            <Lock size={15} />
                            <strong>CallShield Privacy & Cloud Processing Notice</strong>
                        </div>
                        <p>
                            Voice authenticity detection (DF-Arena 1B) runs locally on this server.
                            When CallShield is enabled, live incoming audio is sent to Deepgram for
                            transcription (local Vosk fallback) and transcripts are sent to
                            Groq/Gemini for scam-risk analysis (local rules fallback).
                        </p>
                        <label className="voip-consent-checkbox">
                            <input
                                type="checkbox"
                                data-testid="privacy-consent-checkbox"
                                checked={hasPrivacyConsent}
                                onChange={(event) => {
                                    const checked = event.target.checked;
                                    setHasPrivacyConsent(checked);
                                    hasPrivacyConsentRef.current = checked;
                                }}
                            />
                            <span>
                                I consent to streaming incoming call audio and transcripts to
                                CallShield providers for real-time scam detection.
                            </span>
                        </label>
                    </div>
                )}

                {/* CALL AREA */}
                <div className="voip-call-area">
                    <div className="connection-icon">
                        <Wifi size={32} />
                    </div>

                    <div className="connection-title">
                        {connectionState === "waiting"
                            ? "Waiting for participant..."
                            : isConnected
                                ? "Voice channel active — monitoring incoming audio"
                                : isConnecting
                                    ? "Establishing WebRTC connection..."
                                    : "Ready to connect"}
                    </div>

                    <div className="connection-description">
                        {connectionState === "waiting"
                            ? "Share the room invite below with the second participant."
                            : isConnected
                                ? isDetectorEnabled
                                    ? "Two-way audio connected. Incoming speech is being monitored by DF-Arena 1B and CallShield."
                                    : "Two-way audio connected. DF-Arena voice detection is currently paused."
                                : isConnecting
                                    ? "Negotiating peer-to-peer audio..."
                                    : "Create a new secure call room or join an existing invite code."}
                    </div>

                    {/* ACTIVE INVITE BANNER WHEN WAITING OR CONNECTED */}
                    {inCallOrWaiting && activeRoomId && (
                        <div className="voip-invite-bar">
                            <span>
                                ROOM CODE:{" "}
                                <strong data-testid="active-room-code">{activeRoomId}</strong>
                            </span>
                            <button
                                type="button"
                                className="voip-copy-invite-btn"
                                data-testid="copy-invite-btn"
                                onClick={handleCopyInvite}
                            >
                                {copiedInvite ? <Check size={14} /> : <Copy size={14} />}
                                {copiedInvite ? "COPIED INVITE" : "COPY INVITE"}
                            </button>
                        </div>
                    )}

                    {/* LOBBY CONTROLS OR IN-CALL CONTROLS */}
                    <div className="call-controls">
                        {!inCallOrWaiting ? (
                            <div className="voip-lobby-actions">
                                <button
                                    type="button"
                                    className="call-button"
                                    data-testid="create-call-btn"
                                    onClick={handleCreateCall}
                                >
                                    <Phone size={18} />
                                    CREATE CALL
                                </button>

                                <div className="voip-join-group">
                                    <input
                                        type="text"
                                        className="voip-room-input"
                                        data-testid="join-room-input"
                                        aria-label="Room code or invite link"
                                        placeholder="Enter room code or invite link"
                                        value={roomInput}
                                        onChange={(e) => {
                                            setRoomInput(e.target.value);
                                            setError(null);
                                            setErrorDetails(null);
                                        }}
                                    />
                                    <button
                                        type="button"
                                        className="voip-join-btn"
                                        data-testid="join-call-btn"
                                        onClick={handleJoinCall}
                                    >
                                        JOIN CALL
                                    </button>
                                </div>
                            </div>
                        ) : !isConnected ? (
                            <button
                                type="button"
                                className="end-call-button"
                                data-testid="cancel-call-btn"
                                onClick={endCall}
                            >
                                <PhoneOff size={18} />
                                CANCEL / LEAVE
                            </button>
                        ) : (
                            <>
                                {/* Mute local microphone */}
                                <button
                                    type="button"
                                    className={`control-button ${isMuted ? "muted" : ""}`}
                                    data-testid="toggle-mic-btn"
                                    onClick={toggleMute}
                                    title={isMuted ? "Unmute microphone" : "Mute microphone"}
                                    aria-label={isMuted ? "Unmute microphone" : "Mute microphone"}
                                >
                                    {isMuted ? <MicOff size={20} /> : <Mic size={20} />}
                                </button>

                                {/* Mute incoming playback */}
                                <button
                                    type="button"
                                    className={`control-button ${isIncomingMuted ? "muted" : ""}`}
                                    data-testid="toggle-incoming-mute-btn"
                                    onClick={toggleIncomingMute}
                                    title={
                                        isIncomingMuted
                                            ? "Unmute incoming voice"
                                            : "Mute incoming voice"
                                    }
                                    aria-label={
                                        isIncomingMuted
                                            ? "Unmute incoming voice"
                                            : "Mute incoming voice"
                                    }
                                >
                                    {isIncomingMuted ? (
                                        <VolumeX size={20} />
                                    ) : (
                                        <Volume2 size={20} />
                                    )}
                                </button>

                                {/* Toggle DF-Arena voice detector */}
                                <button
                                    type="button"
                                    className={`control-button ${!isDetectorEnabled ? "muted" : ""}`}
                                    data-testid="toggle-detector-btn"
                                    onClick={toggleDetector}
                                    title={
                                        isDetectorEnabled
                                            ? "Disable SecureVoiceBank detector"
                                            : "Enable SecureVoiceBank detector"
                                    }
                                    aria-label={
                                        isDetectorEnabled
                                            ? "Disable SecureVoiceBank detector"
                                            : "Enable SecureVoiceBank detector"
                                    }
                                >
                                    {isDetectorEnabled ? (
                                        <ShieldCheck size={20} />
                                    ) : (
                                        <ShieldOff size={20} />
                                    )}
                                </button>

                                {/* Toggle CallShield */}
                                <button
                                    type="button"
                                    className={`control-button ${!isCallShieldEnabled ? "muted" : ""}`}
                                    data-testid="toggle-callshield-btn"
                                    onClick={toggleCallShield}
                                    title={
                                        isCallShieldEnabled
                                            ? "Disable CallShield"
                                            : "Enable CallShield"
                                    }
                                    aria-label={
                                        isCallShieldEnabled
                                            ? "Disable CallShield"
                                            : "Enable CallShield"
                                    }
                                >
                                    {isCallShieldEnabled ? (
                                        <ShieldAlert size={20} />
                                    ) : (
                                        <ShieldOff size={20} />
                                    )}
                                </button>

                                {/* End call */}
                                <button
                                    type="button"
                                    className="end-call-button"
                                    data-testid="end-call-btn"
                                    onClick={endCall}
                                >
                                    <PhoneOff size={20} />
                                    END CALL
                                </button>
                            </>
                        )}
                    </div>

                    {connectionState !== "offline" && (
                        <div
                            style={{
                                marginTop: "18px",
                                fontSize: "10px",
                                color: "#60758d",
                                letterSpacing: "1px",
                            }}
                        >
                            WEBRTC: {connectionState.toUpperCase()}
                        </div>
                    )}

                    {error && (
                        <div className="voip-error" role="alert" data-testid="voip-error">
                            <div>{error}</div>
                            {errorDetails && (
                                <details className="error-technical-details" data-testid="voip-error-details">
                                    <summary>Technical details</summary>
                                    <code>{errorDetails}</code>
                                </details>
                            )}
                        </div>
                    )}
                </div>

                {voiceStatus === "analyzing" && (
                    <div className="voip-analysis-status">ANALYZING RECEIVED VOICE...</div>
                )}

                {voiceStatus === "speech" && !detectionResult && (
                    <div className="voip-analysis-receiving">● RECEIVING VOICE...</div>
                )}

                {voiceStatus === "silence" && (
                    <div className="voip-analysis-silence">SILENCE / NO SPEECH DETECTED</div>
                )}

                {detectionResult && (
                    <div
                        className={`voip-detection-result ${
                            detectionResult.verdict === "AI"
                                ? "voip-result-ai"
                                : "voip-result-genuine"
                        }`}
                        data-testid="voip-detection-result"
                    >
                        <div className="voip-result-header">
                            <div className="voip-result-label">SecureVoiceBank DETECTION</div>

                            <button
                                type="button"
                                className="voip-result-close"
                                onClick={() => {
                                    setDetectionResult(null);
                                    setVoiceStatus("standby");
                                    setAnalysisCount(0);
                                }}
                                aria-label="Close voice detection analysis"
                            >
                                ×
                            </button>
                        </div>

                        <div className="voip-result-title">
                            {detectionResult.verdict === "AI"
                                ? "AI / SPOOF VOICE"
                                : "GENUINE HUMAN VOICE"}
                        </div>

                        {isConfidenceVisible() && (
                            <>
                                <div className="voip-result-score">
                                    {detectionResult.confidence}%
                                </div>

                                <div className="voip-result-subtitle" data-testid="voip-window-count">
                                    Confidence • Window #{analysisCount}
                                </div>
                            </>
                        )}
                    </div>
                )}

                {/* REAL-TIME THREAT ALERT */}
                {showThreatAlert &&
                    callShieldAnalysis &&
                    ["HIGH", "CRITICAL"].includes(
                        String(callShieldAnalysis.risk_level || "").toUpperCase()
                    ) && (
                        <div
                            className={`threat-alert ${String(
                                callShieldAnalysis.risk_level
                            ).toLowerCase()}`}
                            data-testid="threat-alert"
                        >
                            <div className="threat-alert-header">
                                <div className="threat-alert-icon">⚠</div>
                                <div>
                                    <div className="threat-alert-label">
                                        SecureVoiceBank THREAT DETECTED
                                    </div>
                                    <div className="threat-alert-title">
                                        {String(callShieldAnalysis.risk_level).toUpperCase()} SOCIAL
                                        ENGINEERING RISK
                                    </div>
                                </div>
                                <button
                                    type="button"
                                    className="threat-alert-close"
                                    onClick={() => setShowThreatAlert(false)}
                                    aria-label="Dismiss threat alert"
                                >
                                    ×
                                </button>
                            </div>

                            <div className="threat-alert-content">
                                {Array.isArray(callShieldAnalysis.reasons) &&
                                    callShieldAnalysis.reasons.length > 0 && (
                                        <ul>
                                            {callShieldAnalysis.reasons
                                                .slice(0, 3)
                                                .map((reason, index) => (
                                                    <li key={index}>{reason}</li>
                                                ))}
                                        </ul>
                                    )}
                            </div>

                            <div className="threat-alert-actions">
                                <button
                                    type="button"
                                    className="threat-alert-dismiss"
                                    onClick={() => setShowThreatAlert(false)}
                                >
                                    DISMISS
                                </button>
                                <button
                                    type="button"
                                    className="threat-alert-end"
                                    onClick={endCall}
                                >
                                    <PhoneOff size={16} />
                                    END CALL
                                </button>
                            </div>
                        </div>
                    )}

                {/* CALLSHIELD ANALYSIS */}
                {showCallShieldPanel && (
                    <div className="callshield-panel" data-testid="callshield-panel">
                        <div className="callshield-header">
                            <div>
                                <div className="callshield-label">CALLSHIELD</div>
                                <div className="callshield-title">
                                    Conversation Threat Analysis
                                </div>
                            </div>

                            <div className="callshield-header-right">
                                <div className={`callshield-status ${callShieldStatus}`}>
                                    {callShieldStatus === "disabled"
                                        ? "OFF"
                                        : callShieldStatus === "analyzed"
                                            ? "ANALYZED"
                                            : callShieldStatus === "degraded"
                                                ? "VOSK FALLBACK"
                                                : callShieldStatus === "reconnecting"
                                                    ? "RECONNECTING"
                                                    : callShieldStatus === "connected"
                                                        ? "MONITORING"
                                                        : "STANDBY"}
                                </div>

                                <button
                                    type="button"
                                    className="callshield-close"
                                    onClick={() => {
                                        setCallShieldTranscript("");
                                        setCallShieldInterim("");
                                        setCallShieldAnalysis(null);
                                        setCallShieldStatus("standby");
                                        setShowCallShieldPanel(false);
                                    }}
                                    aria-label="Close CallShield analysis"
                                >
                                    ×
                                </button>
                            </div>
                        </div>

                        {sttDegradedNotice && (
                            <div className="callshield-notice-banner" data-testid="stt-degraded-notice">
                                <AlertTriangle size={14} />
                                <span>{sttDegradedNotice}</span>
                            </div>
                        )}

                        {providerWarning && (
                            <div className="callshield-warning-banner" data-testid="provider-warning">
                                <AlertTriangle size={14} />
                                <span>{providerWarning}</span>
                            </div>
                        )}

                        {(callShieldTranscript || callShieldInterim) && (
                            <div className="callshield-transcript" data-testid="callshield-transcript">
                                <div className="callshield-section-label">LIVE TRANSCRIPT</div>
                                <div className="callshield-transcript-text">
                                    {callShieldTranscript && (
                                        <span data-testid="transcript-final">
                                            {callShieldTranscript}
                                        </span>
                                    )}
                                    {callShieldInterim && (
                                        <span
                                            className="callshield-interim-text"
                                            data-testid="transcript-interim"
                                        >
                                            {callShieldTranscript ? " " : ""}
                                            {callShieldInterim}
                                        </span>
                                    )}
                                </div>
                            </div>
                        )}

                        {callShieldAnalysis && (
                            <div
                                className={`callshield-risk ${String(
                                    callShieldAnalysis.risk_level || "LOW"
                                ).toLowerCase()}`}
                                data-testid="callshield-risk"
                            >
                                <div className="callshield-risk-top">
                                    <div>
                                        <div className="callshield-section-label">
                                            SOCIAL ENGINEERING RISK
                                        </div>
                                        <div
                                            className="callshield-risk-level"
                                            data-testid="callshield-risk-level"
                                        >
                                            {callShieldAnalysis.risk_level || "UNKNOWN"}
                                        </div>
                                    </div>
                                    <div
                                        className="callshield-risk-score"
                                        data-testid="callshield-risk-score"
                                    >
                                        {Number(callShieldAnalysis.risk_score || 0)}
                                    </div>
                                </div>

                                {Array.isArray(callShieldAnalysis.reasons) &&
                                    callShieldAnalysis.reasons.length > 0 && (
                                        <div className="callshield-reasons">
                                            <div className="callshield-section-label">
                                                DETECTED INDICATORS
                                            </div>
                                            <ul>
                                                {callShieldAnalysis.reasons.map((reason, index) => (
                                                    <li key={index}>{reason}</li>
                                                ))}
                                            </ul>
                                        </div>
                                    )}

                                {callShieldAnalysis.recommendation && (
                                    <div className="callshield-recommendation">
                                        <div className="callshield-section-label">
                                            RECOMMENDATION
                                        </div>
                                        <div>{callShieldAnalysis.recommendation}</div>
                                    </div>
                                )}
                            </div>
                        )}

                        {threatTimeline.length > 0 && (
                            <div className="callshield-timeline">
                                <div className="callshield-section-label">THREAT TIMELINE</div>
                                <div className="callshield-timeline-list">
                                    {threatTimeline.map((event) => (
                                        <div
                                            className={`callshield-timeline-item ${event.riskLevel.toLowerCase()}`}
                                            key={event.id}
                                        >
                                            <div className="callshield-timeline-marker" />
                                            <div className="callshield-timeline-content">
                                                <div className="callshield-timeline-top">
                                                    <span className="callshield-timeline-time">
                                                        {event.time}
                                                    </span>
                                                    <span className="callshield-timeline-risk">
                                                        {event.riskLevel}
                                                    </span>
                                                    <span className="callshield-timeline-score">
                                                        {event.riskScore}
                                                    </span>
                                                </div>
                                                {event.reasons.length > 0 && (
                                                    <div className="callshield-timeline-reason">
                                                        {event.reasons[0]}
                                                    </div>
                                                )}
                                            </div>
                                        </div>
                                    ))}
                                </div>
                            </div>
                        )}

                        {!callShieldTranscript &&
                            !callShieldInterim &&
                            !callShieldAnalysis &&
                            callShieldStatus !== "error" && (
                                <div className="callshield-empty">
                                    Listening for conversation content...
                                </div>
                            )}
                    </div>
                )}

                {/* POST-CALL SECURITY SUMMARY */}
                {callSummary && (
                    <div className="call-summary-panel" data-testid="call-summary-panel">
                        <div className="call-summary-header">
                            <div>
                                <div className="call-summary-label">SecureVoiceBank REPORT</div>
                                <div className="call-summary-title">Call Security Summary</div>
                            </div>
                            <div className="call-summary-ended">CALL ENDED</div>
                        </div>

                        <div className="call-summary-grid">
                            <div className="call-summary-stat">
                                <span>DURATION</span>
                                <strong>{formatCallDuration(callSummary.duration)}</strong>
                            </div>
                            <div className="call-summary-stat">
                                <span>VOICE WINDOWS</span>
                                <strong>{callSummary.totalWindows}</strong>
                            </div>
                            <div className="call-summary-stat">
                                <span>AI VOICE WINDOWS</span>
                                <strong>{callSummary.aiWindows}</strong>
                            </div>
                            <div className="call-summary-stat">
                                <span>GENUINE WINDOWS</span>
                                <strong>{callSummary.genuineWindows}</strong>
                            </div>
                        </div>

                        <div className="call-summary-section">
                            <div className="callshield-section-label">VOICE AUTHENTICITY</div>
                            <div className="call-summary-authenticity">
                                <div>
                                    <strong>
                                        {callSummary.averageGenuineProbability.toFixed(1)}%
                                    </strong>
                                    <span>Average genuine probability</span>
                                </div>
                                <div>
                                    <strong>{callSummary.peakAiProbability.toFixed(1)}%</strong>
                                    <span>Peak AI probability</span>
                                </div>
                            </div>
                        </div>

                        <div
                            className={`call-summary-risk ${String(
                                callSummary.riskLevel
                            ).toLowerCase()}`}
                        >
                            <div className="call-summary-risk-header">
                                <div>
                                    <div className="callshield-section-label">
                                        CONVERSATION RISK
                                    </div>
                                    <div className="call-summary-risk-level">
                                        {callSummary.riskLevel}
                                    </div>
                                </div>
                                <div className="call-summary-risk-score">
                                    {callSummary.riskScore}
                                </div>
                            </div>
                        </div>

                        {callSummary.reasons.length > 0 && (
                            <div className="call-summary-section">
                                <div className="callshield-section-label">KEY THREATS DETECTED</div>
                                <ul className="call-summary-reasons">
                                    {callSummary.reasons.slice(0, 5).map((reason, index) => (
                                        <li key={index}>{reason}</li>
                                    ))}
                                </ul>
                            </div>
                        )}

                        <div className="call-summary-recommendation">
                            <div className="callshield-section-label">RECOMMENDATION</div>
                            <div>{callSummary.recommendation}</div>
                        </div>
                    </div>
                )}

                {/* DEV-ONLY DIAGNOSTICS PANEL */}
                {IS_DEV && (
                    <details className="voip-diagnostics" data-testid="voip-diagnostics" open>
                        <summary>
                            <Activity size={14} />
                            <span>DEV DIAGNOSTICS (WEBRTC / AUDIO / CALLSHIELD)</span>
                        </summary>
                        <div className="voip-diag-grid">
                            <div>
                                <span>ICE State</span>
                                <strong data-testid="diag-ice-state">{diagnostics.iceState}</strong>
                            </div>
                            <div>
                                <span>Signaling State</span>
                                <strong data-testid="diag-signaling-state">
                                    {diagnostics.signalingState}
                                </strong>
                            </div>
                            <div>
                                <span>Remote Tracks</span>
                                <strong data-testid="diag-remote-tracks">
                                    {diagnostics.remoteTrackCount}
                                </strong>
                            </div>
                            <div>
                                <span>AudioContext</span>
                                <strong data-testid="diag-audiocontext-state">
                                    {diagnostics.audioContextState} @{" "}
                                    {diagnostics.audioContextSampleRate} Hz
                                </strong>
                            </div>
                            <div>
                                <span>Remote Playing</span>
                                <strong data-testid="diag-remote-playing">
                                    {diagnostics.remoteAudioPlaying ? "YES" : "NO"}
                                </strong>
                            </div>
                            <div>
                                <span>Worklet Non-Silent</span>
                                <strong data-testid="diag-nonsilent-frames">
                                    {diagnostics.nonSilentFrames} (RMS {diagnostics.lastWorkletRms})
                                </strong>
                            </div>
                            <div>
                                <span>DF-Arena Windows</span>
                                <strong data-testid="diag-windows">
                                    prod:{diagnostics.windowsProduced} sent:{diagnostics.windowsSent}{" "}
                                    ans:{diagnostics.windowsAnswered} skip:{diagnostics.windowsSkipped}
                                </strong>
                            </div>
                            <div>
                                <span>STT Engine</span>
                                <strong data-testid="diag-stt-engine">
                                    {diagnostics.sttEngine} ({diagnostics.sttStatus}, rc:
                                    {diagnostics.sttReconnects})
                                </strong>
                            </div>
                            <div>
                                <span>Last Transcript</span>
                                <strong data-testid="diag-last-transcript">
                                    {diagnostics.lastTranscriptTime}
                                </strong>
                            </div>
                            <div>
                                <span>AI Provider / Latency</span>
                                <strong data-testid="diag-ai-provider">
                                    {diagnostics.aiProvider}
                                    {diagnostics.lastProviderLatencyMs !== null
                                        ? ` (${diagnostics.lastProviderLatencyMs} ms)`
                                        : ""}
                                </strong>
                            </div>
                            <div>
                                <span>Last Provider Error</span>
                                <strong data-testid="diag-ai-error">
                                    {diagnostics.lastProviderError}
                                </strong>
                            </div>
                        </div>
                    </details>
                )}

                {/* REMOTE AUDIO ELEMENT */}
                <audio
                    ref={remoteAudioRef}
                    data-testid="remote-audio-element"
                    autoPlay
                    playsInline
                    style={{ display: "none" }}
                />

                {/* INFO */}
                <div className="voip-info-grid">
                    <div className="voip-info">
                        <span>PROTOCOL</span>
                        <strong>WebRTC</strong>
                    </div>
                    <div className="voip-info">
                        <span>CHANNEL</span>
                        <strong>Peer-to-Peer</strong>
                    </div>
                    <div className="voip-info">
                        <span>DETECTOR</span>
                        <strong>DF-Arena 1B</strong>
                    </div>
                    <div className="voip-info">
                        <span>STATUS</span>
                        <strong>{isConnected ? "ACTIVE" : "READY"}</strong>
                    </div>
                </div>
            </div>
        </div>
    );
}

export default VoIPDetector;
