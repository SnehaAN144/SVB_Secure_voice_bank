import asyncio
import json
import os
import time

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from scipy.signal import resample_poly

from ai.manager import AIManager
from callshield.deepgram_transcriber import DeepgramTranscriber
from callshield.vosk_transcriber import VoskTranscriber


router = APIRouter()

MAX_WS_MESSAGE_BYTES = 1024 * 1024  # 1 MB defensive frame cap


def _env_flag(name: str) -> bool:
    return os.getenv(name, "false").strip().lower() in {"1", "true", "yes", "on"}


def resample_pcm(
    audio_bytes: bytes,
    input_sample_rate: int,
    output_sample_rate: int = 16000,
) -> bytes:
    if input_sample_rate == output_sample_rate:
        return audio_bytes

    samples = np.frombuffer(
        audio_bytes,
        dtype=np.int16,
    )

    if samples.size == 0:
        return b""

    gcd = np.gcd(
        input_sample_rate,
        output_sample_rate,
    )

    up = output_sample_rate // gcd
    down = input_sample_rate // gcd

    resampled = resample_poly(
        samples.astype(np.float32),
        up,
        down,
    )

    resampled = np.clip(
        resampled,
        -32768,
        32767,
    ).astype(np.int16)

    return resampled.tobytes()


@router.websocket("/ws/callshield")
async def callshield_websocket(
    websocket: WebSocket,
):
    await websocket.accept()

    transcriber = None
    active_stt_engine = "none"
    ai_manager = AIManager()
    simulated_ai_error: str | None = None
    client_connected = True

    loop = asyncio.get_running_loop()

    input_sample_rate = 48000
    conversation: list[str] = []
    analyzed_turn_count = 0
    last_analysis_monotonic = 0.0
    min_analysis_interval_s = 4.0
    max_context_turns = 20
    analysis_lock = asyncio.Lock()

    async def safe_send(payload: dict):
        if not client_connected:
            return
        try:
            await websocket.send_json(payload)
        except Exception:
            pass

    if ai_manager.init_error:
        await safe_send({
            "type": "provider-warning",
            "provider": "local-rules",
            "message": f"{ai_manager.provider_name.upper()} unavailable ({ai_manager.init_error}); using local security rules.",
        })

    async def analyze_conversation():
        nonlocal analyzed_turn_count, last_analysis_monotonic

        async with analysis_lock:
            while len(conversation) > analyzed_turn_count and client_connected:
                # Throttle repeated LLM calls on long calls to avoid provider TPM 429 limits,
                # while keeping the first turn immediate and fault-simulation responsive.
                if last_analysis_monotonic > 0 and not simulated_ai_error:
                    wait_remaining = min_analysis_interval_s - (time.monotonic() - last_analysis_monotonic)
                    if wait_remaining > 0:
                        await asyncio.sleep(wait_remaining)

                target_count = len(conversation)
                # Cap context window to recent turns to bound prompt tokens on long calls.
                recent_turns = conversation[-max_context_turns:]
                current_conversation = "\n".join(recent_turns)[-3000:]

                try:
                    last_analysis_monotonic = time.monotonic()
                    result = await asyncio.to_thread(
                        ai_manager.analyze_conversation,
                        current_conversation,
                        simulated_ai_error,
                    )

                    analyzed_turn_count = target_count

                    print(
                        "CALLSHIELD AI ANALYSIS:",
                        {
                            "risk_level": result.get("risk_level"),
                            "risk_score": result.get("risk_score"),
                            "provider": result.get("provider"),
                            "fallback_used": result.get("fallback_used"),
                            "latency_ms": result.get("latency_ms"),
                        },
                    )

                    await safe_send({
                        "type": "scam-analysis",
                        "analysis": {
                            "risk_level": result.get("risk_level", "LOW"),
                            "risk_score": result.get("risk_score", 0),
                            "reasons": result.get("reasons", []),
                            "recommendation": result.get("recommendation", ""),
                        },
                        "provider": result.get("provider", "local-rules"),
                        "fallback_used": bool(result.get("fallback_used", False)),
                        "provider_warning": result.get("provider_warning"),
                        "provider_error": result.get("provider_error"),
                        "latency_ms": result.get("latency_ms"),
                    })

                except Exception as error:
                    analyzed_turn_count = target_count
                    print(f"CALLSHIELD AI ERROR: {error}")

                    await safe_send({
                        "type": "scam-analysis-error",
                        "message": str(error),
                    })

    def handle_transcript(text: str, is_final: bool):
        if not text:
            return

        asyncio.run_coroutine_threadsafe(
            safe_send({
                "type": "transcript",
                "text": text,
                "is_final": is_final,
                "stt_engine": active_stt_engine,
                "timestamp": round(time.time() * 1000),
            }),
            loop,
        )

        if not is_final:
            return

        cleaned = text.strip()
        if not cleaned:
            return

        conversation.append(cleaned)
        if _env_flag("LOG_TRANSCRIPTS"):
            print(f"CALLSHIELD FINAL TRANSCRIPT ({active_stt_engine}): {cleaned}")
        else:
            print(f"CALLSHIELD FINAL TRANSCRIPT ({active_stt_engine}): chars={len(cleaned)}")

        # Analyze promptly on every completed speech turn (coalesced by analysis_lock).
        asyncio.run_coroutine_threadsafe(
            analyze_conversation(),
            loop,
        )

    def handle_stt_status(status_payload: dict):
        asyncio.run_coroutine_threadsafe(
            safe_send({
                "type": "status",
                **status_payload,
            }),
            loop,
        )

    def switch_to_vosk_fallback(reason: str):
        nonlocal transcriber, active_stt_engine
        if not client_connected or active_stt_engine == "vosk":
            return

        old = transcriber
        try:
            vosk_t = VoskTranscriber(sample_rate=16000, channels=1)
            vosk_t.set_transcript_callback(handle_transcript)
            vosk_t.set_status_callback(handle_stt_status)
            transcriber = vosk_t
            active_stt_engine = "vosk"
            vosk_t.start()
            asyncio.run_coroutine_threadsafe(
                safe_send({
                    "type": "status",
                    "status": "degraded",
                    "stt_engine": "vosk",
                    "degraded": True,
                    "notice": f"Deepgram unavailable ({reason}) — switched to local Vosk transcription.",
                    "reconnect_count": 0,
                }),
                loop,
            )
            if old and old is not vosk_t:
                old.stop()
        except Exception as vosk_error:
            print(f"CALLSHIELD VOSK FALLBACK ERROR: {vosk_error}")
            asyncio.run_coroutine_threadsafe(
                safe_send({
                    "type": "status",
                    "status": "error",
                    "stt_engine": "none",
                    "degraded": True,
                    "message": str(vosk_error),
                }),
                loop,
            )

    def start_stt_transcriber():
        nonlocal transcriber, active_stt_engine

        if transcriber is not None:
            return

        try:
            dg = DeepgramTranscriber(sample_rate=16000, channels=1)
            dg.set_transcript_callback(handle_transcript)
            dg.set_status_callback(handle_stt_status)
            dg.set_failure_callback(switch_to_vosk_fallback)
            transcriber = dg
            active_stt_engine = "deepgram"
            dg.start()
            return
        except Exception as dg_error:
            print(f"CALLSHIELD DEEPGRAM INIT UNAVAILABLE: {dg_error}")
            switch_to_vosk_fallback(str(dg_error))

    try:
        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            text_data = message.get("text")

            if text_data:
                if len(text_data.encode("utf-8")) > MAX_WS_MESSAGE_BYTES:
                    await safe_send({
                        "type": "status",
                        "status": "error",
                        "message": "WebSocket text message exceeds 1 MB limit.",
                    })
                    await websocket.close(code=1009, reason="Message too big")
                    break

                try:
                    config = json.loads(text_data)
                    msg_type = config.get("type")

                    if msg_type == "config":
                        input_sample_rate = int(
                            config.get("sample_rate", 48000)
                        )
                        print("CALLSHIELD INPUT SAMPLE RATE:", input_sample_rate)

                        if transcriber is None:
                            await asyncio.to_thread(start_stt_transcriber)
                            if active_stt_engine == "deepgram":
                                await safe_send({
                                    "type": "status",
                                    "status": "connected",
                                    "stt_engine": "deepgram",
                                    "degraded": False,
                                    "notice": None,
                                    "reconnect_count": 0,
                                })

                    elif msg_type == "debug-kill-stt":
                        if not _env_flag("ENABLE_DEBUG_HOOKS"):
                            await safe_send({
                                "type": "debug-ack",
                                "action": "debug-kill-stt",
                                "enabled": False,
                                "killed": False,
                                "error": "Debug hooks are disabled.",
                            })
                            continue
                        killed = False
                        if isinstance(transcriber, DeepgramTranscriber):
                            killed = await asyncio.to_thread(
                                transcriber.force_disconnect_for_test
                            )
                        await safe_send({
                            "type": "debug-ack",
                            "action": "debug-kill-stt",
                            "enabled": True,
                            "killed": killed,
                        })

                    elif msg_type == "debug-simulate-ai-error":
                        if not _env_flag("ENABLE_DEBUG_HOOKS"):
                            await safe_send({
                                "type": "debug-ack",
                                "action": "debug-simulate-ai-error",
                                "enabled": False,
                                "error": "Debug hooks are disabled.",
                            })
                            continue
                        mode = config.get("mode")
                        simulated_ai_error = mode if mode in {"timeout", "429", "malformed_json"} else None
                        await safe_send({
                            "type": "debug-ack",
                            "action": "debug-simulate-ai-error",
                            "enabled": True,
                            "mode": simulated_ai_error or "none",
                        })

                except Exception as error:
                    print("CALLSHIELD CONFIG ERROR:", error)
                    await safe_send({
                        "type": "status",
                        "status": "error",
                        "message": str(error),
                    })
                continue

            audio_bytes = message.get("bytes")
            if not audio_bytes:
                continue

            if len(audio_bytes) > MAX_WS_MESSAGE_BYTES:
                await safe_send({
                    "type": "status",
                    "status": "error",
                    "message": "WebSocket audio frame exceeds 1 MB limit.",
                })
                await websocket.close(code=1009, reason="Message too big")
                break

            if transcriber is None:
                continue

            converted_audio = resample_pcm(
                audio_bytes,
                input_sample_rate,
                16000,
            )

            transcriber.send_audio(converted_audio)

    except WebSocketDisconnect:
        print("CALLSHIELD CLIENT DISCONNECTED")

    except Exception as error:
        print(f"CALLSHIELD WEBSOCKET ERROR: {error}")

    finally:
        client_connected = False
        if transcriber:
            transcriber.stop()