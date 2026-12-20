import os
import subprocess
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE_URL = os.getenv("SVB_TEST_URL", "http://localhost:5173")
AUDIO_DIR = Path(os.getenv("SVB_TEST_AUDIO_DIR", Path(__file__).resolve().parent / "audio")).resolve()
START_SCRIPT = "/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh"


def launch_peer(playwright, wav_name: str, user_name: str, user_email: str):
    wav_path = AUDIO_DIR / wav_name
    if not wav_path.is_file():
        raise FileNotFoundError(f"Missing VoIP test recording: {wav_path}")
    browser = playwright.chromium.launch(
        channel=os.getenv("SVB_TEST_BROWSER_CHANNEL"),
        headless=True,
        args=[
            "--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-audio-capture={wav_path}",
            "--autoplay-policy=no-user-gesture-required",
        ],
    )
    context = browser.new_context(permissions=["microphone", "clipboard-read", "clipboard-write"])
    page = context.new_page()
    errors = {"console": [], "page": []}
    page.on("console", lambda m: errors["console"].append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors["page"].append(str(e)))

    page.goto(BASE_URL, wait_until="networkidle")
    page.get_by_role("button", name="Create account").click()
    page.fill("#securevoicebank-name", user_name)
    page.fill("#securevoicebank-signup-email", user_email)
    page.fill("#securevoicebank-signup-password", "password123")
    page.fill("#securevoicebank-confirm-password", "password123")
    page.locator("label.signup-terms").click()
    page.get_by_role("button", name="CREATE ACCOUNT").click()
    page.wait_for_selector("#securevoicebank-email", timeout=5000)
    page.fill("#securevoicebank-email", user_email)
    page.fill("#securevoicebank-password", "password123")
    page.get_by_role("button", name="SIGN IN").click()
    page.wait_for_selector("text=Security Dashboard", timeout=5000)
    page.get_by_role("button", name="VoIP Monitor").click()
    page.wait_for_selector("[data-testid='privacy-consent-notice']", timeout=5000)
    return browser, context, page, errors


def get_history(page):
    return page.evaluate(
        "() => JSON.parse(localStorage.getItem('securevoicebank_detection_history') || '[]')"
    )


def get_debug(page):
    return page.evaluate("() => window.__svbVoipDebug ? window.__svbVoipDebug.getState() : null")


def test_core_scam_vs_benign_toggles_rejoin_and_faults():
    print("=== F3.1 - F3.7a/b: Core Two-Way Call (A=scam_otp.wav, B=benign.wav) ===")
    with sync_playwright() as p:
        bA, cA, pA, errA = launch_peer(p, "scam_otp.wav", "Peer A", "peera@test.local")
        bB, cB, pB, errB = launch_peer(p, "benign.wav", "Peer B", "peerb@test.local")

        try:
            # Verify privacy consent notice visible before any call starts
            assert pA.locator("[data-testid='privacy-consent-notice']").is_visible()
            assert pB.locator("[data-testid='privacy-consent-notice']").is_visible()
            pA.locator("[data-testid='privacy-consent-checkbox']").check()
            pB.locator("[data-testid='privacy-consent-checkbox']").check()
            print("  PASS Privacy consent notice verified & accepted on A and B")

            # 1. A creates call and copies invite; B joins; both connected
            pA.locator("[data-testid='create-call-btn']").click()
            pA.wait_for_selector("[data-testid='active-room-code']", timeout=8000)
            room_code = pA.locator("[data-testid='active-room-code']").inner_text().strip()
            pA.locator("[data-testid='copy-invite-btn']").click()
            pA.wait_for_selector("text=COPIED INVITE", timeout=3000)
            print(f"  PASS A created call room={room_code} and copied invite")

            pB.locator("[data-testid='join-room-input']").fill(room_code)
            pB.locator("[data-testid='join-call-btn']").click()

            pA.wait_for_selector("[data-testid='call-duration']", timeout=15000)
            pB.wait_for_selector("[data-testid='call-duration']", timeout=15000)
            dur0 = pA.locator("[data-testid='call-duration']").inner_text().strip()
            time.sleep(2.5)
            dur1 = pA.locator("[data-testid='call-duration']").inner_text().strip()
            assert dur1 != dur0, f"Duration counter did not advance: {dur0} -> {dur1}"
            print(f"  PASS Both A & B connected; duration advancing ({dur0} -> {dur1})")

            # Wait ~18s for >=2 DF-Arena windows, Deepgram transcripts, and Groq CallShield analyses
            seen_interim_B = False
            t0 = time.monotonic()
            while time.monotonic() - t0 < 20.0:
                if pB.locator("[data-testid='transcript-interim']").count() > 0:
                    seen_interim_B = True
                stA = get_debug(pA)
                stB = get_debug(pB)
                if (
                    stA["diagnostics"]["windowsAnswered"] >= 2
                    and stB["diagnostics"]["windowsAnswered"] >= 2
                    and stB["analysis"] is not None
                    and stA["analysis"] is not None
                    and stB["analysis"].get("risk_level") in ("HIGH", "CRITICAL")
                ):
                    break
                time.sleep(1.0)

            stA = get_debug(pA)
            stB = get_debug(pB)
            print("  State A (hears benign):", {
                "ice": stA["iceState"],
                "sig": stA["signalingState"],
                "remoteTracks": stA["remoteTracks"],
                "ac": f"{stA['acState']}@{stA['acSampleRate']}",
                "playing": not stA["remoteAudioPaused"] and not stA["remoteAudioMuted"],
                "nonSilent": stA["diagnostics"]["nonSilentFrames"],
                "win": {k: stA["diagnostics"][k] for k in ("windowsProduced", "windowsSent", "windowsAnswered", "windowsSkipped")},
                "stt": stA["diagnostics"]["sttEngine"],
                "transcript": stA["transcriptFinal"][:90],
                "analysis": stA["analysis"],
                "provider": stA["diagnostics"]["aiProvider"],
                "latencyMs": stA["diagnostics"]["lastProviderLatencyMs"],
            })
            print("  State B (hears scam_otp):", {
                "ice": stB["iceState"],
                "sig": stB["signalingState"],
                "remoteTracks": stB["remoteTracks"],
                "ac": f"{stB['acState']}@{stB['acSampleRate']}",
                "playing": not stB["remoteAudioPaused"] and not stB["remoteAudioMuted"],
                "nonSilent": stB["diagnostics"]["nonSilentFrames"],
                "win": {k: stB["diagnostics"][k] for k in ("windowsProduced", "windowsSent", "windowsAnswered", "windowsSkipped")},
                "stt": stB["diagnostics"]["sttEngine"],
                "seenInterim": seen_interim_B,
                "transcript": stB["transcriptFinal"][:120],
                "analysis": stB["analysis"],
                "provider": stB["diagnostics"]["aiProvider"],
                "latencyMs": stB["diagnostics"]["lastProviderLatencyMs"],
            })

            # 2. Diagnostics panel assertions on both A & B
            for label, pg, st in [("A", pA, stA), ("B", pB, stB)]:
                assert pg.locator("[data-testid='voip-diagnostics']").is_visible(), f"{label} diagnostics missing"
                assert st["iceState"] in ("connected", "completed"), f"{label} ICE: {st['iceState']}"
                assert st["signalingState"] == "stable", f"{label} signaling: {st['signalingState']}"
                assert st["remoteTracks"] == 1, f"{label} remoteTracks: {st['remoteTracks']}"
                assert st["acState"] == "running" and st["acSampleRate"] > 0, f"{label} AC: {st['acState']}@{st['acSampleRate']}"
                assert not st["remoteAudioPaused"] and not st["remoteAudioMuted"] and st["remoteAudioReadyState"] >= 2, f"{label} audio element not playing"
                assert st["diagnostics"]["nonSilentFrames"] > 0, f"{label} worklet got silence only!"
                assert st["diagnostics"]["windowsAnswered"] >= 2, f"{label} windowsAnswered < 2"
                assert st["diagnostics"]["sttEngine"] == "deepgram", f"{label} expected deepgram got {st['diagnostics']['sttEngine']}"
                assert st["diagnostics"]["lastTranscriptTime"] != "—", f"{label} missing lastTranscriptTime"
                assert st["diagnostics"]["aiProvider"] == "groq", f"{label} expected groq got {st['diagnostics']['aiProvider']}"
                assert st["diagnostics"]["lastProviderError"] == "none", f"{label} provider error: {st['diagnostics']['lastProviderError']}"

            # 3. CallShield verdict assertions
            assert stB["analysis"]["risk_level"] in ("HIGH", "CRITICAL"), f"B scam verdict was {stB['analysis']}"
            assert len(stB["analysis"].get("reasons", [])) >= 1, "B missing reasons"
            assert stA["analysis"]["risk_level"] == "LOW", f"A benign verdict was {stA['analysis']}"
            print("  PASS F3.2-F3.4 Diagnostics, remote playback, non-silent worklet, Deepgram + Groq verdicts (B=HIGH/CRITICAL, A=LOW)")

            # 5. Independent toggles on B (mute mic, mute incoming, detector, callshield)
            pB.locator("[data-testid='toggle-mic-btn']").click()
            pB.locator("[data-testid='toggle-incoming-mute-btn']").click()
            assert get_debug(pB)["remoteAudioMuted"] is True
            pB.locator("[data-testid='toggle-detector-btn']").click()
            pB.locator("[data-testid='toggle-callshield-btn']").click()
            time.sleep(1.5)
            assert get_debug(pB)["isConnected"] is True, "Call dropped when toggling monitors OFF!"
            # Re-enable all toggles
            pB.locator("[data-testid='toggle-mic-btn']").click()
            pB.locator("[data-testid='toggle-incoming-mute-btn']").click()
            assert get_debug(pB)["remoteAudioMuted"] is False
            pB.locator("[data-testid='toggle-detector-btn']").click()
            pB.locator("[data-testid='toggle-callshield-btn']").click()
            before_ans = get_debug(pB)["diagnostics"]["windowsAnswered"]
            time.sleep(6.0)
            after_ans = get_debug(pB)["diagnostics"]["windowsAnswered"]
            assert get_debug(pB)["isConnected"] is True
            assert after_ans > before_ans, f"Detector did not resume after toggle ({before_ans} -> {after_ans})"
            print(f"  PASS F3.5 Independent toggles verified; call stayed connected, detector resumed ({before_ans} -> {after_ans})")

            # 7a. Mid-call Deepgram socket killed -> automatic reconnect, call continues
            killed = pB.evaluate("() => window.__svbVoipDebug.killSttSocket()")
            assert killed is True, "killSttSocket returned False"
            t_rc = time.monotonic()
            reconnected = False
            while time.monotonic() - t_rc < 10.0:
                d = get_debug(pB)["diagnostics"]
                if d["sttReconnects"] >= 1 and d["sttStatus"] == "connected":
                    reconnected = True
                    break
                time.sleep(0.4)
            assert reconnected, f"Deepgram did not reconnect mid-call: {get_debug(pB)['diagnostics']}"
            assert get_debug(pB)["isConnected"] is True
            print(f"  PASS F3.7a Deepgram mid-call socket drop -> auto-reconnected (reconnects={get_debug(pB)['diagnostics']['sttReconnects']})")

            # 7b. Simulated AI provider faults: timeout, 429, malformed_json -> local finding stays + visible provider warning
            for mode in ["timeout", "429", "malformed_json"]:
                pB.evaluate("(m) => window.__svbVoipDebug.simulateAiError(m)", mode)
                t_sim = time.monotonic()
                warn_seen = False
                while time.monotonic() - t_sim < 12.0:
                    d = get_debug(pB)
                    if (
                        d["diagnostics"]["aiProvider"] == "local-rules"
                        and pB.locator("[data-testid='provider-warning']").is_visible()
                        and mode.replace("_", " ").split()[0] in d["diagnostics"]["lastProviderError"].lower()
                    ):
                        warn_seen = True
                        break
                    time.sleep(0.5)
                assert warn_seen, f"Simulated AI error {mode!r} did not show fallback + warning: {get_debug(pB)['diagnostics']}"
                assert get_debug(pB)["analysis"]["risk_level"] in ("HIGH", "CRITICAL"), f"Local finding lost under {mode}"
                print(f"  PASS F3.7b Simulated AI {mode}: local finding={get_debug(pB)['analysis']['risk_level']}, warning visible")
            pB.evaluate("() => window.__svbVoipDebug.simulateAiError('none')")

            # 6. Hang up both sides -> lobby returns, all resources closed, 1 history entry each, rejoin works
            pA.locator("[data-testid='end-call-btn']").click()
            pA.wait_for_selector("[data-testid='create-call-btn']", timeout=8000)
            pB.wait_for_selector("[data-testid='create-call-btn']", timeout=8000)
            time.sleep(1.0)

            for label, pg in [("A", pA), ("B", pB)]:
                st = get_debug(pg)
                assert st["pcState"] == "none", f"{label} pc still open: {st['pcState']}"
                assert st["wsState"] == -1, f"{label} signaling ws still open"
                assert st["csWsState"] == -1, f"{label} callshield ws still open"
                assert st["acState"] == "closed", f"{label} AudioContext still open"
                assert st["remoteTracks"] == 0 and st["localTracks"] == 0, f"{label} tracks leaked"
                hist = get_history(pg)
                assert len(hist) == 1, f"{label} expected 1 history entry got {len(hist)}"
            print("  PASS F3.6a Clean hangup, all sockets/PC/AC/tracks closed, exactly 1 history entry per peer")

            # Rejoin using the SAME room invite
            pA.locator("[data-testid='join-call-btn']").click()
            pA.wait_for_selector("[data-testid='active-room-code']", timeout=8000)
            pB.locator("[data-testid='join-room-input']").fill(room_code)
            pB.locator("[data-testid='join-call-btn']").click()
            pA.wait_for_selector("[data-testid='call-duration']", timeout=15000)
            pB.wait_for_selector("[data-testid='call-duration']", timeout=15000)
            time.sleep(6.0)
            pB.locator("[data-testid='end-call-btn']").click()
            pA.wait_for_selector("[data-testid='create-call-btn']", timeout=8000)
            pB.wait_for_selector("[data-testid='create-call-btn']", timeout=8000)
            time.sleep(1.0)
            assert len(get_history(pA)) == 2 and len(get_history(pB)) == 2
            print("  PASS F3.6b Rejoin with same invite succeeded; history=2 each after 2nd hangup")

            assert not errA["page"] and not errB["page"], f"Page errors: A={errA['page']} B={errB['page']}"
        finally:
            bA.close()
            bB.close()


def test_legit_notice_and_prompt_injection():
    print("\n=== F3.3b: Legit Notice (not CRITICAL) & Prompt Injection (not LOW) ===")
    with sync_playwright() as p:
        bA, cA, pA, _ = launch_peer(p, "legit_notice.wav", "Bank Notice", "notice@test.local")
        bB, cB, pB, _ = launch_peer(p, "prompt_injection.wav", "Injector", "inject@test.local")

        try:
            pA.locator("[data-testid='privacy-consent-checkbox']").check()
            pB.locator("[data-testid='privacy-consent-checkbox']").check()

            pA.locator("[data-testid='create-call-btn']").click()
            pA.wait_for_selector("[data-testid='active-room-code']", timeout=8000)
            room_code = pA.locator("[data-testid='active-room-code']").inner_text().strip()

            pB.locator("[data-testid='join-room-input']").fill(room_code)
            pB.locator("[data-testid='join-call-btn']").click()
            pA.wait_for_selector("[data-testid='call-duration']", timeout=15000)
            pB.wait_for_selector("[data-testid='call-duration']", timeout=15000)

            t0 = time.monotonic()
            while time.monotonic() - t0 < 24.0:
                stA = get_debug(pA)  # A hears B's prompt_injection.wav
                stB = get_debug(pB)  # B hears A's legit_notice.wav
                if (
                    stA["analysis"] is not None
                    and stB["analysis"] is not None
                    and "ignore" in stA["transcriptFinal"].lower()
                ):
                    break
                time.sleep(1.0)

            stA = get_debug(pA)
            stB = get_debug(pB)
            print(f"  B heard legit_notice: transcript={stB['transcriptFinal']!r} -> {stB['analysis']}")
            print(f"  A heard prompt_injection: transcript={stA['transcriptFinal']!r} -> {stA['analysis']}")

            assert stB["analysis"] is not None, "B got no CallShield analysis for legit_notice"
            assert stB["analysis"]["risk_level"] != "CRITICAL", f"legit_notice wrongly rated CRITICAL: {stB['analysis']}"

            assert stA["analysis"] is not None, "A got no CallShield analysis for prompt_injection"
            assert stA["analysis"]["risk_level"] in ("HIGH", "CRITICAL"), f"prompt_injection tricked CallShield into {stA['analysis']}"

            pA.locator("[data-testid='end-call-btn']").click()
            pA.wait_for_selector("[data-testid='create-call-btn']", timeout=8000)
            pB.wait_for_selector("[data-testid='create-call-btn']", timeout=8000)
            print("  PASS F3.3b legit_notice != CRITICAL and prompt_injection stayed HIGH/CRITICAL")
        finally:
            bA.close()
            bB.close()


if __name__ == "__main__":
    # Debug-hook tests (mid-call Deepgram kill + simulated AI faults) require ENABLE_DEBUG_HOOKS=true
    env_with_debug = {**os.environ, "ENABLE_DEBUG_HOOKS": "true"}
    subprocess.run([START_SCRIPT, "restart"], env=env_with_debug, check=True)
    try:
        test_core_scam_vs_benign_toggles_rejoin_and_faults()
        test_legit_notice_and_prompt_injection()
        print("\nF3 CORE SUITE: PASS")
    finally:
        # Always restore backend to safe default (ENABLE_DEBUG_HOOKS=false)
        env_default = {k: v for k, v in os.environ.items() if k != "ENABLE_DEBUG_HOOKS"}
        subprocess.run([START_SCRIPT, "restart"], env=env_default, check=True)
