import hashlib
import subprocess
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

from test_f3_voip_core import launch_peer, get_debug, get_history

ENV_PATH = Path("/home/user3/SecureVoiceBank-AI/SecureVoiceBank-Backend/.env")
START_SCRIPT = "/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh"


def run_launcher(action: str):
    subprocess.run([START_SCRIPT, action], check=True)


def test_real_env_vosk_and_invalid_groq_fallback():
    print("=== F3.7c: Real .env Fallback Test (Deepgram removed -> Vosk; Invalid Groq -> Local Rules) ===")
    orig_bytes = ENV_PATH.read_bytes()
    orig_hash = hashlib.sha256(orig_bytes).hexdigest()
    print(f"  Backed up .env (sha256 prefix={orig_hash[:12]})")

    try:
        # Temporarily remove DEEPGRAM_API_KEY and set invalid GROQ_API_KEY
        ENV_PATH.write_text(
            "DEEPGRAM_API_KEY=\n"
            "SCAM_AI_PROVIDER=groq\n"
            "GROQ_API_KEY=gsk_invalid_fallback_test_key_0000000000\n"
            "GROQ_MODEL=openai/gpt-oss-20b\n"
        )
        run_launcher("restart")

        with sync_playwright() as p:
            bA, _, pA, errA = launch_peer(p, "scam_otp.wav", "Fallback A", "fba@test.local")
            bB, _, pB, errB = launch_peer(p, "benign.wav", "Fallback B", "fbb@test.local")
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

                # Wait for Vosk transcription + local-rules fallback analysis on B
                t0 = time.monotonic()
                while time.monotonic() - t0 < 24.0:
                    stB = get_debug(pB)
                    if (
                        stB["diagnostics"]["sttEngine"] == "vosk"
                        and stB["analysis"] is not None
                        and stB["diagnostics"]["aiProvider"] == "local-rules"
                    ):
                        break
                    time.sleep(1.0)

                stB = get_debug(pB)
                degraded_visible = pB.locator("[data-testid='stt-degraded-notice']").is_visible()
                warning_visible = pB.locator("[data-testid='provider-warning']").is_visible()
                print("  Fallback state B:", {
                    "sttEngine": stB["diagnostics"]["sttEngine"],
                    "degradedVisible": degraded_visible,
                    "transcript": stB["transcriptFinal"][:120],
                    "aiProvider": stB["diagnostics"]["aiProvider"],
                    "warningVisible": warning_visible,
                    "analysis": stB["analysis"],
                    "lastProviderError": stB["diagnostics"]["lastProviderError"][:90],
                })

                assert stB["diagnostics"]["sttEngine"] == "vosk", f"Expected vosk, got {stB['diagnostics']['sttEngine']}"
                assert degraded_visible, "Visible Vosk degraded notice missing!"
                assert len(stB["transcriptFinal"].strip()) > 10, f"Vosk transcript too short: {stB['transcriptFinal']!r}"
                assert stB["diagnostics"]["aiProvider"] == "local-rules", f"Expected local-rules, got {stB['diagnostics']['aiProvider']}"
                assert warning_visible, "Visible provider warning missing for invalid Groq key!"
                assert stB["analysis"]["risk_level"] in ("HIGH", "CRITICAL"), f"Local rules missed scam: {stB['analysis']}"
                assert not errA["page"] and not errB["page"]

                pA.locator("[data-testid='end-call-btn']").click()
                pA.wait_for_selector("[data-testid='create-call-btn']", timeout=8000)
                pB.wait_for_selector("[data-testid='create-call-btn']", timeout=8000)
                print("  PASS F3.7c Vosk STT fallback + invalid Groq local-rules fallback verified")
            finally:
                bA.close()
                bB.close()
    finally:
        ENV_PATH.write_bytes(orig_bytes)
        restored_hash = hashlib.sha256(ENV_PATH.read_bytes()).hexdigest()
        assert restored_hash == orig_hash, "CRITICAL: .env hash mismatch after restore!"
        print(f"  PASS Restored original .env verbatim (sha256 prefix={restored_hash[:12]})")
        run_launcher("restart")


def test_failure_drills():
    print("\n=== F3.8a: Backend Killed Mid-Call ===")
    with sync_playwright() as p:
        bA, _, pA, _ = launch_peer(p, "scam_otp.wav", "Drill A", "da@test.local")
        bB, _, pB, _ = launch_peer(p, "benign.wav", "Drill B", "db@test.local")
        try:
            pA.locator("[data-testid='privacy-consent-checkbox']").check()
            pB.locator("[data-testid='privacy-consent-checkbox']").check()
            pA.locator("[data-testid='create-call-btn']").click()
            pA.wait_for_selector("[data-testid='active-room-code']", timeout=8000)
            room = pA.locator("[data-testid='active-room-code']").inner_text().strip()
            pB.locator("[data-testid='join-room-input']").fill(room)
            pB.locator("[data-testid='join-call-btn']").click()
            pA.wait_for_selector("[data-testid='call-duration']", timeout=15000)
            pB.wait_for_selector("[data-testid='call-duration']", timeout=15000)

            # Kill backend cleanly using launcher stop (only stops backend + frontend? No, stop ONLY backend PID!)
            backend_pid = int(Path("/tmp/securevoicebank-user3/backend.pid").read_text().strip())
            subprocess.run(["kill", "-TERM", str(backend_pid)], check=True)

            pA.wait_for_selector("[data-testid='voip-error']", timeout=10000)
            pB.wait_for_selector("[data-testid='voip-error']", timeout=10000)
            pA.wait_for_selector("[data-testid='create-call-btn']", timeout=10000)
            pB.wait_for_selector("[data-testid='create-call-btn']", timeout=10000)
            assert get_debug(pA)["isConnecting"] is False and get_debug(pB)["isConnecting"] is False
            err_msg = pA.locator("[data-testid='voip-error']").inner_text()
            print(f"  PASS Backend killed mid-call -> clear error={err_msg!r}, no frozen spinner")
        finally:
            bA.close()
            bB.close()
            run_launcher("restart")

    print("\n=== F3.8b & F3.8c: Peer Leaves First + Tab Refresh Mid-Call ===")
    with sync_playwright() as p:
        bA, _, pA, errA = launch_peer(p, "scam_otp.wav", "Leave A", "la@test.local")
        bB, _, pB, errB = launch_peer(p, "benign.wav", "Leave B", "lb@test.local")
        try:
            pA.locator("[data-testid='privacy-consent-checkbox']").check()
            pB.locator("[data-testid='privacy-consent-checkbox']").check()

            # Peer A leaves first
            pA.locator("[data-testid='create-call-btn']").click()
            pA.wait_for_selector("[data-testid='active-room-code']", timeout=8000)
            room = pA.locator("[data-testid='active-room-code']").inner_text().strip()
            pB.locator("[data-testid='join-room-input']").fill(room)
            pB.locator("[data-testid='join-call-btn']").click()
            pA.wait_for_selector("[data-testid='call-duration']", timeout=15000)
            pB.wait_for_selector("[data-testid='call-duration']", timeout=15000)
            time.sleep(6.0)

            pA.locator("[data-testid='end-call-btn']").click()
            pB.wait_for_selector("[data-testid='create-call-btn']", timeout=8000)
            pB.wait_for_selector("[data-testid='voip-error']", timeout=5000)
            time.sleep(1.0)
            stB = get_debug(pB)
            assert stB["pcState"] == "none" and stB["wsState"] == -1 and stB["acState"] == "closed"
            assert len(get_history(pB)) == 1
            print("  PASS F3.8b Peer leaves first -> B notified, cleaned up, history=1")

            # Tab refresh mid-call on B
            pA.locator("[data-testid='create-call-btn']").click()
            pA.wait_for_selector("[data-testid='active-room-code']", timeout=8000)
            room2 = pA.locator("[data-testid='active-room-code']").inner_text().strip()
            pB.locator("[data-testid='join-room-input']").fill(room2)
            pB.locator("[data-testid='join-call-btn']").click()
            pA.wait_for_selector("[data-testid='call-duration']", timeout=15000)
            pB.wait_for_selector("[data-testid='call-duration']", timeout=15000)
            time.sleep(2.0)

            pB.reload(wait_until="networkidle")
            pA.wait_for_selector("[data-testid='create-call-btn']", timeout=10000)
            time.sleep(0.8)
            stA = get_debug(pA)
            assert stA["pcState"] == "none" and stA["wsState"] == -1 and stA["csWsState"] == -1 and stA["acState"] == "closed"
            assert not errA["page"] and not errB["page"]
            print("  PASS F3.8c Tab refresh mid-call -> A received peer-left and cleaned up with zero zombie sockets")
        finally:
            bA.close()
            bB.close()

    print("\n=== F3.8d: 10 Rapid Create/Join/End Cycles ===")
    with sync_playwright() as p:
        bA, _, pA, errA = launch_peer(p, "scam_otp.wav", "Rapid A", "ra@test.local")
        bB, _, pB, errB = launch_peer(p, "benign.wav", "Rapid B", "rb@test.local")
        try:
            pA.locator("[data-testid='privacy-consent-checkbox']").check()
            pB.locator("[data-testid='privacy-consent-checkbox']").check()

            for cycle in range(1, 11):
                pA.locator("[data-testid='create-call-btn']").click()
                pA.wait_for_selector("[data-testid='active-room-code']", timeout=8000)
                room = pA.locator("[data-testid='active-room-code']").inner_text().strip()
                pB.locator("[data-testid='join-room-input']").fill(room)
                pB.locator("[data-testid='join-call-btn']").click()
                pA.wait_for_selector("[data-testid='call-duration']", timeout=15000)
                pB.wait_for_selector("[data-testid='call-duration']", timeout=15000)
                # Alternate who ends first
                ender = pA if cycle % 2 == 1 else pB
                ender.locator("[data-testid='end-call-btn']").click()
                pA.wait_for_selector("[data-testid='create-call-btn']", timeout=8000)
                pB.wait_for_selector("[data-testid='create-call-btn']", timeout=8000)
                stA = get_debug(pA)
                stB = get_debug(pB)
                assert stA["pcState"] == "none" and stA["wsState"] == -1 and stA["acState"] == "closed"
                assert stB["pcState"] == "none" and stB["wsState"] == -1 and stB["acState"] == "closed"

            histA = len(get_history(pA))
            histB = len(get_history(pB))
            assert histA <= 10 and histB <= 10
            assert not errA["page"] and not errB["page"]
            print(f"  PASS F3.8d 10 rapid create/join/end cycles completed cleanly (0 zombie sockets, history A={histA}, B={histB})")
        finally:
            bA.close()
            bB.close()


if __name__ == "__main__":
    test_real_env_vosk_and_invalid_groq_fallback()
    test_failure_drills()
    print("\nF3 FALLBACKS & FAILURE DRILLS: PASS")
