import os
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE_URL = os.getenv("SVB_TEST_URL", "http://localhost:5173")
AUDIO_DIR = Path(os.getenv("SVB_TEST_AUDIO_DIR", Path(__file__).resolve().parent / "audio")).resolve()


def login_and_open_live(page):
    page.goto(BASE_URL, wait_until="networkidle")
    page.get_by_role("button", name="Create account").click()
    page.fill("#securevoicebank-name", "F2 Tester")
    page.fill("#securevoicebank-signup-email", "f2@test.local")
    page.fill("#securevoicebank-signup-password", "password123")
    page.fill("#securevoicebank-confirm-password", "password123")
    page.locator("label.signup-terms").click()
    page.get_by_role("button", name="CREATE ACCOUNT").click()
    page.wait_for_selector("#securevoicebank-email", timeout=5000)
    page.fill("#securevoicebank-email", "f2@test.local")
    page.fill("#securevoicebank-password", "password123")
    page.get_by_role("button", name="SIGN IN").click()
    page.wait_for_selector("text=Security Dashboard", timeout=5000)
    page.get_by_role("button", name="Live Voice").click()
    page.wait_for_selector(".live-detector", timeout=5000)


def get_history(page):
    return page.evaluate(
        "() => JSON.parse(localStorage.getItem('securevoicebank_detection_history') || '[]')"
    )


def test_speech_20s():
    print("=== F2.1 Live Mic ~20s run with speech.wav ===")
    console_errors = []
    page_errors = []
    speech_path = str(AUDIO_DIR / "speech.wav")

    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel=os.getenv("SVB_TEST_BROWSER_CHANNEL"),
            headless=True,
            args=[
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={speech_path}",
            ],
        )
        context = browser.new_context(permissions=["microphone"])
        page = context.new_page()
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        login_and_open_live(page)
        page.get_by_role("button", name="Start Live Detection").click()
        page.wait_for_selector("text=MICROPHONE ACTIVE", timeout=5000)

        window_samples = []
        t_start = time.monotonic()
        while time.monotonic() - t_start < 20.5:
            time.sleep(2.0)
            count = page.locator(".timeline-window").count()
            elapsed = round(time.monotonic() - t_start, 1)
            window_samples.append((elapsed, count))
            print(f"  t={elapsed:4.1f}s -> timeline_windows={count}")

        # Stop detection and wait for session history finalization
        page.get_by_role("button", name="Stop Detection").click()
        page.wait_for_selector("button.live-start-button", timeout=5000)
        time.sleep(2.0)

        hist = get_history(page)
        final_windows = page.locator(".timeline-window").count()
        print(f"  Final timeline windows: {final_windows}, saved history entries: {len(hist)}")
        if hist:
            print(f"  Saved entry summary: source={hist[0].get('source')}, verdict={hist[0].get('verdict')}, windowsAnalyzed={hist[0].get('windowsAnalyzed')}, speechWindows={hist[0].get('speechWindows')}")

        assert final_windows >= 4, f"Expected >=4 windows (~every 4s in 20s), got {final_windows}"
        assert len(hist) == 1, f"Expected exactly 1 history entry on stop, got {len(hist)}"
        assert hist[0]["source"] == "Live Voice"
        assert not page_errors, f"Page errors: {page_errors}"
        assert not console_errors, f"Console errors: {console_errors}"
        print("  PASS F2.1 speech.wav 20s live run")
        browser.close()


def test_silence():
    print("\n=== F2.2 Live Mic run with silence.wav ===")
    console_errors = []
    page_errors = []
    silence_path = str(AUDIO_DIR / "silence.wav")

    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel=os.getenv("SVB_TEST_BROWSER_CHANNEL"),
            headless=True,
            args=[
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={silence_path}",
            ],
        )
        context = browser.new_context(permissions=["microphone"])
        page = context.new_page()
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        login_and_open_live(page)
        page.get_by_role("button", name="Start Live Detection").click()
        page.wait_for_selector("text=MICROPHONE ACTIVE", timeout=5000)
        page.wait_for_selector("text=SILENCE / NO SPEECH DETECTED", timeout=12000)
        card_text = page.locator(".live-result-card").inner_text()
        print(f"  Silence state rendered: {card_text.splitlines()[:3]}")

        page.get_by_role("button", name="Stop Detection").click()
        time.sleep(1.0)
        hist = get_history(page)
        assert len(hist) == 0, f"Silence-only session should not save fake verdict, got {hist}"
        assert not page_errors, f"Page errors: {page_errors}"
        assert not console_errors, f"Console errors: {console_errors}"
        print("  PASS F2.2 silence.wav waiting-for-speech/silence state")
        browser.close()


def test_permission_denied_and_retry():
    print("\n=== F2.3 Live Mic permission denied -> recoverable error -> retry ===")
    page_errors = []
    speech_path = str(AUDIO_DIR / "speech.wav")

    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel=os.getenv("SVB_TEST_BROWSER_CHANNEL"),
            headless=True,
            args=[
                "--use-fake-ui-for-media-stream",
                "--use-fake-device-for-media-stream",
                f"--use-file-for-fake-audio-capture={speech_path}",
            ],
        )
        context = browser.new_context(permissions=["microphone"])
        page = context.new_page()
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        # Simulate permission denied on first getUserMedia call, then allow real fake-mic on retry
        page.add_init_script("""
            (() => {
                const orig = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
                let deniedOnce = true;
                navigator.mediaDevices.getUserMedia = async (constraints) => {
                    if (deniedOnce) {
                        deniedOnce = false;
                        throw new DOMException("Permission denied", "NotAllowedError");
                    }
                    return orig(constraints);
                };
            })();
        """)

        login_and_open_live(page)
        page.get_by_role("button", name="Start Live Detection").click()
        page.wait_for_selector(".live-error", timeout=5000)
        err_text = page.locator(".live-error").inner_text()
        print(f"  Denied error rendered: {err_text!r}")
        assert "microphone blocked" in err_text.lower()
        assert page.locator("[data-testid='live-error-details']").count() == 1
        assert page.locator("button.live-start-button").is_visible(), "Start button should remain available for retry"

        # Retry now succeeds
        page.get_by_role("button", name="Start Live Detection").click()
        page.wait_for_selector("text=MICROPHONE ACTIVE", timeout=5000)
        assert page.locator(".live-error").count() == 0, "Error banner should clear on retry"
        page.wait_for_selector(".timeline-window", timeout=12000)
        page.get_by_role("button", name="Stop Detection").click()
        time.sleep(1.5)
        hist = get_history(page)
        assert len(hist) == 1, f"Expected 1 history entry after successful retry, got {len(hist)}"
        assert not page_errors, f"Page errors: {page_errors}"
        print("  PASS F2.3 permission denied recovered cleanly on retry")
        browser.close()


if __name__ == "__main__":
    test_speech_20s()
    test_silence()
    test_permission_denied_and_retry()
    print("\nF2 OVERALL: PASS")
