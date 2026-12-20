import os
import json
import time
from pathlib import Path
import httpx
from playwright.sync_api import sync_playwright

BASE_URL = os.getenv("SVB_TEST_URL", "http://127.0.0.1:5173")
AUDIO_DIR = Path(os.getenv("SVB_TEST_AUDIO_DIR", Path(__file__).resolve().parent / "audio")).resolve()


def run_api_tests():
    print(f"=== F1 API Tests (via Vite proxy {BASE_URL}/api/detect) ===")
    results = {}

    for fname in ["speech.wav", "stereo.wav", "8khz.wav"]:
        fp = AUDIO_DIR / fname
        t0 = time.perf_counter()
        with fp.open("rb") as f:
            r = httpx.post(f"{BASE_URL}/api/detect", files={"file": (fname, f, "audio/wav")}, timeout=60.0)
        ms = (time.perf_counter() - t0) * 1000
        assert r.status_code == 200, f"{fname}: HTTP {r.status_code} {r.text}"
        d = r.json()
        assert d["success"] is True and d["speech_detected"] is True, f"{fname}: {d}"
        det = d["detection"]
        assert det["verdict"] in ("AI", "GENUINE")
        assert isinstance(det["ai_probability"], (int, float))
        assert isinstance(det["maximum_ai_probability"], (int, float))
        assert len(det["window_results"]) >= 1
        results[fname] = {
            "http": r.status_code,
            "ms": round(ms, 1),
            "verdict": det["verdict"],
            "mean_ai": det["ai_probability"],
            "peak_ai": det["maximum_ai_probability"],
            "windows": det["windows_analyzed"],
        }
        print(f"  PASS {fname}: {results[fname]}")

    # Silence
    with (AUDIO_DIR / "silence.wav").open("rb") as f:
        r = httpx.post(f"{BASE_URL}/api/detect", files={"file": ("silence.wav", f, "audio/wav")}, timeout=60.0)
    assert r.status_code == 200
    d = r.json()
    assert d["speech_detected"] is False and "detection" not in d
    assert "no speech" in d["message"].lower()
    print(f"  PASS silence.wav: HTTP 200, message={d['message']!r}")

    # Short 0.5s
    with (AUDIO_DIR / "short_0.5s.wav").open("rb") as f:
        r = httpx.post(f"{BASE_URL}/api/detect", files={"file": ("short_0.5s.wav", f, "audio/wav")}, timeout=60.0)
    assert r.status_code == 200
    d = r.json()
    assert d["speech_detected"] is False and "detection" not in d
    assert "traceback" not in d["message"].lower()
    print(f"  PASS short_0.5s.wav: HTTP 200, message={d['message']!r}")

    # Corrupt
    with (AUDIO_DIR / "corrupt.wav").open("rb") as f:
        r = httpx.post(f"{BASE_URL}/api/detect", files={"file": ("corrupt.wav", f, "audio/wav")}, timeout=60.0)
    assert r.status_code == 400, f"corrupt.wav expected 400 got {r.status_code}: {r.text}"
    detail = r.json()["detail"]
    for forbidden in ["traceback", "/tmp/", "0x", "ffmpeg version"]:
        assert forbidden not in detail.lower(), f"Raw error leaked in corrupt.wav: {detail}"
    print(f"  PASS corrupt.wav: HTTP 400, detail={detail!r}")

    # Large >20 MB
    with (AUDIO_DIR / "large_22mb.wav").open("rb") as f:
        r = httpx.post(f"{BASE_URL}/api/detect", files={"file": ("large_22mb.wav", f, "audio/wav")}, timeout=60.0)
    assert r.status_code == 413, f"large_22mb.wav expected 413 got {r.status_code}: {r.text}"
    detail = r.json()["detail"]
    assert "20 mb" in detail.lower()
    print(f"  PASS large_22mb.wav: HTTP 413, detail={detail!r}")


def sign_up_and_login(page):
    page.goto(BASE_URL, wait_until="networkidle")
    page.get_by_role("button", name="Create account").click()
    page.fill("#securevoicebank-name", "F1 Tester")
    page.fill("#securevoicebank-signup-email", "f1@test.local")
    page.fill("#securevoicebank-signup-password", "password123")
    page.fill("#securevoicebank-confirm-password", "password123")
    page.locator("label.signup-terms").click()
    page.get_by_role("button", name="CREATE ACCOUNT").click()
    page.wait_for_selector("#securevoicebank-email", timeout=5000)
    page.fill("#securevoicebank-email", "f1@test.local")
    page.fill("#securevoicebank-password", "password123")
    page.get_by_role("button", name="SIGN IN").click()
    page.wait_for_selector("text=Security Dashboard", timeout=5000)
    page.wait_for_selector("text=SYSTEM ONLINE", timeout=5000)


def get_history_count(page):
    return page.evaluate(
        "() => JSON.parse(localStorage.getItem('securevoicebank_detection_history') || '[]').length"
    )


def upload_and_analyze(page, fname, expect_mode="result"):
    # Reset if already loaded
    remove_btn = page.locator("button[title='Remove audio']")
    if remove_btn.count() > 0:
        remove_btn.click()
    page.locator(".audio-analyzer input[type='file']").set_input_files(str(AUDIO_DIR / fname))
    page.wait_for_selector("button.analyze-button", timeout=5000)
    page.locator("button.analyze-button").click()
    if expect_mode == "result":
        page.wait_for_selector(".analysis-result", timeout=30000)
        return page.locator(".analysis-result").inner_text()
    elif expect_mode == "notice":
        page.wait_for_selector(".analysis-notice", timeout=30000)
        assert page.locator(".analysis-error").count() == 0, "Expected neutral notice, not red error!"
        return page.locator(".analysis-notice").inner_text()
    else:
        page.wait_for_selector(".analysis-error", timeout=30000)
        return page.locator(".analysis-error").inner_text()


def run_ui_tests():
    print("\n=== F1 UI Tests (Playwright Chromium) ===")
    console_errors = []
    page_errors = []

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.getenv("SVB_TEST_BROWSER_CHANNEL"), headless=True)
        context = browser.new_context()
        page = context.new_page()
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        sign_up_and_login(page)
        print("  PASS Auth + Dashboard SYSTEM ONLINE")

        page.get_by_role("button", name="Analyze Audio").click()
        page.wait_for_selector(".audio-analyzer", timeout=5000)

        # 1. speech.wav
        res = upload_and_analyze(page, "speech.wav", expect_mode="result")
        assert "VOICE AUTHENTICITY ASSESSMENT" in res.upper()
        assert "DETECTION TIMELINE" in res.upper()
        assert get_history_count(page) == 1
        print(f"  PASS UI speech.wav -> rendered result + timeline, history=1")

        # 2. stereo.wav
        upload_and_analyze(page, "stereo.wav", expect_mode="result")
        assert get_history_count(page) == 2
        print("  PASS UI stereo.wav -> rendered result, history=2")

        # 3. 8khz.wav
        upload_and_analyze(page, "8khz.wav", expect_mode="result")
        assert get_history_count(page) == 3
        print("  PASS UI 8khz.wav -> rendered result, history=3")

        # 4. silence.wav -> neutral info notice "No speech detected", NOT "0% AI" and NOT red "Analysis failed"
        msg = upload_and_analyze(page, "silence.wav", expect_mode="notice")
        assert "no speech" in msg.lower() and "0%" not in msg and "analysis failed" not in msg.lower()
        assert page.locator(".analysis-result").count() == 0
        assert get_history_count(page) == 3
        print(f"  PASS UI silence.wav -> neutral notice {msg.splitlines()[-1]!r}, history=3")

        # 5. short_0.5s.wav -> neutral notice
        msg = upload_and_analyze(page, "short_0.5s.wav", expect_mode="notice")
        assert "traceback" not in msg.lower()
        assert get_history_count(page) == 3
        print(f"  PASS UI short_0.5s.wav -> neutral notice {msg.splitlines()[-1]!r}, history=3")

        # 6. corrupt.wav -> clear human-readable error, no stack trace
        err = upload_and_analyze(page, "corrupt.wav", expect_mode="error")
        assert "could not decode audio file" in err.lower()
        assert "traceback" not in err.lower() and "/tmp/" not in err.lower()
        assert get_history_count(page) == 3
        print(f"  PASS UI corrupt.wav -> {err.splitlines()[-1]!r}, history=3")

        # 7. large_22mb.wav -> clear rejection message
        err = upload_and_analyze(page, "large_22mb.wav", expect_mode="error")
        assert "20 mb" in err.lower()
        assert get_history_count(page) == 3
        print(f"  PASS UI large_22mb.wav -> {err.splitlines()[-1]!r}, history=3")

        # 8. Auto-save OFF respected
        page.get_by_role("button", name="Settings").click()
        page.locator("button[aria-label='Toggle auto-save detection history']").click()
        page.get_by_role("button", name="Analyze Audio").click()
        upload_and_analyze(page, "speech.wav", expect_mode="result")
        assert get_history_count(page) == 3, f"Auto-save OFF still saved! count={get_history_count(page)}"
        print("  PASS UI auto-save OFF respected (history stayed 3)")

        # 9. Auto-save ON saves exactly 1 entry
        page.get_by_role("button", name="Settings").click()
        page.locator("button[aria-label='Toggle auto-save detection history']").click()
        page.get_by_role("button", name="Analyze Audio").click()
        upload_and_analyze(page, "speech.wav", expect_mode="result")
        assert get_history_count(page) == 4, f"Expected 4 history items got {get_history_count(page)}"
        print("  PASS UI auto-save ON added exactly 1 entry (history=4)")

        # 10. History & Analytics render cleanly
        page.get_by_role("button", name="History").click()
        page.wait_for_selector(".history-item", timeout=5000)
        assert page.locator(".history-item").count() == 4
        page.get_by_role("button", name="Analytics").click()
        page.wait_for_selector(".analytics-page", timeout=5000)
        assert "4" in page.locator(".analytics-page").inner_text()
        print("  PASS UI History (4 entries) & Analytics rendered cleanly")

        # Filter out expected 400/413 browser network error logs from negative tests
        unexpected_console = [
            c for c in console_errors
            if "400 (Bad Request)" not in c
            and "413 (Content Too Large)" not in c
            and "413 (Request Entity Too Large)" not in c
            and "SecureVoiceBank analysis error:" not in c
        ]
        assert not page_errors, f"Page errors: {page_errors}"
        assert not unexpected_console, f"Unexpected console errors: {unexpected_console}"
        print(f"  PASS Zero page errors and zero unexpected console errors")
        browser.close()


if __name__ == "__main__":
    run_api_tests()
    run_ui_tests()
    print("\nF1 OVERALL: PASS")
