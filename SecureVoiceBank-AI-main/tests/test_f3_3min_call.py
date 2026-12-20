import time
from playwright.sync_api import sync_playwright
from test_f3_voip_core import launch_peer, get_debug, get_history


def test_3_minute_call():
    print("=== F3 Sustained 3-Minute (180s) Two-Way VoIP Call ===")
    with sync_playwright() as p:
        bA, _, pA, errA = launch_peer(p, "scam_otp.wav", "Long A", "longa@test.local")
        bB, _, pB, errB = launch_peer(p, "benign.wav", "Long B", "longb@test.local")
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

            t0 = time.monotonic()
            for tick in range(1, 7):  # 6 x 30s = 180s
                target = t0 + tick * 30.0
                while time.monotonic() < target:
                    time.sleep(1.0)
                stA = get_debug(pA)
                stB = get_debug(pB)
                elapsed = round(time.monotonic() - t0, 1)
                print(
                    f"  t={elapsed:5.1f}s | A(prod={stA['diagnostics']['windowsProduced']}, "
                    f"sent={stA['diagnostics']['windowsSent']}, ans={stA['diagnostics']['windowsAnswered']}, "
                    f"skip={stA['diagnostics']['windowsSkipped']}, stt={stA['diagnostics']['sttEngine']}, rc={stA['diagnostics']['sttReconnects']}) | "
                    f"B(prod={stB['diagnostics']['windowsProduced']}, sent={stB['diagnostics']['windowsSent']}, "
                    f"ans={stB['diagnostics']['windowsAnswered']}, skip={stB['diagnostics']['windowsSkipped']}, "
                    f"stt={stB['diagnostics']['sttEngine']}, rc={stB['diagnostics']['sttReconnects']})",
                    flush=True,
                )
                assert stA["isConnected"] and stB["isConnected"], "Call dropped during 3-minute run!"

            finalA = get_debug(pA)["diagnostics"]
            finalB = get_debug(pB)["diagnostics"]

            pA.locator("[data-testid='end-call-btn']").click()
            pA.wait_for_selector("[data-testid='create-call-btn']", timeout=10000)
            pB.wait_for_selector("[data-testid='create-call-btn']", timeout=10000)
            time.sleep(1.5)

            histA = len(get_history(pA))
            histB = len(get_history(pB))
            print(f"  3-MIN SUMMARY A: {finalA} | history={histA}")
            print(f"  3-MIN SUMMARY B: {finalB} | history={histB}")
            assert finalA["windowsAnswered"] >= 35 and finalB["windowsAnswered"] >= 35
            assert histA == 1 and histB == 1
            assert not errA["page"] and not errB["page"]
            print("3-MINUTE CALL BENCHMARK: PASS")
        finally:
            bA.close()
            bB.close()


if __name__ == "__main__":
    test_3_minute_call()
