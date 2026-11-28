"""Optional local browser acceptance check (requires playwright and Edge/Chromium)."""

import json
from pathlib import Path
import threading

from playwright.sync_api import sync_playwright, expect
from cluedo_rl.game import Game
from cluedo_rl.web_server import make_server


def main():
    server = make_server(port=0, particles=48)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    output = Path("runs/browser-check")
    output.mkdir(parents=True, exist_ok=True)
    try:
        with sync_playwright() as p:
            edge = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
            browser = p.chromium.launch(executable_path=str(edge) if edge.exists() else None, headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1050}, device_scale_factor=1)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{server.server_port}")
            page.locator("#workspace").wait_for(state="visible")
            assert page.locator("#own-hand .mini-card").count() == 6
            page.locator("#rooms-clear").click()
            for room in (12, 13, 14):
                page.locator(f'[data-room="{room}"]').click()
            with page.expect_response(lambda r: "/api/sim/rooms" in r.url) as result:
                page.locator("#rooms-save").click()
            assert result.value.json()["prediction"]["rooms"] == [12, 13, 14]
            before = page.locator("#stat-turn").inner_text()
            page.locator("#sim-step").click()
            expect(page.locator("#stat-turn")).not_to_have_text("00")
            assert page.locator("#stat-turn").inner_text() != before
            page.locator("#sim-viewer").select_option("1")
            expect(page.locator("#hand-owner")).to_contain_text("Oyuncu 2")
            page.screenshot(path=str(output / "simulation.png"), full_page=True)
            page.locator("#sim-play").click()
            expect(page.locator("#stat-turn")).not_to_have_text("01")
            page.locator("#sim-play").click()
            page.locator("#tab-assistant").click()
            page.locator("#setup-panel").wait_for(state="visible")
            game = Game(seed=11, starting_player=0)
            for c in game.hands[0]:
                page.locator(f'#hand-picker input[value="{c}"]').check()
            page.locator("#real-names").fill("Ben, Ada, Deniz")
            page.locator('#setup-form button[type="submit"]').click()
            page.locator("#event-panel").wait_for(state="visible")
            page.locator("#rooms-clear").click()
            for room in (12, 13, 14):
                page.locator(f'[data-room="{room}"]').click()
            with page.expect_response(lambda r: "/api/assistant/rooms" in r.url) as result:
                page.locator("#rooms-save").click()
            payload = result.value.json()
            assert payload["prediction"]["rooms"] == [12, 13, 14]
            assert payload["prediction"]["legal_question_count"] == 108
            assert all(a["cards"][2] in (12, 13, 14) for a in payload["prediction"]["actions"])
            page.locator("#room-selection-mode").select_option("block")
            page.locator("#rooms-clear").click()
            for room in (15, 16):
                page.locator(f'[data-room="{room}"]').click()
            with page.expect_response(lambda r: "/api/assistant/rooms" in r.url) as result:
                page.locator("#rooms-save").click()
            payload = result.value.json()
            assert payload["room_rule"] == {"mode": "block", "selected": [15, 16]}
            assert all(a["cards"][2] not in (15, 16) for a in payload["prediction"]["actions"])
            assert all(r["policy_probability"] == 0 for r in payload["prediction"]["room_choices"] if r["room"] in (15, 16))
            page.screenshot(path=str(output / "room-constraints.png"), full_page=True)
            # Record a valid unanswered question: all three envelope cards.
            for selector, card in zip(("event-suspect", "event-weapon", "event-room"), game.envelope):
                page.locator(f"#{selector}").select_option(str(card))
            page.locator("#event-responder").select_option("")
            with page.expect_response(lambda r: "/api/assistant/event" in r.url) as result:
                page.locator('#event-form button[type="submit"]').click()
            assert result.value.status == 200
            expect(page.locator("#stat-confidence")).to_have_text("100,0%")
            assert page.locator(".proof").count() == 1
            page.screenshot(path=str(output / "companion.png"), full_page=True)
            with page.expect_download() as download:
                page.locator("#export-button").click()
            saved = output / "browser-session.json"
            download.value.save_as(str(saved))
            assert json.loads(saved.read_text())["config"]["hand"] == list(game.hands[0])
            page.locator("#undo-event").click()
            expect(page.locator("#stat-turn")).to_have_text("00")
            page.locator("#import-file").set_input_files(str(saved))
            expect(page.locator("#stat-confidence")).to_have_text("100,0%")
            page.reload()
            expect(page.locator("#stat-confidence")).to_have_text("100,0%")
            expect(page.locator("#room-selection-mode")).to_have_value("block")
            page.set_viewport_size({"width": 390, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "Mobile overflow"
            page.screenshot(path=str(output / "mobile.png"), full_page=True)
            assert not errors, errors
            browser.close()
            print("Browser acceptance passed: simulation, perspective, autoplay, external game, allow/block room rules, proof, export/import, reload, mobile.")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


if __name__ == "__main__":
    main()
