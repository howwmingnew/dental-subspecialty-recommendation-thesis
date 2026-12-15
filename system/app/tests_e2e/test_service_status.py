# -*- coding: utf-8 -*-
"""剛開 server、AI 模型還在載：首頁列出載到哪一步，好了之前不能送出描述（使用者 2026-12-07）。

真的 :8001 載入要一分鐘，這裡在瀏覽器攔下 /health、回假的進度。
"""
import json

from patient import open_home

LOADING = {"ok": False, "loading": {"phase": "loading", "elapsed_s": 12, "steps": [
    {"label": "語音辨識模型", "state": "done"},
    {"label": "AI 分科模型（TAIDE）", "state": "running"},
]}}
BUSY = {"ok": False, "loading": {"phase": "busy", "elapsed_s": 0, "steps": []}}
UNREACHABLE = {"ok": False, "loading": {"phase": "unreachable", "elapsed_s": 0, "steps": []}}
GATEWAY_DOWN = "gateway_down"   # 連不上 gateway 本身（關掉了、網路斷了）
HANGS = "hangs"                 # gateway 收了請求卻一直不回（例如 tunnel 卡住）


def serve_health(page, health: dict) -> dict:
    """攔下首頁問的 /health，回 state["health"]（測試中途可以換）；state["polls"] 記問了幾次。
    health 也可以是 GATEWAY_DOWN（連線失敗）或 HANGS（不回答）。"""
    state = {"health": health, "polls": 0}

    def fulfill(route):
        state["polls"] += 1
        if state["health"] == GATEWAY_DOWN:
            route.abort()
        elif state["health"] != HANGS:            # HANGS：什麼都不做，請求就一直掛著
            route.fulfill(status=200, content_type="application/json", body=json.dumps(state["health"]))

    page.route("**/health", fulfill)
    return state


def wait_polls(page, state: dict, n: int) -> None:
    """等首頁再問 n 次 /health（每次都是上一次的畫面畫完才排下一次）。10 秒等不到就失敗，不要卡住整套測試。"""
    target = state["polls"] + n
    for _ in range(100):
        if state["polls"] >= target:
            return
        page.wait_for_timeout(100)
    raise AssertionError(f"首頁沒有再問 /health：問了 {state['polls']} 次，要等到 {target} 次")


def test_home_shows_progress_and_blocks_send_until_ready(page, gateway):
    state = serve_health(page, LOADING)
    open_home(page, gateway)

    box = page.locator("#serviceStatus")
    box.wait_for(state="visible")
    assert "系統準備中" in box.inner_text() and "已等 12 秒" in box.inner_text()
    assert "AI 分科模型（TAIDE）" in box.locator("li.is-running").inner_text()
    assert page.locator("#sendBtn").is_disabled()

    page.fill("#textInput", "牙齒痛")                 # 可以先打字
    page.press("#textInput", "Enter")                 # Enter 也送不出去
    page.wait_for_selector("text=系統還在準備中")
    assert page.evaluate("(window.APP_CONTEXT || {}).flowStage") == "home"

    state["health"] = {"ok": True, "loading": {"phase": "ready", "elapsed_s": 60, "steps": []}}
    box.wait_for(state="hidden", timeout=5000)        # 下一次問（2 秒內）就收起來
    assert page.locator("#sendBtn").is_enabled()
    assert not page.locator("text=系統還在準備中").is_visible()   # 剛剛的錯誤也收掉


def test_busy_service_keeps_last_progress_instead_of_flipping(page, gateway):
    """載 TAIDE 時 :8001 忙到來不及回答（gateway 回 busy）：照舊顯示上次的進度，不跳成「啟動中」。"""
    state = serve_health(page, LOADING)
    open_home(page, gateway)
    page.locator("#serviceStatus li.is-running").wait_for()
    state["health"] = BUSY
    wait_polls(page, state, 2)
    text = page.inner_text("#serviceStatus")
    assert "系統準備中" in text and "啟動中" not in text
    assert "AI 分科模型（TAIDE）" in page.locator("#serviceStatus li.is-running").inner_text()


def test_after_restart_busy_does_not_show_old_progress(page, gateway):
    """:8001 中途斷掉又重開：重開後的 busy 不能拿上一輪的步驟來顯示。"""
    state = serve_health(page, LOADING)
    open_home(page, gateway)
    page.locator("#serviceStatus li.is-running").wait_for()
    state["health"] = UNREACHABLE
    page.wait_for_selector("text=AI 分科服務啟動中")
    state["health"] = BUSY
    page.wait_for_selector("text=系統準備中")
    assert page.locator("#serviceStatus li").count() == 0


def test_busy_on_a_fresh_page_is_still_just_preparing(page, gateway):
    """剛打開就遇到 busy（還沒看過進度）：也是「系統準備中」，不是「啟動中」。"""
    serve_health(page, BUSY)
    open_home(page, gateway)
    page.wait_for_selector("text=系統準備中")
    assert "啟動中" not in page.inner_text("#serviceStatus")
    assert page.locator("#sendBtn").is_disabled()


def test_load_failure_tells_patient_to_get_staff(page, gateway):
    serve_health(page, {"ok": False, "loading": {"phase": "failed", "elapsed_s": 30, "steps": []}})
    open_home(page, gateway)
    page.wait_for_selector("#serviceStatus.is-error")
    assert "請通知工作人員" in page.inner_text("#serviceStatus")
    assert page.locator("#sendBtn").is_disabled()


def test_service_not_answering_for_minutes_tells_patient_to_get_staff(page, gateway):
    """:8001 沒開、當掉或卡住：不能讓病人一直等，2 分鐘後改叫人（busy 一直沒好也一樣）。"""
    state = serve_health(page, UNREACHABLE)
    page.clock.install()
    open_home(page, gateway)
    page.wait_for_selector("text=AI 分科服務啟動中")
    assert not page.locator("#serviceStatus.is-error").is_visible()
    state["health"] = BUSY                            # 開了但卡住：一樣算沒回答
    page.clock.fast_forward("02:10")
    page.wait_for_selector("#serviceStatus.is-error")
    assert "請通知工作人員" in page.inner_text("#serviceStatus")
    assert page.locator("#sendBtn").is_disabled()


def test_gateway_down_for_minutes_tells_patient_to_get_staff(page, gateway):
    """連不上 gateway 本身：一開始說「重試中」，2 分鐘還連不上也要改叫人，不能一直重試下去。"""
    serve_health(page, GATEWAY_DOWN)
    page.clock.install()
    open_home(page, gateway)
    page.wait_for_selector("text=連不上伺服器")
    assert "請通知工作人員" not in page.inner_text("#serviceStatus")
    page.clock.fast_forward("02:10")
    page.wait_for_selector("text=請通知工作人員")
    assert page.locator("#sendBtn").is_disabled()


def test_health_request_that_never_answers_does_not_freeze_the_page(page, gateway):
    """/health 掛著不回：不能永遠停在上一個畫面，等一陣子就當作連不上、繼續問，2 分鐘後改叫人。"""
    state = serve_health(page, LOADING)
    page.clock.install()
    open_home(page, gateway)
    page.locator("#serviceStatus li.is-running").wait_for()
    state["health"] = HANGS
    page.clock.fast_forward("00:03")                  # 下一次問：掛住
    page.clock.fast_forward("00:11")                  # 等太久，放棄這次
    page.wait_for_selector("text=連不上伺服器")
    polls = state["polls"]
    page.clock.fast_forward("00:03")
    wait_polls(page, state, 1)                        # 還會繼續問
    assert state["polls"] > polls
    page.clock.fast_forward("02:10")
    page.clock.fast_forward("00:11")
    page.wait_for_selector("text=請通知工作人員")
