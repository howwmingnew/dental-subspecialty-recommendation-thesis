# -*- coding: utf-8 -*-
"""病人端「從頭點到尾」自動測試（Playwright）的共用設定。

跟 app/tests/ 分開放：這組要開真的瀏覽器、起真的 gateway，比較慢。
改到前端（app/web/）或病人流程時再跑：

    venv_demo\\Scripts\\python.exe -m pytest app/tests_e2e/

- 分科用假的 TAIDE（fake_taide.py，跑在測試行程的背景執行緒），不需要顯示卡。
- gateway 用子行程起（工作目錄 app/），所有資料庫導到 tmp，不會寫進 app/data/。
- 研究盲測要另起一個 gateway：TRIAGE_BLIND 是那個行程的環境變數。
- 頁面上只要出現 JavaScript 錯誤，該測試就算失敗（見 page fixture）。
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

_DB_ENV = ("RECORDS_DB_PATH", "SERIAL_DB_PATH", "TRACKING_DB_PATH", "AUDIT_DB_PATH", "FEEDBACK_DB_PATH")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_http(url: str, proc: subprocess.Popen | None = None, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"服務還沒就緒就結束了（exit {proc.returncode}）：{url}")
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(0.3)
    raise RuntimeError(f"等了 {timeout} 秒還連不上：{url}")


@pytest.fixture(scope="session")
def fake_taide_url():
    import uvicorn
    from fake_taide import app

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    _wait_http(url + "/health")
    yield url
    server.should_exit = True
    thread.join(timeout=5)


def _start_gateway(data_dir: Path, fake_url: str, extra_env: dict[str, str]):
    port = _free_port()
    env = os.environ.copy()
    env.update({name: str(data_dir / (name.split("_")[0].lower() + ".db")) for name in _DB_ENV})
    env.update({
        "ASR_TAIDE_URL": fake_url,
        "GEN_BASE_URL": fake_url + "/v1",   # 本機若設了真的 LLM 端點，這裡蓋掉
        "TRIAGE_BLIND": "", "STUDY_ID_ENABLED": "", "VOICE_ENABLED": "", "TTS_ENABLED": "",
        "DOCTOR_TEST_USER": "", "DOCTOR_TEST_PASSWORD": "", "FEEDBACK_ADMIN_TOKEN": "",
        "PYTHONIOENCODING": "utf-8",
    })
    env.update(extra_env)
    log_path = data_dir / "gateway.log"
    log = open(log_path, "wb")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "gateway:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(APP_DIR), env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    try:
        _wait_http(url + "/", proc)
    except RuntimeError:
        proc.kill()
        log.close()
        raise RuntimeError("gateway 起不來，log：\n" + log_path.read_text(encoding="utf-8", errors="replace"))
    return proc, log, url


@pytest.fixture(scope="session")
def _gateway_factory(tmp_path_factory, fake_taide_url):
    started = []

    def start(name: str, extra_env: dict[str, str]) -> str:
        proc, log, url = _start_gateway(tmp_path_factory.mktemp(name), fake_taide_url, extra_env)
        started.append((proc, log))
        return url

    yield start
    for proc, log in started:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


@pytest.fixture(scope="session")
def gateway(_gateway_factory) -> str:
    """一般模式（病人看得到建議科別）。"""
    return _gateway_factory("gw_normal", {})


@pytest.fixture(scope="session")
def blind_gateway(_gateway_factory) -> str:
    """研究盲測：跟 start.ps1 -Blind 一樣，連研究編號一起打開。"""
    return _gateway_factory("gw_blind", {"TRIAGE_BLIND": "1", "STUDY_ID_ENABLED": "1"})


@pytest.fixture(scope="session")
def browser():
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


def _open_page(browser):
    """開一個新分頁；結束時頁面上有 JavaScript 錯誤就算失敗。fixture 用 `yield from _open_page(...)`。"""
    context = browser.new_context(viewport={"width": 1280, "height": 900}, locale="zh-TW")
    pg = context.new_page()
    pg.set_default_timeout(15000)
    js_errors: list[str] = []
    pg.on("pageerror", lambda exc: js_errors.append(str(exc)))
    pg.on("dialog", lambda d: d.dismiss())  # 萬一跳出 confirm()，別讓測試卡住
    yield pg
    context.close()
    assert not js_errors, "頁面上出現 JavaScript 錯誤：\n" + "\n".join(js_errors)


@pytest.fixture
def page(browser):
    yield from _open_page(browser)


@pytest.fixture(scope="session")
def mic_browser(browser):
    """假麥克風（一直發嗶聲）要在啟動 Chrome 時就給參數，所以另開一個（沿用同一個 Playwright）。"""
    b = browser.browser_type.launch(args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"])
    yield b
    b.close()


@pytest.fixture
def mic_page(mic_browser):
    yield from _open_page(mic_browser)
