# -*- coding: utf-8 -*-
"""pytest 共用設定。

gateway.py 內採「扁平匯入」(如 `import config`、`from intake... import ...`)，
代表執行時預期 app/ 目錄本身即在 sys.path 上（例如以
`uvicorn gateway:app` 在 app/ 目錄下啟動）。測試從專案根目錄執行 pytest 時
不會自動具備這個條件，故在此手動補上。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))


@pytest.fixture(autouse=True)
def _isolated_audit_db(tmp_path, monkeypatch):
    """所有測試一律把存取稽核 db 導到各自的 tmp_path。

    這個 fixture 必須是 autouse 且放在 conftest（而非個別測試檔）：任何打到
    admin 端點的測試都會經過 feedback/auth.py 的 require_admin，而它每次都會
    寫一筆稽核紀錄。若不導開，test_feedback／test_tracking 等既有測試會把測試
    流量寫進真正的 app/data/audit.db，污染正式稽核紀錄——稽核檔被測試資料混入
    就失去證據價值，這是不可接受的。
    """
    from audit import store as audit_store

    monkeypatch.setenv("AUDIT_DB_PATH", str(tmp_path / "audit.db"))
    # 開發機可能為了比較新舊版設了 PI_PIPELINE=legacy（CLAUDE.md 教的），測試一律跑預設的新版
    monkeypatch.delenv("PI_PIPELINE", raising=False)
    # 填單序號同理：/intake/record 每次都會取號，不導開會把測試號碼寫進真正的 serials.db
    monkeypatch.setenv("SERIAL_DB_PATH", str(tmp_path / "serials.db"))
    # 醫師端病歷存放區同理（/intake/record 每次都會存一份）
    monkeypatch.setenv("RECORDS_DB_PATH", str(tmp_path / "records.db"))
    # 互動紀錄是研究資料：/intake/* 每次都會記事件。以前只靠各測試檔自己導開，
    # 2026-11-25 發現新測試檔漏導，每跑一次 pytest 就寫幾百筆假場次進 app/data/interactions.db。
    # 個別測試要自己的路徑照樣 setenv 蓋過去即可。
    monkeypatch.setenv("TRACKING_DB_PATH", str(tmp_path / "interactions.db"))
    monkeypatch.setenv("FEEDBACK_DB_PATH", str(tmp_path / "feedback.db"))
    audit_store.reset_schema_cache()
    yield
    audit_store.reset_schema_cache()


@pytest.fixture(autouse=True)
def _asr_models_ready(monkeypatch):
    """:8001 的模型沒載完前，除了 /health 一律 503（asr_taide_service._require_ready）。
    測試不跑 startup、自己把假模型塞進 _state，所以這裡當作已載完；要測「載入中」的自己再蓋掉。"""
    asr = sys.modules.get("asr_taide_service")
    if asr is not None:
        monkeypatch.setattr(asr, "_load_status", {**asr._load_status, "phase": "ready"})
