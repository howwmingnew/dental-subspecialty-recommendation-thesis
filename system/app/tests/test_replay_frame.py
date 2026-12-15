# -*- coding: utf-8 -*-
"""重播頁「畫面重播」的病人端框（/admin/replay-frame）：不准連網、接不上就明講（使用者 2026-11-26）。

重演用真的病人端網頁；它一旦連到真的 API，就會把假事件寫進研究用的互動紀錄、產生假病歷、占掉填單序號。
所以這裡守三件事：shim 一定比病人端程式先跑、CSP 擋網路（shim 壞了也連不出去）、接不上就 500 不退回。
"""
from __future__ import annotations

from fastapi.testclient import TestClient

import gateway
from audit import store as audit_store
from gateway import app

client = TestClient(app, client=("127.0.0.1", 50000))
remote_client = TestClient(app, client=("192.168.1.50", 40000))


def test_frame_runs_shim_before_any_patient_script_and_blocks_network():
    res = client.get("/admin/replay-frame")
    assert res.status_code == 200
    html = res.text
    assert '<script src="/features.js"></script>' not in html          # 換成 shim 了
    shim_at = html.index("__replayBridge")
    for script in ("context.js", "tracker.js", "app.js"):
        assert shim_at < html.index(f"/static/js/{script}"), script      # 埋點的第一筆也要被接走
    csp = res.headers["content-security-policy"]
    assert "connect-src 'none'" in csp                                   # shim 沒跑也連不出去
    assert "frame-ancestors 'self'" in csp
    assert res.headers["cache-control"] == "no-store"


def test_frame_refuses_when_shim_would_break(tmp_path, monkeypatch):
    """註解裡寫到結束 script 標籤，內嵌後標籤提早結束、shim 整段不跑（11/26 真的發生過）→ 500，不出頁面。"""
    bad = tmp_path / "shim.js"
    bad.write_text("/* </script> */", encoding="utf-8")
    monkeypatch.setattr(gateway, "TRACKING_REPLAY_SHIM_JS", bad)
    assert client.get("/admin/replay-frame").status_code == 500


def test_frame_refuses_when_patient_page_changed(monkeypatch):
    """index.html 改掉 /features.js 那一行：不能退回成會連網的病人端，直接 500。"""
    monkeypatch.setattr(gateway, "_versioned_index_html", lambda: "<html><body>改版了</body></html>")
    res = client.get("/admin/replay-frame")
    assert res.status_code == 500
    assert "features.js" in res.json()["detail"]


def test_replay_page_has_its_styles_and_scripts_inlined():
    """樣式、共用小工具、播放器內嵌進重播頁（遠端用 ?token= 時另開網址會 403）。"""
    html = client.get("/admin/sessions").text
    for tag in ('href="admin.css"', 'src="admin-shared.js"', 'src="replay-player.js"'):
        assert tag not in html, tag
    assert "ReplayPlayer" in html and "EVENT_TYPE_NAMES" in html and ".rp-cursor" in html


def test_replay_page_refuses_when_an_asset_cannot_be_inlined(tmp_path, monkeypatch):
    page = tmp_path / "admin.html"
    page.write_text("<html><body>少了樣式那一行</body></html>", encoding="utf-8")
    monkeypatch.setattr(gateway, "TRACKING_ADMIN_HTML", page)
    res = client.get("/admin/sessions")
    assert res.status_code == 500
    assert "admin.css" in res.json()["detail"]


def test_replay_frame_needs_admin_from_outside():
    assert remote_client.get("/admin/replay-frame").status_code == 403


def test_audit_files_replay_frame_as_a_page_view():
    assert audit_store.classify("GET", "/admin/replay-frame") == ("page", None)


def test_inlining_refuses_html_comment_opener_in_scripts(tmp_path, monkeypatch):
    """script 裡出現 "<!--"，HTML 解析器會把後面的結束標籤當內容、吞掉整頁（審查 2026-11-26 抓到）。"""
    bad = tmp_path / "shim.js"
    bad.write_text("const tpl = `<!-- 註解 -->`;", encoding="utf-8")
    monkeypatch.setattr(gateway, "TRACKING_REPLAY_SHIM_JS", bad)
    assert client.get("/admin/replay-frame").status_code == 500


def test_replay_page_cannot_be_framed_by_other_sites():
    """有批次刪除：別的網站不能把重播頁嵌進去騙人按（點擊劫持）。"""
    res = client.get("/admin/sessions")
    assert res.headers["x-frame-options"] == "DENY"
