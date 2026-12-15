# -*- coding: utf-8 -*-
"""首頁的 JS/CSS 版本號自動算（2026-11-26）。

以前 index.html 的 ?v= 是手改的，11/26 發現還停在 11/16，瀏覽器一直用舊的 JS/CSS
（病歷頁底部被切掉的修正，病人可能根本拿不到）。改成 gateway 送首頁時依檔案內容算指紋。
"""
from __future__ import annotations

import hashlib
import re

from fastapi.testclient import TestClient

import gateway

client = TestClient(gateway.app)


def _versions(html: str) -> dict[str, str]:
    return dict(re.findall(r'/static/([\w./-]+)\?v=([\w.-]+)', html))


def test_every_static_ref_gets_content_hash():
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["cache-control"] == "no-cache"
    versions = _versions(r.text)
    assert "js/app.js" in versions and "css/app.css" in versions
    for rel, v in versions.items():
        expected = hashlib.sha1((gateway.WEB_DIR / rel).read_bytes()).hexdigest()[:10]
        assert v == expected, rel
    assert "auto" not in versions.values()


def test_version_changes_when_file_changes(tmp_path, monkeypatch):
    web = tmp_path / "web"
    (web / "js").mkdir(parents=True)
    (web / "index.html").write_text(
        '<script src="/static/js/a.js?v=auto"></script>'
        '<script src="/static/js/missing.js?v=auto"></script>'
        '<script src="/static/../secret.txt?v=auto"></script>', encoding="utf-8")
    (tmp_path / "secret.txt").write_text("x", encoding="utf-8")
    monkeypatch.setattr(gateway, "WEB_DIR", web)
    monkeypatch.setattr(gateway, "INDEX_HTML", web / "index.html")

    (web / "js" / "a.js").write_text("one", encoding="utf-8")
    first = gateway._versioned_index_html()
    assert gateway._versioned_index_html() == first          # 沒改：快取，指紋一樣
    (web / "js" / "a.js").write_text("three", encoding="utf-8")   # 大小也變，不靠時間戳精度
    second = gateway._versioned_index_html()

    assert _versions(first)["js/a.js"] != _versions(second)["js/a.js"]
    assert "/static/js/missing.js?v=auto" in second      # 找不到檔案就保留原樣
    assert "/static/../secret.txt?v=auto" in second      # 不讀 web/ 以外的檔案
