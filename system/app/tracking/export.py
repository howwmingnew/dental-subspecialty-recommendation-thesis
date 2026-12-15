# -*- coding: utf-8 -*-
"""互動全紀錄匯出：把 store.py 撈好的 session / event 資料轉成下載檔內容。

刻意與查詢職責分開（純函式，不碰資料庫、不驗權限）：
  - `/admin/api/sessions/export` 端點負責用 `require_admin` 把關、呼叫
    store.py 撈資料，再把結果交給這裡轉成檔案文字，本檔只管「資料 → 文字」。
  - 這樣管理端重播頁（admin.html）若要做「先下載存查再重播」的離線分析，
    JSON／CSV 兩種格式的組法可以獨立測試，不必啟動整個 FastAPI app。

CSV 選擇 UTF-8 with BOM（在字串最前面加 `﻿`）是因為 Excel 在 Windows
上開啟不帶 BOM 的 UTF-8 CSV 時，中文欄位會被誤判編碼而變亂碼；這是本專案
使用者（醫師／護理站）最常見的檢視方式，優先保證這條路徑不出包。
"""
from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone
from typing import Any

# CSV 欄位順序照規格 §7 固定：不隨資料內容變動，避免不同批次匯出檔案
# 欄位對不齊（使用者常會把多次匯出的 CSV 疊在一起用 Excel 篩選）。
_CSV_COLUMNS = (
    "session_id",
    "study_id",  # 研究編號（場次層級，每列重複帶出，Excel 篩選時才不必回頭對 session）
    "server_ts",
    "client_ts",
    "seq",
    "source",
    "actor",
    "event_type",
    "flow_stage",
    "question_id",
    "label",
    "duration_ms",
    "payload_json",
)


def _event_payload_json_text(event: dict[str, Any]) -> str:
    """取一筆事件的 payload，序列化成一欄 JSON 文字（CSV 匯出用）。

    store.get_session_events() 回傳的事件字典裡，`payload_json` 本來就是資料庫
    存的原始 JSON 字串——直接沿用最貼近原貌、也最省一次解析／重編碼。只有在
    呼叫端傳來的是已經解析過的 `payload` dict（沒有 `payload_json` 欄位，例如
    管理頁重播用的組裝結果）時，才退回自行序列化，讓匯出不因資料形狀不同而崩掉。
    """
    raw = event.get("payload_json")
    if isinstance(raw, str) and raw:
        return raw
    payload = event.get("payload")
    if payload is not None:
        try:
            return json.dumps(payload, ensure_ascii=False)
        except (TypeError, ValueError):
            return "{}"
    return "{}"


def _event_payload_dict(event: dict[str, Any]) -> Any:
    """取一筆事件的 payload 內容，盡量還原成 dict（JSON 匯出用）。

    JSON 檔案裡若把 payload 存成「JSON 字串的字串」（雙重編碼），使用其他工具
    讀取時要多解析一層，體驗很差；這裡優先用已解析好的 `payload`，缺席時才
    從 `payload_json` 原始字串解回 dict，解析失敗就地標記，絕不因單筆壞資料
    讓整份匯出中斷（比照 store.py get_session_events 的「不得丟例外」原則）。
    """
    payload = event.get("payload")
    if payload is not None:
        return payload
    raw = event.get("payload_json")
    if isinstance(raw, str) and raw:
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return {"_unparsed": raw}
    return {}


def export_json(
    sessions: list[dict], events_by_session: dict[str, list[dict]]
) -> str:
    """組成單一 JSON 檔內容：每個 session 彙總資料下巢狀掛著它的完整事件序列。

    設計成「一份檔案看完一個 session 的所有互動」，供離線分析或交給重播頁
    以外的工具讀取。不修改傳入的 dict（比照專案 immutable 慣例），輸出時另組
    新的 dict／list，避免呼叫端傳進來的資料被意外動到。
    """
    total_events = 0
    out_sessions: list[dict[str, Any]] = []
    for session in sessions:
        sid = session.get("session_id")
        events = events_by_session.get(sid, [])
        total_events += len(events)
        out_events = [
            {
                **{k: v for k, v in ev.items() if k != "payload_json"},
                "payload": _event_payload_dict(ev),
            }
            for ev in events
        ]
        out_sessions.append({**session, "events": out_events})

    doc = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "session_count": len(out_sessions),
        "event_count": total_events,
        "sessions": out_sessions,
    }
    return json.dumps(doc, ensure_ascii=False, indent=2)


def _csv_safe(value: Any) -> str:
    """防止儲存格內容被 Excel／LibreOffice 當成公式執行（CSV formula injection）。

    這不是「跳脫特殊字元」——CSV 格式本身沒有針對這些字元的跳脫規則，問題出在
    下游試算表軟體會主動解讀「儲存格開頭字元」：若開頭是 `=`、`+`、`-`、`@`，
    Excel／LibreOffice 打開 CSV 時會把整格內容當公式運算（可延伸到 DDE，觸發
    外部指令執行）；Tab、CR 開頭則可能撐開儲存格邊界，讓內容溢出到其他欄位。
    這幾個欄位（label、question_id、payload_json…）直接承載病人自由輸入的主訴
    文字（見 events.py::log_triage_request，使用者打字或語音轉錄的內容前 60 字
    放進 label、全文放進 payload），病人只要打出以 `=` 開頭的字串，醫師／護理站
    用 Excel 開啟本檔頭段註解所述的匯出檔就會觸發——攻擊路徑成立，必須全欄位擋。
    修法比照 Excel/LibreOffice 通用慣例：在開頭前置一個單引號 `'`，讓儲存格被
    強制當純文字顯示，不影響其餘字元內容。
    """
    text = str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def export_csv(events: list[dict], study_ids: dict[str, str] | None = None) -> str:
    """扁平化事件列表成 CSV 文字（UTF-8 with BOM）。

    每列一筆事件、欄位順序固定（見 `_CSV_COLUMNS`）；payload 整包塞進最後一欄
    的 JSON 字串，讓匯出保留「一列一事件」的可讀性，需要細看內容的人再自行
    把該欄貼到別處攤開，不在 CSV 裡展開巢狀結構（CSV 本身不適合表達巢狀資料）。

    study_ids：{session_id: 研究編號}，由呼叫端從場次彙總（最後一次輸入為準）組好傳入；
    沒有編號的場次該欄留空。
    """
    study_ids = study_ids or {}
    buf = io.StringIO()
    # lineterminator 用 \r\n：Excel on Windows 對 CSV 換行的原生預期，
    # 避免只用 \n 時某些舊版 Excel 把整份資料當成一欄。
    writer = csv.writer(buf, quoting=csv.QUOTE_MINIMAL, lineterminator="\r\n")
    # 欄名固定為英文代號、不含使用者輸入，理論上不會觸發公式注入，但仍套用
    # _csv_safe 是為了讓「每一格輸出前都過同一道防護」這件事沒有例外可鑽。
    writer.writerow(_csv_safe(col) for col in _CSV_COLUMNS)
    for ev in events:
        duration_ms = ev.get("duration_ms")
        sid = ev.get("session_id", "") or ""
        row = [
            sid,
            study_ids.get(sid) or "",
            ev.get("server_ts", "") or "",
            ev.get("client_ts") or "",
            ev.get("seq", 0),
            ev.get("source", "") or "",
            ev.get("actor", "") or "",
            ev.get("event_type", "") or "",
            ev.get("flow_stage") or "",
            ev.get("question_id") or "",
            ev.get("label") or "",
            duration_ms if duration_ms is not None else "",
            _event_payload_json_text(ev),
        ]
        # 所有儲存格一律經過 _csv_safe，不只挑「明顯是病人輸入」的欄位——
        # payload_json 裡可能巢狀藏著使用者文字、event_type 未來也可能擴充
        # 成含使用者可控字串，全欄位套用才不會隨欄位增修而漏防護。
        writer.writerow(_csv_safe(v) for v in row)
    # 開頭加 BOM（U+FEFF）：字串本身編碼成 utf-8 bytes 時會自動變成
    # EF BB BF，讓 Excel 正確辨識為 UTF-8 而非以系統內碼誤判。
    return "﻿" + buf.getvalue()
