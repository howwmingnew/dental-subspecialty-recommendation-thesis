# -*- coding: utf-8 -*-
"""互動全紀錄（tracking）前端上報 API 的請求資料模型與驗證規則。

⚠️ 刻意不 import `feedback.schemas`：tracking 是獨立模組（見規格 §0 鐵則 2），
   即使欄位長得像也各自定義一份，避免兩個功能未來互相牽動、耦合。

驗證原則與 feedback/schemas.py 同一套精神（能救則救，不整批丟資料）：
  - event_type 格式不合直接 422（這是埋點呼叫端的程式錯誤，不是使用者輸入，
    應該讓開發時期就炸出來，而非默默吃掉）。
  - flow_stage 不在白名單時退回 "unknown"，不丟資料。
  - label／payload 超長「截斷保留」，不因過長拒絕整筆事件。
"""
from __future__ import annotations

import json
from typing import Optional

from pydantic import BaseModel, Field, field_validator

# 前端目前會用到的畫面階段；沿用 feedback 的白名單（見規格 §3：兩邊需一致）。
# 未來新增畫面若忘了更新，也只會落成 "unknown"，不會遺失整筆事件。
KNOWN_FLOW_STAGES = {
    "home",
    "triage_result",
    "intake",
    "intake_review",
    "report",
    "done",
    "error",
}

SESSION_ID_MAX_LEN = 100
# event_type 命名規則：小寫字母開頭、其後接小寫字母/數字/底線，最長 40 字。
# 用 regex 而非白名單列舉，是因為 client 與 server 兩邊常數表會持續擴充，
# 這裡只把關「格式」，實際語意由 events.py 的常數表與後端邏輯負責。
EVENT_TYPE_RE = r"^[a-z][a-z0-9_]{0,39}$"
LABEL_MAX_LEN = 200
PAYLOAD_MAX_LEN = 8000  # payload JSON 序列化後的字元數上限
MAX_EVENTS_PER_BATCH = 50
# 修復 4：question_id／client_ts 原本沒有任何長度上限（其他欄位都有），
# 是匿名端點灌爆資料庫的放大因子——一筆事件塞進超長字串就能放大整批的體積。
# 比照 label 的做法，截斷不報錯（這是次要欄位，沒必要因為過長拒收整筆事件）。
QUESTION_ID_MAX_LEN = 100
CLIENT_TS_MAX_LEN = 64


class TrackViewport(BaseModel):
    w: int = 0
    h: int = 0


class TrackClient(BaseModel):
    """一個批次共用的裝置／session 資訊。"""

    session_id: str
    user_agent: str = ""
    lang: str = ""
    viewport: Optional[TrackViewport] = None

    @field_validator("session_id")
    @classmethod
    def _require_nonempty_session_id(cls, v: str) -> str:
        # session_id 是整個 tracking 系統的主鍵，空字串等於無法歸戶，
        # 寧可讓前端呼叫端在開發期就看到 422，也不要默默存一筆孤兒事件。
        v = (v or "").strip()
        if not v:
            raise ValueError("session_id 不可為空。")
        return v[:SESSION_ID_MAX_LEN]

    @field_validator("user_agent")
    @classmethod
    def _truncate_user_agent(cls, v: str) -> str:
        return (v or "")[:500]

    @field_validator("lang")
    @classmethod
    def _truncate_lang(cls, v: str) -> str:
        return (v or "")[:50]


class TrackEventIn(BaseModel):
    """單筆前端事件。"""

    event_type: str
    client_ts: Optional[str] = None
    seq: int = 0
    actor: str = "user"
    flow_stage: str = "unknown"
    question_id: Optional[str] = None
    label: str = ""
    duration_ms: Optional[int] = None
    payload: dict = Field(default_factory=dict)

    @field_validator("event_type")
    @classmethod
    def _validate_event_type(cls, v: str) -> str:
        import re

        if not re.match(EVENT_TYPE_RE, v or ""):
            raise ValueError(
                f"event_type 格式不合法：{v!r}（需符合 {EVENT_TYPE_RE}）"
            )
        return v

    @field_validator("client_ts")
    @classmethod
    def _truncate_client_ts(cls, v: Optional[str]) -> Optional[str]:
        # 修復 4：截斷而非拒收，理由同 label——這是次要欄位，不值得讓整筆
        # 埋點事件因過長被 422 打掉。None 原樣放行（前端可能沒帶本地時間）。
        return v[:CLIENT_TS_MAX_LEN] if v else v

    @field_validator("question_id")
    @classmethod
    def _truncate_question_id(cls, v: Optional[str]) -> Optional[str]:
        return v[:QUESTION_ID_MAX_LEN] if v else v

    @field_validator("actor")
    @classmethod
    def _fallback_user_actor(cls, v: str) -> str:
        # 只接受 'user' / 'system'，其他值一律落成 'user'（比照 flow_stage
        # 的「能救則救」原則，不因這種次要欄位拒絕整筆事件）。
        return v if v in ("user", "system") else "user"

    @field_validator("flow_stage")
    @classmethod
    def _fallback_unknown_stage(cls, v: str) -> str:
        v = (v or "").strip()
        return v if v in KNOWN_FLOW_STAGES else "unknown"

    @field_validator("label")
    @classmethod
    def _truncate_label(cls, v: str) -> str:
        return (v or "")[:LABEL_MAX_LEN]

    @field_validator("duration_ms")
    @classmethod
    def _drop_negative_duration(cls, v: Optional[int]) -> Optional[int]:
        # 負數多半是前端計算時間差時的邏輯錯誤（例如時鐘回撥），
        # 存負數對重播頁沒有意義，落成 None 比丟 422 更不容易誤傷整筆事件。
        return None if (v is not None and v < 0) else v

    @field_validator("payload")
    @classmethod
    def _truncate_payload(cls, v: dict) -> dict:
        # payload 內容完全由前端決定（可能夾帶使用者長篇輸入），無法預先限制
        # 結構，只能在序列化後量長度；超長就換成截斷版本，保留前 2000 字供
        # 重播頁初步判讀，而非整筆事件因為一個過大欄位被拒收。
        try:
            serialized = json.dumps(v, ensure_ascii=False)
        except (TypeError, ValueError):
            # 理論上 Pydantic 已保證 v 是可序列化的 dict，這裡是防禦性後備。
            return {}
        if len(serialized) <= PAYLOAD_MAX_LEN:
            return v
        return {
            "_truncated": True,
            "_original_len": len(serialized),
            "_preview": serialized[:2000],
        }


class TrackBatchIn(BaseModel):
    """`POST /api/track` 的請求 body：一個批次含一份裝置資訊＋多筆事件。"""

    client: TrackClient
    events: list[TrackEventIn] = Field(
        min_length=1, max_length=MAX_EVENTS_PER_BATCH
    )
