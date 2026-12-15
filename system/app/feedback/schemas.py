# -*- coding: utf-8 -*-
"""使用者回饋 API 的請求資料模型與驗證規則。

⚠️ 契約已與前端約定，欄位名稱與巢狀結構「不可」更動
   （見 gateway.py 內 POST /api/feedback 的說明註解）。

驗證原則（能救則救，不要整筆丟資料）：
  - rating 必須是 1–5 或 null，超界才視為結構錯誤（422）。
  - rating 與 message 至少需擇一有值，兩者皆空才 422。
  - message／screen_text 超長「截斷保留」，不因過長拒絕整筆。
  - flow_stage 不在白名單時記為 "unknown" 照存，不丟資料。
  - screenshot_b64 有問題（非法前綴/超長/解碼失敗）→ 該欄位設 None，整筆照收。
"""
from __future__ import annotations

import base64
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator

# 前端目前會用到的畫面階段；未來新增畫面若忘了更新此白名單，
# 也只會落成 "unknown"，不會遺失整筆回饋。
KNOWN_FLOW_STAGES = {
    "home",
    "triage_result",
    "intake",
    "intake_review",
    "report",
    "done",
    "error",
}

MESSAGE_MAX_LEN = 4000
SCREEN_TEXT_MAX_LEN = 8000

# 截圖 data URL：只允許這兩種前綴（白名單防 javascript:/data:text/html 注入），
# 對應儲存用的 MIME type。總長上限 200 萬字元（base64 後約 1.5MB 原圖）。
# 與前端 feedback-widget.js 的 SCREENSHOT_MAX_DATAURL_LEN 為一組契約，需同步。
SCREENSHOT_ALLOWED_PREFIXES = {
    "data:image/jpeg;base64,": "image/jpeg",
    "data:image/png;base64,": "image/png",
}
SCREENSHOT_MAX_LEN = 2_000_000


def decode_screenshot(data_url: Optional[str]) -> Optional[tuple[bytes, str]]:
    """把截圖 data URL 解成 (原始 bytes, mime)；不合規則回 None（丟棄該欄位）。

    schema 驗證與 store 寫入共用本函式，確保「哪些截圖算有效」只有一份定義。
    """
    if not data_url or len(data_url) > SCREENSHOT_MAX_LEN:
        return None
    for prefix, mime in SCREENSHOT_ALLOWED_PREFIXES.items():
        if data_url.startswith(prefix):
            try:
                raw = base64.b64decode(data_url[len(prefix):], validate=True)
            except ValueError:  # binascii.Error 為 ValueError 子類
                return None
            return (raw, mime) if raw else None
    return None


class FeedbackProgress(BaseModel):
    answered: int = 0
    total: int = 0


class FeedbackContext(BaseModel):
    flow_stage: str = "unknown"
    screen_title: str = ""
    screen_text: str = ""
    question_id: Optional[str] = None
    progress: Optional[FeedbackProgress] = None
    stage_history: list[str] = Field(default_factory=list)

    @field_validator("flow_stage")
    @classmethod
    def _fallback_unknown_stage(cls, v: str) -> str:
        v = (v or "").strip()
        return v if v in KNOWN_FLOW_STAGES else "unknown"

    @field_validator("screen_text")
    @classmethod
    def _truncate_screen_text(cls, v: str) -> str:
        return (v or "")[:SCREEN_TEXT_MAX_LEN]


class FeedbackViewport(BaseModel):
    w: int = 0
    h: int = 0


class FeedbackClient(BaseModel):
    session_id: str
    client_ts: Optional[str] = None
    viewport: Optional[FeedbackViewport] = None
    user_agent: str = ""
    lang: str = ""


class FeedbackIn(BaseModel):
    rating: Optional[int] = None
    message: str = ""
    context: FeedbackContext
    client: FeedbackClient
    # 當下頁面截圖（前端 canvas 產生的 data URL），選填；驗證失敗設 None 不擋整筆
    screenshot_b64: Optional[str] = None

    @field_validator("screenshot_b64")
    @classmethod
    def _drop_invalid_screenshot(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return v if decode_screenshot(v) is not None else None

    @field_validator("rating")
    @classmethod
    def _rating_range(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and not (1 <= v <= 5):
            raise ValueError("rating 必須介於 1 到 5 之間，或為 null。")
        return v

    @field_validator("message")
    @classmethod
    def _truncate_message(cls, v: str) -> str:
        return (v or "")[:MESSAGE_MAX_LEN]

    @model_validator(mode="after")
    def _require_rating_or_message(self) -> "FeedbackIn":
        if self.rating is None and not (self.message or "").strip():
            raise ValueError("rating 與 message 至少需擇一提供。")
        return self


class FeedbackDeleteIn(BaseModel):
    """管理端刪除請求：非空 int id 陣列，單次上限 500 筆。"""
    ids: list[int] = Field(min_length=1, max_length=500)
