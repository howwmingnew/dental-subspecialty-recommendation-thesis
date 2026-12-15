# -*- coding: utf-8 -*-
"""假的 TAIDE 服務（:8001 的替身），給病人端自動測試用，不需要顯示卡。

- /triage：永遠回「牙周病科／家庭牙科」。
- /asr：錄音中的即時字幕（partial=1）回 FAKE_PARTIAL，錄完的正式辨識回 FAKE_FINAL。
- 沒有 /v1/chat/completions：病歷的 AI 段落拿不到 LLM，會照設計降級成
  「未經 AI 整理」的程式組句（病人答了什麼就寫什麼），測試正好能檢查答案有沒有進病歷。
"""
from fastapi import FastAPI, File, Form, UploadFile

FAKE_LABEL = "牙周病科"
FAKE_LABEL2 = "家庭牙科"
FAKE_PARTIAL = "左下面"
FAKE_FINAL = "左下面的牙齒會痛"

app = FastAPI()


@app.post("/asr")
def asr(file: UploadFile = File(...), lang: str = Form("zh"), partial: bool = Form(False)):
    return {"text": FAKE_PARTIAL if partial else FAKE_FINAL}


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/triage")
def triage(body: dict):
    return {"label": FAKE_LABEL, "label2": FAKE_LABEL2, "is_other": False}
