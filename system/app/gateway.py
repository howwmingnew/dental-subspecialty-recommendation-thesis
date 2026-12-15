# -*- coding: utf-8 -*-
"""Gateway：串接 ASR+TAIDE 服務，並托管錄音前端。

流程：瀏覽器錄音(webm/ogg…) -> [ffmpeg 轉 16k mono wav] -> [ASR+TAIDE /pipeline]
      -> 科別 -> 組回覆句 -> 語音回覆（預錄音檔，見 reply_audio.py；2026-11-29 起不用 TTS）

端點：
  GET  /                錄音前端網頁（web/index.html）
  GET  /static/...      前端靜態資產（web/ 目錄）
  GET  /health
  POST /voice_triage (multipart 欄位 file，任意瀏覽器音訊) -> audio/wav（語音回覆）
       回傳 header 帶 X-Transcript / X-Label / X-Reply（URL-encoded UTF-8）方便前端顯示
  POST /voice_triage_json (multipart file) -> {"text","label","is_other","reply"}（不帶語音，debug 用）

啟動（可在任一有網路連到 ASR+TAIDE 服務的地方，不需 GPU）：
  uvicorn gateway:app --host 0.0.0.0 --port 8000
"""
import datetime
import hashlib
import re
import json
import os
import sys
import urllib.parse
from pathlib import Path

import httpx
from fastapi import APIRouter, FastAPI, UploadFile, File, Form, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    Response, FileResponse, HTMLResponse, JSONResponse, StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import asr_fixes
import config
import reply_audio
from prompts import REJECT_MSG
from audio_utils import to_wav16k_mono, AudioConversionError
from pydantic import BaseModel
from intake.question_flow import next_question, expand_questions
from intake import serials as intake_serials
from records import store as records_store
from intake.generator import PI_FAIL_MESSAGES
from intake.record import assemble_record
from intake.rules import detect_urgency
from feedback.schemas import FeedbackIn, FeedbackDeleteIn
from feedback import store as feedback_store
from feedback import ratelimit as feedback_ratelimit
from feedback.auth import require_admin, require_doctor

# 互動全紀錄（tracking）：獨立側通道模組，見 app/tracking/。
# 埋點呼叫一律走 tracking_events.safe_log 系列（該系列自己吞例外，見鐵則 0.1：
# 記錄失敗絕不能拖累分診/問診/病歷這些臨床主流程），個別 log_* 呼叫因此不必再包 try/except。
#
# ⚠️ 但這道保護只涵蓋「呼叫期間」的例外——import 這個動作本身若失敗（缺套件、
# 語法錯、循環 import…），safe_log 根本還沒機會執行。gateway.py 是整個服務的
# 入口，裸 import 一旦在這裡炸開，會讓 uvicorn 連 app 物件都建不出來，等於
# /text_triage_stream、/intake/next、/intake/record 等「全部臨床端點」陪葬。
# 記錄功能死掉不該讓問診系統死掉——這正是鐵則 0.1 的精神，只是套用到 import-time
# 而非 call-time。比照 intake/generator.py 對同一模組的 try-import 做法：失敗時
# 退化成 no-op stub（查詢回空/None、寫入回 0、log_* 全部靜默），並在 stderr 印
# 明確警告讓維運看得到，但絕不擋住服務啟動。
try:
    from tracking import store as tracking_store
    from tracking import events as tracking_events
    from tracking.schemas import TrackBatchIn
    from tracking import ratelimit as tracking_ratelimit
    from tracking.export import export_json, export_csv
    _TRACKING_AVAILABLE = True
except Exception as _tracking_import_error:  # noqa: BLE001  # 側通道模組，缺了也要能開機
    print(
        f"[tracking] 模組載入失敗，互動全紀錄功能已停用（no-op stub），"
        f"不影響分診/問診/病歷等臨床主流程：error={_tracking_import_error!r}",
        file=sys.stderr,
    )

    class _TrackingStoreStub:
        """tracking.store 的替身：查詢一律回空／None，寫入一律回 0，絕不拋例外。"""

        @staticmethod
        def is_enabled() -> bool:
            return False

        @staticmethod
        def latest_answers_snapshot(session_id: str) -> dict:
            return {}

        @staticmethod
        def insert_client_batch(batch) -> int:
            return 0

        @staticmethod
        def list_sessions(*args, **kwargs) -> list:
            return []

        @staticmethod
        def get_session_events(*args, **kwargs) -> list:
            return []

        @staticmethod
        def get_session_summary(*args, **kwargs):
            return None

        @staticmethod
        def delete_sessions(*args, **kwargs) -> int:
            return 0

    class _TrackingEventsStub:
        """tracking.events 的替身：任何 log_* 呼叫都吃掉參數、直接回 None。"""

        def __getattr__(self, _name):
            def _noop(*args, **kwargs) -> None:
                return None
            return _noop

    class _TrackingRatelimitStub:
        # 供 gateway 端沿用同名常數呼叫，避免另外分支判斷 stub/正常模式。
        RATE_LIMIT_MAX_REQUESTS = 60

        @staticmethod
        def allow(*args, **kwargs) -> bool:
            return True

        @staticmethod
        def reset() -> None:
            return None

    def export_json(*args, **kwargs) -> str:  # noqa: D401 - stub
        return "[]"

    def export_csv(*args, **kwargs) -> str:  # noqa: D401 - stub
        return ""

    tracking_store = _TrackingStoreStub()
    tracking_events = _TrackingEventsStub()
    tracking_ratelimit = _TrackingRatelimitStub()
    TrackBatchIn = None  # /api/track 用這個判斷「tracking 不可用」，見該端點內說明
    _TRACKING_AVAILABLE = False

# 前端目錄：相對於本檔所在目錄的 web/ 子目錄
WEB_DIR = Path(__file__).parent / "web"
INDEX_HTML = WEB_DIR / "index.html"
# 使用者回饋管理頁（單檔，見 feedback/admin.html）
FEEDBACK_ADMIN_HTML = Path(__file__).parent / "feedback" / "admin.html"
# 互動全紀錄重播頁（單檔，見 tracking/admin.html）
TRACKING_DIR = Path(__file__).parent / "tracking"
TRACKING_ADMIN_HTML = TRACKING_DIR / "admin.html"
RECORDS_ADMIN_HTML = Path(__file__).parent / "records" / "admin.html"

app = FastAPI(title="Dental Voice-Triage Gateway")

# 寬鬆 CORS：同源 demo 其實不需要，但開著以利日後前後端分離部署。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    # 讓前端 JS 讀得到自訂 header（否則跨來源時瀏覽器會擋掉）
    expose_headers=["X-Transcript", "X-Label", "X-Reply", "X-Record-Rev", "X-Record-Serial"],
)

# 靜態資產掛載：容忍 web/ 尚未存在（前端 agent 之後才補），啟動不可因此失敗。
if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

_client = httpx.Client(timeout=120.0)


def _session_id(request: Request) -> str:
    """從 X-Session-Id header 取 session id（trim、上限 100 字）。缺少回空字串。

    session_id 一律走 header（見規格鐵則 0.3：不得更動既有 API 的 request/response
    body 結構），故用獨立 helper 統一從 request 取值，避免每個端點各寫一次。
    """
    sid = request.headers.get("X-Session-Id", "") or ""
    return sid.strip()[:100]


def _compose_reply(label: str, is_other: bool, label2: str = None) -> str:
    if is_other:
        return config.REJECT_DISPLAY_TEXT
    if label == "一般行政/櫃檯事務":
        return "您好，您的問題屬於櫃檯行政事務，請洽掛號櫃檯，或告訴我您需要的服務，我可以幫您轉接。"
    if label2 and label2 != "一般行政/櫃檯事務":
        return (f"您好，依您的描述，建議優先考慮「{label}」，也有可能是「{label2}」，"
                f"實際科別請由醫師為您確認。")
    return f"您好，根據您的描述，建議您掛號到「{label}」。需要我為您安排預約嗎？"


def _reply_audio_b64(tri: dict, lang: str) -> str:
    """串流 done 事件的語音回覆（預錄音檔）。沒開語音回覆（TTS_ENABLED）就不送：前端也不會播，每次省約 300 KB。"""
    if not TTS_ENABLED:
        return ""
    return reply_audio.reply_audio_b64(tri["label"], tri["is_other"], lang)


_BLIND_STRIP_KEYS = ("label", "label2", "is_other", "reply")


def _browser_triage_fields(**fields) -> dict:
    """送給瀏覽器的分科欄位（label/label2/is_other/reply，串流另有 audio_b64：預錄音檔會念出科別）。

    研究盲測模式（TRIAGE_BLIND）下一律不給：科別建議只留在研究端（tracking DB），
    不能只靠前端藏 DOM，所以在後端出口就拿掉。分科本身照算、照記錄。"""
    if config.triage_blind():
        return {}
    return fields


def _blind_strip(res: dict) -> dict:
    """盲測模式下，從要回給瀏覽器的 dict 拿掉科別相關欄位（回新 dict，不改原物件）。"""
    if not config.triage_blind():
        return res
    return {k: v for k, v in res.items() if k not in _BLIND_STRIP_KEYS}


# 語音辨識沒聽到人聲（:8001 先用 VAD 擋掉，見 voice_activity）時給病人的話，跟網頁 voice.js 同一句
NO_SPEECH_MSG = "沒有聽清楚，請再說一次，或改用打字。"


def _run_pipeline(wav_bytes: bytes, lang: str = "zh") -> dict:
    r = _client.post(
        f"{config.ASR_TAIDE_URL}/pipeline",
        files={"file": ("input.wav", wav_bytes, "audio/wav")},
        data={"lang": lang},
    )
    r.raise_for_status()
    res = r.json()
    if not res.get("text"):   # 沒聽到人聲：:8001 不分科、沒有 label
        raise HTTPException(status_code=422, detail=NO_SPEECH_MSG)
    res["reply"] = _compose_reply(res["label"], res["is_other"], res.get("label2"))
    return res


async def _read_and_convert(file: UploadFile) -> bytes:
    """讀上傳音訊並轉成 16k mono wav。轉檔失敗回 400（含清楚訊息）。"""
    raw = await file.read()
    try:
        # ffmpeg 子行程是同步阻塞的，丟 threadpool，不然轉檔期間其他平板的請求全部卡住。
        return await run_in_threadpool(to_wav16k_mono, raw)
    except AudioConversionError as e:
        raise HTTPException(status_code=400, detail=f"音訊轉檔失敗：{e}") from e


_STATIC_REF = re.compile(r'(/static/([\w./-]+))\?v=[\w.-]*')
# 檔案指紋快取：(修改時間, 大小) 沒變就不重讀重算（首頁是最常被打的路徑）
_static_hash_cache: dict[Path, tuple[tuple[int, int], str]] = {}


def _static_hash(path: Path) -> str:
    st = path.stat()
    key = (st.st_mtime_ns, st.st_size)
    cached = _static_hash_cache.get(path)
    if cached and cached[0] == key:
        return cached[1]
    digest = hashlib.sha1(path.read_bytes()).hexdigest()[:10]
    _static_hash_cache[path] = (key, digest)
    return digest


def _versioned_index_html() -> str:
    """index.html 裡每個 /static/...?v= 換成「那個檔案內容的指紋」。

    以前版本號是手改的，常忘記改（11/26 發現還停在 11/16），瀏覽器就一直用舊的 JS/CSS。
    改成送出時自動算：檔案內容一變、網址就變，不用記得改。找不到檔案就保留原樣。
    """
    def stamp(m: re.Match) -> str:
        path = (WEB_DIR / m.group(2)).resolve()
        if not path.is_relative_to(WEB_DIR.resolve()):
            return m.group(0)
        try:
            return f"{m.group(1)}?v={_static_hash(path)}"
        except OSError as exc:  # 檔案不存在、更新程式時正在換檔、被防毒鎖住：版本號只是加分，不能擋首頁
            print(f"[index] 讀不到 {m.group(2)}，版本號保留原樣：{exc!r}", file=sys.stderr)
            return m.group(0)
    return _STATIC_REF.sub(stamp, INDEX_HTML.read_text(encoding="utf-8"))


@app.get("/")
def index():
    """錄音前端網頁。web/index.html 尚未建立時回友善 404。
    no-cache：HTML 每次 revalidate；靜態資產的 ?v= 由 _versioned_index_html 依內容自動算。"""
    if INDEX_HTML.is_file():
        return HTMLResponse(_versioned_index_html(), headers={"Cache-Control": "no-cache"})
    return JSONResponse(
        status_code=404,
        content={
            "ok": False,
            "error": "前端尚未部署：找不到 web/index.html。"
            "請放置前端檔案於 gateway.py 同層的 web/ 目錄。",
        },
    )


# 病人端首頁每 2 秒問一次（還沒就緒時），:8001 卡住也要很快回，不能用 _client 的 120 秒
_HEALTH_TIMEOUT_S = 3.0
_LOAD_PHASES = ("idle", "loading", "ready", "failed")
_STEP_STATES = ("done", "running", "pending")


def _public_loading(raw) -> dict | None:
    """:8001 /health 的 loading 欄位，整理成給瀏覽器看的（首頁「系統準備中」用）。

    只留步驟名稱與狀態；錯誤全文（可能含電腦上的路徑）不給，只說失敗了，細節看 :8001 視窗。
    舊版 :8001（或測試用的假服務）沒有這個欄位 → None。"""
    if not isinstance(raw, dict) or raw.get("phase") not in _LOAD_PHASES:
        return None
    steps = [
        {"label": str(s.get("label", ""))[:40], "state": s.get("state")}
        for s in raw.get("steps") or []
        if isinstance(s, dict) and s.get("state") in _STEP_STATES
    ]
    elapsed = raw.get("elapsed_s")
    return {"phase": raw["phase"], "steps": steps,
            "elapsed_s": elapsed if isinstance(elapsed, int) and elapsed >= 0 else 0}


@app.get("/health")
def health():
    """ok＝分科服務（:8001）可以用了。病人端首頁照這個顯示「系統準備中」、擋住送出描述。
    phase：unreachable＝:8001 還沒開始收連線（剛啟動、或沒開）；busy＝有在收連線但逾時沒回
    （載 TAIDE 權重時常見，2026-12-07 實測），其餘見 asr_taide_service。
    不回例外原文：每個首頁都在問，經 tunnel 會把內部網址、作業系統錯誤字串給外面看。"""
    try:
        data = _client.get(f"{config.ASR_TAIDE_URL}/health", timeout=_HEALTH_TIMEOUT_S).json()
    except (httpx.ReadTimeout, httpx.WriteTimeout):   # 連上了才會有的逾時；連線本身逾時算 unreachable
        return {"ok": False, "loading": {"phase": "busy", "steps": [], "elapsed_s": 0}}
    except Exception:  # noqa: BLE001  # 連不上（含連線逾時）、回的不是 JSON：都當作還沒好
        return {"ok": False, "loading": {"phase": "unreachable", "steps": [], "elapsed_s": 0}}
    a = data.get("ok") if isinstance(data, dict) else None
    loading = _public_loading(data.get("loading")) if isinstance(data, dict) else None
    return {"ok": a is True, "asr_taide": a, "loading": loading}


def _track_voice_pipeline(sid: str, res: dict, lang: str) -> None:
    """/voice_triage 系列（單次呼叫拿到 ASR+分科合併結果）共用的埋點：
    asr_result → triage_request → triage_result 三筆，依規格 §5/§2 對應此三端點。"""
    text = res.get("text", "")
    tracking_events.log_asr_result(sid, text, lang, "pipeline")
    tracking_events.log_triage_request(sid, text, "voice", normalized=text)
    tracking_events.log_triage_result(
        sid, res.get("label", ""), res.get("label2"),
        res.get("is_other", False), res.get("reply", ""), text,
    )


@app.post("/voice_triage_json")
async def voice_triage_json(request: Request, file: UploadFile = File(...), lang: str = Form("zh")):
    wav = await _read_and_convert(file)
    # _run_pipeline 用同步 httpx 等 GPU 服務（可能排在別人的病歷生成後面好幾秒），
    # 在 async def 裡直接呼叫會卡住整個 event loop → 其他平板一起卡（2026-11-11 實測 7–17 秒）。
    res = await run_in_threadpool(_run_pipeline, wav, lang)
    # _track_voice_pipeline() 內部同步寫 SQLite（見 tracking/store.py），這裡是
    # async def 端點的函式體內直接呼叫，同步 I/O 會卡住整個 event loop、連帶讓
    # 其他使用者當下的請求一起卡住 → 丟去 threadpool 執行，不擋 event loop。
    await run_in_threadpool(_track_voice_pipeline, _session_id(request), res, lang)
    return _blind_strip(res)


@app.post("/voice_triage")
async def voice_triage(
    request: Request,
    file: UploadFile = File(...),
    lang: str = Form("zh"),
):
    if config.triage_blind():
        # 這支會把科別放進回應 header 與語音；盲測模式不能給病人，直接拒絕（前端沒在用它）。
        raise HTTPException(status_code=403, detail="研究盲測模式下停用此端點。")
    wav = await _read_and_convert(file)
    # 同 voice_triage_json：同步呼叫下游與同步埋點都丟 threadpool，不擋 event loop。
    res = await run_in_threadpool(_run_pipeline, wav, lang)
    await run_in_threadpool(_track_voice_pipeline, _session_id(request), res, lang)
    audio = reply_audio.reply_audio_bytes(res["label"], res["is_other"], lang)
    if not audio:  # 這支的回應就是聲音本身，沒有檔就明說，不回空的 wav
        raise HTTPException(status_code=500, detail="找不到語音回覆音檔（app/web/audio/reply/）。")
    headers = {
        "X-Transcript": urllib.parse.quote(res.get("text", "")),
        "X-Label": urllib.parse.quote(res.get("label", "")),
        "X-Label2": urllib.parse.quote(res.get("label2") or ""),
        "X-Reply": urllib.parse.quote(res.get("reply", "")),
    }
    return Response(content=audio, media_type="audio/wav", headers=headers)


@app.post("/voice_triage_stream")
async def voice_triage_stream(
    request: Request,
    file: UploadFile = File(...),
    lang: str = Form("zh"),
):
    """串流版：分階段把進度（stage/pct/msg）以 ndjson 即時推給前端，
    最後一筆 stage=done 夾帶結果與 base64 語音。供前端顯示進度條。"""
    raw = await file.read()
    # ⚠️ session id 必須在 gen() 外先取出：gen() 是 generator，實際執行時
    # 原始 request 可能已經結束，屆時 request.headers 不保證還能用。
    sid = _session_id(request)

    def _ev(**kw) -> str:
        return json.dumps(kw, ensure_ascii=False) + "\n"

    def gen():
        try:
            yield _ev(stage="convert", pct=8, ceil=22, msg="處理音訊…")
            wav = to_wav16k_mono(raw)

            yield _ev(stage="asr", pct=25, ceil=55, msg="辨識語音…")
            r = _client.post(
                f"{config.ASR_TAIDE_URL}/asr",
                files={"file": ("input.wav", wav, "audio/wav")},
                data={"lang": lang},
            )
            r.raise_for_status()
            text = r.json().get("text", "")
            # 語音輸入的「主訴」要等 ASR 完成才知道文字內容，故 asr_result 與
            # triage_request 一起記在這裡（對照文字輸入版在進入端點時就記）。
            tracking_events.log_asr_result(sid, text, lang, "asr")
            if not text:   # 沒聽到人聲：不拿空主訴去分科
                yield _ev(stage="error", msg=NO_SPEECH_MSG)
                return
            tracking_events.log_triage_request(sid, text, "voice", normalized=text)

            yield _ev(stage="triage", pct=58, ceil=75, msg="判斷科別…", transcript=text)
            r2 = _client.post(f"{config.ASR_TAIDE_URL}/triage", json={"text": text})
            r2.raise_for_status()
            tri = r2.json()
            reply = _compose_reply(tri["label"], tri["is_other"])

            shown = _browser_triage_fields(
                label=tri["label"], label2=tri.get("label2"),
                is_other=tri["is_other"], reply=reply, audio_b64=_reply_audio_b64(tri, lang))
            yield _ev(stage="done", pct=100, transcript=text, **shown)
            tracking_events.log_triage_result(
                sid, tri["label"], tri.get("label2"), tri["is_other"], reply, text,
            )
        except AudioConversionError as e:
            tracking_events.log_server_error(sid, "/voice_triage_stream", str(e), type(e).__name__)
            yield _ev(stage="error", msg=f"音訊轉檔失敗：{e}")
        except httpx.HTTPError as e:
            tracking_events.log_server_error(sid, "/voice_triage_stream", str(e), type(e).__name__)
            yield _ev(stage="error", msg=f"服務呼叫失敗：{e}")
        except Exception as e:  # noqa: BLE001
            tracking_events.log_server_error(sid, "/voice_triage_stream", str(e), type(e).__name__)
            yield _ev(stage="error", msg=f"處理失敗：{e}")

    return StreamingResponse(
        gen(),
        media_type="application/x-ndjson",
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )


@app.post("/text_triage_stream")
async def text_triage_stream(
    request: Request,
    text: str = Form(...),
    lang: str = Form("zh"),
):
    """打字輸入流程：**跳過 ASR 與 ffmpeg**，直接分科。串流進度同語音版。
    lang＝首頁選的辨識語言，只用來挑語音回覆是國語還是台語。"""
    text = (text or "").strip()
    # ⚠️ session id 必須在 gen() 外先取出（同 voice_triage_stream 的理由）。
    sid = _session_id(request)
    # 文字輸入的主訴在進入端點當下就已知，故 triage_request 於此立即記錄
    # （對照語音輸入版要等 ASR 完成才知道文字，記錄點在 gen() 內）。
    # ⚠️ 這裡是在 async def 端點本體（不是 gen() 內）直接呼叫同步埋點：
    # gen() 是 sync generator，StreamingResponse 本來就會丟 threadpool 執行，
    # 但這一行在 gen() 之外，屬於 event loop 上直接跑的同步 SQLite 寫入，
    # 必須自己包 run_in_threadpool，否則會卡住 event loop（其他人的請求一起卡）。
    await run_in_threadpool(
        tracking_events.log_triage_request, sid, text, "text", normalized=text
    )

    def _ev(**kw) -> str:
        return json.dumps(kw, ensure_ascii=False) + "\n"

    def gen():
        try:
            if not text:
                yield _ev(stage="error", msg="請輸入文字描述。")
                return
            yield _ev(stage="triage", pct=20, ceil=60, msg="判斷科別…", transcript=text)
            r2 = _client.post(f"{config.ASR_TAIDE_URL}/triage", json={"text": text})
            r2.raise_for_status()
            tri = r2.json()
            reply = _compose_reply(tri["label"], tri["is_other"])

            shown = _browser_triage_fields(
                label=tri["label"], label2=tri.get("label2"),
                is_other=tri["is_other"], reply=reply, audio_b64=_reply_audio_b64(tri, lang))
            yield _ev(stage="done", pct=100, transcript=text, **shown)
            tracking_events.log_triage_result(
                sid, tri["label"], tri.get("label2"), tri["is_other"], reply, text,
            )
        except httpx.HTTPError as e:
            tracking_events.log_server_error(sid, "/text_triage_stream", str(e), type(e).__name__)
            yield _ev(stage="error", msg=f"服務呼叫失敗：{e}")
        except Exception as e:  # noqa: BLE001
            tracking_events.log_server_error(sid, "/text_triage_stream", str(e), type(e).__name__)
            yield _ev(stage="error", msg=f"處理失敗：{e}")

    return StreamingResponse(
        gen(),
        media_type="application/x-ndjson",
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )


class IntakeNextBody(BaseModel):
    chief_complaint: str
    answers: dict = {}


class IntakeRecordBody(BaseModel):
    chief_complaint: str
    triage: dict
    answers: dict = {}


@app.post("/intake/next")
def intake_next(request: Request, body: IntakeNextBody):
    sid = _session_id(request)
    # answer_recorded：只記「這次 answers 裡新出現或值有變」的題目，靠比對上次快照
    # 判斷差異。/intake/next 本身無狀態（每次收完整 answers dict），快照因此存在
    # tracking DB 而非 gateway 記憶體，避免違反「不在 gateway 內存 session 狀態」的設計。
    # latest_answers_snapshot() 本身承諾不拋例外，但這裡仍自行包一層——這段是
    # 埋點前的資料整理（規格 §5 特別點名要自己保護好），不能讓它冒出去影響問診。
    try:
        prev_answers = tracking_store.latest_answers_snapshot(sid)
    except Exception:  # noqa: BLE001
        prev_answers = {}
    tracking_events.log_answers_diff(sid, body.answers, prev_answers)

    q = next_question(body.chief_complaint, body.answers)
    total = len(expand_questions(body.chief_complaint, body.answers))
    answered = sum(1 for v in body.answers.values() if str(v).strip())

    if q is not None:
        tracking_events.log_question_served(sid, q, {"answered": answered, "total": total})
    else:
        tracking_events.log_intake_completed(sid, body.answers)
    # 即時急症：每次都用確定性規則重算（無狀態，不存 session）。前端據此顯示「請告知櫃檯」
    # 提示；reason 是給醫師/研究看的臨床描述，前端不顯示給病人。
    urgency = detect_urgency(body.chief_complaint, body.answers)
    if urgency["urgent"]:
        tracking_events.log_urgency_detected(sid, urgency["reason"], answered)
    return {"question": q, "progress": {"answered": answered, "total": total},
            "urgency": {"urgent": bool(urgency["urgent"]), "reason": urgency.get("reason", "")}}


async def _post_asr(file: UploadFile, data: dict, **kw) -> dict:
    """上傳的錄音轉成 16k wav、送 :8001 /asr，回它的 JSON。"""
    wav = await _read_and_convert(file)
    # 同步 httpx 丟 threadpool：GPU 鎖可能正被別台的病歷生成占著，等待期間不能擋住其他平板。
    r = await run_in_threadpool(
        _client.post, f"{config.ASR_TAIDE_URL}/asr",
        files={"file": ("input.wav", wav, "audio/wav")}, data=data, **kw,
    )
    r.raise_for_status()
    return r.json()


@app.post("/intake/asr")
async def intake_asr(request: Request, file: UploadFile = File(...), lang: str = Form("zh")):
    """只轉錄，不分科。首頁麥克風（轉好貼進輸入框，病人看過再送出）與問診語音作答都用這支。"""
    raw = (await _post_asr(file, {"lang": lang})).get("text", "")
    text = asr_fixes.fix(raw, lang)   # 改字表：常見錯字（見 asr_fixes）
    # async def 端點本體內直接同步埋點，會卡住 event loop（理由同 text_triage_stream）。
    await run_in_threadpool(tracking_events.log_asr_result, _session_id(request), text, lang, "asr", raw)
    return {"text": text}


# 即時字幕只是預覽：等不到就算了（錄完那次會再完整辨識）
ASR_PARTIAL_TIMEOUT = 10.0
# 每場次每分鐘最多幾次；前端正常約每秒 1～2 次（上一次回來才送下一次）
ASR_PARTIAL_RATE_LIMIT = 150
ASR_PARTIAL_BUSY = {"text": "", "busy": True}


@app.post("/intake/asr_partial")
async def intake_asr_partial(request: Request, file: UploadFile = File(...), lang: str = Form("zh")):
    """錄音中的即時字幕（GitHub #9 邊唸邊出字）：前端錄音時把「從頭到現在」的錄音送來
    （每 0.5 秒切一段，上一次回來才送下一次），畫面先顯示聽到的字；按停止後那次 /intake/asr 才是正式結果。
    - 顯示卡在忙、要換語言模型、:8001 連不上、送太多次，都回 busy（前端隔一下再送），不排隊、不回 500；
    - 不記互動紀錄：一段話會送十幾次，正式結果在 /intake/asr 記。"""
    key = _session_id(request) or _client_ip(request)
    if not tracking_ratelimit.allow(f"asr_partial:{key}", ASR_PARTIAL_RATE_LIMIT):
        return ASR_PARTIAL_BUSY
    try:
        d = await _post_asr(file, {"lang": lang, "partial": "1"}, timeout=ASR_PARTIAL_TIMEOUT)
    except httpx.HTTPError as e:
        print(f"[asr_partial] 即時字幕辨識失敗（錄完會再完整辨識）：{e!r}", file=sys.stderr)
        return ASR_PARTIAL_BUSY
    # 跟正式結果用同一張改字表，字才不會先對再變錯
    return {"text": asr_fixes.fix(d.get("text", ""), lang), "busy": bool(d.get("busy"))}


# 已確認送出或醫師已改過，兩種情況對病人來說都是「醫師已經拿到了」（使用者 11/25 決定 A1）
RECORD_LOCKED_MSG = "醫師已經收到您的病歷，不能再改答案。要更正，請直接告訴醫師。"


@app.post("/intake/record")
def intake_record(request: Request, body: IntakeRecordBody):
    """產出初步病歷。問診未答完一律拒絕，不產出半套病歷。

    為什麼要在這裡把關：感控 SOP 要求病歷首頁完整登載病史與 TOCC，稽核查的是
    「有沒有問」。若接受不完整的 answers，就會產出一份 TOCC 欄位標著「未詢問」
    的病歷 —— 那份東西沒有稽核價值，卻長得像正式病歷。前端本來就逐題問到底
    （答完 next_question 才回 None），所以這道驗證在正常流程不會觸發，是防止
    直接呼叫 API 或前端出錯時漏題的最後防線。
    """
    sid = _session_id(request)
    tracking_events.log_record_requested(sid, body.chief_complaint, body.triage, body.answers)
    pending = next_question(body.chief_complaint, body.answers)
    if pending is not None:
        tracking_events.log_record_rejected(
            sid, pending["id"], pending["q"], pending["section"],
        )
        raise HTTPException(
            status_code=400,
            detail={
                "error": "問診尚未完成，無法產出病歷。",
                "pending_question_id": pending["id"],
                "pending_question": pending["q"],
                "pending_section": pending["section"],
            },
        )
    # 病人已確認送出（或醫師已改過）→ 不准重新產生，否則醫師看的跟病人印的不一樣。
    # 先擋再生成，免得白跑一次 LLM。查詢本身失敗就放行（存檔那步會再失敗並被看見）。
    try:
        locked = records_store.is_locked(sid)
    except Exception as exc:  # noqa: BLE001
        print(f"[records] 查詢病歷鎖定狀態失敗：session_id={sid} error={exc!r}", file=sys.stderr)
        locked = False
    if locked:
        raise HTTPException(status_code=409, detail=RECORD_LOCKED_MSG)
    # 填單序號（主任 2026-11-22）：取號失敗不擋病歷（病人已答完整份問診），
    # 但病歷抬頭印紅字請工作人員人工核對，不靜默產出一份沒號碼的病歷。
    try:
        serial, serial_error = intake_serials.get_or_assign(sid), False
    except Exception as exc:  # noqa: BLE001
        print(f"[serial] 填單序號產生失敗：session_id={sid} error={exc!r}", file=sys.stderr)
        serial, serial_error = "", True
    result = assemble_record(body.chief_complaint, body.triage, body.answers, session_id=sid,
                             serial=serial, serial_error=serial_error)
    hpi_ok = bool((result.get("data") or {}).get("hpi", {}).get("ok"))
    # 存一份到醫師端（records.db）。病人端拿到就自動按「確認送出」，病人不看病歷（主任 11/26，GitHub #6）。
    # 存成功才回 X-Record-Rev；前端沒拿到就紅字請病人告訴櫃檯、列印「您的回答」帶進診間
    # （fail loud 在病人端；使用者 11/29：平常不印、失敗才印）。確認送出時也要帶回來比對，
    # 免得把伺服器上的舊版標成「病人已確認」。序號另外放 X-Record-Serial，印出來的回答醫師對得到人。
    headers = {"X-Record-Serial": serial} if serial else {}
    try:
        records_store.save_generated(sid, serial, body.chief_complaint, result["html"],
                                     answers=body.answers, triage=body.triage)
        headers["X-Record-Rev"] = records_store.ai_rev(result["html"])
    except records_store.RecordLocked:  # 預檢之後才被鎖（例如病人同時按了確認）
        raise HTTPException(status_code=409, detail=RECORD_LOCKED_MSG)
    except Exception as exc:  # noqa: BLE001
        print(f"[records] 病歷存檔失敗（病人端會請他告訴櫃檯、列印回答）：session_id={sid} error={exc!r}", file=sys.stderr)
    tracking_events.log_record_generated(sid, result.get("data"), hpi_ok, len(result["html"]),
                                         saved="X-Record-Rev" in headers)
    return Response(content=result["html"], media_type="text/html; charset=utf-8", headers=headers)


@app.post("/intake/confirm")
def intake_confirm(request: Request):
    """病人在確認頁按「確認，送出給醫師」後，病人端拿到 /intake/record 的結果就自動呼叫這支
    （主任 2026-11-22 加確認送出；11/26 改成病人不看病歷，GitHub #6）。

    病歷本身在 /intake/record 時已存進 records.db；這裡只把狀態改成「病人已確認」。
    失敗一律回錯誤碼，讓病人端顯示紅字、請他告訴櫃檯並列印回答帶進診間（不可假裝成功）。
    """
    sid = _session_id(request)
    rev = (request.headers.get("X-Record-Rev") or "").strip()
    if not sid or not rev:
        raise HTTPException(status_code=400, detail="缺少場次代號，無法送出。請告訴櫃檯人員，並按「列印您的回答」帶進診間。")
    try:
        res = records_store.confirm(sid, rev)
    except records_store.RecordNotFound:
        raise HTTPException(status_code=404, detail="伺服器上找不到這份病歷。請告訴櫃檯人員，並按「列印您的回答」帶進診間。")
    except records_store.RecordStale:
        raise HTTPException(status_code=409, detail="伺服器上的病歷不是您畫面上這一份。請告訴櫃檯人員，並按「列印您的回答」帶進診間。")
    except Exception as exc:  # noqa: BLE001
        print(f"[records] 確認送出失敗：session_id={sid} error={exc!r}", file=sys.stderr)
        raise HTTPException(status_code=500, detail="送出失敗。請告訴櫃檯人員，並按「列印您的回答」帶進診間。")
    # auto：11/29 起病人在確認頁按送出、病人端自動確認，病人沒看病歷（#6）；研究算確認率時分得出新舊流程
    auto = (request.headers.get("X-Submit-Flow") or "").strip() == "auto"
    tracking_events.safe_log(sid, tracking_events.EV_RECORD_SUBMITTED, actor="patient", label=res["serial"],
                             payload={"record_id": res["id"], "already": res["already"], "auto": auto})
    return {"ok": True, "serial": res["serial"], "already": res["already"]}


# ── 醫師端病歷頁（主任 2026-11-22；使用者 11/25 決定 A1 直接在病歷上改字、B1 未確認也列出）──
# 這批路由寫在 records_router，掛兩次（這段最後的 include_router）：
#   /admin/*  ：存取控制同回饋／重播頁（本機放行、Cloudflare Access email 或 FEEDBACK_ADMIN_TOKEN）
#   /doctor/* ：醫師端測試帳號（帳號密碼，require_doctor；使用者 2026-11-26，讓主任不用給 email 就能試用）
# ⚠ 醫師存的 HTML 只能放在 sandbox iframe（不給 allow-scripts）裡渲染——那才是真正的邊界，
#   見 records/admin.html。下面的字串檢查只是第二道絆線，不是完整黑名單（擋不住 <meta refresh>、
#   <form action> 之類），日後若要在別處（列印匯出等）顯示這份 HTML，必須同樣放進 sandbox。
RECORD_EDIT_MAX_CHARS = 2_000_000
_UNSAFE_HTML_MARKERS = ("<script", "javascript:", "<iframe", "<object", "<embed")


class RecordEditBody(BaseModel):
    html: str
    base_rev: str  # 開啟時拿到的 rev；之後被更新過就拒存（不拿舊內容蓋掉病人剛改的答案）
    answers: dict | None = None  # 醫師點膠囊改過答案才帶；只改字就不帶（沿用上一版答案）


class RecordVoidBody(BaseModel):
    reason: str


RECORD_VOID_REASON_MAX = 100


class RecordAnswersBody(BaseModel):
    answers: dict
    regen_pi: bool = False  # True：用這些答案請 AI 重寫現病史


RECORD_ANSWERS_MAX = 200
RECORD_ANSWER_MAX_CHARS = 2000


def _clean_doctor_answers(chief_complaint: str, answers: dict, original: dict) -> dict:
    """醫師改的答案：只收字串、限長度，並只留「依這些答案會問到的題」。

    例如醫師把系統性疾病改回「沒有」，原本的常規用藥答案就不會再出現在病歷上，也不該留在這一版。
    長度只限制醫師改過的題：病人原本的答案（例如語音講了很長一段）照收，不然整份病歷都不能改。
    """
    if len(answers) > RECORD_ANSWERS_MAX or not all(
        isinstance(k, str) and isinstance(v, str)
        and (len(v) <= RECORD_ANSWER_MAX_CHARS or original.get(k) == v)
        for k, v in answers.items()
    ):
        raise HTTPException(status_code=422, detail="答案格式不對（每題要是文字、不能太長），沒有套用。")
    asked = {q["id"] for q in expand_questions(chief_complaint, answers)}
    return {k: v.strip() for k, v in answers.items() if k in asked and v.strip()}


RECORD_VOIDED_MSG = "這份病歷已作廢，要先按「取消作廢」才能改。"


def _answers_for(record_id: int, answers: dict) -> tuple[dict, dict]:
    """醫師端改答案要用的 (病歷, 清過的答案)；這功能之前的舊病歷沒存答案，不能重排（409）。"""
    try:
        rec = records_store.get(record_id, editable=True)
    except records_store.RecordNotFound:
        raise HTTPException(status_code=404, detail="找不到這份病歷。")
    except records_store.RecordVoided:
        raise HTTPException(status_code=409, detail=RECORD_VOIDED_MSG)
    if rec["answers"] is None:
        raise HTTPException(status_code=409, detail="這份是舊病歷，當時沒有存病人的答案，只能直接改字。")
    return rec, _clean_doctor_answers(rec["chief_complaint"], answers, rec["answers"])


records_router = APIRouter()
# 醫師端頁面只能自己開，不准被別的網站用 iframe 嵌入（/doctor 不在 Access 底下，瀏覽器記得帳密時會直接登入）
_NO_FRAMING = {"X-Frame-Options": "DENY", "Content-Security-Policy": "frame-ancestors 'none'"}


def _editor(request: Request) -> str:
    """從哪個入口進來的：admin（正式醫師端）或 doctor_test（測試帳號），研究資料要分得開。"""
    return records_store.EDITOR_TEST if request.url.path.startswith("/doctor/") else records_store.EDITOR_ADMIN


@records_router.get("/records")
def admin_records_page():
    return FileResponse(str(RECORDS_ADMIN_HTML), media_type="text/html",
                        headers={"Cache-Control": "no-store", **_NO_FRAMING})


@records_router.get("/api/records")
def admin_records_list(day: str = ""):
    day = day or datetime.date.today().isoformat()
    try:
        datetime.date.fromisoformat(day)
    except ValueError:
        raise HTTPException(status_code=422, detail="日期格式要是 YYYY-MM-DD。")
    return {"day": day, "items": records_store.list_by_day(day)}


@records_router.get("/api/records/{record_id}")
def admin_record_detail(record_id: int, request: Request):
    try:
        # 測試帳號看過不算「醫師已讀」，免得正式醫師的未讀提示被清掉
        rec = records_store.get(record_id, mark_read=_editor(request) == records_store.EDITOR_ADMIN)
    except records_store.RecordNotFound:
        raise HTTPException(status_code=404, detail="找不到這份病歷。")
    rec.pop("html_ai", None)  # 前端只需要最新內容；AI 原稿留在資料庫給研究用
    return rec


@records_router.post("/api/records/{record_id}/edit")
def admin_record_edit(record_id: int, body: RecordEditBody, request: Request):
    html = body.html or ""
    if not html.strip():
        raise HTTPException(status_code=422, detail="病歷內容是空的，沒有儲存。")
    if len(html) > RECORD_EDIT_MAX_CHARS:
        raise HTTPException(status_code=413, detail="病歷內容太大，沒有儲存。")
    low = html.lower()
    if any(m in low for m in _UNSAFE_HTML_MARKERS) or re.search(r"\son[a-z]+\s*=", low):
        raise HTTPException(status_code=422, detail="內容含有不允許的程式碼，沒有儲存。請只修改文字。")
    answers = None if body.answers is None else _answers_for(record_id, body.answers)[1]
    try:
        saved = records_store.save_edit(record_id, html, body.base_rev, answers=answers, editor=_editor(request))
    except records_store.RecordNotFound:
        raise HTTPException(status_code=404, detail="找不到這份病歷。")
    except records_store.RecordVoided:
        raise HTTPException(status_code=409, detail=RECORD_VOIDED_MSG)
    except records_store.RecordConflict:
        raise HTTPException(status_code=409, detail="您開啟之後，這份病歷又更新過（病人改了答案，或別人先存了）。"
                                                    "這次沒有儲存，請重新開啟再改。")
    tracking_events.safe_log(saved["session_id"], tracking_events.EV_RECORD_DOCTOR_EDITED, actor="doctor",
                             label=f"v{saved['version']}",
                             payload={"record_id": record_id, "version": saved["version"],
                                      "answers_changed": saved["answers_changed"], "editor": _editor(request)})
    return {"ok": True, "version": saved["version"], "saved_at": saved["saved_at"], "rev": saved["rev"]}


# ── 醫師點膠囊改答案、AI 重寫現病史（主任／使用者 2026-11-26 決定 A：改答案就整份重排）──
# 兩支都只「算給醫師看」，不存檔；醫師按「儲存」才走上面的 edit（另存一版，AI 原稿與病人答案永遠保留）。

@records_router.post("/api/records/{record_id}/questions")
def admin_record_questions(record_id: int, body: RecordAnswersBody):
    """依醫師目前改到一半的答案，列出會問到的題（改了答案多出來的追問題也在裡面）。"""
    rec, answers = _answers_for(record_id, body.answers)  # 也擋掉非文字的答案
    keep = ("id", "q", "short", "section", "qtype", "options", "parent")
    return {"questions": [{k: q.get(k) for k in keep}
                          for q in expand_questions(rec["chief_complaint"], answers)]}


@records_router.post("/api/records/{record_id}/render")
def admin_record_render(record_id: int, body: RecordAnswersBody, request: Request):
    """用醫師改過的答案重排整份病歷（膠囊、感控警示、急症提示、摘要、時間軸都跟著變）。

    regen_pi=False：不呼叫 AI，現病史留空，由醫師端換回畫面上原本那段。
    regen_pi=True ：請 AI 用這些答案重寫現病史。AI 失敗或被擋（降級成程式組句）→ 502，
                    醫師畫面上的現病史不動（fail loud，不拿程式組句冒充 AI 重寫成功）。
    """
    rec, answers = _answers_for(record_id, body.answers)
    chief = rec["chief_complaint"]
    # 跟病人端一樣，沒答完不產病歷：改答案多出來的追問題空著，病歷會印成「無」，等於替病人回答了沒問的題
    pending = next_question(chief, answers)
    if pending is not None:
        raise HTTPException(status_code=422, detail=f"還有題目沒填：「{pending['q']}」。請填好再套用（不知道可以填「不清楚」）。")
    if body.regen_pi:
        tracking_events.safe_log(rec["session_id"], tracking_events.EV_RECORD_DOCTOR_PI_REGEN, actor="doctor",
                                 payload={"record_id": record_id, "editor": _editor(request)})
    result = assemble_record(chief, rec["triage"], answers, visit_date=rec["day"],
                             session_id=rec["session_id"], serial=rec["serial"],
                             serial_error=not rec["serial"],
                             hpi=None if body.regen_pi else {"ok": True, "text": ""})
    hpi = result["data"]["hpi"]
    # 答案太少（3 題以下）本來就不請 AI 寫，程式組句就是這份病歷該有的現病史 → 照常回傳讓畫面換成組句；
    # 不然醫師把答案改少之後，畫面會一直留著舊答案寫的 AI 版。其他沒成功的是 AI 那邊的事 → 502，畫面不動。
    if body.regen_pi and not hpi["ok"] and hpi.get("reason") != "sparse":
        # 前端會自己加「AI 重寫失敗，現病史沒有改：」，這裡只給原因
        raise HTTPException(status_code=502,
                            detail=PI_FAIL_MESSAGES.get(hpi.get("reason"), "AI 寫出來的內容沒有採用。"))
    return {"html": result["html"], "answers": answers}


# ── 作廢（使用者 2026-11-26：不做真的刪除）：列表藏起來、不能再改，資料全留著，可以取消作廢 ──
@records_router.post("/api/records/{record_id}/void")
def admin_record_void(record_id: int, body: RecordVoidBody, request: Request):
    reason = body.reason.strip()
    if not reason or len(reason) > RECORD_VOID_REASON_MAX:
        raise HTTPException(status_code=422, detail=f"請寫作廢原因（{RECORD_VOID_REASON_MAX} 字以內）。")
    return _set_void(record_id, reason, request)


@records_router.post("/api/records/{record_id}/unvoid")
def admin_record_unvoid(record_id: int, request: Request):
    return _set_void(record_id, None, request)


def _set_void(record_id: int, reason: str | None, request: Request) -> dict:
    if _editor(request) == records_store.EDITOR_TEST:
        raise HTTPException(status_code=403, detail="測試帳號不能作廢病歷（會從正式醫師的列表藏起來）。")
    try:
        res = records_store.set_void(record_id, reason, _editor(request))
    except records_store.RecordNotFound:
        raise HTTPException(status_code=404, detail="找不到這份病歷。")
    event = tracking_events.EV_RECORD_VOIDED if reason else tracking_events.EV_RECORD_UNVOIDED
    tracking_events.safe_log(res["session_id"], event, actor="doctor", label=reason or "",
                             payload={"record_id": record_id, "editor": _editor(request)})
    return {"ok": True, "voided_at": res["voided_at"]}


app.include_router(records_router, prefix="/admin", dependencies=[Depends(require_admin)])
app.include_router(records_router, prefix="/doctor", dependencies=[Depends(require_doctor)])


# ── 研究編號（收案模式）───────────────────────────────────────
# 研究人員在問診前輸入病人的研究編號，寫成一筆 study_id_assigned 事件，之後 AI 分科結果
# 才對得回是哪一位病人（申請書：研究資料以流水編號識別、按研究編號核對）。
# ⚠ 刻意不走 safe_log：這是研究資料主線，寫不進去必須讓研究人員當場看到錯誤（fail loud），
#   不能像側通道埋點那樣吞掉——否則收完案才發現整批對不回病人。
# 格式只收英數與「-」、最多 20 字並轉大寫，避免把姓名、身分證等個資打進來。
STUDY_ID_MAX_LEN = 20
STUDY_ID_IP_RATE_LIMIT = 30   # 每 IP 每分鐘；正常一位病人輸入 1–2 次


class StudyIdBody(BaseModel):
    study_id: str = ""
    # 同一編號已用在別的場次時，研究人員看過提醒、確定是同一位病人（例如重新問診）才帶 True
    confirm_duplicate: bool = False


def _normalize_study_id(raw: str) -> str | None:
    """去頭尾空白、轉大寫；不符格式回 None。"""
    sid = (raw or "").strip().upper()
    if not 1 <= len(sid) <= STUDY_ID_MAX_LEN:
        return None
    if not all(c.isascii() and (c.isalnum() or c == "-") for c in sid):
        return None
    return sid


@app.post("/intake/study_id")
def intake_study_id(request: Request, body: StudyIdBody):
    sid = _session_id(request)
    if not sid:
        raise HTTPException(status_code=400, detail="缺少場次代號（X-Session-Id），請重新整理頁面再輸入研究編號。")
    study_id = _normalize_study_id(body.study_id)
    if study_id is None:
        raise HTTPException(
            status_code=422,
            detail=f"研究編號格式不對：只能用英文字母、數字和「-」，最多 {STUDY_ID_MAX_LEN} 字。",
        )
    if not tracking_ratelimit.allow(f"study_ip:{_client_ip(request)}", STUDY_ID_IP_RATE_LIMIT):
        raise HTTPException(status_code=429, detail="研究編號輸入太頻繁，請稍後再試。")
    if not tracking_store.is_enabled():
        raise HTTPException(
            status_code=503,
            detail="互動紀錄已關閉（TRACKING_ENABLED），研究編號無法存檔。收案前請先開啟。",
        )
    try:
        if not body.confirm_duplicate:
            others = tracking_store.count_other_sessions_with_study_id(study_id, sid)
            if others:
                raise HTTPException(status_code=409, detail={
                    "code": "duplicate", "study_id": study_id, "other_sessions": others,
                    "message": f"研究編號 {study_id} 已經用在另外 {others} 個場次。",
                })
        row_id = tracking_store.insert_server_event(
            sid, tracking_events.EV_STUDY_ID_ASSIGNED, actor="staff",
            label=study_id, payload={"study_id": study_id},
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 — 轉成明確錯誤回給研究人員
        print(f"[study_id] 研究編號寫入失敗：session_id={sid} error={exc!r}", file=sys.stderr)
        raise HTTPException(status_code=500, detail="研究編號存檔失敗，請通知研究團隊，先不要開始問診。")
    if not row_id:
        raise HTTPException(status_code=500, detail="研究編號存檔失敗，請通知研究團隊，先不要開始問診。")
    return {"ok": True, "study_id": study_id}


# ─────────────────────────────────────────────────────────────
# 使用者操作回饋系統
# 前端每個畫面都有回饋入口（由另一位工程師開發），會呼叫以下 API。
# Payload 契約見 feedback/schemas.py（欄位名稱已與前端約定，不可更動）。
# ─────────────────────────────────────────────────────────────

@app.post("/api/feedback")
def submit_feedback(body: FeedbackIn):
    """接收前端使用者回饋。系統匿名使用，不收集任何個資。
    輕量防濫用：同一 session 每分鐘至多 10 筆，超過回 429（見 feedback/ratelimit.py）。"""
    if not feedback_ratelimit.allow(body.client.session_id):
        raise HTTPException(status_code=429, detail="回饋提交太頻繁，請稍後再試。")
    new_id = feedback_store.insert_feedback(body)
    return {"ok": True, "id": new_id}


@app.get("/api/feedback/list")
@app.get("/admin/api/feedback/list")  # 同一函式加掛 /admin/*：讓 Cloudflare Access 一個應用即可全包
def list_feedback_api(
    limit: int = 200,
    flow_stage: str | None = None,
    rating: str | None = None,
    since: str | None = None,
    until: str | None = None,
    _admin: None = Depends(require_admin),
):
    """供 admin 頁讀取回饋清單，新到舊排序。
    rating 可為 1–5（等值篩選）或 "none"（只取未評分，SQL 層以 rating IS NULL 過濾）。
    since/until 為 ISO 時間（UTC；until 只給日期時涵蓋整天），非法格式回 422。
    存取控制：本機直接放行；遠端需 FEEDBACK_ADMIN_TOKEN（見 feedback/auth.py）。"""
    rating_val: int | None = None
    unrated = False
    if rating:
        if rating.strip().lower() == "none":
            unrated = True
        else:
            try:
                rating_val = int(rating)
            except ValueError:
                raise HTTPException(
                    status_code=422,
                    detail='rating 需為整數（1–5）或 "none"（僅未評分）。',
                )
    try:
        return feedback_store.list_feedback(
            limit=limit, flow_stage=flow_stage, rating=rating_val, unrated=unrated,
            since=since, until=until,
        )
    except ValueError as e:  # since/until 格式錯誤（store._parse_query_ts）
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/api/feedback/delete")
@app.post("/admin/api/feedback/delete")  # 同一函式加掛 /admin/*（見 list 說明）
def delete_feedback_api(body: FeedbackDeleteIn, _admin: None = Depends(require_admin)):
    """管理端刪除回饋（單/多筆）。ids 非空、上限 500（見 schemas.FeedbackDeleteIn）；
    不存在的 id 靜默略過。與病人端 append-only 寫入路徑的區分見 store.py 說明。
    存取控制同 /api/feedback/list：本機放行、遠端需 token。"""
    deleted = feedback_store.delete_feedback(body.ids)
    return {"ok": True, "deleted": deleted}


@app.get("/api/feedback/{feedback_id}/screenshot")
@app.get("/admin/api/feedback/{feedback_id}/screenshot")  # 同一函式加掛 /admin/*（見 list 說明）
def feedback_screenshot(feedback_id: int, _admin: None = Depends(require_admin)):
    """取單筆回饋的當下頁面截圖（原始圖片 bytes，依 DB 記錄的 mime 回傳）。
    清單端點刻意只回 has_screenshot 旗標，圖片本體由本端點按需載入。
    存取控制同 /api/feedback/list：本機放行、遠端需 token。"""
    shot = feedback_store.get_screenshot(feedback_id)
    if shot is None:
        raise HTTPException(status_code=404, detail="此筆回饋沒有畫面截圖。")
    data, mime = shot
    return Response(content=data, media_type=mime)


@app.get("/admin/feedback")
def admin_feedback_page(_admin: None = Depends(require_admin)):
    """使用者回饋管理檢視頁（見 feedback/admin.html）。
    存取控制同 /api/feedback/list：本機放行、遠端需 token。"""
    return FileResponse(str(FEEDBACK_ADMIN_HTML), media_type="text/html",
                        headers={"Cache-Control": "no-cache"})


# ─────────────────────────────────────────────────────────────
# 互動全紀錄（tracking）：病人端逐格重播 + 管理端匯出。
# 與 feedback 是「同源不同路」的姊妹系統——同樣雙掛 /api/* 與 /admin/api/*
# （比照既有 /api/feedback/list 的雙掛法，方便 Cloudflare Access 一個應用全包），
# 但 tracking 收「所有操作」而非「使用者主動送出的意見」，故獨立成一份模組，
# 不與 feedback 共用任何檔案（見規格鐵則 0.2）。
# ─────────────────────────────────────────────────────────────

class SessionsDeleteIn(BaseModel):
    """管理端批次刪除 session 用的 body（規格 §3 未定義專屬 schema，故沿用
    gateway.py 既有慣例——比照 IntakeNextBody/IntakeRecordBody——就地宣告）。"""
    session_ids: list[str] = []


# /api/track 上限值：session 鍵沿用 tracking_ratelimit 既有常數（60/分，維持現狀）；
# IP 鍵另開較寬的額度，理由見 _client_ip() 說明——同一診間的所有人在 Cloudflare
# Tunnel 之後會共用同一個「來源」，額度太緊會互相誤殺。
TRACK_IP_RATE_LIMIT_MAX_REQUESTS = 300


def _track_max_body_bytes() -> int:
    """`/api/track` 單次請求 body 位元組數上限。每次呼叫才讀環境變數
    `TRACK_MAX_BODY_BYTES`（比照 tracking/store.py 對 TRACKING_DB_PATH 的慣例，
    不快取成模組常數，方便測試 monkeypatch），未設定或非數字時回預設值 256*1024。

    為什麼要有這道關卡：`/api/track` 是免驗證的匿名端點（病人端上報），原本
    `await request.body()` 會把整包 bytes 不設限地讀進記憶體——
    `PAYLOAD_MAX_LEN`/`MAX_EVENTS_PER_BATCH` 都是「JSON 解析成功之後」才生效的
    欄位級限制，擋不住惡意巨大 body。這裡在讀 body **之前**先用 Content-Length
    擋一次，讀完再用實際長度覆核一次（防止沒帶 Content-Length 的請求繞過）。
    """
    raw = os.environ.get("TRACK_MAX_BODY_BYTES", "")
    try:
        return int(raw) if raw.strip() else 256 * 1024
    except ValueError:
        return 256 * 1024


def _client_ip(request: Request) -> str:
    """取請求來源 IP，供 /api/track 的 IP 級限流鍵使用。

    ⚠️ 這是本專案的一個已知坑（見 deploy/ 與 feedback/auth.py:30-34 同一問題）：
    本系統會經 Cloudflare Tunnel 對外，此時 `request.client.host` 對**所有**
    遠端使用者都會是 127.0.0.1（cloudflared 從本機轉發進來）——若直接拿它當
    限流鍵，會把整個診間的人當成同一個人，額度被任何一人用滿就集體被鎖。
    優先序：`cf-connecting-ip`（Cloudflare 邊緣注入的真實訪客 IP）
          > `x-forwarded-for` 第一段（一般反向代理慣例）
          > `request.client.host`（本機直連時的退路）。
    """
    cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
    if cf_ip:
        return cf_ip
    xff = request.headers.get("x-forwarded-for") or ""
    first = xff.split(",")[0].strip()
    if first:
        return first
    return request.client.host if request.client else ""


@app.post("/api/track")
async def api_track(request: Request):
    """接收前端埋點批次。病人端匿名上報，免驗證但有限流（見 tracking/ratelimit.py）。

    刻意不宣告 `body: TrackBatchIn`：sendBeacon 送出的請求 Content-Type 可能是
    `text/plain;charset=UTF-8`（規格 §6），FastAPI 若直接綁 Pydantic model 會因
    Content-Type 不符而拒收。改自行讀 body bytes 再手動 validate，兩種
    Content-Type 都吃得下。
    """
    max_bytes = _track_max_body_bytes()
    # 先看 Content-Length：header 就超過上限直接 413，連 body 都不讀，避免
    # 惡意巨大請求把整包 bytes 灌進記憶體才發現太大（見 _track_max_body_bytes 說明）。
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            if int(content_length) > max_bytes:
                raise HTTPException(
                    status_code=413, detail=f"上報內容過大（上限 {max_bytes} bytes）。"
                )
        except ValueError:
            pass  # Content-Length 不是合法數字，交給下面讀完 body 後的長度覆核兜底

    raw = await request.body()
    # 沒帶（或偽造）Content-Length 的請求，讀完 body 後仍要覆核一次實際長度。
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail=f"上報內容過大（上限 {max_bytes} bytes）。")

    if not _TRACKING_AVAILABLE:
        # tracking 模組載入失敗（見檔案頂端 try/except）：不得讓匿名端點壞掉，
        # 回跟「功能關閉」一致的合理結果，不解析 body、不拋 500。
        return {"ok": True, "stored": 0, "disabled": True}

    try:
        payload = json.loads(raw.decode("utf-8"))
        batch = TrackBatchIn.model_validate(payload)
    except Exception as e:  # noqa: BLE001  # 格式錯誤一律 422，訊息帶原因方便前端除錯
        raise HTTPException(status_code=422, detail=f"track payload 格式錯誤：{e}")

    # 雙鍵限流：原本只用前端可任意指定的 session_id 當限流鍵——攻擊者每次
    # 換一個字串就有全新額度，等於沒有限流。加一把「來源 IP」鍵（額度較寬鬆，
    # 因同一 IP 背後可能是整間診所），任一把鍵超過額度就 429。
    # 兩把鍵都要實際呼叫 allow()（而非用 `or` 短路），確保各自的時間窗都
    # 正確記到這次請求，不因另一把鍵先超標就漏記。
    session_ok = tracking_ratelimit.allow(
        f"session:{batch.client.session_id}", tracking_ratelimit.RATE_LIMIT_MAX_REQUESTS
    )
    ip_ok = tracking_ratelimit.allow(
        f"ip:{_client_ip(request)}", TRACK_IP_RATE_LIMIT_MAX_REQUESTS
    )
    if not session_ok or not ip_ok:
        raise HTTPException(status_code=429, detail="追蹤上報太頻繁，請稍後再試。")

    # 丟 threadpool：本端點是全系統呼叫最頻繁的（每個活躍使用者每 ~3 秒一批），
    # 在 async 函式體內同步寫 SQLite 會卡住 event loop，連帶拖慢所有人的問診請求。
    stored = await run_in_threadpool(tracking_store.insert_client_batch, batch)
    result = {"ok": True, "stored": stored}
    if not tracking_store.is_enabled():
        result["disabled"] = True
    return result


@app.get("/api/sessions")
@app.get("/admin/api/sessions")  # 同一函式加掛 /admin/*（見本節說明）
def list_sessions_api(
    limit: int = 100,
    since: str | None = None,
    until: str | None = None,
    only_completed: bool = False,
    _admin: None = Depends(require_admin),
):
    """供重播頁左欄讀取 session 清單，新到舊排序。
    since/until 為 ISO 時間，非法格式回 422（比照 /api/feedback/list 的處理）。
    存取控制：本機直接放行；遠端需 FEEDBACK_ADMIN_TOKEN（沿用 feedback 的 require_admin）。"""
    try:
        sessions = tracking_store.list_sessions(
            limit=limit, since=since, until=until, only_completed=only_completed,
        )
    except ValueError as e:  # since/until 格式錯誤
        raise HTTPException(status_code=422, detail=str(e))
    return _with_serials(sessions)


def _with_serials(sessions: list[dict]) -> list[dict]:
    """每個場次補上填單序號（存在 serials.db，互動紀錄裡沒有），重播頁才能用序號搜尋。
    查不到序號只是少一個搜尋欄位，不擋清單；但要印出來，不靜默。"""
    try:
        serial_of = intake_serials.serials_for_sessions([s["session_id"] for s in sessions])
    except Exception as exc:  # noqa: BLE001
        print(f"[serial] 重播頁清單查填單序號失敗：{exc!r}", file=sys.stderr)
        serial_of = {}
    return [{**s, "serial": serial_of.get(s["session_id"])} for s in sessions]


@app.get("/api/sessions/export")
@app.get("/admin/api/sessions/export")  # 同一函式加掛 /admin/*（見本節說明）
def export_sessions_api(
    format: str = "json",
    since: str | None = None,
    until: str | None = None,
    _admin: None = Depends(require_admin),
):
    """匯出目前篩選條件下的所有場次。

    limit 固定用 list_sessions 的上限（1000）——store.list_sessions() 的
    `limit` 參數本身就 clamp 在 1–1000（見規格 §4），沒有「不限筆數」的選項，
    這是 store 介面現有的設計上限，此端點只能如實反映，無法在這裡繞過。
    """
    try:
        sessions = tracking_store.list_sessions(limit=1000, since=since, until=until)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    events_by_session = {
        s["session_id"]: tracking_store.get_session_events(s["session_id"]) for s in sessions
    }
    stamp = datetime.date.today().strftime("%Y%m%d")
    if format == "csv":
        all_events = [ev for evs in events_by_session.values() for ev in evs]
        study_ids = {s["session_id"]: s.get("study_id") for s in sessions if s.get("study_id")}
        content = export_csv(all_events, study_ids=study_ids)
        return Response(
            content=content, media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="interactions_{stamp}.csv"'},
        )
    content = export_json(sessions, events_by_session)
    return Response(
        content=content, media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="interactions_{stamp}.json"'},
    )


@app.post("/api/sessions/delete")
@app.post("/admin/api/sessions/delete")  # 同一函式加掛 /admin/*（見本節說明）
def delete_sessions_api(body: SessionsDeleteIn, _admin: None = Depends(require_admin)):
    """管理端批次刪除 session（連帶其下所有事件）。不存在的 id 靜默略過。"""
    deleted = tracking_store.delete_sessions(body.session_ids)
    return {"ok": True, "deleted": deleted}


# ⚠️ 以下 {session_id} 路由必須在 export／delete 之後註冊，否則 FastAPI 會把
# "/sessions/export" 的 "export" 當成 session_id 吃掉（規格 §7 明示的順序要求）。
@app.get("/api/sessions/{session_id}")
@app.get("/admin/api/sessions/{session_id}")  # 同一函式加掛 /admin/*（見本節說明）
def get_session_detail_api(session_id: str, _admin: None = Depends(require_admin)):
    """單一 session 的彙總 + 完整事件序列，供右欄逐格重播用。

    彙總改用 `tracking_store.get_session_summary(session_id)`（依 session_id 直接
    查一筆，查無回 None）——舊實作是撈 `list_sessions(limit=1000)` 後在這裡篩，
    場次數一旦超過 1000 且這筆剛好不在最新 1000 筆內就會誤判成 None（events 仍
    完整、彙總卻憑空消失）。改用專屬查詢就沒有這個上限問題。
    """
    events = tracking_store.get_session_events(session_id)
    session_summary = tracking_store.get_session_summary(session_id)
    if session_summary is not None:
        session_summary = _with_serials([session_summary])[0]
    return {"session": session_summary, "events": events}


@app.get("/admin/api/sessions/{session_id}/record")
def get_session_record_api(session_id: str, _admin: None = Depends(require_admin)):
    """重播頁的「病歷」區塊：AI 原稿與醫師改過的每一版全文（使用者 2026-11-26：重播頁要能直接看醫師改完的樣子）。

    病歷全文存在 records.db（醫師端的唯一來源），互動紀錄只記「改了第幾版、改了哪幾題」，這裡直接去那邊拿。
    這個場次沒產生病歷 → {"record": null}。
    """
    return {"record": records_store.history_for_session(session_id)}


def _inline_assets(html: str, assets: list[tuple[str, Path, str]]) -> str:
    """把頁面裡的 <script src>／<link> 換成檔案內容（內嵌）。assets：(頁面裡那一行, 檔案, "script"|"style")。

    重播頁的 JS／CSS 不另開網址：遠端用 ?token= 進來時，另開的網址不會自動帶 token（會 403），
    內嵌就沒這問題。那一行找不到、或內容有結束標籤（會讓標籤提早結束、後面整段不跑）就 500，不默默缺一塊。
    """
    for tag, path, kind in assets:
        body = path.read_text(encoding="utf-8")
        if tag not in html:
            raise HTTPException(status_code=500, detail=f"頁面裡找不到「{tag}」那一行，接不上 {path.name}")
        low = body.lower()
        # 結束標籤會讓標籤提早結束；script 裡的 "<!--" 會讓 HTML 解析器把後面的結束標籤當成內容、吞掉整頁
        if f"</{kind}" in low or (kind == "script" and "<!--" in low):
            raise HTTPException(status_code=500, detail=f"{path.name} 裡有結束 {kind} 標籤或 <!-- 的字，不能內嵌")
        html = html.replace(tag, f"<{kind}>{body}</{kind}>", 1)
    return html


@app.get("/admin/sessions")
def admin_sessions_page(_admin: None = Depends(require_admin)):
    """互動全紀錄重播頁（見 tracking/admin.html）。樣式、共用小工具、畫面重播播放器內嵌進來。
    存取控制同 /api/sessions：本機放行、遠端需 token。"""
    html = _inline_assets(TRACKING_ADMIN_HTML.read_text(encoding="utf-8"), [
        ('<link rel="stylesheet" href="admin.css">', TRACKING_DIR / "admin.css", "style"),
        ('<script src="admin-shared.js"></script>', TRACKING_DIR / "admin-shared.js", "script"),
        ('<script src="replay-player.js"></script>', TRACKING_DIR / "replay-player.js", "script"),
    ])
    # 不准被別的網站用 iframe 嵌進去（有批次刪除：防點擊劫持）。本頁自己嵌的 /admin/replay-frame 不受影響
    return HTMLResponse(html, headers={"Cache-Control": "no-cache", **_NO_FRAMING})


# ── 重播頁「畫面重播」（使用者 2026-11-26）：在重播頁裡跑真的病人端，照紀錄重演 ──
# 病人端畫面不另外仿一份：/admin/replay-frame 就是 index.html，只把 /features.js 那行換成
# replay-shim.js（網路全交給外層重播頁、回當時錄到的伺服器回答）。
TRACKING_REPLAY_SHIM_JS = TRACKING_DIR / "replay-shim.js"
_FEATURES_SCRIPT_TAG = '<script src="/features.js"></script>'


@app.get("/admin/replay-frame")
def admin_replay_frame(_admin: None = Depends(require_admin)):
    """畫面重播用的病人端網頁。shim 一定要在病人端任何程式之前跑（否則第一筆埋點會打到真的 API），
    所以內嵌在 /features.js 的位置；那一行不見了就直接 500，不要退回成會連網的病人端。"""
    html = _inline_assets(_versioned_index_html(), [(_FEATURES_SCRIPT_TAG, TRACKING_REPLAY_SHIM_JS, "script")])
    return HTMLResponse(html, headers={
        "Cache-Control": "no-store",
        # frame-ancestors：只給重播頁自己嵌。connect-src 'none'：第二道保險——shim 就算沒跑，
        # 病人端也連不到任何 API（重播的伺服器回答是外層在它自己那邊做出來的，不經網路）。
        "Content-Security-Policy": "frame-ancestors 'self'; connect-src 'none'; form-action 'none'",
    })


# ── 前端功能旗標（語音輸入 / 語音回覆）─────────────────────────
# start.ps1 -Voice / -Tts 會設定環境變數；index.html 在 context.js 之前
# 同步載入 /features.js，前端旗標由伺服器下發（預設皆關），改開關不必改前端碼。
VOICE_ENABLED = os.environ.get("VOICE_ENABLED", "").lower() in ("1", "true", "yes")
# 語音回覆（前端旗標名沿用 tts）：2026-11-29 起播預錄音檔、不吃顯示卡，這個開關只管前端播不播。
TTS_ENABLED = os.environ.get("TTS_ENABLED", "").lower() in ("1", "true", "yes")
_KNOWN_VOICE_LANGS = ("zh", "tw")


def _voice_langs() -> list[str]:
    """網頁上「辨識語言」可選哪些（VOICE_LANGS，逗號分隔，第一個是預設選取）。

    start.ps1 -Voice -TwOnly 設成 "tw"：伺服器只載台語模型，網頁就只顯示台語。
    不設、或全是不認得的值 → 國語、台語都顯示（不能變成沒有選項）。每次呼叫才讀環境變數。
    """
    langs: list[str] = []
    for part in os.environ.get("VOICE_LANGS", "").split(","):
        lang = part.strip().lower()
        if lang in _KNOWN_VOICE_LANGS and lang not in langs:
            langs.append(lang)
    return langs or list(_KNOWN_VOICE_LANGS)


@app.get("/features.js")
def features_js():
    """以同步 script 形式下發功能旗標，避免非同步 fetch 造成初始化 race。"""
    features = {"voice": VOICE_ENABLED, "tts": TTS_ENABLED, "voiceLangs": _voice_langs(),
                "blind": config.triage_blind(), "studyId": config.study_id_enabled()}
    js = "window.__SERVER_FEATURES = %s;\n" % json.dumps(features)
    return Response(content=js, media_type="application/javascript",
                    headers={"Cache-Control": "no-store"})
