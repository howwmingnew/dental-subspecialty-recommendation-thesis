# -*- coding: utf-8 -*-
"""ASR + TAIDE 分診微服務（在 py3.12 的 venv 跑）。
端點：
  GET  /health          —— 健康檢查＋載入進度（模型在背景載，載完前其他端點回 503）
  POST /asr   (multipart wav) -> {"text": ...}
  POST /triage {"text"}       -> {"label", "is_other", "raw"}
  POST /pipeline (multipart wav) -> {"text", "label", "is_other"}   一次 ASR+分診

啟動：
  ./venv/bin/uvicorn asr_taide_service:app --host 0.0.0.0 --port 8001
依賴：與安裝指南 §2 相同（transformers 4.55.4 / bitsandbytes 0.47.0 / peft 0.18.1）+ fastapi uvicorn python-multipart
"""
import io, os, re, threading, time, traceback
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel

import config
import gpu_cache
import voice_activity
from asr_on_demand import OnDemandAsr
from prompts import SYSTEM_PROMPT_NEW, LABELS, OTHER_LABEL
from triage_normalize import normalize_chief_complaint
from triage_scoring import candidate_scores

app = FastAPI(title="Dental ASR+TAIDE Service")
# asr_zh = 國語(Breeze-ASR-25), asr_tw = 台語(Breeze-ASR-26)，依 lang 選用。
# 預設兩個都常駐顯示卡；ASR_ON_DEMAND=1 時兩個平常放主記憶體，由 asr（OnDemandAsr）要用才搬上顯示卡。
_state = {"asr_zh": None, "asr_tw": None, "asr": None, "taide": None, "tok": None}
SKIP_ASR = os.environ.get("SKIP_ASR", "").lower() in ("1", "true", "yes")
# 單 GPU：序列化所有推理(分類+生成)，避免並發 model.generate 撞 VRAM/CUDA(尤其 16GB 餘裕小)。
_gpu_lock = threading.Lock()

LABEL_RE = re.compile(r"科別[：:]\s*(.+)")


def _load_asr_models(make):
    """回傳 (國語 ASR, 台語 ASR)。make(model_id) 負責實際載入。

    ASR_MODEL_ZH 和 ASR_MODEL_TW 設成同一個模型時只載一次、兩種語言共用：
    16GB 卡上 TAIDE + 兩個 Breeze-ASR 放不下，會被擠到主記憶體、分科慢 10 倍（2026-10-13 實測）。
    例：只用台語模型 → ASR_MODEL_ZH=MediaTek-Research/Breeze-ASR-26。
    """
    print("[startup] loading ASR(zh):", config.ASR_MODEL_ZH, flush=True)
    zh = make(config.ASR_MODEL_ZH)
    if config.ASR_MODEL_TW == config.ASR_MODEL_ZH:
        print("[startup] ASR(tw) 和 ASR(zh) 是同一個模型 → 共用，不重複載入", flush=True)
        return zh, zh
    print("[startup] loading ASR(tw):", config.ASR_MODEL_TW, flush=True)
    return zh, make(config.ASR_MODEL_TW)


# ── 載入進度（2026-12-07）──
# 以前模型在 startup 裡載完才開始收連線，載入中網頁問不到任何狀態。
# 現在 startup 只開一條背景執行緒去載，服務馬上收連線；/health 回報載到哪一步，
# 病人端首頁照這個顯示「準備中」並擋住送出。載完前其他端點一律 503（_require_ready）。
# phase：idle（startup 還沒跑）→ loading → ready／failed；只有 ready 才放行。
# step_idx：正在載第幾步（steps 的索引），前面的都載完了；載完設成 len(steps)。
_status_lock = threading.Lock()
_load_status = {"phase": "idle", "steps": (), "step_idx": -1, "error": None, "started_at": None}


def _set_status(**changes) -> None:
    global _load_status
    with _status_lock:
        _load_status = {**_load_status, **changes}


def _begin_step(key: str) -> None:
    """標記開始載入 key 這一步（前面的算完成）。key 不在 _load_steps 裡只印警告：進度顯示錯了不能擋住載模型。"""
    keys = [k for k, _ in _load_status["steps"]]
    if key not in keys:
        print(f"[startup] 載入進度：_load_steps 沒有「{key}」這一步，請補上", flush=True)
        return
    _set_status(step_idx=keys.index(key))


def _load_steps() -> tuple:
    """這次啟動要載哪幾步（key, 給人看的名字），順序同 _load_models。"""
    steps = []
    if not SKIP_ASR:
        steps.append(("asr", "語音辨識模型"))
    steps.append(("taide", "AI 分科模型（TAIDE）"))
    if config.ASR_ON_DEMAND and not SKIP_ASR:
        steps.append(("asr_gpu", "把語音模型放上顯示卡"))
    return tuple(steps)


def _load_progress() -> dict:
    """/health 的 loading 欄位：每一步是 done／running／pending。"""
    s = _load_status
    idx, started = s["step_idx"], s["started_at"]
    return {
        "phase": s["phase"],
        "steps": [
            {"key": k, "label": label,
             "state": "done" if i < idx else "running" if i == idx else "pending"}
            for i, (k, label) in enumerate(s["steps"])
        ],
        "elapsed_s": int(time.monotonic() - started) if started else 0,
        "error": s["error"],
    }


@app.middleware("http")
async def _require_ready(request, call_next):
    """模型還沒載完（或載入失敗）時，除了 /health 一律回 503，不讓請求碰到載一半的模型。
    寫成 middleware：以後加新端點不用記得擋。測試要自己把 phase 設成 ready（app/tests/conftest.py）。"""
    phase = _load_status["phase"]
    if phase != "ready" and request.url.path != "/health":
        detail = ("AI 模型載入失敗，請看 :8001 視窗的錯誤訊息" if phase == "failed"
                  else "AI 模型還在載入，請稍候")
        return JSONResponse(status_code=503, content={"detail": detail})
    return await call_next(request)


@app.on_event("startup")
def _start_loading():
    _set_status(phase="loading", steps=_load_steps(), step_idx=-1,
                error=None, started_at=time.monotonic())
    threading.Thread(target=_load_in_background, name="model-loader", daemon=True).start()


def _load_in_background():
    try:
        _load_models()
    except Exception as e:  # noqa: BLE001  # 失敗要讓網頁看得到（fail loud），不能默默一直「準備中」
        traceback.print_exc()
        _set_status(phase="failed", error=f"{type(e).__name__}: {e}")
        print("[startup] 模型載入失敗，服務不會就緒。請看上面的錯誤，修好後重開這個視窗。", flush=True)
        return
    _set_status(phase="ready", step_idx=len(_load_status["steps"]))


def _load_models():
    # ⚠️ TAIDE(Gemma-3)必須用 AutoProcessor + 兩段式 chat template，且 compute_dtype=bfloat16，
    #    與 scripts/inference_finetuned.py 的 causal_lm_processor 路徑一致；
    #    用 AutoTokenizer + 直接 apply_chat_template(return_tensors) 會導致空生成（立刻 EOS）。
    from transformers import pipeline, AutoProcessor, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    # SKIP_ASR=1：只載 TAIDE 分類（功能優先版/打字輸入），不載 Breeze ASR，
    #   省下 gated 模型下載與 VRAM。全版還原時不設此旗標即恢復雙語 ASR。
    if SKIP_ASR:
        print("[startup] SKIP_ASR set → 略過 Breeze ASR 載入（僅打字分類路徑）", flush=True)
    else:
        _begin_step("asr")
        # ASR_ON_DEMAND：先載到主記憶體，等 TAIDE 載完再把國語模型搬上顯示卡（載入尖峰比較低）。
        asr_device = "cpu" if config.ASR_ON_DEMAND else "cuda"
        _state["asr_zh"], _state["asr_tw"] = _load_asr_models(
            lambda model_id: pipeline(
                "automatic-speech-recognition", model=model_id,
                torch_dtype=torch.float16, device=asr_device,
            )
        )
        if config.ASR_ON_DEMAND:
            _state["asr"] = OnDemandAsr({"zh": _state["asr_zh"], "tw": _state["asr_tw"]})
        # 「有沒有人聲」的小模型第一次用才載入；先在這裡載好，免得第一位病人錄音時在 _gpu_lock 裡等它
        voice_activity.has_speech(np.zeros(voice_activity.SAMPLE_RATE, dtype=np.float32), voice_activity.SAMPLE_RATE)
    _begin_step("taide")
    print("[startup] loading TAIDE 4-bit + K+1 adapter", flush=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    m = AutoModelForCausalLM.from_pretrained(
        config.TAIDE_DIR, quantization_config=bnb,
        device_map={"": 0}, torch_dtype=torch.bfloat16,
    )
    _state["taide"] = PeftModel.from_pretrained(m, config.ADAPTER_DIR).eval()
    # 從 base 載 processor（adapter 目錄缺 preprocessor_config.json；chat template 兩者相同）
    _state["tok"] = AutoProcessor.from_pretrained(config.TAIDE_DIR)
    # 回收載入期間（尤其 TAIDE 4-bit dequant）的暫存記憶體，降低 reserved 佔用
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    if _state["asr"] is not None:
        _begin_step("asr_gpu")
        _state["asr"].get("zh")   # 預先把國語模型搬上去，第一位講國語的病人不用等切換
    print(f"[startup] ready. alloc={torch.cuda.memory_allocated()/1e9:.2f}GB "
          f"reserved={torch.cuda.memory_reserved()/1e9:.2f}GB", flush=True)


@app.get("/health")
async def health():   # async：只讀一個 dict，不用排 threadpool（顯示卡忙、執行緒都在等鎖時也要馬上回）
    # 以「整個載入程序跑完」為準：只看 _state 有沒有值的話，國語模型還沒搬上顯示卡
    # （ASR_ON_DEMAND 最後一步）就會先報 ok。
    progress = _load_progress()
    return {"ok": progress["phase"] == "ready", "skip_asr": SKIP_ASR, "loading": progress}


def _transcribe(wav_bytes: bytes, lang: str = "zh") -> str:
    # 呼叫端要持有 _gpu_lock：ASR_ON_DEMAND 時這裡可能切換語音模型（搬顯示卡記憶體）。
    # 正常情況下 gateway 已把音訊轉成 16k mono wav；但若有人直接打 /asr 或
    # /pipeline 丟進 webm/opus 等 soundfile 讀不了的格式，這裡多一層 ffmpeg fallback。
    try:
        audio, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
    except Exception:  # noqa: BLE001  # libsndfile 讀不懂的容器/編碼
        from audio_utils import to_wav16k_mono
        audio, sr = sf.read(io.BytesIO(to_wav16k_mono(wav_bytes)), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    # 沒聽到人聲就回空的：語音模型安靜時會自己編一句（見 voice_activity）。
    # 放在拿模型之前，安靜的錄音也不會害語音模型換來換去。
    if not voice_activity.has_speech(audio, sr):
        return ""
    if _state["asr"] is not None:
        asr = _state["asr"].get(lang)
    else:
        asr = _state["asr_tw"] if (lang or "zh").lower() == "tw" else _state["asr_zh"]
    out = asr({"raw": audio, "sampling_rate": sr}, return_timestamps=False)
    return (out.get("text") or "").strip()


# 排序候選：8 科 + OTHER。對每個候選算 label token 的 log-prob 後 softmax 排序，
# 取 top-2。做法對齊 scripts/inference_finetuned.py 的 predict_with_scores（proven）。
# ⚠️ 不把分數當「信心門檻」用（記憶證實 margin 不可靠）；僅用來排序、固定並列兩科由醫師定案。
CANDIDATES = LABELS + [OTHER_LABEL]


def _triage(text: str) -> dict:
    # 分診前剝除「該掛哪一科」這類詢問科別的 meta 語（確定性，見 triage_normalize）。
    # 只影響分類；呼叫端回傳的 transcript / 下游問診仍用病人原話。
    text = normalize_chief_complaint(text)
    # 9 個候選共用同一段 prompt，只跑一次 forward（tree attention，見 triage_scoring）。
    # 和 2026-10 之前「每個候選各跑一次完整 forward」數學上等價；實測 2.49 秒 → 0.26 秒，
    # 打分時額外 VRAM 1.47GB → 0.16GB（上游 reports/2026-09_kev_pointer/afast/AFAST.md）。
    scores = candidate_scores(_state["taide"], _state["tok"], text, SYSTEM_PROMPT_NEW, CANDIDATES)

    probs = torch.softmax(torch.tensor(scores, dtype=torch.float32), dim=0).tolist()
    ranked = sorted(zip(CANDIDATES, probs), key=lambda x: -x[1])
    top1 = ranked[0][0]
    is_other = (top1 == OTHER_LABEL)
    # top1 是科別時，第二可能取「排序中下一個非 OTHER 的科別」（兩個都是實際科別才對醫師有用）
    label2 = None
    if not is_other:
        for cat, _ in ranked[1:]:
            if cat != OTHER_LABEL:
                label2 = cat
                break
    return {
        "label": top1,
        "label2": label2,
        "is_other": is_other,
        "ranked": [(c, round(p * 100, 1)) for c, p in ranked[:3]],  # debug/log 用，不展示為信心
    }


class TriageReq(BaseModel):
    text: str


@app.post("/asr")
async def asr_ep(file: UploadFile = File(...), lang: str = Form("zh"), partial: bool = Form(False)):
    """partial=1：錄音中的即時字幕（GitHub #9），只是預覽——顯示卡在忙就回 busy、不排隊，
    免得拖慢別人的分科／寫病歷／正式辨識。錄完的正式辨識（partial=0）照舊排隊等。"""
    wav = await file.read()

    def _run():
        # 和 /pipeline 一樣在鎖內：切換語音模型會搬顯示卡記憶體，不能和分科／寫病歷同時進行。
        if not _gpu_lock.acquire(blocking=not partial):
            return None
        try:
            # 即時字幕也不為了自己換語言模型（另一台剛用過另一個語言），等正式辨識去換
            mgr = _state["asr"]
            if partial and mgr is not None and not mgr.partial_may_use(lang):
                return None
            text = _transcribe(wav, lang)
            gpu_cache.release_if_bloated()
            return text
        finally:
            _gpu_lock.release()

    text = await run_in_threadpool(_run)
    if text is None:
        return {"text": "", "busy": True}
    return {"text": text}


@app.post("/triage")
def triage_ep(req: TriageReq):
    with _gpu_lock:
        result = _triage(req.text)
        gpu_cache.release_if_bloated()   # 占住沒在用的太多才還（見 gpu_cache）
        return result


@app.post("/pipeline")
async def pipeline_ep(file: UploadFile = File(...), lang: str = Form("zh")):
    wav = await file.read()

    def _run():
        # 分診必須拿 _gpu_lock：/v1/chat/completions 在鎖內 disable_adapter()，
        # 不拿鎖的話語音分診可能剛好在 adapter 被關掉時打分，悄悄變成 base model 的判斷。
        # 放進 threadpool 等鎖，避免卡住 event loop（/health 等）。
        with _gpu_lock:
            text = _transcribe(wav, lang)
            # 沒聽到人聲就不分科：空主訴照樣會排出一科（gateway 看到沒有 label 會請病人再說一次）
            result = _triage(text) if text else {}
            gpu_cache.release_if_bloated()
            return text, result

    text, result = await run_in_threadpool(_run)
    result["text"] = text
    result["lang"] = (lang or "zh").lower()
    return result


# ── 生成端點（OpenAI 相容）：同一顆 TAIDE base 雙用 ──
# disable_adapter() → 用 base instruct 寫 HPI/時間軸（分類用 clf adapter，生成用 base）。
# gateway 的 generator 設 GEN_BASE_URL=http://<host>:8001/v1 即共用這顆 base，不需第二顆模型。
class ChatReq(BaseModel):
    messages: list
    temperature: float = 0.3
    max_tokens: int = 512
    model: str = "taide-base"
    stream: bool = False


@app.post("/v1/chat/completions")
def chat_completions(req: ChatReq):
    proc = _state["tok"]
    model = _state["taide"]
    prompt_text = proc.apply_chat_template(
        req.messages, tokenize=False, add_generation_prompt=True
    )
    if hasattr(proc, "tokenizer"):
        enc = proc(text=prompt_text, return_tensors="pt").to(model.device)
        decode = proc.tokenizer.decode
    else:
        enc = proc(prompt_text, return_tensors="pt").to(model.device)
        decode = proc.decode
    in_len = enc["input_ids"].shape[1]
    gen_kwargs = {"max_new_tokens": int(req.max_tokens or 512)}
    if req.temperature and req.temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=float(req.temperature))
    else:
        gen_kwargs["do_sample"] = False
    # 生成用 base instruct（停用分類 LoRA），與分類共用同一份 4-bit 權重
    # 單 GPU 序列化：避免與分類/其他生成並發撞 VRAM
    with _gpu_lock:
        with model.disable_adapter():
            with torch.no_grad():
                out = model.generate(**enc, **gen_kwargs)
        gpu_cache.release_if_bloated()
    text = decode(out[0][in_len:], skip_special_tokens=True).strip()
    return {
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text},
             "finish_reason": "stop"}
        ],
        "model": req.model,
    }
