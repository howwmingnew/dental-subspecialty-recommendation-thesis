# -*- coding: utf-8 -*-
"""集中設定，全部可用環境變數覆蓋。預設值對應 2026-06-12 雲端 pod 的路徑。"""
import os

# ── 模型路徑/名稱 ──
# 兩個 ASR 同時載入，前端用 radio 以 lang=zh/tw 即時切換（各 ~3GB，48GB 放得下）。
ASR_MODEL_ZH = os.environ.get("ASR_MODEL_ZH", "MediaTek-Research/Breeze-ASR-25")  # 國語/中英
ASR_MODEL_TW = os.environ.get("ASR_MODEL_TW", "MediaTek-Research/Breeze-ASR-26")  # 台語
ASR_MODEL    = os.environ.get("ASR_MODEL", ASR_MODEL_ZH)  # 向後相容（單一模型情境）
# 1＝國語、台語語音模型平常放主記憶體，要用哪個才搬上顯示卡（16GB 卡兩個常駐放不下，見 asr_on_demand.py）。
# 不設＝兩個都常駐顯示卡（大卡用，切換不用等）。start.ps1 -Voice 預設設成 1。
ASR_ON_DEMAND = os.environ.get("ASR_ON_DEMAND", "").lower() in ("1", "true", "yes")
TAIDE_DIR   = os.environ.get("TAIDE_DIR", "/root/vram_test/taide_model")       # 本地 base（避開 HF cache 殘檔）
ADAPTER_DIR = os.environ.get("ADAPTER_DIR", "/root/vram_test/adapter_kplus1")  # K+1 LoRA adapter

# OTHER（非牙科）時畫面顯示的引導。語音回覆是預錄音檔，講稿見 reply_audio.py。
REJECT_DISPLAY_TEXT = os.environ.get(
    "REJECT_DISPLAY_TEXT",
    "這個問題我幫不太上忙，但只要是牙齒或口腔的狀況，我都很樂意了解。"
    "可以描述一下您現在的感覺嗎？像是會痛、會酸、還是有腫起來。",
)

# ── 服務埠 ──
ASR_TAIDE_PORT = int(os.environ.get("ASR_TAIDE_PORT", "8001"))
GATEWAY_PORT   = int(os.environ.get("GATEWAY_PORT", "8000"))
ASR_TAIDE_URL  = os.environ.get("ASR_TAIDE_URL", f"http://127.0.0.1:{ASR_TAIDE_PORT}")

# ── 推理參數 ──
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "30"))
# ⚠️ 監控考量：48GB 不缺記憶體時建議「不開」expandable_segments（會讓 nvidia-smi 失準）。
#    真要在小卡上省碎片才設 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True。


def triage_blind() -> bool:
    """研究盲測模式（TRIAGE_BLIND=1/true/yes）：AI 科別建議不給病人、不進醫師看的病歷，
    只留在研究端（tracking DB）。每次呼叫才讀環境變數（比照 feedback/store.py，不快取成
    模組常數，測試才能 monkeypatch）。"""
    return os.environ.get("TRIAGE_BLIND", "").strip().lower() in ("1", "true", "yes")


def study_id_enabled() -> bool:
    """收案模式（STUDY_ID_ENABLED=1/true/yes）：首頁多一格「研究編號」，研究人員在問診前輸入，
    AI 分科結果才能和同一位病人的醫師參考判定配對。start.ps1 -StudyId 或 -Blind 會打開。
    每次呼叫才讀環境變數（同 triage_blind）。"""
    return os.environ.get("STUDY_ID_ENABLED", "").strip().lower() in ("1", "true", "yes")
