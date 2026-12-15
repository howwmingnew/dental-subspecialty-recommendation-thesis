"""直接從下游 dental-triage-system/app 載入線上用的 normalize 與 prompt，不另抄一份。

A 臂要「跟線上一模一樣」，抄一份會漂移；改成依路徑載入，並把檔案 sha256 記進輸出。
路徑可用環境變數 DENTAL_TRIAGE_APP_DIR 覆蓋。
"""
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

DOWNSTREAM_APP = Path(os.environ.get("DENTAL_TRIAGE_APP_DIR") or Path(__file__).resolve().parents[2] / "system" / "app")


def _load(name):
    path = DOWNSTREAM_APP / f"{name}.py"
    if not path.exists():
        raise FileNotFoundError(f"找不到線上程式 {path}（可設 DENTAL_TRIAGE_APP_DIR）")
    spec = importlib.util.spec_from_file_location(f"_live_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    # 先登記進 sys.modules：dataclass 搭配 from __future__ import annotations 要靠它解析型別
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_live_prompts():
    return _load("prompts")


def load_live_normalize():
    return _load("triage_normalize").normalize_chief_complaint


def load_live_scoring():
    """線上 _triage 的打分段（2026-10-12 起：9 候選共用 prompt、一次 forward，即 A-fast）。"""
    return _load("triage_scoring")


def candidates():
    p = load_live_prompts()
    return p.LABELS + [p.OTHER_LABEL]


def fingerprint():
    """線上相關檔案的 sha256，寫進每份輸出，事後可追溯當時用的是哪一版。"""
    names = ("prompts.py", "triage_normalize.py", "triage_scoring.py", "asr_taide_service.py")
    return {n: hashlib.sha256((DOWNSTREAM_APP / n).read_bytes()).hexdigest() for n in names}
