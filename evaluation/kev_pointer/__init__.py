"""Kev 式 pointer head 對照實驗（交接單 2026-09-23、開跑前研究 2026-10-07）。

只做實驗，不動線上服務碼。scripts/ 底下的共用模組用扁平匯入（data_utils、eval_kplus1、
inference_finetuned…），所以這裡先把 scripts/ 放進 sys.path，跟上游其他腳本同一個慣例。
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
