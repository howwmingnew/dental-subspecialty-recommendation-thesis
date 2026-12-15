# -*- coding: utf-8 -*-
"""把 data/test.jsonl 的 142 則主訴（只取 input，不給答案）組成網頁版 AI 用的批次提示詞。

兩組（論文正文兩組都要寫）：
- 有說明（預設，2026-11-25）：線上系統的 K+1 系統提示（dental-triage-system/app/prompts.py 的
  SYSTEM_PROMPT_NEW：各科關鍵字＋分流原則＋OTHER 定義）＋ 批次作答說明 → prompts/part{1,2}.txt
- 沒有說明（--noguide，2026-12-08）：第一行角色說明一字不改，關鍵字、分流原則、OTHER 的例子都拿掉，
  只列 8 個科名（照說明版的順序）＋「OTHER：不屬於上述八個科別」→ prompts_noguide/part{1,2}.txt
批次作答說明兩組相同。分兩份（各 71 題），每份開一個新的對話視窗貼上。
用法（從本資料夾執行）：python build_prompts.py [--noguide]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
APP = REPO / "system" / "app"
sys.path.insert(0, str(APP))
from prompts import LABELS, SYSTEM_PROMPT_NEW  # noqa: E402

CHUNK = 71
INSTRUCTION = """
---
以下有 {n} 則病患描述（編號 {a}–{b}）。請每一則各自獨立判斷，不要互相參考，也不要上網查詢。
每一則依可能性列出最可能的兩個科別，科別名稱必須從上面 8 個科別或 OTHER 中選、照原字抄寫。
只輸出下面格式，一則一行，共 {n} 行，不要任何解釋或其他文字：
編號|第一科別|第二科別
"""

def noguide_prompt():
    # 科名照說明版裡「科名：關鍵字」那幾行的順序列（兩組只差說明內容）；說明版改順序這裡會跟著變
    guide_order = sorted(LABELS, key=lambda label: SYSTEM_PROMPT_NEW.index(f"\n{label}："))
    first_line = SYSTEM_PROMPT_NEW.splitlines()[0]
    assert first_line.startswith("你是台灣牙科醫院的分診助理"), first_line
    return (first_line + "\n\n可選的科別：\n" + "\n".join(guide_order)
            + "\nOTHER：不屬於上述八個科別。")


def main():
    noguide = "--noguide" in sys.argv[1:]
    system = noguide_prompt() if noguide else SYSTEM_PROMPT_NEW
    out_dir = HERE / ("prompts_noguide" if noguide else "prompts")
    out_dir.mkdir(exist_ok=True)

    rows = [json.loads(l) for l in open(REPO / "data/test.jsonl", encoding="utf-8") if l.strip()]
    assert len(rows) == 142, len(rows)
    for r in rows:
        assert "\n" not in r["input"] and "|" not in r["input"], r["input"]
    for part, start in enumerate(range(0, len(rows), CHUNK), 1):
        chunk = rows[start:start + CHUNK]
        a, b = start + 1, start + len(chunk)
        lines = [f"{i}. {r['input']}" for i, r in enumerate(chunk, a)]
        text = system + INSTRUCTION.format(n=len(chunk), a=a, b=b) + "\n" + "\n".join(lines) + "\n"
        out = out_dir / f"part{part}.txt"
        out.write_text(text, encoding="utf-8")
        print(out.relative_to(HERE), a, b, len(text), "chars")


if __name__ == "__main__":
    main()
