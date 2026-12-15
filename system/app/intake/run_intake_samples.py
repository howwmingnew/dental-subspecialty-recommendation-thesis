# -*- coding: utf-8 -*-
"""用 3 個 persona 跑「stepper 模擬作答 → assemble_record」全鏈，輸出 HTML 供人工比對。
LLM 端點未起時會自動 degrade（fail loud），仍可驗證版型與規則區塊。"""
from pathlib import Path
from . import personas
from .question_flow import next_question
from .record import assemble_record

OUT = Path("samples_html"); OUT.mkdir(exist_ok=True)

for p in personas.PERSONAS:
    chief = p["chief_complaint"]
    triage = {"label": p["specialty"], "label2": ""}
    answers = {}
    # 模擬 stepper：依 next_question 逐題，從 persona.answers 取對應 id 的答案
    while True:
        q = next_question(chief, answers)
        if not q:
            break
        answers[q["id"]] = p["answers"].get(q["id"], "沒有")
    res = assemble_record(chief, triage, answers)
    fp = OUT / f"{p['name']}.html"
    fp.write_text(res["html"], encoding="utf-8")
    print("wrote", fp)
