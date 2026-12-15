# -*- coding: utf-8 -*-
"""問診後再分科（12/15 月報第 4 項）第 1 步：AI 扮病人，只看主訴，照 questions.yaml 一題一題作答。

    # 先開 TAIDE（.\\start.ps1），再從 repo 根用 venv_demo 執行：
    python scripts/post_interview_triage/simulate.py --split val
    python scripts/post_interview_triage/simulate.py --split test

- 題目怎麼出、下一題是哪題，全由線上同一支 `intake.question_flow.next_question` 決定（不另寫一份）。
- 扮病人的是 :8001 的 TAIDE base（停用分科 adapter），不知道正確科別。temperature 0，同一份題目重跑結果一樣。
- 有按鈕的題目要它從按鈕裡挑，挑不出來就照原話當成病人打的字（跟線上一樣）。
- 可中斷續跑：輸出檔裡已經有的 idx 跳過。
- ⚠ 這是模擬資料：只能拿來看「功能會跑、加了問診有沒有變差」，不能說「真的變準」。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "system" / "app"))  # 服務碼是扁平匯入

from intake.question_flow import next_question  # noqa: E402

DEFAULT_DIR = Path(os.environ.get("THESIS_DATA_ROOT", ".")) / "reports" / "2026-11-30_post_interview_triage"
CHAT_URL = "http://localhost:8001/v1/chat/completions"
MAX_QUESTIONS = 60          # 保險：題目樹最深也不到這個數，超過代表引擎卡住
YESNO_OPTIONS = ["有", "沒有"]  # 前端 yesno 題的兩顆鈕（app.js）
PUNCT = " 。，,.！!？?「」\n"
NEG_WORDS = {"無", "沒有", "都沒有", "皆無", "沒"}
NEG_OPTIONS = ("以上皆無", "沒有", "無")   # 複選題的「沒有」鈕，各題叫法不同

SYSTEM = """你在扮演一位到牙科看診的病人，正在回答報到時的問診問題。
你這次來看診的原因是：「{cc}」
規則：
1. 用病人的口吻回答，越短越好，不要解釋。
2. 跟上面這句話有關的問題（例如問你哪裡不舒服），照這句話回答；這句話沒提到的症狀，不要自己編出來。
3. 跟這句話無關的事（例如病史、用藥、旅遊），照一般人最常見的情況回答。"""


def _chat(messages: list[dict], max_tokens: int) -> str:
    body = json.dumps({"messages": messages, "temperature": 0, "max_tokens": max_tokens}).encode("utf-8")
    req = urllib.request.Request(CHAT_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)["choices"][0]["message"]["content"].strip()


def _options(item: dict) -> list[str]:
    if item["qtype"] == "yesno" and not item.get("options"):
        return YESNO_OPTIONS
    return list(item.get("options") or [])


def _instruction(item: dict, opts: list[str]) -> tuple[str, int]:
    if item["qtype"] == "yesno":
        return f"請只回答「{'」或「'.join(opts)}」其中一個。", 20
    if item["qtype"] == "multi" and opts:
        return f"請從這些選項中選（可以選多個，用「、」分開），只輸出選項文字：{'、'.join(opts)}", 40
    if opts:
        return f"可以直接選這些選項其中一個：{'、'.join(opts)}；或用一句話回答。", 60
    return "請用一句話回答。", 60


def first_line(raw: str) -> str:
    """TAIDE 有時會接著自問自答好幾題（「問：…答：…」），只留它對這一題的第一句。"""
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("問") and "答：" in line:
            line = line.split("答：", 1)[1]
        elif line.startswith("問"):
            continue
        return line.removeprefix("答：").strip()
    return ""


def parse_answer(item: dict, opts: list[str], raw: str) -> str:
    """把 AI 的回答轉成線上病人會送出的字串（按鈕原字；挑不出按鈕就照原話）。"""
    text = first_line(raw).strip(PUNCT)
    if not text:
        return raw.strip() or "不清楚"
    if item["qtype"] == "yesno":
        if text.startswith(("沒", "無")):
            return "沒有"
        if text.startswith("有"):
            return "有"
        return text
    if item["qtype"] == "multi" and opts:
        chosen = [o for o in opts if o in text]
        if chosen:
            return "、".join(chosen)
        if text in NEG_WORDS:
            neg = [o for o in NEG_OPTIONS if o in opts]
            if neg:
                return neg[0]
        return text
    return text   # 單選／開放題：按鈕原字或病人自己打的字，都照原樣送


def _ask(cc: str, qa: list[dict], question: str, max_tokens: int) -> str:
    """一般對話格式：前面的題目是 user、病人的答案是 assistant，輪流排（避免它自己接著編下一題）。"""
    msgs = [{"role": "system", "content": SYSTEM.format(cc=cc)}]
    for x in qa:
        msgs += [{"role": "user", "content": x["q"]}, {"role": "assistant", "content": x["a"]}]
    msgs.append({"role": "user", "content": question})
    return _chat(msgs, max_tokens)


def interview(cc: str) -> dict:
    answers: dict[str, str] = {}
    qa: list[dict] = []
    for _ in range(MAX_QUESTIONS):
        item = next_question(cc, answers)
        if item is None:
            return {"answers": answers, "qa": qa, "complete": True}
        opts = _options(item)
        instr, max_tokens = _instruction(item, opts)
        raw = _ask(cc, qa, f"{item['q']}\n{instr}", max_tokens)
        ans = parse_answer(item, opts, raw)
        # 只能按鈕、不能打字的題（yesno 與 type_button: false），答不出選項就再問一次
        must_pick = bool(opts) and (item["qtype"] == "yesno" or not item.get("type_button", True))
        retried = must_pick and ans not in opts
        if retried:
            raw = _ask(cc, qa, f"{item['q']}\n只能回答其中一個，不要說別的：{'、'.join(opts)}", 20)
            ans = parse_answer(item, opts, raw)
        answers[item["id"]] = ans
        qa.append({"id": item["id"], "section": item["section"], "q": item["q"], "a": ans, "raw": raw,
                   "retried": retried, "off_option": must_pick and ans not in opts})
    return {"answers": answers, "qa": qa, "complete": False}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 筆（試跑用）")
    args = ap.parse_args()

    items = [json.loads(x) for x in (args.dir / f"{args.split}_items.jsonl").read_text("utf-8").splitlines() if x]
    out_path = args.dir / f"{args.split}_interviews.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(x)["idx"] for x in out_path.read_text("utf-8").splitlines() if x}
    todo = [r for r in items if r["idx"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{args.split}: 共 {len(items)}，已做 {len(done)}，這次做 {len(todo)}", flush=True)

    t_all = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for n, r in enumerate(todo, 1):
            t0 = time.time()
            res = interview(r["input"])
            row = {**r, **res, "n_q": len(res["qa"]), "sec": round(time.time() - t0, 1)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if not res["complete"]:
                print(f"  ⚠ idx {r['idx']} 超過 {MAX_QUESTIONS} 題還沒問完", flush=True)
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t_all
                print(f"  {n}/{len(todo)}  平均 {el / n:.1f} 秒/人  已花 {el / 60:.1f} 分", flush=True)


if __name__ == "__main__":
    main()
