# -*- coding: utf-8 -*-
"""現病史（PI）編造測試：30 位模擬病人，用真的 TAIDE 跑完整流程，比較新舊版（GitHub #7）。

    # 先開 TAIDE（.\\start.ps1），再從 repo 根執行：
    python scripts/pi_eval.py                    # 新版（只改寫＋自我檢查）
    python scripts/pi_eval.py --pipeline legacy  # 原本的 7 要點版
    python scripts/pi_eval.py --pipeline both --out pi_eval.json

每份印出：用哪一套、結果（ok／sparse／self_check…）、花幾秒；--out 另存全文（含 AI 草稿與被點名的句子）。
有沒有編造要人一份一份對照答案看——這支只負責跑、不負責判斷。
2026-11-28 新版結果（人工逐份對照）：3 份答案太少直接程式組句（11/28 起擋下來的也不列點，改程式組句）；27 份 AI 草稿 10 份有錯，擋下 8 份
（關鍵詞 2、自我檢查 6），自我檢查另冤枉 4 份正確的；通過的 15 份裡 2 份有錯（把「左上」套到流血、
「張不太開」寫成「無法張開」）。每份 3～9 秒。同一批用舊版提示詞（沒有自我檢查）：14 份裡 4 份有編造。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))  # 服務碼是扁平匯入

from intake import generator  # noqa: E402
from intake.personas import PERSONAS  # noqa: E402
from intake.record import _hpi_qa  # noqa: E402

# 一年內來過、近期沒症狀：病史與其餘感控題都不問，只剩現病史
_RET = {"pmh_recent_visit": "有", "pmh_sex": "女性", "pmh_pregnancy": "以上皆無", "tocc_symptom": "沒有"}

SCENARIOS = [
    ("S1 牙痛典型", "右上的牙齒會抽痛", {
        "hpi_duration": "一週前", "pain_site": "右上", "pain_quality": "抽痛", "pain_episode": "一直痛",
        "pain_thermal": "喝熱的會比較痛", "pain_prevtx": "沒有"}),
    ("S2 牙痛全答很短", "牙齒痛", {
        "hpi_duration": "今天", "pain_site": "說不清楚", "pain_quality": "酸痛", "pain_episode": "幾秒",
        "pain_thermal": "沒有", "pain_aggravate": "沒有", "pain_prevtx": "沒有"}),
    ("S3 晚上痛到睡不著", "牙齒痛到睡不著", {
        "hpi_duration": "幾天前", "pain_site": "左下", "pain_quality": "抽痛、陣痛", "pain_episode": "一直痛",
        "pain_thermal": "沒有", "pain_aggravate": "躺下時", "pain_prevtx": "有做過(兩年前補過這顆)"}),
    ("S4 吃冰會酸", "吃冰的牙齒會酸", {
        "hpi_duration": "更久", "pain_site": "右下、左下", "pain_quality": "酸痛", "pain_episode": "幾秒",
        "pain_thermal": "吃冰的會酸", "pain_prevtx": "沒有"}),
    ("S5 又腫又痛", "牙齦腫起來而且很痛", {
        "hpi_duration": "幾天前", "swell_site": "左下", "swell_face": "沒有", "swell_fever": "沒有",
        "swell_trismus": "沒有", "swell_pain_episode": "一直痛", "swell_pain_thermal": "沒有",
        "swell_pain_aggravate": "咬東西時", "swell_prevtx": "沒有"}),
    ("S6 純腫", "牙齦腫腫的", {
        "hpi_duration": "一週前", "swell_site": "右上", "swell_face": "沒有", "swell_fever": "沒有",
        "swell_trismus": "沒有", "swell_prevtx": "有做過(上週洗牙)"}),
    ("S7 牙齦自己流血", "牙齦會自己流血", {
        "hpi_duration": "更久", "bleed_when": "會自己流血", "bleed_mobility": "有", "bleed_bite": "沒有",
        "bleed_prevtx": "沒有"}),
    ("S8 痛又流血", "牙齒痛又流血", {
        "hpi_duration": "一週前", "pain_site": "左上", "pain_quality": "刺痛", "pain_episode": "幾分鐘",
        "pain_thermal": "沒有", "pain_aggravate": "沒有", "pain_prevtx": "沒有",
        "bleed_when": "刷牙時", "bleed_mobility": "沒有", "bleed_bite": "沒有", "bleed_prevtx": "沒有"}),
    ("S9 假牙壞了", "假牙壞掉了", {
        "hpi_duration": "幾天前", "prosth_site": "上排門牙", "prosth_reason": "舊假牙斷掉", "prosth_other": "沒有"}),
    ("S10 想植牙＋旁邊牙痛", "缺牙想做植牙", {
        "hpi_duration": "更久", "prosth_site": "左下後牙", "prosth_reason": "蛀牙拔掉後一直沒補",
        "prosth_other": "旁邊的牙齒咬東西會痛"}),
    ("S11 拔智齒", "想拔智齒", {
        "hpi_duration": "一週前", "ext_tooth": "右下最後面的智齒", "ext_symptom": "會腫痛、容易卡食物",
        "ext_history": "有", "ext_history_detail": "流血比較久", "ext_anesthesia": "沒有"}),
    ("S12 矯正要拔牙", "矯正醫師叫我來拔牙", {
        "hpi_duration": "今天", "ext_tooth": "上排兩顆小臼齒", "ext_symptom": "沒有", "ext_history": "沒有",
        "ext_anesthesia": "沒有"}),
    ("S13 老人記不清楚", "牙齒痛，記不太清楚", {
        "hpi_duration": "更久", "pain_site": "說不清楚", "pain_quality": "不清楚", "pain_episode": "不知道",
        "pain_thermal": "不清楚", "pain_aggravate": "不知道", "pain_prevtx": "忘記了"}),
    ("S14 語音長句", "我那個左邊下面的牙齒最近吃東西都會痛啦", {
        "hpi_duration": "大概三四天前開始的吧", "pain_site": "左下", "pain_quality": "就是咬下去會痛，刺刺的",
        "pain_episode": "咬的時候痛一下，不咬就還好", "pain_thermal": "冰的不會，熱的也不會",
        "pain_aggravate": "咬硬的東西", "pain_prevtx": "之前那顆有抽過神經，好幾年前了"}),
    ("S18 刷牙時會酸", "刷牙的時候牙齒會酸", {
        "hpi_duration": "一週前", "pain_site": "左上", "pain_quality": "酸痛", "pain_episode": "幾秒",
        "pain_thermal": "喝冰水會酸", "pain_prevtx": "沒有"}),
    ("S19 吃止痛藥", "牙齒痛，吃止痛藥才會好一點", {
        "hpi_duration": "幾天前", "pain_site": "右下", "pain_quality": "抽痛", "pain_episode": "幾分鐘",
        "pain_thermal": "沒有", "pain_aggravate": "晚上睡覺時", "pain_prevtx": "有做過(自己吃止痛藥)"}),
    ("S20 臉腫發燒", "臉腫起來還發燒", {
        "hpi_duration": "幾天前", "swell_site": "右下", "swell_face": "有", "swell_fever": "有，昨天38度",
        "swell_trismus": "有，張不太開", "swell_prevtx": "沒有"}),
    ("S21 牙齦腫痛", "牙齦腫痛", {
        "hpi_duration": "今天", "swell_site": "左上", "swell_face": "沒有", "swell_fever": "沒有",
        "swell_trismus": "沒有", "swell_pain_episode": "幾分鐘", "swell_pain_thermal": "喝熱的會更痛",
        "swell_prevtx": "沒有"}),
    ("S22 流血又會搖", "牙齦流血、牙齒會搖", {
        "hpi_duration": "更久", "bleed_when": "刷牙時", "bleed_mobility": "有，下排門牙",
        "bleed_bite": "有，咬起來怪怪的", "bleed_prevtx": "有做過(半年前洗牙)"}),
    ("S23 吃硬的流血", "吃東西牙齦會流血", {
        "hpi_duration": "一週前", "bleed_when": "其他(吃硬的東西時)", "bleed_mobility": "沒有",
        "bleed_bite": "沒有", "bleed_prevtx": "沒有"}),
    ("S25 想植牙", "想做植牙", {
        "hpi_duration": "更久", "prosth_site": "右上後牙", "prosth_reason": "牙齒斷掉拔掉了", "prosth_other": "沒有"}),
    ("S27 智齒痛想拔", "智齒痛想拔掉", {
        "hpi_duration": "幾天前", "pain_site": "右下", "pain_quality": "抽痛", "pain_episode": "一直痛",
        "pain_thermal": "沒有", "pain_aggravate": "咬東西時", "pain_prevtx": "沒有",
        "ext_tooth": "右下智齒", "ext_symptom": "會痛", "ext_history": "沒有", "ext_anesthesia": "沒有"}),
    ("S28 語音口語流血", "我刷牙的時候牙齦都會流血啊", {
        "hpi_duration": "差不多一個月了吧", "bleed_when": "刷牙的時候會，有時候吃蘋果也會",
        "bleed_mobility": "好像沒有", "bleed_bite": "沒有欸", "bleed_prevtx": "很久以前洗過牙啦"}),
    ("S29 不痛但怪怪的", "牙齒不會痛但是咬東西怪怪的", {
        "hpi_duration": "一週前", "pain_site": "左下", "pain_quality": "其他(不是痛，是怪怪的)",
        "pain_episode": "咬的時候", "pain_thermal": "沒有", "pain_aggravate": "咬東西時", "pain_prevtx": "沒有"}),
    # 答案 3 題以下：新版不叫 AI，直接程式組句
    ("S30 口臭（3 題）", "口臭", {
        "hpi_duration": "更久", "other_symptom": "口臭，刷牙也沒用", "other_more": "很在意別人的眼光"}),
    ("S31 006＋持續多久（3 題）", "智齒不舒服", {
        "hpi_duration": "一週前", "other_symptom": "牙齦容易流血", "other_more": "害怕看牙"}),
    ("S32 洗牙（1 題）", "洗牙/檢查", {
        "hpi_duration": "沒有不舒服", "other_symptom": "想要洗牙", "other_more": "沒有"}),
]


def cases() -> list[tuple[str, str, list[dict]]]:
    out = [(name, chief, _hpi_qa(chief, {**_RET, **answers})) for name, chief, answers in SCENARIOS]
    out += [(f"S{15 + i} 範例 {p['name']}", p["chief_complaint"], _hpi_qa(p["chief_complaint"], p["answers"]))
            for i, p in enumerate(PERSONAS)]
    return out


def run(pipeline: str) -> list[dict]:
    os.environ["PI_PIPELINE"] = pipeline
    rows = []
    for name, chief, qa in cases():
        t0 = time.monotonic()
        res = generator.safe_generate_hpi(chief, qa)
        sec = round(time.monotonic() - t0, 1)
        rows.append({"name": name, "chief": chief, "qa": qa, "sec": sec, **res})
        print(f"[{pipeline}] {name}: {res.get('reason', 'ok')}  {sec}s", flush=True)
    counts = Counter(r.get("reason", "ok") for r in rows)
    print(f"[{pipeline}] 合計 {len(rows)} 份：" + "、".join(f"{k} {v}" for k, v in counts.items()), flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pipeline", choices=[*generator.PI_PIPELINES, "both"], default=generator.PI_PIPELINES[0])
    ap.add_argument("--out", help="全文另存成 JSON（含 AI 草稿與被點名的句子）")
    args = ap.parse_args()
    pipelines = generator.PI_PIPELINES if args.pipeline == "both" else (args.pipeline,)
    result = {p: run(p) for p in pipelines}
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
