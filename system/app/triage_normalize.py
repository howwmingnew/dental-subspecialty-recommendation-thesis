# -*- coding: utf-8 -*-
"""分診前的確定性輸入正規化。

問題：分診模型是對「整句話的意圖」算機率（見 asr_taide_service._triage），
      而不是抽取症狀關鍵字。使用者若在症狀後接「該掛哪一科」這類 meta 問句，
      句中的掛號/看診語氣會與「一般行政/櫃檯事務」類別對撞，把 Top-1 從症狀
      科別翻成一般行政。實測（2026-07-07，K+1 clean-seed-201-best-acc）：
        「牙齒痛」          → 牙髓病科
        「牙齒痛該掛哪一科」→ 一般行政/櫃檯事務

對策（本檔）：分診前把「（要/該）（掛/看）哪一科」這種**詢問科別的 meta 語**
      剝掉，只留症狀本身再送模型。純確定性字串處理，不動模型、不做語意猜測。

守門原則（避免過度清洗）：
  - 只剝「[哪那]…科」這種**明確在問要看哪一科**的問句（必含「哪/那」＋「科」）。
  - **不剝** 單獨的「掛號 / 看診 / 我要掛號」等真正行政請求——那本來就該歸
    一般行政/櫃檯事務。靠「必含 哪/那 ＋ 科」這個條件與症狀 meta 問句區隔。
  - 剝完若變空、或已無任何中文字，**退回原字串**（絕不送空字串給模型）。
  - 句首「請問／我想問」這類填充詞，**只在同一句有「哪…科」問句時**才一起剝；
    其他句子原封不動（2026-10-12 修正，見 normalize_chief_complaint 內註解）。

只顯示/病歷仍用病人原話——正規化只作用於分診分類，呼叫端不改回傳的 transcript。
"""
from __future__ import annotations

import re

# 句首填充問句詞：請問 / 想請問 / 我想問 …（僅句首剝除）
_LEAD_FILLER = re.compile(
    r"^(?:請問|想請問|我想請?問|想問(?:一下)?|請教|麻煩(?:問)?一下)[，,、:：\s]*"
)

# 「（要/該）（掛/看）哪(一)(個)科(別)」——詢問科別的 meta 語。
# 關鍵守門：必含「哪/那」且以「科」收尾，故不會誤傷單獨的「掛號」等行政請求。
_DEPT_QUESTION = re.compile(
    r"(?:請問|想知道|不知道|該|要|想|想要|應該|需要|可以)*\s*"
    r"(?:去|到)?\s*(?:掛號?|看診?|就診|就醫|求診|給)?\s*"
    r"[哪那]\s*一?\s*(?:個|間)?\s*科(?:別)?"
)

# 剝除後殘留在頭尾的標點與語尾助詞（不碰句中內容）
_EDGE_LEAD = re.compile(r"^[\s，,。、；;：:？?！!…．\-]+")
_EDGE_TRAIL = re.compile(r"[\s，,。、；;：:？?！!…．呢嗎吗啊呀喔哦耶囉喇吧\-]+$")

_HAS_CJK = re.compile(r"[一-鿿]")


def normalize_chief_complaint(text: str) -> str:
    """剝除詢問科別的 meta 語，回傳純症狀主訴。

    無可剝，或剝除後變空/無中文字時，回傳原字串（trim 後）。
    """
    original = (text or "").strip()
    if not original:
        return text or ""

    # 沒有「哪…科」問句 → 原封不動，包括「我想問…？」「請問…嗎」這類一般問題
    # （不清填充詞、不清尾字，也避免誤傷「…要掛號嗎」這類正常句）。
    # 2026-10-12 修正：以前填充詞對每一句都剝，剝過又連帶清掉句尾問號；K+1 adapter
    # 訓練時看的是原文，這種輸入是分布外。val 166 上三顆 seed 都因此變差，多判成 OTHER
    # （一般行政問句被剝掉開頭後改判成 OTHER）。
    if not _DEPT_QUESTION.search(original):
        return original

    s = _DEPT_QUESTION.sub("", _LEAD_FILLER.sub("", original))
    s = re.sub(r"\s{2,}", " ", s)

    # 反覆剝頭尾殘渣直到穩定
    prev = None
    while prev != s:
        prev = s
        s = _EDGE_TRAIL.sub("", _EDGE_LEAD.sub("", s)).strip()

    # 退回原字串：剝空、或剝到沒有任何中文字（過度清洗保護）
    if not s or not _HAS_CJK.search(s):
        return original
    return s
