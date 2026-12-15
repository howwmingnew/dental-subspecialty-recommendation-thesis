# -*- coding: utf-8 -*-
r"""build_timeline 規則測試：時間詞抽取（含中文數字/模糊詞）+ 由遠至近排序 +
掃描範圍限縮 + 「時間軸不可只剩本次」保底規則。

沿革：
1. `_norm_zh_numbers` 會把「一個星期前」轉成「1個星期前」，但舊版
   `(\d+)\s*星期前?` pattern 不容許中間的「個」字，比對失敗 → 抽不到任何
   時間節點，時間軸只剩「本次」孤點。
   修復：週／星期／禮拜 pattern 補上 `個?`。
2. 「幾天前」「前陣子」等病人常用的模糊時間詞完全沒有對應 pattern，同樣
   完全抽不到節點。
   修復：新增模糊時間 pattern（幾天前/幾週前/幾個月前/前陣子 → 概略詞節點）。
3. 保底：掃完所有 pattern 後 nodes 仍為空，插入「時間不詳」節點。

醫師 2026-08-12 回饋（本檔隨之更新）：
4. 時間軸左至右應「由遠至近」，不是原本的「pattern 清單先後」→「抽取先後」。
   節點依「距今約幾天」的權重由大到小排序，_VISIT_NODE（本次）固定最後。
5. 超過 2 個節點時保留「最遠 + 最近」，不是前兩個。
6. 掃描範圍限縮為「主訴 + HPI 段答案」：PMH／TOCC 段的自由文字常帶時間詞
   （例如 TOCC 群聚史「上禮拜我孫子感冒發燒」），但那不是本次牙科病程的
   時間，不得混進病程時間軸。

⚠ 本檔測試一律使用 docs/questions.yaml 裡真實存在的 HPI 題目 id 當 answers
的 key（而非任意字串），因為 build_timeline 現在只掃 HPI 段答案（見第 6 點）；
下方選用 hpi_duration（2026-11-26 起每種主訴共用的「持續多久」）純粹是「這題本來就是問發作時間」，
語意上最貼近測試文字，內容本身不代表通過真實決策樹驗證。
"""
from __future__ import annotations

from intake.rules import build_timeline

_VISIT_NODE = {"when": "本次", "event": "來院就診", "desc": "本次至醫院求診"}


def test_one_week_ago_zh_numeral_produces_time_node():
    """「一個星期前」須能正確抽出時間節點（根因：星期 pattern 缺 個? 導致比對失敗）。"""
    timeline = build_timeline("牙齒痛", {"hpi_duration": "一個星期前開始出現疼痛"})
    assert len(timeline) == 2
    assert timeline[0]["when"] == "1星期前"
    assert timeline[-1] == _VISIT_NODE


def test_vague_days_ago_produces_fallback_label_node():
    """「幾天前」等模糊詞須產生「數天前」節點，而非完全抽不到。"""
    timeline = build_timeline("牙齒痛", {"hpi_duration": "牙齒痛好像幾天前開始的"})
    assert len(timeline) == 2
    assert timeline[0]["when"] == "數天前"
    assert timeline[-1] == _VISIT_NODE


def test_no_time_words_falls_back_to_unknown_time_node():
    """完全沒有時間詞時，須保底插入「時間不詳」節點，時間軸不可只剩「本次」孤點。"""
    timeline = build_timeline("牙齒痛", {"pain_quality": "不會痛到不能吃東西"})
    assert len(timeline) == 2
    assert timeline[0]["when"] == "時間不詳"
    assert "確切時間不詳" in timeline[0]["desc"]
    assert timeline[-1] == _VISIT_NODE


def test_timeline_always_ends_with_visit_node():
    """任何情境下時間軸最後一節點都固定是「本次就診」，且至少有 2 個節點。"""
    cases = [
        ("", {}),
        ("牙齒痛", {"hpi_duration": "一個星期前開始出現疼痛"}),
        ("牙齒痛", {"hpi_duration": "牙齒痛好像幾天前開始的"}),
        ("牙齒痛", {"pain_quality": "不會痛到不能吃東西"}),
    ]
    for chief, answers in cases:
        timeline = build_timeline(chief, answers)
        assert len(timeline) >= 2
        assert timeline[-1] == _VISIT_NODE


def test_week_zh_counter_pattern_consistent_across_zhou_star_qi_li_bai():
    """週／星期／禮拜三種說法皆須容許中間的「個」字，維持一致行為（不留下只有禮拜有 個? 的落差）。"""
    phrases = {
        "兩個星期前開始腫": "2星期前",
        "兩個禮拜前開始腫": "2禮拜前",
        "兩個週前開始腫": "2週前",
        "兩週前開始腫": "2週前",  # 無「個」也要能比對到（前? / 個? 皆為可選）
    }
    for phrase, expected_when in phrases.items():
        timeline = build_timeline("牙齦腫脹", {"hpi_duration": phrase})
        assert timeline[0]["when"] == expected_when, phrase


# ── 醫師 2026-08-12：由遠至近排序 ──────────────────────────────────────

def test_time_nodes_sorted_far_to_near_regardless_of_extraction_order():
    """時間軸節點須依權重（距今約幾天）由遠至近排序，不是依 pattern 抽取順序。

    刻意挑選「先抽到的詞反而比較近、後抽到的詞反而比較遠」的文字（day pattern
    排在 _TIME_PATTERNS 清單最前面、禮拜 pattern 排在後面，抽取順序會是
    3天前 → 1禮拜前），驗證輸出真的被排序翻轉成遠→近，而不是恰好順序正確。
    """
    timeline = build_timeline("牙齒痛", {"hpi_duration": "3天前開始痛，一個禮拜前也曾經痛過一次"})
    assert len(timeline) == 3
    assert timeline[0]["when"] == "1禮拜前"  # 遠（權重 7）
    assert timeline[1]["when"] == "3天前"    # 近（權重 3）
    assert timeline[-1] == _VISIT_NODE


def test_more_than_two_nodes_keep_farthest_and_nearest_only():
    """超過 2 個節點時保留「最遠 + 最近」，不是前 2 個（醫師確認的取捨）。

    三個時間詞「1個月前(30)／1星期前(7)／最近(3)」裡，中間權重(7)的「1星期前」
    須被捨棄，只留最遠(30)的「1個月前」與最近(3)的「最近」。
    """
    timeline = build_timeline(
        "牙齒痛",
        {"hpi_duration": "一個月前開始痛，一個星期前變得更嚴重，最近幾乎每天都痛"},
    )
    assert len(timeline) == 3
    assert timeline[0]["when"] == "1個月前"  # 最遠
    assert timeline[1]["when"] == "最近"      # 最近（權重 3 < 「1星期前」的 7）
    assert timeline[-1] == _VISIT_NODE


# ── 醫師 2026-08-12：掃描範圍限縮於主訴 + HPI 段 ──────────────────────

def test_tocc_and_pmh_time_words_do_not_pollute_timeline():
    """TOCC／PMH 答案裡的時間詞不得進入病程時間軸（只掃主訴 + HPI 段）。

    範例取自醫師回饋原文：TOCC 群聚史「上禮拜我孫子感冒發燒」不是本次牙科
    病程的時間，PMH 傳染病史細節裡的時間詞同理，皆不應出現在時間軸。
    """
    answers = {
        "tocc_cluster": "有",
        "tocc_cluster_detail": "上禮拜我孫子感冒發燒",
        "pmh_recent_visit": "沒有",
        "pmh_infectious": "B肝",
        "pmh_infectious_detail": "三個月前檢查出來的，目前有在追蹤",
        "hpi_duration": "兩天前開始痛",
    }
    timeline = build_timeline("牙齒痛", answers)
    assert len(timeline) == 2
    assert timeline[0]["when"] == "2天前"  # 僅 HPI 段的「兩天前」
    assert timeline[-1] == _VISIT_NODE


# ── 「持續時長」口語（句中沒有「前」字）──────────────────────────────
# 根因：病人很常用「痛了快一個月」「痛了三天」描述發病時間，但所有 pattern 都
# 要求「前」字，導致抽不到任何時間節點、時間軸落到「時間不詳」（P1 樣本病歷即
# 為此情形）。臨床上「痛了三天」＝三天前開始痛，故換算成同格式的時間點 label。

def test_duration_phrases_without_qian_produce_time_node():
    """「痛了快一個月／痛了三天／這樣兩個禮拜了」須抽得到節點，不可落到「時間不詳」。"""
    cases = {
        "大概一個月了": "1個月前",
        "痛了快一個月": "1個月前",
        "痛了三天": "3天前",
        "痛了幾天": "數天前",
        "這樣兩個禮拜了": "2禮拜前",
        "痛了一年多": "1年前",
    }
    for phrase, expected in cases.items():
        timeline = build_timeline("牙齒痛", {"hpi_duration": phrase})
        assert timeline[0]["when"] == expected, phrase
        assert timeline[-1] == _VISIT_NODE


def test_duration_and_explicit_timepoint_same_unit_dedup_to_one_node():
    """「一個禮拜前開始、已經痛了一個禮拜」講的是同一件事，只能有一個節點。

    時長 pattern 刻意產生與明確時間點 pattern **相同的 label**，靠 seen_labels
    去重；若時長改用別的字面（例如統一成「1週前」），這裡就會冒出兩個權重相同、
    語意重複的節點。
    """
    timeline = build_timeline("牙齒痛", {"hpi_duration": "一個禮拜前開始，已經痛了一個禮拜"})
    assert len(timeline) == 2
    assert timeline[0]["when"] == "1禮拜前"


def test_duration_pattern_does_not_misfire_on_frequency_or_year_or_minutes():
    """時長 pattern 不可誤讀頻率副詞、年份與「分鐘」。

    「一天到晚」「三天兩頭」是頻率不是時長；「2026年」是年份，若被讀成
    「26年前」會在時間軸上生出一個荒謬的節點；「三分鐘」單位是分鐘。
    以上皆應維持「時間不詳」。
    """
    for phrase in ("一天到晚都在痛", "三天兩頭就痛", "2026年開始的", "每次痛三分鐘"):
        timeline = build_timeline("牙齒痛", {"hpi_duration": phrase})
        assert timeline[0]["when"] == "時間不詳", phrase


def test_duration_mixed_with_explicit_timepoint_sorted_far_to_near():
    """明確時間點與時長混用時，仍依遠→近排序。"""
    timeline = build_timeline(
        "牙齒痛", {"hpi_duration": "一個月前開始痛，現在已經痛了三天特別厲害"},
    )
    assert [n["when"] for n in timeline] == ["1個月前", "3天前", "本次"]
