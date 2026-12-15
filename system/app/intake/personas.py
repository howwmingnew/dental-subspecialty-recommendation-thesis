# -*- coding: utf-8 -*-
"""模擬病人答案集（純文字原型用，先產範例病歷給醫師看格式）。

每個 persona：
  chief_complaint —— 主訴（分科流程已取得的病人原話）
  specialty       —— 既有分類器判出的科別（這裡先寫死，正式版接 asr_taide_service）
  answers         —— {question_id: 病人回答}（id 對應 question_flow.py）

刻意設計成 PMH 深淺不同，用來驗證決策樹的分支/跳題（2026-08-12 醫師修正病歷摘要後更新）：
  P1 答「一年內有至嘉基牙科就診」→ 示範**整段病史跳過**這條新路徑（pmh_recent_visit
     on_negative 底下的病史題組完全不展開，只問性別 + TOCC + HPI）。
  P2 答「一年內沒有至嘉基牙科就診」→ 展開完整病史題組，但 pmh_systemic 選「沒有」
     （→ 跳過 pmh_meds/pmh_anticoag 子題），其餘病史題(含新增的免疫/癌症/菸酒檳榔)皆答「無」。
  P3 同樣走「沒有」展開完整病史，但示範**最深**的分支：多重系統性疾病(→追問常規用藥/
     抗凝血藥)、骨鬆、藥物過敏、B 肝帶原(→追問傳染病細節)、免疫性疾病、癌症病史
     (→追問癌症細節)、菸酒複選皆有。

TOCC 感控段亦刻意深淺不同，用來驗證病歷首頁的感控區塊：
  P1 一年內來過且近期無症狀 → 旅遊/職業/接觸/群聚「免問」（主任 2026-11-22，見 questions.yaml tocc 段）；
  P2 症狀陽性+高風險職業 ；P3 傳染病史+接觸史/群聚史陽性。

⚠ run_intake_samples 模擬 stepper 時，persona 未定義的題目會**自動代答「沒有」**，
  病歷上會印出病人其實沒被問過的「無」。故每題都應在此明確定義，不可留白。
  TOCC「未詢問」(level=unasked)路徑無法由本樣本產生器重現(stepper 必問到底)，
  改由 tests/test_tocc.py 覆蓋。

⚠ qtype=multi 的題目（pmh_systemic / pmh_infectious / pmh_immune / pmh_habits /
  pain_site / pain_quality / swell_site）在前端是複選 chip，答案格式固定為「選項以
  「、」join 的字串」（例：「高血壓、糖尿病」），不是自由造句；下方 multi 題答案
  一律照此格式，其中 pain_quality（P1）示範複選。
"""

PERSONAS = [
    {
        # 牙髓病科 / 疼痛鏈（對應 PDF 第 4 頁的根管轉診範例情境）
        # 2026-08-12：本 persona 示範「一年內有至嘉基牙科就診」→ 整段病史跳過的新路徑，
        # 故不再定義任何 pmh_systemic/pmh_meds/... 等病史題答案（問診引擎不會問到）。
        "name": "P1_牙髓_疼痛",
        "chief_complaint": "我左下後面有一顆大臼齒咬東西會痛，痛了快一個月。",
        "specialty": "牙髓病科",
        "answers": {
            # PMH —— 答「有」→ 病史沿用先前病歷，整段不重問
            "pmh_recent_visit": "有，我上個月剛在這裡回診過。",
            "pmh_sex": "男性",  # 2026-11-22 起每個人都問
            # TOCC：一年內來過且近期無症狀 → 其餘 TOCC 免問（主任 2026-11-22）
            "tocc_symptom": "沒有。",
            # HPI 疼痛
            # multi 題「選項＋補充文字」的實際送出格式（見 app.js multi 分支）：
            # 只留選項會讓病歷損失「最後面那顆大臼齒」這種定位資訊，故照前端格式保留。
            "pain_site": "左下(最後面那顆大臼齒)",
            "hpi_duration": "大概一個月了。",
            "pain_quality": "刺痛、陣痛",  # multi 複選示範
            "pain_episode": "咬到才痛，痛個幾秒就慢慢退。",
            "pain_thermal": "喝冰水會比較痛。",  # 「會」→ 不問甲題
            "pain_prevtx": "一個月前在附近牙科診所有做根管治療，醫師說有根尖發炎，後來還是會痛才轉過來。",
        },
        # 現病史「規格範例」：依 7要點+Why 與 PDF 文體親手撰寫，供醫師審格式。
        # Ollama 就緒後此欄不再使用，改由本地模型生成。
        "present_illness_exemplar": (
            "病人自述左下最後一顆大臼齒於約一個月前開始咬合時疼痛，痛感為刺痛並偶有陣痛，"
            "多在咬到時發作、持續數秒後緩解，喝冰水時疼痛會加劇。一個月前曾於鄰近牙科診所就診，"
            "經診斷為根尖發炎並接受根管治療，惟治療後咬合疼痛仍未消除，故轉診來院進一步處理。"
        ),
    },
    {
        # 口腔顎面外科 / 腫脹鏈
        # 2026-08-12：答「一年內沒有至嘉基牙科就診」→ 展開完整病史題組；
        # pmh_systemic 選「沒有」→ 跳過 pmh_meds/pmh_anticoag 子題，示範「淺」病史這條路徑。
        "name": "P2_外科_腫脹",
        "chief_complaint": "我右下智齒那邊腫起來，臉也腫了，這兩天還有點發燒。",
        "specialty": "口腔顎面外科",
        "answers": {
            # PMH —— 答「沒有」→ 展開完整病史題組
            "pmh_recent_visit": "沒有，我很少來看牙醫，這次是第一次來嘉基。",
            "pmh_sex": "女性",
            "pmh_pregnancy": "以上皆無",
            "pmh_systemic": "沒有",  # multi「沒有」→ 跳過 pmh_meds/pmh_anticoag
            "pmh_osteo": "沒有。",
            "pmh_allergy": "不會。",
            "pmh_infectious": "沒有",  # multi「沒有」→ 跳過 pmh_infectious_detail
            "pmh_immune": "沒有",
            "pmh_cancer": "沒有。",
            "pmh_habits": "以上皆無",
            # TOCC（症狀陽性 + 高風險職業 → 觸發感控警示）
            # 發燒同時是齒源性感染表現與感控篩檢陽性 → 病歷需同時呈現急症與感控兩種警示
            "tocc_symptom": "有，昨天晚上有點發燒。",
            "tocc_symptom_detail": "發燒(38°C以上)、極度疲倦感",
            "tocc_travel": "沒有出國。",
            "tocc_occupation": "醫事機構工作者",
            "tocc_contact": "沒有接觸過。",
            "tocc_cluster": "沒有。",
            # HPI 腫脹
            "swell_site": "右下(最裡面智齒的牙肉)",  # 同 P1：保留部位補充資訊
            "hpi_duration": "三天前開始腫，越來越大。",
            "swell_face": "對，右邊臉頰看起來也腫腫的。",
            "swell_fever": "昨天晚上有點發燒，整個人也累累的。",
            "swell_trismus": "嘴巴比較張不太開，吃東西不方便。",
            "swell_prevtx": "還沒看過，自己有吃止痛藥但沒效。",
        },
        "present_illness_exemplar": (
            "病人自述約三天前右下智齒周圍牙肉開始腫脹，且腫脹範圍逐漸擴大，右側臉頰外觀亦見腫脹。"
            "昨晚起出現發燒及全身倦怠感，並合併張口受限、進食不便。發病後曾自行服用止痛藥但未見改善，"
            "因症狀持續加重且合併發燒與開口困難，故來院求診。"
        ),
    },
    {
        # 牙周病科 / 牙齦流血鏈（多重病史：高血壓+糖尿病+抗凝血+骨鬆+藥物過敏+B肝+
        # 免疫性疾病+癌症病史+菸酒，示範「深」病史這條路徑，走完 PMH 幾乎所有子題）
        "name": "P3_牙周_流血",
        "chief_complaint": "我刷牙都會流血，有幾顆牙齒覺得會搖。",
        "specialty": "牙周病科",
        "answers": {
            # PMH —— 答「沒有」→ 展開完整病史題組（本 persona 示範最深的分支）
            "pmh_recent_visit": "沒有，我平常都去住家附近的診所，這是第一次來嘉基看牙。",
            "pmh_sex": "女性",  # 下方癌症病史為乳癌
            "pmh_pregnancy": "以上皆無",
            "pmh_systemic": "高血壓、糖尿病",  # multi 複選 → 觸發 pmh_meds/pmh_anticoag
            "pmh_meds": "降血壓藥、糖尿病藥",  # 2026-11-22 起 multi
            "pmh_anticoag": "有，醫生有開阿斯匹靈給我吃。",
            "pmh_osteo": "有",
            "pmh_osteo_med": "有，半年打一次骨針。",  # 2026-11-22 拆題
            "pmh_allergy": "會",
            "pmh_allergy_drug": "盤尼西林",  # 2026-11-22 新增追問
            "pmh_infectious": "B肝",  # multi 選項 → 觸發 pmh_infectious_detail
            "pmh_infectious_detail": "B 型肝炎帶原很多年了，有定期追蹤但沒有吃藥。",
            "pmh_immune": "風濕性關節炎",
            "pmh_cancer": "有，我五年前得過乳癌，已經開刀切除跟化療。",  # → 觸發種類＋治療狀況兩題
            "pmh_cancer_type": "乳癌",  # 2026-11-26 拆題
            "pmh_cancer_status": "已完成治療追蹤中(五年前開刀切除＋化療，沒有再服藥)",
            "pmh_habits": "抽菸、喝酒",  # multi 複選示範 → 追問量（2026-11-22）
            "pmh_smoke_qty": "10",
            "pmh_drink_qty": "1",
            # TOCC（接觸史 + 群聚史陽性 → 觸發感控警示；職業非高風險）
            "tocc_symptom": "沒有發燒，也沒有感冒。",
            "tocc_travel": "沒有出國。",
            "tocc_occupation": "無工作(含退休)",
            "tocc_contact": "有，上禮拜我孫子感冒發燒，我有幫忙帶他。",
            "tocc_contact_detail": "發燒或類流感症狀的人",
            "tocc_cluster": "有，我媳婦這幾天也有點咳嗽。",
            "tocc_cluster_detail": "家人也有發燒或類流感症狀",
            # HPI 牙齦流血
            "hpi_duration": "大概兩個禮拜了。",  # 2026-11-26 起每種主訴都問
            "bleed_when": "刷牙的時候特別會流血，有時候沒刷也會滲血。",
            "bleed_mobility": "有，下面門牙跟左邊有幾顆覺得會搖。",
            "bleed_bite": "對，最近咬東西怪怪的，好像某顆比較高。",
            "bleed_prevtx": "之前有洗過牙，但沒有特別做牙周治療。",
        },
        "present_illness_exemplar": (
            "病人自述刷牙時牙齦容易出血，有時未刷牙也會自發性滲血；並覺得下方門牙及左側數顆牙齒有鬆動感，"
            "近來咬合時感覺異常、似有某顆牙齒偏高。過去曾接受洗牙，但未曾接受牙周相關治療。"
            "因牙齦持續出血合併牙齒動搖與咬合改變，故來院求診。"
        ),
    },
]
