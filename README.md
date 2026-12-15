# 以生成式人工智慧為基礎之牙科主訴分科研究與智慧問診系統開發

**Generative AI for Dental Subspecialty Recommendation from Chief Complaints and Development of an Intelligent History-Taking Prototype**

碩士論文的程式碼。內容包括：訓練與評估程式、系統提示、論文第四、五章的統計分析程式（Wilson 區間、拔靴法（bootstrap）區間、McNemar 檢定、Holm 校正、檢定力與樣本數）、去除原文後的逐題結果，以及論文 3.9 節描述的線上問診原型。

Code release for the master's thesis above: training and evaluation scripts, system prompts, the statistical analyses behind Chapters 4–5 (Wilson intervals, bootstrap intervals, McNemar tests, Holm correction, power / sample size), per-question results with all patient text removed, and the history-taking prototype described in Section 3.9.

> **研究原型，未經臨床驗證。** 本系統只供研究使用，不能用於診斷、治療或實際的掛號分流。
> **Research prototype only, not clinically validated.** Do not use it for diagnosis, treatment or real-world triage.

## 資料夾 / Layout

| 資料夾 | 內容 |
|---|---|
| `training/` | LoRA 微調（`finetune_gemma4_e2b.py`，TAIDE-12B 也走這支）、底模載入差異（`model_families.py`）、去重切分（`deleak_splits.py`）、底模篩選、APMIC FP8→BF16 還原、BERT 基準線（`bert/`） |
| `evaluation/` | K+1 評估（`eval_kplus1.py`）、Top-2／排名／信心（`top2_kplus1.py`、`rank_kplus1.py`、`confidence_kplus1.py`）、多正解定義（`relabel_score.py`）、未微調 TAIDE 重新執行（`untuned_taide/`）、商用 LLM 比較計分（`llm_web_compare/`）、四底模比較（`basemodel_compare/`）、評分排序法對照實驗（`kev_pointer/`）、問診後再分科（`post_interview_triage/`） |
| `analysis/` | 論文統計分析。`ch4v1`～`ch4v4`：第四章數字、區間與配對檢定；`ch5`：檢定力與樣本數；`r4_verify`、`r4v2_verify`、`r4v3_verify`：審查時的獨立重算；`untuned`：未微調模型配對比較；`basemodel4`：四底模結果重建；`figures`：論文圖 |
| `prompts/` | 分科系統提示（8 科版、K+1 版、修正版、短版）與商用 LLM 比較用的指示文字（不含題目） |
| `results/` | 逐題結果（只有題號、標準答案、預測與分數，**沒有主訴原文**）、標籤修正與多正解名單（以題號表示）、醫師盲審結果 |
| `system/` | 線上問診原型：`app/`（FastAPI gateway、問診引擎 `intake/`、分科評分 `triage_scoring.py`、前端 `web/`、測試）、`docs/questions.yaml`（問診題目與跳題規則） |
| `requirements/` | 訓練環境與評估／系統環境的套件版本 |
| `tools/` | `assemble_layout.py`：把程式放回研究時的資料夾結構以便重新執行 |

## 重新執行分析 / Re-running the analyses

分析程式從環境變數 `THESIS_DATA_ROOT` 指的資料夾讀資料（預設為目前目錄），需要的結構：

```
$THESIS_DATA_ROOT/
├── data/
│   ├── clean/{train,val,test}.jsonl      # 每行 {"input": 主訴, "output": "科別：<類別>"}
│   ├── label_corrections.jsonl           # 每行 {"input", "from", "to", "split", ...}
│   ├── test_acceptable_labels.jsonl      # 每行 {"input", "acceptable": [類別...]}
│   └── test_external/oos_test.jsonl      # OTHER 類測試題
└── reports/                               # 評估程式的輸出（逐題 CSV／JSONL）
    ├── 2026-05_kplus1_oos/seed-20{1,2,3}_{rank,top2_inscope,top2_oos}.csv
    ├── 2026-11-25_llm_web_compare/per_question.csv
    ├── 2026-11-25_bert_kplus1/seed-20{1,2,3}_*.csv
    ├── 2026-11-28_apmic_kplus1/apmic-seed-20{1,2,3}_top2_*.csv
    └── 2026-12_untuned_taide/{untuned,adapter-seed201}.jsonl
```

類別共 9 個：家庭牙科、牙周病科、牙髓病科、口腔顎面外科、齒顎矯正科、贋復假牙科、特殊需求牙科、一般行政/櫃檯事務、OTHER。`results/` 裡的逐題檔欄位與 `reports/` 相同，只拿掉了原文欄；只用到題號與預測的分析（例如 McNemar、Holm、拔靴法區間）可以直接改讀這些檔。

```bash
# 統計分析（analysis/）：直接讀 THESIS_DATA_ROOT
export THESIS_DATA_ROOT=/path/to/data_root
python analysis/ch4v2/compute_J.py out_J.md  # 第四章區間與名次
python analysis/ch5/sample_size_M.py         # 第五章樣本數（不需資料）

# 訓練與評估（training/、evaluation/）：維持研究時的匯入方式，先把程式放回原本的資料夾結構
python tools/assemble_layout.py /path/to/data_root
cd /path/to/data_root
python reports/2026-11-25_llm_web_compare/score.py            # 與商用 LLM 比較的成績表
python -m scripts.kev_pointer.run_afast check --seeds 201     # 需要 GPU 與模型權重
```

`tools/assemble_layout.py` 只複製程式（`scripts/`、`reports/<實驗>/` 底下的腳本與 `system/`），不動資料；本庫的程式因此不必改匯入路徑，能和論文數字一一對應。

線上系統：`cd system && python -m pytest app/tests`（不需 GPU；需要真人錄音的 21 個測試會因佔位音檔自動略過）；啟動與模型設定見 `system/app/README.md`、`system/docs/03-models-and-services.md`，路徑都以環境變數設定（`system/app/.env.example`）。

## 資料取得 / Data availability

本庫**不含研究資料檔**：合作醫院提供的主訴、取自 PTT 與維基百科的 OTHER 類句子、標籤修正檔與逐題結果中的原文都沒有收錄。`supplementary/補充資料.md` 只引用了論文本文也有的少數測試題原句。合作醫院的資料須經合理請求並取得合作醫院同意後提供；OTHER 類測試題只用於研究評估，不公開整份資料。`results/labels/` 以題號（測試檔中從 0 起算的順序）表示標籤修正與多正解。

No research data files are included. Chief complaints from the partner hospital, the OTHER-class sentences collected from PTT and Wikipedia, and every free-text field of the label corrections and per-question results have been removed. `supplementary/補充資料.md` quotes only the few test items that also appear in the thesis itself. Hospital data are available on reasonable request with the hospital's approval.

## 模型權重與授權 / Model weights and licenses

- 本庫程式以 MIT 授權釋出（`LICENSE`）。
- 模型權重**不隨本庫散布**，各依原授權：TAIDE-12B（`taide/Gemma-3-TAIDE-12b-Chat-2602`）依 TAIDE 模型授權條款，並須遵守 Google 的 Gemma 使用條款；APMIC（`APMIC/ACE-gemma-3-12b-it-fp8`）、BERT（`ckiplab/bert-base-chinese`）、Breeze-ASR 依各自在 Hugging Face 上的授權。本研究的 LoRA 權重若另行公開，會依 TAIDE 條款附上條款副本與 Gemma 通知文字。
- 語音回覆的預錄音檔不隨本庫散布，`system/app/web/audio/reply/` 只有靜音佔位檔（見該資料夾的 README）。
