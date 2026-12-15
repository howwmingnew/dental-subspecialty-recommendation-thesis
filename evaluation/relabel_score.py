"""多標籤重新計分（穩健版）：用正規 per_example CSV + 當前 gt(clean/test+label_corrections)。
對 §4 結構性多正解案，依臨床參考檔(非模型預測)定義「可接受標籤集合」，改用 pred∈集合=對 計分。

⚠️ 可接受集合 grounded 於 docs/醫療參考/分科判定依據_嘉基整合.md §4重疊/§3precedent/§2通則，與模型預測獨立。
仍須醫師裁定。

用法：PYTHONIOENCODING=utf-8 venv/Scripts/python.exe scripts/relabel_score.py
"""
import csv, re, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from eval_kplus1 import apply_label_corrections
from data_utils import load_jsonl

# 索引 = clean/test + apply_label_corrections 的當前索引（已對 26 爭議案逐一核對 input）
MULTICORRECT = {
    18:  ({"口腔顎面外科", "牙髓病科"}, "根管後牙根裂 §4根管後/裂"),
    49:  ({"特殊需求牙科", "牙周病科"}, "手抖 通則A能配合→依症狀(牙齦流血=牙周)"),
    58:  ({"牙周病科", "牙髓病科"}, "膿包/廔管 §4(竇道牙髓源 vs 牙周膿瘍)"),
    65:  ({"一般行政/櫃檯事務", "特殊需求牙科"}, "通則C意圖(掛號)vs內容(特需)"),
    72:  ({"牙髓病科", "牙周病科"}, "膿包/廔管 §4(與58同症狀須一致)"),
    94:  ({"齒顎矯正科", "贋復假牙科"}, "開咬 §4咬合不正vs咬合重建"),
    104: ({"口腔顎面外科", "牙髓病科"}, "Avulsion外傷 §4外傷=牙髓+口外"),
    119: ({"牙髓病科", "牙周病科"}, "廔管流鹹水牙不痛 §4竇道"),
    120: ({"家庭牙科", "牙髓病科"}, "外傷追蹤 §1牙髓『外傷牙追蹤』+§4"),
    127: ({"口腔顎面外科", "牙髓病科"}, "Intrusion外傷 §4"),
    131: ({"牙髓病科", "牙周病科"}, "浮腫 慢性根尖vs牙周 §4"),
    135: ({"齒顎矯正科", "口腔顎面外科"}, "正顎開刀 §4+§3precedent矯正/口外"),
    141: ({"一般行政/櫃檯事務", "特殊需求牙科"}, "設施詢問(通則C)vs特需情境(移位機/重病人)"),
}
# 較弱的意圖/邊界案：列入工作表供醫師裁定，預設不計入(保守)
WEAK = {
    12:  ({"家庭牙科", "一般行政/櫃檯事務"}, "通則C 掛號詢問(轉診/先掛哪科)"),
    22:  ({"口腔顎面外科", "一般行政/櫃檯事務"}, "正顎健保審查 intent=行政?"),
    98:  ({"一般行政/櫃檯事務", "家庭牙科"}, "掛一般牙科初診 通則C"),
    139: ({"家庭牙科", "一般行政/櫃檯事務"}, "公費口腔癌篩 intent vs 家庭scope"),
}
# 模型錯、gt 正確（不改，供參）：28唾液腺→口外, 67蓄意再植→牙髓, 129美白→牙髓,
#   50殘根→口外, 68可逆蛀牙→家庭, 71牙縫補救, 89牙齦暗沉, 110洗牙, 116暴牙微調
MISLABEL = {}  # 經逐案核對無強誤標；49 改列多正解

# C 類：模型錯、gt 正確（我判定）。提案標籤=現 gt。放進表單供醫師推翻 AI 盲點。
CLASS_C = {
    28:  ("口腔顎面外科", "口乾想檢查唾液腺→唾液腺疾病屬口外 scope"),
    50:  ("口腔顎面外科", "殘根困難拔除、需切開→口外"),
    67:  ("牙髓病科", "蓄意再植術(intentional replantation)屬牙髓"),
    68:  ("家庭牙科", "可逆性蛀牙(食物嵌塞痛、移除即緩解)→填補=家庭"),
    71:  ("牙周病科", "牙周治療後牙縫變大→牙周後續處置"),
    89:  ("牙周病科", "牙齦顏色暗沉/色素→牙周"),
    110: ("家庭牙科", "洗牙相關衛教詢問→家庭"),
    116: ("齒顎矯正科", "輕度暴牙想微調→矯正"),
    129: ("牙髓病科", "美白(漂白)→通則B牙髓；模型頑固判家庭"),
}

LABELS = ['家庭牙科','牙周病科','牙髓病科','口腔顎面外科','齒顎矯正科','贋復假牙科','特殊需求牙科','一般行政/櫃檯事務']


def current_gt():
    data = apply_label_corrections(load_jsonl("data/clean/test.jsonl"))
    return [re.search(r"科別[：:]\s*(.+)", o["output"]).group(1).strip() for o in data]


def preds_from_csv(path):
    """回傳 idx->pred（用 CSV 的 idx 欄對齊）。"""
    d = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r.get("gt_type") == "in_scope":
            d[int(r["idx"])] = r["pred_label"]
    return d


def score(gt, preds, accept, fixes):
    raw = corr = 0
    for i in range(len(gt)):
        if i not in preds:
            continue
        p = preds[i]
        g = fixes[i] if i in fixes else gt[i]
        raw += int(p == gt[i])
        corr += int(p == g or (i in accept and p in accept[i][0]))
    return raw, corr


def main():
    gt = current_gt()
    accept = MULTICORRECT
    fixes = {i: l for i, (l, _) in MISLABEL.items()}
    res = []
    for seed in [201, 202, 203]:
        preds = preds_from_csv(f"reports/2026-05_kplus1_oos/taide-kplus1-seed-{seed}_per_example.csv")
        raw, c1 = score(gt, preds, accept, {})
        _, c2 = score(gt, preds, accept, fixes)
        n = len(preds)
        res.append([f"K+1 seed{seed}", raw, c1, c2, n])
    json.dump(res, open("reports/2026-05_inscope_push/relabel_scores.json", "w"))
    print("OK")


if __name__ == "__main__":
    main()
