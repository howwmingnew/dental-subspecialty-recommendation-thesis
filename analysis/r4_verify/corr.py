import os
import csv
UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/reports/"
rows = list(csv.DictReader(open(UP + "2026-11-25_llm_web_compare/per_question.csv", encoding="utf-8-sig")))
cols = [c[:-2] for c in rows[0].keys() if c.endswith("_1")]
orig = {108:"家庭牙科",28:"家庭牙科",129:"家庭牙科",43:"口腔顎面外科"}
for i in orig: print(i, rows[i]["主訴"][:15], rows[i]["正解"])
for s in cols:
    cor = sum(r[s+"_1"]==r["正解"] for r in rows)
    unc = sum(r[s+"_1"]==(orig.get(i, r["正解"])) for i,r in enumerate(rows))
    print(f"{s}: corrected {cor} uncorrected {unc} delta {cor-unc}")
# doctor-first version
first = {58:"牙髓病科",65:"特殊需求牙科",104:"家庭牙科",127:"家庭牙科",131:"牙周病科",12:"牙周病科"}
print("--- doctor-first ---")
for s in cols:
    cor = sum(r[s+"_1"]==r["正解"] for r in rows)
    df = sum(r[s+"_1"]==(first.get(i, r["正解"])) for i,r in enumerate(rows))
    print(f"{s}: main {cor} doctor-first {df} delta {df-cor}")
