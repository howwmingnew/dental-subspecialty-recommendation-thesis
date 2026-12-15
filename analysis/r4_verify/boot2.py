import os
import csv, numpy as np, random
UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/reports/"
rows = list(csv.DictReader(open(UP + "2026-11-25_llm_web_compare/per_question.csv", encoding="utf-8-sig")))
cols = [c[:-2] for c in rows[0].keys() if c.endswith("_1")]
t1 = {s: np.array([int(r[s + "_1"] == r["正解"]) for r in rows]) for s in cols}
t2 = {s: np.array([int(r["正解"] in (r[s + "_1"], r[s + "_2"])) for r in rows]) for s in cols}
ours=[c for c in cols if c.startswith("我們")]; bert=[c for c in cols if c.startswith("BERT")]
O1=np.mean([t1[s] for s in ours],0); O2=np.mean([t2[s] for s in ours],0); Bm=np.mean([t1[s] for s in bert],0)
gpt=[c for c in cols if c.startswith("GPT") and "沒有" not in c][0]
def run(idx,label):
    f=lambda v: np.round(np.percentile(v[idx].mean(1),[2.5,97.5])*100,2)
    print(label,"T1",f(O1),"T2",f(O2),"BERT",f(O1-Bm),"GPT",f(O1-t1[gpt]),"gain",f(O2-O1))
rs=np.random.RandomState(42); run(rs.randint(0,142,size=(10000,142)),"RandomState randint")
rs=np.random.RandomState(42); run(np.array([rs.randint(0,142,142) for _ in range(10000)]),"RandomState loop")
rng=np.random.default_rng(42); run(np.array([rng.integers(0,142,142) for _ in range(10000)]),"default_rng loop")
random.seed(42); run(np.array([[random.randrange(142) for _ in range(142)] for _ in range(10000)]),"py random")
