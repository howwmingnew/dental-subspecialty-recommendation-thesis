exec(open("verify.py", encoding="utf-8").read().split("# ---------- AUROC ----------")[0].split("print(\"== Wilson ==\")")[0])
# rebuild minimal pieces
test = jl(UP + "data/clean/test.jsonl"); corr = jl(UP + "data/label_corrections.jsonl")
g0 = [t["output"].replace("科別：", "").strip() for t in test]; g4 = list(g0)
for c in corr:
    for i, t in enumerate(test):
        if t["input"] == c["input"] and g0[i] == c["from"]: g4[i] = c["to"]
rank = {s: rcsv(R + f"seed-{s}_rank.csv") for s in S}
ours = np.mean([[int(r["top1"] == g) for r, g in zip(rank[s], g4)] for s in S], 0)
pq = rcsv(UP + "reports/2026-11-25_llm_web_compare/per_question.csv")
cols = [c[:-2] for c in pq[0] if c.endswith("_1") and not c.startswith("我們")]
SYS = {c: np.array([int(r[c + "_1"] == r["正解"]) for r in pq]) for c in cols}
for s in S:
    a = rcsv(UP + f"reports/2026-11-28_apmic_kplus1/apmic-seed-{s}_top2_inscope.csv")
    SYS[f"APMIC {s}"] = np.array([int(r["top1"] == g) for r, g in zip(a, g4)])
cmp = {"BERT": np.mean([SYS[c] for c in SYS if c.startswith("BERT")], 0), "APMIC": np.mean([SYS[f"APMIC {s}"] for s in S], 0)}
for c in cols:
    if not c.startswith("BERT"): cmp[c] = SYS[c]
random.seed(42)
IDX = np.array([[random.randrange(142) for _ in range(142)] for _ in range(10000)])
for k, v in cmp.items():
    d = ours - v; b = d[IDX].mean(1) * 100
    print(k[:22], round(d.mean()*100, 2), "95%", np.round(np.percentile(b, [2.5, 97.5]), 2), "99.5%(Bonf/10)", np.round(np.percentile(b, [0.25, 99.75]), 2), "99.64%(Bonf/14)", np.round(np.percentile(b, [100*0.05/28, 100-100*0.05/28]), 2))
