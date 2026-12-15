import json, sys, numpy as np
base = sys.argv[1]
def load(p):
    return {(r["part"], r["idx"]): r for r in map(json.loads, open(p, encoding="utf-8"))}
pairs = [(f"{base}/afast/val_A_seed{s}.jsonl", f"{base}/afast/val_Afast_seed{s}.jsonl") for s in (201, 202, 203)]
pairs.append((f"{base}/phase3/test_A_seed201.jsonl", f"{base}/afast/test_Afast_seed201.jsonl"))
for a, b in pairs:
    A, B = load(a), load(b)
    ks = [k for k in A if k in B and A[k].get("condition") == B[k].get("condition")]
    t1 = t2set = t2ord = full = l2 = 0
    for k in ks:
        ra = np.argsort(-np.array(A[k]["sums"]), kind="stable"); rb = np.argsort(-np.array(B[k]["sums"]), kind="stable")
        t1 += ra[0] == rb[0]; t2set += set(ra[:2]) == set(rb[:2]); t2ord += list(ra[:2]) == list(rb[:2]); full += list(ra) == list(rb)
        l2 += A[k].get("label2") == B[k].get("label2")
    print(a.split("/")[-1], b.split("/")[-1], "n", len(ks), "top1", t1, "top2 ordered", t2ord, "top2 set", t2set, "label2", l2, "full rank", full)
