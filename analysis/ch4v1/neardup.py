import json, csv, re, glob, os, sys, statistics as st, math
UP=os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/"
R=UP+"reports/2026-05_kplus1_oos/"
def jl(p): return [json.loads(l) for l in open(p,encoding="utf-8") if l.strip()]
test=jl(UP+"data/clean/test.jsonl")
val=jl(UP+"data/clean/val.jsonl")
clean_train=jl(UP+"data/clean/train.jsonl")
aug=[]
for f in sorted(glob.glob(UP+"data/augment/*_augment.jsonl")):
    if "other" in f: continue
    for x in jl(f): aug.append((f.split("/")[-1].split("\\")[-1], x))
other=jl(UP+"data/augment/other_augment.jsonl")
norm=lambda s: re.sub(r"[\s，。、！？!?,.：:；;「」『』（）()…~～\-—]","",s)
def grams(s,n=2):
    s=norm(s); return {s[i:i+n] for i in range(max(1,len(s)-n+1))}
def jac(a,b): return len(a&b)/len(a|b) if a|b else 0
def cont(a,b): return len(a&b)/min(len(a),len(b)) if a and b else 0
import os
METRIC=cont if os.environ.get("M")=="cont" else jac
pool=[("clean_train",None,x) for x in clean_train]+[("augment",f,x) for f,x in aug]+[("other",None,x) for x in other]
pg=[grams(x["input"]) for _,_,x in pool]
rows=[]
for i,t in enumerate(test):
    g=grams(t["input"]); best=(-1,None)
    for j,h in enumerate(pg):
        s=METRIC(g,h)
        if s>best[0]: best=(s,j)
    src,f,x=pool[best[1]]
    rows.append((i,best[0],src,f,x["input"],x["output"],t["input"],t["output"]))
sims=[r[1] for r in rows]
L=[]; P=L.append
P("# E. 測試題與訓練資料的近似重複檢查（Claude 2026-12-09 夜間）")
P("")
P("方法：去標點與空白後取字元 2-gram，算 Jaccard 相似度；每題測試題找訓練資料（clean train 1087＋8 個擴增檔 622＋OTHER 262）中最相近的一句。腳本：analysis/ch4v1/neardup.py")
P("")
for th in (0.9,0.8,0.7,0.6,0.5):
    P(f"- 最近鄰相似度 ≥ {th}：{sum(s>=th for s in sims)} / 142 題")
P(f"- 中位數 {st.median(sims):.3f}；平均 {st.mean(sims):.3f}")
from collections import Counter
P("- 相似度 ≥ 0.6 的最近鄰來源："+str(Counter(r[2] for r in rows if r[1]>=0.6)))
P("")
# training-log referenced items
ref=[n-1 for n in [10,14,43,47,50,58,59,69,73,86,109,125,128,130,137,139]]
P("訓練日誌裡被點名的題號（日誌寫 test[n]，n 從 1 起算；已用 test[130]＝美白題核對，換成 0 起算）："+str(ref))
P("")
# sensitivity: accuracy on subsets
for seed in (201,202,203):
    ins=list(csv.DictReader(open(R+f"seed-{seed}_top2_inscope.csv",encoding="utf-8")))
    for th in (0.6,0.5):
        hi=[int(r["i"]) for r in ins if sims[int(r["i"])]>=th]; lo=[int(r["i"]) for r in ins if sims[int(r["i"])]<th]
        a=lambda idx,k: sum(int(ins[i][k]) for i in idx)
        P(f"- seed {seed}，門檻 {th}：相似題 {len(hi)} 題 Top-1 {a(hi,'correct_top1')}/{len(hi)}、Top-2 {a(hi,'correct_top2')}/{len(hi)}；其餘 {len(lo)} 題 Top-1 {a(lo,'correct_top1')}/{len(lo)}、Top-2 {a(lo,'correct_top2')}/{len(lo)}")
    ex=[int(r["i"]) for r in ins if int(r["i"]) not in set(ref)]
    P(f"- seed {seed}，排除日誌點名的 16 題：Top-1 {sum(int(ins[i]['correct_top1']) for i in ex)}/{len(ex)}")
P("")
P("## 相似度 ≥ 0.5 的配對")
P("| 題號 | 相似度 | 來源 | 測試題（答案） | 最相近訓練句（答案） |")
P("|---|---|---|---|---|")
for r in sorted(rows,key=lambda r:-r[1]):
    if r[1]<0.5: break
    P(f"| {r[0]} | {r[1]:.2f} | {r[2]}{'/'+r[3] if r[3] else ''} | {r[6]}（{r[7].replace('科別：','')}） | {r[4]}（{r[5].replace('科別：','')}） |")
open(sys.argv[1],"w",encoding="utf-8").write("\n".join(L)+"\n")
print("ok")
