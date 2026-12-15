import os
import csv, json, math, statistics as st, sys
UP = os.environ.get("THESIS_DATA_ROOT", ".").rstrip("/\\") + "/"
R = UP + "reports/2026-05_kplus1_oos/"
CATS = ["家庭牙科","牙周病科","牙髓病科","口腔顎面外科","齒顎矯正科","贋復假牙科","特殊需求牙科","一般行政/櫃檯事務","OTHER"]

def wilson(k, n, z=1.96):
    p = k/n; d = 1+z*z/n
    c = (p + z*z/(2*n))/d
    h = z/d*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return c-h, c+h

def load(path):
    return list(csv.DictReader(open(path, encoding="utf-8")))

# test inputs with corrections
test = [json.loads(l) for l in open(UP+"data/clean/test.jsonl", encoding="utf-8") if l.strip()]
corr = [json.loads(l) for l in open(UP+"data/label_corrections.jsonl", encoding="utf-8") if l.strip()]
def gold(item):
    lab = item["output"].replace("科別：","").strip()
    for c in corr:
        if c.get("split","test")=="test" and c["input"]==item["input"] and c["from"]==lab:
            return c["to"]
    return lab
golds = [gold(x) for x in test]
oos_meta = [json.loads(l) for l in open(UP+"data/test_external/oos_test_metadata.jsonl", encoding="utf-8") if l.strip()]
oos_text = [json.loads(l) for l in open(UP+"data/test_external/oos_test.jsonl", encoding="utf-8") if l.strip()]

out = {}
for seed in (201,202,203):
    ins = load(R+f"seed-{seed}_top2_inscope.csv")
    oos = load(R+f"seed-{seed}_top2_oos.csv")
    assert len(ins)==142 and len(oos)==400
    mism = sum(1 for r,g in zip(ins,golds) if r["true"]!=g)
    # confusion over 542
    pairs = [(r["true"], r["top1"]) for r in ins] + [("OTHER", r["top1"]) for r in oos]
    conf = {t:{p:0 for p in CATS} for t in CATS}
    for t,p in pairs: conf[t][p]+=1
    prf = {}
    for l in CATS:
        tp = conf[l][l]; fp = sum(conf[t][l] for t in CATS if t!=l); fn = sum(conf[l][p] for p in CATS if p!=l)
        P = tp/(tp+fp) if tp+fp else float('nan'); Rc = tp/(tp+fn) if tp+fn else float('nan')
        F = 2*P*Rc/(P+Rc) if P+Rc else 0.0
        prf[l] = (tp,fp,fn,P,Rc,F)
    macro = [st.mean(prf[l][i] for l in CATS) for i in (3,4,5)]
    # dental-only macro (8 classes) on 142? keep 9-class on 542
    t1 = sum(int(r["correct_top1"]) for r in ins); t2 = sum(int(r["correct_top2"]) for r in ins)
    rej = sum(int(r["recall_top1"]) for r in oos)
    frr1 = sum(int(r["frr_top1"]) for r in ins); frr2 = sum(int(r["frr_top2"]) for r in ins)
    gain_idx = [int(r["i"]) for r in ins if r["correct_top1"]=="0" and r["correct_top2"]=="1"]
    wrong_idx = [int(r["i"]) for r in ins if r["correct_top1"]=="0"]
    # OTHER in 2nd place for dental items
    other2 = [int(r["i"]) for r in ins if r["top2"]=="OTHER"]
    other2_correct_top1 = [i for i in other2 if ins[i]["correct_top1"]=="1"]
    # if online skips OTHER: label2 = top3 from rank csv
    rk = load(R+f"seed-{seed}_rank.csv")
    online_top2 = 0
    for r, rr in zip(ins, rk):
        assert r["i"]==rr["i"]
        cand = [rr["top1"], rr["top2"], rr["top3"]]
        second = next((c for c in cand[1:] if c!="OTHER"), None)
        if r["top1"]=="OTHER": second=None
        online_top2 += int(r["true"] in (r["top1"], second))
    # p1 analysis
    pc = [float(r["p1"]) for r in ins if r["correct_top1"]=="1"]
    pw = [float(r["p1"]) for r in ins if r["correct_top1"]=="0"]
    au = sum((a>b)+0.5*(a==b) for a in pc for b in pw)/(len(pc)*len(pw))
    oos_miss = [(int(r["i"]), r["subtype"], r["top1"], r["top2"], float(r["p1"])) for r in oos if r["recall_top1"]=="0"]
    sub = {s: sum(int(r["recall_top1"]) for r in oos if r["subtype"]==s) for s in "abcd"}
    out[seed] = dict(mism=mism, t1=t1, t2=t2, rej=rej, frr1=frr1, frr2=frr2, sub=sub,
        prf=prf, macro=macro, conf=conf, gain=gain_idx, wrong=wrong_idx, other2=other2,
        other2_correct_top1=other2_correct_top1, online_top2=online_top2,
        p1_med_c=st.median(pc), p1_med_w=st.median(pw), wrong_p1_gt09=sum(x>0.9 for x in pw), n_wrong=len(pw), auroc=au,
        oos_miss=oos_miss, ins=ins)

def pct(k,n): return f"{k}/{n}（{100*k/n:.2f}%）"
L=[]
P=L.append
P("# D. 第四章數字（Claude 2026-12-09 夜間從官方打分排序法結果檔重算）")
P("")
P("來源：THESIS_DATA_ROOT:reports/2026-05_kplus1_oos/seed-20{1,2,3}_top2_inscope.csv、_top2_oos.csv、_rank.csv；標準答案用 data/clean/test.jsonl 套 data/label_corrections.jsonl（4 筆）。腳本：analysis/ch4v1/ch4_stats.py")
P("")
for s in (201,202,203):
    o=out[s]; P(f"- seed {s}：結果檔的 true 欄與重建標準答案不一致 {o['mism']} 題")
P("")
P("## 1. 主成績與 Wilson 95% 信賴區間（單一種子，142 或 400 題）")
P("| 指標 | seed 201 | seed 202 | seed 203 |")
P("|---|---|---|---|")
for name,key,n in [("牙科 Top-1","t1",142),("牙科 Top-2","t2",142),("非牙科擋下","rej",400)]:
    cells=[]
    for s in (201,202,203):
        k=out[s][key]; lo,hi=wilson(k,n); cells.append(f"{k}/{n} = {100*k/n:.2f}% [{100*lo:.1f}, {100*hi:.1f}]")
    P(f"| {name} | "+" | ".join(cells)+" |")
for sub in "abcd":
    cells=[]
    for s in (201,202,203):
        k=out[s]['sub'][sub]; lo,hi=wilson(k,100); cells.append(f"{k}/100 [{100*lo:.1f}, {100*hi:.1f}]")
    P(f"| 非牙科子類 {sub} | "+" | ".join(cells)+" |")
P("")
t1s=[100*out[s]['t1']/142 for s in (201,202,203)]; t2s=[100*out[s]['t2']/142 for s in (201,202,203)]; rjs=[100*out[s]['rej']/400 for s in (201,202,203)]
P(f"- 三種子平均±樣本標準差：Top-1 {st.mean(t1s):.2f}±{st.stdev(t1s):.2f}；Top-2 {st.mean(t2s):.2f}±{st.stdev(t2s):.2f}；擋下 {st.mean(rjs):.2f}±{st.stdev(rjs):.2f}")
P("")
P("## 2. 誤擋（牙科題 OTHER 排第一）與 OTHER 排第二")
for s in (201,202,203):
    o=out[s]
    P(f"- seed {s}：OTHER 排第一 {o['frr1']} 題；OTHER 在前兩名 {o['frr2']} 題（題號 {o['other2']}，其中第一名答對 {len(o['other2_correct_top1'])} 題）")
    P(f"  - 線上規則（OTHER 排第二就改用第三名）下的「前兩建議含正解」：{o['online_top2']}/142（離線 Top-2 為 {o['t2']}/142）")
P("")
P("## 3. Top-2 多救回的題（第一名錯、第二名對）")
for s in (201,202,203):
    o=out[s]; P(f"- seed {s}：第一名錯 {len(o['wrong'])} 題；其中第二名對 {len(o['gain'])} 題（題號 {o['gain']}）；兩名都錯 {len(o['wrong'])-len(o['gain'])} 題")
P("")
P("## 4. 第一名機率 p1 能不能分對錯（只看牙科 142 題）")
for s in (201,202,203):
    o=out[s]; P(f"- seed {s}：答對 p1 中位數 {o['p1_med_c']:.3f}、答錯 {o['p1_med_w']:.3f}；答錯 {o['n_wrong']} 題中 p1>0.9 有 {o['wrong_p1_gt09']} 題；AUROC {o['auroc']:.3f}")
P("")
P("## 5. 各類別 precision／recall／F1（Top-1，542 題，9 類）")
for s in (201,202,203):
    o=out[s]
    P(f"### seed {s}")
    P("| 類別 | TP | FP | FN | Precision | Recall | F1 |")
    P("|---|---|---|---|---|---|---|")
    for l in CATS:
        tp,fp,fn,Pp,Rr,F=o['prf'][l]; P(f"| {l} | {tp} | {fp} | {fn} | {Pp:.3f} | {Rr:.3f} | {F:.3f} |")
    P(f"| 巨集平均 | | | | {o['macro'][0]:.3f} | {o['macro'][1]:.3f} | {o['macro'][2]:.3f} |")
    P("")
P("三種子巨集 F1："+"、".join(f"{out[s]['macro'][2]:.3f}" for s in (201,202,203)))
P("")
P("## 6. 混淆矩陣（列＝標準答案，欄＝第一名；三種子加總，542×3）")
P("| 標準答案＼預測 | "+" | ".join(c.replace('一般行政/櫃檯事務','行政').replace('口腔顎面外科','口外') for c in CATS)+" |")
P("|"+"---|"*(len(CATS)+1))
for t in CATS:
    P(f"| {t} | "+" | ".join(str(sum(out[s]['conf'][t][p] for s in (201,202,203))) for p in CATS)+" |")
P("")
P("### seed 201 單獨")
P("| 標準答案＼預測 | "+" | ".join(c.replace('一般行政/櫃檯事務','行政').replace('口腔顎面外科','口外') for c in CATS)+" |")
P("|"+"---|"*(len(CATS)+1))
for t in CATS:
    P(f"| {t} | "+" | ".join(str(out[201]['conf'][t][p]) for p in CATS)+" |")
P("")
P("## 7. 牙科錯題清單（題號從 0 起算；標出幾顆種子錯）")
wrong_any = sorted(set().union(*[set(out[s]['wrong']) for s in (201,202,203)]))
P("| 題號 | 標準答案 | seed201 第1/第2 | seed202 | seed203 | 錯幾顆 | 主訴 |")
P("|---|---|---|---|---|---|---|")
for i in wrong_any:
    cells=[f"{out[s]['ins'][i]['top1']}/{out[s]['ins'][i]['top2']}" for s in (201,202,203)]
    n=sum(i in out[s]['wrong'] for s in (201,202,203))
    P(f"| {i} | {golds[i]} | "+" | ".join(cells)+f" | {n} | {test[i]['input']} |")
P("")
P("## 8. 非牙科沒擋下的題")
P("| seed | 題號 | 子類 | 第1/第2 | p1 | 來源站 | 文字 |")
P("|---|---|---|---|---|---|---|")
for s in (201,202,203):
    for i,sub,a,b,p in out[s]['oos_miss']:
        m=oos_meta[i]; txt=oos_text[i]['input'].replace('\n',' ')[:60]
        P(f"| {s} | {i} | {sub} | {a}/{b} | {p:.3f} | {m.get('source_site','')} | {txt} |")
open(sys.argv[1],"w",encoding="utf-8").write("\n".join(L)+"\n")
print("wrote", sys.argv[1])
