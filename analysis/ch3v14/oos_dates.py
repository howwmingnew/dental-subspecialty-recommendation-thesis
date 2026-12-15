"""OTHER 類測試題（400 題）的原文發布時間：由 PTT 網址中的時間戳換算（M.<unix 秒>.A.xxx.html）。
用法：python oos_dates.py <上游 repo 路徑>"""
import json, re, sys, datetime, collections
sys.stdout.reconfigure(encoding="utf-8")
up = sys.argv[1]
rows = [json.loads(l) for l in open(f"{up}/data/test_external/oos_test_metadata.jsonl", encoding="utf-8")]
tz = datetime.timezone(datetime.timedelta(hours=8))
ptt = [r for r in rows if r["source_site"].startswith("ptt")]
ts, idx_only = [], []
for r in ptt:
    m = re.search(r"/M\.(\d{9,10})\.A\.", r.get("source_url") or "")
    (ts if m else idx_only).append(datetime.datetime.fromtimestamp(int(m.group(1)), tz) if m else r["source_url"])
print("PTT 題數", len(ptt), "網址含時間戳", len(ts), "只連到看板首頁", len(idx_only))
print("最早", min(ts).isoformat(), "最晚", max(ts).isoformat())
print("依年份", sorted(collections.Counter(t.year for t in ts).items()))
print("非 PTT 來源", collections.Counter(r["source_site"].split("-")[0] for r in rows if not r["source_site"].startswith("ptt")))
