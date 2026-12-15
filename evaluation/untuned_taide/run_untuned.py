# -*- coding: utf-8 -*-
"""未微調 TAIDE-12B 的打分排序（碩士論文 RQ2：微調帶來多少改善）。

和論文主要成績（reports/2026-05_kplus1_oos/seed-20x_top2_*，top2_kplus1.py → confidence_kplus1.score_case）
用同一個系統提示（SYSTEM_PROMPT_NEW）、同一組 9 個候選與順序、同一種打分：
9 個候選各跑一次完整 forward、只加總「科別：」之後科名 token 的 log-prob（不除以 token 數）、
對 9 個總和做 softmax、穩定排序取前兩名（OTHER 也算在內）。

一次執行做兩輪（同一個進程、同一份 4-bit 權重）：
  1. untuned          ：base 4-bit，不掛 adapter（未微調）
  2. adapter-seed201  ：同一份 base 掛上種子 201 的 K+1 adapter，健全性檢查。
     應接近論文的 126/142（OOS 395/400）；差太多只在 summary 與 log 標警告，不改程式。
資料：測試組 142 題牙科（套 4 筆標籤修正；也存未修正版的對錯）＋ 400 句非牙科
（scripts/kev_pointer/data.py 的 build_test，會 assert 筆數與修正筆數）。

環境：venv_demo（服務用環境，transformers 4.55.4、bitsandbytes 0.47.0）。
processor 從 base 快照載（adapter 目錄缺 preprocessor_config.json）；--dry-run 會檢查
它切出的 token 和 6 月主要成績用的 adapter 目錄 tokenizer 逐 token 相同。

用法（上游 repo 根目錄）：
  venv_demo\\Scripts\\python.exe -X utf8 scripts\\night_untuned_taide\\run_untuned.py --dry-run
      只在 CPU 上檢查：資料、提示、切字、打分邏輯（假模型對照 score_case）、輸出路徑可寫。不載權重。
  venv_demo\\Scripts\\python.exe -X utf8 scripts\\night_untuned_taide\\run_untuned.py
      真的跑（要整張顯示卡，約 45 分鐘）。逐題 append 到 <run>.jsonl，中斷後重跑會接著跑。
輸出：reports/2026-12_untuned_taide/{untuned,adapter-seed201}.{jsonl,csv}、summary.json
"""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import confidence_kplus1 as ck  # noqa: E402  主要成績的打分函式（對照用）
import inference_finetuned as inf  # noqa: E402
from data_utils import extract_label, load_jsonl  # noqa: E402
from scripts.kev_pointer import data as kd, live, loader  # noqa: E402

LABELS = ck.LABELS  # 8 科 + OTHER，順序同表 3.1
OTHER = "OTHER"
OUT_DEFAULT = "reports/2026-12_untuned_taide"
OOS_META = "data/test_external/oos_test_metadata.jsonl"
SANITY_SEED = 201
REF_DIR = REPO / "reports/2026-05_kplus1_oos"  # 論文主要成績（2026-06-02，研究用環境）
REF_TOP1, REF_OOS_TOP1 = 126, 395
TOL_TOP1, TOL_OOS_TOP1 = 3, 5
PREV_UNTUNED_TOP1 = 97  # 2026-11-11 用 disable_adapter() 重跑（結果檔沒留），只當參考
EQUIV_N, EQUIV_TOL = 3, 1e-4
BASE_GIB, ADAPTER_GIB = (6.0, 9.5), (6.5, 10.5)  # 4-bit 沒壓縮時會是 20+ GiB


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ── 資料 ──────────────────────────────────────────────────

def build_rows():
    """542 列：142 牙科（gold＝套 4 筆修正、gold_raw＝原標）＋ 400 非牙科（gold＝OTHER）。"""
    test = kd.build_test()
    raw = load_jsonl(REPO / kd.CLEAN_TEST)
    meta = load_jsonl(REPO / OOS_META)
    n_is = kd.N_TEST_IN_SCOPE
    if len(meta) != kd.N_TEST_OOS:
        raise ValueError(f"OOS metadata 應為 {kd.N_TEST_OOS} 筆，實際 {len(meta)}")
    rows = []
    for r in test:
        i = r["idx"]
        if r["part"] == "in_scope":
            if raw[i]["input"] != r["input"]:
                raise ValueError(f"原始 test 第 {i} 題對不上")
            rows.append({**r, "gold_raw": extract_label(raw[i]["output"]), "subtype": ""})
        else:
            m = meta[i - n_is]
            if m["input"] != r["input"]:
                raise ValueError(f"OOS metadata 第 {i - n_is} 筆對不上")
            rows.append({**r, "gold_raw": OTHER, "subtype": m["subtype"]})
    return rows


# ── 打分 ──────────────────────────────────────────────────

def score_sums(model, enc, proc, user, labels=LABELS):
    """逐行照 confidence_kplus1.score_case：9 次完整 forward、只加總科名 token 的 log-prob。

    score_case 只回 softmax 後的比例；這裡多回 softmax 前的總和 s(c) 與每個科名的 token 數，
    所以另寫一份。開跑前 check_equivalence() 會拿它和 score_case 逐題比對。
    """
    import torch
    msgs = [{"role": "system", "content": inf.SYSTEM_PROMPT_NEW},
            {"role": "user", "content": user}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prefix = prompt + "科別："
    pref_ids = enc(prefix, return_tensors="pt").input_ids[0].tolist()
    sums, ntoks = [], []
    for lab in labels:
        full_ids = enc(prefix + lab, return_tensors="pt").input_ids
        P = ck.lcp_len(pref_ids, full_ids[0].tolist())
        full_ids = full_ids.to(model.device)
        with torch.no_grad():
            logits = model(full_ids).logits[0]
        logprobs = torch.log_softmax(logits[:-1].float(), dim=-1)
        lab_ids = full_ids[0, P:]
        sums.append(sum(logprobs[P - 1 + i, tid].item() for i, tid in enumerate(lab_ids)))
        ntoks.append(len(lab_ids))
    return sums, ntoks


def softmax(sums):
    """和 score_case 同一個算法（python float）。"""
    m = max(sums)
    exps = [math.exp(s - m) for s in sums]
    z = sum(exps)
    return [e / z for e in exps]


def check_equivalence(model, enc, proc, rows, n=EQUIV_N):
    """score_sums → softmax 與 confidence_kplus1.score_case 的最大差（前 n 題）。"""
    worst = 0.0
    for r in rows[:n]:
        mine = softmax(score_sums(model, enc, proc, r["input"])[0])
        ref = ck.score_case(model, enc, proc, r["input"], LABELS)
        worst = max(worst, max(abs(a - b) for a, b in zip(mine, ref)))
    return worst


def make_record(row, sums, ntoks, ms, run, fp):
    probs = softmax(sums)
    order = sorted(range(len(LABELS)), key=lambda k: -probs[k])  # 穩定排序：同分依 LABELS 順序
    t1, t2 = LABELS[order[0]], LABELS[order[1]]
    gold, gold_raw = row["gold"], row["gold_raw"]
    return {
        "run": run, "idx": row["idx"], "part": row["part"], "subtype": row["subtype"],
        "input": row["input"], "gold": gold, "gold_raw": gold_raw, "corrected": row["corrected"],
        "top1": t1, "top2": t2, "p1": probs[order[0]], "p2": probs[order[1]],
        "correct_top1": int(t1 == gold), "correct_top2": int(gold in (t1, t2)),
        "correct_top1_raw": int(t1 == gold_raw), "correct_top2_raw": int(gold_raw in (t1, t2)),
        "sums": dict(zip(LABELS, sums)), "probs": dict(zip(LABELS, probs)),
        "n_label_tokens": dict(zip(LABELS, ntoks)), "ms": round(ms, 1), "fp": fp,
    }


# ── 紀錄、續跑、摘要 ──────────────────────────────────────

def fingerprint(run, base_dir, adapter):
    import torch
    import transformers
    import bitsandbytes
    import peft
    blob = {
        "run": run, "base": Path(base_dir).name, "adapter": adapter.name if adapter else None,
        "versions": [torch.__version__, transformers.__version__, bitsandbytes.__version__, peft.__version__],
        "code": [sha256_file(__file__), sha256_file(REPO / "scripts/confidence_kplus1.py")],
        "prompt": sha256_text(inf.SYSTEM_PROMPT_NEW), "labels": LABELS,
    }
    return sha256_text(json.dumps(blob, ensure_ascii=False, sort_keys=True))[:16]


def load_done(path, fp):
    """同指紋的舊紀錄拿來續跑；指紋不同（程式、版本或模型換了）就整份移到一旁，不混用。"""
    if not path.exists():
        return {}
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if any(r.get("fp") != fp for r in recs):
        stale = path.with_name(f"{path.name}.stale-{datetime.now():%Y%m%d-%H%M%S}")
        path.rename(stale)
        print(f"[續跑] {path.name} 指紋不同，移到 {stale.name}，從頭跑", flush=True)
        return {}
    return {r["idx"]: r for r in recs}


CSV_FIELDS = ["idx", "part", "subtype", "input", "gold", "gold_raw", "corrected", "top1", "top2", "p1", "p2",
              "correct_top1", "correct_top2", "correct_top1_raw", "correct_top2_raw", "ms"]


def write_csv(path, recs):
    fields = CSV_FIELDS + [f"s_{c}" for c in LABELS] + [f"q_{c}" for c in LABELS] + [f"ntok_{c}" for c in LABELS]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in recs:
            row = {k: r[k] for k in CSV_FIELDS}
            row.update({f"s_{c}": r["sums"][c] for c in LABELS})
            row.update({f"q_{c}": r["probs"][c] for c in LABELS})
            row.update({f"ntok_{c}": r["n_label_tokens"][c] for c in LABELS})
            w.writerow(row)


def summarize(recs):
    ins = [r for r in recs if r["part"] == "in_scope"]
    oos = [r for r in recs if r["part"] == "oos"]
    tot = lambda rs, k: sum(r[k] for r in rs)  # noqa: E731
    per_class = {c: [tot([r for r in ins if r["gold"] == c], "correct_top1"),
                     sum(r["gold"] == c for r in ins)] for c in LABELS[:-1]}
    by_sub = {}
    for r in oos:
        hit, n = by_sub.get(r["subtype"], (0, 0))
        by_sub[r["subtype"]] = (hit + r["correct_top1"], n + 1)
    ms = [r["ms"] for r in recs]
    return {
        "n_in_scope": len(ins),
        "in_scope_top1": tot(ins, "correct_top1"), "in_scope_top2": tot(ins, "correct_top2"),
        "in_scope_top1_raw_labels": tot(ins, "correct_top1_raw"),
        "in_scope_top2_raw_labels": tot(ins, "correct_top2_raw"),
        "in_scope_top1_acc": round(tot(ins, "correct_top1") / len(ins), 4) if ins else None,
        "in_scope_frr_top1": sum(r["top1"] == OTHER for r in ins),
        "in_scope_frr_top2": sum(OTHER in (r["top1"], r["top2"]) for r in ins),
        "in_scope_top1_by_gold": per_class,
        "n_oos": len(oos), "oos_top1": tot(oos, "correct_top1"), "oos_top2": tot(oos, "correct_top2"),
        "oos_recall_top1": round(tot(oos, "correct_top1") / len(oos), 4) if oos else None,
        "oos_top1_by_subtype": {k: list(v) for k, v in sorted(by_sub.items())},
        "all_top1": tot(recs, "correct_top1"), "n_all": len(recs),
        "ms_median": statistics.median(ms) if ms else None, "seconds_total": round(sum(ms) / 1000, 1),
    }


def read_june():
    """6 月主要成績 seed-201 的逐題結果，換成這次的 idx（牙科 0–141、非牙科 142–541）。"""
    out = {}
    for name, offset in (("seed-201_top2_inscope.csv", 0), ("seed-201_top2_oos.csv", kd.N_TEST_IN_SCOPE)):
        with open(REF_DIR / name, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                out[offset + int(row["i"])] = row
    return out


def june_gold_mismatch(rows):
    """6 月 in-scope CSV 的 true 欄和這次 gold 不同的題（應為 0：兩邊都套 4 筆修正）。"""
    june = read_june()
    return [r["idx"] for r in rows if r["part"] == "in_scope" and june[r["idx"]]["true"] != r["gold"]]


def compare_with_june(recs):
    """和 6 月主要成績（seed-201_top2_*.csv）逐題比 top1 / top2。"""
    june = read_june()
    out = {"n": 0, "top1_same": 0, "top2_set_same": 0, "top1_diff_idx": [],
           "gold_mismatch_idx": june_gold_mismatch(recs)}
    for r in recs:
        ref_row = june.get(r["idx"])
        if ref_row is None:
            continue
        out["n"] += 1
        same1 = ref_row["top1"] == r["top1"]
        out["top1_same"] += same1
        out["top2_set_same"] += {ref_row["top1"], ref_row["top2"]} == {r["top1"], r["top2"]}
        if not same1:
            out["top1_diff_idx"].append(r["idx"])
    return out


def sanity_warnings(summ, cmp):
    warns = []
    if abs(summ["in_scope_top1"] - REF_TOP1) > TOL_TOP1:
        warns.append(f"adapter-seed201 牙科 Top-1 {summ['in_scope_top1']}/142，和論文 {REF_TOP1}/142 差超過 {TOL_TOP1} 題")
    if abs(summ["oos_top1"] - REF_OOS_TOP1) > TOL_OOS_TOP1:
        warns.append(f"adapter-seed201 非牙科 Top-1 {summ['oos_top1']}/400，和論文 {REF_OOS_TOP1}/400 差超過 {TOL_OOS_TOP1} 句")
    if cmp["gold_mismatch_idx"]:
        warns.append(f"6 月結果的標準答案和這次不同：idx {cmp['gold_mismatch_idx']}")
    if cmp["n"] and cmp["n"] - cmp["top1_same"] > 10:
        warns.append(f"adapter-seed201 和 6 月逐題比 top1 不同 {cmp['n'] - cmp['top1_same']} 題（>10）")
    return warns


# ── 主流程 ────────────────────────────────────────────────

def load_processor(base_dir):
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(str(base_dir))
    return proc, proc.tokenizer


def static_checks(base_dir, adapter_path):
    """提示、候選與線上一致（不一致直接停）；切字和 6 月主要成績的 tokenizer 是否一致另外記錄。"""
    prompts = live.load_live_prompts()
    checks = {
        "system_prompt_sha256": sha256_text(inf.SYSTEM_PROMPT_NEW),
        "system_prompt_same_as_online": inf.SYSTEM_PROMPT_NEW == prompts.SYSTEM_PROMPT_NEW,
        "labels": LABELS,
        "labels_same_order_as_online": LABELS == live.candidates(),
        "base_dir": str(base_dir), "adapter_dir": str(adapter_path),
    }
    if not (checks["system_prompt_same_as_online"] and checks["labels_same_order_as_online"]):
        raise RuntimeError(f"系統提示或候選順序和線上不一致：{checks}")
    return checks


def tokenization_matches_june(proc, enc, rows, adapter_path):
    """6 月主要成績的 processor 是從 adapter 目錄載的；這裡比對它和 base processor 切出的 id。"""
    from transformers import AutoTokenizer
    june = AutoTokenizer.from_pretrained(str(adapter_path))
    bad = []
    for r in rows:
        msgs = [{"role": "system", "content": inf.SYSTEM_PROMPT_NEW}, {"role": "user", "content": r["input"]}]
        a = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "科別："
        b = june.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "科別："
        if a != b or any(enc(a + c).input_ids != june(b + c).input_ids for c in [""] + LABELS):
            bad.append(r["idx"])
    return {"n_checked": len(rows), "n_mismatch": len(bad), "mismatch_idx": bad[:20]}


class FakeModel:
    """CPU 假模型：logits 只由 token id 與位置決定。用來比對 score_sums 與 score_case 的邏輯，不載權重。"""

    device = "cpu"

    def __init__(self, vocab):
        self.vocab = vocab

    def __call__(self, input_ids):
        import torch
        ids = input_ids[0].float()
        pos = torch.arange(len(ids), dtype=torch.float32)
        v = torch.arange(self.vocab, dtype=torch.float32)
        logits = torch.sin(ids[:, None] * 1e-3 + pos[:, None] * 0.37 + v[None, :] * 7e-4) * 4
        return SimpleNamespace(logits=logits[None])


def dry_run(out_dir, n):
    t0 = time.time()
    rows = build_rows()
    n_is = sum(r["part"] == "in_scope" for r in rows)
    print(f"[資料] {len(rows)} 列＝牙科 {n_is}＋非牙科 {len(rows) - n_is}；"
          f"套修正 {sum(r['corrected'] for r in rows)} 題；原標≠修正後 {sum(r['gold'] != r['gold_raw'] for r in rows)} 題")
    june_bad = june_gold_mismatch(rows)
    print(f"[6 月對照] seed-201 逐題結果 {len(read_june())} 列，標準答案不同 {len(june_bad)} 題 {june_bad}")
    if june_bad:
        raise RuntimeError("6 月主要成績的標準答案和這次不同")
    base_dir, adapter_path = loader.find_taide_base(), loader.adapter_dir(SANITY_SEED)
    checks = static_checks(base_dir, adapter_path)
    print(f"[提示] 與線上相同={checks['system_prompt_same_as_online']}，候選順序相同={checks['labels_same_order_as_online']}，"
          f"sha256={checks['system_prompt_sha256'][:16]}")
    proc, enc = load_processor(base_dir)
    print(f"[processor] {type(proc).__name__}（{base_dir.name}），vocab={len(enc)}，{time.time() - t0:.0f}s")
    tok = tokenization_matches_june(proc, enc, rows, adapter_path)
    print(f"[切字] base processor vs 6 月 adapter 目錄 tokenizer：{tok['n_checked']} 題×10 條，不一致 {tok['n_mismatch']} 題")
    sample = rows[:n] + rows[n_is:n_is + 1]
    fake = FakeModel(len(enc))
    recs, worst = [], 0.0
    for r in sample:
        msgs = [{"role": "system", "content": inf.SYSTEM_PROMPT_NEW}, {"role": "user", "content": r["input"]}]
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        t = time.perf_counter()
        sums, ntoks = score_sums(fake, enc, proc, r["input"])
        ms = (time.perf_counter() - t) * 1000
        ref = ck.score_case(fake, enc, proc, r["input"], LABELS)
        worst = max(worst, max(abs(a - b) for a, b in zip(softmax(sums), ref)))
        recs.append(make_record(r, sums, ntoks, ms, "dryrun-fake", "dryrun"))
        print(f"  idx {r['idx']:3d} [{r['part']}] gold={r['gold']}（原標 {r['gold_raw']}）"
              f" 前綴 {len(enc(prompt + '科別：').input_ids)} tokens，科名 token 數 {ntoks}")
        print(f"      提示結尾：{prompt[-60:]!r}")
    print(f"[打分邏輯] 假模型上 score_sums 與 score_case 最大差 {worst:.2e}")
    if worst > 1e-9:
        raise RuntimeError("score_sums 與 confidence_kplus1.score_case 結果不同")
    dd = out_dir / "dryrun"
    dd.mkdir(parents=True, exist_ok=True)
    write_csv(dd / "dryrun-fake.csv", recs)
    summary = {"dry_run": True, "when": datetime.now().isoformat(timespec="seconds"), "checks": checks,
               "tokenization_vs_june": tok, "fake_equiv_max_abs_diff": worst, "sample": summarize(recs)}
    (dd / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[輸出] 可寫：{dd}（{time.time() - t0:.0f}s）")
    return 0


def run_pass(model, enc, proc, rows, run, out_dir, fp):
    import torch
    path = out_dir / f"{run}.jsonl"
    done = load_done(path, fp)
    todo = [r for r in rows if r["idx"] not in done]
    print(f"[{run}] 共 {len(rows)} 題，已有 {len(done)}，待跑 {len(todo)}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    with open(path, "a", encoding="utf-8") as f:
        for k, r in enumerate(todo, 1):
            t = time.perf_counter()
            sums, ntoks = score_sums(model, enc, proc, r["input"])
            rec = make_record(r, sums, ntoks, (time.perf_counter() - t) * 1000, run, fp)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[r["idx"]] = rec
            if k % 50 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}  last {rec['ms']:.0f} ms  {datetime.now():%H:%M:%S}", flush=True)
    recs = [done[r["idx"]] for r in rows]
    write_csv(out_dir / f"{run}.csv", recs)
    summ = summarize(recs)
    summ["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    return recs, summ


def load_base_4bit(base_dir):
    """照 kev_pointer/loader.load_a（＝線上 _load）的設定，只是不掛 adapter。"""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    m = AutoModelForCausalLM.from_pretrained(str(base_dir), quantization_config=bnb,
                                             device_map={"": 0}, torch_dtype=torch.bfloat16).eval()
    loader.free_gpu()
    return m


def check_compressed(model, rng, what):
    rep = loader.compression_report(model)
    if rep["linear4bit"] == 0 or not (rng[0] <= rep["allocated_gib"] <= rng[1]):
        raise RuntimeError(f"{what} 4-bit 壓縮檢查沒過：{rep}（預期 allocated 在 {rng} GiB）")
    print(f"[{what}] {rep}", flush=True)
    return rep


def write_summary(out_dir, summary):
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def real_run(out_dir, sanity):
    import torch
    import transformers
    import bitsandbytes
    import peft
    t0 = time.time()
    rows = build_rows()
    base_dir, adapter_path = loader.find_taide_base(), loader.adapter_dir(SANITY_SEED)
    summary = {"started": datetime.now().isoformat(timespec="seconds"), "checks": static_checks(base_dir, adapter_path),
               "method": "confidence_kplus1.score_case 同法：9 次完整 forward、只加總科名 token log-prob（不除以 token 數）、"
                         "softmax、穩定排序取前兩名（含 OTHER）",
               "labels": "gold＝套 data/label_corrections.jsonl 4 筆；*_raw_labels＝未修正原標",
               "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                            "bitsandbytes": bitsandbytes.__version__, "peft": peft.__version__,
                            "gpu": torch.cuda.get_device_name(0)},
               "warnings": []}
    proc, enc = load_processor(base_dir)
    model = load_base_4bit(base_dir)
    summary["load_seconds"] = round(time.time() - t0, 1)
    summary["compression_untuned"] = check_compressed(model, BASE_GIB, "untuned")
    diff = check_equivalence(model, enc, proc, rows)
    summary["equiv_max_abs_diff_vs_score_case"] = diff
    if diff > EQUIV_TOL:
        summary["warnings"].append(f"score_sums 與 score_case 前 {EQUIV_N} 題最大差 {diff:.2e} > {EQUIV_TOL}")
    _, summary["untuned"] = run_pass(model, enc, proc, rows, "untuned", out_dir, fingerprint("untuned", base_dir, None))
    summary["untuned"]["prev_2026_11_11_top1_for_reference"] = PREV_UNTUNED_TOP1
    write_summary(out_dir, summary)
    print(f"RESULT untuned: top1 {summary['untuned']['in_scope_top1']}/142 (raw labels "
          f"{summary['untuned']['in_scope_top1_raw_labels']}), top2 {summary['untuned']['in_scope_top2']}/142, "
          f"OOS top1 {summary['untuned']['oos_top1']}/400", flush=True)
    if sanity:
        from peft import PeftModel
        run = f"adapter-seed{SANITY_SEED}"
        model = PeftModel.from_pretrained(model, str(adapter_path)).eval()
        loader.free_gpu()
        summary["compression_adapter"] = check_compressed(model, ADAPTER_GIB, run)
        recs, summary[run] = run_pass(model, enc, proc, rows, run, out_dir, fingerprint(run, base_dir, adapter_path))
        summary[run]["vs_june_main_result"] = compare_with_june(recs)
        summary["warnings"] += sanity_warnings(summary[run], summary[run]["vs_june_main_result"])
        print(f"RESULT {run}: top1 {summary[run]['in_scope_top1']}/142 (paper {REF_TOP1}), "
              f"OOS top1 {summary[run]['oos_top1']}/400 (paper {REF_OOS_TOP1}), "
              f"top1 same as June {summary[run]['vs_june_main_result']['top1_same']}/542", flush=True)
    summary["finished"] = datetime.now().isoformat(timespec="seconds")
    summary["seconds_total"] = round(time.time() - t0, 1)
    write_summary(out_dir, summary)
    for w in summary["warnings"]:
        print(f"WARNING: {w}", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=OUT_DEFAULT)
    ap.add_argument("--dry-run", action="store_true", help="只在 CPU 檢查資料、提示、打分邏輯與輸出路徑，不載權重")
    ap.add_argument("--dry-n", type=int, default=3, help="乾跑時示範幾題牙科（另加 1 句非牙科）")
    ap.add_argument("--no-sanity", action="store_true", help="只跑未微調，不掛 adapter 重算")
    args = ap.parse_args()
    out_dir = (REPO / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        return dry_run(out_dir, args.dry_n)
    return real_run(out_dir, not args.no_sanity)


if __name__ == "__main__":
    sys.exit(main())
