"""量測 K+1 訓練資料（clean train + augments + other_augment train 236）在 new prompt 下的 token 長度分佈。
決定能否安全降 MAX_SEQ_LENGTH（不截斷到 response 標籤）。CPU only，不載模型。"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from data_utils import load_jsonl, split_other_data

import inference_finetuned as inf

SYS = inf.SYSTEM_PROMPT_NEW

_which = sys.argv[1] if len(sys.argv) > 1 else "gemma"
if _which == "taide":
    from transformers import AutoProcessor
    _proc = AutoProcessor.from_pretrained("taide-12b-dental-pilot-clean-best-acc")
    tok = _proc.tokenizer  # inner tokenizer
    print("[tokenizer=TAIDE]")
else:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gemma4-e2b-dental-pilot-clean-best-acc")
    print("[tokenizer=Gemma]")

AUG = ["admin","pulp","ortho","perio","special","family","oms","prostho"]
data = load_jsonl("data/clean/train.jsonl")
for a in AUG:
    p = f"data/augment/{a}_augment.jsonl"
    if Path(p).exists():
        data += load_jsonl(p)
other_all = load_jsonl("data/augment/other_augment.jsonl")
other_train, _ = split_other_data(other_all, val_size=26, seed=42)
data += other_train

lens = []
resp_safe_at = {640: 0, 704: 0, 768: 0}
for x in data:
    msgs = [{"role":"system","content":SYS},{"role":"user","content":x["input"]},
            {"role":"assistant","content":x["output"]}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    ids = tok(text)["input_ids"]
    n = len(ids)
    lens.append(n)
    # response token 數（assistant 內容）
    rtok = len(tok(x["output"])["input_ids"])
    for cap in resp_safe_at:
        if n <= cap:  # 整筆未被截斷 → response 必然完整
            resp_safe_at[cap] += 1

lens.sort()
N = len(lens)
def pct(p): return lens[min(N-1, int(N*p))]
print(f"N={N}  min={lens[0]}  p50={pct(.5)}  p90={pct(.9)}  p95={pct(.95)}  p99={pct(.99)}  max={lens[-1]}")
print(f"超過 640 的筆數：{sum(1 for l in lens if l>640)}  超過704：{sum(1 for l in lens if l>704)}  超過768：{sum(1 for l in lens if l>768)}")
for cap in sorted(resp_safe_at):
    print(f"  seq={cap}: {resp_safe_at[cap]}/{N} 筆完整未截（{100*resp_safe_at[cap]/N:.1f}%）；被截 {N-resp_safe_at[cap]} 筆")
