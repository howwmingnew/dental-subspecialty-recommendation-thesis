"""A 臂：逐字照搬線上 app/asr_taide_service.py 的 _triage()（106–160 行）。

唯一的改動是把 normalize 拿到外面，由呼叫端決定要不要做（A-raw / A-live），
以及多回傳 softmax 之前的 9 維加總 log-prob（A-T 離線擬合溫度要用）。
其餘（chat template、9 次完整 forward、加總「科別：{cat}」的 token log-prob、NaN guard、
float32 softmax、穩定排序、label2 跳過 OTHER）都不改。
"""
import torch

OTHER_LABEL = "OTHER"


def triage_sums(model, proc, text, candidates, system_prompt):
    """回傳每個候選的 label token log-prob 加總（python float，等同線上 scores）。"""
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
    ]
    prompt_text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if hasattr(proc, "tokenizer"):
        prompt_len = proc(text=prompt_text, return_tensors="pt")["input_ids"].shape[1]
    else:
        prompt_len = proc(prompt_text, return_tensors="pt")["input_ids"].shape[1]

    scores = []
    for cat in candidates:
        full = prompt_text + f"科別：{cat}"
        if hasattr(proc, "tokenizer"):
            enc = proc(text=full, return_tensors="pt").to(model.device)
        else:
            enc = proc(full, return_tensors="pt").to(model.device)
        label_ids = enc["input_ids"][0][prompt_len:]
        if len(label_ids) == 0:
            scores.append(float("-inf"))
            continue
        with torch.no_grad():
            logits = model(**enc).logits[0].float()
        total = 0.0
        for j, tok_id in enumerate(label_ids):
            pos = prompt_len + j - 1
            if 0 <= pos < logits.shape[0]:
                lp = torch.log_softmax(logits[pos], dim=-1)[tok_id].item()
                if lp == lp:  # nan guard
                    total += lp
        scores.append(total)
    return scores


class InputIdsOnly:
    """把 forward 改成只傳 input_ids（confidence_kplus1.score_case 的呼叫方式）。

    只用在交叉比對打分邏輯。線上 _triage() 傳的是 **enc（含 attention_mask / token_type_ids），
    走不同的 attention 路徑；TAIDE 的 logits 是 bf16，兩條路徑的機率可差到約 0.03
    （2026-10-07 診斷：test idx89）。正式打分一律用線上路徑，不要用這個包裝。
    """

    def __init__(self, model):
        self.model = model
        self.device = model.device

    def __call__(self, **enc):
        return self.model(input_ids=enc["input_ids"])


def rank_from_sums(scores, candidates):
    """線上 _triage() 的排序段：softmax → 穩定排序 → top1 / label2（跳過 OTHER）。

    另回傳 top2（排序第二，可以是 OTHER），對齊 2026-05 top2_kplus1.py 的定義。
    """
    probs = torch.softmax(torch.tensor(scores, dtype=torch.float32), dim=0).tolist()
    ranked = sorted(zip(candidates, probs), key=lambda x: -x[1])
    top1 = ranked[0][0]
    is_other = (top1 == OTHER_LABEL)
    label2 = None
    if not is_other:
        for cat, _ in ranked[1:]:
            if cat != OTHER_LABEL:
                label2 = cat
                break
    return {
        "probs": probs,
        "top1": top1,
        "top2": ranked[1][0],
        "label2": label2,
        "is_other": is_other,
        "p1": ranked[0][1],
        "p2": ranked[1][1],
    }
