"""逐筆結果 jsonl 的讀寫規矩。

每筆紀錄帶一個 fp（程式＋環境指紋）。續跑時檔裡的紀錄必須全部是同一個 fp，
而且 input / gold / part 要和現在組出來的資料逐題一致；任何一項對不上就 raise。
這是為了避免「改了程式再跑，畫面顯示已完成、判定卻全來自舊紀錄」的假結果。
沒有 fp 欄位的舊紀錄視為 legacy：可以只讀（重新判定），不能拿來續跑。
"""
import hashlib
import json

LEGACY = "legacy"


def make_fingerprint(parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def load(path, fp=None):
    """讀成 {(idx, condition): record}。fp=None 表示只讀：不比對現在的指紋，但檔內必須一致。"""
    if not path.exists():
        return {}
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fps = {r.get("fp", LEGACY) for r in recs}
    if len(fps) > 1:
        raise RuntimeError(f"{path.name} 混了多個版本的紀錄 {sorted(fps)}")
    if fp is not None and fps and fps != {fp}:
        raise RuntimeError(f"{path.name} 是不同程式/環境產生的紀錄 {sorted(fps)}（現在是 {fp}）；"
                           f"請改名或刪掉再跑")
    out = {}
    for r in recs:
        key = (r["idx"], r["condition"])
        if key in out:
            raise RuntimeError(f"{path.name} 有重複紀錄 {key}")
        out[key] = r
    return out


def check_alignment(done, rows, condition, path):
    for r in rows:
        got = done.get((r["idx"], condition))
        if got and (got["input"], got["gold"], got["part"]) != (r["input"], r["gold"], r["part"]):
            raise RuntimeError(f"{path.name} idx {r['idx']} 的 input/gold/part 和現在的資料不一致")


def pending(rows, condition, done):
    return [r for r in rows if (r["idx"], condition) not in done]
