"""Phase 2 排隊執行：seed-201 方格 → 依 val NLL 選設定 → 閘門 → A-cont seed-201、B seed-202/203。

用 Start-Process 開獨立視窗跑（關掉 Claude 也不會停）：

  Start-Process -FilePath $PY -WorkingDirectory $REPO -ArgumentList "-X","utf8","-m","scripts.kev_pointer.run_phase2"

每個 run 都是獨立子進程（train_b --resume）；已完成（DONE）的直接略過，所以整個排隊可以重複啟動。
子進程失敗會用 --resume 重試一次，再失敗就寫 phase2/QUEUE_FAILED.json 並停止。
方格與選法（決策 9 變更版，使用者 2026-10-12 同意）：LoRA 與 head 同 lr ∈ {2e-5, 5e-5} × epoch {2, 3}，
每組 one-cycle 跑完，選最後一個 epoch val NLL（線上條件）最低的一組。
閘門（研究報告 §5.3-5，比 afast/val_A_summary.json 的 A-live）：val top-1 比 A 少超過 8 題、或 OTHER recall 比 A 低，就停。
結果：phase2/queue_status.json（隨時更新）、phase2/selection.json、phase2/gate_seed201.json。
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts.kev_pointer import REPO

OUT = REPO / "reports/2026-09_kev_pointer/phase2"
RUNS = REPO / "adapters/kev-pointer"
A_SUMMARY = REPO / "reports/2026-09_kev_pointer/afast/val_A_summary.json"
A_VAL = REPO / "reports/2026-09_kev_pointer/afast/val_A_seed{seed}.jsonl"
GRID = [(2e-5, 3), (5e-5, 3), (2e-5, 2), (5e-5, 2)]
TOP1_DROP_MAX = 8


def _write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _name(arm, seed, lr, epochs):
    return f"{arm}_seed{seed}_lr{lr:g}_ep{epochs}"


def run(arm, seed, lr, epochs, status):
    name = _name(arm, seed, lr, epochs)
    rd = RUNS / name
    if (rd / "DONE").exists():
        status[name] = "done"
        return json.loads((rd / "DONE").read_text(encoding="utf-8"))
    cmd = [sys.executable, "-X", "utf8", "-m", "scripts.kev_pointer.train_b", "--arm", arm, "--seed", str(seed),
           "--lr", str(lr), "--epochs", str(epochs), "--resume"]
    for attempt in (1, 2):
        status[name] = f"running (attempt {attempt}, since {time.strftime('%H:%M')})"
        _write("queue_status.json", status)
        # 離線：權重都在本機；save_pretrained 會想上 HF 查 gated 的 TAIDE 設定（401），網路卡住會拖住訓練
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
        with open(OUT / f"{name}.log", "a", encoding="utf-8") as log:
            code = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        if code == 0 and (rd / "DONE").exists():
            status[name] = "done"
            _write("queue_status.json", status)
            return json.loads((rd / "DONE").read_text(encoding="utf-8"))
    status[name] = f"failed (exit {code})"
    _write("queue_status.json", status)
    _write("QUEUE_FAILED.json", {"run": name, "exit": code, "log": f"{name}.log"})
    raise SystemExit(f"{name} 失敗兩次，排隊停止")


def _last_epoch(done):
    val = done["val"]
    return val[max(val, key=lambda k: int(k.removeprefix("epoch")))]


def select(results):
    rows = [{"lr": lr, "epochs": ep, **_last_epoch(d)} for (lr, ep), d in results.items()]
    best = min(rows, key=lambda r: (r["nll"], r["lr"], r["epochs"]))
    return best, rows


def _load_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def disagreement(seed, b_run):
    """B 和 A-live 在 val 上「答對與否」不一致的題數 D（研究報告決策 4 的門檻要用）。"""
    a = {r["idx"]: r for r in _load_jsonl(str(A_VAL).format(seed=seed)) if r["condition"] == "raw"}
    a.update({r["idx"]: r for r in _load_jsonl(str(A_VAL).format(seed=seed)) if r["condition"] == "live"})
    rd = RUNS / b_run
    last = max(int(p.stem.removeprefix("val_epoch")) for p in rd.glob("val_epoch*.jsonl"))
    b = {r["idx"]: r for r in _load_jsonl(rd / f"val_epoch{last}.jsonl")}
    assert set(a) == set(b)
    return sum((a[i]["top1"] == a[i]["gold"]) != (b[i]["top1"] == b[i]["gold"]) for i in a)


def gate(best, seed=201):
    a = json.loads(A_SUMMARY.read_text(encoding="utf-8"))[f"seed{seed}"]["live"]
    reasons = []
    if a["top1"] - best["top1"] > TOP1_DROP_MAX:
        reasons.append(f"val top-1 {best['top1']} 比 A-live {a['top1']} 少超過 {TOP1_DROP_MAX} 題")
    if best["other_recall"] < a["other_recall"]:
        reasons.append(f"OTHER recall {best['other_recall']} 低於 A-live {a['other_recall']}")
    return {"passed": not reasons, "reasons": reasons, "A_live": a, "B": best}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    status = {"started": time.strftime("%Y-%m-%d %H:%M")}
    results = {(lr, ep): run("B", 201, lr, ep, status) for lr, ep in GRID}
    best, rows = select(results)
    _write("selection.json", {"rule": "最後一個 epoch 的 val NLL（線上條件）最低", "chosen": best, "grid": rows})
    g = gate(best)
    g["D_seed201"] = disagreement(201, _name("B", 201, best["lr"], best["epochs"]))
    _write("gate_seed201.json", g)
    if not g["passed"]:
        status["stopped"] = "Phase 2 閘門沒過，不跑其他 seed"
        _write("queue_status.json", status)
        return 2
    lr, ep = best["lr"], best["epochs"]
    run("Acont", 201, lr, ep, status)
    d = {"seed201": g["D_seed201"]}
    for seed in (202, 203):
        run("B", seed, lr, ep, status)
        d[f"seed{seed}"] = disagreement(seed, _name("B", seed, lr, ep))
    status["finished"] = time.strftime("%Y-%m-%d %H:%M")
    status["D_val"] = d
    _write("queue_status.json", status)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001  獨立視窗跑，錯誤要留在檔案裡才看得到
        import traceback
        OUT.mkdir(parents=True, exist_ok=True)
        _write("QUEUE_FAILED.json", {"traceback": traceback.format_exc(), "time": time.strftime("%Y-%m-%d %H:%M")})
        raise
