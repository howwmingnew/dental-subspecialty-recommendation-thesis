"""把本庫的程式放回研究時的資料夾結構，讓 training/、evaluation/ 的程式能照原樣執行。

研究時程式與資料在同一個資料夾：<根>/scripts/*.py、<根>/data/、<根>/reports/，
程式之間用扁平匯入（data_utils、eval_kplus1…）或 `scripts.kev_pointer` 套件匯入，
放在 reports/ 底下的腳本用 `Path(__file__).parents[1]` 找根目錄。為了讓公開的程式
與論文數字一字不差，本庫不改這些匯入，而是用這支程式把程式複製進資料根目錄：

    python tools/assemble_layout.py /path/to/data_root
    cd /path/to/data_root && python -m scripts.kev_pointer.run_afast check --seeds 201

資料根目錄應已有 data/（格式見 README）；本程式只新增或覆蓋程式檔，不動資料。
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

# (本庫來源, 資料根目錄下的目的地)
MAPPING = [
    ("training", "scripts"),
    ("evaluation", "scripts"),
    ("evaluation/kev_pointer", "scripts/kev_pointer"),
    ("evaluation/untuned_taide", "scripts/night_untuned_taide"),
    ("evaluation/post_interview_triage", "scripts/post_interview_triage"),
    ("training/bert", "reports/2026-11-25_bert_kplus1"),
    ("evaluation/bert", "reports/2026-11-25_bert_kplus1"),
    ("evaluation/llm_web_compare", "reports/2026-11-25_llm_web_compare"),
    ("evaluation/basemodel_compare", "reports/2026-06-06_basemodel_ft_cmp_clean3ep"),
]


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("用法：python tools/assemble_layout.py <資料根目錄>")
    root = Path(sys.argv[1]).resolve()
    if not (root / "data").is_dir():
        sys.exit(f"{root} 底下沒有 data/，請先放好資料（見 README）")
    n = 0
    for src, dst in MAPPING:
        out = root / dst
        out.mkdir(parents=True, exist_ok=True)
        for f in (HERE / src).iterdir():
            if f.is_file() and f.suffix in (".py", ".sh", ".ps1"):
                shutil.copy2(f, out / f.name)
                n += 1
    # 線上系統：kev_pointer/live.py、llm_web_compare/build_prompts.py、post_interview_triage 會讀 <根>/system/app
    shutil.copytree(HERE / "system", root / "system", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "data", "*.db"))
    print(f"複製 {n} 個程式檔與 system/ 到 {root}")


if __name__ == "__main__":
    main()
