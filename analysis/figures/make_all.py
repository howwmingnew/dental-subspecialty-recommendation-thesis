"""重畫全部 8 張圖：python make_all.py（在本資料夾或任何地方執行都可）。

每支程式各自檢查版面（文字出界、重疊就失敗）；fig4_1、fig4_2 另外核對
數字，對不上會回傳非 0。任何一張失敗，這支程式也回傳非 0。
"""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ["fig1_1.py", "fig3_1.py", "fig3_2.py", "fig3_3.py", "fig3_4.py", "fig3_5.py",
           "fig4_1.py", "fig4_2.py"]


def main():
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    failed = []
    for name in SCRIPTS:
        print(f"=== {name}", flush=True)
        r = subprocess.run([sys.executable, str(HERE / name)], cwd=HERE,
                           env=env)
        if r.returncode:
            failed.append(name)
    print("全部完成" if not failed else f"失敗：{failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
