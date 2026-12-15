"""從 .env 風格的檔案載入環境變數（給翻譯 API 金鑰用）。

設計原則
--------
1. **絕不印出金鑰值**。只回報「找到哪幾個變數名」，方便 debug 又不會讓金鑰
   出現在終端機捲動記錄、log 檔或截圖裡。
2. **已存在的環境變數優先**。若使用者已經 `export AZURE_TRANSLATOR_KEY=...`，
   檔案裡的值不會覆蓋它 —— 命令列的臨時設定應該勝過設定檔。
3. **空值視同未設定**。`.env.translate` 裡沒填的那幾格會留空，
   不可以把空字串塞進環境變數，否則下游的 fail-fast 檢查會被騙過去。
4. 檔案不存在不是錯誤（使用者可能純用 export），靜靜回傳空集合即可。

用法
----
    from load_env_file import load_env_file
    loaded = load_env_file()          # 預設讀專案根目錄的 .env.translate
    print(f"已載入: {sorted(loaded)}")  # 只有變數名，沒有值
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = ROOT / ".env.translate"


def parse_env_file(path):
    """解析 .env 檔，回傳 {變數名: 值} 的新 dict。不碰環境變數。

    支援的格式：
      KEY=value          一般情形
      KEY=              空值（會被過濾掉，不回傳）
      # comment          整行註解
      export KEY=value   容忍 shell 風格的 export 前綴

    值兩側的引號與空白會被去掉 —— 使用者很容易手滑貼成 KEY="abc" 或多打空格。
    """
    result = {}
    with open(path, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" not in line:
                raise ValueError(
                    f"{path} 第 {lineno} 行格式錯誤（缺少等號）：{line[:40]!r}"
                )
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'").strip()
            if value:
                result[key] = value
    return result


def load_env_file(path=DEFAULT_ENV_FILE, override=False):
    """把檔案裡的變數放進 os.environ，回傳實際載入的變數名集合（不含值）。

    Args:
        path: .env 檔路徑。不存在則回傳空 set，不視為錯誤。
        override: True 時覆蓋已存在的環境變數。預設 False（命令列 export 優先）。
    """
    path = Path(path)
    if not path.exists():
        return set()

    loaded = set()
    for key, value in parse_env_file(path).items():
        if not override and os.environ.get(key):
            continue
        os.environ[key] = value
        loaded.add(key)
    return loaded


def report_key_status(names, env_file=DEFAULT_ENV_FILE):
    """回傳每個變數名「有沒有值」的字串報告。永遠不顯示值本身。"""
    lines = [f"金鑰設定檔：{env_file}"]
    for name in names:
        mark = "✅ 已設定" if os.environ.get(name) else "⬜ 未設定"
        lines.append(f"  {mark}  {name}")
    return "\n".join(lines)
