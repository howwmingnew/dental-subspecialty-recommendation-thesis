"""
牙科分科 LLM 準確性評估腳本
支援 OpenAI 相容格式 (OpenAI, Gemini via proxy, Ollama, etc.) 與 Anthropic API
"""

import json
import os
import re
import time
import csv
from datetime import datetime
from collections import defaultdict

# ─────────────────────────────────────────────
# 設定區（使用者修改這裡）
# ─────────────────────────────────────────────

TEST_FILE = "data/test__1_.jsonl"     # 測試資料路徑
OUTPUT_DIR = "eval_results"      # 結果輸出資料夾

# 要測試的模型清單，可自行新增
MODELS = [
    # {
    #     "name": "gpt-4o",
    #     "provider": "openai",           # openai | anthropic | openai_compat
    #     "model_id": "gpt-4o",
    #     "api_key_env": "OPENAI_API_KEY",
    #     "base_url": None,               # None = 預設官方 endpoint
    # },
    # {
    #     "name": "gpt-4o-mini",
    #     "provider": "openai",
    #     "model_id": "gpt-4o-mini",
    #     "api_key_env": "OPENAI_API_KEY",
    #     "base_url": None,
    # },
    # {
    #     "name": "claude-sonnet-4",
    #     "provider": "anthropic",
    #     "model_id": "claude-sonnet-4-20250514",
    #     "api_key_env": "ANTHROPIC_API_KEY",
    #     "base_url": None,
    # },
    # {
    #     "name": "gemini-2.0-flash",
    #     "provider": "openai_compat",   # Gemini 支援 OpenAI 相容格式
    #     "model_id": "gemini-2.0-flash",
    #     "api_key_env": "GEMINI_API_KEY",
    #     "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
    # },
    # {
    #     "name": "llama3-local",
    #     "provider": "openai_compat",   # Ollama 本地模型
    #     "model_id": "llama3",
    #     "api_key_env": None,           # None = 不需要 key
    #     "base_url": "http://localhost:11434/v1",
    # },
    {
        "name": "qwen2.5-1.5b",
        "provider": "openai_compat",
        "model_id": "qwen2.5-1.5b-instruct",
        "api_key_env": None,
        "base_url": "http://localhost:1234/v1",
    },
    {
        "name": "gemma-4-e2b-iq2m",
        "provider": "openai_compat",
        "model_id": "gemma-4-e2b-it@iq2_m",
        "api_key_env": None,
        "base_url": "http://localhost:1234/v1",
    },
    {
        "name": "gemma-4-e2b-q4kxl",
        "provider": "openai_compat",
        "model_id": "gemma-4-e2b-it@q4_k_xl",
        "api_key_env": None,
        "base_url": "http://localhost:1234/v1",
    },
    {
        "name": "gemma-4-31b",
        "provider": "openai_compat",
        "model_id": "gemma-4-31b-it",
        "api_key_env": None,
        "base_url": "http://localhost:1234/v1",
    },
]

# 推論用的 System Prompt（可依需求調整）
SYSTEM_PROMPT = """你是一位台灣牙科醫院的分診助理。
請根據病患描述，判斷應掛哪個科別，只輸出科別名稱，格式如下：
科別：XXX

可選科別如下：
- 家庭牙科
- 牙周病科
- 牙髓病科
- 口腔顎面外科
- 齒顎矯正科
- 贋復假牙科
- 特殊需求牙科
- 一般行政/櫃檯事務

不要輸出任何其他說明或分析，只輸出「科別：XXX」。"""

DELAY_BETWEEN_CALLS = 0.5   # 每次 API 呼叫間隔（秒），避免 rate limit
MAX_RETRIES = 3              # API 呼叫失敗最大重試次數

# ─────────────────────────────────────────────
# 核心邏輯
# ─────────────────────────────────────────────

def load_test_data(filepath):
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def extract_category(text):
    """從模型輸出中擷取科別"""
    match = re.search(r"科別[：:]\s*(.+)", text.strip())
    if match:
        return match.group(1).strip()
    return text.strip()  # fallback


def call_openai_compat(model_cfg, user_input):
    """呼叫 OpenAI 或相容格式的 API"""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("請安裝 openai 套件：pip install openai")

    api_key = os.environ.get(model_cfg["api_key_env"]) if model_cfg["api_key_env"] else "dummy"
    kwargs = {"api_key": api_key}
    if model_cfg.get("base_url"):
        kwargs["base_url"] = model_cfg["base_url"]

    client = OpenAI(**kwargs)
    response = client.chat.completions.create(
        model=model_cfg["model_id"],
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_input},
        ],
        temperature=0,
        max_tokens=50,
    )
    return response.choices[0].message.content.strip()


def call_anthropic(model_cfg, user_input):
    """呼叫 Anthropic API"""
    try:
        import anthropic
    except ImportError:
        raise ImportError("請安裝 anthropic 套件：pip install anthropic")

    api_key = os.environ.get(model_cfg["api_key_env"])
    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model=model_cfg["model_id"],
        max_tokens=50,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_input}],
    )
    return message.content[0].text.strip()


def call_model(model_cfg, user_input):
    for attempt in range(MAX_RETRIES):
        try:
            provider = model_cfg["provider"]
            if provider == "anthropic":
                return call_anthropic(model_cfg, user_input)
            else:  # openai or openai_compat
                return call_openai_compat(model_cfg, user_input)
        except Exception as e:
            print(f"    ⚠️  第 {attempt+1} 次嘗試失敗：{e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
    return "ERROR"


def evaluate_model(model_cfg, test_data):
    model_name = model_cfg["name"]
    print(f"\n{'='*50}")
    print(f"🔍 評估模型：{model_name}")
    print(f"{'='*50}")

    results = []
    correct = 0

    for i, item in enumerate(test_data):
        user_input = item["input"]
        expected = extract_category(item["output"])

        raw_output = call_model(model_cfg, user_input)
        predicted = extract_category(raw_output)
        is_correct = predicted == expected

        if is_correct:
            correct += 1

        results.append({
            "index": i + 1,
            "input": user_input,
            "expected": expected,
            "predicted": predicted,
            "raw_output": raw_output,
            "correct": is_correct,
        })

        status = "✅" if is_correct else "❌"
        print(f"  [{i+1:3d}/{len(test_data)}] {status}  預期：{expected}  |  預測：{predicted}")

        if i < len(test_data) - 1:
            time.sleep(DELAY_BETWEEN_CALLS)

    accuracy = correct / len(test_data) * 100
    print(f"\n📊 {model_name} 整體準確率：{accuracy:.1f}% ({correct}/{len(test_data)})")
    return results, accuracy


def compute_per_category_stats(results):
    """計算每個科別的準確率"""
    stats = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in results:
        cat = r["expected"]
        stats[cat]["total"] += 1
        if r["correct"]:
            stats[cat]["correct"] += 1
    return {
        cat: {
            "total": v["total"],
            "correct": v["correct"],
            "accuracy": v["correct"] / v["total"] * 100,
        }
        for cat, v in stats.items()
    }


def save_results(model_name, results, accuracy, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = model_name.replace("/", "_").replace(":", "_")

    # 儲存詳細 CSV
    csv_path = os.path.join(output_dir, f"{safe_name}_{timestamp}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["index", "input", "expected", "predicted", "correct", "raw_output"]
        )
        writer.writeheader()
        writer.writerows(results)

    # 儲存摘要 JSON（方便後續彙整）
    per_cat = compute_per_category_stats(results)
    summary = {
        "model": model_name,
        "timestamp": timestamp,
        "overall_accuracy": round(accuracy, 2),
        "total": len(results),
        "correct": sum(1 for r in results if r["correct"]),
        "per_category": per_cat,
    }
    json_path = os.path.join(output_dir, f"{safe_name}_{timestamp}_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"  💾 詳細結果：{csv_path}")
    print(f"  💾 摘要報告：{json_path}")
    return summary


def print_final_summary(summaries):
    print(f"\n{'='*50}")
    print("📋 最終比較")
    print(f"{'='*50}")
    print(f"{'模型':<25} {'準確率':>8} {'正確/總計':>12}")
    print("-" * 50)
    for s in sorted(summaries, key=lambda x: -x["overall_accuracy"]):
        print(f"{s['model']:<25} {s['overall_accuracy']:>7.1f}% {s['correct']:>5}/{s['total']:<5}")


# ─────────────────────────────────────────────
# 主程式
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("🦷 牙科分科 LLM 評估工具")
    print(f"載入測試資料：{TEST_FILE}")

    test_data = load_test_data(TEST_FILE)
    print(f"共 {len(test_data)} 筆測試資料\n")

    all_summaries = []

    for model_cfg in MODELS:
        results, accuracy = evaluate_model(model_cfg, test_data)
        summary = save_results(model_cfg["name"], results, accuracy, OUTPUT_DIR)
        all_summaries.append(summary)

    print_final_summary(all_summaries)
    print(f"\n✅ 所有結果已儲存至 ./{OUTPUT_DIR}/")
