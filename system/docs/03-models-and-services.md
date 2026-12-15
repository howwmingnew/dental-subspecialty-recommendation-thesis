# 模型設定與服務拓撲(ASR + TAIDE)

> 本文件目的：把散落在 `app/config.py`、`app/.env.example`、`app/asr_taide_service.py`、
> `app/reply_audio.py`、`app/gateway.py`、`app/intake/generator.py`、`deploy/deploy_notes.md`、
> `docs/deployment-spec.md` 裡的模型參數彙整成一份「陌生人也能照著找到模型設定」的對照表。
> `README.md:66,85,95` 與 `deploy/deploy_notes.md:5,64` 都指向本檔——在此之前它不存在
> （`CLAUDE.md:94` 明確記著這件事）。
>
> **原則**：每個具體數字/設定都附 `file:line` 來源；本 repo 查不到的一律寫「未在本 repo 記載」，
> 不用臆測填補。面向醫師/病歷的文字用 PI（現病史），程式內部識別字（如 `hpi_qa`、HPI 相關函式名）
> 照原樣不改。

---

## 1. 三服務拓撲

```mermaid
flowchart LR
    Browser["瀏覽器<br/>錄音 / 打字輸入"] -->|http/https| GW
    subgraph GW["gateway.py — :8000<br/>無需 GPU · py3.12"]
        direction TB
        G1["托管前端 /<br/>問診 /intake/*<br/>回饋 /api/feedback<br/>互動紀錄 /api/track"]
    end
    GW -->|"/asr /triage /pipeline<br/>/v1/chat/completions"| ASR
    subgraph ASR["asr_taide_service.py — :8001<br/>GPU · py3.12 venv"]
        direction TB
        A1["Breeze-ASR ×2（國語/台語）"]
        A2["TAIDE-12B 4-bit + K+1 LoRA adapter"]
    end
    GW -->|"語音回覆：依科別讀預錄 wav"| WAV["web/audio/reply/{zh,tw}/*.wav<br/>（2026-11-29 起取代 TTS 服務）"]
```

兩個服務、兩個獨立進程（2026-11-29 起拿掉 TTS 服務 :8002，不再有 py3.10 / WSL 環境）：

| 服務 | 埠 | 需要 GPU？ | Python / venv | 角色 |
|---|---|:---:|---|---|
| `app/gateway.py` | 8000 | 否 | 任意（py3.12） | FastAPI 總入口：托管前端、串接下游、問診/病歷/回饋/互動紀錄 API |
| `app/asr_taide_service.py` | 8001 | 是 | py3.12 | Breeze-ASR 雙語聽打 + TAIDE-12B 4-bit 分診 + 自建 `/v1/chat/completions` |

（拓撲與埠號對照 `docs/deployment-spec.md:80-84`；GPU 需求標注同表。）

**為什麼拆兩個進程**：gateway 只串接、不吃 GPU；模型全在 :8001（py3.12）。兩個服務各自獨立進程讓「換碼只重啟一個服務」「GPU 服務掛了不連累 gateway」成為可能（`deploy/deploy_notes.md` §5.10 談到重啟腳本互搶時，正是以服務為單位處理）。**語音回覆不再即時合成**：回覆只會說 9 句固定的話（7 個牙科科別、櫃檯、非牙科），改播預錄 wav——`app/web/audio/reply/zh/`（國語，當初用 BreezyVoice 一次生成、Breeze-ASR 檢查過）與 `app/web/audio/reply/tw/`（台語，人工錄製）；`app/reply_audio.py` 把科別對到檔案，gateway 塞進串流 `done` 事件的 `audio_b64`。語言用首頁「辨識語言」（`lang`，不認得就用 zh）；盲測（`TRIAGE_BLIND`）不送音檔。語速仍由瀏覽器端「回覆語速」滑桿（`playbackRate`）調。（原本三進程、兩個 venv 的說明：BreezyVoice 依賴 `ttsfrd`，只有 cp310 wheel，僅供參考。）

gateway 對下游的呼叫與失敗處理，見第 7 節「VRAM 與降級模式」。

---

## 2. 模型一覽表

路徑類預設值全部對應 **2026-06-12 雲端 pod**（`config.py:2` 註解），格式是 `/root/vram_test/...`，**在別台機器上必須覆寫**；HuggingFace 模型 ID 因為是線上識別字、不是本機路徑，不需要因為換機器而覆寫。

| 用途 | HuggingFace ID / 來源 | Gated？ | 大小 | 載到哪個服務 | 環境變數（來源） | 預設值 |
|---|---|:---:|---|---|---|---|
| ASR（國語/中英） | `MediaTek-Research/Breeze-ASR-25` | 否 | 下載 ~3GB（`app/config.py:6` 註解「各 ~3GB」；`docs/deployment-spec.md:70`）；fp16 常駐 3.09GB／推理峰值 4.73GB（`docs/deployment-spec.md:15`） | asr_taide_service :8001 | `ASR_MODEL_ZH`（`app/config.py:7`） | `MediaTek-Research/Breeze-ASR-25` |
| ASR（台語） | `MediaTek-Research/Breeze-ASR-26` | 否 | 下載 ~3GB（同上，`docs/deployment-spec.md:69`）；fp16 常駐 3.09GB／推理峰值 4.73GB（`docs/deployment-spec.md:14`） | asr_taide_service :8001 | `ASR_MODEL_TW`（`app/config.py:8`） | `MediaTek-Research/Breeze-ASR-26` |
| ASR（向後相容單模型變數） | 同 `ASR_MODEL_ZH` 的值 | — | — | **未見程式碼實際引用**：`asr_taide_service.py:48-56` 只讀 `ASR_MODEL_ZH`/`ASR_MODEL_TW`，不讀 `ASR_MODEL` | `ASR_MODEL`（`app/config.py:9`） | 等於 `ASR_MODEL_ZH`（`os.environ.get("ASR_MODEL", ASR_MODEL_ZH)`，`app/config.py:9`）；`app/.env.example:17` 也列了這個變數 |
| TAIDE-12B base | `taide/Gemma-3-TAIDE-12b-Chat-2602` | **是**（gated，需 HF 帳號＋在模型頁同意授權＋token） | 24GB／6 shards（`docs/deployment-spec.md:67`）；4-bit NF4 常駐 8.52GB／推理峰值 8.68GB（`docs/deployment-spec.md:16`） | asr_taide_service :8001 | `TAIDE_DIR`（`app/config.py:10`） | `/root/vram_test/taide_model`（**⚠ 雲端 pod 路徑，別台機器一定要覆寫**） |
| K+1 LoRA adapter | 自訓（見第 3 節） | 權重**不進版控**（`CLAUDE.md:93`） | 565MB（`docs/deployment-spec.md:68`） | asr_taide_service :8001，掛在 TAIDE base 上 | `ADAPTER_DIR`（`app/config.py:11`） | `/root/vram_test/adapter_kplus1`（**⚠ 雲端 pod 路徑，務必覆寫**） |
| ~~BreezyVoice（TTS 權重）~~ | `MediaTek-Research/BreezyVoice` | 否 | **2026-11-29 起已拿掉**，只在一次性預錄國語回覆音檔時用過；原記載：下載 ~2GB、fp16 常駐 1.75GB／推理峰值 2.46GB | （已移除） | `BREEZYVOICE_MODEL_DIR` 已刪 | — |
| ~~BreezyVoice 程式碼 repo~~ | — | — | — | （已移除） | `BREEZYVOICE_REPO` 已刪 | — |
| HPI/PI 現病史生成 | **無獨立模型**——重用 TAIDE base（見第 4 節） | — | — | asr_taide_service :8001 的 `/v1/chat/completions` | `GEN_BASE_URL` / `GEN_MODEL`（`app/intake/generator.py:37-38`） | 見下方「⚠ 文件與程式碼不一致」 |

（2026-11-29 起已拿掉 TTS，`TTS_PROMPT_WAV`／`TTS_PROMPT_TEXT`／`TTS_DEFAULT_SPEED` 等設定已刪除，本段僅供參考：原用於 zero-shot 音色參考與 ffmpeg atempo 語速。）

### ⚠ 文件與程式碼不一致：`GEN_BASE_URL` / `GEN_MODEL` 的「預設值」

- **程式碼實際行為**（未設環境變數時）：`GEN_BASE_URL` 預設是 `f"{config.ASR_TAIDE_URL}/v1"`（即 `http://127.0.0.1:8001/v1`），`GEN_MODEL` 預設是字串 `"taide-base"`（`app/intake/generator.py:37-38`）。也就是說**不設定任何環境變數時，HPI 生成打的就是同一顆 TAIDE base**，不需要第二顆模型。
- **`app/.env.example:41-44` 寫的卻是**：註解說「預設指向本地 Ollama」，並列出 `GEN_BASE_URL=http://localhost:11434/v1`、`GEN_MODEL=qwen2.5:7b`。這與程式碼的實際預設值**不一致**——`.env.example` 這兩行其實是「本機開發若不跑 TAIDE 服務時的替代設定範例」（呼應 `app/intake/generator.py:13-15` 的 docstring：本機無 TAIDE 時可指向 LM Studio / Ollama 等 OpenAI 相容端點），但寫法讓人誤以為這是預設值。**以程式碼（`generator.py:37-38`）為準**：不設環境變數 = 打 TAIDE base；要接 Ollama/LM Studio 才需要顯式設這兩個變數。
- `GEN_MODEL` 送到 `asr_taide_service.py` 的 `/v1/chat/completions` 後**不會被用來選擇權重**——`ChatReq.model` 只是原樣塞回回應的 `"model"` 欄位（`app/asr_taide_service.py:194,229`），實際生成永遠用 `_state["taide"]` 這顆常駐權重。

其餘生成相關環境變數：`GEN_TIMEOUT`（`app/intake/generator.py:42`，預設 `120` 秒，含排隊等 GPU 的時間；2026-11-11 從 30 秒調高，因為多台平板同時送出時排在後面的會逾時降級；`app/.env.example:47`）。

---

## 3. K+1 LoRA adapter

- **名稱**：`start.ps1:21` 目前指向 `taide-12b-dental-kplus1-clean-seed-201-best-acc`（上游 repo 同系列還有 seed-202/-202-best-acc/-203/-203-best-acc，見 `docs/upstream-benchmark-index.md` 第 141 行「adapters/」一節）。
- **掛在哪**：`asr_taide_service.py:66` 用 `PeftModel.from_pretrained(m, config.ADAPTER_DIR).eval()` 把 adapter 掛在 4-bit TAIDE base 上。
- **做什麼**：對「8 科 + OTHER」共 9 個候選（`CANDIDATES = LABELS + [OTHER_LABEL]`，`app/asr_taide_service.py:103`，標籤定義見 `app/prompts.py:25-29`）逐一算該候選 label token 的 log-prob 加總，取 softmax 排序（`app/asr_taide_service.py:106-144`）；排序最高分是 top1，若 top1 不是 OTHER，再從其餘候選裡找下一個非 OTHER 的當作 top2（`app/asr_taide_service.py:145-160`）。**這個分數只拿來排序，不當信心門檻用**——並列兩科由醫師定案，這點在程式註解（`app/asr_taide_service.py:100-102`）與 `CLAUDE.md:53` 都特別強調。
- **權重不進版控**：`CLAUDE.md:93`「模型權重不進 git（見 `.gitignore`：`*.safetensors`、`adapters/`、`app/data/` 等）」；`deploy/deploy_notes.md` 第 8 節「本機備份清單」也把 `adapter_kplus1/` 列為必須另外備份的檔案（不在 git 裡）。
- **重訓所需材料在上游 repo 哪裡**（皆依 `docs/upstream-benchmark-index.md` 核對，路徑以該索引為準）：
  - 分科 prompt / 8 科標籤（canonical 真相來源）：`scripts/finetune_gemma4_e2b.py`（`SYSTEM_PROMPT` + `CATEGORIES`）；下游服務碼對齊來源是 `scripts/inference_finetuned.py`（`SYSTEM_PROMPT_NEW`，K+1 9 候選）——`docs/upstream-benchmark-index.md:16`
  - 推理路徑對齊（`AutoProcessor` 兩段式 chat template，見第 6 節）：`scripts/inference_finetuned.py`（`load_model`/`predict`）——`docs/upstream-benchmark-index.md:17`
  - 目前 `start.ps1` 用的那顆 adapter 本體：`adapters/taide-12b-dental-kplus1-clean-seed-201-best-acc/`——`docs/upstream-benchmark-index.md:18`，`start.ps1:21`
  - 重訓 K+1 adapter 的指令：`scripts/finetune_gemma4_e2b.py --kplus1 --new-prompt`（base 切換邏輯在 `model_families.py`）；批次重訓用 `scripts/run_kplus1_multimodel.sh` / `run_kplus1_resume.sh`（後者可冪等 resume）——`docs/upstream-benchmark-index.md:20`
  - adapter 權重目錄結構（109 個子目錄、`r=32/alpha=64`、命名規則、同系列 seed-202/-203 對照）——`docs/upstream-benchmark-index.md:137-141`
  - 完整訓練/裁定 pipeline 順序（`deleak_splits → apply_*_corrections → measure_seq_len → finetune_* → eval_kplus1/eval_qwen35 → confidence/rank/top2/self_consistency/probe_rule_hint → ensemble_* → audit_collisions/relabel_score → export_relabel_questions → gen_apps_script →〔醫師〕→ apply_verdicts/analyze_verdicts → 簡報`）——`docs/upstream-benchmark-index.md:113`
  - 更細節的逐步操作（例如訓練超參數、資料前處理細節）該索引未逐條展開，**見上游 repo**（本庫的 `training/`、`evaluation/`），不在本文件臆測。

---

## 4. 一顆 base 雙用

`asr_taide_service.py` 只載入**一份** 4-bit TAIDE 權重，靠 PEFT 的 adapter 開關切換兩種用途（`app/asr_taide_service.py:187-230`；設計說明見 `CLAUDE.md:51-55`）：

| 用途 | 怎麼做 | 對應程式碼 |
|---|---|---|
| 分診 | 掛 K+1 LoRA adapter（載入時常駐，見 `asr_taide_service.py:66`） | `/triage`、`/pipeline` 端點呼叫 `_triage()`（`app/asr_taide_service.py:106-160,172-184`） |
| PI（現病史）/ 時間軸生成 | `with model.disable_adapter():` 暫時停用 adapter，改用 base instruct 生成 | `/v1/chat/completions` 端點（`app/asr_taide_service.py:198-230`，`disable_adapter()` 在第 220 行） |

**為什麼這樣設計**：不必再載第二顆模型就能同時做分類與生成，省一份 VRAM（TAIDE 4-bit 常駐已佔 8.52GB，見第 2 節）；`app/intake/generator.py:37` 的 `GEN_BASE_URL` 預設直接指向這個服務的 `/v1`，讓 `intake/generator.py`「零設定」就能共用同一顆權重（`CLAUDE.md:54`）。

**`_gpu_lock` 序列化**：單一 GPU 上，分類（`/triage`）與生成（`/v1/chat/completions`）都會呼叫 `model.generate()` 或做前向推論，若並發執行會撞 VRAM/CUDA。`app/asr_taide_service.py:29` 建立全域 `threading.Lock()`，`/triage` 端點在 `app/asr_taide_service.py:174` 用 `with _gpu_lock:` 包住 `_triage()`，`/v1/chat/completions` 在 `app/asr_taide_service.py:219` 同樣用 `with _gpu_lock:` 包住 `disable_adapter()` + `model.generate()`，確保所有 GPU 推理跑在同一時間只有一個在執行。

---

## 5. 版本鎖與踩雷

**目前的鎖定依據 `app/requirements.txt`**（py3.12 venv，gateway + asr_taide 共用；2026-11-29 起已無 py3.10 / TTS venv）：

| 套件 | 版本 | 來源 |
|---|---|---|
| `transformers` | `4.55.4` | `app/requirements.txt:23` |
| `bitsandbytes` | `0.47.0` | `app/requirements.txt:24` |
| `peft` | `0.18.1` | `app/requirements.txt:25` |
| `accelerate` | `1.14.0` | `app/requirements.txt` |
| `pillow` | `12.2.0` | `app/requirements.txt` |
| `torch` | `2.11.0+cu128` | `app/requirements.txt` |
| `numpy` / `soundfile` | `2.5.0` / `0.14.0` | `app/requirements.txt` |
| `fastapi` / `uvicorn` / `pydantic` | `0.138.2` / `0.49.0` / `2.13.4` | `app/requirements.txt` |

> `torchaudio` **不在**本清單：原本只有 TTS 用到（2026-11-29 起 TTS 已拿掉）。`sentencepiece` 同樣移除——本機 venv_demo 未安裝也能正常運作。

### 為什麼 `transformers`/`bitsandbytes`/`peft` 三個版本不能隨便升——Blackwell 4-bit 靜默失敗

`deploy/deploy_notes.md` §5.1（第 103-107 行）記錄了實際踩到的雷：在 RTX PRO 6000 Blackwell（sm_120）上，較新的 `transformers 5.x + bitsandbytes 0.49.x` 組合會讓 TAIDE 4-bit 載入後**「靜默不壓縮」**變成 24GB（未壓縮的全精度大小），而且掛 adapter 時會報 `compress_statistics` 缺失。這**不是報錯中止**，是悄悄地用掉三倍 VRAM 還繼續跑——`docs/deployment-spec.md:56-57` 給了驗證方式：載入後應檢查 `Linear4bit` 模組數 > 0，且 `torch.cuda.memory_allocated()` ≈ 8GB（不是 24GB）。解法是鎖 `transformers==4.55.4 + bitsandbytes==0.47.0 + peft==0.18.1`（`deploy/deploy_notes.md:106`）；換新一代 GPU 時要先確認這組版本仍支援其 CUDA，否則需重新找「能壓縮 4-bit 又支援該 GPU」的版本組合。

其餘已知踩雷（`deploy/deploy_notes.md` §5）：
- **§5.3**（第 113-114 行）：Gemma-3 的 `AutoProcessor` 含影像處理器，缺 `pillow` 會啟動失敗報 `AutoImageProcessor requires the PIL library`；已在 `app/requirements.txt` 鎖 `pillow==12.2.0`。
- **§5.4**（第 116-120 行）：（2026-11-29 起已拿掉 TTS，本條僅供參考）BreezyVoice（py3.10 venv）系列雷——官方釘 `torch 2.3.1/cu118` 不支援新 GPU、`openai-whisper` 建置失敗、`HyperPyYAML` 需鎖 `ruamel.yaml==0.17.32`、合成撞 `torchcodec`。這些套件不在 `app/requirements.txt`。
- （2026-11-29 起只剩 py3.12 一個 venv，本條僅供參考）原本兩個 venv 的 `transformers` 版本故意不同：venv A（py3.12）鎖 `4.55.4` 是為了 Blackwell 4-bit 能壓縮；venv B（py3.10）用 `5.12.0` 是 BreezyVoice 官方相依要求。

**版本落差已於 2026-09-09 校準完畢**（本節原本記錄「`app/requirements.txt` 寫 `torch==2.6.0`、與 `docs/deployment-spec.md:51` 的 pod 實測值 `torch==2.11.0+cu128` 不一致、原因未記載」）。查證結果與處置：

- **`torch==2.6.0` 這個 pin 從來裝不起來**：PyTorch 官方 cu128 wheel index 最早只到 `2.7.0`，而 `app/requirements.txt` 檔頭自己要求用 `--extra-index-url .../cu128` 安裝——pin 與安裝指令互相矛盾。
- **實測基準**：本機 `venv_demo`（`start.ps1` 實際使用、`app/tests/` 全部通過的那個環境）裝的是 `torch 2.11.0+cu128`、`accelerate 1.14.0`、`pillow 12.2.0`、`numpy 2.5.0`、`soundfile 0.14.0`、`fastapi 0.138.2`。
- **交叉驗證**：其中 `torch`/`accelerate`/`pillow` 三項與 `docs/deployment-spec.md:51` 的雲端 pod 實測值完全一致，兩個獨立來源互相印證。
- **處置**：`app/requirements.txt` 已改鎖上述實測版本；`transformers`/`bitsandbytes`/`peft` 三件套維持原鎖不動（本來兩邊就一致且已驗證）。

換新機器時仍請用 `docs/deployment-spec.md:56-57` 的「4-bit 有無壓縮」檢查法重驗一次。

---

## 6. Gemma-3 載入雷

TAIDE 底模是 Gemma-3 架構，載入與推論方式若照一般 causal LM 的寫法會**靜默壞掉、不會報錯**：

1. **必須用 `AutoProcessor`，不能用 `AutoTokenizer`**：`app/asr_taide_service.py:39` import 的是 `AutoProcessor`，`app/asr_taide_service.py:68` 用 `AutoProcessor.from_pretrained(config.TAIDE_DIR)` 載入。程式註解（`app/asr_taide_service.py:36-38`）與 `CLAUDE.md:58` 都明確警告：改用 `AutoTokenizer` + 直接 `apply_chat_template(return_tensors=...)` 會導致**空生成**——模型立刻吐 EOS，不會報例外，結果是分診全部 fallback 成 OTHER（因為候選都算不出有意義的 log-prob）。
2. **兩段式 chat template**：先 `proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)` 拿到純文字 prompt（`app/asr_taide_service.py:116`），再用 `proc(text=..., return_tensors="pt")` 或 `proc(..., return_tensors="pt")`（依 processor 是否有 `.tokenizer` 屬性分兩種呼叫法，`app/asr_taide_service.py:117-120,125-128,205-210`）轉成 tensor。不能一步 `apply_chat_template(return_tensors=...)` 跳過中間的純文字階段。
3. **`bnb_4bit_compute_dtype=torch.bfloat16`**：`app/asr_taide_service.py:60` 的 `BitsAndBytesConfig` 明確指定；配合 `torch_dtype=torch.bfloat16`（`app/asr_taide_service.py:64`）。
4. **`AutoProcessor` 要從 base 目錄載，不是 adapter 目錄**：`app/asr_taide_service.py:67` 註解「adapter 目錄缺 `preprocessor_config.json`」；因此 `AutoProcessor.from_pretrained(config.TAIDE_DIR)`（第 68 行）永遠指向 `TAIDE_DIR`，不是 `ADAPTER_DIR`——两者 chat template 相同，只是檔案完整度不同。

以上四點對齊上游 `scripts/inference_finetuned.py` 的 `causal_lm_processor` 路徑（`app/asr_taide_service.py:37` 註解）。`deploy/deploy_notes.md` §5.2（第 109-111 行）與 `docs/deployment-spec.md:58` 都重申同一件事：**踩到這幾個雷不會有明顯的錯誤訊息，只會看到分診結果全部變成 OTHER**——排查時若看到「怎麼問什麼都判 OTHER」，先檢查這四點,而不是先懷疑資料或 prompt。

---

## 7. VRAM 與降級模式

### 常駐/推理峰值（`docs/deployment-spec.md:14-17`）

| 模型 | 精度 | 常駐 VRAM | 推理峰值 |
|---|---|---|---|
| Breeze-ASR-26（台語） | fp16 | 3.09 GB | 4.73 GB |
| Breeze-ASR-25（國語/中英） | fp16 | 3.09 GB | 4.73 GB |
| TAIDE-12B + K+1 adapter | 4-bit NF4 | 8.52 GB | 8.68 GB |
| ~~BreezyVoice~~（2026-11-29 起已拿掉） | fp16 | 1.75 GB | 2.46 GB |

- 真實需求（torch `memory_allocated()` 加總）約 **13.4GB**；實際佔用（含 PyTorch reserved／碎片）約 **20-22GB**（`docs/deployment-spec.md:19-20`，`deploy/deploy_notes.md:19`）。碎片清不掉是已知現象，`empty_cache()` 只回收約 300MB，官方建議「別跟碎片纏鬥，要省記憶體就砍功能」（`deploy/deploy_notes.md` §5.7）。

### 功能等級對照（`docs/deployment-spec.md:100-104`）

| 版本 | 啟動旗標 | VRAM | 功能 |
|---|---|---|---|
| 純文字 | `SKIP_ASR=1` | ~10GB | 打字輸入＋分科＋病歷 |
| 語音輸入 | `-Voice` | ~16GB | 加台語／國語聽寫 |
| 全語音 | `-Voice -Tts` | 同語音輸入（~16GB） | 再開語音回覆 UI；播預錄音檔，VRAM 0（原 ~22GB 含 TTS，2026-11-29 起已拿掉） |

本機 RTX 5080 16GB 實測（`SKIP_ASR=1`，`deploy/deploy_notes.md` 第 197-212 行）：4-bit 載入約 60 秒；載入後 VRAM ~11.5GB／16.3GB（含系統約 2.7GB）；生成時峰值 ~13.9GB；`/triage` 單次 2.6-3.4 秒；一份完整報告（HPI + 時間軸兩次生成）約 20-30 秒。

### 各功能失敗時的行為——這裡不是統一規則，要分開看

- **`SKIP_ASR=1` 會整個跳過載入 Breeze-ASR**：`app/asr_taide_service.py:44-45` 在 `SKIP_ASR` 為真時直接印警告、不呼叫 `pipeline(...)` 載入 ASR；`/health` 端點的必要服務清單也隨之改變——`SKIP_ASR` 為真時只要求 `("taide", "tok")` 就緒，否則才要求連 `asr_zh`/`asr_tw` 都在（`app/asr_taide_service.py:80`）。
- **語音回覆不再有 TTS 失敗的問題**（2026-11-29 起已拿掉 TTS 服務，改播預錄 wav）：gateway 讀不到對應音檔時 `audio_b64` 為空，不擋分科；盲測不送音檔。原本三個端點對 TTS 失敗處理不一致的記載已不適用。`/health` 現在只回 `{"ok", "asr_taide"}`，:8001 活著就是 `ok:true`。
- **PI（現病史）生成沒有 LLM 端點可用時，會明確降級為程式組句並標「未經 AI 整理」**：`app/intake/generator.py:166-182` 的 `safe_generate_hpi()`——生成失敗（連線失敗、逾時等任何例外）、生成內容為空、或偵測到幻覺跡象（民國日期格式 `\d{3}\.\d{2}`，或 few-shot 洩漏關鍵詞如「鈣化」「膿疱」等出現在生成文字但未出現在病人問答中，見 `app/intake/generator.py:71-87`）時，一律回傳 `{"ok": False, "text": degrade_hpi(...)}`：程式照 `docs/questions.yaml` 每題的句型（`pi_sentence`／`pi_options`）把答案組成一段話（`app/intake/pi_sentences.py`，2026-11-28 起不再列點），開頭標「（未經 AI 整理，以下依問診答案組句）」。這是**刻意 fail loud**，不是靜默假成功。
- **分診（TAIDE + K+1 adapter）沒有降級模式，是硬性必要條件**：`asr_taide_service.py` 的 `/triage` 端點（`app/asr_taide_service.py:172-175`）直接呼叫 `_triage()`，沒有 try/except 包底；`/health` 的必要清單無論 `SKIP_ASR` 為何都一定包含 `"taide"` 與 `"tok"`（`app/asr_taide_service.py:80`），代表 TAIDE 與 adapter 沒載入成功時服務不會回報「ok」。gateway 端也沒有分診失敗時的替代邏輯——`/text_triage_stream`（`app/gateway.py:392-395,419-421`）與 `/voice_triage_stream`（`app/gateway.py:325-328,350-355`）在呼叫 `/triage` 失敗時都是把 `httpx.HTTPError` 轉成 `stage="error"` 直接回給使用者，**沒有任何「先猜一個科別」或「跳過分診」的路徑**。換句話說：ASR 可以關（`SKIP_ASR`）、TTS 可以壞（部分端點會降級）、PI 生成可以退化成程式組句，**唯獨分診壞了，整個流程就是失敗**，這是刻意的設計取捨（分診結果是後續問診分支與病歷的依據，猜錯比明確失敗更危險）。

---

## 8. 取得模型的步驟

- **TAIDE-12B base（gated）**：需先有 HuggingFace 帳號，在 `taide/Gemma-3-TAIDE-12b-Chat-2602` 的模型頁同意授權條款，取得 HF token 後才能下載。因檔案大（24GB／6 shards）且是 gated 資源，`huggingface_hub`/`hf_transfer` 容易反覆 hang 且不續傳，建議一律用 `aria2c` 多連線下載，指令範例與注意事項（token 不要出現在 `ps`/log 看得到的地方）見 `deploy/deploy_notes.md` §4（第 85-97 行）。下載完成後，`TAIDE_DIR` 要指向這份權重所在的**本機目錄**（不是 HF repo id——`asr_taide_service.py:62-63` 是用本地路徑呼叫 `AutoModelForCausalLM.from_pretrained`，需要目錄已存在且完整）。
- **Breeze-ASR-25／Breeze-ASR-26（皆非 gated）**：可直接用 `snapshot_download` 或讓 `transformers`/`pipeline()` 在第一次使用時自動從 HF Hub 下載（`ASR_MODEL_ZH`/`ASR_MODEL_TW` 是直接傳給 `pipeline(model=...)` 的 HF repo id，見 `app/asr_taide_service.py:48-56`），下載方式與大小見 `docs/deployment-spec.md:69-70`。語音回覆不需要下載 TTS 模型（預錄 wav 已在 repo 內）。
- **K+1 LoRA adapter**：**不是**從 HuggingFace 下載，是從上游 benchmark repo 的 `adapters/taide-12b-dental-kplus1-clean-seed-201-best-acc/` 複製或 scp 還原（`deploy/deploy_notes.md:70,187,191`），權重約 565MB。
- **更完整的逐步安裝流程**（環境建置、兩個 venv 的套件安裝順序、系統套件、Blackwell 相容性確認等）記在上游 repo 的 `docs/三模型串接安裝指南.md`（`deploy/deploy_notes.md:64` 引用；`docs/upstream-benchmark-index.md` 也把它列為「三模型串接安裝踩坑」條目），本文件不重複展開，**見上游 repo**（本庫的 `training/`、`evaluation/`）。本 repo 內的重架 checklist 摘要版在 `deploy/deploy_notes.md` §3（第 57-82 行）。

---

## 未記載事項一覽

- ~~`app/requirements.txt` 與 `docs/deployment-spec.md:51` 的版本落差~~ → **2026-09-09 已解決**，見第 5 節末（`torch==2.6.0` 是一個裝不起來的 pin，已改鎖 venv_demo 實測版本）。
- ~~py3.10（BreezyVoice）本機放在 WSL Ubuntu 的 `~/bvenv`~~：2026-11-29 起已拿掉 TTS，`scripts/run_tts_wsl.sh` 已刪，WSL 環境可自行清除；僅供參考。
- K+1 adapter 重訓所需的訓練超參數、資料前處理細節——`docs/upstream-benchmark-index.md` 只給檔案定位，未逐步展開，需進上游 repo 實際檔案確認。
- `docs/deployment-spec.md:27` 標注「16GB 判定 ❌ 不可行」，但 `deploy/deploy_notes.md` 第 197-212 行同時記錄了「RTX 5080 16GB 本機純文字版（`SKIP_ASR=1`）實測可行」——兩者並不矛盾（前者指三模型全開，後者是關掉 ASR 的純文字版），但本文件未進一步找到兩份文件各自的建立時間先後對照，僅如實並陳。
