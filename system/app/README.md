# app/ — 服務程式碼

本目錄是 `dental-triage-system` 實際跑起來的程式碼:兩個服務 + 一個純 HTML/JS 前端。
系統流程、問診決策樹等規格文件見根目錄 [`README.md`](../README.md)、[`CLAUDE.md`](../CLAUDE.md)。本檔只講「`app/` 這包程式碼要怎麼跑、怎麼改」。

## ⚠️ 先讀這個:扁平匯入,一律以 `app/` 為工作目錄執行

服務程式碼用**扁平匯入**——`import config`、`from intake... import ...`,不是套件相對路徑。
這代表 Python 執行時必須站在 `app/` 目錄下,`config`/`intake`/`feedback`/`tracking`/`audit` 才找得到。
這是本目錄最容易踩的雷,錯誤現象通常是 `ModuleNotFoundError: No module named 'config'`。

- 用 `start.ps1` 啟動不會踩到(它會自動 `cd app`)。
- 手動啟動、或用 IDE 執行單一檔案時,務必先切到 `app/`。
- 唯一的例外是跑 pytest:測試要在**專案根目錄**執行,`app/tests/conftest.py` 會自己把 `app/` 塞進 `sys.path`(見下方「測試」一節)。

## 這是什麼:兩個服務 + 一個前端

| 服務 | 埠 | 要不要 GPU | 說明 |
|---|---|---|---|
| `gateway.py` | `:8000` | 不需要 | FastAPI 總入口。托管 `web/` 前端、`/intake/*` 問診 API、回饋與互動紀錄 API,並串接下面兩個服務。 |
| `asr_taide_service.py` | `:8001` | 需要 | Breeze-ASR 雙語聽打 + TAIDE-12B 4-bit 分診(K+1 LoRA adapter)。同一份權重 `disable_adapter()` 後兼作 HPI 生成的 OpenAI 相容端點(`/v1/chat/completions`)。 |

前端在 `web/`,是**純 HTML + vanilla JS**(不是 NiceGUI——`docs/04-webapp-requirements.md` 那份規格文件已與實作脫鉤,以碼為準):`index.html` 掛 `js/app.js`(主流程)、`context.js`(畫面情境事件)、`voice.js`(錄音)、`tracker.js`(行為埋點)、`feedback-widget.js`(意見回饋浮動鈕)。

拆兩個服務:gateway 只負責串接、不吃 GPU,可獨立重啟;模型都在 :8001(py3.12)。語音回覆不再即時合成,gateway 依科別播預錄音檔(`reply_audio.py`、`web/audio/reply/{zh,tw}/`)。

## 目錄結構

```
app/
├── gateway.py              FastAPI 總入口(見上表)
├── asr_taide_service.py    ASR + TAIDE 分診 + HPI 生成端點(見上表)
├── reply_audio.py          語音回覆:科別 → 預錄 wav(zh 國語、tw 台語)
├── audio_utils.py          瀏覽器音訊(webm/opus 等)→ 16k mono WAV 轉檔(ffmpeg)
├── prompts.py              K+1 分診 system prompt 與 8 科+OTHER 標籤
├── triage_normalize.py     分診前的確定性輸入正規化(剝除「該掛哪一科」之類的 meta 問句)
├── config.py                集中設定,路徑/埠/模型皆可用環境變數覆蓋(見下方「環境變數」)
├── client_demo.py          CLI demo:丟一段 wav 進 gateway,印出分科結果與語音回覆
├── requirements.txt         py3.12 服務端依賴(gateway + asr_taide 共用一份;裝了即可在本機跑 pytest)
├── .env.example             環境變數範例,對照 config.py 的實際預設值
├── intake/                  問診決策樹引擎 + 病歷生成 —— 全系統**唯一**用生成式 LLM 之處
│   ├── question_flow.py        引擎:載 docs/questions.yaml(SSOT)、依答案跳題
│   ├── rules.py                確定性規則:PMH chips、急症紅旗、逐字摘要、TOCC、時間軸
│   ├── record.py               編排 /intake/record:規則組裝 + LLM 生成 + Jinja2 套版
│   ├── generator.py             HPI 生成(唯一呼叫 LLM 的模組),LLM 不通或偵測幻覺時 fail loud 降級
│   ├── templates/record.html.j2 病歷 HTML 版型
│   ├── personas.py              3 組模擬病人答案,供 run_intake_samples 用
│   └── run_intake_samples.py    病歷版型回歸腳本(見下方)
├── feedback/                 「💬 意見」匿名回饋:schema、SQLite 儲存、存取控制、管理頁
├── tracking/                 互動全紀錄:事件儲存、埋點、CSV/JSON 匯出、重播頁——**刻意 fail-safe**(見下方)
├── audit/                    管理端存取稽核(獨立 audit.db,無關閉開關;與 tracking 的可關閉設計刻意不同)
├── web/                      前端(見上節);`css/app.css`、`js/vendor/html-to-image.min.js`(截圖用)
├── tests/                    pytest 測試(見下方「測試」);`conftest.py` 負責把 app/ 塞進 sys.path
├── data/                     執行期自動建立,**gitignored**:`feedback.db`、`interactions.db`、`audit.db`
└── samples_html/             `run_intake_samples` 的輸出,**gitignored**,可重生
```

## 本機啟動

正常路徑是專案根目錄的一鍵腳本:

```powershell
# 在專案根目錄(不是 app/)
..\start.ps1              # 純文字版:TAIDE K+1 分科 + 病歷生成(SKIP_ASR,省 VRAM,~60 秒就緒)
..\start.ps1 -Voice       # 加載 Breeze-ASR,解鎖前端語音輸入
..\start.ps1 -Voice -Tts  # 再解鎖語音回覆 UI(播預錄音檔,不需另開服務)
```

`start.ps1` 會把 TAIDE 權重快照與 K+1 adapter 路徑(在上游 benchmark repo)接好、各服務開獨立視窗、埠被占用者自動略過。

手動啟動(除錯或只想跑單一服務時),務必先 `cd app`:

```powershell
cd app
python -m uvicorn gateway:app --port 8000
# 另開視窗:
python -m uvicorn asr_taide_service:app --port 8001
```

瀏覽器麥克風(`getUserMedia`)需要 secure context(https 或 `localhost`);本機用 `http://localhost:8000` 開發本來就滿足,不需要額外設定。若要在別台機器或對外測試語音輸入,走遠端存取的 SSH port-forward / Cloudflare Tunnel 設定見 [`deploy/deploy_notes.md`](../deploy/deploy_notes.md)、[`deploy/cloudflare-tunnel.md`](../deploy/cloudflare-tunnel.md)(內含**已用佔位符處理過**的指令;真正的機器位址與金鑰只在未進版控的 `secrets.local.md`)。

### 環境變數(節錄自 `config.py` / `.env.example`,實際以這兩檔為準)

- 路徑/埠:`TAIDE_DIR`、`ADAPTER_DIR`、`ASR_TAIDE_URL`、`GATEWAY_PORT` 等——預設值是雲端 pod 路徑,本機或其他機器務必覆寫。
- `SKIP_ASR=1`:只載 TAIDE 分類、略過 Breeze-ASR(`start.ps1` 預設模式)。
- `GEN_BASE_URL` / `GEN_MODEL` / `GEN_TIMEOUT`:HPI 生成用的 OpenAI 相容端點,預設就是 `{ASR_TAIDE_URL}/v1`(共用同一顆 TAIDE base,零設定)。
- `FEEDBACK_ADMIN_TOKEN` / `TRACKING_DB_PATH` / `TRACKING_ENABLED` / `AUDIT_DB_PATH`:回饋、互動紀錄、存取稽核的路徑與開關。

## 測試與病歷版型回歸

測試要從**專案根目錄**執行(讓 `app/tests/conftest.py` 的 `sys.path` 注入生效),用 benchmark repo 的 `venv_demo`(唯一同時有 `pytest` 與 web 依賴的環境):

```powershell
# 在專案根目錄
python -m pytest app/tests/
# 單一測試:
python -m pytest app/tests/test_triage_normalize.py -v
```

病歷版型回歸(3 個 persona → HTML,供人工比對欄位)要從 **`app/`** 執行,因為 `run_intake_samples.py` 用套件相對匯入:

```powershell
cd app
python -m intake.run_intake_samples
```

產出寫到 `app/samples_html/*.html`(gitignored,腳本可重跑重生)。沒有 LLM 端點時 `generator.py` 會自動降級(HPI 改程式組句並標「未經 AI 整理」),這是設計預期,不需要先架 LLM 才能驗版型。

## 改這裡要小心

- **問診題目與跳題規則的 SSOT 是 [`docs/questions.yaml`](../docs/questions.yaml)**,不是 `intake/question_flow.py`。改流程改 yaml;`question_flow.py` 只是引擎,在裡面 hardcode 題目會讓兩份定義漂移。
- **`qtype: multi`(可複選)的答案仍是「字串」**,不是陣列——前端把選取項用「、」join 後才送出。`rules.py`/`record.py`/`question_flow.py` 全線對答案做字串操作(`.strip()`、子字串比對),改成陣列會直接 `AttributeError`。
- **確定性 vs 生成式的分界**:PMH chips、急症紅旗、逐字摘要、Top-2、時間軸都是 `intake/rules.py` 的**程式**規則;`intake/generator.py` 是**唯一**呼叫生成式 LLM 之處(HPI 現病史)。LLM 不通或偵測到幻覺時必須 fail loud 降級並標「未經 AI 整理」,不得靜默假成功。
- **`tracking/` 刻意 fail-safe,`audit/` 刻意反過來、`intake/` 刻意 fail loud**——三種故意不同的失敗哲學,改動前先確認自己在哪一層:互動全紀錄(`tracking/events.py`)寫入失敗只印 warning,絕不能讓 `/intake/next` 等臨床主流程因埋點出錯而 500;管理端存取稽核(`audit/`)沒有關閉開關(`AUDIT_DB_PATH` 只能換路徑,不能停用),避免「合法地不留紀錄」;病歷內容本身(HPI 生成)則反過來必須 fail loud,失敗要讓醫師看得見。

## 延伸閱讀

- 根目錄 [`README.md`](../README.md)、[`CLAUDE.md`](../CLAUDE.md) —— 系統整體流程、協作方式
- [`docs/questions.yaml`](../docs/questions.yaml) —— 問診題目定義(SSOT)
- [`docs/03-models-and-services.md`](../docs/03-models-and-services.md) —— 三模型設定參數彙整
- [`deploy/deploy_notes.md`](../deploy/deploy_notes.md)、[`deploy/cloudflare-tunnel.md`](../deploy/cloudflare-tunnel.md) —— 部署、遠端存取、VRAM 踩雷
