/* ============================================================
 * app/web/js/app.js
 * ------------------------------------------------------------
 * 核心流程邏輯：主訴輸入 → 分科結果 → 問診 stepper → 確認頁 →
 * 送出給醫師（病人不看病歷，#6）→ 完成離開。這支檔案是 index.html 舊版內嵌 <script>
 * 的搬遷版本，行為（含 API 呼叫、事件、文案）保持不變，只是：
 *   - 移出語音專屬邏輯（見 js/voice.js）
 *   - 加上步驟指示器 / APP_CONTEXT 更新 / 常見主訴 chips
 *
 * 載入順序：context.js → voice.js → app.js（本檔）。
 * ============================================================ */
(function () {
  "use strict";
  window.App = window.App || {};

  // ---- DOM：結果卡 ----
  var resultEl    = document.getElementById("result");
  var heroCard    = document.getElementById("heroCard");
  var heroMedallion = document.getElementById("heroMedallion");
  var heroTagText = document.getElementById("heroTagText");
  var heroName    = document.getElementById("heroName");
  var heroDesc    = document.getElementById("heroDesc");
  var secondCard  = document.getElementById("secondCard");
  var secondName  = document.getElementById("secondName");
  var secondDesc  = document.getElementById("secondDesc");
  var transcriptEl = document.getElementById("transcript");
  var replyEl     = document.getElementById("reply");

  // ---- DOM：首頁輸入 ----
  var errBanner  = document.getElementById("errBanner");
  var textInput  = document.getElementById("textInput");
  var sendBtn    = document.getElementById("sendBtn");
  var chipsRow   = document.getElementById("chipsRow");

  // ---- DOM：進度條 ----
  var progressEl  = document.getElementById("progress");
  var progressMsg = document.getElementById("progressMsg");
  var progressPct = document.getElementById("progressPct");
  var progressBar = document.getElementById("progressBar");

  // 嘉基各科白話簡介（一般行政不需說明）。用於結果頁顯示前 2 名科別說明。
  var DEPT_DESC = {
    "牙髓病科": "抽神經、根管治療，以及牙齒美白／漂白。",
    "牙周病科": "牙齦發炎、牙周病、牙齒搖動，以及植牙。",
    "贋復假牙科": "缺牙、做假牙、全口重建、陶瓷貼片等修復。",
    "齒顎矯正科": "牙齒矯正（含隱形矯正）、咬合不正、暴牙、戽斗。",
    "口腔顎面外科": "拔智齒、困難拔牙、口腔顎面腫瘤與外傷、正顎手術、顳顎關節疾患。",
    "特殊需求牙科": "身心障礙、特殊疾病、需鎮靜或全身麻醉者的牙科治療。",
    "家庭牙科": "一般檢查、洗牙、補蛀牙、急性牙痛與外傷的第一線處理。"
  };

  // open 題（無 options）依題目 id 給對題的 placeholder 範例。
  // ⚠ id 對應 docs/questions.yaml（題庫 SSOT），題庫改 id 時需同步本表。
  // 有 options 的題目打字框預設藏起來，按「其他／有做過／有在治療」或語音作答才出現；
  // 出現時若該 id 也列在本表，用本表的範例（例如 *_prevtx 按「有做過」後要描述治療）。
  // 查不到的 id 用中性備援「請打字描述您的情況…」。
  var OPEN_PLACEHOLDERS = {
    pmh_infectious_detail: "例如：有定期追蹤、目前有服藥…",
    pmh_smoke_qty:        "例如：10",
    pmh_drink_qty:        "例如：2",
    pmh_betel_qty:        "例如：5",
    pmh_cancer_type:       "例如：乳癌、口腔癌…",
    tocc_travel_detail:   "例如：7/20 從日本回來、去了越南兩個禮拜…",
    pain_aggravate:       "例如：咬東西時、躺下時、喝冰水時…",
    pain_prevtx:          "有做過的話請描述，例如：上個月有補牙、去年做過根管…",
    swell_pain_aggravate: "例如：咬東西時、躺下時、喝冰水時…",
    swell_prevtx:         "有做過的話請描述，例如：之前有吃消炎藥、做過根管…",
    bleed_prevtx:         "請描述，例如：洗過牙、做過牙周治療…",
    prosth_site:          "例如：右下後牙、上排門牙…",
    prosth_reason:        "例如：缺牙很久、舊假牙壞了、蛀牙拔掉後…",
    prosth_other:         "例如：牙齦流血、咬東西會痛…（沒有可填「沒有」）",
    ext_tooth:            "例如：右下最後面的智齒、上排搖晃的門牙…",
    ext_symptom:          "例如：會痛、搖晃、容易卡食物…（沒有可填「沒有」）",
    ext_history_detail:   "例如：流血比較久、腫了幾天、傷口發炎…",
    other_symptom:        "例如：口臭、口腔破洞、牙齒變色…",
    other_more:           "例如：懷孕中、對麻藥會緊張…（沒有可填「沒有」）"
  };

  // ── 問診狀態（方案 A：前端持有）──
  var intakeState = { chief: "", triage: { label: "", label2: "" }, answers: {} };

  // 進度條不倒退：記住看過的最大值
  var intakeMaxPct = 0;
  // 第N題/共M題：記住看過的最大 total（題目數動態展開時不倒退）
  var intakeMaxTotal = 0;
  // 階段過場小標：PMH → TOCC(感控) → HPI，每段各顯示一次
  // 題目 id 前綴即階段（對應 docs/questions.yaml 的 pmh / tocc / hpi_branches 三段）
  var PHASE_MSG = {
    TOCC: "感謝！接下來是幾題防疫相關的簡短詢問",
    HPI:  "感謝！接下來詢問您今天的症狀"
  };
  var intakePMHSeen = false;
  var intakePhaseShown = {};
  // 已答題 id 的順序堆疊（供回前一題用）
  var intakeAnsweredStack = [];
  // id → 題目文字 map（供確認頁顯示）
  var intakeQMap = {};
  // 目前正在顯示的題目 id（供 Enter 鍵送出）
  var intakeCurrentQid = "";
  // 每題作答的「結構」：{ selected: [按了哪些鈕], text: 打的字 }。
  // 回前一題時要把畫面還原成當時的樣子，答案字串（「A、B(字)」）拆不回來
  //（選項本身就可能含括號，如「心臟病(含心律不整)」），所以送出當下就記結構。
  // 回前一題只刪 answers、不刪這裡；題目只有在答案被拿掉後才會再被問到，所以有就還原。
  var intakeAnswerParts = {};
  // 打字框是不是被「語音作答」打開的（取消勾選「其他」時不要把語音結果一起收掉）
  var intakeTextByVoice = false;

  // 2026-11-25 使用者補充：有按鈕可選的題目，打字框預設藏起來；
  // 按「語音作答」或下列按鈕才出現（按鈕不夠涵蓋所有答案的題目，見 questions.yaml）。
  var REVEAL_TEXT_OPTIONS = { "其他": true, "有做過": true, "有在治療": true };
  // 互斥選項：選了它就沒別的好選，按下去直接送出（使用者補充 4、決定 E2）
  var MULTI_EXCLUSIVE = { "沒有": true, "無": true, "以上皆無": true, "說不清楚": true, "不清楚": true };

  // 打字框收起時，選項最後多一顆「我想打字補充」鈕：沒開語音、按鈕又沒有合適選項的人才打得了字
  //（使用者 11/25 決定 B1；例如部位想寫「右下最後面那顆」）。
  // 11/26 改成跟選項一樣大的鈕，且只放在需要的題（見 wantsTypeButton）。鈕在 renderIntakeQuestion 動態建立。
  function setIntakeTextVisible(show) {
    var el = document.getElementById("intakeText");
    var typeBtn = document.getElementById("intakeTypeLink");
    if (el) el.style.display = show ? "" : "none";
    if (typeBtn) typeBtn.style.display = show ? "none" : "";
  }
  // 有按鈕的題預設都給「我想打字補充」（純打字題打字框本來就開著，不用）。只有這兩種不給
  //（使用者 2026-11-26：要很有把握才拿掉）：
  //   選項有「其他」——按「其他」就能打任何字，再多一顆會重複；
  //   yaml 標 type_button: false——很確定答案只會是按鈕那幾個（如「一年內有沒有來過」）。
  //   「有做過／有在治療」不算：答「不記得」「已經治好」按哪顆都不對，所以照樣給。
  function wantsTypeButton(q, opts) {
    return q.type_button !== false && opts.indexOf("其他") === -1;
  }
  var isSubmitEnter = window.isSubmitEnter;   // 打字框 Enter＝送出，注音選字不算（context.js）

  // 開始用打字（或語音）回答時要做的事，每題由 renderQuestion 設定（單選題：取消亮著的按鈕）
  var intakeOnFreeText = null;
  // 正在等下一題（/intake/next）：答案鈕、「下一題」、「回前一題」都不算數，連按不會送兩次。
  // 下一題畫好、到確認頁、或載入失敗就解開。intakeRefreshNext＝目前這題的「下一題能不能按」。
  var intakeLoading = false;
  var intakeRefreshNext = null;
  function unlockIntake() {
    intakeLoading = false;
    if (intakeRefreshNext) intakeRefreshNext();
  }
  // voice.js 按下「語音作答」時呼叫：打開打字框，讓病人看得到辨識結果
  App.revealIntakeText = function () {
    intakeTextByVoice = true;
    setIntakeTextVisible(true);
    if (intakeOnFreeText) intakeOnFreeText();
  };
  // voice.js 辨識完呼叫：當成病人打的字（單選題熄掉亮著的鈕、「下一題」變成可以按）
  App.fillIntakeText = function (text) {
    var el = document.getElementById("intakeText");
    el.value = text;
    if (el.oninput) el.oninput();
  };

  function updateIntakeProgress(pct) {
    if (pct > intakeMaxPct) intakeMaxPct = pct;
    document.getElementById("intakeBar").style.width = intakeMaxPct + "%";
  }

  /* ---------------- 步驟指示器 + 畫面情境（新增） ---------------- */
  var stepNodes = document.querySelectorAll(".step-node");
  function setStepper(n) {
    for (var i = 0; i < stepNodes.length; i++) {
      var node = stepNodes[i];
      var s = parseInt(node.getAttribute("data-step"), 10);
      node.classList.remove("is-done", "is-current", "is-upcoming");
      if (s < n) node.classList.add("is-done");
      else if (s === n) node.classList.add("is-current");
      else node.classList.add("is-upcoming");
    }
  }
  // 畫面切換淡入（尊重 prefers-reduced-motion，樣式定義於 app.css）。
  // className 預設整頁淡入「screen-enter」；換題用較細緻的「q-enter」。
  function fadeReplay(el, className) {
    if (!el) return;
    className = className || "screen-enter";
    el.classList.remove(className);
    void el.offsetWidth; // 強制 reflow 讓動畫可重播
    el.classList.add(className);
  }
  // 首頁輸入區（.home-only：主訴輸入、快選 chips、語音預告等）只在 home
  // 顯示——一頁一焦點。分科進行中 flowStage 仍是 home，輸入區照常顯示；
  // 結果出來切到 triage_result 即整塊隱藏（使用者裁定：要重新描述請走
  // 完成頁「重新開始」）。report 為全螢幕覆蓋，一併隱藏。
  var HOME_INPUT_STAGES = { home: true };
  var homeOnlyEls = document.querySelectorAll(".home-only");
  function setHomeAreaVisible(flowStage) {
    var show = !!HOME_INPUT_STAGES[flowStage];
    for (var i = 0; i < homeOnlyEls.length; i++) {
      homeOnlyEls[i].style.display = show ? "" : "none";
    }
  }

  // 捲動行為：prefers-reduced-motion 時改用 auto（瞬移），否則 smooth。
  // CSS 的 scroll-behavior 蓋不過 JS 明確傳入的 behavior，故需在 JS 判斷。
  var reducedMotionMq = window.matchMedia
    ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
  function scrollBehavior() {
    return (reducedMotionMq && reducedMotionMq.matches) ? "auto" : "smooth";
  }
  function scrollToTop() {
    try {
      window.scrollTo({ top: 0, left: 0, behavior: scrollBehavior() });
    } catch (e) {
      window.scrollTo(0, 0); // 舊瀏覽器不支援 options 物件
    }
  }
  // 進入這些階段時一律回到頁頂（新畫面從頭看起，避免停在舊捲動位置）。
  // triage_result 也在列：上方輸入區已隱藏，結果卡就在頁頂附近，
  // 回頁頂即可看到，避免 scrollIntoView 的多餘捲動視覺跳動。
  var SCROLL_TOP_STAGES = { triage_result: true, intake: true, intake_review: true, done: true };

  // 統一入口：切換步驟指示器 + 首頁輸入區顯示 + 階段捲動 + 更新
  // window.APP_CONTEXT（APP_CONTEXT 供回饋元件讀取）
  function goStage(step, ctxPartial) {
    setStepper(step);
    if (ctxPartial && ctxPartial.flowStage) {
      setHomeAreaVisible(ctxPartial.flowStage);
      if (SCROLL_TOP_STAGES[ctxPartial.flowStage]) scrollToTop();
    }
    if (window.setAppContext) window.setAppContext(ctxPartial);
  }

  /* ---------------- 錯誤 helper（暴露給 voice.js）---------------- */
  function showError(msg) {
    errBanner.textContent = msg;
    errBanner.classList.add("show");
  }
  function clearError() {
    errBanner.textContent = "";
    errBanner.classList.remove("show");
  }
  App.showError = showError;
  App.clearError = clearError;
  // 開始新的一輪錄音/送出前，把上一輪結果收起來（voice.js 也會呼叫）
  App.hideResult = function () { resultEl.classList.remove("show"); };

  // 問診錯誤 helper（提供重試 + 回首頁出口）
  var intakeLastRetry = null;
  function showIntakeErr(msg, retryFn) {
    var bar      = document.getElementById("intakeErrBar");
    var msgEl    = document.getElementById("intakeErrMsg");
    var retryBtn = document.getElementById("intakeRetryBtn");
    if (msgEl)   msgEl.textContent = msg;
    intakeLastRetry = retryFn || null;
    if (retryBtn) retryBtn.style.display = retryFn ? "" : "none";
    if (bar)     bar.classList.add("show");
  }
  function clearIntakeErr() {
    var bar = document.getElementById("intakeErrBar");
    if (bar) bar.classList.remove("show");
    intakeLastRetry = null;
  }
  App.showIntakeErr = showIntakeErr;
  App.clearIntakeErr = clearIntakeErr;

  // 牙科科別標籤集合（與後端同步）；OTHER 視為非牙科問題
  function isOther(label) {
    return !label || label.toUpperCase() === "OTHER";
  }

  /* ---------------- 忙碌狀態（分科處理中鎖定首頁輸入區）---------------- */
  // 分科處理中（runStream 開始到 done/error）除右下角意見回饋外，
  // 首頁輸入區全部不可操作：
  //   - textarea 保留可見但唯讀＋視覺弱化（病人仍看得到自己剛說的話）
  //   - chips／語音 teaser／送出鈕／提示 弱化且不可點（.is-processing，見 app.css）
  //   - 滑鼠/觸控由 pointer-events 擋；鍵盤路徑由 homeProcessing guard 擋
  //     （Enter 送出、Tab 到 chips 後按 Enter/Space）
  // 恢復：error → setBusy(false) 全部復原（可改字重送）；
  //        done → setBusy(false) 一樣復原內部狀態（goStage 只是隱藏整區），
  //               未來任何回到 home 的路徑都不會殘留鎖定。
  var homeProcessing = false;
  function setHomeProcessing(on) {
    homeProcessing = on;
    if (textInput) textInput.readOnly = on;
    var tm = document.querySelector(".text-mode");
    if (tm) {
      tm.classList.toggle("is-processing", on);
      tm.setAttribute("aria-busy", on ? "true" : "false");
    }
  }
  function servicesReady() {
    return !window.ServiceStatus || window.ServiceStatus.ready();
  }
  function setBusy(on) {
    setHomeProcessing(on);
    if (window.App.Voice && window.App.Voice.setMicBusy) window.App.Voice.setMicBusy(on);
    if (sendBtn) sendBtn.disabled = on || !servicesReady();
  }

  /* ---------------- 進度條（含緩慢爬升 creep）---------------- */
  var displayedPct = 0;
  var creepId = null;

  function stopCreep() {
    if (creepId) { clearInterval(creepId); creepId = null; }
  }

  function showProgress(on) {
    progressEl.classList.toggle("show", on);
    if (on) { displayedPct = 0; progressBar.style.width = "0%"; progressPct.textContent = "0%"; }
    else { stopCreep(); }
  }

  // 設定進度：pct=該階段起始 %、msg=階段敘述、ceiling=此階段等待時可緩慢爬到的上限
  function setProgress(pct, msg, ceiling) {
    stopCreep();
    if (typeof pct === "number") {
      displayedPct = pct;
      progressBar.style.width = pct + "%";
      progressPct.textContent = Math.round(pct) + "%";
    }
    if (msg != null) progressMsg.textContent = msg;
    if (typeof ceiling === "number" && ceiling > displayedPct) {
      // 等待後端期間，讓 % 帶緩動慢慢往上限爬，避免看起來卡住
      creepId = setInterval(function () {
        if (displayedPct < ceiling) {
          displayedPct = Math.min(ceiling, displayedPct + Math.max(0.25, (ceiling - displayedPct) * 0.05));
          progressBar.style.width = displayedPct + "%";
          progressPct.textContent = Math.round(displayedPct) + "%";
        }
      }, 220);
    }
  }

  /* ---------------- 串流消費器（語音／打字共用）---------------- */
  // url 不同、initial 起始進度不同；語音上傳見 voice.js 的 handleUpload。
  function runStream(url, form, initial) {
    setBusy(true);
    clearError();
    resultEl.classList.remove("show");
    showProgress(true);
    setProgress(initial.pct, initial.msg, initial.ceil);

    var acc = { transcript: "", label: "", label2: "", reply: "" };
    var finished = false;

    function finishOk(ev) {
      finished = true;
      stopCreep();
      setProgress(100, "完成", null);
      var resolvedTranscript = ev.transcript != null ? ev.transcript : acc.transcript;
      var resolvedLabel = ev.label != null ? ev.label : acc.label;
      var resolvedLabel2 = ev.label2 != null ? ev.label2 : acc.label2;
      var resolvedReply = ev.reply != null ? ev.reply : acc.reply;
      if (window.FEATURES && window.FEATURES.blind) {
        // 研究盲測：不顯示建議科別／非牙科提示（伺服器也已不回這些欄位），
        // 不論分科結果為何（含 OTHER）一律直接進問診。
        resetIntakeState(resolvedTranscript, { label: "", label2: "" });
        setTimeout(function () { showProgress(false); }, 450);
        setBusy(false);
        startIntake();
        return;
      }
      renderResult({
        transcript: resolvedTranscript,
        label: resolvedLabel,
        label2: resolvedLabel2,
        reply: resolvedReply
      });
      showIntakeChoice(resolvedLabel, resolvedLabel2, ev.is_other, resolvedTranscript);
      goStage(2, { flowStage: "triage_result", screenTitle: "建議掛號科別", questionId: null, progress: null });
      if (window.App.Voice && window.App.Voice.playReplyFromB64) {
        window.App.Voice.playReplyFromB64(ev.audio_b64);
      }
      setTimeout(function () { showProgress(false); }, 450);
      setBusy(false);
    }

    function finishErr(msg) {
      finished = true;
      showProgress(false);
      showError("處理失敗：" + (msg || "未知錯誤"));
      setBusy(false);
    }

    function onEvent(ev) {
      if (ev.transcript != null) {
        acc.transcript = ev.transcript;
        transcriptEl.textContent = ev.transcript || "（處理中…）";
      }
      if (ev.label != null) acc.label = ev.label;
      if (ev.label2 != null) acc.label2 = ev.label2;
      if (ev.reply != null) acc.reply = ev.reply;

      if (ev.stage === "error") { finishErr(ev.msg); return; }
      if (ev.stage === "done") { finishOk(ev); return; }
      var ceil = (typeof ev.ceil === "number") ? ev.ceil
                 : Math.min((ev.pct || 0) + 18, 97);
      setProgress(ev.pct, ev.msg, ceil);
    }

    fetch(url, {
      method: "POST", body: form,
      // ⚠️ FormData body，絕不可手動設 Content-Type（會破壞 multipart boundary）
      headers: sessionHeaders()
    })
      .then(function (res) {
        if (!res.ok) throw new Error("伺服器回應錯誤（HTTP " + res.status + "）");
        if (!res.body || !res.body.getReader) {
          throw new Error("此瀏覽器不支援串流回應，請改用較新版本的 Chrome / Edge / Safari。");
        }
        var reader = res.body.getReader();
        var decoder = new TextDecoder();
        var buf = "";

        function handleLine(line) {
          line = line.trim();
          if (!line || finished) return;
          var ev;
          try { ev = JSON.parse(line); } catch (e) { return; }
          onEvent(ev);
        }

        return reader.read().then(function step(r) {
          if (r.done) {
            if (buf.trim()) handleLine(buf);
            if (!finished) finishErr("連線中斷，未收到完整結果。");
            return;
          }
          buf += decoder.decode(r.value, { stream: true });
          var parts = buf.split("\n");
          buf = parts.pop();           // 留下不完整的最後一段
          parts.forEach(handleLine);
          return reader.read().then(step);
        });
      })
      .catch(function (err) {
        if (finished) return;
        var msg = err && err.message ? err.message : "未知錯誤";
        if (err instanceof TypeError) {
          msg = "無法連線到伺服器，請確認服務是否正常運作後再試。";
        }
        finishErr(msg);
      });
  }
  App.runStream = runStream;

  // 打字：直接送文字 → 走「跳過 ASR」的流程
  // method：'button'（送出鈕）或 'enter'（Enter 鍵），只影響埋點記錄，不影響流程。
  function handleTextSubmit(method) {
    // busy guard：處理中按 Enter 仍會進到這裡（setBusy 只 disable 送出鈕），
    // 若不擋會觸發第二次 runStream（雙重送出）。
    if (homeProcessing) return;
    // AI 服務還在載入（剛開 server）：送出去也會卡住（service-status.js；按 Enter 也會進到這裡）
    if (!servicesReady()) {
      showError(window.ServiceStatus.notReadyMessage);
      return;
    }
    // 還在錄音或辨識：框裡可能是只聽到一半的灰色預覽字，要等正式辨識結果（voice.js）
    if (window.App.Voice && window.App.Voice.isBusy && window.App.Voice.isBusy("home")) {
      showError("還在聽您說話：請先按「停止錄音」，等文字出來再送出。");
      return;
    }
    // 收案模式：研究編號沒存檔成功前不准送出（否則這位病人的 AI 結果事後對不回來）。
    if (window.StudyId && !window.StudyId.ready()) {
      showError("請研究人員先輸入並確認研究編號，再送出描述。");
      window.StudyId.focus();
      return;
    }
    var text = (textInput && textInput.value ? textInput.value : "").trim();
    if (!text) {
      showError("請先輸入文字描述。");
      if (textInput) textInput.focus();
      return;
    }
    window.Tracker && window.Tracker.track("text_submit", {
      payload: { text: text, length: text.length, method: method || "button" }
    });
    var form = new FormData();
    form.append("text", text);
    // 語音回覆要播國語還是台語：跟首頁選的辨識語言一樣（打字的人也看得到那個選項）
    form.append("lang", (window.App.Voice && window.App.Voice.currentLang) ? window.App.Voice.currentLang() : "zh");
    runStream("/text_triage_stream", form, { pct: 5, msg: "送出中…", ceil: 20 });
  }

  function renderResult(data) {
    transcriptEl.textContent = data.transcript || "（未辨識到內容）";
    replyEl.textContent = data.reply || "—";

    secondCard.style.display = "none";

    if (isOther(data.label)) {
      // 非牙科：hero 卡轉警示，不顯示其次可能
      heroCard.classList.add("is-other");
      if (heroMedallion) heroMedallion.textContent = "⚠";
      heroTagText.textContent = "無法分流";
      heroName.textContent = "這似乎不是牙科問題";
      heroDesc.textContent = "請洽櫃檯人員，由我們協助您掛對科別。";
    } else {
      heroCard.classList.remove("is-other");
      if (heroMedallion) heroMedallion.textContent = "🦷";
      heroTagText.textContent = "最可能";
      heroName.textContent = data.label;
      heroDesc.textContent = DEPT_DESC[data.label] || "";

      // 其次可能：固定並列、由醫師定案（不顯示信心分數）
      if (data.label2 && data.label2 !== data.label) {
        secondName.textContent = data.label2;
        secondDesc.textContent = DEPT_DESC[data.label2] || "";
        secondCard.style.display = "block";
      }
    }

    resultEl.classList.add("show");
    fadeReplay(resultEl);
    // 捲動由 goStage（triage_result → 回頁頂）統一處理：上方輸入區已隱藏，
    // 結果卡就在頁頂附近，不再 scrollIntoView（避免多餘捲動視覺跳動）。
  }

  // 新主訴分完科＝新的一輪問診，才在這裡把問診狀態整組清掉。
  // 「繼續回答問題」（startIntake）本身不清：從病歷頁「返回掛號結果」再按繼續，
  // 要接著剛剛的答案回到確認頁。以前 startIntake 清了已答堆疊卻留著答案，
  // 病人會卡在空白確認頁、按回上一題也沒反應（2026-11-25 修）。
  function resetIntakeState(chief, triage) {
    intakeState.chief = chief || "";
    intakeState.triage = triage;
    intakeState.answers = {};
    intakeAnsweredStack = [];
    intakeQMap = {};
    intakeCurrentQid = "";
    intakeAnswerParts = {};
    intakeMaxPct = 0;
    intakeMaxTotal = 0;
    intakePMHSeen = false;
    intakePhaseShown = {};
  }

  function showIntakeChoice(label, label2, isOos, transcript) {
    resetIntakeState(transcript, { label: label, label2: label2 || "" });
    var choice = document.getElementById("intakeChoice");
    var cont = document.getElementById("continueBtn");
    // OOS / 一般行政 → 只給「離開」
    cont.style.display = (isOos || label === "一般行政/櫃檯事務") ? "none" : "";
    choice.style.display = "";
  }

  // 問診中即時急症提示：以「最近一次」/intake/next 的 urgency 為準——急症就顯示、
  // 之後病人改答案變成非急症就隱藏。提示不擋作答；不顯示 reason（臨床描述只給醫師）。
  // 埋點 urgent_alert_shown 同一個 session 只記第一次顯示。
  var urgentAlertTrackedSid = null;
  function updateUrgentAlert(urgency) {
    var el = document.getElementById("urgentAlert");
    if (!el) return;
    var urgent = !!(urgency && urgency.urgent);
    el.style.display = urgent ? "" : "none";
    if (!urgent) return;
    var sid = (window.APP_CONTEXT && window.APP_CONTEXT.sessionId) || "";
    if (urgentAlertTrackedSid !== sid) {
      urgentAlertTrackedSid = sid;
      window.Tracker && window.Tracker.track("urgent_alert_shown", {});
    }
  }

  function loadNextQuestion() {
    intakeLoading = true;
    clearIntakeErr();
    fetch("/intake/next", {
      method: "POST", headers: sessionHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ chief_complaint: intakeState.chief, answers: intakeState.answers }),
    }).then(function (r) { return r.json(); }).then(function (d) {
      updateUrgentAlert(d.urgency);
      if (!d.question) { showReviewPage(); return; }
      renderQuestion(d.question, d.progress);
    }).catch(function () {
      unlockIntake();
      showIntakeErr("無法載入下一題，請重試或回首頁。", loadNextQuestion);
    });
  }

  // 確認頁分組清單：分組標題（teal 粗體小標）+ 題目/回答列表。空組不輸出。
  // qids 依 answeredStack 傳入，段內維持病人作答順序。
  function appendReviewGroup(container, title, qids) {
    if (!qids.length) return;
    var h = document.createElement("p");
    h.className = "intake-review-group-title";
    h.textContent = title;
    container.appendChild(h);
    var ul = document.createElement("ul");
    ul.className = "intake-review-list";
    for (var i = 0; i < qids.length; i++) {
      var qid = qids[i];
      var li = document.createElement("li");
      var qDiv = document.createElement("div"); qDiv.className = "intake-review-q";
      qDiv.textContent = intakeQMap[qid] || qid;
      var aDiv = document.createElement("div"); aDiv.className = "intake-review-a";
      aDiv.textContent = intakeState.answers[qid] || "(未作答)";
      li.appendChild(qDiv);
      li.appendChild(aDiv);
      ul.appendChild(li);
    }
    container.appendChild(ul);
  }

  // 每支 API 都要帶場次代號（互動紀錄、填單序號、醫師端病歷都靠它對到同一位病人）
  function sessionHeaders(extra) {
    var h = { "X-Session-Id": (window.APP_CONTEXT && window.APP_CONTEXT.sessionId) || "" };
    Object.keys(extra || {}).forEach(function (k) { h[k] = extra[k]; });
    return h;
  }

  // 依段落分組（各段內維持作答順序）：身體病史＝pmh_ 開頭；防疫詢問＝tocc_ 開頭；現病史＝其餘
  //（以前 TOCC 被歸進「現病史」，2026-11-25 拆出來）。確認頁和送不出去時印的「您的回答」共用。
  function reviewGroups() {
    var groups = [{ title: "身體病史", qids: [] }, { title: "防疫詢問", qids: [] }, { title: "現病史", qids: [] }];
    intakeAnsweredStack.forEach(function (qid) {
      groups[qid.indexOf("pmh_") === 0 ? 0 : (qid.indexOf("tocc_") === 0 ? 1 : 2)].qids.push(qid);
    });
    return groups;
  }

  function showReviewPage() {
    intakeLoading = false;
    // 隱藏問題區與控制區，顯示確認頁
    var qEl    = document.getElementById("intakeQ");
    var ansEl  = document.getElementById("intakeAns");
    var paEl   = document.getElementById("intakePauseArea");
    var pmEl   = document.getElementById("pauseMsg");
    var ctrEl  = document.getElementById("intakeCounter");
    var phEl   = document.getElementById("intakePhaseMsg");
    if (qEl)   qEl.style.display   = "none";
    if (ansEl) ansEl.style.display = "none";
    if (paEl)  paEl.style.display  = "none";
    if (pmEl)  pmEl.style.display  = "none";
    if (ctrEl) ctrEl.style.display = "none";
    if (phEl)  phEl.style.display  = "none";

    // 主訴引言卡：病人先看到自己說了什麼
    var chiefTextEl = document.getElementById("intakeReviewChiefText");
    if (chiefTextEl) chiefTextEl.textContent = intakeState.chief || "（未提供）";
    showReviewTriage();

    // 依段落分組（各段內維持 answeredStack 的作答順序）：
    //   身體病史 = pmh_ 開頭；防疫詢問 = tocc_ 開頭；現病史 = 其餘題目
    //   （以前 TOCC 被歸進「現病史」，2026-11-25 拆出來）
    var groupsEl = document.getElementById("intakeReviewList");
    groupsEl.innerHTML = "";
    reviewGroups().forEach(function (g) { appendReviewGroup(groupsEl, g.title, g.qids); });

    var reviewEl = document.getElementById("intakeReview");
    reviewEl.style.display = "";
    fadeReplay(reviewEl);
    // 捲動由 goStage（intake_review → 回頁頂）統一處理，避免雙重捲動
    goStage(3, {
      flowStage: "intake_review", screenTitle: "確認您的回答",
      questionId: null, progress: { answered: intakeAnsweredStack.length, total: intakeMaxTotal }
    });
  }

  // 確認頁的「建議看診科別」（主任 2026-11-26），科別那段字跟病歷上的一樣
  //（病歷的急症提示句不放這裡：問診中已由 #urgentAlert 顯示）。
  // 研究盲測時串流根本不回科別（intakeState.triage 是空的），這裡再擋一次。
  function showReviewTriage() {
    var box = document.getElementById("intakeReviewTriage");
    if (!box) return;
    var lines = reviewTriageLines();
    if (!lines.length) { box.style.display = "none"; return; }
    document.getElementById("intakeReviewTriageMain").textContent = lines[0];
    var altEl = document.getElementById("intakeReviewTriageAlt");
    altEl.textContent = lines[1] || "";
    altEl.style.display = lines[1] ? "" : "none";
    box.style.display = "";
  }
  // [主建議, 另亦可能]；研究盲測或 OTHER 回空陣列（「您的回答」紙本也用）
  function reviewTriageLines() {
    var t = intakeState.triage || {};
    if ((window.FEATURES && window.FEATURES.blind) || isOther(t.label)) return [];
    var lines = ["AI 初步建議掛號：" + t.label + "（須醫師確認）"];
    if (t.label2 && t.label2 !== t.label && !isOther(t.label2)) lines.push("另亦可能：" + t.label2 + "，由醫師判定");
    return lines;
  }

  // multi 題「可複選」提示標：JS 動態建立一次並插在 #intakeChoices 之前
  //（不改 index.html），renderQuestion 每次進題只切換顯示/隱藏。
  var multiBadgeEl = null;
  function ensureMultiBadge() {
    if (multiBadgeEl) return multiBadgeEl;
    var badge = document.createElement("p");
    badge.id = "intakeMultiBadge";
    badge.className = "intake-multi-badge";
    badge.textContent = "可複選";
    var choicesBox = document.getElementById("intakeChoices");
    choicesBox.parentNode.insertBefore(badge, choicesBox);
    multiBadgeEl = badge;
    return badge;
  }

  function renderQuestion(q, progress) {
    intakeLoading = false;
    clearIntakeErr();
    // 確保問題區可見（可能被確認頁或暫停隱藏過）
    var qEl   = document.getElementById("intakeQ");
    var ansEl = document.getElementById("intakeAns");
    var paEl  = document.getElementById("intakePauseArea");
    var rvEl  = document.getElementById("intakeReview");
    qEl.style.display   = "";
    if (ansEl) ansEl.style.display = "";
    if (paEl)  paEl.style.display  = "";
    if (rvEl)  rvEl.style.display  = "none";

    qEl.textContent = q.q;
    // 記錄 id → 題目文字 map
    intakeQMap[q.id] = q.q;
    // 更新目前題目 id（供 Enter 鍵送出）
    intakeCurrentQid = q.id;

    var textEl = document.getElementById("intakeText");
    textEl.value = "";
    var pct = progress.total ? Math.round(progress.answered / progress.total * 100) : 0;
    updateIntakeProgress(pct);  // 進度條不倒退

    // ② 只顯示「第 N 題」，不顯示總題數。
    //    總題數由後端依當下答案動態展開（expand_questions），會在作答途中變動：
    //    例如 pmh_recent_visit 答「沒有」會一次多出 7 題病史，畫面上「共 12 題」
    //    就會變成「共 19 題」，病人看了像是被騙。故拿掉總數，只報目前進度。
    //    ⚠ intakeMaxTotal 仍持續更新——埋點（goStage 的 progress.total）與後續
    //      行為分析要用，只是不呈現給病人看。
    if (progress.total && progress.total > intakeMaxTotal) intakeMaxTotal = progress.total;
    var counterEl = document.getElementById("intakeCounter");
    if (counterEl) {
      counterEl.textContent = "第 " + (progress.answered + 1) + " 題";
      counterEl.style.display = "";
    }

    // ④ 階段過場小標（PMH → TOCC → HPI，每段進入時各顯示一次）
    // TOCC 需要自己的過場：問完病史突然問旅遊史對病人很突兀，先說明是防疫詢問。
    var qid = q.id || "";
    var phase = qid.indexOf("pmh_") === 0 ? "PMH"
              : (qid.indexOf("tocc_") === 0 ? "TOCC" : "HPI");
    if (phase === "PMH") intakePMHSeen = true;
    var phaseMsgEl = document.getElementById("intakePhaseMsg");
    if (phaseMsgEl) {
      var phaseMsg = (phase !== "PMH" && intakePMHSeen) ? PHASE_MSG[phase] : "";
      if (phaseMsg && !intakePhaseShown[phase]) {
        intakePhaseShown[phase] = true;
        phaseMsgEl.textContent = phaseMsg;
        phaseMsgEl.style.display = "";
      } else {
        phaseMsgEl.style.display = "none";
      }
    }

    // ← 回前一題按鈕：堆疊空則隱藏
    var backBtn = document.getElementById("intakeBack");
    if (backBtn) backBtn.style.display = (intakeAnsweredStack.length > 0) ? "" : "none";

    // 快捷鈕依 qtype/options：
    //   yesno  → 有 / 沒有，點一下即送出
    //   multi  → 每個 option 一顆鈕，可複選（toggle），按「下一題」才送出；
    //            互斥項（沒有／以上皆無／說不清楚／不清楚）點一下即送出
    //   options → 每個 option 一顆鈕，點一下即送出（單選）
    //   open   → 不給快捷鈕，打字框直接顯示並 focus
    // 有按鈕的題目打字框預設藏起來；按「其他／有做過／有在治療」或語音作答才出現。
    var box = document.getElementById("intakeChoices");
    box.innerHTML = "";
    var qtype = q.qtype || "open"; // 無 qtype 時安全降級為 open
    var opts = (q.options && Array.isArray(q.options)) ? q.options : [];
    box.classList.toggle("is-yesno", qtype === "yesno");
    var multiBadge = ensureMultiBadge();
    multiBadge.style.display = "none"; // 預設隱藏，僅 multi 題顯示；每次進題重置

    // 回前一題回到這題時（答案已被拿掉、作答結構還在），畫面還原成當時的樣子
    var restore = intakeAnswerParts[q.id] || { selected: [], text: "" };
    var restoredReveal = restore.selected.filter(function (o) { return REVEAL_TEXT_OPTIONS[o]; })[0];
    intakeTextByVoice = false;
    var hasButtons = qtype === "yesno" || opts.length > 0;
    textEl.value = restore.text || "";

    var nextBtn = document.getElementById("intakeNext");
    function markSelected(btn, on) {
      btn.classList.toggle("is-selected", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
      refreshNext();
    }
    // 選項鈕（不含「我想打字補充」：它不是答案）
    function optionButtons() {
      return box.querySelectorAll("button:not(.intake-type-btn)");
    }
    function clearSelected() {
      var all = optionButtons();
      for (var i = 0; i < all.length; i++) markSelected(all[i], false);
    }
    function selectedLabels() {
      return [].map.call(box.querySelectorAll(".is-selected"), function (b) { return b.textContent; });
    }
    function openText(label) {
      setIntakeTextVisible(true);
      textEl.placeholder = (label !== "其他" && OPEN_PLACEHOLDERS[q.id]) || "請打字說明…";
      setTimeout(function () { textEl.focus(); }, 50);
    }
    function pick(opt) {
      answerWith(opt, q.id, "quick_button", { selected: [opt], text: "" });
    }
    function appendBtn(text) {
      var b = document.createElement("button");
      b.type = "button";
      b.textContent = text;
      box.appendChild(b);
      return b;
    }
    function makeBtn(opt) {  // 選項鈕：會亮起來，要 aria-pressed
      var b = appendBtn(opt);
      b.setAttribute("aria-pressed", "false");
      return b;
    }

    if (qtype === "yesno") {
      textEl.placeholder = "也可以打字回答或補充…";
      ["有", "沒有"].forEach(function (opt) {
        makeBtn(opt).addEventListener("click", function () { pick(opt); });
      });
    } else if (qtype === "multi" && opts.length > 0) {
      // 複選題：一般選項只 toggle，實際送出交給下方 #intakeNext onclick。
      textEl.placeholder = "請打字說明…";
      multiBadge.style.display = "";
      opts.forEach(function (opt) {
        var b = makeBtn(opt);
        b.addEventListener("click", function () {
          if (b.classList.contains("is-selected")) {
            markSelected(b, false);
            // 取消「其他」→ 收起打字框並清空（語音打開的除外，避免吃掉辨識結果）
            if (REVEAL_TEXT_OPTIONS[opt] && !intakeTextByVoice) {
              textEl.value = "";
              setIntakeTextVisible(false);
              refreshNext();   // 字清掉了，沒別的選項就又變回沒回答
            }
            return;
          }
          if (MULTI_EXCLUSIVE[opt]) {
            // 打過的補充字要一起送（以前直接丟掉：打「以前有抽，現在戒了」再按「以上皆無」，醫師就看不到）。
            // 但字是「其他」的說明、而「其他」被這一下取消了，就跟著丟掉（同取消「其他」會清空打字框）。
            var forReveal = selectedLabels().some(function (o) { return REVEAL_TEXT_OPTIONS[o]; });
            var extra = (forReveal && !intakeTextByVoice) ? "" : textEl.value.trim();
            // 語音「沒有」再按「沒有」：不要變成「沒有(沒有)」。其他字照送——「以上皆無(不清楚)」要讓醫師看到
            //（「以上皆無(都沒有)」後端 is_bare_negative 會當成「無」）
            if (extra === opt) extra = "";
            clearSelected(); markSelected(b, true);
            answerWith(extra ? opt + "(" + extra + ")" : opt, q.id, extra ? "multi_select" : "quick_button",
                       { selected: [opt], text: extra });
            return;
          }
          // 選一般項 → 自動取消互斥選項
          var all = optionButtons();
          for (var i = 0; i < all.length; i++) {
            if (MULTI_EXCLUSIVE[all[i].textContent]) markSelected(all[i], false);
          }
          markSelected(b, true);
          if (REVEAL_TEXT_OPTIONS[opt]) openText(opt);
        });
      });
    } else if (opts.length > 0) {
      // 單選題：點一下即送出；「其他／有做過…」改成打開打字框，按「下一題」才送
      textEl.placeholder = OPEN_PLACEHOLDERS[q.id] || "也可以打字回答或補充…";
      opts.forEach(function (opt) {
        var b = makeBtn(opt);
        b.addEventListener("click", function () {
          if (!REVEAL_TEXT_OPTIONS[opt]) { pick(opt); return; }
          clearSelected();
          markSelected(b, true);
          openText(opt);
        });
      });
    } else {
      // open 題：不顯示快捷鈕，依題目 id 給對題的引導 placeholder
      //（查無此 id 時用中性備援），自動 focus
      textEl.placeholder = OPEN_PLACEHOLDERS[q.id] || "請打字描述您的情況…";
      setTimeout(function () { textEl.focus(); }, 50);
    }
    // 單選題（有／沒有、痛多久…）一題只有一個答案：打字是「改用打字回答」，不是補充。
    // 開始打字就把亮著的一般按鈕取消，免得畫面亮著「一週前」、實際送出的是打的「3天前」（使用者 2026-11-26）。
    // 「有做過／其他」這類按鈕不取消：字是它的說明。複選題的字是補充，照舊接在選項後面。
    var isSingle = hasButtons && qtype !== "multi";
    function clearPlainSelection() {
      [].forEach.call(optionButtons(), function (b) {
        if (!REVEAL_TEXT_OPTIONS[b.textContent]) markSelected(b, false);
      });
    }
    intakeOnFreeText = isSingle ? clearPlainSelection : null;
    textEl.oninput = function () {
      if (isSingle && textEl.value.trim()) clearPlainSelection();
      refreshNext();
    };
    // 打字鈕：跟選項同一排、一樣大，放最後；按了打開打字框、自己藏起來
    if (hasButtons && wantsTypeButton(q, opts)) {
      var typeBtn = appendBtn(isSingle ? "✏️ 改用打字回答" : "✏️ 我想打字補充");
      typeBtn.id = "intakeTypeLink";
      typeBtn.className = "intake-type-btn";
      typeBtn.addEventListener("click", function () {
        setIntakeTextVisible(true);
        if (isSingle) clearPlainSelection();
        textEl.focus();
      });
    }
    setIntakeTextVisible(!hasButtons || !!restore.text);
    // 還原：點亮當時按過的鈕；按過「其他／有做過…」就連打字框一起打開
    [].forEach.call(optionButtons(), function (b) {
      if (restore.selected.indexOf(b.textContent) !== -1) markSelected(b, true);
    });
    if (restoredReveal) openText(restoredReveal);

    // 送出的內容一律從「目前點亮的鈕＋打字框」推出來，不另外記狀態；「下一題」能不能按也看這一份
    function composeAnswer() {
      var freeText = textEl.value.trim();
      var sel = selectedLabels();
      // 複選題，或單選題按了「其他／有做過…」→「選項(補充)」；「其他」不強制打字（主任：職業非必填）
      var withOptions = qtype === "multi" || (sel.length > 0 && !!REVEAL_TEXT_OPTIONS[sel[0]]);
      var answer = (withOptions && sel.length)
        ? sel.join("、") + (freeText ? "(" + freeText + ")" : "")
        : (freeText || sel[0] || "");   // 單選：打字（含語音）優先，沒打字就送還原時點亮的那顆
      return { answer: answer, freeText: freeText, sel: sel, withOptions: withOptions };
    }
    // 還沒回答就不能按「下一題」（使用者 2026-11-26：以前按得下去、只是沒反應，病人以為壞了）
    function refreshNext() { nextBtn.disabled = intakeLoading || !composeAnswer().answer; }
    intakeRefreshNext = refreshNext;
    nextBtn.onclick = function () {
      // 還在錄音或辨識：打字框裡可能是只聽到一半的灰色預覽字（直接按選項鈕作答不擋，錄音會自己收掉）
      if (window.App.Voice && window.App.Voice.isBusy && window.App.Voice.isBusy("intake")) {
        showIntakeErr("還在聽您說話：請先按「■ 停止錄音」，等文字出來再按下一題。", null);
        return;
      }
      var c = composeAnswer();
      if (!c.answer) return;
      var method = qtype === "multi" ? "multi_select"
                 : ((c.freeText || c.withOptions) ? "typing" : "quick_button");
      answerWith(c.answer, q.id, method, { selected: c.sel, text: c.freeText });
    };
    refreshNext();

    fadeReplay(qEl, "q-enter");
    goStage(3, {
      flowStage: "intake", screenTitle: "回答問題",
      questionId: q.id, progress: { answered: progress.answered, total: intakeMaxTotal }
    });
  }

  // method：'quick_button'（快選鈕）或 'typing'（打字/Enter，含語音填字後手動送出——
  // 目前語音作答只是把辨識結果填進文字框，實際送出仍走這條打字路徑，見 voice.js）。
  function answerWith(text, qid, method, parts) {
    if (!text || intakeLoading) return;   // 正在等下一題：連按、改按別的鈕都不算
    document.getElementById("intakeNext").disabled = true;
    var previous = intakeState.answers[qid];
    var isChange = (previous !== undefined && previous !== text);
    intakeState.answers[qid] = text;
    intakeAnswerParts[qid] = parts || { selected: [], text: text };
    // 連「按了哪些鈕、打了什麼字」一起記：答案字串拆不回來（選項本身可能有括號），
    // 重播頁的畫面重播要照這個重按一次（2026-11-26）
    var how = { method: method || "typing", selected: intakeAnswerParts[qid].selected, text: intakeAnswerParts[qid].text };
    if (isChange) {
      window.Tracker && window.Tracker.track("answer_changed", {
        questionId: qid, payload: Object.assign({ question_id: qid, previous: previous, current: text }, how)
      });
    } else {
      window.Tracker && window.Tracker.track("answer_submit", {
        questionId: qid, payload: Object.assign({ question_id: qid, answer: text }, how)
      });
    }
    // 推入已答堆疊（避免重複：先移除舊位置再補到末尾）
    var idx = intakeAnsweredStack.indexOf(qid);
    if (idx !== -1) intakeAnsweredStack.splice(idx, 1);
    intakeAnsweredStack.push(qid);
    loadNextQuestion();
  }

  function goBackOneTopic() {
    if (intakeAnsweredStack.length === 0 || intakeLoading) return;
    var fromQid = intakeCurrentQid;
    var lastQid = intakeAnsweredStack.pop();
    var removedAnswer = intakeState.answers[lastQid];
    delete intakeState.answers[lastQid];  // intakeAnswerParts 保留，回到那題時還原畫面
    window.Tracker && window.Tracker.track("go_back", {
      questionId: fromQid,
      payload: { from_question_id: fromQid, removed_question_id: lastQid, removed_answer: removedAnswer }
    });
    // 隱藏確認頁（若目前顯示中）
    var rvEl = document.getElementById("intakeReview");
    if (rvEl) rvEl.style.display = "none";
    loadNextQuestion();
  }

  /* ---------------- 送出給醫師（主任 2026-11-26，GitHub #6）----------------
   * 病人不看病歷：確認頁按「確認，送出給醫師」→ /intake/record（AI 寫病歷、存到醫師端）→
   * 拿到就自動 /intake/confirm（標成病人已確認）→ 只告訴他「已送給醫師＋序號」。
   * 等 AI 寫完才說已送出（使用者 11/29）；平常不印紙本，送不出去才顯示「您的回答」讓他列印帶進診間，
   * 並請他告訴櫃檯——絕不假裝成功。 */
  var submitUi = {
    msg: document.getElementById("submitMsg"),
    retry: document.getElementById("submitRetryBtn"),
    print: document.getElementById("printBtn"),
    done: document.getElementById("submitDoneBtn"),
    sheet: document.getElementById("reportFrame")
  };
  var ASK_STAFF = "請告訴櫃檯人員，並按「列印您的回答」帶進診間。";
  var RETRY_THEN_STAFF = "請按「再試一次」；還是不行，" + ASK_STAFF;

  function setIntakeLoading(on) {
    var loadingEl = document.getElementById("intakeLoading");
    if (loadingEl) loadingEl.style.display = on ? "" : "none";
    ["intakeQ", "intakeAns", "intakePauseArea", "pauseMsg"].forEach(function (id) {
      var el = document.getElementById(id);
      if (el && on) el.style.display = "none";
    });
  }

  function submitRecord() {
    clearIntakeErr();
    document.getElementById("report").style.display = "none";
    document.getElementById("intake").style.display = "";   // 轉圈圈在問診區裡（再試一次時要再打開）
    setIntakeLoading(true);
    goStage(4, { flowStage: "report", screenTitle: "送出給醫師", questionId: null, progress: null });
    var serial = "";
    fetch("/intake/record", {
      method: "POST",
      headers: sessionHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        chief_complaint: intakeState.chief,
        triage: intakeState.triage,
        answers: intakeState.answers,
      }),
      // fetch 只在網路層失敗才 reject，HTTP 400/500 仍會進 then
    }).then(function (r) {
      if (r.status === 409) {
        // 醫師已經收到（之前送過、或醫師改過）→ 不能再改答案（使用者 11/25 決定 A1）
        return r.json().catch(function () { return {}; }).then(function (d) {
          var err = new Error((d && d.detail) || "醫師已經收到您的病歷，不能再改答案。要更正，請直接告訴醫師。");
          err.locked = true;
          throw err;
        });
      }
      if (r.status === 400) {
        // 還有題目沒答（例如作答中途題目改版）：帶回去答那一題，再試也沒用
        var err400 = new Error("record 400");
        err400.pending = true;
        throw err400;
      }
      if (!r.ok) throw new Error("record failed: " + r.status);
      serial = r.headers.get("X-Record-Serial") || "";
      // X-Record-Rev：這份病歷在伺服器上的指紋，存成功才有；確認時帶回去比對。病歷內容病人不看，讀完就好
      var rev = r.headers.get("X-Record-Rev") || "";
      return r.text().then(function () { return rev; });
    }).then(function (rev) {
      if (!rev) {   // 伺服器沒存到醫師端
        showSubmitResult(false, ["❌ 您的回答沒有存到醫師那邊。", RETRY_THEN_STAFF],
                         { retry: submitRecord, serial: serial });
        return;
      }
      confirmSubmitRecord(rev, serial);
    }).catch(function (err) {
      if (err.locked) { showSubmitResult(false, ["❌ " + err.message], {}); return; }
      if (err.pending) { backToQuestions(); return; }
      console.error("送出給醫師失敗", err);
      showSubmitResult(false, ["❌ 沒有送出成功。", RETRY_THEN_STAFF], { retry: submitRecord, serial: serial });
    });
  }

  function confirmSubmitRecord(rev, serial) {
    // X-Submit-Flow: auto＝病人沒看病歷、確認頁按送出後自動確認（#6），研究算確認率時分得出新舊流程
    fetch("/intake/confirm", { method: "POST", headers: sessionHeaders({ "X-Record-Rev": rev, "X-Submit-Flow": "auto" }) })
      .then(function (r) {
        return r.json().catch(function () { return {}; }).then(function (d) {
          if (r.ok) return d;
          var err = new Error((d && d.detail) || "送出失敗。" + ASK_STAFF);
          err.noRetry = r.status >= 400 && r.status < 500;  // 400/404/409：再試結果也一樣
          throw err;
        });
      })
      .then(function (d) {
        showSubmitResult(true, ["✅ 已送給醫師。", serialLine(d.serial) || noSerialLine(), "請到櫃檯報到。"], {});
      })
      .catch(function (err) {
        if (err.noRetry) {   // 伺服器訊息已含「請告訴櫃檯…列印」
          showSubmitResult(false, ["❌ 沒有送出成功：" + err.message], { serial: serial });
          return;
        }
        console.error("確認送出失敗", err);
        showSubmitResult(false, ["❌ 沒有送出成功。", RETRY_THEN_STAFF], {
          retry: function () { confirmSubmitRecord(rev, serial); }, serial: serial
        });
      });
  }

  // 顯示送出結果。lines：字串或 DOM 節點，一行一個（伺服器來的文字一律當純文字放，不經 innerHTML）。
  // 成功（ok）只有「完成」。失敗一律顯示「您的回答」並給「列印」（opts.serial 印在上面），
  // 被鎖住（醫師已經收到）除外——醫師手上那份跟這次答的可能不一樣，不印；opts.retry：「再試一次」要做什麼。
  // 送不出去時（withSheet）最顯眼的鈕是「再試一次」或「列印」，結束鈕退成次要、改叫「已告訴櫃檯，結束」，
  // 按了也不顯示綠色「您已完成分診」：以前大大的「完成」一按就是成功畫面，病人會以為送到了（2026-11-30 code review）。
  function showSubmitResult(ok, lines, opts) {
    var e = submitUi;
    var withSheet = !ok && "serial" in opts;
    e.retry.className = withSheet && opts.retry ? "btn-primary" : "btn-secondary";
    e.print.className = withSheet && !opts.retry ? "btn-primary" : "btn-secondary";
    e.done.className = withSheet ? "btn-secondary" : "btn-primary";
    e.done.textContent = withSheet ? "已告訴櫃檯，結束" : "完成";
    e.done.dataset.notSent = withSheet ? "1" : "";
    setIntakeLoading(false);
    e.msg.className = "submit-msg " + (ok ? "ok" : "err");
    e.msg.textContent = "";
    lines.filter(Boolean).forEach(function (line, i) {
      if (i) e.msg.appendChild(document.createElement("br"));
      e.msg.appendChild(typeof line === "string" ? document.createTextNode(line) : line);
    });
    e.msg.style.display = "";
    e.retry.style.display = opts.retry ? "" : "none";
    e.retry.disabled = e.done.disabled = false;
    e.retry.onclick = opts.retry ? function () { e.retry.disabled = e.done.disabled = true; opts.retry(); } : null;
    e.print.style.display = withSheet ? "" : "none";
    e.done.style.display = "";
    if (withSheet) e.sheet.srcdoc = answersSheetHtml(opts.serial);
    e.sheet.style.display = withSheet ? "" : "none";
    document.getElementById("intake").style.display = "none";
    var reportEl = document.getElementById("report");
    reportEl.classList.toggle("with-sheet", withSheet);
    reportEl.style.display = "";
    fadeReplay(reportEl);
  }
  // 序號取號失敗：病歷照樣送到了，但醫師對不到人——要講，請他告訴櫃檯（fail loud）
  function noSerialLine() {
    var line = document.createElement("span");
    line.className = "submit-warn";
    line.textContent = "⚠ 系統沒有給您序號，請告訴櫃檯人員，讓工作人員核對。";
    return line;
  }
  // 送出時發現還有題目沒答：回到問診，載入那一題
  function backToQuestions() {
    document.getElementById("report").style.display = "none";
    document.getElementById("intake").style.display = "";
    setIntakeLoading(false);
    ["intakeQ", "intakeAns", "intakePauseArea"].forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.style.display = "";
    });
    loadNextQuestion();
  }
  function serialLine(serial) {
    if (!serial) return null;
    var line = document.createElement("span");
    var big = document.createElement("span");
    big.className = "serial-big";
    big.textContent = serial;
    line.appendChild(document.createTextNode("您的序號："));
    line.appendChild(big);
    return line;
  }

  function escHtml(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  // 送不出去時給病人列印的「您的回答」：確認頁那份（主訴、建議科別、各段問答）加序號，沒有 AI 寫的病歷。
  // 病人打的字一律跳脫再放進 HTML。
  function answersSheetHtml(serial) {
    var groups = reviewGroups().map(function (g) {
      if (!g.qids.length) return "";
      return "<h2>" + escHtml(g.title) + "</h2><table>" + g.qids.map(function (qid) {
        return "<tr><th>" + escHtml(intakeQMap[qid] || qid) + "</th><td>" +
               escHtml(intakeState.answers[qid] || "(未作答)") + "</td></tr>";
      }).join("") + "</table>";
    }).join("");
    var triage = reviewTriageLines().map(function (t) { return "<p>" + escHtml(t) + "</p>"; }).join("");
    return "<!doctype html><html lang='zh-Hant'><head><meta charset='utf-8'><title>您的回答</title><style>" +
      "body{font-family:system-ui,'Noto Sans TC',sans-serif;margin:24px;color:#1f2d2b;font-size:16px;line-height:1.6}" +
      "h1{font-size:22px;margin:0 0 6px}h2{font-size:17px;margin:18px 0 6px;color:#0f766e}" +
      ".note{color:#b91c1c;font-weight:700}table{border-collapse:collapse;width:100%}" +
      "th,td{border:1px solid #cbd5d3;padding:6px 8px;text-align:left;vertical-align:top}th{width:45%;font-weight:600;background:#f3f8f7}" +
      "</style></head><body>" +
      "<h1>牙科問診：病人的回答</h1>" +
      "<p class='note'>這份回答沒有順利送到醫師那邊，請帶進診間交給醫師。</p>" +
      "<p><b>序號：</b>" + (serial ? escHtml(serial) : "（沒有拿到，請工作人員核對病人）") +
      "　<b>時間：</b>" + escHtml(new Date().toLocaleString("zh-TW")) + "</p>" +
      "<p><b>主訴：</b>" + escHtml(intakeState.chief || "（未提供）") + "</p>" +
      triage + groups + "</body></html>";
  }

  submitUi.done.addEventListener("click", function () {
    document.getElementById("report").style.display = "none";
    showDonePage("", submitUi.done.dataset.notSent === "1");
  });

  // 完成卡（「結束」鈕與送出結果的「完成」鈕共用）。notSent：回答沒送到醫師那邊，改成紅色提醒、不說「已完成」
  function showDonePage(labelText, notSent) {
    window.Tracker && window.Tracker.track("finish_click", notSent ? { not_sent: true } : {});
    var doneLabelEl = document.getElementById("doneLabel");
    if (doneLabelEl) doneLabelEl.textContent = labelText || "";
    document.getElementById("doneIcon").textContent = notSent ? "!" : "✅";
    document.getElementById("doneTitle").textContent = notSent ? "您的回答還沒送到醫師那邊" : "您已完成分診";
    document.getElementById("doneMsg").textContent = notSent
      ? "請告訴櫃檯人員；有印出回答的話，請帶進診間交給醫師。"
      : "請至櫃檯報到，感謝您使用本服務。";
    var donePage = document.getElementById("donePage");
    donePage.classList.toggle("done-not-sent", !!notSent);
    donePage.style.display = "";
    fadeReplay(donePage);
    // 捲動由 goStage（done → 回頁頂）統一處理，避免雙重捲動
    goStage(4, { flowStage: "done", screenTitle: notSent ? "回答沒有送到醫師" : "已完成分診",
                 questionId: null, progress: null });
  }

  /* ---------------- 首頁常見主訴快選 chips ---------------- */
  // 2026-11-22 主任：改可複選。點一下加進文字框（以「、」分隔），再點一下拿掉；
  // 不自動送出，文字框仍可自行修改。按鈕亮不亮以文字框內容為準（手動刪字也會跟著暗掉）。
  // 語音貼進來的字用「，」接，所以「，」「,」也當分隔：「牙痛，牙齦腫」裡的「牙痛」按鈕要亮、
  // 再按一下要拿掉，而不是又多加一個「牙痛」。
  var HOME_CHIP_SEP = "、";
  var HOME_CHIP_SPLIT = /([、，,])/;
  function homeTokens() {
    return (textInput ? textInput.value : "").split(HOME_CHIP_SPLIT)
      .filter(function (t, i) { return i % 2 === 0; })
      .map(function (t) { return t.trim(); })
      .filter(function (t) { return t; });
  }
  // 只動按的那一項（連同一個相鄰分隔符），病人自己打的字與標點原樣保留
  function toggleHomeToken(value, text) {
    var parts = value.split(HOME_CHIP_SPLIT);  // [字, 分隔符, 字, 分隔符, 字…]
    for (var i = 0; i < parts.length; i += 2) {
      if (parts[i].trim() !== text) continue;
      if (i + 1 < parts.length) parts.splice(i, 2);   // 後面還有：拿掉「這項＋後面的分隔符」
      else if (i > 0) parts.splice(i - 1, 2);         // 最後一項：拿掉「前面的分隔符＋這項」
      else parts.splice(0, 1);
      return parts.join("");
    }
    var cur = value.replace(/\s+$/, "");
    return cur ? cur + (/[、，,。；;]$/.test(cur) ? "" : HOME_CHIP_SEP) + text : text;
  }
  function syncHomeChips() {
    if (!chipsRow) return;
    var tokens = homeTokens();
    var btns = chipsRow.querySelectorAll(".chip-btn");
    for (var i = 0; i < btns.length; i++) {
      var on = tokens.indexOf(btns[i].getAttribute("data-chip")) !== -1;
      btns[i].classList.toggle("is-selected", on);
      btns[i].setAttribute("aria-pressed", on ? "true" : "false");
    }
  }
  if (chipsRow) {
    chipsRow.addEventListener("click", function (e) {
      // busy guard：pointer-events 擋不住鍵盤觸發（Tab 聚焦後按 Enter/Space
      // 仍會發出 click 事件），處理中一律不作用。
      if (homeProcessing) return;
      var target = e.target;
      var btn = (target && typeof target.closest === "function") ? target.closest(".chip-btn") : null;
      if (!btn) return;
      var text = btn.getAttribute("data-chip");
      if (!text || !textInput) return;
      var selecting = homeTokens().indexOf(text) === -1;
      window.Tracker && window.Tracker.track("chip_click", { payload: { text: text, selected: selecting } });
      textInput.value = toggleHomeToken(textInput.value, text);
      syncHomeChips();
      textInput.focus();
      var len = textInput.value.length;
      try { textInput.setSelectionRange(len, len); } catch (e2) { /* 忽略舊瀏覽器 */ }
    });
    if (textInput) textInput.addEventListener("input", syncHomeChips);
  }

  /* ---------------- 事件綁定 ---------------- */
  // 包一層匿名函式而非直接把 handleTextSubmit 當 handler：直接註冊會讓瀏覽器
  // 把 MouseEvent 當成第一個參數（method）傳進去，埋點記到的 method 就會是一個
  // Event 物件而非契約要求的 "button"/"enter" 字串。
  if (sendBtn) sendBtn.addEventListener("click", function () { handleTextSubmit("button"); });
  if (textInput) {
    textInput.addEventListener("keydown", function (e) {
      // Enter 送出；Shift+Enter 換行；注音選字的 Enter 不算
      if (isSubmitEnter(e)) {
        e.preventDefault();
        handleTextSubmit("enter");
      }
    });
  }

  document.getElementById("leaveBtn").addEventListener("click", function () {
    document.getElementById("intakeChoice").style.display = "none";
    resultEl.classList.remove("show");
    // 完成卡顯示科別（研究盲測不顯示）
    var showLabel = intakeState.triage && intakeState.triage.label &&
                    !(window.FEATURES && window.FEATURES.blind);
    showDonePage(showLabel ? "您的建議科別：" + intakeState.triage.label : "");
  });
  // 進入問診（「繼續回答問題」鈕與研究盲測的自動進入共用）。
  // 不清答案（清在 resetIntakeState）：已經答完的病人從病歷頁回來，會直接回到確認頁。
  function startIntake() {
    window.Tracker && window.Tracker.track("continue_intake", {
      payload: { answered_count: intakeAnsweredStack.length }
    });
    var urgentEl = document.getElementById("urgentAlert");
    if (urgentEl) urgentEl.style.display = "none"; // 先收起上一輪的提示，等第一次 /intake/next 再決定
    document.getElementById("result").style.display = "none";
    var intakeEl = document.getElementById("intake");
    intakeEl.style.display = "";
    fadeReplay(intakeEl);
    goStage(3, { flowStage: "intake", screenTitle: "回答問題", questionId: null, progress: null });
    loadNextQuestion();
  }
  document.getElementById("continueBtn").addEventListener("click", startIntake);
  if (window.FEATURES && window.FEATURES.blind) {
    applyBlindCopy();
  }

  // 研究盲測：病人不會看到科別，畫面上就不該再出現「建議科別」的承諾。
  // 拿掉步驟條第 2 步（後面兩步改顯示成 2、3；data-step 不動，goStage 照舊），
  // 並改寫副標、首頁說明、頁尾三處提到科別的文字。
  function applyBlindCopy() {
    var s2 = document.querySelector('.step-node[data-step="2"]');
    if (s2) {
      var line = s2.previousElementSibling;
      s2.style.display = "none";
      if (line && line.classList.contains("step-line")) line.style.display = "none";
    }
    [["3", "2"], ["4", "3"]].forEach(function (p) {
      var n = document.querySelector('.step-node[data-step="' + p[0] + '"] .step-num');
      if (n) n.textContent = p[1];
    });
    var sub = document.querySelector(".app-header .subtitle");
    if (sub) sub.textContent = "看診前，先幫您把狀況問清楚";
    var lead = document.querySelector("#homeIntro .home-lead");
    if (lead) lead.textContent = "只要說明部位、多久了、有沒有變嚴重就好。";
    var foot = document.querySelector(".app-footer");
    if (foot) foot.innerHTML = '<span aria-hidden="true">⚠️</span> 本服務僅協助整理病況，不構成醫療診斷。' +
      "<strong>如有緊急狀況請就近就醫。</strong>";
  }
  document.getElementById("printBtn").addEventListener("click", function () {
    window.Tracker && window.Tracker.track("print_click", {});
    document.getElementById("reportFrame").contentWindow.print();   // 「您的回答」（送不出去時才有）
  });

  // 問診中途暫停 / 繼續（P1 高齡）
  var intakePauseStartedAt = 0; // resume 埋點要算「暫停了多久」，見下方 duration_ms
  document.getElementById("pauseBtn").addEventListener("click", function () {
    intakePauseStartedAt = Date.now();
    // 暫停時麥克風鈕會藏起來：正在錄的收掉，不然旁邊的對話會一直被錄、被寫進答案框
    if (window.App.Voice && window.App.Voice.cancel) window.App.Voice.cancel();
    window.Tracker && window.Tracker.track("pause", {
      questionId: intakeCurrentQid, payload: { question_id: intakeCurrentQid }
    });
    // 暫停凍結：只留暫停訊息+繼續鈕，隱藏題目與答題區
    document.getElementById("intakeQ").style.display = "none";
    document.getElementById("intakeAns").style.display = "none";
    document.getElementById("intakePauseArea").style.display = "none";
    document.getElementById("intakeCounter").style.display = "none";
    document.getElementById("intakePhaseMsg").style.display = "none";
    document.getElementById("pauseMsg").style.display = "";
  });
  document.getElementById("resumeBtn").addEventListener("click", function () {
    window.Tracker && window.Tracker.track("resume", {
      questionId: intakeCurrentQid,
      durationMs: intakePauseStartedAt ? (Date.now() - intakePauseStartedAt) : null,
      payload: { question_id: intakeCurrentQid }
    });
    document.getElementById("pauseMsg").style.display = "none";
    document.getElementById("intakeQ").style.display = "";
    document.getElementById("intakeAns").style.display = "";
    document.getElementById("intakePauseArea").style.display = "";
    // counter 由下次 renderQuestion 恢復；若已有資料先顯示
    var counterEl = document.getElementById("intakeCounter");
    if (counterEl && intakeMaxTotal > 0) counterEl.style.display = "";
  });

  // 問診 intakeText Enter 送出（與首頁 textInput 行為一致）
  var intakeTextEl = document.getElementById("intakeText");
  if (intakeTextEl) {
    intakeTextEl.addEventListener("keydown", function (e) {
      if (isSubmitEnter(e)) {   // 「下一題」還不能按（沒回答）時，click() 不會有反應
        e.preventDefault();
        // 送出邏輯（含 multi 題「已選選項＋補充文字」的合併）只保留在
        // #intakeNext 的 onclick 一份，Enter 直接觸發它 —— 兩條路徑各寫一份
        // 會漂移：Enter 若逕自送 textarea 文字，multi 題已點選的選項會整組遺失。
        var nextBtn = document.getElementById("intakeNext");
        if (nextBtn && intakeCurrentQid) nextBtn.click();
      }
    });
  }

  // ← 回前一題（stepper 區）
  // 正在等下一題時，答案鈕點了不算（也不會亮起來），在外層先攔下（每題的按鈕都是重畫的，攔外層只要掛一次）
  document.getElementById("intakeChoices").addEventListener("click", function (e) {
    if (intakeLoading) { e.stopImmediatePropagation(); e.preventDefault(); }
  }, true);

  var intakeBackBtn = document.getElementById("intakeBack");
  if (intakeBackBtn) intakeBackBtn.addEventListener("click", goBackOneTopic);

  // 確認頁：← 回上一題修改
  var reviewBackBtn = document.getElementById("intakeReviewBackBtn");
  if (reviewBackBtn) {
    reviewBackBtn.addEventListener("click", function () {
      window.Tracker && window.Tracker.track("review_edit", {});
      goBackOneTopic();
    });
  }

  // 確認頁：✓ 確認，送出給醫師
  var reviewConfirmBtn = document.getElementById("intakeReviewConfirmBtn");
  if (reviewConfirmBtn) {
    reviewConfirmBtn.addEventListener("click", function () {
      window.Tracker && window.Tracker.track("record_confirm", {
        payload: { answered_count: intakeAnsweredStack.length }
      });
      document.getElementById("intakeReview").style.display = "none";
      submitRecord();
    });
  }

  // 問診錯誤：重試 / 回首頁（P1 UX）
  document.getElementById("intakeRetryBtn").addEventListener("click", function () {
    if (intakeLastRetry) { clearIntakeErr(); intakeLastRetry(); }
  });
  document.getElementById("intakeHomeBtn2").addEventListener("click", function () {
    if (!confirm("確定回首頁？本次資料將清除")) return;
    window.Tracker && window.Tracker.track("restart_click", {
      payload: { from_stage: (window.APP_CONTEXT && window.APP_CONTEXT.flowStage) || null }
    });
    // 換下一位病人：先清 session id 再 reload（見 context.js）
    if (window.resetSessionId) window.resetSessionId();
    location.reload();
  });

  // 完成頁重新開始（P0 UX）
  document.getElementById("restartBtn").addEventListener("click", function () {
    window.Tracker && window.Tracker.track("restart_click", {
      payload: { from_stage: (window.APP_CONTEXT && window.APP_CONTEXT.flowStage) || null }
    });
    // 換下一位病人：先清 session id 再 reload（見 context.js）
    if (window.resetSessionId) window.resetSessionId();
    location.reload();
  });

  /* ---------------- 啟動 ---------------- */
  goStage(1, { flowStage: "home", screenTitle: "描述您的狀況", questionId: null, progress: null });
  if (window.App.Voice && window.App.Voice.init) window.App.Voice.init();
})();
