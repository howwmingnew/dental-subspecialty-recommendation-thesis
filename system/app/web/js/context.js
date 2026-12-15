/* ============================================================
 * app/web/js/context.js
 * ------------------------------------------------------------
 * 全域功能旗標 + 匿名畫面情境。這支檔案不含任何問診流程邏輯，
 * 只負責兩件事，供本檔與其他檔案（含之後才會就位的
 * feedback-widget.js）共用：
 *
 *   1. window.FEATURES  — 語音／TTS 功能開關。
 *      之後要接上 ASR/TTS，只需把對應值改成 true，
 *      不需要再改其他檔案的邏輯（皆已用這個旗標 gate 住）。
 *
 *   2. window.APP_CONTEXT — 目前畫面的匿名快照，每次畫面切換
 *      時由 app.js 呼叫 window.setAppContext(partial) 更新。
 *      欄位名稱是與回饋元件的整合契約，不可改動：
 *        flowStage / screenTitle / questionId / progress /
 *        stageHistory / sessionId
 *
 * 本系統本來就不蒐集個資；APP_CONTEXT 內不得放入主訴全文以外
 * 的敏感內容（目前也完全沒有放主訴全文，只有畫面狀態）。
 * ============================================================ */
(function () {
  "use strict";

  // ---- A. 功能旗標：語音輸入 / 語音播放 ----
  // 預設皆關閉（UI 可見但停用/隱藏）。gateway 的 /features.js 會在本檔之前
  // 同步載入並掛上 window.__SERVER_FEATURES（由 start.ps1 -Voice/-Tts 控制），
  // 這裡合併伺服器下發值；載入失敗或不存在時安全退回全關。
  var serverFeatures = window.__SERVER_FEATURES || {};
  // voiceLangs：「辨識語言」可選哪些（伺服器只載台語模型時是 ["tw"]）；沒給就國語、台語都顯示。
  var langs = serverFeatures.voiceLangs;
  window.FEATURES = {
    voice: serverFeatures.voice === true,
    tts: serverFeatures.tts === true,
    voiceLangs: (Array.isArray(langs) && langs.length) ? langs : ["zh", "tw"],
    // blind：研究盲測模式（TRIAGE_BLIND）。伺服器端已不回科別欄位；前端據此跳過建議科別頁、
    // 主訴送出後直接進問診。沒給就是關。
    blind: serverFeatures.blind === true,
    // studyId：收案模式（STUDY_ID_ENABLED）。首頁多一格研究編號，存檔成功才能送出主訴（study-id.js）。
    studyId: serverFeatures.studyId === true
  };

  // ---- B. 匿名 session id：同分頁重整仍保留，分頁關閉即消失 ----
  function makeUuid() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    // 極舊瀏覽器 fallback（僅供匿名識別分組用，非密碼學安全）
    return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, function (c) {
      var r = (Math.random() * 16) | 0;
      var v = c === "x" ? r : (r & 0x3) | 0x8;
      return v.toString(16);
    });
  }

  var SESSION_KEY = "dental_triage_session_id";
  // 回饋元件（feedback-widget.js）在讀不到 APP_CONTEXT 時的自有 fallback key；
  // 重置時一併清除，確保下一位病人完全拿到新 session。
  var WIDGET_SESSION_KEY = "triage_session_id";

  function getOrCreateSessionId() {
    try {
      var existing = window.sessionStorage.getItem(SESSION_KEY);
      if (existing) return existing;
      var fresh = makeUuid();
      window.sessionStorage.setItem(SESSION_KEY, fresh);
      return fresh;
    } catch (e) {
      // sessionStorage 被封鎖（如隱私模式的嚴格設定）時退回單次值，
      // 不因此中斷主流程。
      return makeUuid();
    }
  }

  // ---- 重新開始（換下一位病人）前呼叫：清除 session id 再 reload，
  //      診間平板整天不關分頁也不會讓所有病患共用同一個 session。----
  window.resetSessionId = function () {
    try {
      window.sessionStorage.removeItem(SESSION_KEY);
      window.sessionStorage.removeItem(WIDGET_SESSION_KEY);
      // 研究編號跟著清：下一位病人不能沾到上一位的編號（study-id.js）
      window.sessionStorage.removeItem("dental_study_id");
    } catch (e) {
      // sessionStorage 不可用時本來就是每次新值，無需處理。
    }
  };

  window.APP_CONTEXT = {
    flowStage: "home",
    screenTitle: "描述您的狀況",
    questionId: null,
    progress: null,
    stageHistory: ["home"],
    sessionId: getOrCreateSessionId(),
  };

  // ---- C. 畫面切換時呼叫。只需傳有變動的欄位。----
  window.setAppContext = function (partial) {
    var ctx = window.APP_CONTEXT;
    var prevStage = ctx.flowStage;
    partial = partial || {};

    if (partial.flowStage !== undefined) ctx.flowStage = partial.flowStage;
    if (partial.screenTitle !== undefined) ctx.screenTitle = partial.screenTitle;
    if (partial.questionId !== undefined) ctx.questionId = partial.questionId;
    if (partial.progress !== undefined) ctx.progress = partial.progress;

    if (ctx.flowStage !== prevStage) ctx.stageHistory.push(ctx.flowStage);

    try {
      window.dispatchEvent(new CustomEvent("appcontextchange", { detail: ctx }));
    } catch (e) {
      // 極舊瀏覽器無 CustomEvent 建構子時靜默略過，不影響主流程。
    }
  };

  // ---- C. 打字框按 Enter＝送出（app.js、study-id.js 共用）----
  // Shift+Enter＝換行。注音／倉頡選字時按的 Enter 是「確定這個字」，不是送出（isComposing／keyCode 229）；
  // 以前沒擋，用注音打字的病人選字時就會把打到一半的答案送出去（2026-11-26）。
  // 醫師端 records/admin.html 不載這支檔，自己有一份一樣的 onSubmitEnter。
  window.isSubmitEnter = function (e) {
    return e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229;
  };
})();
