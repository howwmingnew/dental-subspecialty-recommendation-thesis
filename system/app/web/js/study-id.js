/* 研究編號（收案模式，FEATURES.studyId）
 *
 * 研究人員在病人開始描述狀況「之前」輸入研究編號，按「確認編號」送到
 * POST /intake/study_id 存檔。存成功才放行主訴送出（app.js handleTextSubmit
 * 會問 window.StudyId.ready()）——這是研究資料主線，存不進去要擋下並顯示錯誤，
 * 不能像埋點那樣默默略過，否則收完案才發現 AI 結果對不回病人。
 *
 * 已確認的編號存在 sessionStorage（跟 session id 同生命週期）：同一位病人重新
 * 整理頁面不必重打；換下一位病人時 context.js 的 resetSessionId() 會一起清掉，
 * 避免下一位病人沾到上一位的編號。
 *
 * 收案模式關閉時，整個模組不動作，ready() 永遠回 true。
 */
(function () {
  "use strict";

  var STORAGE_KEY = "dental_study_id";
  var PATTERN = /^[A-Z0-9-]{1,20}$/;

  var enabled = !!(window.FEATURES && window.FEATURES.studyId);
  var confirmedId = null;

  function readStored() {
    try { return window.sessionStorage.getItem(STORAGE_KEY); } catch (e) { return null; }
  }
  function writeStored(v) {
    try { window.sessionStorage.setItem(STORAGE_KEY, v); } catch (e) { /* 隱私模式：只留記憶體 */ }
  }

  function normalize(raw) {
    return String(raw || "").trim().toUpperCase();
  }

  function sessionId() {
    return (window.APP_CONTEXT && window.APP_CONTEXT.sessionId) || "";
  }

  window.StudyId = {
    enabled: function () { return enabled; },
    // 收案模式關閉 → 永遠放行；開啟 → 必須已有存檔成功的編號。
    ready: function () { return !enabled || !!confirmedId; },
    current: function () { return confirmedId; },
    focus: function () {
      var input = document.getElementById("studyIdInput");
      if (input) input.focus();
    }
  };

  if (!enabled) return;

  var box = document.getElementById("studyIdBox");
  var input = document.getElementById("studyIdInput");
  var btn = document.getElementById("studyIdBtn");
  var msg = document.getElementById("studyIdMsg");
  if (!box || !input || !btn || !msg) return;

  box.hidden = false;

  function showMsg(text, kind) {
    msg.textContent = text;
    msg.className = "study-id-msg" + (kind ? " is-" + kind : "");
  }

  function setConfirmed(id) {
    confirmedId = id;
    input.value = id;
    box.classList.add("is-confirmed");
    showMsg("已記錄研究編號：" + id + "（要改就重新輸入再按一次確認）", "ok");
    // 先前因「還沒輸入編號」被擋時跳出的錯誤橫幅，確認後收掉（app.js 載入前呼叫時 App 尚不存在）
    if (window.App && window.App.clearError) window.App.clearError();
  }

  function postId(id, confirmDuplicate) {
    return fetch("/intake/study_id", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Session-Id": sessionId() },
      body: JSON.stringify({ study_id: id, confirm_duplicate: !!confirmDuplicate })
    }).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (data) {
        if (r.ok) return data;
        var detail = data && data.detail;
        // 409：這個編號已經用在別的場次（可能打錯，或是同一位病人重新問診）→ 研究人員確認後才寫入
        if (r.status === 409 && detail && detail.code === "duplicate") {
          var ok = window.confirm(detail.message + "\n\n確定這位是同一位病人（例如重新問診）嗎？\n" +
                                  "不是的話請按「取消」，檢查編號後重打。");
          if (ok) return postId(id, true);
          throw new Error("已取消：編號 " + id + " 和別的場次重複，請檢查後重打");
        }
        throw new Error(typeof detail === "string" ? detail : ("HTTP " + r.status));
      });
    });
  }

  function submitId() {
    if (btn.disabled) return;   // 存檔中再按 Enter：不重送，避免兩個請求回來的順序對調
    var id = normalize(input.value);
    if (!PATTERN.test(id)) {
      showMsg("格式不對：只能用英文字母、數字和「-」，最多 20 字。", "error");
      input.focus();
      return;
    }
    btn.disabled = true;
    input.readOnly = true;      // 存檔中鎖住輸入框：畫面上的字一定等於送出去的編號
    showMsg("存檔中…", "");
    postId(id, false).then(function (data) {
      writeStored(data.study_id);
      setConfirmed(data.study_id);
    }).catch(function (err) {
      // 存檔失敗：清掉先前的確認狀態，擋住主訴送出，錯誤寫在畫面上讓研究人員處理。
      confirmedId = null;
      box.classList.remove("is-confirmed");
      showMsg("研究編號沒有存到：" + (err && err.message ? err.message : "連線失敗") +
              "。請重試，或通知研究團隊。", "error");
    }).then(function () {
      btn.disabled = false;
      input.readOnly = false;
    });
  }

  // 這位病人的病歷產出後（report／done），先清掉瀏覽器裡存的場次代號與研究編號。
  // 畫面上這一輪仍用記憶體裡的值照常記錄；但研究人員若用「重新整理」代替「重新開始」，
  // 下一位病人會拿到新場次、必須重新輸入編號，不會沿用上一位的編號而配錯人。
  var cleared = false;
  window.addEventListener("appcontextchange", function (e) {
    var stage = e && e.detail && e.detail.flowStage;
    if (!cleared && (stage === "report" || stage === "done") && window.resetSessionId) {
      cleared = true;
      window.resetSessionId();
    }
  });

  btn.addEventListener("click", submitId);
  input.addEventListener("keydown", function (e) {
    if (window.isSubmitEnter(e)) { e.preventDefault(); submitId(); }   // 注音選字的 Enter 不算（context.js）
  });
  // 改了內容但還沒按確認：視為未確認，避免畫面上的字和存檔的編號不一致。
  input.addEventListener("input", function () {
    if (confirmedId && normalize(input.value) !== confirmedId) {
      confirmedId = null;
      box.classList.remove("is-confirmed");
      showMsg("編號改了，請再按一次「確認編號」。", "warn");
    }
  });

  // 同一位病人重新整理頁面：沿用已存檔的編號（同一個 session id 底下早已記過）。
  var stored = readStored();
  if (stored && PATTERN.test(stored)) {
    setConfirmed(stored);
  } else {
    showMsg("請研究人員先輸入病人的研究編號，再交給病人填寫。", "");
  }
})();
