/* 系統準備中（使用者 2026-12-07）
 *
 * 剛開 server 時網頁就進得去，但 AI 分科服務（:8001）還在載模型，送出描述會卡住。
 * 這裡在首頁問 GET /health（還沒好就每 2 秒問一次），把載到哪一步列在首頁上方，
 * 好了之前「送出描述」和麥克風都按不了（app.js handleTextSubmit、voice.js 也會問 ready()）。
 * 好了就收起來、不再問。
 *
 * 畫面重播（window.__REPLAY_MODE__）不問伺服器，一律當作已就緒：重播不能連網，
 * 而且要能照紀錄按「送出描述」。
 */
(function () {
  "use strict";

  var POLL_MS = 2000;
  // 問一次 /health 最多等這麼久（gateway 問 :8001 最多 3 秒，再加上 tunnel 的時間）。
  // 不設的話請求掛住（例如 tunnel 卡住）就永遠不會再問，畫面停在上一次、也不會改叫人。
  var HEALTH_TIMEOUT_MS = 10 * 1000;
  // gateway 或 :8001 一直沒回答（連不上或逾時）超過這麼久＝沒開、當掉或卡住了，改叫病人找工作人員
  // （正常啟動時 import 完約十幾秒就會開始回應）
  var GIVE_UP_NO_ANSWER_MS = 2 * 60 * 1000;
  var NOT_READY_MSG = "系統還在準備中，請等上方的「系統準備中」消失後再送出。";
  var STEP_ICON = { done: "✅", running: "⏳", pending: "⬜" };

  var replay = !!window.__REPLAY_MODE__;
  var ready = replay;
  var pageStart = Date.now();
  var noAnswerSince = null;
  var lastLoading = null;   // 最近一次拿到的載入進度：{ steps, startedAt }

  window.ServiceStatus = {
    ready: function () { return ready; },
    notReadyMessage: NOT_READY_MSG    // app.js 擋送出時顯示；好了只收掉這一句，不動別的錯誤
  };
  if (replay) return;

  var box = document.getElementById("serviceStatus");

  function lockControls(locked) {
    var sendBtn = document.getElementById("sendBtn");
    if (sendBtn) sendBtn.disabled = locked;
    // setMicBusy 自己會看語音有沒有開、瀏覽器能不能錄音
    if (window.App && window.App.Voice && window.App.Voice.setMicBusy) window.App.Voice.setMicBusy(locked);
  }

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }

  // health＝/health 的回答；null＝連不上 gateway 本身
  function render(health) {
    if (!box) return;
    var loading = (health && health.loading) || null;
    var phase = health ? (loading && loading.phase) || "loading" : "offline";
    var steps = (loading && loading.steps) || [];
    var waited = loading && loading.elapsed_s ? loading.elapsed_s
                                              : Math.round((Date.now() - pageStart) / 1000);
    if (phase === "loading" && loading) {
      // 起算點跟上面的 waited 一樣：沒有 elapsed_s 就從開頁算，busy 時「已等」才不會倒退
      lastLoading = { steps: steps,
                      startedAt: loading.elapsed_s ? Date.now() - loading.elapsed_s * 1000 : pageStart };
    } else if (phase !== "busy") {
      lastLoading = null;   // 沒開、失敗、重開過：舊的進度不能再拿來顯示
    }

    // offline＝連不上 gateway 本身；unreachable＝連不上 :8001；busy＝連上了但逾時沒回（gateway 分的）
    var noAnswer = phase === "offline" || phase === "unreachable" || phase === "busy";
    if (!noAnswer) noAnswerSince = null;
    else if (noAnswerSince === null) noAnswerSince = Date.now();
    var gaveUp = noAnswer && Date.now() - noAnswerSince > GIVE_UP_NO_ANSWER_MS;

    if (phase === "busy" && !gaveUp) {
      // 載 TAIDE 權重時 :8001 忙到偶爾回不了 /health（2026-12-07 實測 40～74 秒間好幾次）。
      // 忙不是沒開：有看過進度就照舊顯示，沒看過就是一般的「準備中」，不要跳成「啟動中」。
      phase = "loading";
      if (lastLoading) {
        steps = lastLoading.steps;
        waited = Math.round((Date.now() - lastLoading.startedAt) / 1000);
      }
    }
    var isError = phase === "failed" || phase === "offline" || gaveUp;

    var title;
    if (phase === "failed") title = "⚠️ AI 服務啟動失敗，暫時不能使用，請通知工作人員。";
    else if (gaveUp && phase === "offline") title = "⚠️ 一直連不上伺服器，暫時不能使用，請通知工作人員。";
    else if (gaveUp) title = "⚠️ AI 分科服務一直沒有回應，暫時不能使用，請通知工作人員。";
    else if (phase === "offline") title = "⚠️ 連不上伺服器，重試中…";
    else if (phase === "unreachable") title = "⏳ AI 分科服務啟動中，請稍候…（已等 " + waited + " 秒）";
    else title = "⏳ 系統準備中，請稍候…（已等 " + waited + " 秒）";

    box.textContent = "";
    box.classList.toggle("is-error", isError);
    box.appendChild(el("p", "service-status-title", title));

    if (steps.length) {
      var done = steps.filter(function (s) { return s.state === "done"; }).length;
      var track = el("div", "service-status-track");
      var bar = el("div", "service-status-bar");
      bar.style.width = Math.round(done / steps.length * 100) + "%";
      track.appendChild(bar);
      box.appendChild(track);
      var list = el("ul", "service-status-steps");
      steps.forEach(function (s) {
        var suffix = s.state === "running" ? "　載入中…" : "";
        list.appendChild(el("li", "is-" + s.state, (STEP_ICON[s.state] || "") + " " + s.label + suffix));
      });
      box.appendChild(list);
    } else if (!isError) {
      box.appendChild(el("p", "service-status-note", "還沒準備好：AI 分科服務"));
    }
    box.appendChild(el("p", "service-status-note",
                       "準備好之前可以先打字，但還不能送出；好了這個框會自己消失。"));
    box.hidden = false;
  }

  function becomeReady() {
    ready = true;
    if (box) box.hidden = true;
    lockControls(false);
    // 剛剛按送出被擋時跳出的那句，好了就收掉（別的錯誤，例如研究編號沒填，留著）
    var err = document.getElementById("errBanner");
    if (err && err.textContent === NOT_READY_MSG && window.App && window.App.clearError) window.App.clearError();
  }

  function poll() {
    var ctrl = window.AbortController ? new AbortController() : null;
    var timer = ctrl && setTimeout(function () { ctrl.abort(); }, HEALTH_TIMEOUT_MS);
    fetch("/health", { cache: "no-store", signal: ctrl ? ctrl.signal : undefined })
      .then(function (r) { return r.json(); })
      .catch(function () { return null; })   // 連不上 gateway、回的不是 JSON、等太久
      .then(function (h) {
        clearTimeout(timer);
        if (h && h.ok === true) { becomeReady(); return; }
        render(h);
        setTimeout(poll, POLL_MS);
      });
  }

  // 等 app.js／voice.js 都初始化完（它們會依功能旗標設定按鈕），再鎖住按鈕、開始問。
  // 第一次問的結果回來前（最多約 3 秒，gateway 問 :8001 的逾時）按鈕鎖著、框還沒出現。
  document.addEventListener("DOMContentLoaded", function () {
    lockControls(true);
    poll();
  });
})();
