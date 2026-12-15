/* ============================================================
 * app/web/js/tracker.js
 * ------------------------------------------------------------
 * 使用者互動全紀錄：前端埋點蒐集器。單檔、零相依、IIFE。
 *
 * 設計原則（比照 CLAUDE.md 的 fail-safe 側通道精神）：
 *   - 記錄是側通道，絕不影響臨床主流程。任何內部錯誤只能被吞掉，
 *     不得冒泡到呼叫端（app.js / voice.js / feedback-widget.js）。
 *     因此每個對外函式與每個非同步分支都各自包一層 try/catch，
 *     而不是靠外層單一 try/catch 一次包住（非同步例外跨不過去）。
 *   - session_id 完全信任 context.js 已備妥的 window.APP_CONTEXT.sessionId，
 *     讀不到就整個不記錄——不自己另外產生一個，避免與既有的
 *     feedback-widget/session 機制分裂出第二套 id。
 *   - 佇列採「湊批 + 定時」雙觸發：筆數到門檻就立刻送，否則等
 *     3 秒定時器送，離開頁面則用 sendBeacon 盡量送出最後一批。
 *
 * 對外 API：window.Tracker = { track, flush, getSessionId }
 * 呼叫端一律要用 `window.Tracker && Tracker.track(...)` 的寫法，
 * 即使本檔案未載入（或載入失敗）也不會讓呼叫端拋錯。
 * ============================================================ */
(function () {
  "use strict";

  // ---- 常數（對齊規格書 §8）----
  var FLUSH_BATCH_SIZE = 8;     // 佇列滿此筆數立刻送出
  var FLUSH_INTERVAL_MS = 3000; // 或距上次送出超過這麼久就送出
  var MAX_QUEUE_SIZE = 200;     // 佇列上限，超過丟棄最舊的並記一筆 client_error
  // sendBeacon／fetch(keepalive) 在 Chromium 系瀏覽器共用約 64KB 的單次請求配額，
  // 超過就整批送不出去——且這通常發生在頁面即將關閉的那一刻，沒有第二次機會。
  // 留一截安全餘裕（48KB），超過就對半拆批，而不是賭它塞得進 64KB。
  var SAFE_BATCH_BYTES = 48 * 1024;

  // ---- 內部狀態 ----
  var queue = [];
  var seqCounter = 0;      // 同 session 內單調遞增，供後端排序用
  var trackedCount = 0;    // 累計已產生的事件數（含已送出的），供 page_hide 回報用
  var flushTimer = null;
  var pageLoadAt = Date.now();
  var hideLogged = false;  // 「同一次隱藏只記一筆」的去重旗標

  // 畫面階段轉換（appcontextchange）：起始值沿用 APP_CONTEXT 目前的階段，
  // 避免頁面載入當下第一次 setAppContext 就誤判成一次「轉換」。
  var lastStage = (window.APP_CONTEXT && window.APP_CONTEXT.flowStage) || "home";
  var lastStageAt = Date.now();

  // 階段 → 步驟指示器編號（1~4），純粹是重播頁好排序用的衍生欄位；
  // 對照 app.js goStage() 呼叫時傳入的 step（stepper 共 4 步）。
  // 規格書 payload 只寫了 `step` 三個字沒有進一步定義，這裡採最貼近
  // 畫面語意的對照，查無此階段（如 error）則給 null，不強行瞎猜。
  var STAGE_STEP = {
    home: 1, triage_result: 2, intake: 3, intake_review: 3, report: 4, done: 4
  };

  // ---- 工具 ----
  function currentFlowStage() {
    try {
      return (window.APP_CONTEXT && window.APP_CONTEXT.flowStage) || "unknown";
    } catch (e) {
      return "unknown";
    }
  }

  function getSessionId() {
    try {
      return (window.APP_CONTEXT && window.APP_CONTEXT.sessionId) || "";
    } catch (e) {
      return "";
    }
  }

  // ---- 佇列 ----
  function enqueue(evt) {
    queue.push(evt);
    if (queue.length > MAX_QUEUE_SIZE) {
      var dropped = queue.length - MAX_QUEUE_SIZE;
      queue.splice(0, dropped); // 丟棄最舊的
      // 記一筆 client_error 說明本次溢位；直接 push 而非呼叫 enqueue()，
      // 避免萬一還是超過上限時遞迴（此處至多多出 1 筆，可接受）。
      queue.push({
        event_type: "client_error",
        client_ts: new Date().toISOString(),
        seq: seqCounter++,
        actor: "system",
        flow_stage: currentFlowStage(),
        question_id: null,
        label: "追蹤佇列已滿，捨棄 " + dropped + " 筆最舊事件",
        duration_ms: null,
        payload: { message: "tracker queue overflow", dropped: dropped }
      });
    }
  }

  // ---- 主要記錄入口 ----
  // opts: { label, payload, questionId, flowStage, durationMs, actor }
  function track(eventType, opts) {
    try {
      if (!eventType) return;
      var sessionId = getSessionId();
      if (!sessionId) return; // 讀不到 session id 就不記錄（規格書 §8）

      opts = opts || {};
      trackedCount++;
      enqueue({
        event_type: eventType,
        client_ts: new Date().toISOString(),
        seq: seqCounter++,
        actor: opts.actor || "user",
        flow_stage: opts.flowStage || currentFlowStage(),
        question_id: (opts.questionId !== undefined) ? opts.questionId : null,
        label: opts.label || "",
        duration_ms: (typeof opts.durationMs === "number") ? opts.durationMs : null,
        payload: opts.payload || {}
      });

      if (queue.length >= FLUSH_BATCH_SIZE) {
        flush(false);
      } else {
        scheduleFlush();
      }
    } catch (e) {
      // 追蹤本身絕不可影響主流程，靜默吞掉。
    }
  }

  function scheduleFlush() {
    if (flushTimer) return; // 已有排程中的計時器，不重複排
    flushTimer = setTimeout(function () {
      flushTimer = null;
      flush(false);
    }, FLUSH_INTERVAL_MS);
  }

  function buildBody(events) {
    return {
      client: {
        session_id: getSessionId(),
        user_agent: (navigator.userAgent || "").slice(0, 500),
        lang: (navigator.language || "").slice(0, 50),
        viewport: { w: window.innerWidth || 0, h: window.innerHeight || 0 }
      },
      events: events
    };
  }

  // 估算字串的 UTF-8 位元組數（sendBeacon/fetch 配額看的是位元組，不是字元數，
  // 中文字元在 UTF-8 下佔 3 bytes，用 .length 會嚴重低估）。
  // 依序嘗試 TextEncoder → Blob，兩者都不可用的極舊環境才退回 .length 粗估
  // （寧可低估後仍送出失敗，也不要因為量測本身拋錯而讓事件整批消失）。
  function payloadBytes(str) {
    try {
      if (typeof TextEncoder !== "undefined") {
        return new TextEncoder().encode(str).length;
      }
    } catch (e) { /* 落到下一個量測方式 */ }
    try {
      if (typeof Blob !== "undefined") {
        return new Blob([str]).size;
      }
    } catch (e) { /* 落到下一個量測方式 */ }
    return str.length;
  }

  // 實際送出單一次 HTTP 請求（呼叫前已確保 payloadStr 在安全大小內）。
  // useBeacon 為 true 時優先用 navigator.sendBeacon（頁面離開時唯一可靠的
  // 送法），不支援或回傳 false 才退回 fetch(keepalive)。
  // 一般 flush 走 fetch，失敗最多重試一次（isRetry 旗標避免無限重試，
  // 兩次都失敗就直接放棄——不放回佇列，避免記憶體無上限累積）。
  function dispatchPayload(payloadStr, useBeacon) {
    function viaFetch(keepalive, isRetry) {
      try {
        fetch("/api/track", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: payloadStr,
          keepalive: !!keepalive
        }).then(function (res) {
          if (!res.ok && !isRetry) viaFetch(keepalive, true);
        }).catch(function () {
          if (!isRetry) viaFetch(keepalive, true);
        });
      } catch (e) {
        // 連 fetch 呼叫本身都拋錯（極舊瀏覽器）→ 靜默丟棄，不阻塞 UI。
      }
    }

    if (useBeacon && navigator.sendBeacon) {
      var sent = false;
      try {
        var blob = new Blob([payloadStr], { type: "text/plain;charset=UTF-8" });
        sent = navigator.sendBeacon("/api/track", blob);
      } catch (e) {
        sent = false;
      }
      if (!sent) viaFetch(true, false); // beacon 失敗才退回 fetch keepalive
      return;
    }
    viaFetch(!!useBeacon, false);
  }

  // 把單一筆過大的事件換成「這裡曾有一筆過大事件」的留痕標記再送出，
  // 而不是靜默丟棄——寧可留下痕跡，重播頁至少看得出漏了什麼。
  function buildDroppedStub(evt, bytes) {
    return {
      event_type: evt.event_type || "client_error",
      client_ts: evt.client_ts || new Date().toISOString(),
      seq: (typeof evt.seq === "number") ? evt.seq : seqCounter++,
      actor: "system",
      flow_stage: evt.flow_stage || currentFlowStage(),
      question_id: evt.question_id || null,
      label: "事件過大已捨棄內容（約 " + bytes + " bytes）",
      duration_ms: evt.duration_ms || null,
      payload: { _dropped: true, _reason: "payload too large", _bytes: bytes }
    };
  }

  // 送出一批事件。組出 JSON 後量測位元組數：
  //   - 在安全門檻內 → 直接送。
  //   - 超過且不只一筆 → 對半拆開，各自遞迴（同一條 beacon/fetch 退路邏輯）。
  //   - 超過且只剩一筆 → 換成留痕標記後再送（此時必定在門檻內）。
  function sendBatch(events, useBeacon) {
    if (!events || !events.length) return;

    var payloadStr;
    try {
      payloadStr = JSON.stringify(buildBody(events));
    } catch (e) {
      return; // 序列化失敗（極罕見，如循環參照）直接丟棄，不留在記憶體
    }

    var bytes = payloadBytes(payloadStr);
    if (bytes <= SAFE_BATCH_BYTES) {
      dispatchPayload(payloadStr, useBeacon);
      return;
    }

    if (events.length === 1) {
      var stub = buildDroppedStub(events[0], bytes);
      var stubStr;
      try {
        stubStr = JSON.stringify(buildBody([stub]));
      } catch (e) {
        return;
      }
      dispatchPayload(stubStr, useBeacon);
      return;
    }

    var mid = Math.ceil(events.length / 2);
    sendBatch(events.slice(0, mid), useBeacon);
    sendBatch(events.slice(mid), useBeacon);
  }

  // useBeacon 供頁面離開時呼叫（visibilitychange/pagehide）。
  function flush(useBeacon) {
    try {
      if (flushTimer) { clearTimeout(flushTimer); flushTimer = null; }
      if (!queue.length) return;
      if (!getSessionId()) { queue.length = 0; return; } // 沒 session 就整批捨棄
      var batch = queue.splice(0, queue.length);
      sendBatch(batch, !!useBeacon);
    } catch (e) {
      // 送出失敗不得阻塞 UI，靜默吞掉。
    }
  }

  // ---- 掛鉤 1：appcontextchange → stage_change ----
  // context.js:100 已 dispatch 此事件、目前無人監聽，這是零侵入的主要掛鉤點：
  // 不需要在 app.js 每個 goStage() 呼叫點各自加一行埋點。
  function onAppContextChange(ev) {
    try {
      var ctx = (ev && ev.detail) || window.APP_CONTEXT || {};
      var to = ctx.flowStage || "unknown";
      if (to === lastStage) return; // 同階段內其他欄位變動（如 progress）不算轉換
      var now = Date.now();
      var from = lastStage;
      var durationMs = now - lastStageAt;
      lastStage = to;
      lastStageAt = now;
      track("stage_change", {
        label: from + " → " + to,
        flowStage: to,
        durationMs: durationMs,
        payload: {
          from: from,
          to: to,
          step: (STAGE_STEP[to] !== undefined) ? STAGE_STEP[to] : null
        }
      });
    } catch (e) {
      // no-op
    }
  }

  // ---- 掛鉤 2：頁面隱藏/離開 → page_hide ----
  // reason 只是描述觸發來源，total_ms/event_count 才是分析要看的欄位。
  function recordPageHide(reason) {
    if (hideLogged) return; // 同一次隱藏只記一筆
    hideLogged = true;
    var countBefore = trackedCount; // 這次 page_hide 事件「之前」累計的事件數
    var totalMs = Date.now() - pageLoadAt;
    track("page_hide", {
      durationMs: totalMs,
      label: "頁面停留 " + Math.round(totalMs / 1000) + " 秒",
      payload: { reason: reason, total_ms: totalMs, event_count: countBefore }
    });
    flush(true);
  }

  // ---- 掛鉤 3：前端例外 → client_error ----
  function onWindowError(ev) {
    try {
      var msg = (ev && ev.message) ? String(ev.message) : "window error";
      track("client_error", {
        actor: "system",
        label: msg.slice(0, 200),
        payload: {
          message: msg,
          source: (ev && ev.filename) ? (ev.filename + ":" + ev.lineno + ":" + ev.colno) : "window.onerror",
          stage: currentFlowStage()
        }
      });
    } catch (e) {
      // no-op
    }
  }
  function onUnhandledRejection(ev) {
    try {
      var reason = ev && ev.reason;
      var msg = (reason && reason.message) ? reason.message : String(reason);
      track("client_error", {
        actor: "system",
        label: String(msg).slice(0, 200),
        payload: { message: msg, source: "unhandledrejection", stage: currentFlowStage() }
      });
    } catch (e) {
      // no-op
    }
  }

  // ---- 對外暴露（先掛好，即使下面事件監聽註冊失敗，track/flush 仍可用）----
  window.Tracker = {
    track: track,
    flush: function (useBeacon) { flush(useBeacon); },
    getSessionId: getSessionId
  };

  // ---- 掛鉤 0：page_load（規格書 §2）----
  // 必須在 session_id 就緒之後才送：context.js 依 §8 約定在本檔之前以
  // 同步 <script> 載入，執行到這裡時 window.APP_CONTEXT.sessionId 與
  // window.__SERVER_FEATURES 皆已備妥。track() 內部本身已全面 try/catch，
  // 外層仍包一層 try/catch：組 payload 物件字面值本身若在 location/document
  // 取值時拋錯，是發生在呼叫 track() 之前，track() 內部的 try/catch 攔不到。
  try {
    track("page_load", {
      label: "頁面載入",
      payload: {
        url: (typeof location !== "undefined") ? location.href : "",
        referrer: (typeof document !== "undefined") ? document.referrer : "",
        features: window.__SERVER_FEATURES || {}
      }
    });
  } catch (e) {
    // no-op：page_load 送不出去不得影響後續事件監聽註冊與整體頁面運作。
  }

  // ---- 事件監聽註冊（各自獨立 try/catch，互不影響）----
  try {
    window.addEventListener("appcontextchange", onAppContextChange);
  } catch (e) { /* no-op */ }

  try {
    document.addEventListener("visibilitychange", function () {
      if (document.visibilityState === "hidden") {
        recordPageHide("visibilitychange");
      } else if (document.visibilityState === "visible") {
        hideLogged = false; // 重新可見，下一次隱藏要再記一筆
      }
    });
  } catch (e) { /* no-op */ }

  try {
    window.addEventListener("pagehide", function () {
      recordPageHide("pagehide");
    });
  } catch (e) { /* no-op */ }

  try {
    window.addEventListener("error", onWindowError);
  } catch (e) { /* no-op */ }

  try {
    window.addEventListener("unhandledrejection", onUnhandledRejection);
  } catch (e) { /* no-op */ }
})();
