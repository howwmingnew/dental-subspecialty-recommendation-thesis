/* ============================================================
 * app/web/js/voice.js
 * ------------------------------------------------------------
 * 語音相關邏輯（錄音 / ASR 語音作答 / TTS 播放 / 語速 / 語言）。
 *
 * 目前 FEATURES.voice / FEATURES.tts 皆為 false（見 context.js）：
 * 本檔案的 UI 元件維持「可見但停用」，並顯示「即將推出」徽章。
 * 所有原本的錄音／播放邏輯**完整保留**，只是在每個進入點加上
 * flag 判斷 gate 住——之後把 FEATURES.voice / FEATURES.tts 改成
 * true，這裡的功能就會照常運作，不需要再改邏輯。
 *
 * 對外暴露（供 app.js 呼叫）：
 *   App.Voice.init()                 頁面啟動時呼叫一次
 *   App.Voice.playReplyFromB64(b64)  串流完成時嘗試播放語音回覆
 *   App.Voice.pickMimeType()         供 app.js 之外少數共用情境
 *
 * 依賴 app.js 提供（在使用者互動之前就會就緒，函式參照在呼叫當下
 * 才解析，載入順序無需講究）：
 *   App.showError(msg) / App.clearError()
 *   App.showIntakeErr(msg, retryFn) / App.clearIntakeErr()
 *   App.runStream(url, form, initial)
 * ============================================================ */
(function () {
  "use strict";
  window.App = window.App || {};
  var FEATURES = window.FEATURES;

  // ---- DOM：首頁錄音區 ----
  var micBtn   = document.getElementById("micBtn");
  var micLabel = document.getElementById("micLabel");
  var hintEl   = document.getElementById("hint");
  var statusEl = document.getElementById("status");
  var envBanner = document.getElementById("envBanner");

  // ---- DOM：語速 / 語言 / 重播 ----
  var speedSlider = document.getElementById("speedSlider");
  var speedVal    = document.getElementById("speedVal");
  var replayBtn   = document.getElementById("replayBtn");
  var player      = document.getElementById("player");

  // ---- DOM：問診語音作答 ----
  var intakeMicBtn = document.getElementById("intakeMic");

  // ---- State ----
  var homeSession = null, intakeSession = null;   // 正在進行的一次錄音（startSession）
  var lastAudioUrl = null;

  function noop() {}

  /* ---------------- 環境 / MIME ---------------- */
  function micAvailable() {
    return !!(navigator.mediaDevices &&
              typeof navigator.mediaDevices.getUserMedia === "function" &&
              typeof window.MediaRecorder !== "undefined");
  }
  function showEnvBanner(msg) {
    if (!envBanner) return;
    envBanner.textContent = msg;
    envBanner.classList.add("show");
  }
  function disableMic() { if (micBtn) micBtn.disabled = true; }
  // AI 服務（含語音辨識）還在載入就不給錄（service-status.js）
  function servicesReady() { return !window.ServiceStatus || window.ServiceStatus.ready(); }

  function pickMimeType() {
    var candidates = [
      "audio/webm;codecs=opus", "audio/webm",
      "audio/ogg;codecs=opus", "audio/ogg",
    ];
    if (window.MediaRecorder && MediaRecorder.isTypeSupported) {
      for (var i = 0; i < candidates.length; i++) {
        if (MediaRecorder.isTypeSupported(candidates[i])) return candidates[i];
      }
    }
    return "";
  }
  App.Voice = App.Voice || {};
  App.Voice.pickMimeType = pickMimeType;

  /* ---------------- 計時 / 狀態列 ---------------- */
  function fmtTime(ms) {
    var s = Math.floor(ms / 1000);
    var m = Math.floor(s / 60);
    s = s % 60;
    return (m < 10 ? "0" : "") + m + ":" + (s < 10 ? "0" : "") + s;
  }
  function setStatus(html) { if (statusEl) statusEl.innerHTML = html; }
  function clearStatus() { if (statusEl) statusEl.textContent = ""; }

  /* ---------------- 錄音中：音量跳動＋秒數 ----------------
   * 主任 11/26（GitHub #9）：病人不知道有沒有錄到，一直重唸。錄音時讓幾條小長條跟著聲音大小跳，
   * 旁邊顯示錄了幾秒；有跳就是有收到聲音。首頁與問診語音作答共用。 */
  var METER_BARS = [0.55, 0.8, 1, 0.8, 0.55];   // 中間高、兩邊低
  function recordingHtml(prefix) {
    var bars = METER_BARS.map(function () { return "<i></i>"; }).join("");
    return prefix + '<span class="rec-time">00:00</span>' +
           '<span class="level-meter" aria-hidden="true">' + bars + "</span>";
  }
  // 要在點擊當下呼叫：iPad Safari 不是點擊當下建立的 AudioContext 會一直暫停，長條就不會動。
  function openAudioContext() {
    var AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return null;
    try {
      var ctx = new AC();
      if (ctx.state === "suspended") ctx.resume().catch(noop);
      return ctx;
    } catch (e) {
      console.warn("音量條無法啟動", e);
      return null;
    }
  }
  // close() 回 Promise，失敗也只是本來就關了；不接住會在主控台留一筆未處理的錯誤
  function closeAudio(ctx) {
    try { if (ctx) ctx.close().catch(noop); } catch (e) { /* 已關 */ }
  }
  // 把 container 換成「prefix 00:00 ▂▅▇▅▂」，秒數每 0.5 秒走一次、長條跟著麥克風音量跳；
  // 回傳停止用的函式。長條動不了（瀏覽器不支援、聲音接不上）就拿掉，只留秒數——
  // 不動的長條會讓病人以為沒收到聲音。
  // voice：{heard, blind}——有聽到說話聲就把 heard 設 true；長條動不了就設 blind（聽不出有沒有說話）。
  function startRecIndicator(container, prefix, mediaStream, ctx, voice) {
    if (!container) { voice.blind = true; return noop; }
    container.innerHTML = recordingHtml(prefix);
    var since = Date.now(), timeEl = container.querySelector(".rec-time");
    var clock = setInterval(function () { timeEl.textContent = fmtTime(Date.now() - since); }, 500);
    var meterEl = container.querySelector(".level-meter");
    var stopMeter = startLevelMeter(mediaStream, meterEl.querySelectorAll("i"), ctx, voice, function () {
      voice.blind = true;
      if (meterEl.parentNode) meterEl.parentNode.removeChild(meterEl);
    });
    return function stop() { clearInterval(clock); stopMeter(); };
  }
  var VOICE_LEVEL = 0.15;   // 音量（放大後）超過這個算有在說話；安靜的房間約 0.02～0.05
  // 接上麥克風的聲音，讓長條跟著音量跳；回傳停止用的函式。接不上就呼叫 onUnavailable。
  function startLevelMeter(mediaStream, bars, ctx, voice, onUnavailable) {
    var analyser, raf = null;
    try {
      if (!ctx) throw new Error("沒有 AudioContext");
      analyser = ctx.createAnalyser();
      analyser.fftSize = 512;
      ctx.createMediaStreamSource(mediaStream).connect(analyser);
    } catch (e) {
      console.warn("音量條無法啟動", e);
      onUnavailable();
      return noop;
    }
    // 一秒後還沒跑起來（iPad 不讓它恢復）＝長條不會動，拿掉
    var checkId = setTimeout(function () {
      if (ctx.state !== "running") { console.warn("音量條沒有啟動：", ctx.state); onUnavailable(); }
    }, 1000);
    var buf = new Uint8Array(analyser.fftSize), level = 0;
    (function draw() {
      analyser.getByteTimeDomainData(buf);
      var sum = 0;
      for (var i = 0; i < buf.length; i++) { var v = (buf[i] - 128) / 128; sum += v * v; }
      var target = Math.min(1, Math.sqrt(sum / buf.length) * 5);   // 一般說話約 0.05～0.2，放大到看得出來
      if (target > VOICE_LEVEL) voice.heard = true;
      level = target > level ? target : level * 0.85 + target * 0.15;   // 升得快、降得慢，比較看得清楚
      for (var j = 0; j < bars.length; j++) {
        bars[j].style.transform = "scaleY(" + Math.max(0.15, level * METER_BARS[j]).toFixed(2) + ")";
      }
      raf = requestAnimationFrame(draw);
    })();
    return function stop() {
      clearTimeout(checkId);
      if (raf) cancelAnimationFrame(raf);
    };
  }

  /* ---------------- 一次錄音（首頁與問診語音作答共用）----------------
   * 麥克風、MediaRecorder、秒數＋音量條、即時字幕綁在一起：一起開、一起關——不管是按停止、
   * 麥克風被拔掉、錄音中換了畫面（按按鈕作答跳到下一題）、還是按了暫停（App.Voice.cancel）。
   * 每次錄音各有一份，上一次的停止事件不會關到這一次的。要在點擊當下呼叫（AudioContext 要在點擊當下建立）。
   *   o.container／o.prefix：秒數＋音量條畫在哪、前面放什麼字
   *   o.onStart()：真的開始錄了
   *   o.onPartial(text)：錄音中聽到的字（即時字幕，只是預覽；可省略）
   *   o.onStop(blob)：按停止或麥克風斷掉（blob 可能是空的）
   *   o.onCancel()：錄音中換了畫面或暫停，錄到的不要了
   *   o.onError(err)：拿不到麥克風
   * 回傳 { recording, stop(), cancel() }。 */
  // 使用者 11/28 iPad 試過嫌慢：從 1 秒／1.2 秒調快，上一次回來就馬上送下一次（不等切段）
  var PARTIAL_EVERY_MS = 500;        // 錄音每隔多久切一段（切好就可以送去辨識）
  var PARTIAL_MIN_MS = 800;          // 錄不到這麼久先不送（太短辨識不出東西）
  var PARTIAL_MAX_MS = 30000;        // 錄超過這麼久就不再送（每次都從頭重聽，越長越占顯示卡）
  var PARTIAL_BUSY_WAIT_MS = 1000;   // 伺服器忙或失敗：隔一下再送，不要一回來就馬上再送
  function startSession(o) {
    var ctx = openAudioContext();
    var recorder = null, mediaStream = null, stopIndicator = noop, partial = null;
    var ended = false, discard = false, finished = false, chunks = [], type = "";
    var voice = { heard: false, blind: false };
    // recording：真的在錄（麥克風開好了、還沒按停止）
    var session = { get recording() { return !!recorder && !ended; } };
    var unwatch = watchMove(function () { end(true); });

    function release() {
      unwatch();
      if (partial) partial.stop();
      stopIndicator(); stopIndicator = noop;
      if (mediaStream) mediaStream.getTracks().forEach(function (t) { t.stop(); });
      closeAudio(ctx);
    }
    function finish(blob) {
      if (finished) return;   // recorder.stop() 丟錯時這裡先收過，之後的 stop 事件不再收一次
      finished = ended = true;
      release();
      if (discard) (o.onCancel || noop)(); else o.onStop(blob);
    }
    function end(drop) {
      if (ended) return;
      ended = true; discard = drop;
      if (!recorder) return;   // 麥克風還沒開好：開好後直接收掉
      try { recorder.stop(); } catch (e) { finish(new Blob([])); }
    }
    session.stop = function () { end(false); };
    session.cancel = function () { end(true); };

    navigator.mediaDevices.getUserMedia({ audio: true }).then(function (s) {
      mediaStream = s;
      if (ended) { finish(new Blob([])); return; }
      recorder = newRecorder(s);
      type = recorder.mimeType || "audio/webm";
      if (o.onPartial) {
        partial = partialSender(o.onPartial, voice,
          function () { return new Blob(chunks, { type: type }); },
          function () { if (!ended && recorder.state === "recording") recorder.requestData(); });
      }
      recorder.addEventListener("dataavailable", function (ev) {
        if (!ev.data || !ev.data.size) return;
        chunks.push(ev.data);
        if (ev.data.type) type = ev.data.type;   // Safari 沒指定格式時，開始錄之前讀不到 mimeType
        if (partial && !ended) partial.send();
      });
      recorder.addEventListener("stop", function () { finish(new Blob(chunks, { type: type })); });
      // 有即時字幕才切段（每段都接在前面後面，整串合起來仍是一個完整的檔）
      if (partial) recorder.start(PARTIAL_EVERY_MS); else recorder.start();
      stopIndicator = startRecIndicator(o.container, o.prefix, s, ctx, voice);
      o.onStart();
    }).catch(function (err) {
      ended = true;
      release();
      // 權限框還開著時就換了畫面：病人之後按拒絕，也不要在新畫面跳錯誤
      if (discard) (o.onCancel || noop)(); else o.onError(err);
    });
    return session;
  }

  function newRecorder(stream) {
    var mimeType = pickMimeType();
    try {
      return mimeType ? new MediaRecorder(stream, { mimeType: mimeType }) : new MediaRecorder(stream);
    } catch (e) {
      return new MediaRecorder(stream);
    }
  }

  // 畫面換了（APP_CONTEXT 的 flowStage 或 questionId 變了）就呼叫 onMove 一次；回傳取消監聽的函式。
  function watchMove(onMove) {
    var app = window.APP_CONTEXT || {}, stage = app.flowStage, qid = app.questionId;
    function stop() { window.removeEventListener("appcontextchange", listener); }
    function listener(e) {
      var c = e.detail || {};
      if (c.flowStage !== stage || c.questionId !== qid) { stop(); onMove(); }
    }
    window.addEventListener("appcontextchange", listener);
    return stop;
  }

  // 即時字幕：上一次還沒回來就不送（不排隊）；上次送出後沒聽到說話聲也不送（結果不會變，
  // 又可能把雜音辨識成怪字）；錄超過 PARTIAL_MAX_MS 就不再送。伺服器回 busy（顯示卡在忙、
  // 要換語言模型）或失敗：隔 1 秒再送（別人在寫病歷時要忙好幾秒，不隔的話會一直送、伺服器一直轉檔）。
  //   onText(text)：聽到的字　audio()：從頭到現在的錄音　more()：請錄音馬上切出新的一段（切好會再呼叫 send）
  function partialSender(onText, voice, audio, more) {
    var startedAt = Date.now(), pending = false, notBefore = 0, stopped = false;
    function send() {
      var now = Date.now();
      if (stopped || pending || now < notBefore) return;
      if (now - startedAt < PARTIAL_MIN_MS || now - startedAt > PARTIAL_MAX_MS) return;
      if (!voice.blind && !voice.heard) return;
      voice.heard = false; pending = true;
      var ok = false;
      postAudio("/intake/asr_partial", audio(), "partial.webm")
        .then(function (r) { return r.ok ? r.json() : null; })
        .then(function (d) {
          ok = !!d && !d.busy;
          var text = ok && d.text ? d.text.trim() : "";
          if (text && !stopped) onText(text);
        })
        .catch(function (err) { console.warn("即時字幕失敗（錄完會再完整辨識）", err); })
        .then(function () {
          pending = false;
          if (stopped) return;
          if (!ok) {   // 這次沒拿到字：等一下再送同一段話（不然病人講完就安靜的話，字永遠不會出來）
            voice.heard = true;
            notBefore = Date.now() + PARTIAL_BUSY_WAIT_MS;
            return;
          }
          more();   // 馬上把到現在為止的錄音切出來送下一次，不等下一個切段
        });
    }
    return { send: send, stop: function () { stopped = true; } };
  }

  // 錄音中把聽到的字先寫進打字框（灰色，.listening），錄完換成正式辨識結果。
  // join(錄音前的字, 聽到的字)：首頁接在後面，問診直接取代。病人在錄音中自己改了字就不再蓋掉。
  function liveText(el, join) {
    var base = el ? el.value : "", shown = base, preview = "";
    function touched() { return el.value !== shown; }
    return {
      show: function (text) {
        if (!el || touched()) return;
        preview = text;
        shown = join(base, text);
        el.value = shown;
        el.classList.add("listening");
      },
      // 正式結果要放進框裡的整段字（並拿掉灰色）：沒改過＝錄音前的字配上結果；
      // 病人改過、但預覽那段還在（例如又點了快選）＝只把預覽那段換成結果；預覽被改掉了＝接在現在的字後面
      finalValue: function (text) {
        if (!el) return text;
        el.classList.remove("listening");
        if (!touched()) return join(base, text);
        var cur = el.value, i = preview ? cur.lastIndexOf(preview) : -1;
        if (i >= 0) return cur.slice(0, i) + text + cur.slice(i + preview.length);
        return joinTranscript(cur, text);
      },
      // 沒拿到正式結果：預覽的字拿掉，回到錄音前（病人自己改過就不動）
      revert: function () {
        if (!el) return;
        if (!touched()) el.value = base;
        el.classList.remove("listening");
      }
    };
  }

  function enterIdleUI() {
    if (!micBtn) return;
    micBtn.classList.remove("recording");
    micBtn.setAttribute("aria-pressed", "false");
    micBtn.setAttribute("aria-label", "開始錄音");
    if (micLabel) micLabel.textContent = "開始錄音";
  }
  function enterRecordingUI() {
    if (!micBtn) return;
    micBtn.classList.add("recording");
    micBtn.setAttribute("aria-pressed", "true");
    micBtn.setAttribute("aria-label", "停止錄音");
    if (micLabel) micLabel.textContent = "停止錄音";
  }

  /* ---------------- 錄音流程（首頁）---------------- */
  // 點麥克風：沒在錄就開始；在錄就停止；麥克風還在開（連按兩下）就不理。
  function toggleHomeRecording() {
    if (!homeSession) startRecording();
    else if (homeSession.recording) homeSession.stop();
  }

  function startRecording() {
    App.clearError();
    if (App.hideResult) App.hideResult();
    if (hintEl) hintEl.textContent = "錄音中…再點一下按鈕即可結束。";
    var live = liveText(document.getElementById("textInput"), joinTranscript);
    function backToIdle() {
      homeSession = null;
      if (hintEl) hintEl.textContent = "點一下開始說話，再點一下結束。";
      clearStatus();
      enterIdleUI();
    }
    homeSession = startSession({
      container: statusEl,
      prefix: '<span class="dot" aria-hidden="true"></span>錄音中 ',
      onStart: function () {
        enterRecordingUI();
        if (micBtn) micBtn.disabled = false;
      },
      onPartial: live.show,
      onStop: function (blob) {
        backToIdle();
        handleUpload(blob, live);
      },
      onCancel: function () {
        backToIdle();
        live.revert();
      },
      onError: function (err) {
        backToIdle();
        live.revert();
        if (err && (err.name === "NotAllowedError" || err.name === "SecurityError" || err.name === "PermissionDeniedError")) {
          App.showError("無法取得麥克風權限。請在瀏覽器允許此網站使用麥克風後再試一次。");
        } else if (err && err.name === "NotFoundError") {
          App.showError("找不到麥克風裝置，請確認已連接收音設備。");
        } else {
          App.showError("啟動麥克風失敗：" + (err && err.message ? err.message : "未知錯誤"));
        }
      }
    });
  }

  // 供 app.js 呼叫：還在錄音或辨識時不准送出（框裡可能是只聽到一半的灰色預覽字）。where：home／intake
  App.Voice.isBusy = function (where) {
    return where === "home" ? !!homeSession || homeTranscribing : !!intakeSession;
  };
  // 供 app.js 呼叫（問診按暫停）：正在錄的收掉，錄到的不要
  App.Voice.cancel = function () {
    if (homeSession) homeSession.cancel();
    if (intakeSession) intakeSession.cancel();
  };
  // 供 app.js 的 setBusy() 呼叫：串流處理中鎖住麥克風按鈕。
  App.Voice.setMicBusy = function (on) {
    if (!micBtn) return;
    micBtn.disabled = on || !FEATURES.voice || !micAvailable() || !servicesReady();
  };

  // 首頁的國語／台語選擇（radio 一直留在 DOM，換到問診階段也讀得到）；沒選到就用國語。
  function currentLang() {
    var langEl = document.querySelector('input[name="lang"]:checked');
    return langEl ? langEl.value : "zh";
  }
  App.Voice.currentLang = currentLang;
  // 錄音送去辨識（file＋首頁選的語言）。問診作答和主訴用同一個語言；以前問診寫死 "zh"，
  // 台語病人的回答會被國語模型聽。
  function postAudio(url, blob, filename) {
    var fd = new FormData();
    fd.append("file", blob, filename);
    fd.append("lang", currentLang());
    return fetch(url, {
      method: "POST", body: fd,
      // ⚠️ FormData body，絕不可手動設 Content-Type（會破壞 multipart boundary）
      headers: { "X-Session-Id": (window.APP_CONTEXT && window.APP_CONTEXT.sessionId) || "" }
    });
  }

  // 首頁錄音完：只轉文字（/intake/asr，不分科），貼進輸入框讓病人看過、可修改，再按「送出描述」。
  // 2026-10-17 使用者要求；以前是丟 /voice_triage_stream 一次做完辨識＋分科，辨識錯了也改不了。
  // live：錄音中先顯示的字（liveText），正式結果回來就換掉；沒拿到結果就拿掉。
  function handleUpload(blob, live) {
    if (!blob || blob.size === 0) {
      live.revert();
      App.showError("沒有錄到聲音，請再試一次（請確認有對著麥克風說話）。");
      return;
    }
    var lang = currentLang();
    setTranscribing(true);
    postAudio("/intake/asr", blob, "recording.webm")
      .then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then(function (d) {
        setTranscribing(false);
        var text = (d && d.text ? d.text : "").trim();
        if (!text) {
          live.revert();
          App.showError("沒有聽清楚，請再說一次，或改用打字。");
          return;
        }
        insertTranscript(live.finalValue(text));
        window.Tracker && window.Tracker.track("voice_text_inserted", {
          payload: { lang: lang, chars: text.length }
        });
      })
      .catch(function (err) {
        setTranscribing(false);
        live.revert();
        console.error("語音辨識失敗", err);
        App.showError("語音辨識失敗，請再試一次，或改用打字。");
      });
  }

  // 辨識中：鎖麥克風、狀態列顯示「辨識中」。
  var homeTranscribing = false;
  function setTranscribing(on) {
    homeTranscribing = on;
    if (micBtn) micBtn.disabled = on || !FEATURES.voice || !micAvailable() || !servicesReady();
    if (on) setStatus("辨識中，請稍候…");
    else clearStatus();
  }

  // 框裡已經有字就接在後面（補一個逗號）
  function joinTranscript(before, text) {
    var cur = before.replace(/\s+$/, "");
    if (!cur) return text;
    return cur + (/[，。,.!?！？、；;]$/.test(cur) ? "" : "，") + text;
  }
  // 把辨識結果放進輸入框，游標移到最後，方便病人接著改。
  function insertTranscript(value) {
    var ta = document.getElementById("textInput");
    if (!ta) return;
    ta.value = value;
    // 程式改 value 不會觸發 input：手動發一次，首頁快選按鈕才會跟著亮（app.js syncHomeChips）
    ta.dispatchEvent(new Event("input"));
    ta.focus();
    try { ta.setSelectionRange(ta.value.length, ta.value.length); } catch (e) { /* 忽略舊瀏覽器 */ }
  }

  /* ---------------- TTS 播放 ---------------- */
  function b64ToBlob(b64, type) {
    var bin = atob(b64 || "");
    var bytes = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Blob([bytes], { type: type || "audio/wav" });
  }
  function currentSpeed() {
    var v = speedSlider ? parseFloat(speedSlider.value) : 1.15;
    return isNaN(v) ? 1.0 : v;
  }
  function applyPlaybackRate() {
    if (!player) return;
    var r = currentSpeed();
    try { player.preservesPitch = true; } catch (e) {}
    try { player.mozPreservesPitch = true; } catch (e) {}
    try { player.webkitPreservesPitch = true; } catch (e) {}
    try { player.defaultPlaybackRate = r; } catch (e) {}
    try { player.playbackRate = r; } catch (e) {}
  }
  function playAudio(wavBlob) {
    if (lastAudioUrl) { URL.revokeObjectURL(lastAudioUrl); lastAudioUrl = null; }
    if (!wavBlob || wavBlob.size === 0) return;
    lastAudioUrl = URL.createObjectURL(wavBlob);
    player.src = lastAudioUrl;
    applyPlaybackRate();
    var p = player.play();
    if (p && typeof p.catch === "function") {
      p.catch(function () {
        if (hintEl) hintEl.textContent = "點「重播語音回覆」即可聽取系統回覆。";
      });
    }
  }
  // 串流 done 事件呼叫：僅在 FEATURES.tts 開啟時才真的播放（邏輯保留，flag gate）。
  App.Voice.playReplyFromB64 = function (b64) {
    if (!FEATURES.tts) return;
    playAudio(b64ToBlob(b64, "audio/wav"));
  };

  /* ---------------- 問診語音作答（/intake/asr）---------------- */
  function resetIntakeMic() {
    intakeMicBtn.classList.remove("recording");
    intakeMicBtn.disabled = false;
    intakeMicBtn.textContent = "🎤 語音作答";
  }

  // 錄完送正式辨識。辨識中病人直接按按鈕作答換了題：結果不要了，下一題的打字框和麥克風馬上恢復。
  function transcribeIntake(blob, live) {
    intakeMicBtn.textContent = "辨識中…";
    intakeMicBtn.disabled = true;
    var settled = false;
    var unwatch = watchMove(function () { if (settle()) live.revert(); });
    function settle() {
      if (settled) return false;
      settled = true;
      unwatch();
      intakeSession = null;
      resetIntakeMic();
      return true;
    }
    postAudio("/intake/asr", blob, "ans.webm")
      .then(function (r) {
        if (!r.ok) throw new Error("asr " + r.status);
        return r.json();
      })
      .then(function (d) {
        if (!settle()) return;
        var text = (d && d.text ? d.text : "").trim();
        if (!text) {
          live.revert();
          App.showIntakeErr("沒有聽清楚，請再說一次，或改用打字。", null);
          return;
        }
        App.fillIntakeText(live.finalValue(text));
      }).catch(function (err) {
        if (!settle()) return;
        live.revert();
        console.error("語音作答失敗", err);
        App.showIntakeErr("語音辨識失敗，請改用打字或重試。", null);
      });
  }

  function bindIntakeMic() {
    if (!intakeMicBtn) return;
    intakeMicBtn.addEventListener("click", function () {
      window.Tracker && window.Tracker.track("mic_click", {
        payload: { context: "intake", gated: !FEATURES.voice }
      });
      if (!FEATURES.voice) return; // gate：目前語音作答尚未開放
      // 有按鈕的題目打字框預設藏著；按語音作答就打開，病人才看得到辨識結果（使用者 2026-11-25）
      if (window.App && App.revealIntakeText) App.revealIntakeText();
      // 在錄就停止；麥克風還在開（連按兩下）或還在辨識就不理（辨識完才能再錄，結果才不會蓋到新的錄音）
      if (intakeSession) {
        if (intakeSession.recording) intakeSession.stop();
        return;
      }
      var live = liveText(document.getElementById("intakeText"), function (before, text) { return text; });
      function backToIdle() {
        intakeSession = null;
        resetIntakeMic();
        live.revert();
      }
      intakeSession = startSession({
        container: intakeMicBtn,
        prefix: "■ 停止錄音 ",
        onStart: function () { intakeMicBtn.classList.add("recording"); },
        onPartial: live.show,
        onStop: function (blob) {
          intakeMicBtn.classList.remove("recording");
          transcribeIntake(blob, live);
        },
        onCancel: backToIdle,   // 錄音中按按鈕作答換了題、或按了暫停
        onError: function (err) {
          console.warn("麥克風授權失敗", err);
          backToIdle();
          alert("需要麥克風權限，您也可以直接打字作答。");
        }
      });
    });
  }

  /* ---------------- 「即將推出」disabled UI 套用 ---------------- */
  // 元素標上 data-feature="voice|tts" 與 data-soon-title="…"，
  // 這裡統一依 FEATURES 決定 disabled / aria-disabled / title / 徽章顯示。
  // 之後把對應旗標改 true，這裡會自動解除 disabled，不需要再改 HTML。
  function applyFeatureGating() {
    var nodes = document.querySelectorAll("[data-feature]");
    for (var i = 0; i < nodes.length; i++) {
      var el = nodes[i];
      var key = el.getAttribute("data-feature");
      var enabled = !!FEATURES[key];
      if (typeof el.disabled !== "undefined") el.disabled = !enabled;
      el.setAttribute("aria-disabled", enabled ? "false" : "true");
      if (enabled) {
        el.removeAttribute("title");
      } else {
        var t = el.getAttribute("data-soon-title");
        if (t) el.title = t;
      }
    }
    // data-feature-hide：旗標關閉時整塊隱藏（而非 disabled）。
    // 目前用於「辨識語言」「回覆語速」兩塊；旗標開啟時自動恢復顯示。
    // 用 .feature-hidden class（display:none !important，見 app.css），
    // 不與 .home-only 的行內 display 切換互相覆蓋。
    var hideNodes = document.querySelectorAll("[data-feature-hide]");
    for (var h = 0; h < hideNodes.length; h++) {
      var hn = hideNodes[h];
      var hideKey = hn.getAttribute("data-feature-hide");
      hn.classList.toggle("feature-hidden", !FEATURES[hideKey]);
    }
    var badges = document.querySelectorAll(".badge-soon, .feature-note");
    for (var j = 0; j < badges.length; j++) {
      var b = badges[j];
      var scope = b.getAttribute("data-feature-scope") || "voice";
      b.style.display = FEATURES[scope] ? "none" : "";
    }
    applyVoiceLangs();
  }

  // 首頁（name=lang）和問診作答框（name=langIntake）各一組辨識語言鈕，選哪組都同步到另一組；
  // 送出錄音照讀首頁那組（currentLang）。
  var LANG_GROUPS = ["lang", "langIntake"];
  function syncLang(value) {
    for (var i = 0; i < LANG_GROUPS.length; i++) {
      var r = document.querySelector('input[name="' + LANG_GROUPS[i] + '"][value="' + value + '"]');
      if (r) r.checked = true;
    }
  }
  document.addEventListener("change", function (e) {
    var t = e.target;
    if (t && t.checked && LANG_GROUPS.indexOf(t.name) !== -1) syncLang(t.value);
  });

  // 只顯示伺服器有載的辨識語言（FEATURES.voiceLangs）；原本選的被藏起來時，改選第一個可用的。
  // 例：start.ps1 -Voice -TwOnly 只載台語模型 → 藏起「國語」並選「台語」，
  // 免得病人選國語、實際卻是台語模型在聽。
  function applyVoiceLangs() {
    var allowed = FEATURES.voiceLangs || ["zh", "tw"];
    var radios = document.querySelectorAll('input[name="lang"], input[name="langIntake"]');
    for (var i = 0; i < radios.length; i++) {
      var ok = allowed.indexOf(radios[i].value) !== -1;
      var label = radios[i].closest(".lang-opt") || radios[i].parentNode;
      label.style.display = ok ? "" : "none";
      if (!ok) radios[i].checked = false;
    }
    var cur = document.querySelector('input[name="lang"]:checked');
    syncLang(cur ? cur.value : allowed[0]);
  }

  /* ---------------- 事件綁定 ---------------- */
  function bindEvents() {
    if (micBtn) {
      micBtn.addEventListener("click", function () {
        // gated：即使被 FEATURES.voice 擋下也要記，才看得出病人「想用但用不到」的比例
        window.Tracker && window.Tracker.track("mic_click", {
          payload: { context: "home", gated: !FEATURES.voice }
        });
        if (!FEATURES.voice) return;      // gate：語音輸入即將推出
        if (!micAvailable()) return;
        toggleHomeRecording();
      });
    }
    if (speedSlider && speedVal) {
      speedSlider.addEventListener("input", function () {
        if (!FEATURES.tts) return;        // gate：語速僅影響語音播放
        speedVal.textContent = parseFloat(speedSlider.value).toFixed(2) + "×";
        applyPlaybackRate();
      });
    }
    if (player) player.addEventListener("loadedmetadata", applyPlaybackRate);
    if (replayBtn) {
      replayBtn.addEventListener("click", function () {
        if (!FEATURES.tts) return;        // gate：語音回覆即將推出
        if (player.src) {
          applyPlaybackRate();
          player.currentTime = 0;
          var p = player.play();
          if (p && typeof p.catch === "function") p.catch(function () {});
        }
      });
    }
    bindIntakeMic();
  }

  /* ---------------- 初始化 ---------------- */
  App.Voice.init = function () {
    applyFeatureGating();
    bindEvents();

    // 環境偵測（secure context / MediaRecorder 可用性）：
    // 目前語音輸入本來就刻意關閉，不必再用環境錯誤訊息去解釋一個
    // 「本來就還沒開放」的功能。等 FEATURES.voice 開啟後，才恢復
    // 原本的環境檢查與提示（邏輯完整保留於此，只是 gate 住）。
    if (FEATURES.voice) {
      if (!window.isSecureContext) {
        showEnvBanner("此頁面非安全連線，瀏覽器將禁止使用麥克風。請改用 https 或 localhost 開啟。");
      }
      if (!micAvailable()) {
        disableMic();
        if (!envBanner || !envBanner.classList.contains("show")) {
          showEnvBanner("此瀏覽器不支援錄音功能，或目前環境無法使用麥克風。請改用 https 或 localhost，並使用較新版本的 Chrome / Edge / Safari。");
        }
        if (hintEl) hintEl.textContent = "目前無法使用麥克風。";
      }
    }
  };
})();
