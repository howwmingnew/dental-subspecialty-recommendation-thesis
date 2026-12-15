/* 互動紀錄重播頁的「畫面重播」：用真的病人端畫面，照紀錄重演病人的每一步（使用者 2026-11-26）。
 *
 * 做法：iframe 開 /admin/replay-frame（真的 index.html＋真的 JS/CSS，網路被 replay-shim.js 接走）。
 *  - 病人的動作（前端事件：按鈕、打字、回上一題…）→ 假游標移過去，真的點那顆鈕、真的打字。
 *  - 伺服器的回答（後端事件：分科結果、下一題、病歷）→ 病人端發請求時，回當時錄到的內容。
 *  畫面是病人端自己畫的，不用另外仿一份；但這裡寫死了病人端的按鈕 id（#intakeNext、#sendBtn…，見 perform），
 *  病人端改了按鈕 id 要跟著改（tests_e2e/test_screen_replay.py 會抓到主流程）。
 * 限制：畫的是「現在版本」的病人端；跟當時版本對不上的步驟列在下方，不會假裝成功。
 *       語音只重演辨識出的文字（沒存錄音）。
 * 依賴：gateway 送 /admin/sessions 時，先內嵌 admin-shared.js（escapeHtml、median、eventPayload、fmtDuration）、
 *       樣式在 admin.css 的「畫面重播」段。⚠ 內嵌在 script 標籤裡：內容不可出現結束 script 標籤那串字。
 */
(function () {
  "use strict";

  const WAIT_CAP_MS = 1800;      // 壓縮等待：兩步之間最多等這麼久（1× 速）
  const TYPE_MS = 55;            // 打一個字（1× 速）
  const TYPE_MAX_MS = 2000;      // 一段字最多打這麼久，長的就打快一點
  const MOVE_MS = 420;           // 游標移過去（跟 admin.css .rp-cursor 的 transition 一樣長）
  const SYNC_TIMEOUT_MS = 3000;  // 等病人端畫好（例如下一題出來）最多等多久
  const SYNC_TIMEOUT_FAST_MS = 2000;  // 快轉時：回答是馬上交給病人端的，這麼久還沒畫出來就是對不上了（要比 deliver 的保底 1.5 秒長）
  const DEFAULT_VIEWPORT = { w: 390, h: 844 };
  const SPEEDS = [0.5, 1, 2, 4];
  const START_CAPTION = "按「播放」開始重演這位病人的操作。";

  const ABORT = new Error("重來了，這個動作作廢");   // 跳轉／從頭／換場次：舊的動作在下一個等待點收手
  const tsOf = (iso) => { const t = Date.parse(iso || ""); return isNaN(t) ? null : t; };
  const isClient = (e) => e.source === "client";
  const delay = (ms) => new Promise((r) => setTimeout(r, ms));
  const jsonRes = (body, status = 200) => () => new Response(JSON.stringify(body),
    { status, headers: { "Content-Type": "application/json" } });
  const ndjsonRes = (line) => () => new Response(JSON.stringify(line) + "\n",
    { status: 200, headers: { "Content-Type": "application/x-ndjson" } });

  function fmtClock(ms) {
    const t = Math.max(0, Math.round(ms / 1000)), m = Math.floor(t / 60), s = t % 60;
    return `${m}:${String(s).padStart(2, "0")}`;
  }

  // 病人端會等伺服器回答的 API：網址、哪些前端動作會發它、哪些後端事件是它的回答。
  // 攔請求、回錯誤、排順序都看這一張（病人端多一支要等回答的 API，就補一列）。
  const ENDPOINTS = [
    { kind: "next", match: (p) => p === "/intake/next",
      reqs: ["continue_intake", "answer_submit", "answer_changed", "go_back"], ress: ["question_served", "intake_completed"] },
    { kind: "triage", match: (p) => /triage_stream$/.test(p), reqs: ["text_submit"], ress: ["triage_result"] },
    { kind: "record", match: (p) => p === "/intake/record", reqs: ["record_confirm"], ress: ["record_generated", "record_rejected"] },
    { kind: "confirm", match: (p) => p === "/intake/confirm", reqs: [], ress: ["record_submitted"] },
  ];
  const kindOfPath = (path) => (ENDPOINTS.find((x) => x.match(path)) || {}).kind || null;
  function responseKind(ev) {   // 這筆後端事件是哪支 API 的回答（伺服器錯誤看當時是哪支出錯）
    if (ev.event_type === "server_error") return kindOfPath(eventPayload(ev).endpoint || "");
    return (ENDPOINTS.find((x) => x.ress.includes(ev.event_type)) || {}).kind || null;
  }
  const emptyByKind = (v) => Object.fromEntries(ENDPOINTS.map((x) => [x.kind, v()]));

  // ── 把事件排成「真的發生的順序」──
  // 前端事件每 3 秒一批送上來，server_ts 是「這一批收到的時間」，比病人真的按下去晚；
  // 照 server_ts 排會變成「下一題先出來、病人才按」。改用裝置時間 client_ts，
  // 再用「病人按了某題 ↔ 後端記下那題」的配對估出裝置時鐘差，換算回伺服器時間。
  function clockOffset(events) {
    const recorded = {}, used = {}, diffs = [];
    events.forEach((e) => {
      // 回上一題時後端也記一筆「清掉」（answer 是空的），那不是病人按的，不能拿來配對
      if (!isClient(e) && e.event_type === "answer_recorded" && e.question_id && eventPayload(e).answer) {
        (recorded[e.question_id] = recorded[e.question_id] || []).push(tsOf(e.server_ts));
      }
    });
    const client = events.filter((e) => isClient(e) && tsOf(e.client_ts) !== null && tsOf(e.server_ts) !== null);
    client.forEach((e) => {
      if ((e.event_type === "answer_submit" || e.event_type === "answer_changed") && recorded[e.question_id]) {
        const k = used[e.question_id] || 0;
        used[e.question_id] = k + 1;
        const s = recorded[e.question_id][k];
        if (s !== undefined && s !== null) diffs.push(s - tsOf(e.client_ts));
      }
    });
    if (diffs.length) return median(diffs);
    // 沒配對可用：同一批裡最晚按的那筆最接近送出時間，取最小差
    return client.length ? Math.min(...client.map((e) => tsOf(e.server_ts) - tsOf(e.client_ts))) : 0;
  }

  // 時鐘估得再準也有誤差（病人按很快、手機時鐘飄），所以再用因果關係校正：
  // 會發請求的動作（作答、回上一題、送出主訴…），一定在「上一個回答出來之後、自己的回答出來之前」。
  function enforceCausality(timed) {
    const fixed = new Map();   // 要挪的那幾筆 → 校正後的時間（不改原物件）
    ENDPOINTS.forEach((ep) => {
      const reqs = timed.filter((x) => isClient(x.ev) && ep.reqs.includes(x.ev.event_type));   // 病人按的順序
      const ress = timed.filter((x) => !isClient(x.ev) && responseKind(x.ev) === ep.kind).sort((a, b) => a.t - b.t);
      reqs.forEach((x, k) => {
        const lo = k > 0 && ress[k - 1] ? ress[k - 1].t : -Infinity;
        const hi = ress[k] ? ress[k].t : Infinity;
        let t = x.t;
        if (t <= lo) t = Math.min(lo + 1, (lo + hi) / 2);
        if (t >= hi) t = Math.max(hi - 1, (lo + hi) / 2);
        if (t !== x.t) fixed.set(x, t);
      });
    });
    return timed.map((x) => (fixed.has(x) ? { ...x, t: fixed.get(x) } : x));
  }

  // 確認頁按「回上一題修改」會連記兩筆：review_edit 跟 go_back（真正發請求的是 go_back）。
  // 校正只挪得動 go_back，review_edit 要跟著它，不然兩筆順序可能顛倒、重演時按不到。
  function keepReviewEditWithGoBack(timed) {
    const clientOrder = timed.filter((x) => isClient(x.ev));
    const moved = new Map();
    clientOrder.forEach((x, k) => {
      const next = clientOrder[k + 1];
      if (x.ev.event_type === "review_edit" && next && next.ev.event_type === "go_back" &&
          Math.abs(tsOf(next.ev.client_ts) - tsOf(x.ev.client_ts)) < 1500) moved.set(x, next.t - 0.5);
    });
    return timed.map((x) => (moved.has(x) ? { ...x, t: moved.get(x) } : x));
  }

  // 後端記的順序是「下一題 → 急症」（同一次請求），所以一題要不要亮急症提示，看它後面、下一個回答前有沒有急症紀錄
  function markUrgency(steps) {
    return steps.map((s, i) => {
      if (!["question_served", "intake_completed"].includes(s.ev.event_type)) return s;
      let urgent = false;
      for (let j = i + 1; j < steps.length; j++) {
        if (steps[j].ev.event_type === "urgency_detected") { urgent = true; break; }
        if (!isClient(steps[j].ev) && responseKind(steps[j].ev) === "next") break;
      }
      return { ...s, urgent };
    });
  }

  // 2026-11-26 以前存進去的重送重複（前端送到一半被頁面重新載入中斷、當失敗又重送；伺服器現在會擋，
  // 見 tracking/store.py insert_client_batch）。重演時第二筆會去按已經不在畫面上的鈕，所以略過。
  // 認「同一筆」的鍵跟伺服器一樣：(client_ts, seq, event_type)。
  function dropResentDuplicates(events) {
    const seen = new Set();
    return events.filter((e) => {
      if (!isClient(e) || !e.client_ts) return true;
      const key = [e.client_ts, e.seq, e.event_type].join("|");
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    });
  }

  function buildSteps(allEvents) {
    const events = dropResentDuplicates(allEvents);
    const off = clockOffset(events);
    const clocked = events.map((e, i) => {
      const c = isClient(e) ? tsOf(e.client_ts) : null;
      const t = c !== null ? c + off : tsOf(e.server_ts);
      return { ev: e, i, t: t === null ? 0 : t };
    });
    const timed = keepReviewEditWithGoBack(enforceCausality(clocked)).sort((a, b) => a.t - b.t || a.i - b.i);
    const t0 = timed.length ? timed[0].t : 0;
    return markUrgency(timed.map((x) => ({ ev: x.ev, t: x.t - t0 })));
  }

  function viewportOf(events) {
    const e = events.find((x) => isClient(x) && x.viewport_w > 200 && x.viewport_h > 300);
    if (!e) return DEFAULT_VIEWPORT;
    return { w: Math.min(e.viewport_w, 1600), h: Math.min(e.viewport_h, 1400) };
  }

  function featuresOf(events) {
    const e = events.find((x) => x.event_type === "page_load" && eventPayload(x).features);
    return e ? eventPayload(e).features : {};
  }

  // 舊資料的作答事件只有答案字串：「選項A、選項B(補充)」拆回按了哪些鈕＋打了什麼（前端 composeAnswer 的反向）；
  // 拆不出來就是打字的答案。2026-11-26 起前端直接記 selected／text，不用拆。
  function parseAnswer(text, labels) {
    const set = new Set(labels);
    const allOptions = (parts) => parts.length > 0 && parts.every((p) => set.has(p));
    if (allOptions(text.split("、"))) return { opts: text.split("、"), extra: "" };
    if (text.endsWith(")")) {
      for (let i = text.indexOf("("); i > 0; i = text.indexOf("(", i + 1)) {
        const head = text.slice(0, i).split("、");
        if (allOptions(head)) return { opts: head, extra: text.slice(i + 1, -1) };
      }
    }
    return null;
  }

  const CURSOR_SVG = '<svg viewBox="0 0 24 24"><path d="M4 2l15 9-6.5 1.5L9 19z" fill="#1f2d2b" stroke="#fff" stroke-width="1.5" stroke-linejoin="round"/></svg>';

  class Player {
    constructor(host, opts) {
      this.host = host;
      this.opts = opts;
      this.describe = opts.describe || ((ev) => ({ who: "", title: ev.event_type, text: "" }));
      const events = opts.events || [];
      this.steps = buildSteps(events);
      this.firstLoadIdx = this.steps.findIndex((s) => s.ev.event_type === "page_load");
      this.totalMs = this.steps.length ? this.steps[this.steps.length - 1].t : 0;
      this.viewport = viewportOf(events);
      this.features = featuresOf(events);
      this.speed = 1;
      this.compress = true;
      this.playing = false;
      this.idx = 0;            // 下一步要做第幾步
      this.token = 0;          // 每次跳轉／從頭 +1，舊的動作在下一個等待點收手（丟 ABORT）
      this.opToken = 0;        // 正在做的這件事是哪一輪的
      this.chain = Promise.resolve();   // 播放、走一步、跳轉排隊輪流做，永遠只有一件在動
      this.dirty = false;      // 有一步做到一半被打斷：畫面跟 idx 對不上，下次跳轉要從頭
      this.notes = [];
      this.instant = false;    // 快轉中：不等、不動畫
      this.resetBridgeState();
      this.render();
      this.bridge = {
        fetch: (url, init) => this.handleFetch(url, init),
        features: () => this.features,
      };
      window.__replayBridge = this.bridge;
      this.loadFrame();
    }

    resetBridgeState() {
      this.pending = emptyByKind(() => []);   // 病人端在等的請求
      this.queued = emptyByKind(() => []);    // 錄到、還沒人來拿的回答
      this.nextRequests = 0;                  // 病人端要過幾次「下一題」（判斷按了鈕有沒有送出）
      this.lastNextAnswers = {};              // 最近一次「下一題」送出的答案（跟紀錄比對）
      this.lastAction = "";
      this.inflight = new Set();              // 已交給病人端、它還沒處理完的回答
    }

    // ── 版面 ──
    // iframe 的 sandbox：擋列印／confirm 對話框、彈新視窗、換掉整頁。allow-same-origin 是為了讓這邊能操作裡面
    // （瀏覽器會提醒「可逃出沙盒」：裡面跑的是自家病人端程式，網路另有 CSP connect-src 'none' 擋）。
    render() {
      this.host.innerHTML = `
        <div class="rp">
          <div class="rp-bar">
            <button type="button" class="rp-play">▶ 播放</button>
            <button type="button" class="ghost rp-restart" title="從頭開始">⏮ 從頭</button>
            <button type="button" class="ghost rp-step" title="只走一步">下一步 ⏭</button>
            <div class="seg rp-speed" role="group" aria-label="速度">
              ${SPEEDS.map((s) => `<button type="button" data-speed="${s}" class="${s === 1 ? "on" : ""}">${s}×</button>`).join("")}
            </div>
            <label class="chk" title="兩步之間超過 ${WAIT_CAP_MS / 1000} 秒的等待縮短，旁邊會寫實際等了多久"><input type="checkbox" class="rp-compress" checked> 壓縮等待</label>
            <button type="button" class="ghost rp-full-btn" title="病人用大螢幕時字很小，放大看（Esc 縮回）">⤢ 放大</button>
            <span class="rp-time"></span>
          </div>
          <input type="range" class="rp-seek" min="0" max="${this.steps.length}" value="0" aria-label="跳到第幾步">
          <div class="rp-caption">${START_CAPTION}</div>
          <div class="rp-stage">
            <div class="rp-device" style="width:${this.viewport.w}px;height:${this.viewport.h}px">
              <iframe sandbox="allow-scripts allow-same-origin" title="病人端畫面重播"></iframe>
              <div class="rp-cursor">${CURSOR_SVG}</div>
              <div class="rp-overlay" hidden></div>
            </div>
            <span class="rp-device-label">病人的螢幕 ${this.viewport.w}×${this.viewport.h}</span>
          </div>
          <div class="rp-notes"></div>
        </div>`;
      const $ = (s) => this.host.querySelector(s);
      this.el = {
        root: $(".rp"), play: $(".rp-play"), seek: $(".rp-seek"), caption: $(".rp-caption"), time: $(".rp-time"),
        stage: $(".rp-stage"), device: $(".rp-device"), iframe: $(".rp-device iframe"),
        cursor: $(".rp-cursor"), overlay: $(".rp-overlay"), notes: $(".rp-notes"), full: $(".rp-full-btn"),
      };
      this.el.play.addEventListener("click", () => (this.playing ? this.pause() : this.play()));
      $(".rp-restart").addEventListener("click", () => this.seek(0, false));
      $(".rp-step").addEventListener("click", () => this.stepOnce());
      this.host.querySelectorAll(".rp-speed [data-speed]").forEach((b) => b.addEventListener("click", () => {
        this.speed = Number(b.getAttribute("data-speed"));
        this.host.querySelectorAll(".rp-speed [data-speed]").forEach((x) => x.classList.toggle("on", x === b));
      }));
      $(".rp-compress").addEventListener("change", (e) => { this.compress = e.target.checked; });
      this.el.full.addEventListener("click", () => this.toggleFull());
      this.onKey = (e) => { if (e.key === "Escape") this.toggleFull(false); };
      document.addEventListener("keydown", this.onKey);
      this.el.seek.addEventListener("change", () => this.seek(Number(this.el.seek.value), this.playing));
      this.ro = new ResizeObserver(() => this.fit());
      this.ro.observe(this.el.stage);
      this.updateUI();
    }

    toggleFull(on) {
      const full = on === undefined ? !this.el.root.classList.contains("rp-full") : on;
      this.el.root.classList.toggle("rp-full", full);
      this.el.full.textContent = full ? "⤡ 縮回" : "⤢ 放大";
    }

    fit() {
      const r = this.el.stage.getBoundingClientRect();
      const pad = 12;
      const s = Math.min((r.width - pad * 2) / this.viewport.w, (r.height - pad * 2) / this.viewport.h, 1);
      const left = Math.max(pad, (r.width - this.viewport.w * s) / 2);
      this.el.device.style.transform = `translate(${left}px, ${pad}px) scale(${s})`;
      this.el.device.style.setProperty("--inv", String(1 / s));
    }

    updateUI() {
      const cur = this.steps[this.idx - 1];
      this.el.time.textContent = `${fmtClock(cur ? cur.t : 0)} / ${fmtClock(this.totalMs)}　第 ${this.idx} / ${this.steps.length} 步`;
      this.el.seek.value = String(this.idx);
      this.el.play.textContent = this.playing ? "⏸ 暫停" : (this.idx >= this.steps.length ? "↻ 再播一次" : "▶ 播放");
    }

    caption(html, cls) {
      this.el.caption.className = "rp-caption" + (cls ? " " + cls : "");
      this.el.caption.innerHTML = html;
    }

    // 對不上的步驟列在播放器下方；連續好幾步同一個原因（例如病人連按 7 次）合成一行
    note(n, step, msg) {
      const title = this.describe(step.ev).title;
      const last = this.notes[this.notes.length - 1];
      if (last && last.to === n - 1 && last.title === title && last.msg === msg) last.to = n;
      else this.notes.push({ from: n, to: n, title, msg });
      const steps = this.notes.reduce((a, x) => a + x.to - x.from + 1, 0);
      this.el.notes.innerHTML = `<details open><summary>有 ${steps} 步重演不出來（病人端可能改版過，或當時的紀錄不完整）</summary>` +
        this.notes.map((x) => `<div>第 ${x.from}${x.to > x.from ? `–${x.to}` : ""} 步（${escapeHtml(x.title)}）：${escapeHtml(x.msg)}` +
          `${x.to > x.from ? `（連續 ${x.to - x.from + 1} 次）` : ""}</div>`).join("") + "</details>";
    }

    // ── iframe（真的病人端）──
    loadFrame() {
      this.resetBridgeState();
      this.dirty = false;
      if (this.frameWaiter) this.frameWaiter();   // 上一次載入還有人在等：放行（它會在 check() 發現作廢），不然排隊會卡死
      this.ready = new Promise((resolve) => {
        const f = this.el.iframe;
        this.frameWaiter = resolve;
        f.onload = () => { this.frameWaiter = null; this.fit(); resolve(); };
        f.src = this.opts.frameUrl;
      });
      return this.ready;
    }

    // 排隊做一件事（播放、走一步、跳轉）。排隊時就已經重來過的，不做
    run(fn) {
      const my = this.token;
      const job = this.chain.then(async () => {
        if (my !== this.token) return;
        this.opToken = my;
        try { await fn(); } catch (e) { if (e !== ABORT) throw e; }
      });
      this.chain = job.catch((e) => console.error("畫面重播：", e));
      return job;
    }
    check() { if (this.opToken !== this.token) throw ABORT; }
    async sleep(ms) { await delay(ms); this.check(); }
    get win() { return this.el.iframe.contentWindow; }
    get doc() { return this.el.iframe.contentDocument; }
    ctx() { try { return this.win.APP_CONTEXT || {}; } catch (e) { return {}; } }
    find(target) { return typeof target === "string" ? this.doc.querySelector(target) : target; }
    visible(el) { return !!(el && el.getClientRects().length); }

    async waitFor(cond, what) {
      const end = Date.now() + (this.instant ? SYNC_TIMEOUT_FAST_MS : SYNC_TIMEOUT_MS);
      for (;;) {
        this.check();
        try { if (cond()) return; } catch (e) { /* 畫面還沒好 */ }
        if (Date.now() >= end) throw new Error(what);
        await delay(15);
      }
    }

    // ── 伺服器回答：病人端發的請求先排隊，等走到錄到的那一步再回 ──
    handleFetch(url, init) {
      const path = String(url).replace(/^https?:\/\/[^/]+/, "").split("?")[0];
      const kind = kindOfPath(path);
      if (!kind) {
        // 埋點、回饋、研究編號…：假裝成功，什麼都不寫
        const ok = /^\/(api\/track|api\/feedback|intake\/study_id)/.test(path);
        return Promise.resolve(jsonRes(ok ? { ok: true } : { detail: "重播不支援" }, ok ? 200 : 404)());
      }
      if (kind === "next") {
        this.nextRequests++;
        try { this.lastNextAnswers = JSON.parse((init && init.body) || "{}").answers || {}; } catch (e) { this.lastNextAnswers = {}; }
      }
      if (this.queued[kind].length) return Promise.resolve(this.deliver(kind, this.queued[kind].shift()));
      return new Promise((resolve) => this.pending[kind].push(resolve));
    }

    respond(kind, make) {   // 回傳 true＝病人端正在等，馬上交給它
      if (this.pending[kind].length) { this.pending[kind].shift()(this.deliver(kind, make)); return true; }
      this.queued[kind].push(make);
      return false;
    }

    // 病人端拿到回答後還要讀內容、畫畫面；畫完之前它會忽略按鈕（例如連按兩次「回上一題」，
    // 第二下就被吃掉）。所以記下「交出去、還沒處理完」的回答，下一個動作等它處理完。
    // 分科是串流（不走 json／text），不記：分科那一步自己等畫面換頁。
    deliver(kind, make) {
      const res = make();
      if (kind === "triage" || !res.ok) return res;   // 錯誤回應病人端多半不讀內容，記了只會白等保底
      // 用 Set 不用計數：重新載入畫面會換一個新的 Set，舊回答晚到的「處理完」不會把新的扣成負數
      const set = this.inflight, token = {};
      set.add(token);
      const done = () => setTimeout(() => set.delete(token), 0);   // 讀完內容後的 .then（畫畫面）也跑完
      ["json", "text"].forEach((m) => {
        const orig = res[m].bind(res);
        res[m] = () => { const pr = orig(); pr.then(done, done); return pr; };
      });
      setTimeout(done, 1500);   // 病人端沒讀內容（例如錯誤直接丟掉）：最晚 1.5 秒當作處理完
      return res;
    }

    // ── 游標與動作 ──
    async pointAt(target, { ripple = true } = {}) {
      await this.waitFor(() => !this.inflight.size, "病人端還在處理上一個回答");
      const el = this.find(target);
      if (!el) throw new Error("畫面上找不到要按的東西");
      if (!this.visible(el)) throw new Error("要按的東西沒顯示在畫面上");
      el.scrollIntoView({ block: "center", inline: "nearest" });
      const r = el.getBoundingClientRect();
      const x = r.left + Math.min(r.width / 2, 40), y = r.top + r.height / 2;
      this.el.cursor.classList.toggle("instant", this.instant);
      this.el.cursor.style.left = x + "px";
      this.el.cursor.style.top = y + "px";
      if (this.instant) return el;
      await this.sleep(MOVE_MS / Math.min(this.speed, 2));
      if (ripple) {
        const rp = document.createElement("div");
        rp.className = "rp-ripple";   // 大小跟著 --inv（admin.css）
        rp.style.left = x + "px";
        rp.style.top = y + "px";
        this.el.device.appendChild(rp);
        setTimeout(() => rp.remove(), 600);
      }
      return el;
    }

    async click(target) {
      const el = await this.pointAt(target);
      if (el.disabled) throw new Error(`「${el.textContent.trim()}」是灰的，按不下去`);
      el.click();
    }

    async typeInto(target, text) {
      const el = await this.pointAt(target, { ripple: false });
      el.focus();
      const fire = () => el.dispatchEvent(new this.win.Event("input", { bubbles: true }));
      if (el.value === text) return;
      let start = el.value;
      if (!text.startsWith(start)) { el.value = ""; fire(); start = ""; }
      const rest = text.slice(start.length);
      if (this.instant) { el.value = text; fire(); return; }
      const per = Math.min(TYPE_MS, TYPE_MAX_MS / Math.max(rest.length, 1)) / this.speed;
      for (const ch of rest) {
        el.value += ch;
        fire();
        await this.sleep(per);   // 中途按了從頭／換場次：這裡就收手，不會再往舊畫面打字
      }
    }

    async revealIntakeText() {
      const box = this.find("#intakeText");
      if (this.visible(box)) return;
      const typeBtn = this.find("#intakeTypeLink");
      if (this.visible(typeBtn)) await this.click(typeBtn);
      else if (this.win.App && this.win.App.revealIntakeText) this.win.App.revealIntakeText();   // 語音作答會打開打字框
    }

    // 病人回答一題：按當時按的鈕、打當時打的字。新資料直接記了 selected／text；舊資料從答案字串拆
    async answer(qid, text, parts) {
      await this.waitFor(() => this.ctx().questionId === qid && this.visible(this.find("#intakeQ")),
        `等不到「${qid}」這題出現`);
      const buttons = [...this.doc.querySelectorAll("#intakeChoices button:not(.intake-type-btn)")];
      const pressed = parts
        ? (parts.selected.length ? { opts: parts.selected, extra: parts.text || "" } : null)
        : parseAnswer(text, buttons.map((b) => b.textContent));
      const before = this.nextRequests;
      const submitted = () => this.nextRequests > before;
      if (pressed) {
        // 回上一題時病人端會還原上次亮的鈕、打過的字；這次沒按的要先關掉／清掉，不然送出去的不是病人的答案
        if (this.visible(this.find("#intakeMultiBadge"))) {
          for (const b of buttons) {
            if (b.classList.contains("is-selected") && !pressed.opts.includes(b.textContent)) await this.click(b);
          }
        }
        const box = this.find("#intakeText");
        if (pressed.extra) {   // 補充字要先打：互斥鈕（以上皆無…）一按就連字一起送出
          await this.revealIntakeText();
          await this.typeInto("#intakeText", pressed.extra);
        } else if (this.visible(box) && box.value) {
          await this.typeInto(box, "");
        }
        for (const opt of pressed.opts) {
          const b = buttons.find((x) => x.textContent === opt);
          if (!b) throw new Error(`這題沒有「${opt}」這顆鈕`);
          if (b.classList.contains("is-selected")) continue;
          await this.click(b);
          if (submitted()) break;   // 單選、有／沒有、互斥項：一按就送出了
        }
      } else {
        await this.revealIntakeText();   // 打字（或語音）回答
        await this.typeInto("#intakeText", parts ? (parts.text || text) : text);
      }
      if (!submitted()) await this.click("#intakeNext");
      if (!submitted()) throw new Error("按了「下一題」但沒有送出");
      const sent = this.lastNextAnswers[qid];
      if (sent !== undefined && sent !== text) throw new Error(`重演送出的是「${sent}」，紀錄是「${text}」`);
    }

    // ── 每一步要做什麼 ──
    // 後端事件：把當時的回答交給病人端（或排隊等它來要）
    async respondFor(step, p, stage) {
      const e = step.ev;
      switch (e.event_type) {
        case "triage_result": {
          const delivered = this.respond("triage", ndjsonRes({ stage: "done", transcript: p.source_text || "",
            label: p.label || "", label2: p.label2 || "", reply: p.reply || "", is_other: !!p.is_other }));
          // 語音送出的主訴沒有「送出文字」那一步：病人端還沒發請求，就替他按送出
          if (!delivered && stage === "home") {
            await this.typeInto("#textInput", p.source_text || "");
            await this.click("#sendBtn");
          }
          await this.waitFor(() => !this.queued.triage.length, "分科結果送不進畫面");
          return this.waitFor(() => this.ctx().flowStage !== "home", "分科結果沒有畫出來");
        }
        case "server_error": {   // 當時伺服器回了錯誤：病人端正在等這個 API 的話，照樣回錯誤（不然它會一直轉圈圈）
          const kind = responseKind(e);
          if (!kind || !this.pending[kind].length) return;
          const msg = p.error || e.label || "伺服器錯誤";
          this.respond(kind, kind === "triage" ? ndjsonRes({ stage: "error", msg }) : jsonRes({ detail: msg }, 500));
          if (kind === "triage") await this.waitFor(() => !this.find("#sendBtn").disabled, "分科錯誤沒有畫出來");
          return;
        }
        case "question_served":
          return this.respond("next", jsonRes({ question: p.question, progress: p.progress || {}, urgency: { urgent: !!step.urgent } }));
        case "intake_completed":
          return this.respond("next", jsonRes({ question: null, progress: {}, urgency: { urgent: !!step.urgent } }));
        case "record_generated": {
          const html = this.opts.recordHtml || "<p style='padding:24px'>（這份病歷沒有存下來，重播只能顯示這行字）</p>";
          // 當時沒存進醫師端（saved=false，11/29 起才有這欄）：不給 rev，病人端會顯示「沒有存到醫師那邊」
          const headers = { "Content-Type": "text/html; charset=utf-8", "X-Record-Serial": (p.data && p.data.serial) || "" };
          if (p.saved !== false) headers["X-Record-Rev"] = "replay";
          return this.respond("record", () => new Response(html, { status: 200, headers }));
        }
        case "record_rejected":
          return this.respond("record", jsonRes({ detail: "問診還沒答完" }, 400));
        case "record_submitted":   // 病人端拿到病歷就自動送確認（GitHub #6），這裡回當時的結果
          this.respond("confirm", jsonRes({ ok: true, serial: e.label || "", already: !!p.already }));
          return;
        case "asr_result":
          if (stage === "intake") {
            await this.revealIntakeText();
            return this.typeInto("#intakeText", p.text || "");
          }
          return this.typeInto("#textInput", p.text || "");
        default:
          return;   // 其他（AI 請求、記錄作答…）只顯示說明
      }
    }

    // 前端事件：病人按了什麼、打了什麼
    async act(e, p, stage) {
      const parts = Array.isArray(p.selected) ? { selected: p.selected, text: p.text || "" } : null;
      // 病人端拿到病歷就自動送確認（#6）；紀錄裡沒有「已確認」（確認失敗、或 11/29 前沒按確認）
      // 病人卻接著按了別的：當成確認失敗回給它，不然畫面會一直轉圈圈
      if (this.pending.confirm.length && ["print_click", "finish_click", "restart_click"].includes(e.event_type)) {
        this.respond("confirm", jsonRes({ detail: "（紀錄裡沒有確認送出成功）" }, 500));
      }
      switch (e.event_type) {
        case "page_load":
          if (this.idx > this.firstLoadIdx) {   // 病人重新整理了頁面：畫面回到首頁
            await this.loadFrame();
            this.check();
          }
          return;
        case "chip_click":
          return this.click(`#chipsRow [data-chip="${CSS.escape(p.text || "")}"]`);
        case "text_submit":
          await this.typeInto("#textInput", p.text || "");
          return this.click("#sendBtn");
        case "mic_click":
          return this.pointAt(stage === "intake" ? "#intakeMic" : "#micBtn");
        case "continue_intake": {
          const b = this.find("#continueBtn");
          return this.visible(b) ? this.click(b) : undefined;   // 研究盲測是自動進問診，沒有按鈕
        }
        case "answer_submit":
          return this.answer(e.question_id || p.question_id, String(p.answer ?? ""), parts);
        case "answer_changed":
          return this.answer(e.question_id || p.question_id, String(p.current ?? ""), parts);
        case "review_edit":
          return this.click("#intakeReviewBackBtn");
        case "go_back":
          if (this.lastAction === "review_edit") return;   // 確認頁的「回上一題修改」已經做過這件事
          return this.click("#intakeBack");
        case "record_confirm":
          return this.click("#intakeReviewConfirmBtn");
        case "print_click":
          return this.click("#printBtn");   // 沙盒擋掉真的列印對話框
        case "back_to_triage":   // 11/29 前的紀錄才有：現在的畫面沒有這顆鈕（#6），會列在對不上的步驟
          return this.click("#backToResultBtn");
        case "pause":
          return this.click("#pauseBtn");
        case "resume":
          return this.click("#resumeBtn");
        case "finish_click": {
          const done = this.find("#submitDoneBtn");
          return this.click(this.visible(done) ? done : "#leaveBtn");
        }
        case "restart_click": {
          const b = this.find("#restartBtn");
          await this.pointAt(this.visible(b) ? b : "#intakeHomeBtn2");   // 只指不按：按下去會重新載入，換下一位病人
          return;
        }
        case "page_hide":   // 蓋一層說明，下一步自動拿掉
          this.el.overlay.textContent = p.reason === "pagehide" ? "病人關掉或離開了這個網頁" : "病人切到別的畫面（手機跳出、換分頁…）";
          this.el.overlay.hidden = false;
          return;
        default:
          return;   // 其他（畫面切換、急症提示…）病人端自己會畫
      }
    }

    // 兩步之間等多久；超過上限就縮短，並寫出實際等了多久
    async waitGap(gapMs) {
      if (gapMs <= 0) return;
      const wait = (this.compress ? Math.min(gapMs, WAIT_CAP_MS) : gapMs) / this.speed;
      if (this.compress && gapMs > WAIT_CAP_MS * 1.5) {
        this.caption(`⏳ 這裡病人停了 ${escapeHtml(fmtDuration(gapMs))}（壓縮成 ${(wait / 1000).toFixed(1)} 秒）`, "wait");
      }
      const end = Date.now() + wait;
      while (Date.now() < end && this.playing) await this.sleep(Math.min(100, end - Date.now()));
    }

    describeHtml(ev) {
      const d = this.describe(ev);
      const who = d.who && !d.title.startsWith(d.who) ? `<span class="who">${escapeHtml(d.who)}</span>` : "";   // 「系統送出問題」不用再寫一次「系統」
      return `${who}${escapeHtml(d.title)}${d.text ? "：" + escapeHtml(d.text) : ""}`;
    }

    async doStep() {
      const step = this.steps[this.idx];
      const e = step.ev, p = eventPayload(e);
      if (e.event_type !== "page_hide") this.el.overlay.hidden = true;
      if (!this.instant) this.caption(this.describeHtml(e), "");
      try {
        // 先等病人端把上一個回答畫完：有些步驟要看畫面決定按哪顆（完成頁的「完成」還是掛號結果頁的「離開」）
        await this.waitFor(() => !this.inflight.size, "病人端還在處理上一個回答");
        const stage = this.ctx().flowStage;
        await (isClient(e) ? this.act(e, p, stage) : this.respondFor(step, p, stage));
      } catch (err) {
        if (err === ABORT) { this.dirty = true; throw err; }   // 做到一半被打斷：畫面跟 idx 對不上了
        this.note(this.idx + 1, step, err.message || String(err));
        if (!this.instant) this.caption(this.describeHtml(e) + "　⚠ " + escapeHtml(err.message || ""), "bad");
      }
      if (isClient(e)) this.lastAction = e.event_type;
      this.idx++;
    }

    async runLoop() {
      await this.ready;
      this.check();
      while (this.playing && this.idx < this.steps.length) {
        const prev = this.idx ? this.steps[this.idx - 1].t : this.steps[0].t;
        await this.waitGap(this.steps[this.idx].t - prev);
        if (!this.playing) break;
        await this.doStep();
        this.updateUI();
      }
      if (this.idx >= this.steps.length) {
        this.playing = false;
        this.caption("播完了。" + (this.notes.length ? "有些步驟重演不出來，見下方。" : ""), this.notes.length ? "bad" : "");
      }
      this.updateUI();
    }

    play() {
      if (!this.steps.length || this.playing) return;
      if (this.idx >= this.steps.length) { this.seek(0, true); return; }
      this.playing = true;
      this.updateUI();
      this.run(() => this.runLoop());   // 前一件（例如快轉）做完才開始
    }

    pause() {
      this.playing = false;
      this.updateUI();
    }

    stepOnce() {
      if (this.playing) return;
      this.run(async () => {
        await this.ready;
        this.check();
        if (this.idx < this.steps.length) await this.doStep();
        this.updateUI();
      });
    }

    // 跳到第 n 步。往後跳：從目前位置接著快轉；往前跳（或上一步做到一半被打斷）：從頭快轉
    // （病人端的狀態只能一步一步走出來，不能直接跳）
    seek(n, autoplay) {
      this.token++;   // 正在做的那件在下一個等待點收手
      this.playing = false;
      this.caption(n ? "快轉中…" : START_CAPTION);
      this.updateUI();
      return this.run(async () => {
        if (n < this.idx || this.dirty) {
          this.idx = 0;
          this.notes = [];
          this.el.notes.innerHTML = "";
          this.el.overlay.hidden = true;
          this.loadFrame();
        }
        await this.ready;
        this.check();
        this.instant = true;
        try {
          while (this.idx < n && this.idx < this.steps.length) await this.doStep();
        } finally {
          this.instant = false;
        }
        if (n) this.caption(this.idx ? this.describeHtml(this.steps[this.idx - 1].ev) : "");
        this.updateUI();
        if (autoplay) {
          this.playing = true;
          this.updateUI();
          await this.runLoop();
        }
      });
    }

    destroy() {
      this.token++;
      this.playing = false;
      if (this.frameWaiter) this.frameWaiter();
      if (this.ro) this.ro.disconnect();
      document.removeEventListener("keydown", this.onKey);
      if (window.__replayBridge === this.bridge) window.__replayBridge = null;
      this.el.iframe.src = "about:blank";
    }
  }

  window.ReplayPlayer = {
    mount: (host, opts) => new Player(host, opts),
    _test: { buildSteps, parseAnswer },
  };
})();
