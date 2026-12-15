/**
 * feedback-widget.js
 * ------------------------------------------------------------------
 * 自包含的使用者回饋浮動元件（單檔、零相依、無外部 CDN）。
 *
 * 用法：主頁面以 <script src="/static/js/feedback-widget.js"></script> 引入，
 * 元件會在 DOMContentLoaded（或載入時 document 已完成解析）後自動掛載到
 * document.body，右下角出現一顆「💬 意見」浮動按鈕。
 *
 * 讀取畫面情境：防禦式讀取 window.APP_CONTEXT（可能不存在或欄位缺失）。
 * 送出回饋：POST /api/feedback，契約見專案整合文件。
 *
 * 對外暴露：window.FeedbackWidget = { open, close }
 * ------------------------------------------------------------------
 */
(function () {
  "use strict";

  // 避免同一頁重複載入本檔時重複掛載
  if (window.__fbwLoaded) return;
  window.__fbwLoaded = true;

  // ==================================================================
  // 狀態
  // ==================================================================
  var mounted = false;
  var widgetRoot = null;
  var isOpen = false;
  var isSubmitting = false;
  var selectedRating = null; // 1~5 或 null
  var lastFocusedEl = null;  // 開面板前的焦點，關閉後歸還
  var successTimer = null;

  // 截圖狀態（開面板時非同步拍一張，送出時附在 payload；細節見 captureScreenshot()）
  var screenshotDataUrl = null;    // 拍好的 data URL，或 null（未拍/失敗/逾時/過大）
  var screenshotSeq = 0;           // 拍攝批次序號：面板重開會重拍，舊批次結果不得覆寫新批次
  var screenshotLibPromise = null; // 函式庫載入 promise（<script> 只注入一次，載入後重用）
  var screenshotDisabled = false;  // 函式庫載不到 → 靜默停用截圖，其餘功能照常

  // 本次開面板是否已成功送出過：用來分辨「送出後自動關閉」跟「真的中途放棄」，
  // 兩者都會走到 closePanel()，但只有後者才算 feedback_dismiss。見 openPanel/closePanel。
  var panelSubmittedThisOpen = false;

  // DOM 參照（buildDom() 後填入）
  var els = {};

  // ==================================================================
  // 工具：sessionId（防禦式；APP_CONTEXT 沒有就自行產生並存 sessionStorage）
  // ==================================================================
  function genUUID() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      try { return window.crypto.randomUUID(); } catch (e) { /* fallthrough */ }
    }
    // 退回：簡易 RFC4122 v4 產生器（極舊瀏覽器 fallback）
    return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, function (c) {
      var r = (Math.random() * 16) | 0;
      var v = c === "x" ? r : (r & 0x3) | 0x8;
      return v.toString(16);
    });
  }

  function getSessionId() {
    try {
      var ctxId = window.APP_CONTEXT && window.APP_CONTEXT.sessionId;
      if (ctxId) return ctxId;
      var stored = window.sessionStorage.getItem("triage_session_id");
      if (stored) return stored;
      var fresh = genUUID();
      window.sessionStorage.setItem("triage_session_id", fresh);
      return fresh;
    } catch (e) {
      // sessionStorage 不可用（例如隱私模式限制）時仍要能運作
      return genUUID();
    }
  }

  // ==================================================================
  // 工具：畫面情境（防禦式讀取 window.APP_CONTEXT）
  // ==================================================================
  function getContext() {
    var ctx = (window.APP_CONTEXT && typeof window.APP_CONTEXT === "object")
      ? window.APP_CONTEXT
      : {};
    return {
      flowStage: ctx.flowStage || "unknown",
      screenTitle: ctx.screenTitle || document.title || "",
      questionId: ctx.questionId != null ? ctx.questionId : null,
      progress: ctx.progress || null,
      stageHistory: Object.prototype.toString.call(ctx.stageHistory) === "[object Array]"
        ? ctx.stageHistory
        : []
    };
  }

  // ==================================================================
  // 工具：screen_text 快照
  // 以「區塊」為單位重建病人當時看到的畫面文字（而非把整頁壓成一坨字串）：
  //   - 排除本元件自己的 DOM、script/style/noscript、不可見元素、
  //     帶 data-fbw-ignore 的子樹（主頁面用來標記每頁固定不變的雜訊）
  //   - display 為 block/flex/grid/list-item/table-row 的元素視為換行邊界
  //   - h1–h4（含 role="heading"）另起一行並以【標題文字】標示
  //   - 可見的 textarea / 文字類 input 有值時輸出「輸入框內容：<值>」
  //     （這是 TreeWalker 抓不到、但常是病人主訴的關鍵資訊）；
  //     select 輸出選中的 option 文字
  //   - 每行 trim、去空行，最終以 \n 連接、截斷至 2000 字
  // ==================================================================
  function isElementVisible(el) {
    if (!el || el.nodeType !== 1) return false;
    var cur = el;
    while (cur && cur.nodeType === 1 && cur !== document.documentElement) {
      var cs = window.getComputedStyle(cur);
      if (!cs) break;
      if (cs.display === "none" || cs.visibility === "hidden") return false;
      cur = cur.parentElement;
    }
    var rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) return false;
    return true;
  }

  // 視為換行邊界的 computed display 值（純粹靠樣式計算，不綁定任何 app 專屬 class）
  var FBW_BLOCK_DISPLAYS = { block: 1, flex: 1, grid: 1, "list-item": 1, "table-row": 1 };
  // 標題標籤：h1–h4 為明確規格；role="heading" 是標準 ARIA 語意，同樣視為標題但不涉及任何 app 專屬命名
  var FBW_HEADING_TAGS = { h1: 1, h2: 1, h3: 1, h4: 1 };
  // 視為「文字類」的 input type（value 才有轉述意義；password 基於隱私考量不擷取）
  var FBW_TEXT_INPUT_TYPES = { text: 1, search: 1, tel: 1, email: 1, url: 1, number: 1 };

  function fbwIsSkippable(el) {
    if (widgetRoot && widgetRoot.contains(el)) return true;
    if (el.hasAttribute && el.hasAttribute("data-fbw-ignore")) return true;
    var tag = el.tagName ? el.tagName.toLowerCase() : "";
    if (tag === "script" || tag === "style" || tag === "noscript") return true;
    return false;
  }

  // 純粹收集一個節點底下所有可見文字（供標題整併成單行使用），套用同一套跳過規則
  function fbwCollectVisibleText(root) {
    var out = [];
    (function rec(node) {
      if (node.nodeType === 3) {
        var t = node.nodeValue;
        if (t && t.trim()) out.push(t.trim());
        return;
      }
      if (node.nodeType !== 1) return;
      if (fbwIsSkippable(node)) return;
      if (!isElementVisible(node)) return;
      var kids = node.childNodes;
      for (var i = 0; i < kids.length; i++) rec(kids[i]);
    })(root);
    return out.join(" ").replace(/\s+/g, " ").trim();
  }

  // 表單值：textarea / 文字類 input 的 value，或 select 選中 option 的文字（DOM 文字節點抓不到這些）
  function fbwGetFormValueLine(el, tag) {
    if (tag === "textarea") {
      var tv = (el.value || "").trim();
      return tv ? "輸入框內容：" + tv : null;
    }
    if (tag === "input") {
      var type = (el.getAttribute("type") || "text").toLowerCase();
      if (!FBW_TEXT_INPUT_TYPES[type]) return null;
      var iv = (el.value || "").trim();
      return iv ? "輸入框內容：" + iv : null;
    }
    if (tag === "select") {
      var opt = (el.options && el.selectedIndex >= 0) ? el.options[el.selectedIndex] : null;
      var optText = opt ? (opt.textContent || "").trim() : "";
      return optText || null;
    }
    return null;
  }

  function captureScreenText() {
    if (!document.body) return "";

    var lines = [];
    var buffer = [];
    var stopped = false;
    var HARD_CAP = 4000; // 提早停止掃描的保護上限，最終仍截斷至 2000

    function currentLen() {
      var len = 0;
      var i;
      for (i = 0; i < lines.length; i++) len += lines[i].length + 1;
      for (i = 0; i < buffer.length; i++) len += buffer[i].length + 1;
      return len;
    }

    function flushBuffer() {
      if (!buffer.length) return;
      var text = buffer.join(" ").replace(/\s+/g, " ").trim();
      buffer = [];
      if (text) lines.push(text);
    }

    function checkCap() {
      if (!stopped && currentLen() >= HARD_CAP) stopped = true;
    }

    function walk(node) {
      if (stopped) return;
      if (node.nodeType === 3) {
        var t = node.nodeValue;
        if (t && t.trim()) buffer.push(t.trim());
        return;
      }
      if (node.nodeType !== 1) return;
      var el = node;
      if (fbwIsSkippable(el)) return;
      if (!isElementVisible(el)) return;

      var tag = el.tagName ? el.tagName.toLowerCase() : "";

      // 表單值：這些元素不遞迴進子節點（value 不是子節點文字；select 的 option 清單不逐一輸出）
      if (tag === "textarea" || tag === "input" || tag === "select") {
        var line = fbwGetFormValueLine(el, tag);
        if (line) {
          flushBuffer();
          lines.push(line);
        }
        checkCap();
        return;
      }

      // 標題：整併成單行，以【】標示，不再套用一般區塊的逐行拆分
      var isHeading = FBW_HEADING_TAGS[tag] ||
        (el.getAttribute && el.getAttribute("role") === "heading");
      if (isHeading) {
        flushBuffer();
        var headingText = fbwCollectVisibleText(el);
        if (headingText) lines.push("【" + headingText + "】");
        checkCap();
        return;
      }

      // 一般區塊：display 為 block 系列時，內容前後各視為一次換行邊界
      var cs = window.getComputedStyle(el);
      var isBlockBoundary = !!(cs && FBW_BLOCK_DISPLAYS[cs.display]);
      if (isBlockBoundary) flushBuffer();

      var children = el.childNodes;
      for (var i = 0; i < children.length && !stopped; i++) {
        walk(children[i]);
      }

      if (isBlockBoundary) flushBuffer();
      checkCap();
    }

    var bodyChildren = document.body.childNodes;
    for (var i = 0; i < bodyChildren.length && !stopped; i++) {
      walk(bodyChildren[i]);
    }
    flushBuffer();

    var joined = lines.join("\n");
    if (joined.length > 2000) joined = joined.slice(0, 2000) + "…";
    return joined;
  }

  // ==================================================================
  // 工具：畫面截圖（screenshot_b64）
  // 病人「打開回饋面板」當下非同步拍 document.body（此刻畫面就是他要
  // 抱怨的狀態）。使用 vendored html-to-image（離線內嵌，無 runtime CDN），
  // 動態載入一次後重用；任何環節失敗都只 console.warn，不打擾病人：
  //   - 函式庫載不到（404/離線壞檔）→ 靜默停用截圖，之後不再嘗試
  //   - 逾時 4 秒 / 拍攝錯誤 / data URL 超過 200 萬字元 → 本次送 null
  // 排除元件自身 DOM（html-to-image 的 filter 選項）。
  //
  // ⚠️ 警告（2026-07 本機 Chrome 實測）：html-to-image 的 toJpeg / toPng
  // 內部 SVG→canvas 轉換走 img.decode()，在部分 Chrome 版本上該 promise
  // 永遠不 settle，會把 renderer 凍結數十秒（連 100px 純文字 div 都卡死）。
  // 因此本元件「只」呼叫 lib.toSvg() 取得 SVG data URL，再用下方
  // svgToJpegDataUrl() 自行以 Image 的 onload/onerror ＋ canvas 轉 JPEG
  // （完全不碰 decode()）。請勿改回呼叫庫的 toJpeg / toPng。
  // ==================================================================
  var SCREENSHOT_LIB_URL = "/static/js/vendor/html-to-image.min.js";
  var SCREENSHOT_TIMEOUT_MS = 4000;    // 拉高解析度後轉檔較久，逾時放寬（背景拍，通常足夠）
  var SCREENSHOT_MAX_WIDTH = 2000;     // 輸出最大寬（px），超過等比縮小
  var SCREENSHOT_PIXEL_RATIO_CAP = 2;  // 依螢幕 devicePixelRatio 超取樣（上限 2x）讓文字更銳利
  var SCREENSHOT_JPEG_QUALITY = 0.85;
  var SCREENSHOT_MAX_DATAURL_LEN = 2000000; // 後端契約（schemas.SCREENSHOT_MAX_LEN 需一致）：超過即放棄改送 null

  function screenshotLibUsable(lib) {
    return !!(lib && typeof lib.toSvg === "function");
  }

  function loadScreenshotLib() {
    // 頁面已有全域（例如主站自行引入）就直接用
    if (screenshotLibUsable(window.htmlToImage)) {
      return window.Promise.resolve(window.htmlToImage);
    }
    if (screenshotLibPromise) return screenshotLibPromise;
    screenshotLibPromise = new window.Promise(function (resolve, reject) {
      var s = document.createElement("script");
      s.src = SCREENSHOT_LIB_URL;
      s.async = true;
      s.onload = function () {
        if (screenshotLibUsable(window.htmlToImage)) {
          resolve(window.htmlToImage);
        } else {
          reject(new Error("html-to-image loaded but global missing"));
        }
      };
      s.onerror = function () {
        reject(new Error("failed to load " + SCREENSHOT_LIB_URL));
      };
      (document.head || document.body).appendChild(s);
    });
    // 載入失敗＝檔案不存在或環境不允許 → 永久停用，之後開面板不再嘗試
    screenshotLibPromise["catch"](function () { screenshotDisabled = true; });
    return screenshotLibPromise;
  }

  // SVG data URL → JPEG data URL。自製轉換，刻意不用 img.decode()（見上方警告）：
  // Image 的 onload/onerror 在所有目標瀏覽器行為一致。JPEG 無 alpha，先鋪白底。
  function svgToJpegDataUrl(svgDataUrl, srcW, srcH) {
    return new window.Promise(function (resolve, reject) {
      if (!(srcW > 0) || !(srcH > 0)) {
        reject(new Error("invalid source size " + srcW + "x" + srcH));
        return;
      }
      var img = new window.Image();
      img.onload = function () {
        try {
          // 依 devicePixelRatio 超取樣（上限 PIXEL_RATIO_CAP）讓文字銳利；再以 MAX_WIDTH 封頂。
          // SVG 為向量，drawImage 放大會重新柵格化 → 高 DPI 螢幕上文字更清楚。
          var scale = Math.min(window.devicePixelRatio || 1, SCREENSHOT_PIXEL_RATIO_CAP);
          if (srcW * scale > SCREENSHOT_MAX_WIDTH) scale = SCREENSHOT_MAX_WIDTH / srcW;
          var canvas = document.createElement("canvas");
          canvas.width = Math.round(srcW * scale);
          canvas.height = Math.round(srcH * scale);
          var ctx = canvas.getContext("2d");
          if (!ctx) {
            reject(new Error("canvas 2d context unavailable"));
            return;
          }
          ctx.fillStyle = "#ffffff"; // JPEG 無 alpha，白底必要
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
          resolve(canvas.toDataURL("image/jpeg", SCREENSHOT_JPEG_QUALITY));
        } catch (e) {
          reject(e);
        }
      };
      img.onerror = function () {
        reject(new Error("svg image load error"));
      };
      img.src = svgDataUrl;
    });
  }

  function captureScreenshot() {
    screenshotDataUrl = null; // 面板重開一律作廢舊圖、重拍
    if (screenshotDisabled) return;
    if (typeof window.Promise !== "function" || !document.body) return;

    var seq = ++screenshotSeq;
    var timedOut = false;
    var timer = setTimeout(function () {
      timedOut = true;
      console.warn("[feedback-widget] 截圖逾時（" + SCREENSHOT_TIMEOUT_MS + "ms），本次回饋不附圖");
    }, SCREENSHOT_TIMEOUT_MS);

    loadScreenshotLib().then(function (lib) {
      if (timedOut) return null;
      var target = document.body;
      // 只用 toSvg（勿用 toJpeg/toPng，見上方警告）；轉檔尺寸自行計算
      return lib.toSvg(target, {
        filter: function (node) {
          // 排除元件自身 DOM（contains 含節點本身）
          return !(widgetRoot && node && widgetRoot.contains(node));
        }
      }).then(function (svgDataUrl) {
        if (timedOut || seq !== screenshotSeq) return null;
        if (typeof svgDataUrl !== "string" || !svgDataUrl) return null;
        return svgToJpegDataUrl(
          svgDataUrl,
          target.scrollWidth || target.clientWidth || 0,
          target.scrollHeight || target.clientHeight || 0
        );
      });
    }).then(function (dataUrl) {
      clearTimeout(timer);
      if (timedOut || seq !== screenshotSeq) return; // 逾時已放棄，或面板已重開重拍
      if (typeof dataUrl !== "string" || dataUrl.indexOf("data:image/") !== 0) return;
      if (dataUrl.length > SCREENSHOT_MAX_DATAURL_LEN) {
        console.warn("[feedback-widget] 截圖過大（" + dataUrl.length + " > " +
          SCREENSHOT_MAX_DATAURL_LEN + " 字元），本次回饋不附圖");
        return;
      }
      screenshotDataUrl = dataUrl;
    })["catch"](function (err) {
      clearTimeout(timer);
      if (!timedOut) {
        console.warn("[feedback-widget] 截圖失敗，本次回饋不附圖：",
          err && err.message ? err.message : err);
      }
    });
  }

  // ==================================================================
  // 樣式注入（單檔自包含；scope 以 fbw- 前綴避免與主站樣式衝突）
  // ==================================================================
  function injectStyles() {
    if (document.getElementById("fbw-styles")) return;
    var style = document.createElement("style");
    style.id = "fbw-styles";
    // 單檔自包含樣式；一條規則一行，class 皆以 fbw- 前綴避免與主站樣式衝突。
    style.textContent = [
      "#fbw-root,#fbw-root *{box-sizing:border-box}",
      "#fbw-root{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI','PingFang TC','Microsoft JhengHei','Noto Sans TC',Roboto,sans-serif}",
      /* 入口按鈕：固定右下角，z-index 60 蓋過報告頁 fixed 50/51 層 */
      ".fbw-launcher{position:fixed;right:16px;bottom:20px;z-index:60;min-width:48px;min-height:48px;padding:12px 18px;border:none;border-radius:999px;cursor:pointer;background:#2b8a86;color:#fff;font-size:15px;font-weight:700;display:inline-flex;align-items:center;gap:7px;box-shadow:0 6px 18px rgba(31,45,43,.28);touch-action:manipulation;-webkit-tap-highlight-color:transparent;transition:background .15s ease,transform .08s ease}",
      ".fbw-launcher:hover{background:#226e6b}",
      ".fbw-launcher:active{transform:scale(.96)}",
      ".fbw-launcher:focus-visible{outline:3px solid #226e6b;outline-offset:2px}",
      ".fbw-launcher .fbw-launcher-icon{font-size:20px;line-height:1}",
      // 手機只留圓形圖示（文字藏起來，按鈕本身有 aria-label）：原本「💬 意見」膠囊會蓋住首頁的快速選項（2026-10-16）
      "@media (max-width:480px){.fbw-launcher{bottom:84px;right:12px;padding:0;width:52px;height:52px;justify-content:center}.fbw-launcher .fbw-launcher-text{display:none}}",
      "@media print{.fbw-launcher,.fbw-overlay,.fbw-panel{display:none !important}}",
      /* 遮罩 */
      ".fbw-overlay{position:fixed;inset:0;z-index:59;background:rgba(20,30,29,.32);opacity:0;transition:opacity .18s ease}",
      ".fbw-overlay.fbw-show{opacity:1}",
      /* 面板：桌機為右下角卡片，窄螢幕改為底部 sheet */
      ".fbw-panel{position:fixed;z-index:61;right:16px;bottom:20px;width:min(360px,calc(100vw - 24px));max-height:min(560px,calc(100vh - 40px));background:#fff;border-radius:16px;box-shadow:0 12px 32px rgba(31,45,43,.24),0 2px 8px rgba(31,45,43,.12);transform:translateY(12px) scale(.98);opacity:0;transition:transform .18s ease,opacity .18s ease;pointer-events:none}",
      ".fbw-panel.fbw-show{transform:translateY(0) scale(1);opacity:1;pointer-events:auto}",
      "@media (max-width:480px){.fbw-panel{left:0;right:0;bottom:0;width:100%;max-height:min(80vh,560px);border-radius:16px 16px 0 0;transform:translateY(100%);opacity:1}.fbw-panel.fbw-show{transform:translateY(0)}}",
      ".fbw-panel-inner{padding:20px 20px 18px;overflow-y:auto;max-height:inherit;-webkit-overflow-scrolling:touch}",
      ".fbw-close{position:absolute;top:10px;right:10px;width:36px;height:36px;border:none;background:transparent;color:#5a6b69;font-size:18px;border-radius:50%;cursor:pointer;touch-action:manipulation;display:inline-flex;align-items:center;justify-content:center}",
      ".fbw-close:hover{background:#e6f2f1;color:#226e6b}",
      ".fbw-close:focus-visible{outline:3px solid #226e6b;outline-offset:1px}",
      ".fbw-title{margin:0 28px 4px 0;font-size:18px;font-weight:800;color:#1f2d2b}",
      ".fbw-subtitle{margin:0 0 16px;font-size:13px;color:#5a6b69;line-height:1.5}",
      /* 表情評分列 */
      ".fbw-emojis{display:flex;justify-content:space-between;gap:6px;margin-bottom:14px}",
      ".fbw-emoji{flex:1;min-width:48px;min-height:48px;font-size:24px;border:2px solid #dfe8e7;background:#f4f8f8;border-radius:12px;cursor:pointer;touch-action:manipulation;-webkit-tap-highlight-color:transparent;transition:background .15s ease,border-color .15s ease,transform .08s ease;display:inline-flex;align-items:center;justify-content:center}",
      ".fbw-emoji:hover{background:#e6f2f1}",
      ".fbw-emoji:active{transform:scale(.94)}",
      ".fbw-emoji:focus-visible{outline:3px solid #226e6b;outline-offset:2px}",
      ".fbw-emoji.fbw-selected{border-color:#2b8a86;background:#e6f2f1;box-shadow:0 0 0 2px rgba(43,138,134,.25) inset}",
      /* 文字框 */
      ".fbw-textarea{width:100%;min-height:72px;resize:vertical;border:1px solid #dfe8e7;border-radius:12px;padding:10px 12px;font-family:inherit;font-size:15px;line-height:1.5;color:#1f2d2b;background:#f4f8f8;outline:none;transition:border-color .15s ease;margin-bottom:10px}",
      ".fbw-textarea:focus{border-color:#2b8a86}",
      /* 行內錯誤 */
      ".fbw-inline-err{margin:0 0 10px;padding:9px 12px;font-size:13px;line-height:1.5;background:#fdecec;color:#9a2c2c;border:1px solid #f3c4c4;border-radius:10px}",
      /* 按鈕列 */
      ".fbw-actions{display:flex;gap:8px;margin-bottom:12px}",
      ".fbw-btn{flex:1;min-height:48px;border-radius:12px;font-size:15px;font-weight:700;cursor:pointer;touch-action:manipulation;border:none;display:inline-flex;align-items:center;justify-content:center;gap:8px;transition:background .15s ease,opacity .15s ease}",
      ".fbw-btn-secondary{background:#eef1f6;color:#1f2329}",
      ".fbw-btn-secondary:hover{background:#e2e7ee}",
      ".fbw-btn-primary{background:#2b8a86;color:#fff}",
      ".fbw-btn-primary:hover{background:#226e6b}",
      ".fbw-btn:disabled{opacity:.6;cursor:not-allowed}",
      ".fbw-btn:focus-visible{outline:3px solid #226e6b;outline-offset:2px}",
      ".fbw-spinner{width:16px;height:16px;border-radius:50%;border:2.5px solid rgba(255,255,255,.5);border-top-color:#fff;animation:fbw-spin .8s linear infinite}",
      "@keyframes fbw-spin{to{transform:rotate(360deg)}}",
      /* 隱私聲明 / 成功訊息 */
      ".fbw-privacy{margin:0;font-size:12px;color:#8a9391;text-align:center}",
      ".fbw-success{text-align:center;padding:22px 4px 8px;font-size:16px;font-weight:700;color:#226e6b}",
      ".fbw-success .fbw-success-icon{display:block;font-size:32px;margin-bottom:8px}",
      /* 動效尊重 prefers-reduced-motion */
      "@media (prefers-reduced-motion:reduce){.fbw-launcher,.fbw-overlay,.fbw-panel,.fbw-emoji,.fbw-btn,.fbw-spinner{transition:none !important;animation:none !important}}"
    ].join("");
    document.head.appendChild(style);
  }

  // ==================================================================
  // DOM 建構
  // ==================================================================
  var RATING_META = [
    { v: 1, icon: "😞", label: "非常不滿意" }, // 😞
    { v: 2, icon: "😐", label: "不滿意" },      // 😐
    { v: 3, icon: "🙂", label: "普通" },        // 🙂
    { v: 4, icon: "😊", label: "滿意" },        // 😊
    { v: 5, icon: "😍", label: "非常滿意" }     // 😍
  ];

  // 小工具：建立元素並一次套用屬性，減少樣板重複（attrs=setAttribute 對照表，html=innerHTML）
  function makeEl(tag, opts) {
    var e = document.createElement(tag);
    if (opts) {
      for (var k in opts) {
        if (!Object.prototype.hasOwnProperty.call(opts, k)) continue;
        if (k === "attrs") {
          for (var a in opts.attrs) e.setAttribute(a, opts.attrs[a]);
        } else if (k === "html") {
          e.innerHTML = opts.html;
        } else {
          e[k] = opts[k];
        }
      }
    }
    return e;
  }

  function buildDom() {
    var root = makeEl("div", { id: "fbw-root" });

    var launcher = makeEl("button", {
      type: "button", className: "fbw-launcher",
      attrs: {
        "aria-haspopup": "dialog", "aria-expanded": "false",
        "aria-label": "意見回饋，對系統好不好用給我們建議"
      },
      html: '<span class="fbw-launcher-icon" aria-hidden="true">💬</span>' +
            '<span class="fbw-launcher-text">意見</span>'
    });

    var overlay = makeEl("div", { className: "fbw-overlay", hidden: true });

    var panel = makeEl("div", {
      className: "fbw-panel", hidden: true,
      attrs: { role: "dialog", "aria-modal": "true", "aria-labelledby": "fbw-title" }
    });
    var inner = makeEl("div", { className: "fbw-panel-inner" });
    var closeBtn = makeEl("button", {
      type: "button", className: "fbw-close", textContent: "✕",
      attrs: { "aria-label": "關閉意見回饋面板" }
    });
    var title = makeEl("h2", { id: "fbw-title", className: "fbw-title", textContent: "這個系統好用嗎？" });
    var subtitle = makeEl("p", { className: "fbw-subtitle", textContent: "您的意見會幫助我們改善（完全匿名）" });

    // 表單區（成功時整體隱藏，送出成功後 resetForm() 還原）
    var formArea = makeEl("div", { className: "fbw-form" });
    var emojiRow = makeEl("div", {
      className: "fbw-emojis",
      attrs: { role: "group", "aria-label": "滿意度評分，1 到 5 分" }
    });

    var emojiBtns = [];
    RATING_META.forEach(function (m) {
      var b = makeEl("button", {
        type: "button", className: "fbw-emoji", textContent: m.icon,
        attrs: {
          "data-rating": String(m.v), "aria-pressed": "false",
          "aria-label": m.label + "（" + m.v + " 分）"
        }
      });
      b.addEventListener("click", function () { toggleRating(m.v); });
      emojiRow.appendChild(b);
      emojiBtns.push(b);
    });

    var textarea = makeEl("textarea", {
      className: "fbw-textarea", rows: 3,
      placeholder: "哪裡不好用、看不懂，或想給我們的建議…",
      attrs: { "aria-label": "意見文字" }
    });
    var inlineErr = makeEl("p", { className: "fbw-inline-err", hidden: true, attrs: { role: "alert" } });

    var actions = makeEl("div", { className: "fbw-actions" });
    var cancelBtn = makeEl("button", {
      type: "button", className: "fbw-btn fbw-btn-secondary", textContent: "取消",
      attrs: { "aria-label": "取消，關閉意見回饋面板" }
    });
    var spinner = makeEl("span", { className: "fbw-spinner", hidden: true, attrs: { "aria-hidden": "true" } });
    var submitText = makeEl("span", { className: "fbw-submit-text", textContent: "送出" });
    var submitBtn = makeEl("button", {
      type: "button", className: "fbw-btn fbw-btn-primary",
      attrs: { "aria-label": "送出意見回饋" }
    });
    submitBtn.appendChild(spinner);
    submitBtn.appendChild(submitText);
    actions.appendChild(cancelBtn);
    actions.appendChild(submitBtn);

    var privacy = makeEl("p", { className: "fbw-privacy", textContent: "不會記錄任何個人資料" });

    formArea.appendChild(emojiRow);
    formArea.appendChild(textarea);
    formArea.appendChild(inlineErr);
    formArea.appendChild(actions);
    formArea.appendChild(privacy);

    // 成功訊息區（預設隱藏）
    var successArea = makeEl("div", {
      className: "fbw-success", hidden: true, attrs: { tabindex: "-1" },
      html: '<span class="fbw-success-icon" aria-hidden="true">✅</span>謝謝您的回饋！'
    });

    inner.appendChild(closeBtn);
    inner.appendChild(title);
    inner.appendChild(subtitle);
    inner.appendChild(formArea);
    inner.appendChild(successArea);
    panel.appendChild(inner);

    root.appendChild(launcher);
    root.appendChild(overlay);
    root.appendChild(panel);
    document.body.appendChild(root);

    // 保存參照供其他函式使用
    els = {
      root: root, launcher: launcher, overlay: overlay, panel: panel, closeBtn: closeBtn,
      formArea: formArea, emojiBtns: emojiBtns, textarea: textarea, inlineErr: inlineErr,
      cancelBtn: cancelBtn, submitBtn: submitBtn, spinner: spinner, submitText: submitText,
      successArea: successArea
    };
    widgetRoot = root;
  }

  // ==================================================================
  // 表情評分互動
  // ==================================================================
  function toggleRating(v) {
    if (selectedRating === v) {
      selectedRating = null; // 再點一次可取消選取
    } else {
      selectedRating = v;
    }
    els.emojiBtns.forEach(function (b) {
      var bv = Number(b.getAttribute("data-rating"));
      var on = bv === selectedRating;
      b.classList.toggle("fbw-selected", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
    clearInlineError();
  }

  function resetForm() {
    selectedRating = null;
    els.emojiBtns.forEach(function (b) {
      b.classList.remove("fbw-selected");
      b.setAttribute("aria-pressed", "false");
    });
    els.textarea.value = "";
    clearInlineError();
  }

  function showInlineError(msg) {
    els.inlineErr.textContent = msg;
    els.inlineErr.hidden = false;
  }
  function clearInlineError() {
    els.inlineErr.textContent = "";
    els.inlineErr.hidden = true;
  }

  // ==================================================================
  // 開關面板（含簡易 focus trap 與 Esc 關閉）
  // ==================================================================
  function getFocusable() {
    var list = [els.closeBtn].concat(els.emojiBtns, [els.textarea, els.cancelBtn, els.submitBtn]);
    return list.filter(function (el) { return el && !el.disabled && el.offsetParent !== null; });
  }

  function onPanelKeydown(ev) {
    if (ev.key === "Escape" || ev.keyCode === 27) {
      ev.preventDefault();
      closePanel();
      return;
    }
    if (ev.key === "Tab" || ev.keyCode === 9) {
      var focusable = getFocusable();
      if (focusable.length === 0) return;
      var first = focusable[0];
      var last = focusable[focusable.length - 1];
      if (ev.shiftKey && document.activeElement === first) {
        ev.preventDefault();
        last.focus();
      } else if (!ev.shiftKey && document.activeElement === last) {
        ev.preventDefault();
        first.focus();
      }
    }
  }

  function openPanel() {
    if (!mounted) mount();
    if (isOpen) return;
    isOpen = true;
    panelSubmittedThisOpen = false; // 新的一次開面板，重新歸零
    window.Tracker && window.Tracker.track("feedback_open", {
      payload: { flow_stage: getContext().flowStage, had_rating: false, had_message: false }
    });
    // 開面板當下的畫面就是病人要抱怨的狀態：非同步開拍，不擋面板動畫。
    // 面板 DOM 在 widgetRoot 內、會被 filter 排除，先開面板不影響截圖內容。
    captureScreenshot();
    lastFocusedEl = document.activeElement;
    els.overlay.hidden = false;
    els.panel.hidden = false;
    // 下一影格才加 show class，確保 transition 生效
    window.requestAnimationFrame(function () {
      els.overlay.classList.add("fbw-show");
      els.panel.classList.add("fbw-show");
    });
    els.launcher.setAttribute("aria-expanded", "true");
    els.panel.addEventListener("keydown", onPanelKeydown);
    setTimeout(function () { els.closeBtn.focus(); }, 30);
  }

  function closePanel() {
    if (!isOpen) return;
    isOpen = false;
    if (!panelSubmittedThisOpen) {
      // 真的中途放棄（✕ / 取消 / 點背景 / Esc），不是送出成功後的自動關閉
      window.Tracker && window.Tracker.track("feedback_dismiss", {
        payload: {
          flow_stage: getContext().flowStage,
          had_rating: selectedRating != null,
          had_message: !!(els.textarea.value || "").trim()
        }
      });
    }
    els.overlay.classList.remove("fbw-show");
    els.panel.classList.remove("fbw-show");
    els.launcher.setAttribute("aria-expanded", "false");
    els.panel.removeEventListener("keydown", onPanelKeydown);
    if (successTimer) { clearTimeout(successTimer); successTimer = null; }
    // 還原成表單畫面（若上次是成功畫面）
    els.formArea.hidden = false;
    els.successArea.hidden = true;
    setTimeout(function () {
      if (!isOpen) {
        els.overlay.hidden = true;
        els.panel.hidden = true;
      }
    }, 200);
    if (lastFocusedEl && typeof lastFocusedEl.focus === "function") {
      lastFocusedEl.focus();
    } else {
      els.launcher.focus();
    }
  }

  // ==================================================================
  // 送出回饋
  // ==================================================================
  function buildPayload(rating, message) {
    var ctx = getContext();
    return {
      rating: rating,
      message: message || "",
      // 開面板當下拍好的畫面截圖（後端契約欄位；失敗/逾時/過大/停用一律 null）
      screenshot_b64: screenshotDataUrl,
      context: {
        flow_stage: ctx.flowStage,
        screen_title: ctx.screenTitle,
        screen_text: captureScreenText(),
        question_id: ctx.questionId,
        progress: ctx.progress,
        stage_history: ctx.stageHistory
      },
      client: {
        session_id: getSessionId(),
        client_ts: new Date().toISOString(),
        viewport: {
          w: window.innerWidth || 0,
          h: window.innerHeight || 0
        },
        user_agent: navigator.userAgent || "",
        lang: navigator.language || ""
      }
    };
  }

  function setSubmitBusy(busy) {
    isSubmitting = busy;
    els.submitBtn.disabled = busy;
    els.spinner.hidden = !busy;
    els.submitText.textContent = busy ? "送出中…" : "送出";
  }

  function showSuccessAndAutoClose() {
    els.formArea.hidden = true;
    els.successArea.hidden = false;
    els.successArea.focus();
    // 送出成功當下即清空表單（此刻表單已隱藏，使用者看不到清空過程）。
    // 不能等 1.5 秒計時器：若使用者在成功畫面手動關閉（✕/Esc/點背景），
    // closePanel() 會取消計時器，textbox 會殘留上一筆內容。
    resetForm();
    successTimer = setTimeout(function () {
      successTimer = null;
      closePanel();
    }, 1500);
  }

  function submitFeedback() {
    if (isSubmitting) return; // 防重複送出

    var message = (els.textarea.value || "").trim();
    if (selectedRating == null && !message) {
      showInlineError("請至少選擇一個表情評分，或輸入文字意見。");
      return;
    }
    clearInlineError();
    setSubmitBusy(true);

    var payload = buildPayload(selectedRating, message);

    fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    }).then(function (res) {
      return res
        .json()
        .catch(function () { return {}; })
        .then(function (data) { return { status: res.status, ok: res.ok, data: data }; });
    }).then(function (result) {
      setSubmitBusy(false);
      if (result.ok && result.data && result.data.ok) {
        panelSubmittedThisOpen = true; // 標記本次是「送出成功」，closePanel() 才不會誤記 dismiss
        window.Tracker && window.Tracker.track("feedback_submit", {
          payload: {
            flow_stage: getContext().flowStage,
            had_rating: selectedRating != null,
            had_message: !!message
          }
        });
        showSuccessAndAutoClose();
        return;
      }
      if (result.status === 422) {
        showInlineError("送出的內容格式有誤，請調整後再試一次。");
      } else if (result.status === 429) {
        showInlineError("您送出得太頻繁了，請稍候片刻再試一次。");
      } else {
        showInlineError("送出失敗，請稍候再試一次（您輸入的內容不會消失）。");
      }
      // 失敗：保留使用者輸入（不清空 textarea / selectedRating）
    }).catch(function () {
      setSubmitBusy(false);
      showInlineError("無法連線到伺服器，請確認網路後再試一次（您輸入的內容不會消失）。");
    });
  }

  // ==================================================================
  // 事件綁定
  // ==================================================================
  function attachEvents() {
    els.launcher.addEventListener("click", function () {
      if (isOpen) closePanel(); else openPanel();
    });
    els.closeBtn.addEventListener("click", closePanel);
    els.cancelBtn.addEventListener("click", closePanel);
    els.overlay.addEventListener("click", closePanel);
    els.submitBtn.addEventListener("click", submitFeedback);
    els.textarea.addEventListener("input", function () {
      if (!els.inlineErr.hidden) clearInlineError();
    });
  }

  // ==================================================================
  // 掛載
  // ==================================================================
  function mount() {
    if (mounted) return;
    if (!document.body) return; // 極端情況：body 尚未存在，等待重新呼叫
    mounted = true;
    injectStyles();
    buildDom();
    attachEvents();
  }

  function autoMount() {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", mount);
    } else {
      // script 置於 body 尾端時，readyState 可能已是 interactive/complete
      mount();
    }
  }
  autoMount();

  // ==================================================================
  // 對外 API（不污染全域，僅掛一個物件）
  // ==================================================================
  window.FeedbackWidget = {
    open: function () { openPanel(); },
    close: function () { closePanel(); }
  };
})();
