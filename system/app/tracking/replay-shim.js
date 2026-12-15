/* 互動紀錄重播頁「畫面重播」專用（使用者 2026-11-26）。
 *
 * gateway 的 /admin/replay-frame 把它內嵌進真的病人端 index.html，取代 /features.js 那一行
 * （所以它會在 context.js／tracker.js／app.js 之前跑）。病人端程式照常跑，只是：
 *  - 所有網路請求都交給外層重播頁（window.parent.__replayBridge），回「當時錄到的伺服器回答」。
 *    重播絕不能打到真的 API：會把假事件寫進研究用的互動紀錄、產生假病歷、占掉填單序號。
 *    不在重播頁裡（例如有人直接開這個網址）一律斷網，不放行。
 *  - 功能旗標用當時錄到的（page_load 事件帶的 features）；語音回覆一律關（重播不出聲），
 *    收案模式關（研究編號只在說明列出，不擋送出）。
 * ⚠ 這段會被直接內嵌進 HTML 的 script 標籤裡，內容（含註解）不可出現「結束 script 標籤」那串字，
 *   否則標籤提早結束、這段整個不會跑，病人端就會連到真的 API（2026-11-26 真的發生過；gateway 現在會擋）。
 *   第二道保險：/admin/replay-frame 回應帶 CSP connect-src 'none'，就算這段沒跑，瀏覽器也不准連網。
 */
(function () {
  "use strict";
  var bridge = null;
  try {
    bridge = (window.parent && window.parent !== window && window.parent.__replayBridge) || null;
  } catch (e) {
    bridge = null;   // 跨網域的外層讀不到 → 當成不在重播頁
  }

  function offline() {
    return Promise.reject(new TypeError("畫面重播：網路已關閉"));
  }
  window.fetch = bridge
    ? function (input, init) {
        var url = typeof input === "string" ? input : (input && input.url) || String(input);
        return bridge.fetch(url, init || {});
      }
    : offline;
  try {
    Object.defineProperty(navigator, "sendBeacon", { value: function () { return true; }, configurable: true });
  } catch (e) { /* 舊瀏覽器：tracker.js 退回用 fetch，也被上面接走 */ }
  window.XMLHttpRequest = function () { throw new Error("畫面重播：網路已關閉"); };
  window.__REPLAY_MODE__ = true;

  var f = (bridge && bridge.features()) || {};
  window.__SERVER_FEATURES = {
    voice: f.voice === true,
    tts: false,
    voiceLangs: f.voiceLangs,
    blind: f.blind === true,
    studyId: false
  };

  // 病歷框：病人端的 #reportFrame 沒有 sandbox，但這裡是在管理頁同網域裡跑，
  // 病歷 HTML 萬一夾帶程式碼不能讓它跑（醫師端／重播頁的病歷框本來就 sandbox=""）。shim 在 body 最後，框已經在了
  var reportFrame = document.getElementById("reportFrame");
  if (reportFrame) reportFrame.setAttribute("sandbox", "");

  if (!bridge) {
    document.addEventListener("DOMContentLoaded", function () {
      document.body.innerHTML = "<p style='padding:24px;font-size:18px'>這個頁面只能在「互動紀錄重播頁」裡使用。</p>";
    });
  }
})();
