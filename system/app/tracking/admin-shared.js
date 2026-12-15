/* 互動紀錄重播頁的共用小工具：事件中文名稱、一句話摘要、時間格式。
 * 重播頁（admin.html）和畫面重播（replay-player.js）都用這一份。gateway 送 /admin/sessions 時
 * 把它內嵌進頁面（不另開網址：遠端用 ?token= 時也不會漏帶），所以這裡的函式就是頁面的全域函式。
 * ⚠ 內嵌在 script 標籤裡：內容（含註解）不可出現結束 script 標籤那串字。
 */

// event_type → 中文顯示名對照表。未知的 type 直接顯示原文，不可壞掉（見規格 §10）。
const EVENT_TYPE_NAMES = {
  // server 端
  triage_request: "送出主訴",
  asr_result: "語音轉錄完成",
  triage_result: "分科結果",
  question_served: "系統送出問題",
  answer_recorded: "記錄作答",
  intake_completed: "問診完成",
  record_requested: "請求產生病歷",
  record_generated: "病歷產出",
  record_rejected: "病歷被擋",
  llm_request: "AI 生成請求",
  llm_response: "AI 生成回覆",
  server_error: "系統錯誤",
  // client 端
  page_load: "頁面載入",
  stage_change: "畫面切換",
  chip_click: "點選常見主訴",
  text_submit: "送出文字描述",
  mic_click: "點擊麥克風",
  answer_submit: "作答",
  answer_changed: "修改作答",
  go_back: "返回上一題",
  pause: "暫停作答",
  resume: "繼續作答",
  urgency_detected: "偵測到急症規則",
  study_id_assigned: "輸入研究編號",
  record_submitted: "病歷送給醫師（已確認）",
  record_doctor_edited: "醫師修改病歷",
  record_doctor_pi_regen: "醫師請 AI 重寫現病史",
  record_voided: "醫師作廢病歷",
  record_unvoided: "醫師取消作廢",
  urgent_alert_shown: "顯示急症提示給病人",
  continue_intake: "繼續回答問題",
  back_to_triage: "返回掛號結果",
  review_edit: "回上一題修改",
  record_confirm: "按確認送出給醫師",
  print_click: "列印／存 PDF",
  finish_click: "完成離開",
  restart_click: "重新開始",
  feedback_open: "開啟意見面板",
  feedback_submit: "送出意見",
  feedback_dismiss: "關閉意見面板（未送出）",
  page_hide: "離開／背景化頁面",
  client_error: "前端錯誤",
  voice_text_inserted: "語音辨識結果填進打字框",
};
function eventTypeName(t) { return EVENT_TYPE_NAMES[t] || t; }

// 「重點」模式藏起來的技術細節（頁面載入、畫面切換、AI 請求全文…）。切到「全部事件」都看得到。
const DETAIL_ONLY_EVENTS = new Set([
  "page_load", "page_hide", "stage_change", "mic_click", "llm_request", "llm_response",
  "record_requested", "continue_intake",
]);
const ERROR_EVENTS = new Set(["server_error", "client_error", "record_rejected"]);

// 前端畫面代號 → 中文（context.js 的 flowStage）
const STAGE_NAMES = {
  home: "首頁", triage_result: "分科結果頁", intake: "問診中", intake_review: "作答確認頁",
  report: "送出給醫師", done: "完成頁", unknown: "不明畫面",
};
function stageName(s) { return STAGE_NAMES[s] || s || "不明畫面"; }

const ANSWER_METHODS = { quick_button: "按鈕", typing: "打字", multi_select: "複選", voice: "語音" };

// 誰做的：病人靠右，系統／醫師／研究人員靠左、各有顏色
function actorInfo(actor) {
  if (actor === "user" || actor === "patient") return { cls: "actor-user", label: "病人" };
  if (actor === "doctor") return { cls: "actor-doctor", label: "醫師" };
  if (actor === "staff") return { cls: "actor-staff", label: "研究人員" };
  return { cls: "actor-system", label: "系統" };
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function fmtTs(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  return isNaN(d) ? iso : d.toLocaleString("zh-TW", { hour12: false });
}

// 清單用的短時間：今年的不寫年
function fmtShort(iso) {
  const d = new Date(iso);
  if (!iso || isNaN(d)) return iso || "";
  const pad = (n) => String(n).padStart(2, "0");
  const md = `${d.getMonth() + 1}/${d.getDate()} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
  return d.getFullYear() === new Date().getFullYear() ? md : `${d.getFullYear()}/${md}`;
}

// 先四捨五入成整秒再拆分（以前分開算，會出現「1 分 60 秒」）；太長的換成小時、天
function fmtDuration(ms) {
  if (ms === null || ms === undefined || isNaN(ms)) return "–";
  if (ms < 10000) return (ms / 1000).toFixed(1) + " 秒";
  const t = Math.round(ms / 1000);
  if (t < 60) return t + " 秒";
  const d = Math.floor(t / 86400), h = Math.floor((t % 86400) / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
  if (d) return `${d} 天 ${h} 小時`;
  if (h) return `${h} 小時 ${m} 分`;
  return `${m} 分 ${s} 秒`;
}

// 時間軸的相對時間：+12.3s、+5:07、+1:02:03
function fmtRel(sec) {
  if (sec < 60) return `+${sec.toFixed(1)}s`;
  const t = Math.round(sec), pad = (n) => String(n).padStart(2, "0");
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
  return h ? `+${h}:${pad(m)}:${pad(s)}` : `+${m}:${pad(s)}`;
}

function median(nums) {
  if (!nums.length) return null;
  const a = nums.slice().sort((x, y) => x - y), mid = Math.floor(a.length / 2);
  return a.length % 2 ? a[mid] : (a[mid - 1] + a[mid]) / 2;
}

function eventPayload(ev) {
  // 後端契約：payload_json 解析成 dict 放在 key `payload`；防禦性處理各種缺角情況。
  if (ev.payload && typeof ev.payload === "object") return ev.payload;
  if (typeof ev.payload_json === "string") {
    try { return JSON.parse(ev.payload_json); } catch (e) { return { _unparsed: ev.payload_json }; }
  }
  return {};
}

function questionNames(events) {   // 題目 id → 簡稱（從這個場次的「系統送出問題」撈），讓「pmh_sex：女性」變「性別：女性」
  const m = {};
  events.forEach((ev) => {
    // 只信伺服器記的：/api/track 對病人端開放，前端送同名事件不能改掉題目名稱
    if (ev.event_type !== "question_served" || ev.source !== "server") return;
    const q = eventPayload(ev).question || {};
    if (q.id) m[q.id] = q.short || q.q || q.id;
  });
  return m;
}

// 前端事件多半沒寫摘要，從 payload 組一句人看得懂的話；組不出來就不寫（以前寫「（無摘要）」洗版）
function eventSummary(ev, p, qn) {
  const q = (id) => qn[id] || id || "";
  switch (ev.event_type) {
    case "stage_change": return `${stageName(p.from)} → ${stageName(p.to)}`;
    case "answer_submit": return p.answer ? `${ANSWER_METHODS[p.method] || p.method || ""}：${p.answer}` : "";
    case "answer_recorded":   // 用 payload 的完整答案（label 有長度上限，長答案會被切掉）
      return ev.question_id && "answer" in p ? `${q(ev.question_id)}：${p.answer || "（已清除）"}` : (ev.label || "");
    case "chip_click": return p.text ? `${p.text}${p.selected === false ? "（取消）" : ""}` : "";
    case "text_submit": return p.text || "";
    case "go_back": return p.removed_question_id
      ? `退回「${q(p.removed_question_id)}」${p.removed_answer ? `（原本答：${p.removed_answer}）` : ""}` : "";
    case "mic_click": return p.context ? `在${stageName(p.context)}按的${p.gated ? "（語音沒開，沒反應）" : ""}` : "";
    case "pause": case "resume": return ev.question_id ? `在「${q(ev.question_id)}」這題` : "";
    case "continue_intake": case "back_to_triage": case "record_confirm":
      return typeof p.answered_count === "number" ? `當時已答 ${p.answered_count} 題` : "";
    case "record_doctor_edited": {
      if (!p.version) return ev.label || "";
      const n = (p.answers_changed || []).length;
      return `存成第 ${p.version} 版，${n ? `改了 ${n} 題答案` : "只改字"}${p.editor === "doctor_test" ? "（測試帳號）" : ""}`;
    }
    case "record_doctor_pi_regen": return p.editor === "doctor_test" ? "（測試帳號）" : (ev.label || "");
    case "finish_click": return p.not_sent ? "回答沒送到醫師，按「已告訴櫃檯，結束」" : (ev.label || "");
    default: return ev.label || "";
  }
}

