"use strict";
/* واجهة مساعد CRA العربية. تتكلم مع الخادم إن وُجد:
     GET /api/health · GET /auth/me · POST /api/chat (JSON أو بث SSE)
     GET /api/approvals?status=pending · POST /api/approvals/:id/decision
   وإن غاب الخادم أو نقطة المحادثة تعمل محليًا بردود تجريبية عربية وحفظ بالمتصفح. */
const $ = (id) => document.getElementById(id);
const els = Object.fromEntries(
  ["sidebar", "scrim", "menuBtn", "newChatBtn", "searchInput", "conversationList", "emptyList",
   "connectionStatus", "connectionText", "googleLoginBtn", "userRow", "userName", "userAvatar",
   "logoutBtn", "activeTitle", "activeMeta", "modeBadge", "messages", "approvals", "composer",
   "messageInput", "sendBtn"].map((id) => [id, $(id)]));
const state = { conversations: [], activeId: null, approvals: [], serverOnline: false, sending: false };
const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
const nowIso = () => new Date().toISOString();
const escapeHtml = (t) => String(t).replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const formatTime = (iso) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "" :
    d.toLocaleString("ar-EG", { day: "numeric", month: "short", hour: "numeric", minute: "2-digit" });
};
/* تنسيق خفيف وآمن: أكواد وخط عريض فقط، بعد تهريب HTML كاملًا */
function renderRichText(text) {
  return String(text).split(/```/).map((part, i) => i % 2
    ? `<pre>${escapeHtml(part.replace(/^\w*\n/, ""))}</pre>`
    : escapeHtml(part).replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/\n/g, "<br>")).join("");
}
function saveLocal() {
  try { localStorage.setItem("cra-assistant-v1", JSON.stringify(
    { conversations: state.conversations, activeId: state.activeId })); } catch (_) {}
}
function loadLocal() {
  try {
    const saved = JSON.parse(localStorage.getItem("cra-assistant-v1") || "null");
    if (saved && Array.isArray(saved.conversations)) {
      state.conversations = saved.conversations; state.activeId = saved.activeId;
    }
  } catch (_) { state.conversations = []; }
}
const activeConversation = () => state.conversations.find((c) => c.id === state.activeId) || null;
function ensureConversation() {
  let c = activeConversation();
  if (!c) {
    c = { id: uid(), title: "محادثة جديدة", createdAt: nowIso(), messages: [] };
    state.conversations.unshift(c); state.activeId = c.id;
  }
  return c;
}
/* التمرير فقط قرب آخر الرسائل، فلا تتزحلق القراءة أثناء البث */
const nearBottom = () =>
  els.messages.scrollHeight - els.messages.scrollTop - els.messages.clientHeight < 140;
const scrollIfNear = (was) => { if (was) els.messages.scrollTop = els.messages.scrollHeight; };

function renderConversationList() {
  const q = els.searchInput.value.trim();
  const visible = state.conversations.filter((c) => !q || c.title.includes(q));
  els.emptyList.hidden = visible.length > 0;
  els.conversationList.replaceChildren(...visible.map((c) => {
    const row = document.createElement("div");
    row.className = "conversation-item" + (c.id === state.activeId ? " active" : "");
    const main = document.createElement("button");
    main.type = "button"; main.className = "conversation-main";
    main.innerHTML = `<span class="conversation-title">${escapeHtml(c.title)}</span>` +
      `<span class="conversation-date">${escapeHtml(formatTime(c.createdAt))}</span>`;
    main.addEventListener("click", () => { state.activeId = c.id; saveLocal(); renderAll(); closeSidebar(); });
    const del = document.createElement("button");
    del.type = "button"; del.className = "delete-btn"; del.textContent = "حذف";
    del.setAttribute("aria-label", `حذف محادثة ${c.title}`);
    del.addEventListener("click", () => {
      state.conversations = state.conversations.filter((x) => x.id !== c.id);
      if (state.activeId === c.id) state.activeId = state.conversations[0]?.id || null;
      saveLocal(); renderAll();
    });
    row.append(main, del);
    return row;
  }));
}
function messageRow(message) {
  const row = document.createElement("div");
  row.className = `message-row ${message.role}`;
  const bubble = document.createElement("div"); bubble.className = "bubble";
  const body = document.createElement("div"); body.innerHTML = renderRichText(message.content);
  const meta = document.createElement("div"); meta.className = "meta";
  meta.textContent = `${message.role === "user" ? "أنت" : "المساعد"} · ${formatTime(message.at)}`;
  bubble.append(body, meta); row.append(bubble);
  return row;
}
function renderMessages() {
  const c = activeConversation();
  const messages = c ? c.messages : [];
  els.activeTitle.textContent = c ? c.title : "محادثة جديدة";
  if (!messages.length) {
    const welcome = document.createElement("div");
    welcome.className = "welcome";
    welcome.innerHTML = "<h3>أهلًا بيك 👋</h3><p>اسألني أي حاجة بالعربي. أنا شغال دلوقتي في " +
      "الوضع التجريبي المحلي، وتسجيل الدخول بجوجل يفعّل حسابك ومحادثاتك على الخادم. " +
      "جرّب: «عرّف نفسك» أو «بطاقة موافقة».</p>";
    els.messages.replaceChildren(welcome);
    return;
  }
  const was = nearBottom();
  els.messages.replaceChildren(...messages.map(messageRow));
  scrollIfNear(was);
}
function renderApprovals() {
  els.approvals.hidden = state.approvals.length === 0;
  els.approvals.replaceChildren(...state.approvals.map((a) => {
    const card = document.createElement("article");
    card.className = "approval-card" + (a.decision ? " decided" : "");
    const title = document.createElement("h3"); title.textContent = a.title || "محتاج موافقتك الأول";
    const body = document.createElement("p"); body.textContent = a.description || a.action || "";
    card.append(title, body);
    if (a.decision) {
      const d = document.createElement("span"); d.className = "decision";
      d.textContent = a.decision === "approved" ? "✓ وافقت على الإجراء" : "✕ رفضت الإجراء، ولن يتم تنفيذه";
      card.append(d);
    } else {
      const actions = document.createElement("div"); actions.className = "approval-actions";
      [["approved", "موافقة", "approve-btn"], ["rejected", "رفض", "reject-btn"]].forEach(([decision, label, cls]) => {
        const b = document.createElement("button");
        b.type = "button"; b.className = cls; b.textContent = label;
        b.addEventListener("click", () => decideApproval(a, decision));
        actions.append(b);
      });
      card.append(actions);
    }
    return card;
  }));
}
async function decideApproval(approval, decision) {
  approval.decision = decision; renderApprovals();
  if (state.serverOnline && approval.id) {
    try {
      await fetch(`/api/approvals/${encodeURIComponent(approval.id)}/decision`, {
        method: "POST", credentials: "same-origin",
        headers: { "Content-Type": "application/json" }, body: JSON.stringify({ decision }),
      });
    } catch (_) {}
  }
  ensureConversation().messages.push({ role: "assistant", at: nowIso(), content:
    decision === "approved" ? "تمام، سجّلت موافقتك وهنفّذ الإجراء المطلوب."
                             : "تمام، سجّلت رفضك ومش هنفّذ الإجراء." });
  saveLocal(); renderMessages();
}
function maybeDemoApproval(text) {
  const sensitive = ["بطاقة موافقة", "احذف", "ابعت ايميل", "ابعت إيميل", "انشر", "اشتري"];
  if (!sensitive.some((w) => text.includes(w))) return;
  state.approvals.unshift({ id: null, decision: null, title: "محتاج موافقتك الأول",
    description: `طلبت إجراءً حساسًا: «${text}». لن يتم أي تنفيذ قبل موافقتك الصريحة هنا.` });
  renderApprovals();
}
function mockReply(text) {
  const rules = [
    [["السلام عليكم"], "وعليكم السلام ورحمة الله وبركاته، أهلًا بيك. أنا مساعدك التجريبي المحلي."],
    [["مرحب", "أهلا", "اهلا", "صباح الخير", "مساء الخير"],
      "أهلًا وسهلًا بيك! أنا شغال في الوضع التجريبي المحلي من غير أي مفتاح أو اتصال خارجي."],
    [["مين انت", "من أنت", "عرّف نفسك", "عرف نفسك"],
      "أنا مساعد ذكاء اصطناعي أصلي، ودي نسختي التجريبية المحلية. لما تسجّل بجوجل ويتوصل المزود الحقيقي هرد بذكاء كامل."],
    [["شكرا", "شكرًا"], "العفو، تحت أمرك في أي وقت."],
    [["نكتة", "ضحكني"], "مرة واحد اشترى ساعة ضد المية، لبسها ونزل يستحمى… الساعة فضلت شغالة، بس هو اللي اتأخر عن الشغل."],
    [["تقدر تعمل", "مساعدة", "ساعدني"],
      "أقدر أكلمك بالعربي، ألخّص كلامك، وأطلب موافقتك قبل أي إجراء حساس. جرّب تكتب «بطاقة موافقة»."],
  ];
  for (const [words, reply] of rules) if (words.some((w) => text.includes(w))) return reply;
  if (/[؟?]\s*$/.test(text)) {
    return `وصلني سؤالك عن «${text.replace(/[؟?]\s*$/, "")}». دي إجابة محلية ثابتة للتجربة، ` +
      "ولما يتوصل المزود الحقيقي هتكون الإجابة كاملة ومفصلة.";
  }
  const summary = text.length > 140 ? text.slice(0, 137) + "…" : text;
  return `تمام، وصلتني رسالتك: «${summary}». أنا في الوضع التجريبي المحلي، فده رد ثابت للتجربة.`;
}
async function fetchJson(url) {
  const r = await fetch(url, { credentials: "same-origin" });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}
function setConnection(online, label) {
  els.connectionStatus.className = "connection " + (online ? "online" : "offline");
  els.connectionText.textContent = label;
  els.modeBadge.textContent = online ? "متصل بالخادم" : "تجريبي محلي";
  els.modeBadge.classList.toggle("live", online);
  els.activeMeta.textContent = online
    ? "متصل بالخادم؛ ردودك من مزود الذكاء المُعدّ هناك"
    : "الوضع التجريبي المحلي يعمل حتى دون تسجيل دخول";
}
async function checkHealth() {
  if (!navigator.onLine) {
    state.serverOnline = false; setConnection(false, "لا يوجد اتصال بالإنترنت — الوضع المحلي"); return;
  }
  try {
    const health = await fetchJson("/api/health");
    state.serverOnline = true;
    setConnection(true, health.mock || health.provider === "mock"
      ? "متصل — مزود تجريبي على الخادم" : "متصل بالخادم");
  } catch (_) {
    state.serverOnline = false; setConnection(false, "الخادم غير متاح — الوضع التجريبي المحلي");
  }
}
async function loadUserAndApprovals() {
  try {
    const data = await fetchJson("/auth/me");
    const user = data.user || data;
    const name = user.display_name || user.name || user.email;
    if (!name) return;
    els.userName.textContent = name;
    els.userAvatar.textContent = name.trim().charAt(0);
    els.userRow.hidden = false; els.googleLoginBtn.hidden = true;
    const pending = await fetchJson("/api/approvals?status=pending");
    state.approvals = (pending.approvals || []).map((a) => ({
      id: a.id, title: "محتاج موافقتك الأول", action: a.action, decision: null }));
    renderApprovals();
  } catch (_) { /* غير مسجل: يبقى زر جوجل ظاهرًا */ }
}
/* قراءة بث SSE من الخادم مع تحديث نفس الفقاعة دون تحريكها */
async function readStream(response, onDelta) {
  const reader = response.body.getReader(), decoder = new TextDecoder();
  let buffer = "", full = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let split;
    while ((split = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, split); buffer = buffer.slice(split + 2);
      const data = block.split("\n").filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trim()).join("\n");
      if (!data || data === "[DONE]") continue;
      try {
        const parsed = JSON.parse(data);
        const delta = parsed.delta || parsed.content || parsed.choices?.[0]?.delta?.content || "";
        if (delta) { full += delta; onDelta(full); }
        if (parsed.approval) { state.approvals.unshift(parsed.approval); renderApprovals(); }
      } catch (_) {}
    }
  }
  return full;
}
async function askServer(conversation, history, onDelta) {
  const response = await fetch("/api/chat", {
    method: "POST", credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ conversation_id: conversation.id,
      messages: history.map(({ role, content }) => ({ role, content })) }),
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  if ((response.headers.get("content-type") || "").includes("text/event-stream") && response.body) {
    return readStream(response, onDelta);
  }
  const data = await response.json();
  if (data.approval) { state.approvals.unshift(data.approval); renderApprovals(); }
  if (data.conversation_id) conversation.id = data.conversation_id;
  return data.content || data.reply || data.message?.content || "";
}
async function sendMessage(text) {
  const conversation = ensureConversation();
  conversation.messages.push({ role: "user", content: text, at: nowIso() });
  if (conversation.messages.filter((m) => m.role === "user").length === 1) {
    conversation.title = text.length > 42 ? text.slice(0, 42) + "…" : text;
  }
  const history = [...conversation.messages];
  const pending = { role: "assistant", content: "جارٍ الكتابة…", at: nowIso() };
  conversation.messages.push(pending);
  saveLocal(); renderConversationList(); renderMessages(); scrollIfNear(true);
  state.sending = true; els.sendBtn.disabled = true; els.sendBtn.textContent = "…";
  const updatePending = (content) => {
    pending.content = content;
    const bodies = els.messages.querySelectorAll(".message-row.assistant .bubble > div:first-child");
    const last = bodies[bodies.length - 1];
    if (last) last.innerHTML = renderRichText(content);
    scrollIfNear(nearBottom());
  };
  try {
    let reply = "";
    if (state.serverOnline) {
      try { reply = await askServer(conversation, history, updatePending); }
      catch (_) { /* لا نقطة محادثة على الخادم بعد: نكمل محليًا */ }
    }
    if (!reply) {
      reply = mockReply(text);
      const words = reply.split(" ");
      let shown = "";
      for (let i = 0; i < words.length; i += 3) {
        shown += (shown ? " " : "") + words.slice(i, i + 3).join(" ");
        updatePending(shown);
        await new Promise((resolve) => setTimeout(resolve, 45));
      }
    }
    pending.content = reply;
    maybeDemoApproval(text);
  } catch (_) {
    pending.content = "حصلت مشكلة أثناء الرد. جرّب تاني بعد شوية.";
  } finally {
    pending.at = nowIso(); state.sending = false;
    els.sendBtn.disabled = false; els.sendBtn.textContent = "إرسال";
    saveLocal(); renderMessages(); els.messageInput.focus();
  }
}
function renderAll() { renderConversationList(); renderMessages(); renderApprovals(); }
function closeSidebar() { els.sidebar.classList.remove("open"); els.scrim.hidden = true; }
els.menuBtn.addEventListener("click", () => { els.sidebar.classList.add("open"); els.scrim.hidden = false; });
els.scrim.addEventListener("click", closeSidebar);
els.newChatBtn.addEventListener("click", () => {
  const c = { id: uid(), title: "محادثة جديدة", createdAt: nowIso(), messages: [] };
  state.conversations.unshift(c); state.activeId = c.id;
  saveLocal(); renderAll(); closeSidebar(); els.messageInput.focus();
});
els.searchInput.addEventListener("input", renderConversationList);
els.composer.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = els.messageInput.value.trim();
  if (!text || state.sending) return;
  els.messageInput.value = ""; els.messageInput.style.height = "auto";
  sendMessage(text);
});
els.messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); els.composer.requestSubmit(); }
});
els.messageInput.addEventListener("input", () => {
  els.messageInput.style.height = "auto";
  els.messageInput.style.height = Math.min(els.messageInput.scrollHeight, 160) + "px";
});
els.logoutBtn.addEventListener("click", async () => {
  try { await fetch("/auth/logout", { method: "POST", credentials: "same-origin" }); } catch (_) {}
  els.userRow.hidden = true; els.googleLoginBtn.hidden = false;
});
window.addEventListener("online", checkHealth);
window.addEventListener("offline", checkHealth);
loadLocal();
if (!state.conversations.length) ensureConversation();
if (!activeConversation()) state.activeId = state.conversations[0].id;
renderAll(); checkHealth(); loadUserAndApprovals();
setInterval(checkHealth, 30000);
els.messageInput.focus();
