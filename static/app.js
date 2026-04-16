const WEBHOOK_STORAGE_KEY = "feishuWebhookPresets";

const state = { config: null, latestAnalysis: null, latestMeta: null, library: [], agentSessions: [], activeAgentSessionId: null, webhookPresets: [] };

const el = {
  actionItems: document.getElementById("actionItems"),
  agentCommand: document.getElementById("agentCommand"),
  agentMessageBox: document.getElementById("agentMessageBox"),
  agentSessionDetail: document.getElementById("agentSessionDetail"),
  agentSessionDetailEmpty: document.getElementById("agentSessionDetailEmpty"),
  agentSessions: document.getElementById("agentSessions"),
  agentSessionsEmpty: document.getElementById("agentSessionsEmpty"),
  analyzeBtn: document.getElementById("analyzeBtn"),
  analyzeForm: document.getElementById("analyzeForm"),
  answerTags: document.getElementById("answerTags"),
  answerText: document.getElementById("answerText"),
  askBtn: document.getElementById("askBtn"),
  citations: document.getElementById("citations"),
  clearLibraryBtn: document.getElementById("clearLibraryBtn"),
  clearAgentSessionsBtn: document.getElementById("clearAgentSessionsBtn"),
  configStatus: document.getElementById("configStatus"),
  documentTitle: document.getElementById("documentTitle"),
  emptyState: document.getElementById("emptyState"),
  exportCsvBtn: document.getElementById("exportCsvBtn"),
  exportLibraryCsvBtn: document.getElementById("exportLibraryCsvBtn"),
  fileField: document.getElementById("fileField"),
  fileFieldHint: document.getElementById("fileFieldHint"),
  fileFieldLabel: document.getElementById("fileFieldLabel"),
  followUps: document.getElementById("followUps"),
  heroAbout: document.getElementById("heroAbout"),
  heroFeatures: document.getElementById("heroFeatures"),
  inputMode: document.getElementById("inputMode"),
  keywords: document.getElementById("keywords"),
  libraryCount: document.getElementById("libraryCount"),
  libraryEmpty: document.getElementById("libraryEmpty"),
  libraryList: document.getElementById("libraryList"),
  libraryMessageBox: document.getElementById("libraryMessageBox"),
  librarySelectionCount: document.getElementById("librarySelectionCount"),
  loadingState: document.getElementById("loadingState"),
  messageBox: document.getElementById("messageBox"),
  model: document.getElementById("model"),
  provider: document.getElementById("provider"),
  pushBtn: document.getElementById("pushBtn"),
  runAgentBtn: document.getElementById("runAgentBtn"),
  qaEmpty: document.getElementById("qaEmpty"),
  qaResult: document.getElementById("qaResult"),
  questionInput: document.getElementById("questionInput"),
  resultMeta: document.getElementById("resultMeta"),
  resultView: document.getElementById("resultView"),
  reviewQuestions: document.getElementById("reviewQuestions"),
  saveDocBtn: document.getElementById("saveDocBtn"),
  settingsAccordion: document.getElementById("settingsAccordion"),
  sourceUrl: document.getElementById("sourceUrl"),
  summary: document.getElementById("summary"),
  structuredActionItems: document.getElementById("structuredActionItems"),
  tags: document.getElementById("tags"),
  template: document.getElementById("template"),
  textContent: document.getElementById("textContent"),
  textField: document.getElementById("textField"),
  uploadFile: document.getElementById("uploadFile"),
  urlField: document.getElementById("urlField"),
  webhookAddBtn: document.getElementById("webhookAddBtn"),
  webhookAlias: document.getElementById("webhookAlias"),
  webhookCancelBtn: document.getElementById("webhookCancelBtn"),
  webhookEditor: document.getElementById("webhookEditor"),
  webhookMenu: document.getElementById("webhookMenu"),
  webhookOptions: document.getElementById("webhookOptions"),
  webhookSaveBtn: document.getElementById("webhookSaveBtn"),
  webhookToggle: document.getElementById("webhookToggle"),
  webhookUrl: document.getElementById("webhookUrl"),
};

function showMessage(text, type = "info", target = "main") {
  const box = target === "library"
    ? el.libraryMessageBox
    : target === "agent"
      ? el.agentMessageBox
      : el.messageBox;
  box.textContent = text;
  box.className = `message ${type}`;
  box.classList.remove("hidden");
  box.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function clearMessage() {
  el.messageBox.className = "message hidden";
  el.messageBox.textContent = "";
  if (el.libraryMessageBox) {
    el.libraryMessageBox.className = "message hidden";
    el.libraryMessageBox.textContent = "";
  }
  if (el.agentMessageBox) {
    el.agentMessageBox.className = "message hidden";
    el.agentMessageBox.textContent = "";
  }
}

function renderChips(container, items = []) {
  container.innerHTML = "";
  items.forEach((item) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = item;
    container.appendChild(chip);
  });
}

function renderList(container, items = []) {
  container.innerHTML = "";
  items.forEach((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    container.appendChild(li);
  });
}

function renderStructuredActions(container, items = []) {
  container.innerHTML = "";
  items.forEach((item) => {
    const card = document.createElement("div");
    card.className = "structured-item";
    card.innerHTML = `
      <div class="structured-grid">
        <div><span class="structured-label">负责人</span><strong>${item.owner || "未识别"}</strong></div>
        <div><span class="structured-label">截止时间</span><strong>${item.deadline || "未注明"}</strong></div>
      </div>
      <div class="structured-task">
        <span class="structured-label">任务</span>
        <p>${item.task || item.raw_text || ""}</p>
      </div>
      <div class="structured-raw">
        <span class="structured-label">原文</span>
        <p>${item.raw_text || ""}</p>
      </div>
    `;
    container.appendChild(card);
  });
}

function csvEscape(value) {
  const text = String(value ?? "");
  return `"${text.replace(/"/g, '""')}"`;
}

function downloadCsv(filename, rows) {
  const csvText = "\uFEFF" + rows.map((row) => row.map(csvEscape).join(",")).join("\n");
  const blob = new Blob([csvText], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

function buildCsvFilename() {
  const title = (el.documentTitle.value.trim() || "action-items")
    .replace(/[\\/:*?"<>|]/g, "-")
    .replace(/\s+/g, "-")
    .slice(0, 50);
  const timestamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
  return `${title}-${timestamp}.csv`;
}

function buildLibraryCsvFilename() {
  const timestamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
  return `knowledge-library-action-items-${timestamp}.csv`;
}

function currentPayload() {
  return {
    title: el.documentTitle.value.trim(),
    provider: el.provider.value,
    model: el.model.value.trim(),
    template: el.template.value,
    apiKey: document.getElementById("apiKey").value.trim(),
    inputMode: el.inputMode.value,
    latestAnalysis: state.latestAnalysis,
    textContent: el.textContent.value.trim(),
    selectedDocumentIds: selectedDocumentIds(),
    sourceUrl: el.sourceUrl.value.trim(),
    webhookUrl: el.webhookUrl.value.trim(),
  };
}

function usesFileUpload(mode = el.inputMode.value) {
  return mode === "document" || mode === "audio";
}

function appendFormValue(formData, key, value) {
  if (value === undefined || value === null) return;
  if (Array.isArray(value) || (typeof value === "object" && !(value instanceof File))) {
    formData.append(key, JSON.stringify(value));
    return;
  }
  formData.append(key, String(value));
}

function buildRequestInit(extra = {}) {
  const payload = { ...currentPayload(), ...extra };
  if (!usesFileUpload(payload.inputMode)) {
    return {
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    };
  }
  const file = el.uploadFile?.files?.[0];
  if (!file) {
    throw new Error(payload.inputMode === "audio" ? "Please choose an audio file first." : "Please choose a document file first.");
  }
  const formData = new FormData();
  Object.entries(payload).forEach(([key, value]) => appendFormValue(formData, key, value));
  formData.append("file", file);
  return { body: formData };
}

function setMode(mode) {
  el.inputMode.value = mode;
  document.querySelectorAll(".mode-btn").forEach((button) => {
    button.classList.toggle("active", button.dataset.mode === mode);
  });
  el.textField.classList.toggle("hidden", mode !== "text");
  el.urlField.classList.toggle("hidden", mode !== "url");
  if (el.fileField) {
    const isFileMode = usesFileUpload(mode);
    el.fileField.classList.toggle("hidden", !isFileMode);
    if (isFileMode && el.fileFieldLabel && el.fileFieldHint && el.uploadFile) {
      if (mode === "audio") {
        el.fileFieldLabel.textContent = "Audio File";
        el.fileFieldHint.textContent = "Supports mp3, wav, m4a, ogg, webm, mp4, flac, aac and similar audio formats.";
        el.uploadFile.accept = ".mp3,.wav,.m4a,.ogg,.webm,.mp4,.mpeg,.mpga,.flac,.aac,audio/*";
      } else {
        el.fileFieldLabel.textContent = "Document File";
        el.fileFieldHint.textContent = "Supports txt, md, csv, json, html, pdf, docx.";
        el.uploadFile.accept = ".txt,.md,.markdown,.csv,.json,.html,.htm,.pdf,.docx,text/*,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document";
      }
    }
  }
}

function setHeroPanel(panel) {
  const tabs = document.querySelectorAll(".hero-tab");
  if (!tabs.length || !el.heroFeatures) {
    return;
  }
  const activeButton = [...tabs].find((button) => button.classList.contains("active"));
  const shouldCollapse = panel && activeButton?.dataset.heroPanel === panel;
  const activePanel = shouldCollapse ? null : panel;
  tabs.forEach((button) => {
    button.classList.toggle("active", button.dataset.heroPanel === activePanel);
  });
  el.heroFeatures.classList.toggle("hidden", activePanel !== "features");
  if (el.heroAbout) {
    el.heroAbout.classList.toggle("hidden", activePanel !== "about");
  }
}

function loadWebhookPresets() {
  try {
    const raw = window.localStorage.getItem(WEBHOOK_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    state.webhookPresets = Array.isArray(parsed)
      ? parsed
        .map((item) => {
          if (typeof item === "string") {
            return { id: item, label: formatWebhookLabel(item), url: item };
          }
          if (item?.url) {
            return {
              id: item.id || item.url,
              label: item.label || formatWebhookLabel(item.url),
              url: item.url,
            };
          }
          return null;
        })
        .filter((item) => item?.url)
      : [];
  } catch {
    state.webhookPresets = [];
  }
}

function persistWebhookPresets() {
  try {
    window.localStorage.setItem(WEBHOOK_STORAGE_KEY, JSON.stringify(state.webhookPresets));
  } catch {
    // ignore storage failures and keep the current session usable
  }
}

function renderWebhookPresets() {
  if (!el.webhookOptions) {
    return;
  }
  el.webhookOptions.innerHTML = "";
  if (!state.webhookPresets.length) {
    const empty = document.createElement("div");
    empty.className = "webhook-empty";
    empty.textContent = "还没有保存的 Webhook 地址。";
    el.webhookOptions.appendChild(empty);
    return;
  }
  state.webhookPresets.forEach((item) => {
    const row = document.createElement("div");
    row.className = "webhook-option";
    const main = document.createElement("button");
    main.type = "button";
    main.className = "webhook-option-main";
    main.innerHTML = `<strong>${item.label}</strong>`;
    main.addEventListener("click", () => {
      el.webhookUrl.value = item.url;
      hideWebhookEditor();
      toggleWebhookMenu(false);
    });
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "webhook-delete";
    remove.textContent = "×";
    remove.addEventListener("click", (event) => {
      event.stopPropagation();
      removeWebhookPreset(item.id);
    });
    row.appendChild(main);
    row.appendChild(remove);
    el.webhookOptions.appendChild(row);
  });
}

function formatWebhookLabel(url) {
  try {
    const parsed = new URL(url);
    return `${parsed.hostname.replace("www.", "")} / ${parsed.pathname.split("/").filter(Boolean).slice(-1)[0] || "hook"}`;
  } catch {
    return url.length > 42 ? `${url.slice(0, 42)}...` : url;
  }
}

function toggleWebhookMenu(forceOpen) {
  if (!el.webhookMenu) {
    return;
  }
  const nextOpen = typeof forceOpen === "boolean" ? forceOpen : el.webhookMenu.classList.contains("hidden");
  el.webhookMenu.classList.toggle("hidden", !nextOpen);
  if (!nextOpen) {
    hideWebhookEditor();
  }
}

function syncWebhookAddState() {
  if (!el.webhookAddBtn) {
    return;
  }
  const url = el.webhookUrl.value.trim();
  const exists = state.webhookPresets.some((item) => item.url === url);
  el.webhookAddBtn.disabled = !url || exists;
  el.webhookAddBtn.textContent = exists ? "该地址已保存" : "新增地址";
}

function showWebhookEditor() {
  if (!el.webhookEditor || !el.webhookAlias) {
    return;
  }
  el.webhookEditor.classList.remove("hidden");
  el.webhookAlias.value = "";
  el.webhookAlias.focus();
}

function hideWebhookEditor() {
  if (!el.webhookEditor || !el.webhookAlias) {
    return;
  }
  el.webhookEditor.classList.add("hidden");
  el.webhookAlias.value = "";
}

function removeWebhookPreset(id) {
  state.webhookPresets = state.webhookPresets.filter((item) => item.id !== id);
  persistWebhookPresets();
  renderWebhookPresets();
  syncWebhookAddState();
}

function saveWebhookPreset() {
  const url = el.webhookUrl.value.trim();
  if (!url) {
    showMessage("请先输入一个 Webhook 地址。", "error");
    return;
  }
  const label = el.webhookAlias?.value.trim();
  if (!label) {
    showMessage("请先填写一个地址名称。", "error");
    return;
  }
  if (!state.webhookPresets.some((item) => item.url === url)) {
    state.webhookPresets = [
      { id: `${Date.now()}-${Math.random().toString(16).slice(2, 8)}`, label, url },
      ...state.webhookPresets.filter((item) => item.url !== url),
    ];
  }
  persistWebhookPresets();
  renderWebhookPresets();
  syncWebhookAddState();
  hideWebhookEditor();
  showMessage(`已保存 Webhook：${label}`, "success");
}

function syncModel() {
  const defaults = state.config?.default_models || {};
  el.model.value = defaults[el.provider.value] || "";
  document.getElementById("apiKey").disabled = el.provider.value === "mock";
  if (el.provider.value === "mock") {
    document.getElementById("apiKey").value = "";
  }
}

function setBusy(target, busy) {
  target.disabled = busy;
  if (target === el.analyzeBtn) {
    el.loadingState.classList.toggle("hidden", !busy);
  }
}

function collapseSettingsAccordion() {
  if (el.settingsAccordion) {
    el.settingsAccordion.open = false;
  }
}

async function fetchConfig() {
  const response = await fetch("/api/config");
  if (!response.ok) throw new Error("读取配置失败");
  state.config = await response.json();
  syncModel();
  const configured = state.config.providers?.openai?.configured || state.config.providers?.gemini?.configured;
  el.configStatus.textContent = configured ? "已检测到环境变量" : "未配置 API Key";
  el.configStatus.className = configured ? "badge good" : "badge neutral";
}

async function fetchLibrary() {
  const response = await fetch("/api/library");
  if (!response.ok) throw new Error("读取知识库失败");
  const data = await response.json();
  state.library = data.documents || [];
  renderLibrary();
}

async function fetchAgentSessions() {
  const response = await fetch("/api/agent/sessions");
  if (!response.ok) throw new Error("读取 Agent 轨迹失败");
  const data = await response.json();
  state.agentSessions = data.sessions || [];
  renderAgentSessions();
  renderAgentSessionDetail(null);
}

function renderAgentSessions() {
  el.agentSessions.innerHTML = "";
  if (!state.agentSessions.length) {
    el.agentSessions.classList.add("hidden");
    el.agentSessionsEmpty.classList.remove("hidden");
    return;
  }
  el.agentSessions.classList.remove("hidden");
  el.agentSessionsEmpty.classList.add("hidden");
  state.agentSessions.slice(0, 8).forEach((session) => {
    const card = document.createElement("article");
    card.className = "agent-session-card";
    const summary = session.summary || session.command || "已完成一次 Agent 执行。";
    card.innerHTML = `
      <div class="agent-session-meta">
        <span>${session.created_at || ""}</span>
        <span>${session.provider || "mock"}</span>
        <span>${session.route_source || "route"}</span>
        <span>${session.kind || "done"}</span>
      </div>
      <p class="agent-session-command">${session.command || ""}</p>
      <p class="agent-session-summary">${session.summary || "已完成一次 Agent 执行。"}</p>
      ${steps ? `<div class="agent-session-steps">工具链：${steps}</div>` : ""}
    `;
    el.agentSessions.appendChild(card);
  });
}

async function fetchAgentSessionDetail(sessionId) {
  const response = await fetch(`/api/agent/sessions/${sessionId}`);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "读取 Agent 轨迹详情失败");
  renderAgentSessionDetail(data.session);
}

function renderAgentSessionDetail(session) {
  el.agentSessionDetail.innerHTML = "";
  if (!session) {
    el.agentSessionDetail.classList.add("hidden");
    el.agentSessionDetailEmpty.classList.remove("hidden");
    return;
  }
  el.agentSessionDetail.classList.remove("hidden");
  el.agentSessionDetailEmpty.classList.add("hidden");
  const stepCards = (session.steps || []).map((step, index) => `
    <article class="agent-step-card">
      <strong>Step ${index + 1} · ${step.tool || "unknown"} · ${step.kind || "done"}</strong>
      ${step.args && Object.keys(step.args).length ? `<p>参数：${Object.entries(step.args).map(([key, value]) => `${key}=${value}`).join(" / ")}</p>` : ""}
      <p>${step.result_summary || "该步骤已执行。"}</p>
    </article>
  `).join("");
  el.agentSessionDetail.innerHTML = `
    <h4>执行详情</h4>
    <div class="agent-session-detail-meta">
      <span>${session.created_at || ""}</span>
      <span>${session.provider || "mock"}</span>
      <span>${session.model || ""}</span>
      <span>${session.route_source || "route"}</span>
      <span>${session.template || ""}</span>
      <span>${session.input_mode || ""}</span>
    </div>
    <p class="agent-session-command">${session.command || ""}</p>
    <p class="agent-session-summary">${session.summary || "已完成一次 Agent 执行。"}</p>
    <div class="agent-step-list">${stepCards || "<p class=\"agent-session-summary\">这次执行没有记录到步骤。</p>"}</div>
  `;
}

function renderAnalysis(analysis, meta) {
  state.latestAnalysis = analysis;
  state.latestMeta = meta;
  el.summary.textContent = analysis.summary;
  renderChips(el.keywords, analysis.keywords);
  renderChips(el.tags, analysis.tags);
  renderList(el.actionItems, analysis.action_items);
  renderStructuredActions(el.structuredActionItems, analysis.structured_action_items || []);
  renderList(el.reviewQuestions, analysis.review_questions);
  renderList(el.followUps, analysis.follow_ups);
  el.emptyState.classList.add("hidden");
  el.resultView.classList.remove("hidden");
  el.pushBtn.disabled = false;
  el.exportCsvBtn.disabled = false;
  const extraMeta = meta.sourceFileName ? ` / ${meta.sourceFileName}` : "";
  el.resultMeta.textContent = `${meta.provider} / ${meta.model} / ${meta.sourceChars} 字符${extraMeta}`;
  el.resultMeta.className = "badge info";
  el.resultMeta.classList.remove("hidden");
}

function exportCsv() {
  clearMessage();
  collapseSettingsAccordion();
  if (!state.latestAnalysis) {
    showMessage("请先生成分析结果。", "error");
    return;
  }

  const structured = state.latestAnalysis.structured_action_items || [];
  if (!structured.length) {
    showMessage("当前结果里没有可导出的结构化行动项。", "error");
    return;
  }

  const sourceTitle = el.documentTitle.value.trim() || "未命名文档";
  const template = el.template.value;
  const provider = state.latestMeta?.provider || el.provider.value;
  const model = state.latestMeta?.model || el.model.value.trim();
  const rows = [
    ["owner", "task", "deadline", "raw_text", "source_title", "template", "provider", "model"],
    ...structured.map((item) => [
      item.owner || "",
      item.task || "",
      item.deadline || "",
      item.raw_text || "",
      sourceTitle,
      template,
      provider,
      model,
    ]),
  ];

  downloadCsv(buildCsvFilename(), rows);
  showMessage("结构化行动项已导出为 CSV。", "success");
}

function selectedDocumentIds() {
  return [...document.querySelectorAll(".doc-check:checked")].map((item) => item.value);
}

function updateLibrarySelectionState() {
  const selectedCount = selectedDocumentIds().length;
  el.librarySelectionCount.textContent = `已选 ${selectedCount} 篇`;
  el.exportLibraryCsvBtn.disabled = state.library.length === 0 || selectedCount === 0;
  if (state.library.length > 0 && selectedCount === 0) {
    showMessage("请先勾选至少一篇文档。", "error", "library");
  } else if (el.libraryMessageBox && !el.libraryMessageBox.classList.contains("hidden")) {
    el.libraryMessageBox.className = "message hidden";
    el.libraryMessageBox.textContent = "";
  }
}

function upsertLibraryDocument(doc) {
  if (!doc || !doc.id) {
    return;
  }
  state.library = [doc, ...state.library.filter((item) => item.id !== doc.id)];
  renderLibrary();
}

function renderLibrary() {
  el.libraryCount.textContent = `${state.library.length} 篇文档`;
  el.clearLibraryBtn.disabled = state.library.length === 0;
  if (!state.library.length) {
    el.librarySelectionCount.textContent = "已选 0 篇";
    el.exportLibraryCsvBtn.disabled = true;
    el.libraryEmpty.classList.remove("hidden");
    el.libraryList.classList.add("hidden");
    el.libraryList.innerHTML = "";
    return;
  }
  el.libraryEmpty.classList.add("hidden");
  el.libraryList.classList.remove("hidden");
  el.libraryList.innerHTML = "";

  state.library.forEach((doc) => {
    const card = document.createElement("article");
    card.className = "doc-card";
    card.innerHTML = `
      <div class="doc-top">
        <label class="doc-select"><input class="doc-check" type="checkbox" value="${doc.id}" checked /> <span>${doc.title}</span></label>
        <button type="button" class="ghost-btn danger" data-delete="${doc.id}">删除</button>
      </div>
      <p class="doc-summary">${doc.summary || doc.preview || ""}</p>
      <div class="doc-meta">${doc.charCount} 字符 · ${doc.template} · ${doc.analysisProvider}</div>
      <div class="chip-row mini"></div>
    `;
    const chipRow = card.querySelector(".chip-row");
    (doc.tags || []).forEach((tag) => {
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.textContent = tag;
      chipRow.appendChild(chip);
    });
    card.querySelector(".doc-check").addEventListener("change", updateLibrarySelectionState);
    card.querySelector("[data-delete]").addEventListener("click", () => deleteDocument(doc.id));
    el.libraryList.appendChild(card);
  });
  updateLibrarySelectionState();
}

function renderAnswer(result, meta) {
  el.answerText.textContent = `${result.answer}\n\n置信度：${Math.round((result.confidence || 0) * 100)}% · 使用 ${meta.providerUsed}`;
  renderChips(el.answerTags, result.related_tags || []);
  el.citations.innerHTML = "";
  (result.citations || []).forEach((item) => {
    const block = document.createElement("div");
    block.className = "citation";
    block.innerHTML = `<strong>${item.title || "未命名文档"}</strong><p>${item.snippet || ""}</p>`;
    el.citations.appendChild(block);
  });
  el.qaEmpty.classList.add("hidden");
  el.qaResult.classList.remove("hidden");
}

async function analyze(event) {
  event.preventDefault();
  clearMessage();
  collapseSettingsAccordion();
  setBusy(el.analyzeBtn, true);
  try {
    const requestInit = buildRequestInit();
    const response = await fetch("/api/analyze", {
      method: "POST",
      ...requestInit,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "整理失败");
    renderAnalysis(data.analysis, data.meta);
    showMessage("内容整理完成，可以继续推送到飞书或加入知识库。", "success");
  } catch (error) {
    showMessage(error.message, "error");
  } finally {
    setBusy(el.analyzeBtn, false);
  }
}

async function saveDocument() {
  clearMessage();
  collapseSettingsAccordion();
  setBusy(el.saveDocBtn, true);
  try {
    const requestInit = buildRequestInit({
      reuseLatestAnalysis: Boolean(state.latestAnalysis),
    });
    const response = await fetch("/api/library/documents", {
      method: "POST",
      ...requestInit,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "加入知识库失败");
    upsertLibraryDocument(data.document);
    const modeNote = data.meta.providerUsed !== data.meta.requestedProvider ? "，未检测到 API Key，已自动用本地模式入库" : "";
    showMessage(`已加入知识库：${data.document.title}${modeNote}`, "success");
  } catch (error) {
    showMessage(error.message, "error");
  } finally {
    setBusy(el.saveDocBtn, false);
  }
}

async function pushToFeishu() {
  clearMessage();
  if (!state.latestAnalysis) return showMessage("请先生成分析结果。", "error");
  if (!el.webhookUrl.value.trim()) return showMessage("请先填写飞书机器人 Webhook。", "error");
  el.pushBtn.disabled = true;
  try {
    const response = await fetch("/api/push-feishu", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        webhookUrl: el.webhookUrl.value.trim(),
        title: "飞书知识助手",
        analysis: state.latestAnalysis,
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "推送失败");
    showMessage("已推送到飞书机器人。", "success");
  } catch (error) {
    showMessage(error.message, "error");
  } finally {
    el.pushBtn.disabled = false;
  }
}

async function askQuestion() {
  clearMessage();
  if (!state.library.length) return showMessage("请先加入至少一篇文档到知识库。", "error", "library");
  if (!el.questionInput.value.trim()) return showMessage("请输入问题。", "error", "library");
  setBusy(el.askBtn, true);
  try {
    const response = await fetch("/api/library/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        provider: el.provider.value,
        model: el.model.value.trim(),
        apiKey: document.getElementById("apiKey").value.trim(),
        question: el.questionInput.value.trim(),
        selectedDocumentIds: selectedDocumentIds(),
      }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "问答失败");
    renderAnswer(data.result, data.meta);
    showMessage("知识库问答完成。", "success", "library");
  } catch (error) {
    showMessage(error.message, "error", "library");
  } finally {
    setBusy(el.askBtn, false);
  }
}

async function deleteDocument(id) {
  clearMessage();
  const response = await fetch(`/api/library/documents/${id}`, { method: "DELETE" });
  const data = await response.json();
  if (!response.ok) return showMessage(data.error || "删除失败", "error", "library");
  await fetchLibrary();
  showMessage("已删除文档。", "success", "library");
}

async function clearLibrary() {
  clearMessage();
  const response = await fetch("/api/library/reset", { method: "POST" });
  const data = await response.json();
  if (!response.ok) return showMessage(data.error || "清空失败", "error", "library");
  await fetchLibrary();
  el.qaResult.classList.add("hidden");
  el.qaEmpty.classList.remove("hidden");
  showMessage("知识库已清空。", "success", "library");
}

async function clearAgentSessions() {
  clearMessage();
  const response = await fetch("/api/agent/sessions/reset", { method: "POST" });
  const data = await response.json();
  if (!response.ok) return showMessage(data.error || "清空 Agent 轨迹失败", "error", "agent");
  await fetchAgentSessions();
  showMessage("已清空 Agent 轨迹。", "success", "agent");
}

async function exportLibraryCsv() {
  clearMessage();
  if (!state.library.length) {
    showMessage("知识库里还没有文档。", "error", "library");
    return;
  }
  const selectedIds = selectedDocumentIds();
  if (!selectedIds.length) {
    showMessage("请先勾选至少一篇文档。", "error", "library");
    return;
  }
  el.exportLibraryCsvBtn.disabled = true;
  try {
    const response = await fetch("/api/library/action-items/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ selectedDocumentIds: selectedIds }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "批量导出失败");
    if (!data.rows || data.rows.length <= 1) {
      throw new Error("当前勾选文档里暂时没有可导出的行动项。");
    }
    downloadCsv(buildLibraryCsvFilename(), data.rows);
    showMessage(`已导出 ${data.meta.documentCount} 篇勾选文档中的 ${data.meta.actionItemCount} 条行动项。`, "success", "library");
  } catch (error) {
    showMessage(error.message, "error", "library");
  } finally {
    updateLibrarySelectionState();
  }
}

async function runAgent() {
  clearMessage();
  const command = el.agentCommand.value.trim();
  if (!command) {
    showMessage("请输入一条 Agent 指令。", "error", "agent");
    return;
  }
  setBusy(el.runAgentBtn, true);
  let hideAgentSuccessMessage = false;
  try {
    const requestInit = buildRequestInit({
      command,
      analysis: state.latestAnalysis,
    });
    const response = await fetch("/api/agent/execute", {
      method: "POST",
      ...requestInit,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Agent 执行失败");
    hideAgentSuccessMessage = true;
    await fetchAgentSessions();

    const routeInfo = `工具：${data.route?.tool || "unknown"} · 来源：${data.route?.source || "unknown"}`;
    const workflowInfo = data.workflow?.executedSteps?.length
      ? ` · 工具链：${data.workflow.executedSteps.map((step) => step.tool).join(" -> ")}`
      : "";
    if (data.kind === "analysis") {
      renderAnalysis(data.payload.analysis, data.payload.meta);
      showMessage(`${routeInfo}${workflowInfo}。已完成内容整理。`, "success", "agent");
      return;
    }
    if (data.kind === "document_saved") {
      await fetchLibrary();
      showMessage(`${routeInfo}${workflowInfo}。已加入知识库：${data.payload.document.title}`, "success", "agent");
      return;
    }
    if (data.kind === "knowledge_answer") {
      renderAnswer(data.payload.result, data.payload.meta);
      showMessage(`${routeInfo}${workflowInfo}。已完成知识库问答。`, "success", "agent");
      return;
    }
    if (data.kind === "export_csv") {
      downloadCsv(data.filename || buildLibraryCsvFilename(), data.payload.rows);
      showMessage(`${routeInfo}${workflowInfo}。已导出 ${data.payload.meta.actionItemCount} 条行动项。`, "success", "agent");
      return;
    }
    if (data.kind === "feishu_push") {
      showMessage(`${routeInfo}${workflowInfo}。已推送到飞书。`, "success", "agent");
      return;
    }
    showMessage(`${routeInfo}${workflowInfo}。执行完成。`, "success", "agent");
  } catch (error) {
    showMessage(error.message, "error", "agent");
  } finally {
    if (hideAgentSuccessMessage) {
      el.agentMessageBox.className = "message hidden";
      el.agentMessageBox.textContent = "";
    }
    setBusy(el.runAgentBtn, false);
  }
}

document.querySelectorAll(".mode-btn").forEach((button) => button.addEventListener("click", () => setMode(button.dataset.mode)));
document.querySelectorAll(".hero-tab").forEach((button) => button.addEventListener("click", () => setHeroPanel(button.dataset.heroPanel)));
el.provider.addEventListener("change", syncModel);
el.analyzeForm.addEventListener("submit", analyze);
el.saveDocBtn.addEventListener("click", saveDocument);
el.exportCsvBtn.addEventListener("click", exportCsv);
el.exportLibraryCsvBtn.addEventListener("click", exportLibraryCsv);
el.pushBtn.addEventListener("click", pushToFeishu);
if (el.webhookUrl) {
  el.webhookUrl.addEventListener("input", syncWebhookAddState);
  el.webhookUrl.addEventListener("focus", () => toggleWebhookMenu(true));
  el.webhookUrl.addEventListener("click", (event) => event.stopPropagation());
}
if (el.webhookToggle) {
  el.webhookToggle.addEventListener("click", (event) => {
    event.stopPropagation();
    toggleWebhookMenu();
  });
}
if (el.webhookMenu) {
  el.webhookMenu.addEventListener("click", (event) => event.stopPropagation());
}
if (el.webhookAddBtn) {
  el.webhookAddBtn.addEventListener("click", () => {
    if (!el.webhookAddBtn.disabled) {
      showWebhookEditor();
    }
  });
}
if (el.webhookSaveBtn) {
  el.webhookSaveBtn.addEventListener("click", saveWebhookPreset);
}
if (el.webhookCancelBtn) {
  el.webhookCancelBtn.addEventListener("click", hideWebhookEditor);
}
document.addEventListener("click", () => toggleWebhookMenu(false));
el.askBtn.addEventListener("click", askQuestion);
el.clearLibraryBtn.addEventListener("click", clearLibrary);
el.clearAgentSessionsBtn.addEventListener("click", clearAgentSessions);
el.runAgentBtn.addEventListener("click", runAgent);
[
  el.analyzeBtn,
  el.saveDocBtn,
  el.exportCsvBtn,
  el.pushBtn,
  el.askBtn,
  el.exportLibraryCsvBtn,
  el.runAgentBtn,
].forEach((button) => button?.addEventListener("click", collapseSettingsAccordion));

loadWebhookPresets();
renderWebhookPresets();

Promise.all([fetchConfig(), fetchLibrary(), fetchAgentSessions()])
  .then(() => {
    setMode("text");
    setHeroPanel(null);
    renderWebhookPresets();
    syncWebhookAddState();
    toggleWebhookMenu(false);
  })
  .catch((error) => showMessage(error.message, "error"));
