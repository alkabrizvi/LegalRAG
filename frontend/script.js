(() => {
  const state = {
    sessionId: localStorage.getItem("legal_rag_session_id") || generateSessionId(),
    isLoading: false,
    isIngesting: false,
    groqConfigured: true,
    indexedDocuments: [],
    pdfFiles: [],
    allFiles: [],
  };

  localStorage.setItem("legal_rag_session_id", state.sessionId);

  // DOM Elements
  const els = {
    sidebar: document.getElementById("sidebar"),
    sidebarOverlay: document.getElementById("sidebar-overlay"),
    menuToggleBtn: document.getElementById("menu-toggle-btn"),
    healthBadge: document.getElementById("health-badge"),
    statChunks: document.getElementById("stat-chunks"),
    statParents: document.getElementById("stat-parents"),
    statDim: document.getElementById("stat-dim"),
    statGroq: document.getElementById("stat-groq"),
    docFilter: document.getElementById("document-filter"),
    sectionFilter: document.getElementById("section-filter"),
    yearFilter: document.getElementById("year-filter"),
    topKRange: document.getElementById("topk-range"),
    topKValue: document.getElementById("topk-value"),
    modeSelect: document.getElementById("mode-select"),
    resetFiltersBtn: document.getElementById("reset-filters-btn"),
    clearChatBtn: document.getElementById("clear-chat-btn"),
    topClearBtn: document.getElementById("top-clear-btn"),
    newChatBtn: document.getElementById("new-chat-btn"),
    sessionList: document.getElementById("session-list"),
    memoryTurnsBadge: document.getElementById("memory-turns-badge"),
    memorySummaryText: document.getElementById("memory-summary-text"),
    memoryTopics: document.getElementById("memory-topics"),
    memoryTopbarStatus: document.getElementById("memory-topbar-status"),
    sessionBadge: document.getElementById("session-badge"),
    errorBanner: document.getElementById("error-banner"),
    errorMessage: document.getElementById("error-message"),
    dismissErrorBtn: document.getElementById("dismiss-error-btn"),
    chatFeed: document.getElementById("chat-feed"),
    chatForm: document.getElementById("chat-form"),
    questionInput: document.getElementById("question-input"),
    sendBtn: document.getElementById("send-btn"),
    sendBtnText: document.getElementById("send-btn-text"),
    sendSpinner: document.getElementById("send-spinner"),
    // Ingestion Studio Elements
    openPdfIngestBtn: document.getElementById("open-pdf-ingest-btn"),
    openAllIngestBtn: document.getElementById("open-all-ingest-btn"),
    composerIngestBtn: document.getElementById("composer-ingest-btn"),
    ingestModal: document.getElementById("ingest-modal"),
    closeIngestModalBtn: document.getElementById("close-ingest-modal-btn"),
    ingestStatusBox: document.getElementById("ingest-status-box"),
    pdfDropzone: document.getElementById("pdf-dropzone"),
    pdfFileInput: document.getElementById("pdf-file-input"),
    pdfFileList: document.getElementById("pdf-file-list"),
    ingestPdfForm: document.getElementById("ingest-pdf-form"),
    pdfDocName: document.getElementById("pdf-doc-name"),
    pdfDocType: document.getElementById("pdf-doc-type"),
    pdfDocYear: document.getElementById("pdf-doc-year"),
    pdfForceReindex: document.getElementById("pdf-force-reindex"),
    submitPdfIngestBtn: document.getElementById("submit-pdf-ingest-btn"),
    allDropzone: document.getElementById("all-dropzone"),
    allFileInput: document.getElementById("all-file-input"),
    allFileList: document.getElementById("all-file-list"),
    ingestFilesForm: document.getElementById("ingest-files-form"),
    allDocName: document.getElementById("all-doc-name"),
    allDocType: document.getElementById("all-doc-type"),
    allDocYear: document.getElementById("all-doc-year"),
    allForceReindex: document.getElementById("all-force-reindex"),
    submitAllIngestBtn: document.getElementById("submit-all-ingest-btn"),
    ingestTextForm: document.getElementById("ingest-text-form"),
    textDocTitle: document.getElementById("text-doc-title"),
    textDocType: document.getElementById("text-doc-type"),
    textDocYear: document.getElementById("text-doc-year"),
    textDocBody: document.getElementById("text-doc-body"),
    textForceReindex: document.getElementById("text-force-reindex"),
    submitTextIngestBtn: document.getElementById("submit-text-ingest-btn"),
    ingestUrlForm: document.getElementById("ingest-url-form"),
    urlInput: document.getElementById("url-input"),
    urlDocTitle: document.getElementById("url-doc-title"),
    urlDocType: document.getElementById("url-doc-type"),
    urlDocYear: document.getElementById("url-doc-year"),
    urlForceReindex: document.getElementById("url-force-reindex"),
    submitUrlIngestBtn: document.getElementById("submit-url-ingest-btn"),
    corpusUseCached: document.getElementById("corpus-use-cached"),
    corpusForceReindex: document.getElementById("corpus-force-reindex"),
    submitCorpusIngestBtn: document.getElementById("submit-corpus-ingest-btn"),
    modalIndexedDocsList: document.getElementById("modal-indexed-docs-list"),
  };

  function generateSessionId() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
    return "sess-" + Math.random().toString(36).slice(2, 10);
  }

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderSafeMarkdown(rawText) {
    const escaped = escapeHtml(rawText);
    const lines = escaped.split(/\r?\n/);
    const html = [];
    let inList = false;

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        if (inList) {
          html.push("</ul>");
          inList = false;
        }
        continue;
      }

      if (/^#{1,3}\s+/.test(trimmed)) {
        if (inList) {
          html.push("</ul>");
          inList = false;
        }
        const content = applyInlineFormatting(trimmed.replace(/^#{1,3}\s+/, ""));
        html.push(`<h4>${content}</h4>`);
      } else if (/^[-*]\s+/.test(trimmed)) {
        if (!inList) {
          html.push("<ul>");
          inList = true;
        }
        html.push(`<li>${applyInlineFormatting(trimmed.replace(/^[-*]\s+/, ""))}</li>`);
      } else {
        if (inList) {
          html.push("</ul>");
          inList = false;
        }
        html.push(`<p>${applyInlineFormatting(trimmed)}</p>`);
      }
    }
    if (inList) html.push("</ul>");
    return html.join("");
  }

  function applyInlineFormatting(text) {
    return text
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");
  }

  function showError(message) {
    els.errorMessage.textContent = message;
    els.errorBanner.classList.remove("hidden");
  }

  function hideError() {
    els.errorBanner.classList.add("hidden");
    els.errorMessage.textContent = "";
  }

  function setLoading(loading) {
    state.isLoading = loading;
    els.sendBtn.disabled = loading;
    els.sendBtnText.textContent = loading ? "Analyzing..." : "Research";
    els.sendSpinner.classList.toggle("hidden", !loading);
  }

  function toggleSidebar(open) {
    els.sidebar.classList.toggle("open", open);
    els.sidebarOverlay.classList.toggle("hidden", !open);
  }

  async function loadHealthAndDocuments() {
    els.sessionBadge.textContent = state.sessionId.slice(0, 8);
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error(`Health check HTTP ${res.status}`);
      const data = await res.json();

      els.statChunks.textContent = data.indexed_chunks ?? 0;
      els.statParents.textContent = data.parent_sections ?? 0;
      els.statDim.textContent = `${data.embedding_dimension || 768}-dim`;
      state.groqConfigured = Boolean(data.groq_configured);
      els.statGroq.textContent = data.groq_configured
        ? data.groq_model
        : "API Key Missing";

      if (data.indexed_chunks > 0 && data.groq_configured) {
        els.healthBadge.textContent = "Ready";
        els.healthBadge.className = "badge badge-ok";
      } else if (data.indexed_chunks > 0) {
        els.healthBadge.textContent = "Retrieval Ready";
        els.healthBadge.className = "badge badge-warn";
      } else {
        els.healthBadge.textContent = "Empty Index";
        els.healthBadge.className = "badge badge-warn";
      }

      populateDocuments(data.documents || []);
    } catch (err) {
      els.healthBadge.textContent = "Offline";
      els.healthBadge.className = "badge badge-warn";
      showError(`Failed to connect to Legal RAG backend: ${err.message}`);
    }
  }

  function populateDocuments(docs) {
    state.indexedDocuments = Array.isArray(docs) ? docs : [];
    const current = els.docFilter.value;
    els.docFilter.innerHTML = '<option value="all">All Indexed Statutes &amp; Constitution</option>';
    for (const doc of state.indexedDocuments) {
      const opt = document.createElement("option");
      opt.value = doc.document_id;
      opt.textContent = `${doc.document_name} (${doc.year || "N/A"}) — ${doc.chunk_count} chunks`;
      els.docFilter.appendChild(opt);
    }
    if (current) els.docFilter.value = current;
    renderModalIndexedDocuments();
  }

  function clearFeedMessages() {
    const messages = els.chatFeed.querySelectorAll(".message-row");
    messages.forEach((m) => m.remove());
  }

  function updateMemoryUI(memory) {
    const mem = memory || {};
    const totalTurns = Number(mem.total_turns || 0);
    const activeWindow = Number(mem.active_window_turns || 0);
    const maxTurns = Number(mem.max_turns || 10);
    const topics = Array.isArray(mem.remembered_topics) ? mem.remembered_topics : [];
    const summary = mem.summary || "No active conversation turns in memory.";

    if (els.memoryTurnsBadge) {
      els.memoryTurnsBadge.textContent = `${activeWindow} / ${maxTurns} turns`;
      els.memoryTurnsBadge.className = totalTurns > 0 ? "badge badge-ok" : "badge badge-muted";
    }
    if (els.memoryTopbarStatus) {
      els.memoryTopbarStatus.textContent =
        totalTurns > activeWindow
          ? `Memory: ${activeWindow}/${maxTurns} recent (${totalTurns} total)`
          : `Memory: ${activeWindow}/${maxTurns} turns`;
    }
    if (els.memorySummaryText) {
      els.memorySummaryText.textContent = summary;
    }
    if (els.memoryTopics) {
      els.memoryTopics.innerHTML = "";
      for (const topic of topics.slice(0, 12)) {
        const chip = document.createElement("span");
        chip.className = "memory-chip";
        chip.textContent = topic;
        els.memoryTopics.appendChild(chip);
      }
    }
  }

  function formatRelativeTime(isoStr) {
    if (!isoStr) return "";
    const diffMs = Date.now() - new Date(isoStr).getTime();
    const mins = Math.floor(diffMs / 60000);
    if (mins < 1) return "just now";
    if (mins < 60) return `${mins}m ago`;
    const hrs = Math.floor(mins / 60);
    if (hrs < 24) return `${hrs}h ago`;
    const days = Math.floor(hrs / 24);
    return `${days}d ago`;
  }

  async function loadSessions() {
    if (!els.sessionList) return;
    try {
      const res = await fetch("/api/sessions");
      if (!res.ok) return;
      const data = await res.json();
      const sessions = Array.isArray(data.sessions) ? data.sessions : [];
      renderSessionList(sessions);
    } catch (_) {
      // Non-fatal
    }
  }

  function renderSessionList(sessions) {
    if (!els.sessionList) return;
    els.sessionList.innerHTML = "";
    if (!sessions.length) {
      const empty = document.createElement("div");
      empty.className = "empty-muted";
      empty.textContent = "No saved chats yet.";
      els.sessionList.appendChild(empty);
      return;
    }

    for (const sess of sessions) {
      const item = document.createElement("div");
      item.className = "session-item" + (sess.session_id === state.sessionId ? " active" : "");
      item.setAttribute("role", "button");
      item.setAttribute("tabindex", "0");

      const main = document.createElement("div");
      main.className = "session-item-main";

      const title = document.createElement("div");
      title.className = "session-item-title";
      title.textContent = sess.title || "New Legal Session";

      const meta = document.createElement("div");
      meta.className = "session-item-meta";
      const turns = sess.turns ?? Math.floor((sess.message_count || 0) / 2);
      const when = formatRelativeTime(sess.updated_at || sess.created_at);
      meta.textContent = `${turns} turn${turns === 1 ? "" : "s"}${when ? " • " + when : ""}`;

      main.appendChild(title);
      main.appendChild(meta);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "session-delete-btn";
      delBtn.title = "Delete chat session";
      delBtn.setAttribute("aria-label", "Delete chat session");
      delBtn.textContent = "×";
      delBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        deleteSession(sess.session_id);
      });

      item.appendChild(main);
      item.appendChild(delBtn);

      item.addEventListener("click", () => {
        toggleSidebar(false);
        switchSession(sess.session_id);
      });
      item.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          toggleSidebar(false);
          switchSession(sess.session_id);
        }
      });

      els.sessionList.appendChild(item);
    }
  }

  async function switchSession(sessionId) {
    if (!sessionId || state.isLoading) return;
    hideError();
    state.sessionId = sessionId;
    localStorage.setItem("legal_rag_session_id", state.sessionId);
    els.sessionBadge.textContent = state.sessionId.slice(0, 8);
    clearFeedMessages();
    await loadSessionHistory();
    await loadSessions();
  }

  async function startNewSession() {
    if (state.isLoading) return;
    hideError();
    try {
      const res = await fetch("/api/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: "New Legal Session" }),
      });
      if (res.ok) {
        const data = await res.json();
        state.sessionId = data.session_id;
        updateMemoryUI(data.memory);
      } else {
        state.sessionId = generateSessionId();
        updateMemoryUI(null);
      }
    } catch (_) {
      state.sessionId = generateSessionId();
      updateMemoryUI(null);
    }
    localStorage.setItem("legal_rag_session_id", state.sessionId);
    els.sessionBadge.textContent = state.sessionId.slice(0, 8);
    clearFeedMessages();
    await loadSessions();
  }

  async function deleteSession(sessionId) {
    try {
      await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
        method: "DELETE",
      });
    } catch (_) {
      // ignore
    }
    if (sessionId === state.sessionId) {
      await startNewSession();
    } else {
      await loadSessions();
    }
  }

  async function loadSessionHistory() {
    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(state.sessionId)}/history`);
      if (!res.ok) return;
      const data = await res.json();
      updateMemoryUI(data.memory);
      clearFeedMessages();
      if (Array.isArray(data.messages) && data.messages.length > 0) {
        let lastUserQuestion = "";
        for (const msg of data.messages) {
          if (msg.role === "user") {
            lastUserQuestion = msg.content;
            appendUserMessage(msg.content);
          } else {
            appendAssistantMessage({
              question: lastUserQuestion,
              standalone_query: msg.standalone_query || "",
              answer: msg.content,
              sources: msg.sources || [],
              detected_patterns: msg.detected_patterns || {},
              applied_filters: msg.applied_filters || {},
              latency_ms: msg.latency_ms,
            });
          }
        }
      }
    } catch (_) {
      // Non-fatal on startup
    }
  }

  function appendUserMessage(text) {
    const row = document.createElement("div");
    row.className = "message-row user";
    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.textContent = text;
    row.appendChild(bubble);
    els.chatFeed.appendChild(row);
    els.chatFeed.scrollTop = els.chatFeed.scrollHeight;
  }

  function appendAssistantMessage(payload) {
    const row = document.createElement("div");
    row.className = "message-row assistant";
    const bubble = document.createElement("div");
    bubble.className = "message-bubble";

    const body = document.createElement("div");
    body.className = "answer-body";
    body.innerHTML = renderSafeMarkdown(payload.answer || "Retrieved matching legal passages below.");
    bubble.appendChild(body);

    // Metadata & pattern tags strip
    const tags = [];
    const patterns = payload.detected_patterns || {};
    if (payload.standalone_query && payload.standalone_query !== payload.question) {
      tags.push(`Rewritten Query: "${payload.standalone_query}"`);
    }
    if (Array.isArray(patterns.legal_acts) && patterns.legal_acts.length) {
      tags.push(`Acts: ${patterns.legal_acts.join(", ")}`);
    }
    if (Array.isArray(patterns.sections) && patterns.sections.length) {
      tags.push(`Sections: ${patterns.sections.join(", ")}`);
    }
    if (Array.isArray(patterns.articles) && patterns.articles.length) {
      tags.push(`Articles: ${patterns.articles.join(", ")}`);
    }
    if (payload.applied_filters && payload.applied_filters.document_id && payload.applied_filters.document_id !== "all") {
      tags.push(`Scoped: ${payload.applied_filters.document_id}`);
    }
    if (payload.latency_ms) {
      tags.push(`${payload.latency_ms} ms`);
    }

    if (tags.length > 0) {
      const strip = document.createElement("div");
      strip.className = "meta-strip";
      for (const tag of tags) {
        const span = document.createElement("span");
        span.className = "meta-tag";
        span.textContent = tag;
        strip.appendChild(span);
      }
      bubble.appendChild(strip);
    }

    // Source Citations Accordion
    const sources = payload.sources || [];
    if (sources.length > 0) {
      const srcWrap = document.createElement("div");
      srcWrap.className = "sources-section";

      const toggleBtn = document.createElement("button");
      toggleBtn.type = "button";
      toggleBtn.className = "sources-toggle";
      toggleBtn.textContent = `Show ${sources.length} Grounded Source Citations`;

      const list = document.createElement("div");
      list.className = "sources-list hidden";

      toggleBtn.addEventListener("click", () => {
        const isHidden = list.classList.toggle("hidden");
        toggleBtn.textContent = isHidden
          ? `Show ${sources.length} Grounded Source Citations`
          : `Hide ${sources.length} Grounded Source Citations`;
      });

      sources.forEach((src, idx) => {
        const card = document.createElement("div");
        card.className = "source-card";

        const head = document.createElement("div");
        head.className = "source-head";

        const title = document.createElement("div");
        title.className = "source-title";
        title.textContent = `[${idx + 1}] ${src.document_name || src.legal_act || "Legal Document"}`;

        const badges = document.createElement("div");
        badges.className = "source-badges";

        if (src.section) {
          const bSec = document.createElement("span");
          bSec.className = "src-pill";
          bSec.textContent = `Sec/Art ${src.section}${src.subsection || ""}`;
          badges.appendChild(bSec);
        }
        if (src.page_number) {
          const bPage = document.createElement("span");
          bPage.className = "src-pill";
          bPage.textContent = `Page ${src.page_number}`;
          badges.appendChild(bPage);
        }
        if (typeof src.score === "number") {
          const bScore = document.createElement("span");
          bScore.className = "src-pill src-score";
          bScore.textContent = `RRF ${src.score.toFixed(4)}`;
          badges.appendChild(bScore);
        }

        head.appendChild(title);
        head.appendChild(badges);
        card.appendChild(head);

        const subParts = [src.part, src.schedule, src.chapter, src.section_title].filter(Boolean);
        if (subParts.length > 0) {
          const sub = document.createElement("div");
          sub.className = "source-sub";
          sub.textContent = subParts.join(" • ");
          card.appendChild(sub);
        }

        const details = document.createElement("details");
        details.className = "source-details";
        const summary = document.createElement("summary");
        summary.textContent = "Inspect Supporting Legal Text";
        const passage = document.createElement("div");
        passage.className = "source-passage";
        passage.textContent = src.supporting_text || src.matched_excerpt || "";
        details.appendChild(summary);
        details.appendChild(passage);
        card.appendChild(details);

        list.appendChild(card);
      });

      srcWrap.appendChild(toggleBtn);
      srcWrap.appendChild(list);
      bubble.appendChild(srcWrap);
    }

    row.appendChild(bubble);
    els.chatFeed.appendChild(row);
    els.chatFeed.scrollTop = els.chatFeed.scrollHeight;
  }

  async function submitQuestion(questionText) {
    const question = questionText.trim();
    if (!question || state.isLoading) return;

    hideError();
    appendUserMessage(question);
    els.questionInput.value = "";
    setLoading(true);

    const docId = els.docFilter.value;
    const sectionVal = els.sectionFilter.value.trim();
    const yearVal = els.yearFilter.value ? parseInt(els.yearFilter.value, 10) : null;
    const topK = parseInt(els.topKRange.value, 10);
    const mode = els.modeSelect.value;

    try {
      if (mode === "retrieve") {
        const res = await fetch("/api/retrieve", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            query: question,
            session_id: state.sessionId,
            document_id: docId === "all" ? null : docId,
            section: sectionVal || null,
            year: yearVal,
            top_k: topK,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        appendAssistantMessage({
          question,
          answer: `**Retrieval-Only Mode:** Found **${(data.sources || []).length}** grounded legal passages matching your query. Expand the citations below to inspect the statutory text.`,
          sources: data.sources || [],
          detected_patterns: data.detected_patterns || {},
          applied_filters: data.applied_filters || {},
        });
        if (data.memory) updateMemoryUI(data.memory);
        loadSessions();
      } else {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question,
            session_id: state.sessionId,
            document_id: docId === "all" ? null : docId,
            section: sectionVal || null,
            year: yearVal,
            top_k: topK,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        appendAssistantMessage(data);
        if (data.memory) updateMemoryUI(data.memory);
        loadSessions();
      }
    } catch (err) {
      showError(err.message || "Request failed. Please verify backend and Groq API configuration.");
    } finally {
      setLoading(false);
    }
  }

  async function clearConversation() {
    hideError();
    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(state.sessionId)}/clear`, {
        method: "POST",
      });
      if (res.ok) {
        const data = await res.json();
        updateMemoryUI(data.memory);
      } else {
        updateMemoryUI(null);
      }
    } catch (_) {
      updateMemoryUI(null);
    }
    clearFeedMessages();
    await loadSessions();
  }

  // Event Listeners
  els.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    submitQuestion(els.questionInput.value);
  });

  els.questionInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submitQuestion(els.questionInput.value);
    }
  });

  els.topKRange.addEventListener("input", () => {
    els.topKValue.textContent = els.topKRange.value;
  });

  els.resetFiltersBtn.addEventListener("click", () => {
    els.docFilter.value = "all";
    els.sectionFilter.value = "";
    els.yearFilter.value = "";
    els.topKRange.value = "6";
    els.topKValue.textContent = "6";
  });

  els.clearChatBtn.addEventListener("click", clearConversation);
  els.topClearBtn.addEventListener("click", startNewSession);
  if (els.newChatBtn) els.newChatBtn.addEventListener("click", startNewSession);
  els.dismissErrorBtn.addEventListener("click", hideError);

  els.menuToggleBtn.addEventListener("click", () => toggleSidebar(true));
  els.sidebarOverlay.addEventListener("click", () => toggleSidebar(false));

  document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const q = btn.getAttribute("data-query") || "";
      toggleSidebar(false);
      submitQuestion(q);
    });
  });

  // =========================================================
  // Document Ingestion Studio (PDF & All Formats)
  // =========================================================
  function formatBytes(bytes) {
    if (!bytes) return "0 B";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function showIngestStatus(kind, htmlContent) {
    if (!els.ingestStatusBox) return;
    els.ingestStatusBox.className = `ingest-status-box ${kind}`;
    els.ingestStatusBox.innerHTML = htmlContent;
    els.ingestStatusBox.classList.remove("hidden");
  }

  function hideIngestStatus() {
    if (!els.ingestStatusBox) return;
    els.ingestStatusBox.classList.add("hidden");
    els.ingestStatusBox.innerHTML = "";
  }

  function setIngestBusy(busy, activeBtn, busyLabel, idleLabel) {
    state.isIngesting = busy;
    const allSubmitBtns = [
      els.submitPdfIngestBtn,
      els.submitAllIngestBtn,
      els.submitTextIngestBtn,
      els.submitUrlIngestBtn,
      els.submitCorpusIngestBtn,
    ];
    allSubmitBtns.forEach((btn) => {
      if (btn) btn.disabled = busy;
    });
    if (activeBtn) {
      activeBtn.textContent = busy ? busyLabel : idleLabel;
    }
  }

  function switchIngestTab(tabName) {
    document.querySelectorAll(".ingest-tab").forEach((tab) => {
      const active = tab.getAttribute("data-tab") === tabName;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".ingest-tab-pane").forEach((pane) => {
      const active = pane.getAttribute("data-pane") === tabName;
      pane.classList.toggle("active", active);
      pane.classList.toggle("hidden", !active);
    });
    if (tabName === "corpus") {
      renderModalIndexedDocuments();
    }
  }

  function openIngestModal(tabName = "pdf") {
    if (!els.ingestModal) return;
    hideIngestStatus();
    switchIngestTab(tabName);
    els.ingestModal.classList.remove("hidden");
    toggleSidebar(false);
  }

  function closeIngestModal() {
    if (!els.ingestModal || state.isIngesting) return;
    els.ingestModal.classList.add("hidden");
  }

  function renderSelectedFiles(listEl, filesArray, onRemove) {
    if (!listEl) return;
    listEl.innerHTML = "";
    if (!filesArray.length) {
      listEl.classList.add("hidden");
      return;
    }
    listEl.classList.remove("hidden");
    filesArray.forEach((file, idx) => {
      const row = document.createElement("div");
      row.className = "selected-file-row";

      const nameEl = document.createElement("span");
      nameEl.className = "selected-file-name";
      nameEl.textContent = file.name;

      const metaEl = document.createElement("span");
      metaEl.className = "selected-file-meta";
      metaEl.textContent = formatBytes(file.size);

      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "remove-file-btn";
      rmBtn.title = "Remove file";
      rmBtn.textContent = "×";
      rmBtn.addEventListener("click", () => onRemove(idx));

      metaEl.appendChild(rmBtn);
      row.appendChild(nameEl);
      row.appendChild(metaEl);
      listEl.appendChild(row);
    });
  }

  function bindDropzone(dropzone, inputEl, getFiles, setFiles, listEl, pdfOnly = false) {
    if (!dropzone || !inputEl) return;

    const addFiles = (fileList) => {
      const incoming = Array.from(fileList || []);
      const filtered = pdfOnly
        ? incoming.filter((f) => f.name.toLowerCase().endsWith(".pdf"))
        : incoming;
      if (pdfOnly && filtered.length < incoming.length) {
        showIngestStatus("err", "Only <strong>.pdf</strong> files are allowed in the PDF Ingestion tab. Use <strong>All File Types</strong> for other formats.");
      }
      if (!filtered.length) return;
      const merged = [...getFiles()];
      for (const f of filtered) {
        if (!merged.some((m) => m.name === f.name && m.size === f.size)) {
          merged.push(f);
        }
      }
      setFiles(merged);
      const handleRemove = (removeIdx) => {
        const next = getFiles().filter((_, i) => i !== removeIdx);
        setFiles(next);
        renderSelectedFiles(listEl, next, handleRemove);
      };
      renderSelectedFiles(listEl, merged, handleRemove);
    };

    dropzone.addEventListener("click", () => inputEl.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        inputEl.click();
      }
    });
    inputEl.addEventListener("change", () => {
      addFiles(inputEl.files);
      inputEl.value = "";
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      addFiles(e.dataTransfer.files);
    });
  }

  function renderModalIndexedDocuments() {
    if (!els.modalIndexedDocsList) return;
    els.modalIndexedDocsList.innerHTML = "";
    if (!state.indexedDocuments.length) {
      els.modalIndexedDocsList.innerHTML = '<div class="empty-muted">No documents indexed yet.</div>';
      return;
    }

    for (const doc of state.indexedDocuments) {
      const row = document.createElement("div");
      row.className = "indexed-doc-row";

      const info = document.createElement("div");
      info.className = "indexed-doc-info";
      info.innerHTML = `
        <strong>${escapeHtml(doc.document_name || doc.document_id)}</strong>
        <div class="indexed-doc-sub">${escapeHtml(doc.document_type || "document")} • Year: ${escapeHtml(doc.year || "N/A")} • ${doc.chunk_count || 0} chunks</div>
      `;

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-doc-delete";
      delBtn.textContent = "Remove";
      delBtn.addEventListener("click", async () => {
        if (state.isIngesting) return;
        delBtn.disabled = true;
        delBtn.textContent = "Removing...";
        try {
          const res = await fetch(`/api/documents/${encodeURIComponent(doc.document_id)}`, {
            method: "DELETE",
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
          showIngestStatus("ok", `Removed <strong>${escapeHtml(doc.document_name || doc.document_id)}</strong> from ChromaDB and BM25.`);
          await loadHealthAndDocuments();
        } catch (err) {
          showIngestStatus("err", `Failed removing document: ${escapeHtml(err.message)}`);
          delBtn.disabled = false;
          delBtn.textContent = "Remove";
        }
      });

      row.appendChild(info);
      row.appendChild(delBtn);
      els.modalIndexedDocsList.appendChild(row);
    }
  }

  function formatUploadSuccessHtml(data) {
    const items = Array.isArray(data.results) ? data.results : [data];
    const lines = items.map((r) => {
      const name = escapeHtml(r.document_name || r.filename || "Document");
      return `<li><strong>${name}</strong> — ${r.cleaned_pages ?? 0} page(s), ${r.parent_sections ?? 0} parent section(s), <strong>${r.inserted ?? 0}</strong> new chunk(s) indexed (${r.skipped ?? 0} skipped)</li>`;
    });
    return `
      <strong>Ingestion Complete!</strong> Total corpus: <strong>${data.indexed_chunks ?? data.total ?? 0}</strong> chunks across <strong>${(data.documents || data.indexed_documents || []).length}</strong> document(s).
      <ul style="margin:6px 0 0;padding-left:18px;">${lines.join("")}</ul>
    `;
  }

  async function handleFileUploadIngest({ files, docName, docType, docYear, forceReindex, submitBtn, idleLabel, clearSelection }) {
    if (!files.length) {
      showIngestStatus("err", "Please select or drop at least one file to ingest.");
      return;
    }
    const formData = new FormData();
    files.forEach((f) => formData.append("files", f));
    if (docName && docName.trim()) formData.append("document_name", docName.trim());
    if (docType) formData.append("document_type", docType);
    if (docYear && docYear.trim()) formData.append("year", docYear.trim());
    formData.append("force_reindex", forceReindex ? "true" : "false");

    setIngestBusy(true, submitBtn, "Ingesting & Embedding...", idleLabel);
    showIngestStatus("info", `Processing <strong>${files.length}</strong> file(s): extracting text, semantic chunking, generating 768-dim embeddings, and indexing into ChromaDB + BM25...`);

    try {
      const res = await fetch("/api/ingest/upload", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      showIngestStatus("ok", formatUploadSuccessHtml(data));
      clearSelection();
      await loadHealthAndDocuments();
    } catch (err) {
      showIngestStatus("err", `Ingestion failed: ${escapeHtml(err.message)}`);
    } finally {
      setIngestBusy(false, submitBtn, "Ingesting...", idleLabel);
    }
  }

  // Bind Ingestion Modal Open/Close & Tabs
  if (els.openPdfIngestBtn) els.openPdfIngestBtn.addEventListener("click", () => openIngestModal("pdf"));
  if (els.openAllIngestBtn) els.openAllIngestBtn.addEventListener("click", () => openIngestModal("files"));
  if (els.composerIngestBtn) els.composerIngestBtn.addEventListener("click", () => openIngestModal("files"));
  if (els.closeIngestModalBtn) els.closeIngestModalBtn.addEventListener("click", closeIngestModal);
  if (els.ingestModal) {
    els.ingestModal.addEventListener("click", (e) => {
      if (e.target === els.ingestModal) closeIngestModal();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && els.ingestModal && !els.ingestModal.classList.contains("hidden")) {
      closeIngestModal();
    }
  });

  document.querySelectorAll("[data-ingest-tab]").forEach((btn) => {
    btn.addEventListener("click", () => openIngestModal(btn.getAttribute("data-ingest-tab") || "pdf"));
  });
  document.querySelectorAll(".ingest-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      hideIngestStatus();
      switchIngestTab(tab.getAttribute("data-tab") || "pdf");
    });
  });

  bindDropzone(
    els.pdfDropzone,
    els.pdfFileInput,
    () => state.pdfFiles,
    (next) => { state.pdfFiles = next; },
    els.pdfFileList,
    true
  );

  bindDropzone(
    els.allDropzone,
    els.allFileInput,
    () => state.allFiles,
    (next) => { state.allFiles = next; },
    els.allFileList,
    false
  );

  if (els.ingestPdfForm) {
    els.ingestPdfForm.addEventListener("submit", (e) => {
      e.preventDefault();
      handleFileUploadIngest({
        files: state.pdfFiles,
        docName: els.pdfDocName ? els.pdfDocName.value : "",
        docType: els.pdfDocType ? els.pdfDocType.value : "statute",
        docYear: els.pdfDocYear ? els.pdfDocYear.value : "",
        forceReindex: els.pdfForceReindex ? els.pdfForceReindex.checked : true,
        submitBtn: els.submitPdfIngestBtn,
        idleLabel: "Ingest PDF(s)",
        clearSelection: () => {
          state.pdfFiles = [];
          renderSelectedFiles(els.pdfFileList, [], () => {});
          if (els.pdfDocName) els.pdfDocName.value = "";
          if (els.pdfDocYear) els.pdfDocYear.value = "";
        },
      });
    });
  }

  if (els.ingestFilesForm) {
    els.ingestFilesForm.addEventListener("submit", (e) => {
      e.preventDefault();
      handleFileUploadIngest({
        files: state.allFiles,
        docName: els.allDocName ? els.allDocName.value : "",
        docType: els.allDocType ? els.allDocType.value : "statute",
        docYear: els.allDocYear ? els.allDocYear.value : "",
        forceReindex: els.allForceReindex ? els.allForceReindex.checked : true,
        submitBtn: els.submitAllIngestBtn,
        idleLabel: "Ingest Selected Files",
        clearSelection: () => {
          state.allFiles = [];
          renderSelectedFiles(els.allFileList, [], () => {});
          if (els.allDocName) els.allDocName.value = "";
          if (els.allDocYear) els.allDocYear.value = "";
        },
      });
    });
  }

  if (els.ingestTextForm) {
    els.ingestTextForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const title = (els.textDocTitle ? els.textDocTitle.value : "").trim();
      const text = (els.textDocBody ? els.textDocBody.value : "").trim();
      if (!title || text.length < 10) {
        showIngestStatus("err", "Please provide a Document Title and at least 10 characters of text.");
        return;
      }
      setIngestBusy(true, els.submitTextIngestBtn, "Ingesting Text...", "Ingest Text");
      showIngestStatus("info", `Chunking and indexing <strong>${escapeHtml(title)}</strong>...`);
      try {
        const res = await fetch("/api/ingest/text", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title,
            text,
            document_type: els.textDocType ? els.textDocType.value : "legal_doc",
            year: els.textDocYear && els.textDocYear.value ? parseInt(els.textDocYear.value, 10) : null,
            force_reindex: els.textForceReindex ? els.textForceReindex.checked : true,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        showIngestStatus("ok", formatUploadSuccessHtml(data));
        if (els.textDocTitle) els.textDocTitle.value = "";
        if (els.textDocBody) els.textDocBody.value = "";
        if (els.textDocYear) els.textDocYear.value = "";
        await loadHealthAndDocuments();
      } catch (err) {
        showIngestStatus("err", `Text ingestion failed: ${escapeHtml(err.message)}`);
      } finally {
        setIngestBusy(false, els.submitTextIngestBtn, "Ingesting Text...", "Ingest Text");
      }
    });
  }

  if (els.ingestUrlForm) {
    els.ingestUrlForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const url = (els.urlInput ? els.urlInput.value : "").trim();
      if (!url) {
        showIngestStatus("err", "Please enter a valid http:// or https:// URL.");
        return;
      }
      setIngestBusy(true, els.submitUrlIngestBtn, "Fetching & Ingesting...", "Fetch & Ingest URL");
      showIngestStatus("info", `Fetching and extracting content from <code>${escapeHtml(url)}</code>...`);
      try {
        const res = await fetch("/api/ingest/url", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            url,
            title: els.urlDocTitle && els.urlDocTitle.value.trim() ? els.urlDocTitle.value.trim() : null,
            document_type: els.urlDocType ? els.urlDocType.value : "statute",
            year: els.urlDocYear && els.urlDocYear.value ? parseInt(els.urlDocYear.value, 10) : null,
            force_reindex: els.urlForceReindex ? els.urlForceReindex.checked : true,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        showIngestStatus("ok", formatUploadSuccessHtml(data));
        if (els.urlInput) els.urlInput.value = "";
        if (els.urlDocTitle) els.urlDocTitle.value = "";
        if (els.urlDocYear) els.urlDocYear.value = "";
        await loadHealthAndDocuments();
      } catch (err) {
        showIngestStatus("err", `URL ingestion failed: ${escapeHtml(err.message)}`);
      } finally {
        setIngestBusy(false, els.submitUrlIngestBtn, "Fetching & Ingesting...", "Fetch & Ingest URL");
      }
    });
  }

  if (els.submitCorpusIngestBtn) {
    els.submitCorpusIngestBtn.addEventListener("click", async () => {
      setIngestBusy(true, els.submitCorpusIngestBtn, "Syncing Corpus...", "🔄 Run Full Corpus Ingestion");
      showIngestStatus("info", "Scanning <code>data/raw/</code> and rebuilding ChromaDB + BM25 index. Please wait...");
      try {
        const res = await fetch("/api/ingest", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            use_cached_processed: els.corpusUseCached ? els.corpusUseCached.checked : false,
            force_reindex: els.corpusForceReindex ? els.corpusForceReindex.checked : false,
          }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        showIngestStatus(
          "ok",
          `<strong>Corpus Sync Complete!</strong> Pages: <strong>${data.cleaned_pages ?? 0}</strong>, Parent Sections: <strong>${data.parent_sections ?? 0}</strong>, Inserted: <strong>${data.inserted ?? 0}</strong>, Skipped: <strong>${data.skipped ?? 0}</strong>, Total Chunks: <strong>${data.total ?? 0}</strong>.`
        );
        await loadHealthAndDocuments();
      } catch (err) {
        showIngestStatus("err", `Corpus ingestion failed: ${escapeHtml(err.message)}`);
      } finally {
        setIngestBusy(false, els.submitCorpusIngestBtn, "Syncing Corpus...", "🔄 Run Full Corpus Ingestion");
      }
    });
  }

  // Boot
  loadHealthAndDocuments();
  loadSessionHistory();
  loadSessions();
})();
