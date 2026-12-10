const state = {
  history: [],
  isStreaming: false,
};

const els = {
  sidebar: document.getElementById("sidebar"),
  openSidebarBtn: document.getElementById("openSidebarBtn"),
  closeSidebarBtn: document.getElementById("closeSidebarBtn"),
  healthBadge: document.getElementById("healthBadge"),
  statDim: document.getElementById("statDim"),
  statChunks: document.getElementById("statChunks"),
  statLlm: document.getElementById("statLlm"),
  statDocs: document.getElementById("statDocs"),
  docsList: document.getElementById("docsList"),
  filterAct: document.getElementById("filterAct"),
  filterSection: document.getElementById("filterSection"),
  filterArticle: document.getElementById("filterArticle"),
  retrievalMode: document.getElementById("retrievalMode"),
  topK: document.getElementById("topK"),
  topKVal: document.getElementById("topKVal"),
  simThreshold: document.getElementById("simThreshold"),
  simThresholdVal: document.getElementById("simThresholdVal"),
  resetFiltersBtn: document.getElementById("resetFiltersBtn"),
  clearChatBtn: document.getElementById("clearChatBtn"),
  chatFeed: document.getElementById("chatFeed"),
  welcomeCard: document.getElementById("welcomeCard"),
  chatForm: document.getElementById("chatForm"),
  queryInput: document.getElementById("queryInput"),
  sendBtn: document.getElementById("sendBtn"),
  errorBanner: document.getElementById("errorBanner"),
  errorText: document.getElementById("errorText"),
  dismissErrorBtn: document.getElementById("dismissErrorBtn"),
};

function showError(msg) {
  els.errorText.textContent = msg;
  els.errorBanner.classList.remove("hidden");
}

function hideError() {
  els.errorBanner.classList.add("hidden");
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Lightweight safe Markdown renderer for structured legal answers
function renderMarkdown(md) {
  const escaped = escapeHtml(md);
  const lines = escaped.split("\n");
  let html = "";
  let inList = false;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
      continue;
    }

    let formatted = line
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");

    if (formatted.startsWith("### ")) {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<h4>${formatted.slice(4)}</h4>`;
    } else if (formatted.startsWith("## ") || formatted.startsWith("# ")) {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<h3>${formatted.replace(/^#+\s*/, "")}</h3>`;
    } else if (/^[-*•]\s+/.test(formatted)) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${formatted.replace(/^[-*•]\s+/, "")}</li>`;
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<p>${formatted}</p>`;
    }
  }
  if (inList) html += "</ul>";
  return html || "<p></p>";
}

async function loadHealthAndDocs() {
  try {
    const [healthRes, docsRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/documents"),
    ]);
    if (!healthRes.ok) throw new Error("Failed to reach backend health endpoint.");
    const health = await healthRes.json();

    els.statDim.textContent = `${health.embedding_dimension}-d MPNet`;
    els.statChunks.textContent = `${health.child_chunks_indexed} / ${health.parent_chunks_indexed}`;
    els.statLlm.textContent = health.llm_model;
    els.statDocs.textContent = String(health.documents_count);

    if (!health.llm_configured) {
      els.healthBadge.textContent = "API Key Missing";
      els.healthBadge.className = "status-pill warn";
      showError("GROQ_API_KEY is not configured in .env. Add your Groq key to generate answers.");
    } else if (health.child_chunks_indexed === 0) {
      els.healthBadge.textContent = "Not Indexed";
      els.healthBadge.className = "status-pill warn";
    } else {
      els.healthBadge.textContent = "Ready";
      els.healthBadge.className = "status-pill";
    }

    if (docsRes.ok) {
      const docs = await docsRes.json();
      if (!docs.length) {
        els.docsList.innerHTML = `<p class="muted">No documents indexed yet.</p>`;
      } else {
        els.docsList.innerHTML = docs
          .map(
            (d) => `
          <div class="doc-card">
            <div class="doc-card-title">${escapeHtml(d.act_name)}</div>
            <div class="doc-card-meta">
              ${escapeHtml(d.document_name)} • ${d.max_page} pages • ${d.parent_chunks} legal units
            </div>
          </div>`
          )
          .join("");
      }
    }
  } catch (err) {
    els.healthBadge.textContent = "Offline";
    els.healthBadge.className = "status-pill error";
    showError("Cannot connect to LexRAG backend API.");
  }
}

function appendUserMessage(text) {
  els.welcomeCard.classList.add("hidden");
  const msg = document.createElement("div");
  msg.className = "message user";
  msg.innerHTML = `<div class="message-bubble">${escapeHtml(text)}</div>`;
  els.chatFeed.appendChild(msg);
  els.chatFeed.scrollTop = els.chatFeed.scrollHeight;
}

function createAssistantMessageShell() {
  const msg = document.createElement("div");
  msg.className = "message assistant";
  msg.innerHTML = `
    <div class="message-meta"></div>
    <div class="message-bubble">
      <div class="answer-body">
        <span class="typing-indicator">
          <span class="dot"></span><span class="dot"></span><span class="dot"></span>
          Retrieving legal provisions &amp; analyzing...
        </span>
      </div>
      <div class="citations-box hidden"></div>
    </div>
  `;
  els.chatFeed.appendChild(msg);
  els.chatFeed.scrollTop = els.chatFeed.scrollHeight;
  return {
    metaEl: msg.querySelector(".message-meta"),
    bodyEl: msg.querySelector(".answer-body"),
    citationsEl: msg.querySelector(".citations-box"),
  };
}

function renderSignals(metaEl, signals, latencyMs) {
  const tags = [];
  if (signals?.acts?.length) tags.push(...signals.acts);
  if (signals?.sections?.length) tags.push(...signals.sections.map((s) => `Sec. ${s}`));
  if (signals?.articles?.length) tags.push(...signals.articles.map((a) => `Art. ${a}`));
  let html = tags.map((t) => `<span class="signal-tag">${escapeHtml(t)}</span>`).join("");
  if (latencyMs) {
    html += `<span>Completed in ${(latencyMs / 1000).toFixed(2)}s</span>`;
  }
  metaEl.innerHTML = html;
}

function renderCitations(citationsEl, citations) {
  if (!citations || !citations.length) return;
  citationsEl.classList.remove("hidden");
  const listId = `cites-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
  citationsEl.innerHTML = `
    <button class="citations-toggle" type="button" data-target="${listId}">
      View ${citations.length} Retrieved Legal Source${citations.length > 1 ? "s" : ""} ▾
    </button>
    <div class="citations-list hidden" id="${listId}">
      ${citations
        .map((c) => {
          const pageLabel = c.page_number === c.page_end ? `Page ${c.page_number}` : `Pages ${c.page_number}-${c.page_end}`;
          const unitLabel = c.unit_number ? `${c.unit_type} ${c.unit_number}` : c.unit_type;
          const scores = [
            `RRF: ${c.rrf_score}`,
            c.vector_score !== null ? `Vec: ${c.vector_score}` : null,
            c.bm25_score !== null ? `BM25: ${c.bm25_score}` : null,
          ]
            .filter(Boolean)
            .join(" | ");
          return `
            <div class="citation-card">
              <div class="citation-head">
                <span>[${c.index}] ${escapeHtml(c.act_name)} — ${escapeHtml(unitLabel)}</span>
                <span class="citation-scores">${escapeHtml(scores)}</span>
              </div>
              <div class="citation-sub">
                ${escapeHtml(c.document_name)} • ${escapeHtml(pageLabel)}
                ${c.chapter ? ` • ${escapeHtml(c.chapter)}` : ""}
                ${c.unit_title ? ` • ${escapeHtml(c.unit_title)}` : ""}
              </div>
              <div class="citation-text">${escapeHtml(c.full_text)}</div>
            </div>
          `;
        })
        .join("")}
    </div>
  `;

  const toggleBtn = citationsEl.querySelector(".citations-toggle");
  const listEl = citationsEl.querySelector(`#${listId}`);
  toggleBtn.addEventListener("click", () => {
    listEl.classList.toggle("hidden");
    toggleBtn.textContent = listEl.classList.contains("hidden")
      ? `View ${citations.length} Retrieved Legal Source${citations.length > 1 ? "s" : ""} ▾`
      : `Hide Retrieved Legal Sources ▴`;
  });
}

function getRequestPayload(query) {
  const filters = {};
  if (els.filterAct.value) filters.act_short = els.filterAct.value;
  if (els.filterSection.value.trim()) filters.section_number = els.filterSection.value.trim();
  if (els.filterArticle.value.trim()) filters.article_number = els.filterArticle.value.trim();

  return {
    query,
    history: state.history.slice(-10),
    top_k: Number(els.topK.value),
    similarity_threshold: Number(els.simThreshold.value),
    retrieval_mode: els.retrievalMode.value,
    filters: Object.keys(filters).length ? filters : null,
  };
}

async function submitQuery(queryText) {
  const query = queryText.trim();
  if (!query || state.isStreaming) return;

  hideError();
  state.isStreaming = true;
  els.sendBtn.disabled = true;
  els.queryInput.value = "";
  els.queryInput.style.height = "auto";

  appendUserMessage(query);
  const shell = createAssistantMessageShell();

  let fullAnswer = "";
  let currentSignals = {};

  try {
    const res = await fetch("/api/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(getRequestPayload(query)),
    });

    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error(errData.detail || `Server returned ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const events = buffer.split("\n\n");
      buffer = events.pop() || "";

      for (const evt of events) {
        if (!evt.startsWith("data: ")) continue;
        const payload = JSON.parse(evt.slice(6));

        if (payload.type === "metadata") {
          currentSignals = payload.detected_signals || {};
          renderSignals(shell.metaEl, currentSignals, null);
          renderCitations(shell.citationsEl, payload.citations || []);
        } else if (payload.type === "token") {
          fullAnswer += payload.content;
          shell.bodyEl.innerHTML = renderMarkdown(fullAnswer);
          els.chatFeed.scrollTop = els.chatFeed.scrollHeight;
        } else if (payload.type === "done") {
          renderSignals(shell.metaEl, currentSignals, payload.latency_ms);
        } else if (payload.type === "error") {
          throw new Error(payload.message || "Streaming error");
        }
      }
    }

    if (fullAnswer) {
      state.history.push({ role: "user", content: query });
      state.history.push({ role: "assistant", content: fullAnswer });
    }
  } catch (err) {
    shell.bodyEl.innerHTML = `<p style="color:#fca5a5;"><strong>Error:</strong> ${escapeHtml(err.message)}</p>`;
    showError(err.message);
  } finally {
    state.isStreaming = false;
    els.sendBtn.disabled = false;
    els.queryInput.focus();
  }
}

// Event Listeners
els.chatForm.addEventListener("submit", (e) => {
  e.preventDefault();
  submitQuery(els.queryInput.value);
});

els.queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    submitQuery(els.queryInput.value);
  }
});

els.queryInput.addEventListener("input", () => {
  els.queryInput.style.height = "auto";
  els.queryInput.style.height = Math.min(els.queryInput.scrollHeight, 150) + "px";
});

document.querySelectorAll(".suggestion-chip").forEach((btn) => {
  btn.addEventListener("click", () => submitQuery(btn.dataset.query));
});

els.topK.addEventListener("input", () => {
  els.topKVal.textContent = els.topK.value;
});

els.simThreshold.addEventListener("input", () => {
  els.simThresholdVal.textContent = Number(els.simThreshold.value).toFixed(2);
});

els.resetFiltersBtn.addEventListener("click", () => {
  els.filterAct.value = "";
  els.filterSection.value = "";
  els.filterArticle.value = "";
  els.retrievalMode.value = "hybrid";
  els.topK.value = "6";
  els.topKVal.textContent = "6";
  els.simThreshold.value = "0.20";
  els.simThresholdVal.textContent = "0.20";
});

els.clearChatBtn.addEventListener("click", () => {
  state.history = [];
  els.chatFeed.querySelectorAll(".message").forEach((m) => m.remove());
  els.welcomeCard.classList.remove("hidden");
  hideError();
});

els.dismissErrorBtn.addEventListener("click", hideError);
els.openSidebarBtn.addEventListener("click", () => els.sidebar.classList.add("open"));
els.closeSidebarBtn.addEventListener("click", () => els.sidebar.classList.remove("open"));

loadHealthAndDocs();
