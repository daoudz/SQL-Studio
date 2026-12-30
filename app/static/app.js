(() => {
  const state = {
    connections: [],
    queries: [],
    tabs: [
      {
        id: "tab-1",
        title: "Scratchpad.sql",
        savedId: null,
        dialect: "oracle",
        sql: "SELECT * FROM orders\nWHERE YEAR(order_date) = 2025\n  AND ROWNUM <= 5\nORDER BY total_amount DESC",
      },
    ],
    activeTabId: "tab-1",
    lastResult: null,
    modelInfo: null,
  };

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  function setStatus(msg) {
    $("statusText").textContent = msg;
  }

  function activeTab() {
    return state.tabs.find((t) => t.id === state.activeTabId) || state.tabs[0];
  }

  function renderTabs() {
    const bar = $("editorTabs");
    bar.innerHTML = state.tabs
      .map(
        (t) => `
      <div class="editor-tab ${t.id === state.activeTabId ? "active" : ""}" data-tab="${esc(t.id)}">
        <span>${esc(t.title)}</span>
        <span class="pill">${esc(t.dialect)}</span>
        ${state.tabs.length > 1 ? `<span class="tab-close" data-close="${esc(t.id)}">&times;</span>` : ""}
      </div>`
      )
      .join("");

    bar.querySelectorAll(".editor-tab").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (e.target.dataset.close) {
          closeTab(e.target.dataset.close);
          return;
        }
        switchTab(el.dataset.tab);
      });
    });
  }

  function switchTab(tabId) {
    const cur = activeTab();
    if (cur) cur.sql = $("sqlEditor").value;
    state.activeTabId = tabId;
    const nxt = activeTab();
    $("sqlEditor").value = nxt.sql;
    $("dialectSelect").value = nxt.dialect;
    updateLineNumbers();
    renderTabs();
  }

  function openTab({ title, sql, dialect, savedId = null }) {
    const existing = savedId ? state.tabs.find((t) => t.savedId === savedId) : null;
    if (existing) {
      switchTab(existing.id);
      return;
    }
    const id = "tab-" + Date.now();
    state.tabs.push({ id, title, sql, dialect: dialect || $("dialectSelect").value, savedId });
    switchTab(id);
  }

  function closeTab(tabId) {
    if (state.tabs.length <= 1) return;
    state.tabs = state.tabs.filter((t) => t.id !== tabId);
    if (state.activeTabId === tabId) state.activeTabId = state.tabs[0].id;
    switchTab(state.activeTabId);
  }

  function updateLineNumbers() {
    const lines = $("sqlEditor").value.split("\n").length;
    $("lineNumbers").textContent = Array.from({ length: Math.max(1, lines) }, (_, i) => i + 1).join("\n");
  }

  function setDock(name) {
    document.querySelectorAll(".dock-tab").forEach((b) => b.classList.toggle("active", b.dataset.dock === name));
    document.querySelectorAll(".dock-panel").forEach((p) => p.classList.toggle("active", p.id === `dock-${name}`));
  }

  function openModal(title, html) {
    $("modalTitle").textContent = title;
    $("modalBody").innerHTML = html;
    $("modalOverlay").classList.remove("hidden");
  }

  function showModalError(msg) {
    const body = $("modalBody");
    let errEl = body.querySelector(".modal-inline-error");
    if (!errEl) {
      errEl = document.createElement("div");
      errEl.className = "modal-inline-error";
      errEl.style.cssText = "color:#fca5a5;background:rgba(239,68,68,0.12);border:1px solid rgba(239,68,68,0.35);border-radius:6px;padding:8px 10px;margin-bottom:10px;font-size:12px;";
      body.prepend(errEl);
    }
    errEl.textContent = String(msg || "Operation failed.");
  }

  function closeModal() {
    $("modalOverlay").classList.add("hidden");
  }

  // ---------- Loaders ----------

  async function loadModelInfo() {
    try {
      const info = await api("/api/llm/model-info");
      state.modelInfo = info;
      $("modelBadge").textContent = `${info.model_name} (${info.quantized_disk_kb} KB)`;
    } catch (e) {
      $("modelBadge").textContent = "Micro-LLM Error";
    }
  }

  async function loadConnections() {
    const data = await api("/api/connections");
    state.connections = data.connections || [];
    const sel = $("connectionSelect");
    const prev = sel.value;
    sel.innerHTML = state.connections
      .map((c) => `<option value="${esc(c.id)}">${esc(c.name)} [${esc(c.engine.toUpperCase())}]</option>`)
      .join("");
    if (prev && state.connections.some((c) => c.id === prev)) {
      sel.value = prev;
    } else {
      // On initial boot, prefer a connection matching the active tab's dialect (e.g. Oracle Scratchpad)
      const tabDialect = activeTab()?.dialect;
      const matching = state.connections.find((c) => c.engine === tabDialect);
      if (matching) sel.value = matching.id;
    }
    syncDialectWithConnection();
    renderConnectionsPanel();
    await loadSchema();
  }

  function confirmDeleteConnection(connId) {
    const conn = state.connections.find((c) => c.id === connId);
    if (!conn) return;
    openModal(
      "Delete Database Connection",
      `
      <p class="muted">Delete connection <strong>${esc(conn.name)}</strong> (${esc(conn.engine.toUpperCase())})? This removes its stored configuration and encrypted credentials.</p>
      <div class="modal-actions">
        <button id="btnCancelDeleteConn" class="btn btn-ghost">Cancel</button>
        <button id="btnConfirmDeleteConn" class="btn btn-danger">Delete Connection</button>
      </div>`
    );
    $("btnCancelDeleteConn").addEventListener("click", closeModal);
    $("btnConfirmDeleteConn").addEventListener("click", async () => {
      try {
        await api(`/api/connections/${encodeURIComponent(conn.id)}`, { method: "DELETE" });
        closeModal();
        await loadConnections();
        setStatus(`Deleted connection '${conn.name}'`);
      } catch (e) {
        showModalError(`Delete connection error: ${e.message}`);
        setStatus(`Delete connection error: ${e.message}`);
      }
    });
  }

  function renderConnectionsPanel() {
    const wrap = $("connectionsList");
    if (!wrap) return;
    if (!state.connections.length) {
      wrap.innerHTML = `<p class="muted" style="padding:8px">No saved connections.</p>`;
      return;
    }
    const activeCid = $("connectionSelect").value;
    wrap.innerHTML = state.connections
      .map(
        (c) => `
      <div class="driver-card conn-card ${c.id === activeCid ? "active" : ""}" data-cid="${esc(c.id)}">
        <div class="query-card-hdr">
          <div class="query-card-title" style="margin-bottom:0">${esc(c.name)}</div>
          <button class="btn-xs btn-danger-xs delete-conn-btn" data-del-cid="${esc(c.id)}" title="Delete connection">&times;</button>
        </div>
        <div class="query-card-meta">
          <span>${esc(c.engine.toUpperCase())} ${c.use_sandbox_emulation ? "&middot; Sandbox" : ""}</span>
          <span class="pill ${c.read_only ? "pill-ok" : "pill-warn"}">${c.read_only ? "RO" : "RW"}</span>
        </div>
      </div>`
      )
      .join("");
    wrap.querySelectorAll(".conn-card").forEach((card) => {
      card.addEventListener("click", (e) => {
        if (e.target.closest(".delete-conn-btn")) return;
        $("connectionSelect").value = card.dataset.cid;
        syncDialectWithConnection();
        renderConnectionsPanel();
        loadSchema();
      });
    });
    wrap.querySelectorAll(".delete-conn-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        confirmDeleteConnection(btn.dataset.delCid);
      });
    });
  }

  function syncDialectWithConnection() {
    const cid = $("connectionSelect").value;
    const conn = state.connections.find((c) => c.id === cid);
    if (conn) {
      $("dialectSelect").value = conn.engine;
      const tab = activeTab();
      if (tab) {
        tab.dialect = conn.engine;
        renderTabs();
      }
    }
  }

  async function loadSchema() {
    const cid = $("connectionSelect").value;
    const tree = $("schemaTree");
    if (!cid) {
      tree.innerHTML = `<p class="muted" style="padding:8px">No active connection selected.</p>`;
      return;
    }
    tree.innerHTML = `<p class="muted" style="padding:8px">Loading schema...</p>`;
    try {
      const meta = await api(`/api/connections/${encodeURIComponent(cid)}/schema`);
      if (!meta.tables || !meta.tables.length) {
        tree.innerHTML = `<p class="muted" style="padding:8px">No tables found.</p>`;
        return;
      }
      tree.innerHTML = meta.tables
        .map(
          (t) => `
        <div class="schema-table">
          <div class="schema-table-hdr">
            <span>${esc(t.name)}</span>
            <span class="pill">${t.row_count_estimate ?? "-"} rows</span>
          </div>
          <div class="schema-cols">
            ${t.columns
              .map(
                (c) => `
              <div class="schema-col" data-insert="${esc(t.name + "." + c.name)}">
                <span>${c.is_primary_key ? "🔑 " : ""}${esc(c.name)}</span>
                <span>${esc(c.data_type)}</span>
              </div>`
              )
              .join("")}
          </div>
        </div>`
        )
        .join("");

      tree.querySelectorAll(".schema-table-hdr").forEach((hdr) => {
        hdr.addEventListener("click", () => hdr.parentElement.classList.toggle("open"));
      });
      tree.querySelectorAll(".schema-col").forEach((colEl) => {
        colEl.addEventListener("click", () => insertAtCursor(colEl.dataset.insert));
      });
    } catch (e) {
      tree.innerHTML = `<p class="muted" style="padding:8px;color:#fca5a5">${esc(e.message)}</p>`;
    }
  }

  function confirmDeleteQuery(item) {
    openModal(
      "Delete Saved Query",
      `
      <p class="muted">Delete saved query <strong>${esc(item.name)}</strong> (${esc(item.folder)}, v${item.version}) and its version history?</p>
      <div class="modal-actions">
        <button id="btnCancelDeleteQuery" class="btn btn-ghost">Cancel</button>
        <button id="btnConfirmDeleteQuery" class="btn btn-danger">Delete Query</button>
      </div>`
    );
    $("btnCancelDeleteQuery").addEventListener("click", closeModal);
    $("btnConfirmDeleteQuery").addEventListener("click", async () => {
      try {
        await api(`/api/queries/${encodeURIComponent(item.id)}`, { method: "DELETE" });
        state.tabs.forEach((t) => {
          if (t.savedId === item.id) t.savedId = null;
        });
        closeModal();
        await loadLibrary();
        setStatus(`Deleted saved query '${item.name}'`);
      } catch (e) {
        showModalError(`Delete query error: ${e.message}`);
        setStatus(`Delete query error: ${e.message}`);
      }
    });
  }

  async function loadLibrary() {
    const q = $("querySearchInput").value.trim();
    const qs = q ? `?search=${encodeURIComponent(q)}` : "";
    const data = await api(`/api/queries${qs}`);
    state.queries = data.queries || [];
    const list = $("queryLibraryList");
    if (!state.queries.length) {
      list.innerHTML = `<p class="muted" style="padding:8px">No saved queries match.</p>`;
      return;
    }
    list.innerHTML = state.queries
      .map(
        (item) => `
      <div class="query-card" data-qid="${esc(item.id)}">
        <div class="query-card-hdr">
          <div class="query-card-title" style="margin-bottom:0">${esc(item.name)}</div>
          <button class="btn-xs btn-danger-xs delete-query-btn" data-del-qid="${esc(item.id)}" title="Delete saved query">&times;</button>
        </div>
        <div class="query-card-meta">
          <span>${esc(item.folder)} &middot; v${item.version}</span>
          <span class="pill">${esc(item.dialect)}</span>
        </div>
      </div>`
      )
      .join("");
    list.querySelectorAll(".query-card").forEach((card) => {
      card.addEventListener("click", (e) => {
        if (e.target.closest(".delete-query-btn")) return;
        const item = state.queries.find((x) => x.id === card.dataset.qid);
        if (item) {
          openTab({ title: item.name, sql: item.sql_text, dialect: item.dialect, savedId: item.id });
          if (item.connection_id && state.connections.some((c) => c.id === item.connection_id)) {
            $("connectionSelect").value = item.connection_id;
            renderConnectionsPanel();
            loadSchema();
          }
        }
      });
    });
    list.querySelectorAll(".delete-query-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const item = state.queries.find((x) => x.id === btn.dataset.delQid);
        if (item) confirmDeleteQuery(item);
      });
    });
  }

  async function loadDrivers() {
    const data = await api("/api/connections/drivers");
    const drivers = Object.values(data.drivers || {});
    $("driversList").innerHTML = drivers
      .map(
        (d) => `
      <div class="driver-card">
        <div class="query-card-title">${esc(d.display_name)}</div>
        <div class="query-card-meta" style="margin-bottom:4px">
          <span>Port ${d.default_port || "local"}</span>
          <span class="pill ${d.driver_installed ? "pill-ok" : "pill-warn"}">${d.driver_installed ? "Driver Installed" : "Sandbox Ready"}</span>
        </div>
        <div class="muted" style="font-size:11px">Native driver: <code>${esc(d.install_hint)}</code></div>
      </div>`
      )
      .join("");
  }

  async function loadHistory() {
    const data = await api("/api/connections/history?limit=40");
    const rows = data.events || [];
    if (!rows.length) {
      $("historyTableWrap").innerHTML = `<p class="muted" style="padding:10px">No query executions logged yet.</p>`;
      return;
    }
    $("historyTableWrap").innerHTML = `
      <table class="grid">
        <thead><tr><th>Time</th><th>Engine</th><th>Status</th><th>Rows</th><th>ms</th><th>Actor</th><th>SQL Preview</th></tr></thead>
        <tbody>
          ${rows
            .map(
              (r) => `
            <tr>
              <td>${esc((r.created_at || "").slice(11, 19))}</td>
              <td>${esc(r.engine.toUpperCase())}</td>
              <td><span class="pill ${r.success ? "pill-ok" : "pill-err"}">${r.success ? "OK" : "ERR"}</span></td>
              <td>${r.row_count}</td>
              <td>${r.execution_ms}</td>
              <td>${esc(r.actor)}</td>
              <td title="${esc(r.error_message || "")}">${esc(r.sql_preview)}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function insertAtCursor(text) {
    const ed = $("sqlEditor");
    const start = ed.selectionStart;
    const end = ed.selectionEnd;
    ed.value = ed.value.slice(0, start) + text + ed.value.slice(end);
    ed.selectionStart = ed.selectionEnd = start + text.length;
    ed.focus();
    updateLineNumbers();
  }

  // ---------- Query Execution & Renderers ----------

  function renderResultGrid(res) {
    state.lastResult = res;
    setDock("results");
    const meta = $("resultsMeta");
    const wrap = $("resultsTableWrap");

    if (!res.success) {
      meta.innerHTML = `<span style="color:#fca5a5"><strong>Execution Failed:</strong> ${esc(res.error)}</span><span>${res.execution_ms || 0} ms</span>`;
      wrap.innerHTML = `<div class="intel-wrap"><div class="card"><pre class="code-block">${esc(res.error)}</pre></div></div>`;
      return;
    }

    const emul = res.dialect_emulated ? `<span class="pill pill-ai">Dialect Sandbox Emulated</span>` : "";
    const warn = res.warnings && res.warnings.length ? `<div class="muted" style="font-size:11px;margin-top:2px">${esc(res.warnings.join(" | "))}</div>` : "";
    meta.innerHTML = `<div><span class="pill pill-ok">OK</span> ${res.row_count} row(s) &middot; ${res.execution_ms} ms ${emul}${warn}</div><span>${esc(res.statement_type)}</span>`;

    if (!res.columns || !res.columns.length) {
      wrap.innerHTML = `<p class="muted" style="padding:12px">Statement executed successfully. Rows affected: ${res.rows_affected || 0}.</p>`;
      return;
    }

    wrap.innerHTML = `
      <table class="grid">
        <thead><tr>${res.columns.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead>
        <tbody>
          ${res.rows
            .map((r) => `<tr>${r.map((v) => `<td>${v === null ? '<span class="muted">NULL</span>' : esc(v)}</td>`).join("")}</tr>`)
            .join("")}
        </tbody>
      </table>`;
  }

  function getSelectedOrFullSql() {
    const ed = $("sqlEditor");
    const start = ed.selectionStart;
    const end = ed.selectionEnd;
    if (typeof start === "number" && typeof end === "number" && end > start) {
      const selected = ed.value.slice(start, end).trim();
      if (selected) return { sql: selected, isSelection: true };
    }
    return { sql: ed.value.trim(), isSelection: false };
  }

  async function runCurrentSql() {
    const { sql, isSelection } = getSelectedOrFullSql();
    const cid = $("connectionSelect").value;
    if (!sql) {
      setStatus("Editor is empty.");
      return;
    }
    if (!cid) {
      setStatus("Select a database connection first.");
      return;
    }
    setStatus(isSelection ? "Executing selected SQL..." : "Executing query...");
    try {
      const res = await api("/api/connections/execute", {
        method: "POST",
        body: JSON.stringify({ connection_id: cid, sql }),
      });
      renderResultGrid(res);
      setStatus(
        res.success
          ? `${isSelection ? "Selection returned" : "Returned"} ${res.row_count} row(s) in ${res.execution_ms} ms`
          : `Error: ${res.error}`
      );
      loadHistory();
    } catch (e) {
      setStatus(`Execution error: ${e.message}`);
    }
  }

  async function explainPlanCurrentSql() {
    const { sql, isSelection } = getSelectedOrFullSql();
    const cid = $("connectionSelect").value;
    if (!sql) {
      setStatus("Editor is empty.");
      return;
    }
    if (!cid) {
      setStatus("Select a database connection first.");
      return;
    }
    setStatus(isSelection ? "Generating execution plan for selection..." : "Generating execution plan...");
    try {
      const res = await api("/api/connections/explain", {
        method: "POST",
        body: JSON.stringify({ connection_id: cid, sql }),
      });
      setDock("plan");
      const wrap = $("planContent");
      if (!res.success) {
        wrap.innerHTML = `<div class="card"><h4>Execution Plan (${esc((res.engine || "").toUpperCase())}) <span class="pill pill-err">FAILED</span></h4><pre class="code-block">${esc(res.error)}</pre></div>`;
        setStatus(`Explain plan error: ${res.error}`);
        loadHistory();
        return;
      }
      const emul = res.dialect_emulated ? `<span class="pill pill-ai">Sandbox Emulated</span>` : "";
      const warnHtml =
        res.warnings && res.warnings.length
          ? `<div class="card"><h4>Plan Warnings &amp; Index Hints <span class="pill pill-warn">${res.warnings.length}</span></h4><ul style="padding-left:18px;line-height:1.6">${res.warnings.map((w) => `<li>${esc(w)}</li>`).join("")}</ul></div>`
          : `<div class="card"><span class="pill pill-ok">No full table scan or temporary sort warnings detected.</span></div>`;
      const rowCols = res.plan_rows && res.plan_rows.length ? Object.keys(res.plan_rows[0]) : [];
      const tableHtml = rowCols.length
        ? `<div class="card"><h4>Plan Steps (${res.plan_rows.length})</h4><div class="table-wrap"><table class="grid"><thead><tr>${rowCols.map((c) => `<th>${esc(c)}</th>`).join("")}</tr></thead><tbody>${res.plan_rows.map((r) => `<tr>${rowCols.map((c) => `<td>${esc(r[c])}</td>`).join("")}</tr>`).join("")}</tbody></table></div></div>`
        : "";
      wrap.innerHTML = `
        <div class="card">
          <h4>Execution Plan (${esc((res.engine || "").toUpperCase())}) <span>${emul} <span class="pill pill-ok">${res.execution_ms} ms</span></span></h4>
          <pre class="code-block">${esc((res.plan_lines || []).join("\n") || "No plan lines returned.")}</pre>
        </div>
        ${warnHtml}
        ${tableHtml}`;
      setStatus(`Execution plan ready (${(res.plan_lines || []).length} step(s), ${res.execution_ms} ms)`);
      loadHistory();
    } catch (e) {
      setDock("plan");
      $("planContent").innerHTML = `<div class="card"><h4>Execution Plan <span class="pill pill-err">ERROR</span></h4><div class="muted">${esc(e.message)}</div></div>`;
      setStatus(`Explain plan error: ${e.message}`);
    }
  }

  function setEditorSql(sql) {
    $("sqlEditor").value = sql;
    const tab = activeTab();
    if (tab) tab.sql = sql;
    updateLineNumbers();
  }

  function showIntelError(title, err) {
    setDock("intelligence");
    $("intelligenceContent").innerHTML = `<div class="card"><h4>${esc(title)} <span class="pill pill-err">ERROR</span></h4><div class="muted">${esc(err.message || err)}</div></div>`;
    setStatus(`${title}: ${err.message || err}`);
  }

  async function validateCurrentSql() {
    const sql = $("sqlEditor").value;
    const dialect = $("dialectSelect").value;
    const cid = $("connectionSelect").value;
    setStatus("Validating SQL...");
    try {
      const res = await api("/api/queries/validate", {
        method: "POST",
        body: JSON.stringify({ sql, dialect, connection_id: cid }),
      });
      setDock("intelligence");
      $("intelligenceContent").innerHTML = `
      <div class="card">
        <h4>Validation Report (${esc(res.dialect.toUpperCase())}) <span class="pill ${res.valid ? "pill-ok" : "pill-err"}">${res.valid ? "VALID" : "INVALID"}</span></h4>
        <div class="muted">Statement: <strong>${esc(res.statement_type)}</strong> &middot; Read-Only: ${res.is_read_only} &middot; Safe: ${res.is_safe}</div>
      </div>
      ${
        res.issues.length
          ? res.issues
              .map(
                (i) => `
          <div class="card">
            <h4>${esc(i.code)} (${esc(i.category)}) <span class="pill ${i.severity === "ERROR" ? "pill-err" : "pill-warn"}">${esc(i.severity)}</span></h4>
            <div>${esc(i.message)}</div>
            ${i.suggestion ? `<div class="muted" style="margin-top:4px">Suggestion: ${esc(i.suggestion)}</div>` : ""}
          </div>`
              )
              .join("")
          : `<div class="card"><span class="pill pill-ok">No syntax, dialect, schema, or safety issues found.</span></div>`
      }`;
      setStatus(res.valid ? "Validation passed" : `Validation found ${res.error_count} error(s)`);
    } catch (e) {
      showIntelError("Validation Failed", e);
    }
  }

  async function formatCurrentSql() {
    const sql = $("sqlEditor").value;
    try {
      const res = await api("/api/queries/format", { method: "POST", body: JSON.stringify({ sql }) });
      setEditorSql(res.formatted_sql);
      setStatus("SQL formatted");
    } catch (e) {
      setStatus(`Format error: ${e.message}`);
    }
  }

  async function explainCurrentSql() {
    const sql = $("sqlEditor").value.trim();
    if (!sql) return;
    setStatus("Micro-SQL-LLM analyzing SQL...");
    try {
      const res = await api("/api/llm/understand", {
        method: "POST",
        body: JSON.stringify({ sql, dialect: $("dialectSelect").value }),
      });
      setDock("intelligence");
      $("intelligenceContent").innerHTML = `
      <div class="card">
        <h4>SQL Understanding (${esc(res.dialect_name)}) <span class="pill pill-ai">${res.neural_telemetry.latency_ms} ms</span></h4>
        <p style="margin-bottom:8px">${esc(res.summary)}</p>
        <div class="muted"><strong>Micro-LLM Neural Summary:</strong> ${esc(res.neural_explanation)}</div>
        <div class="muted" style="margin-top:6px">Detected Dialect: <strong>${esc(res.detected_dialect)}</strong> &middot; Neural Perplexity: ${res.neural_telemetry.perplexity}</div>
      </div>
      <div class="card">
        <h4>Execution Flow &amp; AST Structure</h4>
        <ul style="padding-left:18px;line-height:1.6">
          ${res.execution_flow.map((s) => `<li>${esc(s)}</li>`).join("")}
        </ul>
      </div>`;
      setStatus("SQL explanation ready");
    } catch (e) {
      showIntelError("Explain Failed", e);
    }
  }

  async function reviewCurrentSql() {
    const sql = $("sqlEditor").value.trim();
    if (!sql) return;
    setStatus("Micro-SQL-LLM reviewing SQL...");
    try {
      const res = await api("/api/llm/review", {
        method: "POST",
        body: JSON.stringify({ sql, dialect: $("dialectSelect").value, connection_id: $("connectionSelect").value }),
      });
      setDock("intelligence");
      const gradeClass = res.quality_score >= 80 ? "pill-ok" : res.quality_score >= 60 ? "pill-warn" : "pill-err";
      $("intelligenceContent").innerHTML = `
      <div class="card">
        <h4>Enterprise Code Review <span class="pill ${gradeClass}">Score ${res.quality_score}/100 (Grade ${esc(res.grade)})</span></h4>
        <p style="margin-bottom:6px">${esc(res.summary)}</p>
        <div class="muted"><strong>Micro-LLM Neural Review:</strong> ${esc(res.neural_review_summary)}</div>
        <div class="muted" style="margin-top:4px">Neural Flagged Risks: ${res.neural_flagged_risks.length ? res.neural_flagged_risks.map((r) => `<span class="pill pill-warn">${esc(r)}</span>`).join(" ") : '<span class="pill pill-ok">None</span>'} &middot; ${res.neural_telemetry.latency_ms} ms</div>
      </div>
      ${res.findings
        .map(
          (f) => `
        <div class="card">
          <h4>[${esc(f.rule_id)}] ${esc(f.title)} <span class="pill ${f.severity === "CRITICAL" || f.severity === "HIGH" ? "pill-err" : "pill-warn"}">${esc(f.severity)}</span></h4>
          <div class="muted">${esc(f.description)}</div>
          <div style="margin-top:4px;color:#93c5fd">Recommendation: ${esc(f.recommendation)}</div>
        </div>`
        )
        .join("")}`;
      setStatus(`Review complete: Grade ${res.grade} (${res.quality_score}/100)`);
    } catch (e) {
      showIntelError("Review Failed", e);
    }
  }

  async function optimizeCurrentSql() {
    const sql = $("sqlEditor").value.trim();
    if (!sql) return;
    setStatus("Micro-SQL-LLM optimizing SQL...");
    try {
      const res = await api("/api/llm/optimize", {
        method: "POST",
        body: JSON.stringify({
          sql,
          dialect: $("dialectSelect").value,
          connection_id: $("connectionSelect").value,
        }),
      });
      setDock("intelligence");
      $("intelligenceContent").innerHTML = `
      <div class="card">
        <h4>SQL Optimizer (${esc(res.dialect.toUpperCase())}) <span class="pill pill-ok">Score ${res.before_score} &rarr; ${res.after_score}</span></h4>
        <div style="display:flex;gap:8px;margin-bottom:8px">
          <button id="btnApplyOptimized" class="btn btn-primary">Apply Optimized SQL to Editor</button>
          <span class="pill pill-ai">Neural ${res.neural_telemetry.latency_ms} ms</span>
        </div>
        <pre class="code-block">${esc(res.optimized_sql)}</pre>
      </div>
      ${
        res.changes.length
          ? `<div class="card"><h4>Applied Optimizations</h4>${res.changes
              .map((c) => `<div style="margin-bottom:6px"><strong>[${esc(c.rule_id)}] ${esc(c.title)}</strong> <span class="pill">${esc(c.impact)}</span><div class="muted">${esc(c.explanation)}</div></div>`)
              .join("")}</div>`
          : `<div class="card"><div class="muted">Query is already clean; formatting normalized.</div></div>`
      }
      ${
        res.index_recommendations.length
          ? `<div class="card"><h4>Index / Statistics Recommendations</h4><pre class="code-block">${esc(res.index_recommendations.join("\n"))}</pre></div>`
          : ""
      }
      ${res.diff ? `<div class="card"><h4>Unified Diff</h4><pre class="code-block">${esc(res.diff)}</pre></div>` : ""}`;
      $("btnApplyOptimized").addEventListener("click", () => {
        setEditorSql(res.optimized_sql);
        setStatus("Applied optimized SQL");
      });
      setStatus(`Optimization complete (${res.changes.length} rewrites)`);
    } catch (e) {
      showIntelError("Optimization Failed", e);
    }
  }

  async function translateCurrentSql() {
    const sql = $("sqlEditor").value.trim();
    if (!sql) return;
    const src = $("dialectSelect").value;
    const dst = $("translateTarget").value;
    setStatus(`Translating ${src} -> ${dst}...`);
    try {
      const res = await api("/api/llm/translate", {
        method: "POST",
        body: JSON.stringify({ sql, source_dialect: src, target_dialect: dst }),
      });
      setDock("intelligence");
      $("intelligenceContent").innerHTML = `
      <div class="card">
        <h4>Translated: ${esc(res.source_dialect.toUpperCase())} &rarr; ${esc(res.target_dialect.toUpperCase())} <span class="pill ${res.validation.valid ? "pill-ok" : "pill-warn"}">${res.validation.valid ? "VALID" : "CHECK"}</span></h4>
        <button id="btnApplyTranslated" class="btn btn-primary" style="margin-bottom:8px">Load Translated SQL &amp; Switch Dialect</button>
        <pre class="code-block">${esc(res.translated_sql)}</pre>
        <ul style="padding-left:18px;margin-top:8px" class="muted">${res.transformations.map((t) => `<li>${esc(t)}</li>`).join("")}</ul>
      </div>`;
      $("btnApplyTranslated").addEventListener("click", () => {
        setEditorSql(res.translated_sql);
        $("dialectSelect").value = dst;
        activeTab().dialect = dst;
        renderTabs();
      });
      setStatus(`Translated to ${dst.toUpperCase()}`);
    } catch (e) {
      showIntelError("Translation Failed", e);
    }
  }

  // ---------- Autonomous Agent & Generator ----------

  async function generateSqlOnly() {
    const prompt = $("agentPrompt").value.trim();
    if (!prompt) return;
    setStatus("Micro-SQL-LLM generating SQL...");
    try {
      const res = await api("/api/llm/generate", {
        method: "POST",
        body: JSON.stringify({
          prompt,
          dialect: $("dialectSelect").value,
          connection_id: $("connectionSelect").value,
        }),
      });
      setEditorSql(res.sql);
      $("agentOutput").innerHTML = `
      <div class="card">
        <h4>Generated ${esc(res.dialect.toUpperCase())} SQL <span class="pill pill-ai">${res.neural_telemetry.latency_ms} ms</span></h4>
        <pre class="code-block">${esc(res.sql)}</pre>
        <ul style="padding-left:18px;margin-top:8px" class="muted">${res.rationale.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>
      </div>`;
      setStatus("Generated SQL loaded into editor");
    } catch (e) {
      $("agentOutput").innerHTML = `<div class="card"><span class="pill pill-err">Error</span> ${esc(e.message)}</div>`;
      setStatus(`Generation error: ${e.message}`);
    }
  }

  async function runAgent() {
    const mode = $("agentMode").value;
    const prompt = $("agentPrompt").value.trim();
    const sql = $("sqlEditor").value.trim();
    const cid = $("connectionSelect").value;
    setStatus("Autonomous SQL Agent running...");
    $("agentOutput").innerHTML = `<p class="muted">Agent executing plan &rarr; validate &rarr; run &rarr; verify...</p>`;

    try {
      const res = await api("/api/agent/run", {
        method: "POST",
        body: JSON.stringify({
          connection_id: cid,
          mode,
          prompt,
          sql,
          dialect: $("dialectSelect").value,
          max_retries: 2,
          verify_equivalence: true,
        }),
      });

      const vClass = res.verdict === "VERIFIED" ? "pill-ok" : res.verdict === "BLOCKED" || res.verdict === "FAILED" ? "pill-err" : "pill-warn";
      $("agentOutput").innerHTML = `
        <div class="card">
          <h4>Agent Verdict <span class="pill ${vClass}">${esc(res.verdict)}</span></h4>
          <p class="muted" style="margin-bottom:8px">${esc(res.summary)} (${res.total_duration_ms} ms)</p>
          ${res.final_sql ? `<button id="btnLoadAgentSql" class="btn btn-primary" style="width:100%;margin-bottom:6px">Load Verified SQL to Editor</button><pre class="code-block">${esc(res.final_sql)}</pre>` : ""}
        </div>
        ${res.steps
          .map(
            (s) => `
          <div class="step-card ${esc(s.status)}">
            <div class="step-hdr">
              <span>${s.step_number}. ${esc(s.tool)}</span>
              <span>${esc(s.status)} &middot; ${s.duration_ms}ms</span>
            </div>
            <div class="muted">${esc(s.summary)}</div>
          </div>`
          )
          .join("")}`;

      if ($("btnLoadAgentSql")) {
        $("btnLoadAgentSql").addEventListener("click", () => {
          setEditorSql(res.final_sql);
        });
      }
      if (res.query_result) {
        renderResultGrid(res.query_result);
      }
      loadHistory();
      setStatus(`Agent finished: ${res.verdict}`);
    } catch (e) {
      $("agentOutput").innerHTML = `<div class="card"><span class="pill pill-err">Error</span> ${esc(e.message)}</div>`;
      setStatus(`Agent error: ${e.message}`);
    }
  }

  // ---------- Save / Versions / Import / Export ----------

  function saveCurrentQuery() {
    const tab = activeTab();
    const sql = $("sqlEditor").value.trim();
    if (!sql) return;
    if (tab.savedId) {
      openModal(
        `Save New Version: ${tab.title}`,
        `
        <form id="saveVersionForm" class="form-grid">
          <div class="form-field full">
            <label>Version Note</label>
            <input name="version_note" value="Edited in MicroSQL Studio" required />
          </div>
          <div class="form-field full modal-actions">
            <button type="button" id="btnCancelSaveVer" class="btn btn-ghost">Cancel</button>
            <button type="submit" class="btn btn-primary">Save New Version</button>
          </div>
        </form>`
      );
      $("btnCancelSaveVer").addEventListener("click", closeModal);
      $("saveVersionForm").addEventListener("submit", async (e) => {
        e.preventDefault();
        const fd = new FormData(e.target);
        const note = String(fd.get("version_note") || "").trim() || "Updated";
        try {
          const updated = await api(`/api/queries/${encodeURIComponent(tab.savedId)}`, {
            method: "PUT",
            body: JSON.stringify({
              sql_text: sql,
              dialect: $("dialectSelect").value,
              connection_id: $("connectionSelect").value,
              version_note: note,
            }),
          });
          closeModal();
          setStatus(`Saved '${updated.name}' (v${updated.version})`);
          loadLibrary();
        } catch (err) {
          showModalError(`Save error: ${err.message}`);
          setStatus(`Save error: ${err.message}`);
        }
      });
    } else {
      const defaultName = tab.title.replace(/\.sql$/i, "") || "Untitled Query";
      const defaultFolder = $("dialectSelect").value.toUpperCase() || "General";
      openModal(
        "Save Query to Library",
        `
        <form id="saveNewQueryForm" class="form-grid">
          <div class="form-field full">
            <label>Query Name</label>
            <input name="name" value="${esc(defaultName)}" required />
          </div>
          <div class="form-field">
            <label>Folder</label>
            <input name="folder" value="${esc(defaultFolder)}" required />
          </div>
          <div class="form-field">
            <label>Tags (comma-separated)</label>
            <input name="tags" placeholder="finance, analytics" />
          </div>
          <div class="form-field full">
            <label>Description</label>
            <input name="description" placeholder="Optional query description" />
          </div>
          <div class="form-field full modal-actions">
            <button type="button" id="btnCancelSaveNew" class="btn btn-ghost">Cancel</button>
            <button type="submit" class="btn btn-primary">Save Query</button>
          </div>
        </form>`
      );
      $("btnCancelSaveNew").addEventListener("click", closeModal);
      $("saveNewQueryForm").addEventListener("submit", async (e) => {
        e.preventDefault();
        const fd = new FormData(e.target);
        const name = String(fd.get("name") || "").trim() || "Untitled Query";
        const folder = String(fd.get("folder") || "").trim() || "General";
        const description = String(fd.get("description") || "").trim();
        const tags = String(fd.get("tags") || "")
          .split(",")
          .map((t) => t.trim())
          .filter(Boolean);
        try {
          const created = await api("/api/queries", {
            method: "POST",
            body: JSON.stringify({
              name,
              folder,
              description,
              tags,
              dialect: $("dialectSelect").value,
              connection_id: $("connectionSelect").value,
              sql_text: sql,
            }),
          });
          tab.savedId = created.id;
          tab.title = created.name;
          renderTabs();
          closeModal();
          setStatus(`Created saved query '${created.name}'`);
          loadLibrary();
        } catch (err) {
          showModalError(`Save error: ${err.message}`);
          setStatus(`Save error: ${err.message}`);
        }
      });
    }
  }

  async function showVersionsModal() {
    const tab = activeTab();
    if (!tab.savedId) {
      openModal(
        "Version History",
        `
        <p class="muted">Save this query to the library first to track version history and enable one-click restore.</p>
        <div class="modal-actions">
          <button id="btnCloseNoVer" class="btn btn-ghost">Close</button>
          <button id="btnSaveFromVer" class="btn btn-primary">Save Query Now</button>
        </div>`
      );
      $("btnCloseNoVer").addEventListener("click", closeModal);
      $("btnSaveFromVer").addEventListener("click", () => {
        closeModal();
        saveCurrentQuery();
      });
      return;
    }
    try {
      const data = await api(`/api/queries/${encodeURIComponent(tab.savedId)}/versions`);
      const html = (data.versions || [])
        .map(
          (v) => `
      <div class="card">
        <h4>v${v.version} — ${esc(v.note)} <button class="btn-xs restore-ver" data-ver="${v.version}">Restore</button></h4>
        <div class="muted">${esc(v.created_at)} &middot; ${esc(v.dialect)}</div>
        <pre class="code-block">${esc(v.sql_text)}</pre>
      </div>`
        )
        .join("");
      openModal(`Version History: ${tab.title}`, html || "<p class='muted'>No versions found.</p>");
      document.querySelectorAll(".restore-ver").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            const restored = await api(`/api/queries/${encodeURIComponent(tab.savedId)}/restore`, {
              method: "POST",
              body: JSON.stringify({ version: Number(btn.dataset.ver) }),
            });
            setEditorSql(restored.sql_text);
            if (restored.dialect) {
              $("dialectSelect").value = restored.dialect;
              tab.dialect = restored.dialect;
              renderTabs();
            }
            closeModal();
            loadLibrary();
            setStatus(`Restored v${btn.dataset.ver}`);
          } catch (e) {
            showModalError(`Restore error: ${e.message}`);
            setStatus(`Restore error: ${e.message}`);
          }
        });
      });
    } catch (e) {
      openModal("Version History", `<p class="muted" style="color:#fca5a5">${esc(e.message)}</p>`);
      setStatus(`Versions error: ${e.message}`);
    }
  }

  function downloadFile(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function showNewConnectionModal() {
    openModal(
      "Add Enterprise Database Connection",
      `
      <form id="newConnForm" class="form-grid">
        <div class="form-field full"><label>Connection Name</label><input name="name" required placeholder="e.g. Prod Oracle ERP" /></div>
        <div class="form-field"><label>Engine</label>
          <select name="engine">
            <option value="oracle">Oracle</option>
            <option value="teradata">Teradata</option>
            <option value="mssql">Microsoft SQL Server</option>
            <option value="mysql">MySQL</option>
            <option value="sqlite">SQLite</option>
          </select>
        </div>
        <div class="form-field"><label>Host</label><input name="host" placeholder="db.company.internal" /></div>
        <div class="form-field"><label>Port</label><input name="port" type="number" value="1521" /></div>
        <div class="form-field"><label>Database / Schema</label><input name="database" placeholder="ERP_PROD" /></div>
        <div class="form-field"><label>Oracle Service Name</label><input name="service_name" placeholder="ORCLPDB1" /></div>
        <div class="form-field"><label>Username</label><input name="username" /></div>
        <div class="form-field"><label>Password (Fernet Encrypted)</label><input name="password" type="password" /></div>
        <div class="form-field full" style="flex-direction:row;gap:14px;align-items:center">
          <label><input type="checkbox" name="read_only" checked /> Read-Only Guardrail</label>
          <label><input type="checkbox" name="use_sandbox_emulation" /> Emulate via Local Sandbox</label>
        </div>
        <div class="form-field full"><button type="submit" class="btn btn-primary">Save Encrypted Connection</button></div>
      </form>`
    );
    const engineDefaults = { oracle: 1521, teradata: 1025, mssql: 1433, mysql: 3306, sqlite: 0 };
    const formEl = $("newConnForm");
    formEl.querySelector('select[name="engine"]').addEventListener("change", (ev) => {
      formEl.querySelector('input[name="port"]').value = engineDefaults[ev.target.value] ?? 0;
    });
    formEl.addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData(e.target);
      try {
        await api("/api/connections", {
          method: "POST",
          body: JSON.stringify({
            name: fd.get("name"),
            engine: fd.get("engine"),
            host: fd.get("host") || "",
            port: Number(fd.get("port") || 0),
            database: fd.get("database") || "",
            service_name: fd.get("service_name") || "",
            username: fd.get("username") || "",
            password: fd.get("password") || "",
            read_only: fd.get("read_only") === "on",
            use_sandbox_emulation: fd.get("use_sandbox_emulation") === "on",
          }),
        });
        closeModal();
        await loadConnections();
        setStatus("Saved encrypted database connection");
      } catch (err) {
        showModalError(`Connection save error: ${err.message}`);
        setStatus(`Connection save error: ${err.message}`);
      }
    });
  }

  function showModelInfoModal() {
    const m = state.modelInfo;
    if (!m) return;
    openModal(
      `Micro-SQL-LLM Telemetry: ${m.model_name}`,
      `
      <div class="card">
        <h4>Architecture &amp; Footprint</h4>
        <div class="muted" style="line-height:1.7">
          <div><strong>Architecture:</strong> ${esc(m.architecture)}</div>
          <div><strong>Parameters:</strong> ${m.parameters.toLocaleString()} (${m.parameters_millions}M)</div>
          <div><strong>INT8 Quantized Disk Size:</strong> ${m.quantized_disk_kb} KB (${m.quantized_disk_mb} MB) — ${m.compression_ratio}x compression</div>
          <div><strong>Runtime:</strong> ${esc(m.inference_runtime)}</div>
          <div><strong>Vocab / Layers / Heads / Dim:</strong> ${m.vocab_size} vocab &middot; ${m.n_layers}L &middot; ${m.n_heads}Q/${m.n_kv_heads}KV &middot; d=${m.d_model}</div>
        </div>
      </div>
      <div class="card">
        <h4>Training &amp; Quantization Verification Metrics</h4>
        <pre class="code-block">${esc(JSON.stringify(m.training_metrics, null, 2))}</pre>
      </div>`
    );
  }

  // ---------- Event Wiring ----------

  document.querySelectorAll(".side-tab").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll(".side-tab").forEach((x) => x.classList.remove("active"));
      document.querySelectorAll(".side-panel").forEach((p) => p.classList.remove("active"));
      b.classList.add("active");
      $(`side-${b.dataset.side}`).classList.add("active");
    });
  });

  document.querySelectorAll(".dock-tab").forEach((b) => {
    b.addEventListener("click", () => setDock(b.dataset.dock));
  });

  $("sqlEditor").addEventListener("input", () => {
    activeTab().sql = $("sqlEditor").value;
    updateLineNumbers();
  });
  $("sqlEditor").addEventListener("scroll", () => {
    $("lineNumbers").scrollTop = $("sqlEditor").scrollTop;
  });
  $("sqlEditor").addEventListener("keyup", () => {
    const pos = $("sqlEditor").selectionStart;
    const before = $("sqlEditor").value.slice(0, pos).split("\n");
    $("cursorPos").textContent = `Ln ${before.length}, Col ${before[before.length - 1].length + 1}`;
  });
  $("sqlEditor").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      runCurrentSql();
      return;
    }
    if (e.key === "Tab") {
      e.preventDefault();
      const ed = $("sqlEditor");
      const val = ed.value;
      const start = ed.selectionStart;
      const end = ed.selectionEnd;
      const indent = "  ";
      if (start === end && !e.shiftKey) {
        ed.value = val.slice(0, start) + indent + val.slice(end);
        ed.selectionStart = ed.selectionEnd = start + indent.length;
      } else if (start === end && e.shiftKey) {
        const lineStart = start === 0 ? 0 : val.lastIndexOf("\n", start - 1) + 1;
        const nlIdx = val.indexOf("\n", lineStart);
        const lineEnd = nlIdx === -1 ? val.length : nlIdx;
        const line = val.slice(lineStart, lineEnd);
        const stripped = line.startsWith("  ") ? line.slice(2) : line.startsWith("\t") || line.startsWith(" ") ? line.slice(1) : line;
        const removed = line.length - stripped.length;
        if (removed > 0) {
          ed.value = val.slice(0, lineStart) + stripped + val.slice(lineEnd);
          const nextPos = Math.max(lineStart, start - removed);
          ed.selectionStart = ed.selectionEnd = nextPos;
        }
      } else {
        const lineStart = start === 0 ? 0 : val.lastIndexOf("\n", start - 1) + 1;
        const trailingNl = end > start && val[end - 1] === "\n";
        const blockEnd = trailingNl ? end - 1 : end;
        const block = val.slice(lineStart, blockEnd);
        const lines = block.split("\n");
        let newBlock;
        let firstDelta = 0;
        if (e.shiftKey) {
          newBlock = lines
            .map((ln, idx) => {
              const stripped = ln.startsWith("  ") ? ln.slice(2) : ln.startsWith("\t") || ln.startsWith(" ") ? ln.slice(1) : ln;
              if (idx === 0) firstDelta = -(ln.length - stripped.length);
              return stripped;
            })
            .join("\n");
        } else {
          firstDelta = indent.length;
          newBlock = lines.map((ln) => indent + ln).join("\n");
        }
        ed.value = val.slice(0, lineStart) + newBlock + val.slice(blockEnd);
        ed.selectionStart = Math.max(lineStart, start + firstDelta);
        ed.selectionEnd = lineStart + newBlock.length + (trailingNl ? 1 : 0);
      }
      activeTab().sql = ed.value;
      updateLineNumbers();
    }
  });

  $("connectionSelect").addEventListener("change", () => {
    syncDialectWithConnection();
    renderConnectionsPanel();
    loadSchema();
  });
  $("dialectSelect").addEventListener("change", () => {
    activeTab().dialect = $("dialectSelect").value;
    renderTabs();
  });

  $("btnRun").addEventListener("click", runCurrentSql);
  $("btnExplainPlan").addEventListener("click", explainPlanCurrentSql);
  $("btnValidate").addEventListener("click", validateCurrentSql);
  $("btnFormat").addEventListener("click", formatCurrentSql);
  $("btnUnderstand").addEventListener("click", explainCurrentSql);
  $("btnReview").addEventListener("click", reviewCurrentSql);
  $("btnOptimize").addEventListener("click", optimizeCurrentSql);
  $("btnTranslate").addEventListener("click", translateCurrentSql);
  $("btnSaveQuery").addEventListener("click", saveCurrentQuery);
  $("btnVersions").addEventListener("click", showVersionsModal);
  $("btnDownloadSql").addEventListener("click", () => {
    const name = (activeTab().title || "query").replace(/[^a-z0-9_.-]/gi, "_") + ".sql";
    downloadFile(name.replace(/\.sql\.sql$/i, ".sql"), $("sqlEditor").value, "text/sql");
  });
  $("importSqlInput").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (!f) return;
    const reader = new FileReader();
    reader.onload = () => openTab({ title: f.name, sql: String(reader.result || ""), dialect: $("dialectSelect").value });
    reader.readAsText(f);
    e.target.value = "";
  });
  $("btnNewTab").addEventListener("click", () => openTab({ title: `Query_${state.tabs.length + 1}.sql`, sql: "", dialect: $("dialectSelect").value }));
  $("btnRefreshSchema").addEventListener("click", loadSchema);
  $("btnRefreshHistory").addEventListener("click", loadHistory);
  $("querySearchInput").addEventListener("input", loadLibrary);
  $("btnGenerateOnly").addEventListener("click", generateSqlOnly);
  $("btnRunAgent").addEventListener("click", runAgent);
  $("btnNewConn").addEventListener("click", showNewConnectionModal);
  $("btnDeleteConn").addEventListener("click", () => {
    const cid = $("connectionSelect").value;
    if (cid) confirmDeleteConnection(cid);
  });
  $("btnModelInfo").addEventListener("click", showModelInfoModal);
  $("btnTestConn").addEventListener("click", async () => {
    const cid = $("connectionSelect").value;
    if (!cid) {
      setStatus("No active connection selected.");
      return;
    }
    try {
      const res = await api(`/api/connections/${encodeURIComponent(cid)}/test`, { method: "POST" });
      setStatus(res.connected ? `Connected: ${res.server_version} (${res.latency_ms} ms)` : `Connection failed: ${res.error}`);
    } catch (e) {
      setStatus(`Connection test error: ${e.message}`);
    }
  });
  function csvCell(v) {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }
  $("btnExportCsv").addEventListener("click", () => {
    if (!state.lastResult || !state.lastResult.columns) return;
    const csv = [state.lastResult.columns.map(csvCell).join(",")]
      .concat(state.lastResult.rows.map((r) => r.map(csvCell).join(",")))
      .join("\n");
    downloadFile("query_results.csv", csv, "text/csv");
  });
  $("btnExportJson").addEventListener("click", () => {
    if (!state.lastResult || !state.lastResult.columns) return;
    const objs = state.lastResult.rows.map((r) => Object.fromEntries(state.lastResult.columns.map((c, i) => [c, r[i]])));
    downloadFile("query_results.json", JSON.stringify(objs, null, 2), "application/json");
  });
  $("modalClose").addEventListener("click", closeModal);
  $("modalOverlay").addEventListener("click", (e) => {
    if (e.target === $("modalOverlay")) closeModal();
  });

  // Boot
  renderTabs();
  $("sqlEditor").value = state.tabs[0].sql;
  updateLineNumbers();
  loadModelInfo();
  loadConnections();
  loadLibrary();
  loadDrivers();
  loadHistory();
})();
