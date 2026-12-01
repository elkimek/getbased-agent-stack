/* Activity tab — per-tool usage + recent call feed.
 *
 * Auto-refreshes every 10s while the tab is visible, so you can watch
 * your agent's activity live without reloading. Polling stops when the
 * user switches to another tab (handled by the visibilitychange hook).
 */

import { authed } from "../app.js";
import { showConfirm, showAlert } from "../modals.js";

let _refreshTimer = null;
let _activeRoot = null;
let _visibilityWired = false;

function _stopPolling() {
  if (_refreshTimer) {
    clearInterval(_refreshTimer);
    _refreshTimer = null;
  }
}

function _startPolling(root) {
  _stopPolling();
  _refreshTimer = setInterval(() => {
    if (document.hidden || root.hidden) {
      _stopPolling();
      return;
    }
    load(root);
  }, 10_000);
}

function _errMessage(body, status, statusText) {
  const raw = (body && (body.error ?? body.detail)) ?? `HTTP ${status}`;
  if (typeof raw === "string") return raw;
  try {
    return JSON.stringify(raw);
  } catch {
    return statusText || `HTTP ${status}`;
  }
}

async function j(path, opts = {}) {
  const r = await authed(path, opts);
  if (!r.ok) {
    const body = await r.json().catch(() => null);
    throw new Error(_errMessage(body, r.status, r.statusText));
  }
  return r.json();
}

function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

function fmtTime(ts) {
  // Server emits seconds since epoch as a float
  return new Date(ts * 1000).toLocaleTimeString();
}

function fmtMs(ms) {
  if (ms == null) return "—";
  if (ms < 1000) return `${ms} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

function fmtRate(r) {
  return r == null ? "—" : `${(r * 100).toFixed(1)}%`;
}

async function load(root) {
  try {
    const data = await j("/api/activity?limit=200");
    const stats = data.stats;
    const records = (data.records || []).slice().reverse(); // newest first in UI

    const topStats = `
      <div class="stat-cards">
        <div class="stat-card"><div class="stat-v">${stats.total_calls}</div><div class="stat-l">calls scanned</div></div>
        <div class="stat-card"><div class="stat-v">${stats.total_errors}</div><div class="stat-l">faults</div></div>
        <div class="stat-card"><div class="stat-v">${fmtRate(stats.overall_error_rate)}</div><div class="stat-l">fault rate</div></div>
        <div class="stat-card" title="Number of distinct MCP tools that have been called at least once."><div class="stat-v">${stats.tools.length}</div><div class="stat-l">tools online</div></div>
      </div>
    `;

    const perTool = stats.tools.length
      ? `
        <table class="tool-stats">
          <thead><tr>
            <th>Tool</th><th>Calls</th><th>Faults</th><th>Fault rate</th><th>P50</th><th>P95</th>
          </tr></thead>
          <tbody>
            ${stats.tools
              .map(
                (t) => `<tr>
                  <td><code>${esc(t.tool)}</code></td>
                  <td>${t.calls}</td>
                  <td>${t.errors}</td>
                  <td>${fmtRate(t.error_rate)}</td>
                  <td>${fmtMs(t.p50_ms)}</td>
                  <td>${fmtMs(t.p95_ms)}</td>
                </tr>`
              )
              .join("")}
          </tbody>
        </table>
      `
      : '<p class="dim">No tool calls logged yet. Wire up your agent first — head to the <button type="button" class="link" data-link-tab="mcp">MCP tab</button> to grab its config.</p>';

    const feed = records.length
      ? `<ul class="activity-feed">
          ${records
            .map(
              (r) => `<li class="feed-row ${r.ok ? "" : "err"}">
                <span class="feed-t">${fmtTime(r.ts)}</span>
                <span class="feed-tool"><code>${esc(r.tool)}</code></span>
                <span class="feed-d">${fmtMs(r.duration_ms)}</span>
                <span class="feed-s">${r.ok ? "OK" : esc(r.error || "err")}</span>
              </li>`
            )
            .join("")}
        </ul>`
      : '<p class="dim">No recent activity.</p>';

    root.innerHTML = `
      <section class="panel">
        <div class="panel-head">
          <h2>Signal Health</h2>
          <div class="panel-sub">Tape: <code>${esc(data.log_path)}</code> · <button id="clear-log" class="ghost danger">clear tape</button></div>
        </div>
        ${topStats}
        ${perTool}
      </section>

      <section class="panel">
        <div class="panel-head"><h2>Live Call Tape</h2><div class="panel-sub">newest first · sweeps every 10s</div></div>
        ${feed}
      </section>
    `;

    // Cross-tab link from empty state → MCP tab
    root.querySelectorAll("[data-link-tab]").forEach((a) => {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        const btn = document.querySelector(`.tab[data-tab="${a.dataset.linkTab}"]`);
        if (btn) btn.click();
      });
    });

    root.querySelector("#clear-log").addEventListener("click", async () => {
      const ok = await showConfirm(
        "Clear the activity log? The file on disk will be deleted.",
        { okLabel: "Clear", danger: true }
      );
      if (!ok) return;
      try {
        await j("/api/activity", { method: "DELETE" });
        load(root);
      } catch (err) {
        await showAlert(err.message, { tone: "error" });
      }
    });
  } catch (err) {
    root.innerHTML = `<p class="err">${esc(err.message)}</p>`;
  }
}

export async function render(root) {
  _activeRoot = root;
  root.innerHTML = '<p class="dim">Loading…</p>';
  await load(root);

  if (!_visibilityWired) {
    _visibilityWired = true;
    document.addEventListener("visibilitychange", () => {
      if (document.hidden || !_activeRoot || _activeRoot.hidden) {
        _stopPolling();
      } else {
        load(_activeRoot);
        _startPolling(_activeRoot);
      }
    });
  }

  _startPolling(root);
}
