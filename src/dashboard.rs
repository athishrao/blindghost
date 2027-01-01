//! Embedded zero-dependency local dashboard served at `/__blindghost/`.
//!
//! Styled identically to `site/style.css` (dark editorial theme + blindghosted
//! ghost mascot). By default shows **zero raw secrets**: only aggregate counts,
//! rule IDs, request latency, blocked requests, and session controls
//! (passthrough toggle + session allowlist to unhide specific strings).
//! Requests from other websites are refused (see `proxy::handle_dashboard`).

use std::collections::{BTreeMap, VecDeque};
use std::time::{SystemTime, UNIX_EPOCH};

use hyper::header::{CONTENT_LENGTH, CONTENT_TYPE};
use hyper::{Method, Response, StatusCode};
use serde_json::{json, Value};

use crate::proxy::ProxyBody;

const MAX_RECENT_EVENTS: usize = 50;
const MARK_PNG: &[u8] = include_bytes!("../site/assets/mark.png");

#[derive(Debug, Clone)]
pub struct RequestEvent {
    pub id: String,
    pub timestamp_ms: u64,
    pub provider: String,
    pub path: String,
    pub status: String,
    pub replacements: usize,
    pub latency_ms: f64,
}

#[derive(Debug, Default)]
pub struct SessionStats {
    pub total_requests: usize,
    pub blocked_requests: usize,
    pub total_replacements: usize,
    pub counts_by_rule: BTreeMap<String, usize>,
    pub recent: VecDeque<RequestEvent>,
}

impl SessionStats {
    pub fn record_forwarded(
        &mut self,
        id: String,
        provider: &str,
        path: &str,
        counts: &BTreeMap<&'static str, usize>,
        replacements: usize,
        latency_ms: f64,
        passthrough: bool,
    ) {
        self.total_requests += 1;
        self.total_replacements += replacements;
        for (&rule, &n) in counts {
            *self.counts_by_rule.entry(rule.to_string()).or_insert(0) += n;
        }
        let status = if passthrough {
            "passthrough"
        } else if replacements > 0 {
            "scrubbed"
        } else {
            "clean"
        };
        self.push_event(RequestEvent {
            id,
            timestamp_ms: now_ms(),
            provider: provider.to_string(),
            path: path.to_string(),
            status: status.to_string(),
            replacements,
            latency_ms,
        });
    }

    pub fn record_blocked(&mut self, id: String, provider: &str, path: &str, reason: &str) {
        self.total_requests += 1;
        self.blocked_requests += 1;
        self.push_event(RequestEvent {
            id,
            timestamp_ms: now_ms(),
            provider: provider.to_string(),
            path: path.to_string(),
            status: format!("blocked ({reason})"),
            replacements: 0,
            latency_ms: 0.0,
        });
    }

    fn push_event(&mut self, event: RequestEvent) {
        if self.recent.len() >= MAX_RECENT_EVENTS {
            self.recent.pop_back();
        }
        self.recent.push_front(event);
    }

    pub fn to_json(
        &self,
        vault_entries: usize,
        passthrough: bool,
        egress_guard: bool,
        allowlist: &[String],
        detector_mode: &str,
        available_modes: &[&str],
        ner_cached_mode: Option<&str>,
    ) -> Value {
        let recent: Vec<Value> = self
            .recent
            .iter()
            .map(|e| {
                json!({
                    "id": e.id,
                    "timestamp_ms": e.timestamp_ms,
                    "provider": e.provider,
                    "path": e.path,
                    "status": e.status,
                    "replacements": e.replacements,
                    "latency_ms": (e.latency_ms * 100.0).round() / 100.0,
                })
            })
            .collect();

        json!({
            "version": crate::VERSION,
            "total_requests": self.total_requests,
            "blocked_requests": self.blocked_requests,
            "total_replacements": self.total_replacements,
            "vault_entries": vault_entries,
            "passthrough": passthrough,
            "egress_guard": egress_guard,
            "detector_mode": detector_mode,
            "available_modes": available_modes,
            "ner_cached_mode": ner_cached_mode,
            "allowlist_count": allowlist.len(),
            "allowlist": allowlist,
            "counts_by_rule": self.counts_by_rule,
            "recent": recent,
        })
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn json_response(status: StatusCode, body: Value) -> Response<ProxyBody> {
    let bytes = serde_json::to_vec(&body).unwrap_or_else(|_| b"{}".to_vec());
    Response::builder()
        .status(status)
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, bytes.len().to_string())
        .body(ProxyBody::from_vec(bytes))
        .unwrap()
}

pub fn html_response() -> Response<ProxyBody> {
    let bytes = DASHBOARD_HTML.as_bytes();
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, "text/html; charset=utf-8")
        .header(CONTENT_LENGTH, bytes.len().to_string())
        .body(ProxyBody::from_vec(bytes.to_vec()))
        .unwrap()
}

pub fn mark_response() -> Response<ProxyBody> {
    Response::builder()
        .status(StatusCode::OK)
        .header(CONTENT_TYPE, "image/png")
        .header(CONTENT_LENGTH, MARK_PNG.len().to_string())
        .body(ProxyBody::from_vec(MARK_PNG.to_vec()))
        .unwrap()
}

pub fn is_dashboard_path(path: &str) -> bool {
    path == "/__blindghost" || path.starts_with("/__blindghost/")
}

pub fn handle_dashboard_static(method: &Method, path: &str) -> Option<Response<ProxyBody>> {
    if method != Method::GET {
        return None;
    }
    match path {
        "/__blindghost" | "/__blindghost/" => Some(html_response()),
        "/__blindghost/mark.png" => Some(mark_response()),
        _ => None,
    }
}

const DASHBOARD_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <link rel="icon" type="image/png" href="/__blindghost/mark.png">
  <title>Blindghost · Local Dashboard</title>
  <style>
    :root {
      --bg: #101014; --surface: #17171f; --surface-2: #1f1f2a; --border: #2c2c3a;
      --text: #f3f3f7; --muted: #a1a1b5; --accent: #2575ff; --accent-dim: rgba(37,117,255,.16);
      --mint: #3dd6a3; --amber: #f5b942; --red: #ff5c72;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
      --radius: 14px;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); font-family: var(--sans); line-height: 1.5; -webkit-font-smoothing: antialiased; }
    .nav { position: sticky; top: 0; background: rgba(16,16,20,.9); backdrop-filter: blur(10px); border-bottom: 1px solid var(--border); }
    .nav-inner, main { max-width: 1080px; margin: 0 auto; padding-inline: 1.5rem; }
    .nav-inner { display: flex; flex-wrap: wrap; align-items: center; gap: 0.75rem; min-height: 60px; padding-block: 0.5rem; }
    .brand { display: inline-flex; align-items: center; gap: 0.55rem; font-weight: 700; font-size: 1.05rem; letter-spacing: -0.02em; }
    .brand img { width: 32px; height: 32px; border-radius: 8px; }
    .pill { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.25rem 0.65rem; border-radius: 999px; font-family: var(--mono); font-size: 0.75rem; border: 1px solid var(--border); background: var(--surface); color: var(--mint); }
    .pill.off { color: var(--amber); border-color: rgba(245,185,66,.4); }
    .pill.down { color: var(--red); border-color: rgba(255,92,114,.45); }
    .pill.guard { color: var(--amber); border-color: rgba(245,185,66,.4); }
    .pill[hidden] { display: none; }
    .stale { opacity: 0.45; }
    .nowrap { white-space: nowrap; }
    .pill-group { margin-left: auto; display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 0.75rem; }
    .pill.engine { color: var(--text); border-color: var(--border); background: var(--surface-2); }
    .pill.engine.blink { color: var(--mint); border-color: rgba(61,214,163,.4); }
    .pill.engine.onnx { color: var(--accent); border-color: rgba(37,117,255,.45); }
    .seg { display: inline-flex; border: 1px solid var(--border); border-radius: 9px; overflow: hidden; margin-bottom: 0.75rem; }
    .seg button { background: #111117; color: var(--muted); border: 0; border-right: 1px solid var(--border); padding: 0.38rem 0.8rem; font: inherit; font-size: 0.8rem; font-weight: 600; cursor: pointer; }
    .seg button:last-child { border-right: 0; }
    .seg button.active { background: var(--accent); color: #fff; }
    .seg button.active.blink { background: rgba(61,214,163,.2); color: var(--mint); }
    .seg button:disabled { opacity: 0.4; cursor: not-allowed; }
    main { padding-block: 2rem 4rem; display: flex; flex-direction: column; gap: 1.5rem; }
    .grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1rem; }
    .card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 1.1rem 1.2rem; }
    .label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.1em; color: var(--muted); font-weight: 700; }
    .value { font-size: 1.9rem; font-weight: 700; font-family: var(--mono); margin-top: 0.2rem; letter-spacing: -0.03em; }
    .value.mint { color: var(--mint); } .value.red { color: var(--red); } .value.accent { color: var(--accent); }
    .controls-bar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.75rem 1.25rem; margin-bottom: 0.85rem; }
    .controls-group { display: flex; align-items: center; gap: 0.5rem; flex-wrap: wrap; }
    .rules-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 0.5rem; }
    .rule-item { display: flex; align-items: center; justify-content: space-between; padding: 0.45rem 0.7rem; border-radius: 9px; background: #111117; border: 1px solid var(--border); font-size: 0.82rem; font-family: var(--mono); }
    .rule-item .count { color: var(--mint); font-weight: 700; }
    h2 { margin: 0 0 0.75rem; font-size: 0.95rem; letter-spacing: -0.01em; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem; }
    .btn { padding: 0.45rem 0.9rem; border-radius: 9px; border: 1px solid var(--border); background: var(--surface-2); color: var(--text); font: inherit; font-size: 0.84rem; font-weight: 600; cursor: pointer; }
    .btn:hover { border-color: var(--accent); }
    .btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    .btn.warn { background: rgba(245,185,66,.14); border-color: rgba(245,185,66,.45); color: var(--amber); }
    .row { display: flex; gap: 0.5rem; margin-bottom: 0.75rem; }
    input[type="text"] { flex: 1; background: #111117; border: 1px solid var(--border); border-radius: 9px; color: var(--text); padding: 0.45rem 0.75rem; font-family: var(--mono); font-size: 0.84rem; }
    .chips { display: flex; flex-wrap: wrap; gap: 0.4rem; }
    .chip { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.2rem 0.6rem; border-radius: 999px; background: #111117; border: 1px solid var(--border); font-family: var(--mono); font-size: 0.78rem; color: #dcdce8; }
    .chip button { background: none; border: 0; color: var(--muted); cursor: pointer; font-size: 0.95rem; padding: 0; line-height: 1; }
    .chip button:hover { color: var(--red); }
    table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    th, td { padding: 0.55rem 0.65rem; text-align: left; border-bottom: 1px solid var(--border); }
    th { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
    tr:last-child td { border-bottom: 0; }
    .mono { font-family: var(--mono); }
    .badge { padding: 0.15rem 0.5rem; border-radius: 999px; font-family: var(--mono); font-size: 0.74rem; }
    .b-scrubbed { background: rgba(61,214,163,.14); color: var(--mint); }
    .b-clean { background: var(--surface-2); color: var(--muted); }
    .b-passthrough { background: rgba(245,185,66,.16); color: var(--amber); }
    .b-blocked { background: rgba(255,92,114,.16); color: var(--red); }
    .muted { color: var(--muted); font-size: 0.85rem; }
    .muted { color: var(--muted); font-size: 0.85rem; }
    .banner { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 0.75rem 1rem; padding: 0.8rem 1rem; border-radius: var(--radius); border: 1px solid rgba(37,117,255,.35); background: var(--accent-dim); font-size: 0.86rem; }
    .banner[hidden] { display: none; }
    .banner code { font-family: var(--mono); background: #111117; border: 1px solid var(--border); padding: 0.15rem 0.45rem; border-radius: 6px; font-size: 0.8rem; color: #e8e9f2; }
    .banner-actions { display: flex; align-items: center; gap: 0.45rem; }
    .sessions-bar { display: flex; flex-wrap: wrap; align-items: center; gap: 0.45rem; }
    .sessions-bar[hidden] { display: none; }
    .session-tab { display: inline-flex; align-items: center; gap: 0.4rem; padding: 0.32rem 0.7rem; border-radius: 999px; border: 1px solid var(--border); background: var(--surface); color: var(--muted); font: inherit; font-size: 0.8rem; cursor: pointer; }
    .session-tab:hover { border-color: var(--accent); color: var(--text); }
    .session-tab.active { background: var(--accent-dim); border-color: var(--accent); color: var(--text); font-weight: 600; }
    .session-tab .mono { font-size: 0.74rem; opacity: 0.8; }
    @media (max-width: 820px) { .grid { grid-template-columns: repeat(2, 1fr); } }
  </style>
</head>
<body>
  <header class="nav">
    <div class="nav-inner">
      <div class="brand"><img src="/__blindghost/mark.png" alt=""><span>Blindghost</span></div>
      <span class="muted mono" id="ver"></span>
      <span class="pill engine" id="engine-pill">engine: regex</span>
      <div class="pill-group">
        <span class="pill guard" id="guard-pill" hidden>● egress guard off</span>
        <span class="pill" id="mode-pill">● scrubbing active</span>
      </div>
    </div>
  </header>

  <main>
    <div class="banner" id="ner-banner" hidden>
      <span id="ner-banner-text">Regex-only mode (free-text names &amp; addresses need the local NER model).</span>
      <div class="banner-actions">
        <code id="ner-banner-cmd">blindghost model pull</code>
        <button class="btn" type="button" id="ner-banner-copy">Copy</button>
        <button class="btn" type="button" id="ner-banner-dismiss" aria-label="Dismiss">&times;</button>
      </div>
    </div>
    <div class="sessions-bar" id="sessions-bar" hidden>
      <span class="muted" style="font-size:.78rem">Sessions:</span>
      <div id="sessions-list" style="display:flex;flex-wrap:wrap;gap:.45rem"></div>
    </div>
    <section class="grid">
      <div class="card"><div class="label">Requests</div><div class="value" id="stat-req">0</div></div>
      <div class="card"><div class="label">Replaced</div><div class="value mint" id="stat-rep">0</div></div>
      <div class="card"><div class="label">Vault entries</div><div class="value accent" id="stat-vault">0</div></div>
      <div class="card"><div class="label">Blocked</div><div class="value red" id="stat-blk">0</div></div>
    </section>

    <section class="card" id="controls">
      <h2>Session controls <span style="display:flex;gap:.45rem"><button class="btn" id="toggle-eg">Egress guard: on</button><button class="btn" id="toggle-pt">Scrubbing: on</button></span></h2>
      <div class="controls-bar">
        <div class="controls-group">
          <span class="muted" style="font-size:.8rem">Detector engine</span>
          <div class="seg" id="engine-switch" role="group" aria-label="Detector engine" style="margin-bottom:0">
            <button type="button" data-mode="regex">Regex</button>
            <button type="button" data-mode="blink">Blink · ANE</button>
            <button type="button" data-mode="onnx">ONNX · CPU</button>
          </div>
        </div>
        <span class="muted" style="font-size:.8rem">Allowlist exact values for this session only (in memory, wiped on exit).</span>
      </div>
      <div class="muted" id="engine-note" style="margin-bottom:.75rem" hidden></div>
      <form class="row" id="allow-form">
        <input type="text" id="allow-input" placeholder="e.g. dev@example.test or fake_key_123" autocomplete="off">
        <button class="btn primary" type="submit">Allow</button>
      </form>
      <div class="chips" id="allow-list"></div>
    </section>

    <section class="card">
      <h2>Caught by rule <span class="muted mono" id="rules-count"></span></h2>
      <div class="rules-grid" id="rules-grid"><span class="muted">No entities replaced yet.</span></div>
    </section>

    <section class="card">
      <h2>Recent requests <span class="muted mono">zero raw content logged</span></h2>
      <div style="overflow-x:auto">
        <table id="recent-table">
          <thead><tr><th>Time</th><th>ID</th><th>Provider</th><th>Path</th><th>Status</th><th style="text-align:right">Replaced</th><th style="text-align:right">Scrub time</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </section>
  </main>

  <script>
    const el = id => document.getElementById(id);
    const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

    // Rewrite only on change, so focus and text selection survive the poll.
    const rendered = new Map();
    function render(node, html) {
      if (rendered.get(node) === html) return;
      rendered.set(node, html);
      node.innerHTML = html;
    }

    function setOffline(offline) {
      el('controls').inert = offline;
      document.querySelector('main').classList.toggle('stale', offline);
      if (offline) {
        el('mode-pill').textContent = '● proxy unreachable';
        el('mode-pill').className = 'pill down';
        el('guard-pill').hidden = true;
      }
    }

    let nerBannerDismissed = false;
    let selectedSession = null;
    async function refresh() {
      try {
        const qs = selectedSession ? ('?session=' + encodeURIComponent(selectedSession)) : '';
        const res = await fetch('/__blindghost/api/status' + qs, { signal: AbortSignal.timeout(3000) });
        if (!res.ok) throw new Error('status ' + res.status);
        const d = await res.json();
        setOffline(false);

        const sessions = d.sessions || [];
        if (selectedSession && !sessions.some(s => s.id === selectedSession)) {
          selectedSession = sessions.length ? sessions[0].id : null;
        } else if (!selectedSession && sessions.length) {
          selectedSession = d.session_id || sessions[0].id;
        }
        const sbar = el('sessions-bar');
        const slist = el('sessions-list');
        const showSessions = sessions.length > 1 || (sessions.length === 1 && sessions[0].id !== 'default');
        sbar.hidden = !showSessions;
        if (showSessions) {
          render(slist, sessions.map(s => {
            const active = s.id === (selectedSession || d.session_id) ? ' active' : '';
            const count = s.total_replacements ? (' · ' + s.total_replacements + ' scrubbed') : '';
            return `<button type="button" class="session-tab${active}" data-session="${esc(s.id)}">${esc(s.label)} <span class="mono">#${esc(s.id)}</span>${esc(count)}</button>`;
          }).join(''));
        }
        el('ver').textContent = 'v' + d.version;
        el('stat-req').textContent = d.total_requests;
        el('stat-rep').textContent = d.total_replacements;
        el('stat-vault').textContent = d.vault_entries;
        el('stat-blk').textContent = d.blocked_requests;

        const egBtn = el('toggle-eg');
        if (d.egress_guard) {
          egBtn.textContent = 'Egress guard: on';
          egBtn.className = 'btn';
          egBtn.dataset.on = '1';
        } else {
          egBtn.textContent = 'Egress guard: off';
          egBtn.className = 'btn warn';
          egBtn.dataset.on = '0';
        }
        egBtn.title = d.egress_guard ? 'Click to turn the egress guard off' : 'Click to turn the egress guard on';
        el('guard-pill').hidden = d.egress_guard;

        const pill = el('mode-pill');
        const btn = el('toggle-pt');
        if (d.passthrough) {
          pill.textContent = '● passthrough (paused)';
          pill.className = 'pill off';
          btn.textContent = 'Scrubbing: paused';
          btn.className = 'btn warn';
        } else {
          pill.textContent = '● scrubbing active';
          pill.className = 'pill';
          btn.textContent = 'Scrubbing: on';
          btn.className = 'btn';
        }
        btn.title = d.passthrough ? 'Click to resume scrubbing' : 'Click to pause scrubbing';
        btn.dataset.paused = d.passthrough ? '1' : '0';

        const modeLabels = { regex: 'regex', blink: 'blink · ANE', onnx: 'onnx · CPU' };
        const ep = el('engine-pill');
        const curMode = d.detector_mode || 'regex';
        ep.textContent = 'engine: ' + (modeLabels[curMode] || curMode);
        ep.className = 'pill engine ' + curMode;
        const avail = new Set(d.available_modes || ['regex']);
        document.querySelectorAll('#engine-switch button').forEach(b => {
          const m = b.dataset.mode;
          const ok = avail.has(m);
          b.disabled = !ok;
          b.title = ok ? ('Switch to ' + modeLabels[m]) : (m === 'blink' ? 'Not loaded (start with --ner-model <dir> on Apple Silicon with ner_worker)' : 'Not loaded in this session');
          b.className = (m === curMode) ? ('active ' + m) : '';
        });
        const missing = ['blink', 'onnx'].filter(m => !avail.has(m)).map(m => modeLabels[m]);
        el('engine-note').hidden = !missing.length;
        el('engine-note').textContent = d.ner_cached_mode
          ? (missing.join(' and ') + ' not loaded. Start with --ner-mode ' + d.ner_cached_mode + ' to enable your cached model.')
          : (missing.join(' and ') + ' not loaded. Run "blindghost model pull" to download a local model.');

        const banner = el('ner-banner');
        const nerLoaded = avail.has('blink') || avail.has('onnx');
        if (!nerLoaded && !nerBannerDismissed) {
          banner.hidden = false;
          if (d.ner_cached_mode) {
            el('ner-banner-text').textContent = 'Local NER model (' + d.ner_cached_mode + ') is cached, but this session is regex-only. Restart with:';
            el('ner-banner-cmd').textContent = 'blindghost claude --ner-mode ' + d.ner_cached_mode;
          } else {
            el('ner-banner-text').textContent = 'Regex-only mode (free-text names & addresses need local NER):';
            el('ner-banner-cmd').textContent = 'blindghost model pull';
          }
        } else {
          banner.hidden = true;
        }

        const allow = el('allow-list');
        render(allow, d.allowlist.length
          ? d.allowlist.map(v => `<span class="chip">${esc(v)} <button title="Remove" data-rm="${esc(v)}">&times;</button></span>`).join('')
          : '<span class="muted">None</span>');

        const rg = el('rules-grid');
        const entries = Object.entries(d.counts_by_rule).sort((a,b) => b[1]-a[1]);
        el('rules-count').textContent = entries.length ? (entries.length + (entries.length === 1 ? ' rule' : ' rules') + ' matched') : '';
        render(rg, entries.length
          ? entries.map(([k,v]) => `<div class="rule-item"><span>${esc(k)}</span><span class="count">${v}</span></div>`).join('')
          : '<span class="muted">No entities replaced yet.</span>');

        const tb = el('recent-table').querySelector('tbody');
        render(tb, d.recent.length
          ? d.recent.map(r => {
              const cls = r.status.startsWith('blocked') ? 'b-blocked' : ('b-' + r.status);
              const time = new Date(r.timestamp_ms).toLocaleTimeString([], { hour12: false });
              const scrubTime = r.status.startsWith('blocked') || r.status === 'passthrough' ? '—' : r.latency_ms.toFixed(2) + ' ms';
              return `<tr>
                <td class="mono nowrap">${time}</td>
                <td class="mono muted nowrap">${esc(r.id)}</td>
                <td>${esc(r.provider)}</td>
                <td class="mono">${esc(r.path)}</td>
                <td><span class="badge nowrap ${cls}">${esc(r.status)}</span></td>
                <td class="mono" style="text-align:right">${r.replacements}</td>
                <td class="mono" style="text-align:right">${scrubTime}</td>
              </tr>`;
            }).join('')
          : '<tr><td colspan="7" class="muted">Waiting for requests…</td></tr>');
      } catch {
        setOffline(true);
      }
    }

    async function updateAllow(action, value) {
      await fetch('/__blindghost/api/allowlist', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ action, value, session: selectedSession })
      });
      refresh();
    }

    el('sessions-list').onclick = e => {
      const b = e.target.closest('[data-session]');
      if (b) {
        selectedSession = b.dataset.session;
        refresh();
      }
    };

    el('allow-list').onclick = e => {
      const b = e.target.closest('[data-rm]');
      if (b) updateAllow('remove', b.dataset.rm);
    };

    el('toggle-eg').onclick = async () => {
      const enabled = el('toggle-eg').dataset.on !== '1';
      await fetch('/__blindghost/api/egress_guard', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ enabled, session: selectedSession })
      });
      refresh();
    };

    el('toggle-pt').onclick = async () => {
      const paused = el('toggle-pt').dataset.paused === '1';
      await fetch('/__blindghost/api/passthrough', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ passthrough: !paused, session: selectedSession })
      });
      refresh();
    };

    document.querySelectorAll('#engine-switch button').forEach(b => {
      b.onclick = async () => {
        if (b.disabled) return;
        await fetch('/__blindghost/api/detector', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ mode: b.dataset.mode, session: selectedSession })
        });
        refresh();
      };
    });

    el('allow-form').onsubmit = e => {
      e.preventDefault();
      const input = el('allow-input');
      const v = input.value.trim();
      if (!v) return;
      input.value = '';
      updateAllow('add', v);
    };

    el('ner-banner-dismiss').onclick = () => {
      nerBannerDismissed = true;
      el('ner-banner').hidden = true;
    };

    el('ner-banner-copy').onclick = async () => {
      const btn = el('ner-banner-copy');
      const text = el('ner-banner-cmd').textContent;
      try {
        await navigator.clipboard.writeText(text);
        btn.textContent = 'Copied';
        setTimeout(() => { btn.textContent = 'Copy'; }, 1400);
      } catch {
        btn.textContent = 'Copy failed';
      }
    };

    refresh();
    setInterval(refresh, 1500);
  </script>
</body>
</html>
"#;
