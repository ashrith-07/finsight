/* Finsight UI — vanilla JS, no build step.
 * Talks to: GET /status, GET /users, POST /chat (SSE), GET /metrics, GET /agents,
 * POST /session/{id}/reset. SSE order: progress* → meta → result → delta* → done.
 */
(() => {
  'use strict';

  // ───────────────────────── helpers ─────────────────────────
  const $ = (sel, root = document) => root.querySelector(sel);
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === 'class') node.className = v;
      else if (k === 'html') node.innerHTML = v;
      else if (k === 'text') node.textContent = v;
      else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? '' : v);
    }
    for (const c of children.flat()) {
      if (c == null || c === false) continue;
      node.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return node;
  };
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
  const store = {
    get(k) { try { return localStorage.getItem(k); } catch (_) { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch (_) { /* private mode */ } },
  };
  const uuid = () => (crypto.randomUUID ? crypto.randomUUID() : `s-${Date.now()}-${Math.random().toString(16).slice(2)}`);
  const svgIcon = (d, extra = '') => `<svg viewBox="0 0 24 24" aria-hidden="true" ${extra}>${d}</svg>`;
  const ICON = {
    logo: '<svg viewBox="0 0 32 32" aria-hidden="true"><path d="M8 21l5-6 4 4 7-9"/></svg>',
    chev: svgIcon('<path d="M6 9l6 6 6-6"/>', 'class="chev"'),
    check: svgIcon('<path d="M5 12l5 5L20 7"/>', 'class="check"'),
    copy: svgIcon('<rect x="9" y="9" width="11" height="11" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/>'),
    retry: svgIcon('<path d="M3 12a9 9 0 0 1 15.5-6.2L21 8M21 3v5h-5M21 12a9 9 0 0 1-15.5 6.2L3 16M3 21v-5h5"/>'),
    shield: svgIcon('<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="M12 8v5M12 16h.01"/>'),
    alert: svgIcon('<circle cx="12" cy="12" r="9"/><path d="M12 7v6M12 16h.01"/>'),
    download: svgIcon('<path d="M12 4v12M6 10l6 6 6-6M5 20h14"/>'),
    external: svgIcon('<path d="M14 4h6v6M20 4l-9 9M19 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5"/>'),
  };

  // ── number formatting ──
  const nf = (opts) => new Intl.NumberFormat('en-US', opts);
  function fmtMoney(v, ccy = 'USD', { compact = false, decimals } = {}) {
    if (!isNum(v)) return '—';
    const abs = Math.abs(v);
    const d = decimals ?? (abs >= 1000 ? 0 : 2);
    try {
      if (compact && abs >= 1e6) return nf({ style: 'currency', currency: ccy, notation: 'compact', maximumFractionDigits: 2 }).format(v);
      return nf({ style: 'currency', currency: ccy, minimumFractionDigits: d, maximumFractionDigits: d }).format(v);
    } catch (_) {
      return `${ccy} ${nf({ maximumFractionDigits: d }).format(v)}`;
    }
  }
  const fmtPct = (v, { signed = true, d = 1 } = {}) => (isNum(v) ? `${signed && v > 0 ? '+' : ''}${v.toFixed(d)}%` : '—');
  const fmtNum = (v, d = 2) => (isNum(v) ? nf({ maximumFractionDigits: d }).format(v) : '—');
  const fmtCompact = (v) => (isNum(v) ? nf({ notation: 'compact', maximumFractionDigits: 2 }).format(v) : '—');
  const signCls = (v) => (isNum(v) ? (v > 0 ? 'pos' : v < 0 ? 'neg' : '') : '');
  const fmtMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`);
  const titleCase = (s) => String(s || '').replace(/[_-]+/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase()).trim();
  function relTime(iso) {
    const t = Date.parse(iso);
    if (!Number.isFinite(t)) return '';
    const s = (Date.now() - t) / 1000;
    if (s < 60) return 'just now';
    if (s < 3600) return `${Math.floor(s / 60)}m ago`;
    if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
    if (s < 86400 * 7) return `${Math.floor(s / 86400)}d ago`;
    return new Date(t).toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
  }

  // ───────────────────────── markdown (safe subset) ─────────────────────────
  function mdInline(s) {
    let out = esc(s);
    out = out.replace(/`([^`]+)`/g, '<code>$1</code>');
    out = out.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    // Bold closes only on a "**" that follows a non-space (CommonMark flanking), so a
    // nested "**priced at **$6.84**.**" renders as one bold run, inner markers dropped.
    out = out.replace(/\*\*(?=\S)(.+?)(?<=\S)\*\*(?!\S*\*\*(?:\s|$))/g, (_, t) => `<strong>${t.replace(/\*\*/g, '')}</strong>`);
    out = out.replace(/__(.+?)__/g, '<strong>$1</strong>');
    out = out.replace(/(^|[^*\w])\*(?!\s)([^*]+?)\*(?!\w)/g, '$1<em>$2</em>');
    out = out.replace(/(^|[^\w])_(?!\s)([^_]+?)_(?!\w)/g, '$1<em>$2</em>');
    return out.replace(/\*\*/g, ''); // drop dangling markers (mid-stream / nested bold)
  }
  function md(src, { tables = false } = {}) {
    const lines = String(src || '').replace(/\r\n/g, '\n').split('\n');
    const html = [];
    let para = [];
    const lists = []; // stack of {type, indent}
    const flushPara = () => { if (para.length) { html.push(`<p>${para.map(mdInline).join('<br>')}</p>`); para = []; } };
    const closeLists = (toDepth = 0) => { while (lists.length > toDepth) html.push(`</li></${lists.pop().type}>`); };
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (!line.trim()) { flushPara(); closeLists(); continue; }
      if (tables && /^\s*\|/.test(line)) {
        flushPara(); closeLists();
        const rows = [];
        while (i < lines.length && /^\s*\|/.test(lines[i])) rows.push(lines[i++]);
        i--;
        const cells = (r) => r.trim().replace(/^\||\|$/g, '').split('|').map((c) => c.trim());
        const body = rows.filter((r) => !/^\s*\|?\s*:?-{2,}/.test(r));
        if (body.length) {
          const [head, ...rest] = body;
          html.push('<div class="table-wrap"><table class="data"><thead><tr>' + cells(head).map((c) => `<th>${mdInline(c)}</th>`).join('') +
            '</tr></thead><tbody>' + rest.map((r) => '<tr>' + cells(r).map((c) => `<td>${mdInline(c)}</td>`).join('') + '</tr>').join('') + '</tbody></table></div>');
        }
        continue;
      }
      const h = line.match(/^\s*(#{1,6})\s+(.*)$/);
      if (h) { flushPara(); closeLists(); const lvl = Math.min(4, Math.max(3, h[1].length + 1)); html.push(`<h${lvl}>${mdInline(h[2])}</h${lvl}>`); continue; }
      if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) { flushPara(); closeLists(); html.push('<hr>'); continue; }
      const li = line.match(/^(\s*)([-*•]|\d+[.)])\s+(.*)$/);
      if (li) {
        flushPara();
        const indent = li[1].replace(/\t/g, '  ').length;
        const type = /\d/.test(li[2]) ? 'ol' : 'ul';
        const top = lists[lists.length - 1];
        if (!top || indent > top.indent + 1) {
          html.push(`<${type}><li>`); lists.push({ type, indent });
        } else {
          while (lists.length && indent < lists[lists.length - 1].indent - 1) html.push(`</li></${lists.pop().type}>`);
          const cur = lists[lists.length - 1];
          if (cur && cur.type !== type && indent <= cur.indent + 1) { html.push(`</li></${lists.pop().type}><${type}><li>`); lists.push({ type, indent }); }
          else html.push('</li><li>');
        }
        html.push(mdInline(li[3]));
        continue;
      }
      if (lists.length && /^\s{2,}\S/.test(line)) { html.push(' ' + mdInline(line.trim())); continue; }
      closeLists();
      para.push(line.trim());
    }
    flushPara(); closeLists();
    return html.join('');
  }

  // ───────────────────────── tooltip ─────────────────────────
  const tip = $('#tooltip');
  function showTip(html, x, y) {
    tip.innerHTML = html; tip.hidden = false;
    const r = tip.getBoundingClientRect();
    let left = x + 14, top = y + 14;
    if (left + r.width > window.innerWidth - 8) left = x - r.width - 14;
    if (top + r.height > window.innerHeight - 8) top = y - r.height - 14;
    tip.style.left = `${Math.max(8, left)}px`; tip.style.top = `${Math.max(8, top)}px`;
  }
  const hideTip = () => { tip.hidden = true; };
  function bindTip(node, html) {
    node.addEventListener('mousemove', (e) => showTip(typeof html === 'function' ? html() : html, e.clientX, e.clientY));
    node.addEventListener('mouseleave', hideTip);
    node.addEventListener('focus', () => { const r = node.getBoundingClientRect(); showTip(typeof html === 'function' ? html() : html, r.left, r.bottom); });
    node.addEventListener('blur', hideTip);
  }
  let toastTimer;
  function toast(msg) {
    const t = $('#toast'); t.textContent = msg; t.hidden = false;
    clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, 2400);
  }

  // ───────────────────────── charts / visual primitives ─────────────────────────
  /** Horizontal bars. items: [{label, value, tip?, emph?, neg?}] */
  function hbars(items, { fmt = (v) => fmtPct(v, { signed: false }), max, threshold, ariaLabel } = {}) {
    const m = max ?? Math.max(1e-9, ...items.map((i) => Math.abs(i.value || 0)), threshold || 0);
    const wrap = el('div', { class: 'hbars', role: 'list', 'aria-label': ariaLabel || 'Bar chart' });
    for (const it of items) {
      const pct = Math.min(100, (Math.abs(it.value || 0) / m) * 100);
      const fill = el('div', { class: `fill${it.neg ? ' neg' : ''}`, style: `width:${pct}%;${it.color ? `background:${it.color}` : ''}` });
      const track = el('div', { class: 'track' }, fill);
      if (threshold) track.append(el('div', { class: 'threshold', style: `left:${Math.min(100, (threshold / m) * 100)}%`, title: `${threshold}% threshold` }));
      const row = el('div', { class: `hbar${it.emph ? ' emph' : ''}`, role: 'listitem', tabindex: it.tip ? '0' : null },
        el('span', { class: 'lbl', title: it.label }, it.label), track, el('span', { class: 'val' }, fmt(it.value)));
      if (it.tip) bindTip(row, it.tip);
      wrap.append(row);
    }
    return wrap;
  }

  /** Line/area chart with crosshair tooltip. points: [{x, y}] */
  const axisMoney = (v) => (Math.abs(v) >= 1000 ? `$${fmtCompact(v)}` : `$${Math.round(v)}`);
  function lineChart(points, { xFmt = (x) => x, yFmt = axisMoney, label = 'Projection', ariaLabel } = {}) {
    const W = 640, H = 220, P = { l: 56, r: 14, t: 12, b: 26 };
    const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    const yMin = Math.min(0, ...ys);
    const rawMax = Math.max(...ys) || 1;
    const mag = 10 ** Math.floor(Math.log10(Math.abs(rawMax)));
    const yMax = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].map((m) => m * mag).find((m) => m >= rawMax) || rawMax;
    const sx = (x) => P.l + ((x - x0) / ((x1 - x0) || 1)) * (W - P.l - P.r);
    const sy = (y) => H - P.b - ((y - yMin) / ((yMax - yMin) || 1)) * (H - P.t - P.b);
    const ticks = 4;
    let grid = '';
    for (let i = 0; i <= ticks; i++) {
      const v = yMin + ((yMax - yMin) * i) / ticks, y = sy(v);
      grid += `<line class="gridline" x1="${P.l}" x2="${W - P.r}" y1="${y}" y2="${y}"/><text class="axis-label" x="${P.l - 8}" y="${y + 4}" text-anchor="end">${esc(yFmt(v))}</text>`;
    }
    const xt = [x0, x0 + (x1 - x0) / 2, x1].map((x) => Math.round(x));
    grid += xt.map((x, i) => `<text class="axis-label" x="${sx(x)}" y="${H - 6}" text-anchor="${i === 0 ? 'start' : i === 2 ? 'end' : 'middle'}">${esc(xFmt(x))}</text>`).join('');
    const path = points.map((p, i) => `${i ? 'L' : 'M'}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join('');
    const area = `${path}L${sx(x1)},${sy(yMin)}L${sx(x0)},${sy(yMin)}Z`;
    const box = el('div', { class: 'chart', role: 'img', 'aria-label': ariaLabel || label });
    box.innerHTML = `<svg viewBox="0 0 ${W} ${H}">${grid}<path class="area" d="${area}"/><path class="line" d="${path}"/>
      <line class="cross" y1="${P.t}" y2="${H - P.b}" x1="-10" x2="-10" visibility="hidden"/><circle class="hover-dot" r="5" cx="-10" cy="-10" visibility="hidden"/>
      <rect x="${P.l}" y="${P.t}" width="${W - P.l - P.r}" height="${H - P.t - P.b}" fill="transparent"/></svg>`;
    const svg = box.querySelector('svg'), cross = box.querySelector('.cross'), dot = box.querySelector('.hover-dot');
    svg.addEventListener('mousemove', (e) => {
      const r = svg.getBoundingClientRect();
      const vx = ((e.clientX - r.left) / r.width) * W;
      let best = points[0];
      for (const p of points) if (Math.abs(sx(p.x) - vx) < Math.abs(sx(best.x) - vx)) best = p;
      const cx = sx(best.x), cy = sy(best.y);
      cross.setAttribute('x1', cx); cross.setAttribute('x2', cx); cross.setAttribute('visibility', 'visible');
      dot.setAttribute('cx', cx); dot.setAttribute('cy', cy); dot.setAttribute('visibility', 'visible');
      showTip(`<b>${esc(xFmt(best.x))}</b><br>${esc(label)}: ${esc(fmtMoney(best.y))}`, e.clientX, e.clientY);
    });
    svg.addEventListener('mouseleave', () => { cross.setAttribute('visibility', 'hidden'); dot.setAttribute('visibility', 'hidden'); hideTip(); });
    return box;
  }

  function kpi(label, value, { sub, cls = '', valueCls = '', hint } = {}) {
    const lab = el('span', { class: 'k-label' }, label);
    if (hint) { const i = el('span', { class: 'info-i', tabindex: '0', 'aria-label': hint }, 'i'); bindTip(i, esc(hint)); lab.append(i); }
    return el('div', { class: `kpi ${cls}` }, lab, el('span', { class: `k-value ${valueCls}` }, value), sub ? el('span', { class: 'k-sub' }, sub) : null);
  }
  const kpis = (...items) => el('div', { class: 'kpis' }, ...items);
  const kpisGrid = (cls, ...items) => el('div', { class: cls }, ...items);
  const sectionTitle = (t, note) => el('h4', { class: 'section-title' }, el('span', {}, t), note ? el('span', { class: 'note' }, note) : null);

  function observations(list) {
    const items = (list || []).filter((o) => o && o.text);
    if (!items.length) return null;
    return el('ul', { class: 'obs' }, items.map((o) => {
      const sev = ['info', 'warning', 'critical'].includes(o.severity) ? o.severity : 'info';
      return el('li', {}, el('span', { class: `sev ${sev}` }, sev === 'critical' ? 'High' : sev === 'warning' ? 'Watch' : 'Note'), el('span', {}, o.text));
    }));
  }

  /** Render unknown-shaped payloads (sub-intent extras) as tables/kv lists. */
  function genericView(obj, depth = 0) {
    if (obj == null) return null;
    if (Array.isArray(obj)) {
      const rows = obj.filter((r) => r && typeof r === 'object' && !Array.isArray(r)).slice(0, 25);
      if (!rows.length) return el('p', { class: 'small muted' }, obj.slice(0, 10).join(', '));
      const cols = [...new Set(rows.flatMap((r) => Object.keys(r).filter((k) => !k.startsWith('_') && (r[k] == null || typeof r[k] !== 'object'))))].slice(0, 8);
      return el('div', { class: 'table-wrap' }, el('table', { class: 'data' },
        el('thead', {}, el('tr', {}, cols.map((c) => el('th', {}, titleCase(c))))),
        el('tbody', {}, rows.map((r) => el('tr', {}, cols.map((c) => el('td', { class: isNum(r[c]) ? 'r' : '' }, isNum(r[c]) ? fmtNum(r[c]) : String(r[c] ?? '—'))))))));
    }
    if (typeof obj === 'object') {
      const scalars = Object.entries(obj).filter(([k, v]) => !k.startsWith('_') && (v == null || typeof v !== 'object'));
      const nested = Object.entries(obj).filter(([k, v]) => !k.startsWith('_') && v && typeof v === 'object');
      const box = el('div', { style: 'display:grid;gap:12px' });
      if (scalars.length) box.append(el('dl', { class: 'kv' }, scalars.flatMap(([k, v]) => [el('dt', {}, titleCase(k)), el('dd', {}, isNum(v) ? fmtNum(v) : String(v ?? '—'))])));
      if (depth < 2) for (const [k, v] of nested.slice(0, 8)) { const inner = genericView(v, depth + 1); if (inner) box.append(sectionTitle(titleCase(k)), inner); }
      return box;
    }
    return el('p', {}, String(obj));
  }

  // ───────────────────────── result views ─────────────────────────
  function portfolioOverview(ph, risk) {
    const perf = ph.performance || {}, bench = ph.benchmark_comparison || {}, conc = ph.concentration_risk || {};
    // Focused modes (concentration / rebalance / tax-loss) carry 0 placeholders for
    // returns and the benchmark; only show figures that were actually computed.
    const mode = ph.sub_intent || 'full_health_check';
    const hasPerf = perf.cost_basis_total > 0;
    const hasBench = hasPerf && ['full_health_check', 'benchmark_comparison'].includes(mode) && isNum(bench.benchmark_return_pct) && bench.benchmark_return_pct !== 0;
    const gain = hasPerf && isNum(perf.current_value_total) ? perf.current_value_total - perf.cost_basis_total : null;
    const panel = el('div', { class: 'panel' });
    panel.append(kpis(...[
      kpi('Portfolio value', fmtMoney(perf.current_value_total), { sub: hasPerf ? `Cost basis ${fmtMoney(perf.cost_basis_total)}` : 'live prices, in USD', cls: 'highlight' }),
      hasPerf && kpi('Return on cost', fmtPct(perf.total_return_pct), { valueCls: signCls(perf.total_return_pct), sub: gain != null ? `${gain >= 0 ? '+' : '−'}${fmtMoney(Math.abs(gain))} unrealised` : null }),
      hasPerf && kpi('Annualised', fmtPct(perf.annualized_return_pct), { valueCls: signCls(perf.annualized_return_pct), hint: 'Compound annual growth rate since your earliest purchase.' }),
      hasBench && kpi(`vs ${bench.benchmark || 'benchmark'}`, isNum(bench.alpha_pct) ? `${bench.alpha_pct > 0 ? '+' : ''}${bench.alpha_pct.toFixed(1)} pts` : '—', {
        valueCls: signCls(bench.alpha_pct), sub: `${bench.benchmark || 'Benchmark'} ${fmtPct(bench.benchmark_return_pct)} same period`,
        hint: 'Difference between your total return and the benchmark’s total return over the same holding period.',
      }),
    ].filter(Boolean)));
    const left = hasBench ? el('div', {}, sectionTitle('Return vs benchmark', 'Total return, same period'),
      hbars([
        { label: 'Your portfolio', value: perf.total_return_pct, color: 'var(--series-1)', emph: true },
        { label: bench.benchmark || 'Benchmark', value: bench.benchmark_return_pct, color: 'var(--series-2)' },
      ], { fmt: (v) => fmtPct(v), ariaLabel: 'Portfolio return versus benchmark' })) : null;
    const flag = String(conc.flag || 'n/a').toLowerCase();
    const flagCls = flag === 'high' ? 'aggressive' : flag === 'medium' ? 'moderate' : 'conservative';
    const right = el('div', {}, sectionTitle('Concentration', null),
      el('div', { style: 'display:grid;gap:8px' },
        el('div', { style: 'display:flex;justify-content:space-between;align-items:center;font-size:13px' },
          el('span', {}, 'Largest holding ', el('strong', { class: 'num' }, fmtPct(conc.top_position_pct, { signed: false }))),
          el('span', { class: `chip ${flagCls}` }, `${flag} risk`)),
        el('div', { class: 'meter', role: 'meter', 'aria-valuenow': conc.top_position_pct, 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-label': 'Largest holding share' },
          el('i', { style: `width:${Math.min(100, conc.top_position_pct || 0)}%` })),
        el('span', { class: 'small muted' }, `Top 3 holdings: ${fmtPct(conc.top_3_positions_pct, { signed: false })}`),
        risk && isNum(risk.portfolio_beta) ? el('span', { class: 'small muted' }, `Beta vs S&P 500: ${risk.portfolio_beta.toFixed(2)}`) : null));
    panel.append(left ? el('div', { class: 'grid-2' }, left, right) : right);
    const trades = actionsTable(ph.extras || {});
    if (trades) panel.append(trades);
    const obs = observations(ph.observations);
    if (obs) panel.append(el('div', {}, sectionTitle('Key observations'), obs));
    return panel;
  }

  // Rebalance trades / tax-loss candidates from the focused portfolio modes.
  function actionsTable(ex) {
    const table = (title, note, head, rows) => el('div', {}, sectionTitle(title, note), el('div', { class: 'table-wrap' }, el('table', { class: 'data' },
      el('thead', {}, el('tr', {}, head.map((h, i) => el('th', { class: i > 1 ? 'r' : '' }, h)))),
      el('tbody', {}, rows))));
    const trades = (ex.per_ticker_trades || []).filter((t) => t && t.ticker);
    if (trades.length) {
      return table('Suggested trades', 'to reach target weights', ['Ticker', 'Action', 'Amount', 'Shares', 'Weight now → target'],
        trades.slice(0, 10).map((t) => el('tr', {},
          el('td', { class: 'tk' }, t.ticker),
          el('td', {}, el('span', { class: `chip ${t.action === 'sell' ? 'aggressive' : 'conservative'}` }, t.action)),
          el('td', { class: 'r' }, fmtMoney(t.dollar_amount)),
          el('td', { class: 'r' }, isNum(t.shares) ? fmtNum(t.shares, 2) : '—'),
          el('td', { class: 'r' }, `${fmtPct(t.current_pct, { signed: false })} → ${fmtPct(t.target_pct, { signed: false })}`))));
    }
    const legs = (ex.rebalance_trades || []).filter((t) => t && t.asset_class && t.amount_usd > 0);
    if (legs.length) {
      const cur = ex.current_allocation || {}, tgt = ex.target_allocation || {};
      return table('Suggested rebalance', 'by asset class', ['Asset class', 'Action', 'Amount', 'Now', 'Target'],
        legs.map((t) => el('tr', {},
          el('td', {}, titleCase(t.asset_class)),
          el('td', {}, el('span', { class: `chip ${t.action === 'sell' ? 'aggressive' : 'conservative'}` }, t.action)),
          el('td', { class: 'r' }, fmtMoney(t.amount_usd)),
          el('td', { class: 'r' }, isNum(cur[t.asset_class]) ? fmtPct(cur[t.asset_class] * 100, { signed: false, d: 0 }) : '—'),
          el('td', { class: 'r' }, isNum(tgt[t.asset_class]) ? fmtPct(tgt[t.asset_class] * 100, { signed: false, d: 0 }) : '—'))));
    }
    const cands = (ex.harvest_candidates || []).filter((c) => c && c.ticker);
    if (cands.length) {
      return table('Tax-loss candidates', isNum(ex.estimated_tax_saving_usd) ? `≈ ${fmtMoney(ex.estimated_tax_saving_usd)} est. tax saving` : null,
        ['Ticker', 'Sector', 'Loss', 'Loss %', 'Swap into'],
        cands.slice(0, 10).map((c) => el('tr', {},
          el('td', { class: 'tk' }, c.ticker),
          el('td', {}, c.sector || '—'),
          el('td', { class: 'r neg' }, fmtMoney(Math.abs(c.loss_usd || 0))),
          el('td', { class: 'r neg' }, fmtPct(c.loss_pct)),
          el('td', { class: 'r' }, c.replacement_etf || '—'))));
    }
    return null;
  }

  function holdingsPanel(ph) {
    const rows = (ph.extras && ph.extras.holdings) || [];
    if (!rows.length) return null;
    const maxW = Math.max(...rows.map((r) => r.weight_pct || 0), 1);
    return el('div', { class: 'panel' }, el('div', { class: 'table-wrap' }, el('table', { class: 'data' },
      el('thead', {}, el('tr', {}, ['Ticker', 'Weight', 'Value (USD)', 'Price', 'Avg cost', 'P&L', 'P&L %'].map((h, i) => el('th', { class: i > 1 ? 'r' : '' }, h)))),
      el('tbody', {}, rows.map((r) => el('tr', {},
        el('td', { class: 'tk' }, r.ticker),
        el('td', { class: 'num' }, fmtPct(r.weight_pct, { signed: false }), el('span', { class: 'wbar' }, el('i', { style: `width:${(r.weight_pct / maxW) * 100}%` }))),
        el('td', { class: 'r' }, fmtMoney(r.value_usd)),
        el('td', { class: 'r' }, fmtMoney(r.price, r.currency, { decimals: 2 })),
        el('td', { class: 'r' }, fmtMoney(r.avg_cost, r.currency, { decimals: 2 })),
        el('td', { class: `r ${signCls(r.pnl_usd)}` }, isNum(r.pnl_usd) ? `${r.pnl_usd >= 0 ? '+' : '−'}${fmtMoney(Math.abs(r.pnl_usd))}` : '—'),
        el('td', { class: `r ${signCls(r.pnl_pct)}` }, fmtPct(r.pnl_pct))))))),
    el('p', { class: 'disclosure' }, 'Values converted to USD at live FX rates. Prices are the latest close in each listing’s currency.'));
  }

  function allocationPanel(ph) {
    const ex = ph.extras || {};
    const sec = ex.sector_exposure || {}, geo = ex.geographic_exposure || {}, div = ex.dividend_analysis || {};
    const panel = el('div', { class: 'panel' });
    const secRows = (sec.breakdown || []).map((b) => ({ label: b.sector, value: b.exposure_pct, emph: b.overweight, tip: `<b>${esc(b.sector)}</b><br>${fmtPct(b.exposure_pct, { signed: false })} of portfolio${b.overweight ? '<br>Above the 40% guideline' : ''}` }));
    const geoRows = (geo.breakdown || []).map((b) => ({ label: b.country, value: b.exposure_pct }));
    if (!secRows.length && !geoRows.length && !isNum(div.annual_dividend_income)) return null;
    const cols = el('div', { class: 'grid-2' });
    if (secRows.length) cols.append(el('div', {}, sectionTitle('Sectors', `dashed line = ${sec.overweight_threshold_pct || 40}% guideline`), hbars(secRows, { threshold: sec.overweight_threshold_pct || 40, max: 100, ariaLabel: 'Sector exposure' })));
    if (geoRows.length) cols.append(el('div', {}, sectionTitle('Geography', geo.home_bias_flag ? 'home bias flagged' : null), hbars(geoRows, { max: 100, ariaLabel: 'Geographic exposure' })));
    panel.append(cols);
    if (isNum(div.annual_dividend_income)) {
      panel.append(el('div', {}, sectionTitle('Dividends'), kpis(
        kpi('Annual income', fmtMoney(div.annual_dividend_income)),
        kpi('Monthly (avg)', fmtMoney(div.projected_monthly_income)),
        kpi('Portfolio yield', fmtPct(div.portfolio_yield_pct, { signed: false, d: 2 })),
        kpi('Payers', `${div.positions_paying_dividends ?? '—'} / ${div.total_positions ?? '—'}`),
      )));
    }
    return panel;
  }

  function riskPanel(r) {
    const ccy = r.currency || 'USD', v = r.var || {};
    const panel = el('div', { class: 'panel' });
    const cs = r.custom_scenario;
    if (cs) {
      panel.append(el('div', { class: 'kpis' },
        kpi(`If the market falls ${Math.abs(cs.market_decline_pct)}%`, fmtPct(cs.portfolio_loss_pct), {
          cls: 'highlight', valueCls: 'neg', sub: `≈ ${fmtMoney(cs.portfolio_loss_usd, ccy)} · ${fmtMoney(cs.surviving_value, ccy)} remaining`,
          hint: `Estimate: market move × adjusted beta (${fmtNum(cs.beta_used)}; Blume-adjusted from the 1-year beta).`,
        })));
    }
    // Focused modes (stress test, volatility, correlation…) omit some metrics — show only what's there.
    const metricKpis = [
      isNum(v.one_day_95) && kpi('1-day VaR (95%)', fmtMoney(v.one_day_95, ccy), { sub: isNum(v.one_day_95_pct) ? `${v.one_day_95_pct.toFixed(1)}% of value` : null, hint: 'On 1 trading day in 20, losses are expected to exceed this amount (historical simulation).' }),
      isNum(v.one_day_99) && kpi('1-day VaR (99%)', fmtMoney(v.one_day_99, ccy), { sub: isNum(v.one_day_99_pct) ? `${v.one_day_99_pct.toFixed(1)}% of value` : null }),
      isNum(r.portfolio_beta) && kpi('Beta', fmtNum(r.portfolio_beta), { hint: 'Sensitivity to the S&P 500 (SPY). 1.0 moves with the market; 1.5 moves ~50% more.' }),
      isNum(r.annualised_volatility_pct) && kpi('Volatility', fmtPct(r.annualised_volatility_pct, { signed: false }), { sub: 'annualised' }),
      isNum(r.max_drawdown_pct) && kpi('Max drawdown', fmtPct(r.max_drawdown_pct), { valueCls: 'neg', sub: `${r.lookback_days || '—'} trading days` }),
      isNum(r.sharpe_ratio_annualised) && kpi('Sharpe ratio', fmtNum(r.sharpe_ratio_annualised), { hint: `Return per unit of risk above a ${fmtPct((r.risk_free_rate || 0) * 100, { signed: false })} risk-free rate.` }),
    ].filter(Boolean);
    if (metricKpis.length) panel.append(kpisGrid(metricKpis.length >= 5 ? 'kpis six' : 'kpis', ...metricKpis));
    const st = r.stress_tests || [];
    if (st.length) {
      panel.append(el('div', {}, sectionTitle('Stress scenarios', `scaled by adjusted β ${fmtNum(st[0].beta_used)}`),
        hbars(st.map((s) => ({
          label: s.is_custom ? `Your ${fmtPct(s.market_decline_pct, { d: 0 })} scenario` : titleCase(s.scenario),
          value: s.portfolio_loss_pct, neg: true, emph: s.is_custom,
          tip: `<b>${esc(s.is_custom ? 'Your scenario' : titleCase(s.scenario))}</b><br>Market ${fmtPct(s.market_decline_pct)} → portfolio ${fmtPct(s.portfolio_loss_pct)}<br>${esc(fmtMoney(s.portfolio_loss_usd, ccy))} · ${esc(fmtMoney(s.surviving_value, ccy))} left`,
        })), { fmt: (x) => fmtPct(x), max: 100, ariaLabel: 'Stress test losses' })));
    }
    const corr = Object.entries(r.significant_correlations || {});
    if (corr.length) {
      panel.append(el('div', {}, sectionTitle('Highly correlated pairs', '> 0.7 over 1 year'),
        el('div', { style: 'display:flex;flex-wrap:wrap;gap:6px' }, corr.sort((a, b) => b[1] - a[1]).slice(0, 10).map(([k, val]) =>
          el('span', { class: 'chip info' }, `${k.replace('__', ' ↔ ')} · ${val.toFixed(2)}`)))));
    }
    for (const key of ['volatility_table', 'what_if_drops', 'correlation_matrix']) {
      if (r[key]) panel.append(el('div', {}, sectionTitle(titleCase(key)), genericView(r[key])));
    }
    const obs = observations(r.observations);
    if (obs) panel.append(el('div', {}, sectionTitle('Risk flags'), obs));
    if (r.disclaimer) panel.append(el('p', { class: 'disclosure' }, r.disclaimer));
    return panel;
  }

  function quotesPanel(m) {
    const snaps = m.snapshots || [];
    const infos = m.company_info || [];
    const panel = el('div', { class: 'panel' });
    if (snaps.length) {
      panel.append(el('div', { class: 'quotes' }, snaps.map((s, i) => {
        const info = infos[i] || {};
        const span = (s.fifty_two_week_high - s.fifty_two_week_low) || 1;
        const pos = Math.max(0, Math.min(100, ((s.current_price - s.fifty_two_week_low) / span) * 100));
        const dot = el('span', { class: 'range-dot', style: `left:${pos}%`, tabindex: '0', 'aria-label': `${pos.toFixed(0)}% of 52-week range` });
        bindTip(dot, `<b>${esc(s.ticker)}</b> at ${pos.toFixed(0)}% of its 52-week range<br>${fmtNum(s.distance_from_52w_high_pct, 1)}% below the high`);
        return el('article', { class: 'quote' },
          el('div', { class: 'quote-head' }, el('div', { style: 'min-width:0' }, el('div', { class: 'quote-tk' }, s.ticker), el('div', { class: 'quote-name' }, info.name || '')),
            el('span', { class: `delta ${signCls(s.day_change_pct)}` }, fmtPct(s.day_change_pct, { d: 2 }))),
          el('div', { class: 'quote-px' }, fmtNum(s.current_price, 2), el('small', {}, s.currency)),
          el('div', { class: 'range' }, el('span', {}, '52-week range'), el('div', { class: 'range-track' }, dot),
            el('div', { class: 'range-ends' }, el('span', {}, fmtNum(s.fifty_two_week_low, 2)), el('span', {}, fmtNum(s.fifty_two_week_high, 2)))),
          el('div', { class: 'quote-meta' },
            s.market_cap ? el('span', {}, 'Mkt cap ', el('b', {}, fmtCompact(s.market_cap))) : null,
            el('span', {}, 'Vol ', el('b', {}, fmtCompact(s.volume))),
            el('span', {}, 'Day ', el('b', {}, `${fmtNum(s.day_low, 2)}–${fmtNum(s.day_high, 2)}`)),
            info.sector ? el('span', {}, el('b', {}, info.sector)) : null));
      })));
    }
    if (m.comparison_note) panel.append(el('p', { style: 'margin:0;font-size:13px;color:var(--text-2)' }, m.comparison_note));
    if (m.extras && Object.keys(m.extras).length) panel.append(el('div', {}, sectionTitle(titleCase(m.sub_intent || 'Details')), genericView(m.extras)));
    const obs = observations(m.observations);
    if (obs) panel.append(obs);
    return panel;
  }

  function newsPanel(n) {
    const arts = (n.articles || []).filter((a) => a && a.title);
    if (!arts.length) return null;
    const c = n.sentiment_counts || {};
    const total = (c.positive || 0) + (c.neutral || 0) + (c.negative || 0);
    const panel = el('div', { class: 'panel' });
    if (total) {
      const seg = (k, color) => (c[k] ? el('i', { style: `width:${(c[k] / total) * 100}%;background:${color}`, title: `${c[k]} ${k}` }) : null);
      panel.append(el('div', { style: 'display:grid;gap:6px' },
        el('div', { class: 'sentiment-bar', role: 'img', 'aria-label': `${c.positive || 0} positive, ${c.neutral || 0} neutral, ${c.negative || 0} negative` },
          seg('positive', 'var(--pos)'), seg('neutral', 'var(--border-strong)'), seg('negative', 'var(--neg)')),
        el('div', { class: 'legend' },
          el('span', {}, el('i', { style: 'background:var(--pos)' }), `${c.positive || 0} positive`),
          el('span', {}, el('i', { style: 'background:var(--border-strong)' }), `${c.neutral || 0} neutral`),
          el('span', {}, el('i', { style: 'background:var(--neg)' }), `${c.negative || 0} negative`),
          el('span', { class: 'muted' }, 'headline keyword sentiment'))));
    }
    const list = el('ul', { class: 'news' });
    // Feed URLs are third-party: only http(s) links are clickable (no javascript:/data:).
    const safeUrl = (u) => (typeof u === 'string' && /^https?:\/\//i.test(u.trim()) ? u.trim() : null);
    const item = (a) => el('li', {}, el(safeUrl(a.url) ? 'a' : 'div', safeUrl(a.url) ? { href: safeUrl(a.url), target: '_blank', rel: 'noopener noreferrer' } : { class: 'news-nolink' },
      el('span', { class: 'n-title' }, a.title),
      el('span', { class: 'n-meta' }, a.source ? el('strong', {}, a.source) : null, a.published_date ? el('span', {}, relTime(a.published_date)) : null,
        a._source && a._source.startsWith('company:') ? el('span', { class: 'chip' }, a._source.split(':')[1]) : null),
      el('span', { class: 'n-sent' }, el('span', { class: `sent ${a.sentiment || 'neutral'}` }, a.sentiment || 'neutral'))));
    arts.slice(0, 6).forEach((a) => list.append(item(a)));
    panel.append(list);
    if (arts.length > 6) {
      const more = el('button', { class: 'btn btn-ghost more-btn', type: 'button' }, `Show all ${arts.length} articles`);
      more.addEventListener('click', () => { arts.slice(6).forEach((a) => list.append(item(a))); more.remove(); });
      panel.append(more);
    }
    panel.append(el('p', { class: 'disclosure' }, 'Headlines via Google News. Open the source for full context before acting.'));
    return panel;
  }

  function reportPanel(rep, type) {
    const panel = el('div', { class: 'panel' });
    if (!rep || rep.error) {
      panel.append(el('div', { class: 'notice error', html: `${ICON.alert}<div><strong>Report could not be generated.</strong><br>${esc(rep && rep.error || 'Unknown error')}</div>` }));
      return panel;
    }
    const isPdf = rep.format === 'pdf';
    panel.append(el('div', { class: 'report-card' },
      el('div', { class: `file-ico${isPdf ? '' : ' md'}` }, isPdf ? 'PDF' : 'MD'),
      el('div', { class: 'report-info' }, el('strong', {}, rep.title || `${titleCase(type)} report`),
        el('span', { class: 'small muted' }, `${rep.filename || ''}${rep.generated_at ? ' · ' + new Date(rep.generated_at).toLocaleString() : ''}`)),
      el('div', { class: 'report-actions' },
        rep.url ? el('a', { class: 'btn btn-primary', href: rep.url, download: rep.filename || true, html: `${ICON.download}Download` }) : null,
        rep.url ? el('a', { class: 'btn btn-ghost', href: rep.url, target: '_blank', rel: 'noopener', html: `${ICON.external}Open` }) : null)));
    if (rep.content) {
      const det = el('details', {}, el('summary', { class: 'small', style: 'cursor:pointer;color:var(--text-2)' }, 'Preview contents'));
      det.addEventListener('toggle', () => { if (det.open && !det.dataset.ready) { det.append(el('div', { class: 'preview answer', html: md(rep.content, { tables: true }) })); det.dataset.ready = '1'; } }, { once: false });
      panel.append(det);
    }
    return panel;
  }

  const CALC_KPIS = {
    compound_interest: [['final_value', 'Final value', 'money', 'highlight'], ['total_contributed', 'You contribute', 'money'], ['total_interest_earned', 'Growth earned', 'money']],
    dca_projection: [['final_value', 'Final value', 'money', 'highlight'], ['total_invested', 'You invest', 'money'], ['total_gain', 'Growth', 'money'], ['gain_pct', 'Gain on invested', 'pct']],
    loan_amortisation: [['monthly_payment', 'Monthly payment', 'money2', 'highlight'], ['total_interest', 'Total interest', 'money'], ['total_paid', 'Total paid', 'money'], ['payoff_date', 'Paid off', 'text']],
    retirement_projection: [['projected_savings_at_retirement', 'Projected nest egg', 'money', 'highlight'], ['target_capital_4pct_rule', 'Needed (4% rule)', 'money'],
      ['monthly_income_sustainable_forever', 'Sustainable income / mo', 'money'], ['shortfall_or_surplus', 'Monthly surplus / gap', 'moneySigned'],
      ['recommended_monthly_contribution_to_hit_goal', 'Needed contribution / mo', 'money'], ['years_savings_will_last', 'Savings last', 'years']],
    options_black_scholes: [['option_price', 'Option value', 'money2', 'highlight'], ['delta', 'Delta', 'num'], ['gamma', 'Gamma', 'num4'], ['theta_per_day', 'Theta / day', 'num'], ['vega_per_1pct', 'Vega / 1%', 'num']],
  };
  function fmtInput(k, v) {
    if (!isNum(v)) return String(v ?? '—');
    if (/rate|return|pct|volatility/i.test(k)) return `${fmtNum(v, 2)}%`;
    if (/age|years|days|per_year/i.test(k)) return fmtNum(v, 0);
    if (/principal|amount|savings|contribution|expenses|investment|price|value/i.test(k)) return fmtMoney(v);
    return fmtNum(v);
  }
  function calcPanel(calc) {
    const res = calc.result || {};
    const panel = el('div', { class: 'panel' });
    if (res.error) { panel.append(el('div', { class: 'notice error', html: `${ICON.alert}<div>${esc(res.error)}</div>` })); return panel; }
    const fmt = (kind, v) => ({
      money: () => fmtMoney(v), money2: () => fmtMoney(v, 'USD', { decimals: 2 }), pct: () => fmtPct(v),
      moneySigned: () => (isNum(v) ? `${v >= 0 ? '+' : '−'}${fmtMoney(Math.abs(v))}` : '—'), num: () => fmtNum(v, 3), num4: () => fmtNum(v, 4),
      years: () => (isNum(v) ? (v >= 99 ? 'Indefinitely' : `${v.toFixed(1)} yrs`) : '—'), text: () => String(v ?? '—'),
    }[kind] || (() => String(v)))();
    const spec = CALC_KPIS[calc.tool] || [];
    const shown = spec.filter(([k]) => k in res);
    if (shown.length) panel.append(kpisGrid(shown.length >= 5 ? 'kpis six' : 'kpis', ...shown.map(([k, label, kind, cls]) =>
      kpi(label, fmt(kind, res[k]), { cls: cls || '', valueCls: kind === 'moneySigned' ? signCls(res[k]) : '' }))));
    const series = (calc.series || []).filter((p) => isNum(p.x) && isNum(p.y));
    if (series.length >= 3) {
      const monthly = calc.tool === 'dca_projection', loan = calc.tool === 'loan_amortisation';
      panel.append(el('div', {}, sectionTitle(loan ? 'Remaining balance — first year' : 'Projected value'),
        lineChart(series, {
          xFmt: (x) => (loan ? `Month ${x}` : monthly ? `Year ${Math.round(x / 12)}` : `Year ${x}`),
          label: loan ? 'Balance' : 'Value', ariaLabel: 'Projection chart',
        })));
    }
    const inputs = Object.entries(calc.inputs || {});
    if (inputs.length) {
      const assumed = new Set(calc.assumed || []);
      panel.append(el('div', {}, sectionTitle('Inputs used', assumed.size ? 'assumed values are marked — tell me yours to refine' : null),
        el('dl', { class: 'kv' }, inputs.flatMap(([k, v]) => [el('dt', {}, titleCase(k)),
          el('dd', {}, fmtInput(k, v), assumed.has(k) ? el('span', { class: 'chip moderate', style: 'margin-left:6px' }, 'assumed') : null)]))));
    }
    panel.append(el('p', { class: 'disclosure' }, calc.tool === 'options_black_scholes'
      ? 'Black-Scholes theoretical value for a European option: assumes constant volatility and rates and no dividends. Market prices can differ.'
      : calc.tool === 'loan_amortisation'
        ? 'Assumes a fixed rate and level monthly payments; excludes taxes, insurance and fees.'
        : 'Projections assume constant returns and ignore taxes, fees and inflation unless stated. Actual results will vary.'));
    return panel;
  }

  function guidancePanel(ph) {
    const panel = el('div', { class: 'panel' });
    panel.append(el('div', { class: 'notice', style: 'background:var(--info-soft);border-color:transparent', html: `${ICON.alert}<div>${esc(ph.build_guidance)}</div>` }));
    const obs = observations(ph.observations);
    if (obs) panel.append(obs);
    return panel;
  }

  /** Build tabbed result view from an AgentResponse. Returns element or null. */
  function buildResultView(resp) {
    const r = resp && resp.result;
    if (!r || typeof r !== 'object') return null;
    const pre = r.prefetch || {};
    const ph = r.portfolio_health || pre.portfolio || (resp.agent === 'portfolio_health' && r.performance ? r : null);
    const risk = r.risk_analysis || pre.risk;
    const market = r.market_research || pre.market;
    const news = r.market_news || pre.news;
    const sections = [];
    const add = (id, label, fn, count) => { try { const p = fn(); if (p) sections.push({ id, label, panel: p, count }); } catch (e) { console.error('render', id, e); } };

    if (r.report) add('report', 'Report', () => reportPanel(r.report, r.report_type));
    if (r.calculation) add('calc', 'Calculation', () => calcPanel(r.calculation));
    const riskFirst = resp.agent === 'risk_assessment';
    const riskHasData = risk && risk.portfolio_value > 0 && (risk.var || (risk.stress_tests || []).length || risk.custom_scenario
      || risk.volatility_table || risk.what_if_drops || risk.correlation_matrix || risk.focus_ticker || isNum(risk.portfolio_beta));
    const riskSec = () => (riskHasData ? add('risk', 'Risk', () => riskPanel(risk)) : null);
    if (riskFirst) riskSec();
    if (ph && ph.build_guidance) add('start', 'Getting started', () => guidancePanel(ph));
    else if (ph && ph.performance && ph.performance.current_value_total > 0) {
      add('overview', 'Overview', () => portfolioOverview(ph, risk));
      add('holdings', 'Holdings', () => holdingsPanel(ph), ph.extras && ph.extras.holdings ? ph.extras.holdings.length : null);
      add('alloc', 'Allocation', () => allocationPanel(ph));
    }
    if (!riskFirst) riskSec();
    if (market && ((market.snapshots || []).length || market.extras)) add('quotes', (market.snapshots || []).length > 1 ? 'Quotes' : 'Quote', () => quotesPanel(market), (market.snapshots || []).length || null);
    if (news && (news.articles || []).length) add('news', 'News', () => newsPanel(news), news.articles.length);
    if (!sections.length) return null;

    const box = el('section', { class: 'result', 'aria-label': 'Analysis details' });
    if (sections.length > 1) {
      const tabs = el('div', { class: 'tabs', role: 'tablist' });
      sections.forEach((s, i) => {
        const id = `p-${uuid().slice(0, 8)}`;
        s.panel.id = id; s.panel.setAttribute('role', 'tabpanel'); s.panel.hidden = i > 0;
        const t = el('button', { class: 'tab', role: 'tab', type: 'button', 'aria-selected': i === 0 ? 'true' : 'false', 'aria-controls': id }, s.label, s.count ? el('span', { class: 'count' }, s.count) : null);
        t.addEventListener('click', () => {
          tabs.querySelectorAll('.tab').forEach((x) => x.setAttribute('aria-selected', 'false'));
          t.setAttribute('aria-selected', 'true');
          sections.forEach((x) => { x.panel.hidden = x.panel.id !== id; });
        });
        t.addEventListener('keydown', (e) => {
          if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
          const all = [...tabs.querySelectorAll('.tab')]; const idx = all.indexOf(t);
          const next = all[(idx + (e.key === 'ArrowRight' ? 1 : all.length - 1)) % all.length]; next.focus(); next.click();
        });
        tabs.append(t);
      });
      box.append(tabs);
    }
    sections.forEach((s) => box.append(s.panel));
    return box;
  }

  // ───────────────────────── app state ─────────────────────────
  const state = {
    profiles: [],
    profile: {},
    profileId: null,
    sessionId: uuid(),
    busy: false,
    controller: null,
    status: null,
    turns: 0,
  };
  const thread = $('#thread'), input = $('#composerInput'), sendBtn = $('#sendBtn'), stopBtn = $('#stopBtn');

  const AGENT_NAMES = {
    portfolio_health: 'Portfolio Health', risk_assessment: 'Risk Analysis', market_research: 'Market Research',
    financial_news: 'Financial News', report_generator: 'Report Generator', financial_calculator: 'Calculator',
    financial_planning: 'Planning', general_query: 'Advisor', product_recommendation: 'Advisor', customer_support: 'Support',
    investment_strategy: 'Strategy', predictive_analysis: 'Outlook',
  };
  const STEP_ORDER = ['safety', 'classify', 'agents', 'synthesise'];
  const STEP_LABELS = { safety: 'Guardrails', classify: 'Routing', agents: 'Agents', synthesise: 'Writing' };

  // ── theme ──
  function currentTheme() {
    const t = document.documentElement.dataset.theme;
    if (t) return t;
    return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  }
  $('#themeBtn').addEventListener('click', () => {
    const next = currentTheme() === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next; store.set('finsight.theme', next);
  });

  // ── sidebar (mobile) ──
  const app = $('#app'), scrim = $('#scrim');
  const openNav = () => { app.classList.add('nav-open'); scrim.hidden = false; };
  const closeNav = () => { app.classList.remove('nav-open'); scrim.hidden = true; };
  $('#sidebarOpen').addEventListener('click', openNav);
  $('#sidebarClose').addEventListener('click', closeNav);
  scrim.addEventListener('click', closeNav);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeNav(); });

  // ── status ──
  async function loadStatus() {
    const dot = $('#statusDot'), text = $('#statusText');
    try {
      const res = await fetch('/status');
      if (!res.ok) throw new Error(res.status);
      const s = await res.json();
      state.status = s;
      const strong = s.llm && s.llm.strong ? s.llm.strong.split('/').pop() : '';
      dot.className = `dot ${s.live_ai ? 'ok' : 'warn'}`;
      text.textContent = s.live_ai ? `Live · ${titleCase(s.llm.provider)} ${strong}` : 'Offline mode — deterministic answers';
      if (s.disclaimer) $('#disclaimer').textContent = s.disclaimer.split('. ').slice(0, 2).join('. ').replace(/\.?$/, '.');
    } catch (_) {
      dot.className = 'dot err'; text.textContent = 'Service unreachable';
    }
  }

  // ── profiles ──
  async function loadProfiles() {
    const sel = $('#profileSelect');
    try {
      const res = await fetch('/users');
      const data = await res.json();
      state.profiles = (data.users || []).map((u) => ({ id: u.id, profile: u.profile }));
    } catch (_) { state.profiles = []; }
    const custom = store.get('finsight.customProfile');
    if (custom) { try { state.profiles.push({ id: '__custom', profile: JSON.parse(custom), custom: true }); } catch (_) { /* ignore */ } }
    sel.innerHTML = '';
    for (const p of state.profiles) {
      sel.append(el('option', { value: p.id }, `${p.profile.name || p.id}${p.custom ? ' (custom)' : ''} · ${titleCase(p.profile.risk_profile || 'n/a')}`));
    }
    if (!state.profiles.length) sel.append(el('option', { value: '' }, 'No profiles available'));
    const saved = store.get('finsight.profile');
    const pick = state.profiles.find((p) => p.id === saved) || state.profiles[0];
    if (pick) { sel.value = pick.id; setProfile(pick.id, { silent: true }); }
  }
  function setProfile(id, { silent = false } = {}) {
    const p = state.profiles.find((x) => x.id === id);
    state.profileId = id; state.profile = p ? p.profile : {};
    store.set('finsight.profile', id);
    renderProfile();
    renderSuggestions();
    if (!silent) { newChat(); toast(`Switched to ${state.profile.name || 'profile'} — new analysis started`); }
  }
  $('#profileSelect').addEventListener('change', (e) => setProfile(e.target.value));

  function renderProfile() {
    const u = state.profile || {};
    const pos = u.positions || [];
    const initials = String(u.name || '?').split(/\s+/).map((w) => w[0]).slice(0, 2).join('').toUpperCase();
    const ccys = [...new Set(pos.map((p) => String(p.currency || u.base_currency || 'USD').toUpperCase()))];
    const cost = pos.reduce((a, p) => a + (Number(p.quantity) || 0) * (Number(p.avg_cost) || 0), 0);
    const card = $('#profileCard');
    card.innerHTML = '';
    card.append(
      el('div', { class: 'profile-top' }, el('div', { class: 'avatar', 'aria-hidden': 'true' }, initials),
        el('div', { style: 'min-width:0;flex:1' }, el('div', { class: 'profile-name' }, u.name || 'Investor'),
          el('div', { class: 'profile-meta' }, [u.age ? `${u.age} yrs` : null, u.country, u.base_currency].filter(Boolean).join(' · '))),
        el('span', { class: `chip ${String(u.risk_profile || '').toLowerCase()}` }, u.risk_profile || 'n/a')),
      el('dl', { class: 'profile-stats' },
        el('div', {}, el('dt', {}, 'Holdings'), el('dd', {}, String(pos.length))),
        el('div', {}, el('dt', {}, ccys.length > 1 ? 'Currencies' : 'Cost basis'), el('dd', {}, ccys.length > 1 ? ccys.join(', ') : (pos.length ? fmtMoney(cost, ccys[0] || 'USD') : '—')))));
    const list = $('#holdingsList');
    list.innerHTML = '';
    $('#holdingsCount').textContent = pos.length ? `${pos.length}` : '';
    if (!pos.length) list.append(el('li', { class: 'holdings-empty' }, 'No holdings yet — ask how to get started.'));
    for (const p of pos) {
      list.append(el('li', {}, el('span', { class: 'tk' }, p.ticker),
        el('span', { class: 'qty' }, `${fmtNum(Number(p.quantity), 4)} @ ${fmtMoney(Number(p.avg_cost), String(p.currency || 'USD').toUpperCase(), { decimals: 2 })}`)));
    }
    const first = String(u.name || '').split(' ')[0];
    const hr = new Date().getHours();
    $('#welcomeTitle').textContent = `${hr < 12 ? 'Good morning' : hr < 18 ? 'Good afternoon' : 'Good evening'}${first ? `, ${first}` : ''}.`;
  }

  function suggestionsFor(u) {
    const pos = (u.positions || []).map((p) => String(p.ticker).toUpperCase());
    const plain = pos.filter((t) => !t.includes('.'));
    if (pos.length) {
      const a = plain[0] || 'AAPL', b = plain[1] || 'MSFT';
      return [
        ['Portfolio', 'How is my portfolio doing?'],
        ['Risk', 'What happens to my portfolio if the market drops 20%?'],
        ['News', 'What’s the latest news on my holdings?'],
        ['Markets', `Compare ${a} and ${b}`],
        ['Report', 'Generate a PDF report of my portfolio'],
        ['Planning', `Can I retire at ${Math.max((u.age || 40) + 15, 55)} if I invest $2,000 a month?`],
      ];
    }
    return [
      ['Getting started', 'How should I start investing with $5,000?'],
      ['Learn', 'What is an index fund and should a beginner buy one?'],
      ['Planning', 'If I invest $500 a month at 7% for 25 years, how much will I have?'],
      ['Markets', 'Compare SPY and QQQ'],
      ['News', 'What’s moving the stock market today?'],
      ['Loans', 'What is the monthly payment on a $400k mortgage at 6.5% for 30 years?'],
    ];
  }
  function renderSuggestions() {
    const box = $('#suggestions'); box.innerHTML = '';
    for (const [kicker, text] of suggestionsFor(state.profile || {})) {
      box.append(el('button', { class: 'suggestion', type: 'button', onclick: () => send(text) },
        el('span', { class: 's-kicker' }, kicker), el('span', { class: 's-text' }, text)));
    }
  }

  // ── custom profile dialog ──
  const customDialog = $('#customDialog');
  $('#customProfileBtn').addEventListener('click', () => {
    $('#customJson').value = JSON.stringify(state.profile && Object.keys(state.profile).length ? state.profile : {
      user_id: 'custom', name: 'Custom Investor', age: 35, country: 'US', base_currency: 'USD', risk_profile: 'moderate',
      positions: [{ ticker: 'VOO', quantity: 20, avg_cost: 420, currency: 'USD', purchased_at: '2024-01-15' }],
      preferences: { preferred_benchmark: 'S&P 500' },
    }, null, 2);
    $('#customError').textContent = '';
    customDialog.showModal();
  });
  $('#customApply').addEventListener('click', (e) => {
    e.preventDefault();
    let p;
    try { p = JSON.parse($('#customJson').value); } catch (err) { $('#customError').textContent = `Invalid JSON: ${err.message}`; return; }
    if (!p || typeof p !== 'object' || Array.isArray(p)) { $('#customError').textContent = 'Profile must be a JSON object.'; return; }
    const bad = (p.positions || []).find((x) => !x || !x.ticker || !isFinite(Number(x.quantity)) || !isFinite(Number(x.avg_cost)));
    if (p.positions && !Array.isArray(p.positions)) { $('#customError').textContent = '"positions" must be an array.'; return; }
    if (bad) { $('#customError').textContent = 'Each position needs ticker, quantity and avg_cost.'; return; }
    p.user_id = p.user_id || 'custom';
    store.set('finsight.customProfile', JSON.stringify(p));
    state.profiles = state.profiles.filter((x) => x.id !== '__custom');
    state.profiles.push({ id: '__custom', profile: p, custom: true });
    const sel = $('#profileSelect');
    [...sel.options].filter((o) => o.value === '__custom').forEach((o) => o.remove());
    sel.append(el('option', { value: '__custom' }, `${p.name || 'Custom'} (custom) · ${titleCase(p.risk_profile || 'n/a')}`));
    sel.value = '__custom';
    customDialog.close();
    setProfile('__custom');
  });

  // ── system dialog ──
  async function openSystem() {
    const dlg = $('#systemDialog'), body = $('#systemBody');
    dlg.showModal();
    body.innerHTML = '<div class="skeleton"><div class="skeleton-line w60"></div><div class="skeleton-line w90"></div><div class="skeleton-line w75"></div></div>';
    try {
      const [st, mt, ag] = await Promise.all(['/status', '/metrics', '/agents'].map((u) => fetch(u).then((r) => r.json())));
      body.innerHTML = '';
      body.append(
        el('div', {}, sectionTitle('Models'), el('dl', { class: 'kv' },
          el('dt', {}, 'Provider'), el('dd', {}, titleCase(st.llm && st.llm.provider)),
          el('dt', {}, 'Fast tier'), el('dd', {}, el('code', {}, st.llm && st.llm.fast)),
          el('dt', {}, 'Analyst tier'), el('dd', {}, el('code', {}, st.llm && st.llm.strong)),
          el('dt', {}, 'Data'), el('dd', {}, (st.data_sources || []).join(' · ')))),
        el('div', {}, sectionTitle('Runtime'), el('div', { class: 'system-grid' },
          kpi('Requests served', fmtNum(mt.total_requests_served, 0)),
          kpi('Avg response', isNum(mt.average_response_time_ms) ? fmtMs(mt.average_response_time_ms) : '—'),
          kpi('p95 response', isNum(mt.p95_response_time_ms) ? fmtMs(mt.p95_response_time_ms) : '—', { hint: 'Shown after 20 requests.' }),
          kpi('Safety blocks', fmtNum(mt.safety_blocks_count, 0)),
          kpi('Uptime', isNum(mt.uptime_seconds) ? `${(mt.uptime_seconds / 3600).toFixed(1)} h` : '—'))),
        el('div', {}, sectionTitle('Agents', `${(ag.agents || []).length} registered`), el('ul', { class: 'agent-list' },
          (ag.agents || []).map((a) => el('li', {}, el('code', {}, a.name), el('span', { class: 'muted' }, a.description))))),
        el('div', {}, sectionTitle('Tool servers (MCP)'), el('ul', { class: 'agent-list' },
          (ag.mcp_servers || []).map((m) => el('li', {}, el('code', {}, m.name), el('span', { class: 'muted' }, m.description))))),
        el('p', { class: 'small' }, el('a', { href: '/docs', target: '_blank', rel: 'noopener' }, 'OpenAPI reference →'), '  ',
          el('a', { href: '/docs-custom', target: '_blank', rel: 'noopener' }, 'Endpoint guide (JSON) →')));
    } catch (_) {
      body.innerHTML = ''; body.append(el('div', { class: 'notice error', html: `${ICON.alert}<div>Couldn’t load system status.</div>` }));
    }
  }
  $('#systemBtn').addEventListener('click', openSystem);
  $('#statusBtn').addEventListener('click', openSystem);

  // ── composer ──
  function autosize() {
    input.style.height = 'auto';
    input.style.height = `${Math.min(200, input.scrollHeight)}px`;
    const n = input.value.length;
    $('#charCount').textContent = n > 1500 ? `${n} / 2000` : '';
    sendBtn.disabled = state.busy || !input.value.trim();
  }
  input.addEventListener('input', autosize);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!sendBtn.disabled) send(input.value); }
  });
  $('#composer').addEventListener('submit', (e) => { e.preventDefault(); if (!sendBtn.disabled) send(input.value); });
  stopBtn.addEventListener('click', () => { if (state.controller) state.controller.abort(); });

  function setBusy(b) {
    state.busy = b; thread.setAttribute('aria-busy', b ? 'true' : 'false');
    stopBtn.hidden = !b; sendBtn.hidden = b; autosize();
  }
  function nearBottom() { return thread.scrollHeight - thread.scrollTop - thread.clientHeight < 160; }
  function scrollDown(force = false) { if (force || nearBottom()) thread.scrollTop = thread.scrollHeight; }

  async function newChat() {
    if (state.controller) state.controller.abort();
    const old = state.sessionId;
    state.sessionId = uuid(); state.turns = 0;
    fetch(`/session/${encodeURIComponent(old)}/reset`, { method: 'POST' }).catch(() => {});
    thread.querySelectorAll('.msg').forEach((m) => m.remove());
    $('#welcome').hidden = false;
    $('#convTitle').textContent = 'New analysis';
    $('#convSub').textContent = 'Ask about your portfolio, risk, markets or planning';
    input.value = ''; autosize(); input.focus();
    closeNav();
  }
  $('#newChatBtn').addEventListener('click', newChat);

  // ───────────────────────── SSE ─────────────────────────
  async function* sseEvents(response, signal) {
    const reader = response.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    try {
      while (true) {
        if (signal && signal.aborted) return;
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        // A chunk can end between the \r and \n of a CRLF; hold the \r back so
        // it isn't normalised into a premature blank line (event boundary).
        let held = '';
        if (buf.endsWith('\r')) { held = '\r'; buf = buf.slice(0, -1); }
        buf = buf.replace(/\r\n?/g, '\n');
        let idx;
        while ((idx = buf.indexOf('\n\n')) >= 0) {
          const raw = buf.slice(0, idx); buf = buf.slice(idx + 2);
          let event = 'message'; const data = [];
          for (const line of raw.split('\n')) {
            if (!line || line.startsWith(':')) continue;
            if (line.startsWith('event:')) event = line.slice(6).trim();
            else if (line.startsWith('data:')) data.push(line.slice(5).replace(/^ /, ''));
          }
          if (event !== 'message' || data.length) yield { event, data: data.join('\n') };
        }
        buf += held;
      }
    } finally { try { reader.releaseLock(); } catch (_) { /* noop */ } }
  }
  const parseJson = (s) => { try { return JSON.parse(s); } catch (_) { return null; } };

  // ───────────────────────── message rendering ─────────────────────────
  function appendUser(text) {
    const m = el('div', { class: 'msg msg-user' }, el('div', { class: 'bubble-user' }, text));
    thread.append(m); scrollDown(true);
  }

  function createAi() {
    const traceHead = el('button', { class: 'trace-head', type: 'button', 'aria-expanded': 'false' },
      el('span', { class: 'spinner', 'aria-hidden': 'true' }), el('span', { class: 'trace-label' }, 'Starting…'),
      el('span', { class: 'trace-time' }, ''), el('span', { html: ICON.chev }));
    const steps = el('div', { class: 'steps' }, STEP_ORDER.map((s) => el('span', { class: 'step', 'data-step': s }, STEP_LABELS[s])));
    const detail = el('div', { class: 'trace-detail' });
    const trace = el('div', { class: 'trace' }, traceHead, steps, detail);
    traceHead.addEventListener('click', () => { const open = trace.classList.toggle('open'); traceHead.setAttribute('aria-expanded', String(open)); });
    const notice = el('div', { hidden: true });
    const answer = el('div', { class: 'answer' }, el('div', { class: 'skeleton' }, el('div', { class: 'skeleton-line w90' }), el('div', { class: 'skeleton-line w75' }), el('div', { class: 'skeleton-line w60' })));
    const results = el('div', {});
    const actions = el('div', { class: 'msg-actions', hidden: true });
    const body = el('div', { class: 'ai-body' }, trace, notice, answer, results, actions);
    const msg = el('div', { class: 'msg msg-ai' }, el('div', { class: 'ai-avatar', html: ICON.logo }), body);
    thread.append(msg); scrollDown(true);
    return { msg, trace, traceHead, steps, detail, notice, answer, results, actions, text: '', started: performance.now(), step: null, meta: null, resp: null };
  }

  function setStep(ai, step, label) {
    const order = STEP_ORDER.indexOf(step);
    ai.steps.querySelectorAll('.step').forEach((s) => {
      const i = STEP_ORDER.indexOf(s.dataset.step);
      s.classList.toggle('done', i < order);
      s.classList.toggle('active', i === order);
    });
    ai.step = step;
    if (label) ai.traceHead.querySelector('.trace-label').textContent = label;
  }

  function renderAnswer(ai, streaming) {
    ai.answer.innerHTML = md(ai.text) + (streaming ? '<span class="caret" aria-hidden="true"></span>' : '');
    const first = ai.answer.firstElementChild;
    if (first && first.tagName === 'P') first.classList.add('lead');
  }

  function fillTraceDetail(ai, timings) {
    const d = ai.detail; d.innerHTML = '';
    const meta = ai.meta || {}, resp = ai.resp || {};
    const ents = meta.entities || {};
    const entStr = Object.entries(ents).filter(([, v]) => v != null && !(Array.isArray(v) && !v.length)).map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(', ') : v}`).join(' · ');
    d.append(el('dl', { class: 'kv' },
      el('dt', {}, 'Routed to'), el('dd', {}, AGENT_NAMES[meta.agent] || meta.agent || '—', isNum(meta.confidence) ? el('span', { class: 'muted' }, ` · ${(meta.confidence * 100).toFixed(0)}% confidence`) : null),
      el('dt', {}, 'Intent'), el('dd', {}, meta.intent || '—'),
      entStr ? el('dt', {}, 'Entities') : null, entStr ? el('dd', {}, entStr) : null,
      meta.models ? el('dt', {}, 'Models') : null, meta.models ? el('dd', {}, `${meta.models.fast} (routing) · ${meta.models.strong} (analysis)`) : null));
    const em = resp.execution_metadata;
    const rows = [];
    if (timings) {
      rows.push(['guardrails', timings.safety], ['routing', timings.classify]);
      if (em && em.timings && Object.keys(em.timings).length) for (const [k, v] of Object.entries(em.timings)) rows.push([`↳ ${k}`, v]);
      else rows.push(['agents', timings.agents]);
      rows.push(['writing', timings.synthesis]);
    }
    if (rows.length) {
      const max = Math.max(1, ...rows.map((r) => r[1] || 0));
      d.append(el('div', {}, sectionTitle('Timeline', em && em.parallel ? `agents ran in parallel · saved ${fmtMs(em.time_saved_ms || 0)}` : null),
        el('div', { class: 'timing-bars' }, rows.map(([k, v]) => el('div', { class: 'timing-row' }, el('span', { class: 'lbl' }, k),
          el('div', { class: 'timing-track' }, el('div', { class: 'timing-fill', style: `width:${((v || 0) / max) * 100}%` })), el('span', { class: 'val' }, fmtMs(v || 0)))))));
    }
  }

  function finishAi(ai, { timings, stopped = false, failed = false } = {}) {
    const total = timings && timings.total ? timings.total : performance.now() - ai.started;
    clearInterval(ai.timer);
    const spin = ai.traceHead.querySelector('.spinner');
    if (spin) spin.outerHTML = failed || stopped ? ICON.alert.replace('<svg', '<svg class="check" style="color:var(--text-3)"') : ICON.check;
    ai.steps.hidden = true;
    const meta = ai.meta || {};
    const em = ai.resp && ai.resp.execution_metadata;
    const nAgents = em && em.agents_ran ? em.agents_ran.length : 0;
    const label = stopped ? 'Stopped' : failed ? 'Didn’t complete' : meta.blocked ? 'Compliance guardrail applied'
      : `${AGENT_NAMES[meta.agent] || 'Finsight'}${nAgents > 1 ? ` · ${nAgents} agents in parallel` : ''}`;
    ai.traceHead.querySelector('.trace-label').textContent = label;
    ai.traceHead.querySelector('.trace-time').textContent = fmtMs(total);
    fillTraceDetail(ai, timings);
    if (ai.text) renderAnswer(ai, false);
    else if (!ai.notice.hidden || stopped) ai.answer.remove();
    // actions
    ai.actions.innerHTML = '';
    const copy = el('button', { class: 'icon-btn', type: 'button', title: 'Copy answer', 'aria-label': 'Copy answer', html: ICON.copy });
    copy.addEventListener('click', async () => { try { await navigator.clipboard.writeText(ai.text); toast('Copied to clipboard'); } catch (_) { toast('Copy failed'); } });
    const retry = el('button', { class: 'icon-btn', type: 'button', title: 'Ask again', 'aria-label': 'Ask again', html: ICON.retry });
    retry.addEventListener('click', () => send(ai.query));
    if (ai.text) ai.actions.append(copy);
    ai.actions.append(retry, el('span', { class: 'sep' }),
      el('span', {}, new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })));
    ai.actions.hidden = false;
  }

  function showNotice(ai, kind, html) {
    ai.notice.className = `notice ${kind}`;
    ai.notice.innerHTML = `${kind === 'blocked' ? ICON.shield : ICON.alert}<div>${html}</div>`;
    ai.notice.hidden = false;
  }

  // ───────────────────────── send ─────────────────────────
  async function send(raw) {
    const query = String(raw || '').trim();
    if (!query || state.busy) return;
    $('#welcome').hidden = true;
    if (state.turns === 0) {
      $('#convTitle').textContent = query.length > 70 ? `${query.slice(0, 67)}…` : query;
      $('#convSub').textContent = `${state.profile.name || 'Investor'} · ${titleCase(state.profile.risk_profile || '')}`;
    }
    state.turns++;
    input.value = ''; autosize();
    appendUser(query);
    const ai = createAi();
    ai.query = query;
    ai.timer = setInterval(() => { ai.traceHead.querySelector('.trace-time').textContent = fmtMs(performance.now() - ai.started); }, 100);
    setStep(ai, 'safety', 'Checking compliance guardrails');
    setBusy(true);
    const controller = new AbortController();
    state.controller = controller;
    let timings = null, gotError = false, raf = 0;
    const user = { ...(state.profile || {}) };
    if (!user.user_id) user.user_id = state.profileId || 'anonymous';
    try {
      const res = await fetch('/chat', {
        method: 'POST', headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
        body: JSON.stringify({ query, user, session_id: state.sessionId }), signal: controller.signal,
      });
      if (!res.ok || !res.body) {
        const detail = await res.json().catch(() => ({}));
        throw new Error(res.status === 422 ? 'Your message couldn’t be processed — please keep it under 2,000 characters.' : (detail.detail || `Server error (${res.status})`));
      }
      for await (const { event, data } of sseEvents(res, controller.signal)) {
        if (event === 'progress') {
          const p = parseJson(data) || {};
          const step = p.stage === 'safety' ? 'safety' : p.stage === 'classify' ? 'classify' : p.stage === 'synthesise' ? 'synthesise' : 'agents';
          setStep(ai, step, p.label ? `${p.label}…` : null);
        } else if (event === 'meta') {
          ai.meta = parseJson(data) || {};
          if (ai.meta.blocked) { setStep(ai, 'synthesise', 'Compliance guardrail applied'); }
        } else if (event === 'result') {
          ai.resp = parseJson(data);
          const view = buildResultView(ai.resp);
          if (view) { ai.results.append(view); }
          scrollDown();
        } else if (event === 'delta') {
          const piece = parseJson(data);
          ai.text += typeof piece === 'string' ? piece : data;
          if (ai.meta && ai.meta.blocked) {
            showNotice(ai, 'blocked', `<strong>I can’t help with that request.</strong><br>${esc(ai.text)}`);
            ai.answer.innerHTML = ''; continue;
          }
          if (!raf) raf = requestAnimationFrame(() => { raf = 0; renderAnswer(ai, true); scrollDown(); });
        } else if (event === 'error') {
          const e = parseJson(data) || {};
          gotError = true;
          showNotice(ai, 'error', `<strong>${e.code === 'timeout' ? 'This took too long.' : 'Something went wrong.'}</strong><br>${esc(e.message || 'Please try again.')}`);
          if (!ai.text) ai.answer.remove();
        } else if (event === 'done') {
          const d = parseJson(data);
          timings = d && d.timings_ms ? d.timings_ms : null;
        }
      }
      if (raf) { cancelAnimationFrame(raf); raf = 0; }
      if (ai.meta && ai.meta.blocked) { ai.text = ''; ai.answer.remove(); }
      else if (!ai.text && !gotError) {
        gotError = true;
        showNotice(ai, 'error', '<strong>No answer was returned.</strong><br>Please try again in a moment.');
        ai.answer.remove();
      }
      finishAi(ai, { timings, failed: gotError });
    } catch (err) {
      if (raf) cancelAnimationFrame(raf);
      const aborted = err && err.name === 'AbortError';
      if (!aborted) {
        showNotice(ai, 'error', `<strong>Connection problem.</strong><br>${esc(err && err.message ? err.message : 'Check your connection and try again.')}`);
      }
      if (!ai.text) ai.answer.remove();
      finishAi(ai, { stopped: aborted, failed: !aborted });
    } finally {
      state.controller = null;
      setBusy(false);
      scrollDown();
      if (!matchMedia('(max-width: 960px)').matches) input.focus();
    }
  }

  // ───────────────────────── boot ─────────────────────────
  autosize();
  loadStatus();
  loadProfiles();
  input.focus();
})();
