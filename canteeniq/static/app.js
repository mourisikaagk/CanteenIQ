// ---- shared helpers (CanteenIQ) ----
const $ = (id) => document.getElementById(id);
let _busy = 0;
function spin(on) { _busy += on ? 1 : -1; $('spinner').style.display = _busy > 0 ? 'flex' : 'none'; }
function toast(msg, type = 'success') {
  const el = document.createElement('div');
  el.className = `toast align-items-center text-bg-${type} border-0 show`;
  el.innerHTML = `<div class="d-flex"><div class="toast-body"></div><button class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button></div>`;
  el.querySelector('.toast-body').textContent = msg;
  $('toasts').appendChild(el); setTimeout(() => el.remove(), 5500);
}
const CSRF = (document.querySelector('meta[name=csrf]') || {}).content || '';
async function api(url, opts = {}, quiet = false) {
  spin(true);
  try {
    opts.headers = Object.assign({'X-CSRF-Token': CSRF}, opts.headers || {});
    if (opts.body && !(opts.body instanceof FormData)) { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(opts.body); }
    const r = await fetch(url, opts); let j = {};
    try { j = await r.json(); } catch (e) {}
    if (r.status === 401) { window.location = '/login'; throw new Error('Please sign in'); }
    if (!r.ok) throw new Error(j.error || `Request failed (${r.status})`);
    return j;
  } catch (e) { if (!quiet) toast(e.message, 'danger'); throw e; } finally { spin(false); }
}
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const num = (x, d = 1) => (x === null || x === undefined || isNaN(x)) ? '–' : Number(x).toLocaleString('en-IN', {maximumFractionDigits: d});
const rs = (x) => 'Rs ' + num(x, 0);
const PAL = ['#12a594','#0f2a43','#f59e0b','#dc3545','#6f42c1','#3b82f6','#84cc16','#ec4899','#14b8a6','#a16207'];
const _charts = {};
function chart(id, type, labels, sets, opts = {}) {
  if (_charts[id]) _charts[id].destroy();
  const ds = sets.map((s, i) => ({label: s.label, data: s.data, borderColor: s.color || PAL[i % 10],
    backgroundColor: s.bg || (type === 'line' ? (s.color || PAL[i % 10]) + '22' : s.color || PAL[i % 10]), tension: .25, pointRadius: s.pr ?? 0,
    borderDash: s.dash || [], fill: s.fill || false, type: s.type, borderWidth: 2}));
  _charts[id] = new Chart($(id), {type, data: {labels, datasets: ds},
    options: {responsive: true, maintainAspectRatio: false, interaction: {mode: 'index', intersect: false},
      plugins: {legend: {display: sets.length > 1 || opts.legend}, title: {display: !!opts.title, text: opts.title}},
      scales: type === 'doughnut' ? {} : {y: {beginAtZero: opts.zero !== false, title: {display: !!opts.y, text: opts.y}}, x: {ticks: {maxTicksLimit: 12}}}, ...(opts.extra || {})}});
}
function table(id, cols, rows, empty = 'No data yet') {
  const t = $(id);
  if (!rows || !rows.length) { t.innerHTML = `<tbody><tr><td class="text-muted p-3">${empty}</td></tr></tbody>`; return; }
  t.innerHTML = '<thead><tr>' + cols.map(c => `<th>${c.t}</th>`).join('') + '</tr></thead><tbody>' +
    rows.map(r => '<tr>' + cols.map(c => `<td>${c.f ? c.f(r) : esc(r[c.k])}</td>`).join('') + '</tr>').join('') + '</tbody>';
}
const badge = (txt, cls) => `<span class="badge badge-${cls || txt}">${esc(txt)}</span>`;
function kpi(label, value, cls = '') { return `<div class="col-6 col-md-3 col-xl"><div class="kpi ${cls}"><div class="l">${label}</div><div class="v">${value}</div></div></div>`; }
async function fillItems(selId, withAll = false) {
  const items = await api('/api/items', {}, true); const s = $(selId);
  s.innerHTML = (withAll ? '<option value="">All items</option>' : '<option value="">Select item…</option>') + items.map(i => `<option value="${i.id}">${esc(i.name)}</option>`).join('');
  return items;
}
function formData(formId) { const o = {}; new FormData($(formId)).forEach((v, k) => o[k] = v); return o; }
function tomorrow(addDays = 1) { const d = new Date(); d.setDate(d.getDate() + addDays); return d.toISOString().slice(0, 10); }
function mustValid(formId) { const f = $(formId); f.classList.add('was-validated'); return f.checkValidity(); }
function explainList(arr) { return '<ul class="explain">' + arr.map(x => `<li>${esc(x)}</li>`).join('') + '</ul>'; }
async function synthBanner() {
  try { const s = await api('/api/settings', {}, true); const syn = s.data_origins.find(o => o.data_origin === 'synthetic');
    const real = s.data_origins.filter(o => o.data_origin !== 'synthetic').reduce((a, o) => a + o.n, 0);
    if (syn && $('synthtag')) $('synthtag').innerHTML = `<a class="synth-tag" href="/settings" title="${syn.n.toLocaleString()} simulated records (${syn.first_date} to ${syn.last_date}); genuine records: ${real}. Synthetic data are not real canteen observations.">SYNTHETIC DEMO DATA</a>`;
  } catch (e) {}
}
async function resolveAlert(id, reload) { await api('/api/alerts/' + id + '/resolve', {method: 'POST'}); toast('Alert resolved'); reload(); }
document.addEventListener('DOMContentLoaded', synthBanner);
