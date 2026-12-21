/* Shared helpers used by every page. */
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const COL = {high: '#d64545', low: '#2e9e6b', blue: '#1d4ed8', navy: '#0b2545', teal: '#13a89e', gray: '#8795a8'};
const fmt = n => Number(n).toLocaleString('en-IN');
const pct = (x, d = 1) => (x * 100).toFixed(d) + '%';
const num = (v, d = 2) => (typeof v === 'number' && !Number.isInteger(v)) ? v.toFixed(d) : v;
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));

async function api(url, opts) {
  const r = await fetch(url, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) { const e = new Error(j.error || r.statusText); e.data = j; throw e; }
  return j;
}

/* Chart.js wrapper that destroys a previous chart on the same canvas. */
const _charts = {};
function chart(id, config) {
  if (_charts[id]) _charts[id].destroy();
  Chart.defaults.font.family = 'Inter, sans-serif';
  Chart.defaults.color = '#5b6b7d';
  config.options = Object.assign({responsive: true, maintainAspectRatio: false}, config.options || {});
  _charts[id] = new Chart(document.getElementById(id), config);
  return _charts[id];
}

/* Horizontal SHAP bar chart: red raises risk, green lowers it. */
function renderShap(canvasId, rows, n = 10) {
  const top = rows.slice(0, n);
  chart(canvasId, {
    type: 'bar',
    data: {
      labels: top.map(r => `${r.feature} = ${num(r.value)}`),
      datasets: [{data: top.map(r => r.shap_value), backgroundColor: top.map(r => r.shap_value > 0 ? COL.high : COL.low), borderRadius: 4}]
    },
    options: {
      indexAxis: 'y', plugins: {legend: {display: false}, tooltip: {callbacks: {label: c => `SHAP ${c.parsed.x.toFixed(4)}`}}},
      scales: {x: {title: {display: true, text: 'Contribution to P(High Risk)  (right = more risk)'}}, y: {ticks: {autoSkip: false}}}
    }
  });
}

function topFactors(rows) {
  const f = arr => arr.slice(0, 3).map(r => `<b>${esc(r.feature)}</b> (${esc(num(r.value))})`).join(', ') || 'none';
  return `<p><span class="tag high">Raises risk</span> ${f(rows.filter(r => r.shap_value > 0))}</p>
          <p><span class="tag low">Lowers risk</span> ${f(rows.filter(r => r.shap_value < 0))}</p>`;
}

function kvTable(obj) {
  return '<table class="kv">' + Object.entries(obj).map(([k, v]) =>
    `<tr><td>${esc(k.replace(/_/g, ' '))}</td><td><b>${esc(num(v))}</b></td></tr>`).join('') + '</table>';
}

/* Semicircle gauge (SVG) for P(High Risk). */
function gaugeSvg(p) {
  const len = Math.PI * 90, color = p >= 0.5 ? COL.high : COL.low;
  return `<div class="gauge"><svg viewBox="0 0 200 110">
    <path d="M10 100 A90 90 0 0 1 190 100" fill="none" stroke="#e8edf4" stroke-width="16" stroke-linecap="round"/>
    <path d="M10 100 A90 90 0 0 1 190 100" fill="none" stroke="${color}" stroke-width="16" stroke-linecap="round"
      stroke-dasharray="${len}" stroke-dashoffset="${len * (1 - p)}"/>
    <line x1="100" y1="6" x2="100" y2="22" stroke="#0b2545" stroke-width="2"/></svg>
    <div class="val">${pct(p)}</div></div>`;
}

function renderRecs(el, recs, disclaimer) {
  el.innerHTML = recs.map(r => `<div class="rec ${r.model_supported ? 'sup' : ''}">
    <h4>${esc(r.area)} <span class="tag ${r.model_supported ? 'sup' : 'gray'}">${r.model_supported ? 'supported by SHAP' : 'threshold-based'}</span></h4>
    <div class="small muted">Evidence: ${esc(r.evidence)}</div><div>${esc(r.recommendation)}</div></div>`).join('') +
    `<p class="small muted">${esc(disclaimer)}</p>`;
}

document.addEventListener('DOMContentLoaded', () => {
  const b = $('#burger'), m = $('#menu');
  if (b) b.addEventListener('click', () => m.classList.toggle('open'));
});
