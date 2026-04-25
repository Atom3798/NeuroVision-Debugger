// ── state ─────────────────────────────────────────────────────────────────
const state = {
  uploadedFile: null,
  exportJobId: null,
  profileJobId: null,
  pollTimer: null,
  charts: {},          // chart instances keyed by canvas id
  currentProfileJobId: null,  // for the live results panel
};

// ── init ──────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  loadModels();
  initDropzone();
});

// ── tabs ──────────────────────────────────────────────────────────────────
function switchTab(tab) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === `${tab}-panel`));
  if (tab === 'history') loadHistory();
}

// ── models dropdown ───────────────────────────────────────────────────────
async function loadModels() {
  try {
    const { models } = await apiGet('/api/models');
    const sel = document.getElementById('model-select');
    sel.innerHTML = models.map(m => `<option value="${m}">${m}</option>`).join('');
    sel.value = 'resnet18';
  } catch { /* server not running yet */ }
}

// ── dropzone ──────────────────────────────────────────────────────────────
function initDropzone() {
  const zone = document.getElementById('dropzone');
  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    const f = e.dataTransfer.files[0];
    if (f) handleFileSelect(f);
  });
}

function handleFileSelect(file) {
  if (!file) return;
  if (!file.name.endsWith('.onnx')) {
    toast('Only .onnx files are supported.', 'err');
    return;
  }
  state.uploadedFile = file;
  const zone = document.getElementById('dropzone');
  const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
  zone.innerHTML = `
    <div class="file-badge">
      <span class="file-badge-icon">📦</span>
      <div>
        <div class="file-badge-name">${escHtml(file.name)}</div>
        <div class="file-badge-size">${sizeMb} MB</div>
      </div>
      <button class="file-badge-clear" onclick="clearFile(event)" title="Remove">✕</button>
    </div>`;
}

function clearFile(e) {
  e.stopPropagation();
  state.uploadedFile = null;
  document.getElementById('file-input').value = '';
  const zone = document.getElementById('dropzone');
  zone.innerHTML = `
    <input type="file" id="file-input" accept=".onnx" hidden onchange="handleFileSelect(this.files[0])" />
    <div id="dropzone-content">
      <svg class="upload-icon" viewBox="0 0 48 48" fill="none">
        <path d="M24 32V8M24 8L14 18M24 8L34 18" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M8 36v4a4 4 0 004 4h24a4 4 0 004-4v-4" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"/>
      </svg>
      <p class="upload-title">Drop your ONNX model here</p>
      <p class="upload-sub">or click to browse &nbsp;·&nbsp; <code>.onnx</code> files only</p>
    </div>`;
  document.getElementById('file-input').addEventListener('change', e => handleFileSelect(e.target.files[0]));
}

// ── export ────────────────────────────────────────────────────────────────
async function startExport() {
  const btn = document.getElementById('export-btn');
  btn.disabled = true;

  const body = {
    model_name: document.getElementById('model-select').value,
    opset:      parseInt(document.getElementById('opset').value),
    batch:      parseInt(document.getElementById('export-B').value),
    channels:   parseInt(document.getElementById('export-C').value),
    height:     parseInt(document.getElementById('export-H').value),
    width:      parseInt(document.getElementById('export-W').value),
  };

  try {
    const { job_id } = await apiPost('/api/export', body);
    state.exportJobId = job_id;
    renderProgress('export-status', 0, 'Initializing export…');
    poll(job_id, 'export');
  } catch (err) {
    toast(`Export failed: ${err}`, 'err');
    btn.disabled = false;
  }
}

// ── profile ───────────────────────────────────────────────────────────────
async function startProfile() {
  if (!state.uploadedFile) {
    toast('Please upload an ONNX file first.', 'err');
    return;
  }
  const btn = document.getElementById('profile-btn');
  btn.disabled = true;

  const form = new FormData();
  form.append('onnx_file', state.uploadedFile);
  form.append('provider', document.querySelector('input[name="provider"]:checked').value);
  form.append('batch',    document.getElementById('profile-B').value);
  form.append('channels', document.getElementById('profile-C').value);
  form.append('height',   document.getElementById('profile-H').value);
  form.append('width',    document.getElementById('profile-W').value);
  form.append('runs',     document.getElementById('prof-runs').value);
  form.append('warmup',   document.getElementById('prof-warmup').value);

  try {
    const res = await fetch('/api/profile', { method: 'POST', body: form });
    if (!res.ok) throw new Error(await res.text());
    const { job_id } = await res.json();
    state.profileJobId = job_id;
    state.currentProfileJobId = job_id;
    renderProgress('profile-status', 0, 'Initializing profiler…');
    poll(job_id, 'profile');
  } catch (err) {
    toast(`Profile failed: ${err}`, 'err');
    btn.disabled = false;
  }
}

// ── polling ───────────────────────────────────────────────────────────────
function poll(jobId, type) {
  clearInterval(state.pollTimer);
  state.pollTimer = setInterval(async () => {
    try {
      const job = await apiGet(`/api/jobs/${jobId}`);
      const statusEl = document.getElementById(`${type}-status`);

      if (job.status === 'running') {
        renderProgress(statusEl.id, job.progress, job.message);
        return;
      }

      clearInterval(state.pollTimer);

      if (job.status === 'error') {
        statusEl.innerHTML = `<div class="error-box">⚠️ ${escHtml(job.error)}</div>`;
        statusEl.classList.remove('hidden');
        document.getElementById(`${type}-btn`).disabled = false;
        toast(`Job failed: ${job.error}`, 'err');
        return;
      }

      // done
      if (type === 'export') {
        renderExportResult(statusEl, job.result, jobId);
        document.getElementById('export-btn').disabled = false;
      } else {
        // fetch full result with latencies
        const full = await apiGet(`/api/jobs/${jobId}/full`);
        renderProfileResult(statusEl, full.result, jobId);
        document.getElementById('profile-btn').disabled = false;
      }
      toast('Done!', 'ok');
    } catch (e) {
      console.error(e);
    }
  }, 600);
}

// ── render: export result ─────────────────────────────────────────────────
function renderExportResult(container, result, jobId) {
  const shape = result.input_shape.join(' × ');
  container.innerHTML = `
    <div class="export-result-card">
      <span class="export-result-icon">✅</span>
      <div style="flex:1">
        <div class="export-result-name">${escHtml(result.model_name)}.onnx</div>
        <div class="export-result-meta">
          ${result.file_size_mb} MB &nbsp;·&nbsp; opset ${result.opset} &nbsp;·&nbsp; ${shape}
        </div>
      </div>
      <a class="btn-download" href="/api/jobs/${jobId}/download/onnx">
        ⬇ Download ONNX
      </a>
    </div>`;
  container.classList.remove('hidden');
}

// ── render: profile result ────────────────────────────────────────────────
function renderProfileResult(container, result, jobId) {
  container.innerHTML = `
    <div class="result-header">
      <div>
        <div class="result-title">Profile Results</div>
        <div class="result-meta">
          Provider: <strong>${result.provider.toUpperCase()}</strong>
          &nbsp;·&nbsp; Shape: ${result.input_shape.join(' × ')}
          &nbsp;·&nbsp; ${result.runs} runs
        </div>
      </div>
    </div>

    <div class="metrics-row">
      <div class="metric-card">
        <div class="metric-label">Mean Latency</div>
        <div class="metric-value">${result.mean_ms}<span class="metric-unit">ms</span></div>
        <div class="metric-sub">±${result.std_ms} ms std</div>
      </div>
      <div class="metric-card accent-purple">
        <div class="metric-label">p50 Latency</div>
        <div class="metric-value">${result.p50_ms}<span class="metric-unit">ms</span></div>
      </div>
      <div class="metric-card accent-amber">
        <div class="metric-label">p95 Latency</div>
        <div class="metric-value">${result.p95_ms}<span class="metric-unit">ms</span></div>
      </div>
      <div class="metric-card accent-green">
        <div class="metric-label">Throughput</div>
        <div class="metric-value">${result.throughput_rps}<span class="metric-unit">req/s</span></div>
      </div>
      <div class="metric-card">
        <div class="metric-label">Peak Memory</div>
        <div class="metric-value">${result.peak_rss_mb}<span class="metric-unit">MB</span></div>
        <div class="metric-sub">start: ${result.start_rss_mb} MB</div>
      </div>
    </div>

    <div class="charts-grid">
      <div class="card chart-card">
        <h3>Latency over Iterations</h3>
        <canvas id="chart-timeseries" height="180"></canvas>
      </div>
      <div class="card chart-card">
        <h3>Latency Distribution</h3>
        <canvas id="chart-histogram" height="180"></canvas>
      </div>
      <div class="card chart-card">
        <h3>Memory Usage (RSS)</h3>
        <canvas id="chart-memory" height="150"></canvas>
      </div>
    </div>

    <div class="actions-row">
      <a class="btn-download" href="/api/jobs/${jobId}/download/csv">⬇ Download CSV</a>
      <button class="btn-secondary" onclick="copySummary(${JSON.stringify(result).replace(/</g,'\\u003c')})">📋 Copy Summary</button>
    </div>`;
  container.classList.remove('hidden');

  // destroy old charts if any
  ['chart-timeseries', 'chart-histogram', 'chart-memory'].forEach(id => {
    if (state.charts[id]) { state.charts[id].destroy(); delete state.charts[id]; }
  });

  requestAnimationFrame(() => {
    state.charts['chart-timeseries'] = buildTimeseriesChart(result.latencies);
    state.charts['chart-histogram']  = buildHistogramChart(result.latencies, result.mean_ms, result.p95_ms);
    state.charts['chart-memory']     = buildMemoryChart(result.start_rss_mb, result.peak_rss_mb);
  });
}

// ── charts ────────────────────────────────────────────────────────────────
const CHART_DEFAULTS = {
  color: '#94a3b8',
  borderColor: 'rgba(30,42,64,1)',
};

Chart.defaults.color = CHART_DEFAULTS.color;
Chart.defaults.borderColor = CHART_DEFAULTS.borderColor;

function chartBase(id, type, data, options = {}) {
  const ctx = document.getElementById(id).getContext('2d');
  return new Chart(ctx, { type, data, options: { responsive: true, ...options } });
}

function buildTimeseriesChart(latencies) {
  // downsample to at most 300 points for legibility
  const step = latencies.length > 300 ? Math.ceil(latencies.length / 300) : 1;
  const pts = latencies.filter((_, i) => i % step === 0);
  const labels = pts.map((_, i) => (i * step + 1).toString());

  const gradient = document.getElementById('chart-timeseries').getContext('2d').createLinearGradient(0, 0, 0, 180);
  gradient.addColorStop(0, 'rgba(34,211,238,.35)');
  gradient.addColorStop(1, 'rgba(34,211,238,.02)');

  return chartBase('chart-timeseries', 'line', {
    labels,
    datasets: [{
      label: 'Latency (ms)',
      data: pts,
      borderColor: '#22d3ee',
      borderWidth: 1.5,
      backgroundColor: gradient,
      pointRadius: 0,
      tension: 0.2,
      fill: true,
    }],
  }, {
    plugins: { legend: { display: false } },
    scales: {
      x: { ticks: { maxTicksLimit: 8 }, grid: { color: 'rgba(255,255,255,.04)' } },
      y: { ticks: { callback: v => `${v.toFixed(1)}ms` }, grid: { color: 'rgba(255,255,255,.04)' } },
    },
  });
}

function buildHistogramChart(latencies, mean, p95) {
  const BINS = 30;
  const min = Math.min(...latencies);
  const max = Math.max(...latencies);
  const step = (max - min) / BINS || 1;
  const counts = new Array(BINS).fill(0);
  for (const v of latencies) {
    counts[Math.min(Math.floor((v - min) / step), BINS - 1)]++;
  }
  const labels = counts.map((_, i) => (min + (i + 0.5) * step).toFixed(1));

  return chartBase('chart-histogram', 'bar', {
    labels,
    datasets: [{
      label: 'Count',
      data: counts,
      backgroundColor: 'rgba(167,139,250,.55)',
      borderColor: 'rgba(167,139,250,.9)',
      borderWidth: 1,
      borderRadius: 2,
    }],
  }, {
    plugins: {
      legend: { display: false },
      annotation: {},
    },
    scales: {
      x: { ticks: { maxTicksLimit: 8 }, grid: { display: false } },
      y: { grid: { color: 'rgba(255,255,255,.04)' }, beginAtZero: true },
    },
  });
}

function buildMemoryChart(startRss, peakRss) {
  return chartBase('chart-memory', 'bar', {
    labels: ['Start RSS', 'Peak RSS'],
    datasets: [{
      data: [startRss, peakRss],
      backgroundColor: ['rgba(34,211,238,.4)', 'rgba(167,139,250,.4)'],
      borderColor: ['rgba(34,211,238,.9)', 'rgba(167,139,250,.9)'],
      borderWidth: 1.5,
      borderRadius: 4,
    }],
  }, {
    indexAxis: 'y',
    plugins: { legend: { display: false } },
    scales: {
      x: { ticks: { callback: v => `${v} MB` }, grid: { color: 'rgba(255,255,255,.04)' } },
      y: { grid: { display: false } },
    },
  });
}

// ── history ───────────────────────────────────────────────────────────────
async function loadHistory() {
  const list = document.getElementById('history-list');
  try {
    const { jobs } = await apiGet('/api/jobs');
    if (!jobs.length) {
      list.innerHTML = '<div class="empty-state">No jobs yet. Run an export or profile to see history.</div>';
      return;
    }
    list.innerHTML = jobs.map(j => historyItem(j)).join('');
  } catch {
    list.innerHTML = '<div class="empty-state">Could not load history.</div>';
  }
}

function historyItem(job) {
  const ts = new Date(job.created_at * 1000).toLocaleTimeString();
  const statusClass = { done: 'done', running: 'running', error: 'error' }[job.status] || 'running';

  let meta = '';
  if (job.type === 'export' && job.status === 'done') {
    meta = `${job.result.file_size_mb} MB &nbsp;·&nbsp; opset ${job.result.opset}`;
  } else if (job.type === 'profile' && job.status === 'done') {
    meta = `mean ${job.result.mean_ms} ms &nbsp;·&nbsp; ${job.result.throughput_rps} req/s &nbsp;·&nbsp; ${job.result.provider.toUpperCase()}`;
  }

  let actions = '';
  if (job.type === 'export' && job.status === 'done') {
    actions = `<a class="btn-download" href="/api/jobs/${job.id}/download/onnx">⬇ ONNX</a>`;
  } else if (job.type === 'profile' && job.status === 'done') {
    actions = `<a class="btn-download" href="/api/jobs/${job.id}/download/csv">⬇ CSV</a>`;
  }

  return `
    <div class="history-item">
      <span class="history-badge ${job.type}">${job.type}</span>
      <div style="flex:1;min-width:0">
        <div class="history-name">${escHtml(job.name)}</div>
        <div class="history-meta">${ts}${meta ? ' &nbsp;·&nbsp; ' + meta : ''}</div>
      </div>
      <span class="history-status ${statusClass}">${job.status}</span>
      <div class="history-actions">${actions}</div>
    </div>`;
}

// ── progress bar ──────────────────────────────────────────────────────────
function renderProgress(containerId, pct, msg) {
  const el = document.getElementById(containerId);
  el.innerHTML = `
    <div class="progress-wrap">
      <div class="progress-header">
        <span class="progress-msg">${escHtml(msg)}</span>
        <span class="progress-pct">${pct}%</span>
      </div>
      <div class="progress-track">
        <div class="progress-fill" style="width:${pct}%"></div>
      </div>
    </div>`;
  el.classList.remove('hidden');
}

// ── copy summary ──────────────────────────────────────────────────────────
function copySummary(result) {
  const txt = `# NeuroVision Debugger — Profile Summary
- Mean latency: ${result.mean_ms} ms
- Std latency:  ${result.std_ms} ms
- p50 latency:  ${result.p50_ms} ms
- p95 latency:  ${result.p95_ms} ms
- Throughput:   ${result.throughput_rps} req/s
- Start RSS:    ${result.start_rss_mb} MB
- Peak RSS:     ${result.peak_rss_mb} MB
- Provider:     ${result.provider}
- Input shape:  ${result.input_shape.join(' × ')}
- Runs:         ${result.runs}`;
  navigator.clipboard.writeText(txt).then(() => toast('Summary copied to clipboard', 'ok'));
}

// ── toast ─────────────────────────────────────────────────────────────────
let toastTimer;
function toast(msg, type = 'info') {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.className = `toast ${type} show`;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 3500);
}

// ── fetch helpers ─────────────────────────────────────────────────────────
async function apiGet(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  return res.json();
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function escHtml(str) {
  return String(str).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
