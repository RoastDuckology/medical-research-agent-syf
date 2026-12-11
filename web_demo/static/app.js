const $ = (selector) => document.querySelector(selector);
const icons = () => window.lucide?.createIcons();
const escape = (value) => String(value).replace(/[&<>"']/g, c => ({
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;'
} [c]));
let corpus = [],
  result = null,
  activeSource = null,
  controller = null,
  steps = [];
let mode = 'synthetic_demo';
let mapTargets = [];
let history = [];
try {
  const stored = JSON.parse(sessionStorage.getItem('research-demo-runs') || '[]');
  if (Array.isArray(stored)) history = stored.filter(r => ['synthetic_demo', 'live'].includes(r.mode) && Array.isArray(r.documents) && r.report).slice(0, 20);
} catch {
  /* Storage can be disabled. */ }

function persist() {
  try {
    sessionStorage.setItem('research-demo-runs', JSON.stringify(history));
  } catch {
    /* Current run remains usable. */ }
}

function changeView(view) {
  document.querySelectorAll('.view').forEach(el => el.classList.toggle('hidden', el.id !== `${view}-view`));
  document.querySelectorAll('[data-view]').forEach(el => el.classList.toggle('active', el.dataset.view === view));
  $('#page-name').textContent = {
    research: '研究工作台',
    library: '知识库',
    history: '运行记录'
  } [view];
  if (view === 'history') renderHistory();
  if (view === 'library') renderLibrary();
}

function selectTab(tab) {
  for (const name of ['report', 'trace']) {
    $(`#${name}-panel`).classList.toggle('hidden', name !== tab);
    $(`#${name}-tab`).classList.toggle('selected', name === tab);
    $(`#${name}-tab`).setAttribute('aria-selected', String(name === tab));
  }
}

function renderSteps() {
  $('#step-count').textContent = steps.length;
  $('#trace-list').innerHTML = steps.map(step => `<li><span class="step-icon ${escape(step.status)}"><i data-lucide="${step.status === 'done' ? 'check' : step.status === 'error' ? 'x' : 'loader-circle'}"></i></span><div><strong>${escape(step.label)}</strong><small>${escape(step.node)} / ${escape(step.status)}</small></div></li>`).join('');
  icons();
}

function showSources(docs) {
  $('#source-count').textContent = docs.length;
  $('#source-list').innerHTML = docs.map(d => `<button class="source-item ${d.id===activeSource?'active':''}" data-source="${escape(d.id)}"><span class="source-id">${escape(d.id)}</span><span><strong>${escape(d.title)}</strong><small>${escape(d.kind)} · ${escape(d.date)}</small></span><i data-lucide="chevron-right"></i></button>`).join('');
  icons();
}

function selectSource(id, docs = result?.documents || []) {
  const doc = docs.find(d => d.id === id);
  if (!doc) return;
  activeSource = id;
  showSources(docs);
  const at = doc.quote ? doc.content.indexOf(doc.quote) : -1;
  const text = at < 0 ? escape(doc.content) : escape(doc.content.slice(0, at)) + '<mark>' + escape(doc.quote) + '</mark>' + escape(doc.content.slice(at + doc.quote.length));
  $('#source-detail').innerHTML = `<div class="source-file"><i data-lucide="file-text"></i><span>${escape(doc.filename)}</span></div><span class="tiny-label">原文 / ${result?.mode==='live'?'SELECTED EVIDENCE':'SYNTHETIC SOURCE'}</span><p class="source-text">${text}</p>${doc.metrics.length ? `<figure><figcaption>${escape(doc.metric_label)}</figcaption><canvas id="metric-chart" role="img" aria-label="${escape(doc.metrics.map(m=>`${m.label}: ${m.value}`).join(', '))}"></canvas><p class="chart-note">模拟数字，仅用于演示</p></figure>` : ''}<div class="source-foot"><i data-lucide="shield-check"></i> 原文匹配 ≠ 语义事实核验</div>`;
  icons();
  drawProvenance();
  if (doc.metrics.length) drawChart(doc);
}

function drawProvenance() {
  const canvas = $('#provenance');
  if (!canvas) return;
  const width = canvas.clientWidth || 260,
    height = Math.max(140, (result?.documents.length || 2) * 35),
    ratio = devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  canvas.style.height = height + 'px';
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  ctx.clearRect(0, 0, width, height);
  mapTargets = [];
  const claims = result?.report.claims || [],
    docs = result?.documents || [];
  const yAt = (index, total) => 25 + index * (height - 50) / Math.max(1, total - 1);
  let links = 0;
  claims.forEach((claim, i) => claim.citations.forEach(ref => {
    const j = docs.findIndex(d => d.id === ref.evidence_id);
    if (j < 0) return;
    links++;
    const a = yAt(i, claims.length),
      b = yAt(j, docs.length);
    ctx.beginPath();
    ctx.moveTo(43, a);
    ctx.bezierCurveTo(width * .48, a, width * .52, b, width - 47, b);
    ctx.strokeStyle = ref.evidence_id === activeSource ? '#bdd4a3' : '#53655d';
    ctx.lineWidth = ref.evidence_id === activeSource ? 1.7 : 1;
    ctx.stroke();
  }));
  ctx.font = '10px sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  claims.forEach((claim, i) => {
    const y = yAt(i, claims.length);
    ctx.fillStyle = '#35453d';
    ctx.beginPath();
    ctx.arc(32, y, 15, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#6a7e6e';
    ctx.stroke();
    ctx.fillStyle = '#c8d3c8';
    ctx.fillText(String(i + 1).padStart(2, '0'), 32, y);
  });
  docs.forEach((d, i) => {
    const y = yAt(i, docs.length),
      selected = d.id === activeSource;
    ctx.fillStyle = selected ? '#c3d6a6' : '#3f5045';
    ctx.beginPath();
    ctx.roundRect(width - 67, y - 14, 55, 28, 4);
    ctx.fill();
    ctx.fillStyle = selected ? '#30412c' : '#c0cbbd';
    ctx.fillText(d.id.length > 7 ? 'E' + (i + 1) : d.id, width - 39, y);
    mapTargets.push({
      x: width - 39,
      y,
      id: d.id
    });
  });
  $('#edge-count').textContent = links + ' LINKS';
}

function drawChart(doc) {
  const canvas = $('#metric-chart');
  if (!canvas) return;
  const width = Math.max(180, canvas.parentElement.clientWidth),
    height = 146,
    ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  canvas.style.height = height + 'px';
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  ctx.font = '12px sans-serif';
  const max = Math.max(...doc.metrics.map(m => m.value)) * 1.25;
  doc.metrics.forEach((m, i) => {
    const y = 16 + i * 39;
    ctx.fillStyle = '#677375';
    ctx.fillText(m.label, 0, y + 14);
    ctx.fillStyle = '#edf0f0';
    ctx.fillRect(48, y, width - 95, 21);
    ctx.fillStyle = ['#227e78', '#b77b51', '#657e9c'][i % 3];
    ctx.fillRect(48, y, (width - 95) * m.value / max, 21);
    ctx.fillStyle = '#29383b';
    ctx.fillText(m.value, width - 39, y + 15);
  });
}

function showResult(data) {
  result = data;
  $('#download').disabled = false;
  const live = data.mode === 'live';
  const review = live && data.semantic_review === 'model_judgment_not_human_audit' ? (data.review_passed ? '模型审核通过 · 非人工核验' : '模型审核未通过') : '';
  const reviewBadge = review ? `<span>${review}</span>` : '';
  $('#report-panel').innerHTML = `<div class="report-meta"><span class="validation"><i data-lucide="check-check"></i> 引用结构校验通过</span><span>${escape(data.elapsed_ms)} ms · ${data.model_calls ?? '未知'} 次模型调用${live?' · '+(data.total_tokens ?? '未知')+' tokens':''}</span></div><div class="report-title"><span class="tiny-label">${live?'LIVE AGENT REPORT':'SYNTHETIC RESEARCH BRIEF'}</span><h2>${escape(data.query)}</h2><p>${live?'真实 Agent 生成 · 合成资料与可选外部研究来源':'合成资料摘录与预编写结论 · 非模型生成'}</p></div><div class="claims">${data.report.claims.length ? data.report.claims.map((c,i) => `<article class="claim"><span class="claim-index">${String(i+1).padStart(2,'0')}</span><div><span class="claim-kind">${live?({fact:'事实陈述',inference:'推断',proposal:'建议'}[c.kind]||'结论'):'演示记录中的事实'}</span><p>${escape(c.text)}</p>${c.uncertainty?`<p class="muted">不确定性：${escape(c.uncertainty)}</p>`:''}<div class="citations">${c.citations.map(ref => `<button data-citation="${escape(ref.evidence_id)}" title="查看引用原文"><i data-lucide="file-check-2"></i>${escape(ref.evidence_id)}<i data-lucide="arrow-up-right"></i></button>`).join('')}</div></div></article>`).join('') : '<div class="no-match"><i data-lucide="search-x"></i><h3>证据不足，暂不作答</h3><p>当前资料无法支持事实性结论。</p></div>'}</div><section class="limitations"><h3><i data-lucide="info"></i> 信息边界</h3>${data.report.limitations.map(l=>`<p>${escape(l)}</p>`).join('')}</section>${data.report.next_steps?.length?`<section class="next-steps"><h3>后续研究</h3>${data.report.next_steps.map(s=>`<p>${escape(s)}</p>`).join('')}</section>`:''}<div class="run-footer">RUN ${escape(data.run_id)} ${reviewBadge}</div>`;
  $('#composer-status').textContent = '运行完成';
  showSources(data.documents);
  drawProvenance();
  if (data.documents.length) selectSource(data.documents[0].id);
  else $('#source-detail').innerHTML = '<p class="muted">没有可展示的证据。</p>';
  icons();
}

function handleEvent(event) {
  if (event.type === 'step') {
    const old = steps.findIndex(s => s.node === event.node);
    if (old >= 0) steps[old] = event;
    else steps.push(event);
    renderSteps();
  } else if (event.type === 'sources') showSources(event.documents);
  else if (event.type === 'error') throw new Error(event.message);
  else if (event.type === 'result') {
    event.steps = [...steps];
    showResult(event);
    history.unshift(event);
    history = history.slice(0, 20);
    persist();
    selectTab('report');
  }
}
async function run(event) {
  event.preventDefault();
  if (controller) return;
  const query = $('#query').value.trim();
  if (query.length < 2) {
    showError('请输入至少两个字符的研究问题。');
    return;
  }
  if (mode === 'live' && !$('#consent').checked) {
    showError('请先确认 API 费用与数据发送。');
    return;
  }
  controller = new AbortController();
  steps = [];
  result = null;
  activeSource = null;
  renderSteps();
  drawProvenance();
  $('#error').classList.add('hidden');
  $('#submit').disabled = true;
  $('#download').disabled = true;
  $('#stop').classList.remove('hidden');
  $('#composer-status').textContent = '研究执行中';
  showSources([]);
  $('#source-detail').innerHTML = '';
  $('#report-panel').innerHTML = '<div class="empty-state" role="status"><i data-lucide="loader-circle"></i><h2>正在检索合成资料…</h2></div>';
  icons();
  try {
    const response = await fetch('/api/research', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Research-Client': 'workbench'
      },
      body: JSON.stringify({
        query,
        top_k: Number($('#top-k').value),
        mode,
        strategy: $('#strategy').value,
        consent: $('#consent').checked
      }),
      signal: controller.signal
    });
    if (!response.ok) throw new Error(`请求失败 (${response.status})，请检查问题长度或服务状态。`);
    const reader = response.body.getReader(),
      decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const {
        done,
        value
      } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {
        stream: true
      });
      let split;
      while ((split = buffer.indexOf('\n')) >= 0) {
        const line = buffer.slice(0, split);
        buffer = buffer.slice(split + 1);
        if (line.trim()) handleEvent(JSON.parse(line));
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) handleEvent(JSON.parse(buffer));
    if (!result) throw new Error('执行流提前结束，未收到完整报告。');
  } catch (error) {
    showError(error.name === 'AbortError' ? '本次请求已停止。' : error.message);
    $('#composer-status').textContent = '运行未完成';
    if (!result) $('#report-panel').innerHTML = '<div class="empty-state"><h2>本次运行未完成</h2><p>可以修改问题后重试。</p></div>';
  } finally {
    controller = null;
    $('#submit').disabled = false;
    $('#stop').classList.add('hidden');
  }
}

function showError(message) {
  $('#error').textContent = message;
  $('#error').classList.remove('hidden');
}

function download(name, content, type) {
  const url = URL.createObjectURL(new Blob([content], {
    type
  }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderLibrary() {
  const query = $('#library-search').value.toLowerCase();
  const rows = corpus.filter(d => [d.title, d.tags, d.content].join(' ').toLowerCase().includes(query));
  $('#library-list').innerHTML = rows.length ? rows.map(d => `<details class="library-row"><summary><span class="document-icon"><i data-lucide="file-text"></i></span><span><strong>${escape(d.title)}</strong><small>${escape(d.filename)}</small></span><span class="library-kind">${escape(d.kind)}</span><time>${escape(d.date)}</time><i data-lucide="chevron-down"></i></summary><div class="library-content"><span class="tiny-label">合成资料 · ${escape(d.id)}</span><p>${escape(d.content)}</p><button class="secondary" data-query="${escape(d.title)}">以此主题研究 <i data-lucide="arrow-up-right"></i></button></div></details>`).join('') : '<p class="muted">没有匹配的资料。</p>';
  icons();
}

function renderHistory() {
  $('#history-list').innerHTML = history.length ? history.map((r, i) => `<button class="history-row" data-history="${i}"><i data-lucide="file-clock"></i><span><strong>${escape(r.query)}</strong><small>${escape(r.run_id)} · ${r.documents.length} 条证据 · ${r.mode==='live'?'真实 Agent':'合成演示'}</small></span><i data-lucide="arrow-up-right"></i></button>`).join('') : '<div class="empty-state"><i data-lucide="history"></i><h2>还没有运行记录</h2></div>';
  icons();
}
document.addEventListener('click', event => {
  const modeButton = event.target.closest('[data-mode]');
  if (modeButton && !modeButton.disabled && !controller) {
    mode = modeButton.dataset.mode;
    document.querySelectorAll('[data-mode]').forEach(b => b.classList.toggle('active', b.dataset.mode === mode));
    $('#consent-row').classList.toggle('hidden', mode !== 'live');
    $('#strategy').classList.toggle('hidden', mode !== 'live');
    $('#mode-badge').textContent = mode === 'live' ? 'LIVE AGENT' : 'SYNTHETIC DEMO';
    $('#api-status').textContent = mode === 'live' ? '真实 LangGraph · 隔离合成资料 · 付费 API' : '演示模式 · 不消耗 API · 不读取私人资料';
  }
  const nav = event.target.closest('[data-view]');
  if (nav) changeView(nav.dataset.view);
  const preset = event.target.closest('[data-query]');
  if (preset) {
    changeView('research');
    $('#query').value = preset.dataset.query;
    $('#query').focus();
  }
  const tab = event.target.closest('[data-tab]');
  if (tab) selectTab(tab.dataset.tab);
  const source = event.target.closest('[data-source]');
  if (source) selectSource(source.dataset.source);
  const citation = event.target.closest('[data-citation]');
  if (citation) {
    selectSource(citation.dataset.citation);
    if (innerWidth < 1100) $('#source-detail').scrollIntoView({
      behavior: 'smooth',
      block: 'center'
    });
  }
  const old = event.target.closest('[data-history]');
  if (old && !controller) {
    const r = history[Number(old.dataset.history)];
    changeView('research');
    $('#query').value = r.query;
    steps = r.steps || [];
    renderSteps();
    showResult(r);
    selectTab('report');
  }
});
$('#query-form').addEventListener('submit', run);
$('#stop').addEventListener('click', () => controller?.abort());
$('#new-run').addEventListener('click', () => {
  if (controller) {
    controller.abort();
    return;
  }
  result = null;
  activeSource = null;
  steps = [];
  renderSteps();
  showSources([]);
  drawProvenance();
  $('#download').disabled = true;
  $('#error').classList.add('hidden');
  $('#report-panel').innerHTML = '<div class="empty-state"><i data-lucide="scan-text"></i><h2>从一个研究问题开始</h2><p>6 份合成资料已就绪</p></div>';
  $('#source-detail').innerHTML = '<p class="muted">运行研究后查看原文证据。</p>';
  changeView('research');
  selectTab('report');
  $('#query').value = '';
  $('#query').focus();
  icons();
});
$('#download').addEventListener('click', () => result && download(`research-${result.run_id}.md`, `# ${result.mode==='live'?'Agent 研究报告':'合成数据演示'}\n\n问题：${result.query}\n\n${result.markdown}`, 'text/markdown;charset=utf-8'));
$('#export-corpus').addEventListener('click', () => download('synthetic-research-corpus.json', JSON.stringify(corpus, null, 2), 'application/json'));
$('#clear-history').addEventListener('click', () => {
  history = [];
  persist();
  renderHistory();
});
$('#library-search').addEventListener('input', renderLibrary);
window.addEventListener('resize', () => {
  const doc = result?.documents.find(d => d.id === activeSource);
  if (doc?.metrics.length) drawChart(doc);
});
window.addEventListener('resize', drawProvenance);
$('#provenance').addEventListener('click', event => {
  const box = event.currentTarget.getBoundingClientRect();
  const target = mapTargets.find(p => Math.abs(event.clientX - box.left - p.x) < 30 && Math.abs(event.clientY - box.top - p.y) < 17);
  if (target) selectSource(target.id);
});
fetch('/api/corpus').then(r => {
  if (!r.ok) throw new Error('知识库加载失败');
  return r.json();
}).then(data => {
  corpus = data.documents;
  renderLibrary();
  if (!controller && !result) run(new Event('submit'));
}).catch(() => showError('无法连接演示服务，请确认本地服务已启动。'));
fetch('/api/capabilities').then(r => r.json()).then(data => {
  if (data.live_configured) {
    $('#live-mode').disabled = false;
    $('#live-mode').title = '真实 API 调用；需要确认后执行';
  }
}).catch(() => {});
icons();
