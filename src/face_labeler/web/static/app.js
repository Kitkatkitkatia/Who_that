const state = {
  mode: 'clusters',
  people: [],
  focusedFace: null,
  triageItem: null,
  triageCands: [],
  skipped: new Set(),
  bulkPerson: null,
  lastBulkIdx: null,
  clusterOffset: 0,
  clusterLimit: 25,
  clusterMinSize: 2,
  imagesPerson: null,
  imagesIncludeAuto: false,
  imagesOffset: 0,
  imagesLimit: 30,
  viewerLoadId: 0,
  helpHtml: null,
};

const DOM_PROPS = new Set([
  'className', 'value', 'checked', 'selected', 'disabled', 'required', 'draggable',
]);
const statusEl = document.getElementById('statusMsg');
const peopleListEl = document.getElementById('peopleList');
const appEl = document.getElementById('app');
const viewerEl = document.getElementById('viewer');
const fullImgEl = document.getElementById('fullImg');
const fullSvgEl = document.getElementById('fullSvg');

const setMsg = text => { statusEl.textContent = text; };
const shortId = () => (
  crypto.randomUUID ? crypto.randomUUID().slice(0, 8) : Math.random().toString(36).slice(2, 10)
);

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, val] of Object.entries(props ?? {})) {
    if (val == null || val === false) continue;
    if (key.startsWith('on') && typeof val === 'function') {
      node.addEventListener(key.slice(2).toLowerCase(), val);
    } else if (DOM_PROPS.has(key)) {
      node[key] = val;
    } else {
      node.setAttribute(key, String(val));
    }
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    node.append(child instanceof Node ? child : String(child));
  }
  return node;
}

async function api(url, opts) {
  const res = await fetch(url, opts);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  if (!res.ok) {
    const detail = Array.isArray(data?.detail)
      ? data.detail.map(d => d.msg || JSON.stringify(d)).join('; ')
      : data?.detail;
    throw new Error(detail || text || `HTTP ${res.status}`);
  }
  return data;
}

function clearViewer() {
  state.viewerLoadId += 1;
  fullImgEl.removeAttribute('src');
  fullImgEl.style.visibility = 'hidden';
  fullSvgEl.style.visibility = 'hidden';
  fullSvgEl.replaceChildren();
}

async function openFull(face) {
  state.focusedFace = face;
  clearViewer();
  const loadId = state.viewerLoadId;

  fullSvgEl.setAttribute('viewBox', `0 0 ${face.width} ${face.height}`);
  const [x1, y1, x2, y2] = face.bbox;
  const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
  rect.setAttribute('x', x1);
  rect.setAttribute('y', y1);
  rect.setAttribute('width', x2 - x1);
  rect.setAttribute('height', y2 - y1);
  rect.setAttribute('fill', 'none');
  rect.setAttribute('stroke', '#88c0d0');
  rect.setAttribute('stroke-width', Math.max(3, face.width * 0.004));
  fullSvgEl.replaceChildren(rect);

  if (!viewerEl.open) viewerEl.showModal();

  fullImgEl.src = `/image/${face.image_id}`;
  try {
    await fullImgEl.decode();
  } catch {
    if (loadId === state.viewerLoadId) setMsg('Failed to load full image');
    return;
  }
  if (loadId !== state.viewerLoadId) return;

  fullImgEl.style.visibility = 'visible';
  fullSvgEl.style.visibility = 'visible';
}

viewerEl.addEventListener('close', clearViewer);

async function refreshPeople() {
  state.people = await api('/api/people');
  peopleListEl.replaceChildren(
    ...state.people.map(p => el('option', { value: p.name }))
  );
}

async function setMode(mode, { refresh = true } = {}) {
  state.mode = mode;
  const tabs = {
    clusters: 'tabClusters',
    triage: 'tabTriage',
    bulk: 'tabBulk',
    images: 'tabImages',
    help: 'tabHelp',
  };
  for (const [name, id] of Object.entries(tabs)) {
    document.getElementById(id).classList.toggle('active', name === mode);
  }
  if (mode === 'help') return renderHelp();
  if (refresh) await refreshPeople();
  if (mode === 'clusters') return renderClusters();
  if (mode === 'triage') return renderTriage();
  if (mode === 'images') return renderImages();
  return renderBulk(state.bulkPerson);
}

async function assign(faceIds, name, { status = 'verified', hidden = false, force = false, mustBeNew = false } = {}) {
  const cleanName = typeof name === 'string' ? name.trim() : name;
  if (status !== 'ignored' && status !== 'unlabeled' && !cleanName) {
    setMsg('Enter a person name');
    return;
  }
  try {
    await api('/api/assign', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        face_ids: faceIds,
        name: cleanName,
        status,
        hidden,
        force,
        must_be_new: mustBeNew,
      }),
    });
    for (const id of faceIds) state.skipped.delete(id);
    setMsg(`Updated ${faceIds.length} face(s)`);
    await setMode(state.mode);
  } catch (err) {
    if (mustBeNew && err.message.includes('collision')) {
      return assign(faceIds, `stranger_${shortId()}`, { status, hidden, force, mustBeNew: true });
    }
    if (err.message.includes('cannot-link') && confirm(`${err.message}\nAssign anyway?`)) {
      return assign(faceIds, cleanName, { status, hidden, force: true, mustBeNew });
    }
    setMsg(err.message);
  }
}

const hideStranger = faceIds =>
  assign(faceIds, `stranger_${shortId()}`, { hidden: true, mustBeNew: true });

function skipTriageFace() {
  if (!state.triageItem) return;
  state.skipped.add(state.triageItem.id);
  setMsg(`Deferred #${state.triageItem.id} (${state.skipped.size} skipped this session)`);
  renderTriage();
}

function resetSkipped() {
  state.skipped.clear();
  setMsg('Cleared deferred faces');
  renderTriage();
}

function promptNewPerson(faceIds) {
  const name = prompt('Person name:');
  if (name?.trim()) assign(faceIds, name);
}

async function undo() {
  try {
    const res = await api('/api/undo', { method: 'POST' });
    setMsg(`Reverted ${res.restored} face(s)`);
    await setMode(state.mode);
  } catch (err) {
    setMsg(err.message);
  }
}

function normalizeClusterPage(raw) {
  if (!Array.isArray(raw)) return raw;
  const eligible = raw.filter(c => c.total >= state.clusterMinSize);
  return {
    total_clusters: eligible.length,
    hidden_small: raw.length - eligible.length,
    offset: state.clusterOffset,
    limit: state.clusterLimit,
    clusters: eligible.slice(state.clusterOffset, state.clusterOffset + state.clusterLimit),
  };
}

function makePager({ hasPrev, hasNext, onPrev, onNext, label, extra = [] }) {
  const step = fn => () =>
    Promise.resolve(fn())
      .then(() => window.scrollTo(0, 0))
      .catch(err => setMsg(err.message));
  return el(
    'div',
    { className: 'actions', style: 'align-items:center;' },
    el('button', { type: 'button', disabled: !hasPrev, onClick: step(onPrev) }, 'Prev'),
    el('button', { type: 'button', disabled: !hasNext, onClick: step(onNext) }, 'Next'),
    ...extra,
    el('span', { className: 'muted' }, label)
  );
}

function clusterSection(cluster) {
  const input = el('input', {
    name: 'person',
    list: 'peopleList',
    placeholder: 'Existing or new name',
    required: true,
  });

  const strip = el(
    'div',
    { className: 'strip' },
    cluster.samples.map(face =>
      el(
        'div',
        { className: 'card', onMouseenter: () => { state.focusedFace = face; } },
        el('img', {
          className: 'crop',
          src: `/crop/${face.id}`,
          loading: 'lazy',
          decoding: 'async',
          onClick: () => openFull(face),
        }),
        el('div', { className: 'muted' }, `d=${face.dist.toFixed(2)}`)
      )
    )
  );

  const form = el(
    'form',
    {
      onSubmit: ev => {
        ev.preventDefault();
        assign(cluster.face_ids, input.value);
      },
    },
    input,
    el('button', { type: 'submit' }, 'Verify cluster'),
    el('button', { type: 'button', onClick: () => assign(cluster.face_ids, null, { status: 'ignored' }) }, 'Ignore'),
    el('button', { type: 'button', onClick: () => hideStranger(cluster.face_ids) }, 'Hide stranger')
  );

  const medoidImageId = cluster.samples[0]?.image_id;

  return el(
    'section',
    { className: 'cluster' },
    el(
      'div',
      { className: 'cluster-head' },
      el(
        'div',
        {},
        el('strong', {}, `Cluster #${cluster.cluster_id}`),
        ' ',
        el('span', { className: 'muted' }, `(${cluster.total} faces; medoid first, edge samples last)`)
      ),
      medoidImageId != null &&
        el(
          'button',
          {
            type: 'button',
            onClick: () => window.open(`/image/${medoidImageId}`, '_blank', 'noopener'),
          },
          'Open full image'
        )
    ),
    strip,
    form
  );
}

async function renderClusters() {
  const params = new URLSearchParams({
    offset: String(state.clusterOffset),
    limit: String(state.clusterLimit),
    min_size: String(state.clusterMinSize),
  });
  const data = normalizeClusterPage(await api(`/api/clusters?${params}`));

  if (data.total_clusters > 0 && state.clusterOffset >= data.total_clusters) {
    state.clusterOffset = Math.floor((data.total_clusters - 1) / state.clusterLimit) * state.clusterLimit;
    return renderClusters();
  }

  const toggleMin = el(
    'button',
    {
      type: 'button',
      onClick: () => {
        state.clusterMinSize = state.clusterMinSize === 1 ? 2 : 1;
        state.clusterOffset = 0;
        renderClusters();
      },
    },
    state.clusterMinSize === 1 ? 'Hide singletons' : `Show singletons (${data.hidden_small} hidden)`
  );

  if (!data.clusters.length) {
    appEl.replaceChildren(
      el('div', { className: 'actions' }, toggleMin),
      el('p', { className: 'muted' }, 'No clusters match this filter.')
    );
    return;
  }

  const start = data.offset + 1;
  const end = data.offset + data.clusters.length;
  const hasPrev = data.offset > 0;
  const hasNext = end < data.total_clusters;

  const pagerOpts = {
    hasPrev,
    hasNext,
    label: `Showing ${start}-${end} of ${data.total_clusters}`,
    onPrev: () => {
      state.clusterOffset = Math.max(0, state.clusterOffset - state.clusterLimit);
      return renderClusters();
    },
    onNext: () => {
      state.clusterOffset += state.clusterLimit;
      return renderClusters();
    },
  };

  appEl.replaceChildren(
    makePager({ ...pagerOpts, extra: [toggleMin] }),
    ...data.clusters.map(clusterSection),
    makePager(pagerOpts)
  );
}

async function renderTriage() {
  const skipParam = [...state.skipped].join(',');
  const data = await api(`/api/triage?skip=${encodeURIComponent(skipParam)}`);
  state.triageCands = data.candidates || [];
  state.triageItem = data.face || null;
  state.focusedFace = state.triageItem;

  if (!data.face) {
    if (data.skipped_count > 0) {
      appEl.replaceChildren(
        el('p', { className: 'muted' }, `Only ${data.skipped_count} deferred face(s) remain.`),
        el('button', { type: 'button', onClick: resetSkipped }, 'Review deferred faces')
      );
    } else {
      appEl.replaceChildren(el('p', { className: 'muted' }, 'Triage queue empty.'));
    }
    return;
  }

  const face = data.face;
  const note = data.skipped_count ? ` (${data.skipped_count} deferred)` : '';

  appEl.replaceChildren(
    el('p', { className: 'muted' }, `${data.remaining} remaining${note}. Hover or press Space for full photo.`),
    el('img', {
      className: 'crop',
      style: 'width:180px;height:180px;margin:0',
      src: `/crop/${face.id}`,
      onClick: () => openFull(face),
    }),
    el(
      'div',
      { className: 'cands' },
      data.candidates.map((c, idx) =>
        el(
          'button',
          { type: 'button', onClick: () => assign([face.id], c.name) },
          el('img', { className: 'crop', src: `/crop/${c.thumb_face_id}` }),
          el('div', {}, `[${idx + 1}] ${c.name}`),
          el('div', { className: 'muted' }, c.score.toFixed(3))
        )
      )
    ),
    el(
      'div',
      { className: 'actions' },
      el('button', { type: 'button', onClick: () => promptNewPerson([face.id]) }, 'New person (N)'),
      el('button', { type: 'button', onClick: skipTriageFace }, 'Skip for now (S)'),
      el('button', { type: 'button', onClick: () => assign([face.id], null, { status: 'ignored' }) }, 'Ignore (X)'),
      el('button', { type: 'button', onClick: () => hideStranger([face.id]) }, 'Hide stranger'),
      data.skipped_count > 0 &&
        el('button', { type: 'button', onClick: resetSkipped }, `Reset deferred (${data.skipped_count})`)
    )
  );
}

function bboxOverlay(width, height, bboxes) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.setAttribute('style', 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none;');

  for (const [x1, y1, x2, y2] of bboxes) {
    const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    rect.setAttribute('x', x1);
    rect.setAttribute('y', y1);
    rect.setAttribute('width', x2 - x1);
    rect.setAttribute('height', y2 - y1);
    rect.setAttribute('fill', 'none');
    rect.setAttribute('stroke', '#88c0d0');
    rect.setAttribute('stroke-width', Math.max(4, width * 0.005));
    svg.append(rect);
  }
  return svg;
}

async function renderImages() {
  const params = new URLSearchParams({
    include_auto: String(state.imagesIncludeAuto),
    offset: String(state.imagesOffset),
    limit: String(state.imagesLimit),
  });
  if (state.imagesPerson) params.set('person', state.imagesPerson);

  const data = await api(`/api/labeled-images?${params}`);
  state.imagesPerson = data.person;

  if (data.total > 0 && state.imagesOffset >= data.total) {
    state.imagesOffset = Math.floor((data.total - 1) / state.imagesLimit) * state.imagesLimit;
    return renderImages();
  }

  const autoToggle = el(
    'label',
    { className: 'muted', style: 'display:flex;gap:4px;align-items:center;' },
    el('input', {
      type: 'checkbox',
      checked: state.imagesIncludeAuto,
      onChange: ev => {
        state.imagesIncludeAuto = ev.target.checked;
        state.imagesOffset = 0;
        renderImages();
      },
    }),
    'Include auto'
  );

  if (!data.people.length) {
    appEl.replaceChildren(
      el('div', { className: 'actions' }, autoToggle),
      el('p', { className: 'muted' }, 'No labeled images yet.')
    );
    return;
  }

  const pills = el(
    'div',
    { className: 'actions' },
    data.people.map(p =>
      el(
        'button',
        {
          type: 'button',
          className: p.name === data.person ? 'active' : '',
          onClick: () => {
            state.imagesPerson = p.name;
            state.imagesOffset = 0;
            renderImages();
          },
        },
        `${p.name} (${p.image_count})`
      )
    )
  );

  const hasPrev = data.offset > 0;
  const hasNext = data.offset + data.images.length < data.total;
  const rangeText = data.total
    ? `${data.person}: ${data.offset + 1}-${data.offset + data.images.length} of ${data.total} photos`
    : `${data.person}: 0 photos`;

  const pagerOpts = {
    hasPrev,
    hasNext,
    label: rangeText,
    onPrev: () => {
      state.imagesOffset = Math.max(0, state.imagesOffset - state.imagesLimit);
      return renderImages();
    },
    onNext: () => {
      state.imagesOffset += state.imagesLimit;
      return renderImages();
    },
  };

  const grid = el(
    'div',
    { style: 'display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px;' },
    data.images.map(item => {
      const focusTarget = { ...item, bbox: item.bboxes[0] };
      return el(
        'div',
        { className: 'card', onMouseenter: () => { state.focusedFace = focusTarget; } },
        el(
          'div',
          { style: 'position:relative;cursor:pointer;', onClick: () => openFull(focusTarget) },
          el('img', {
            src: `/thumb/${item.image_id}?max_side=640`,
            loading: 'lazy',
            decoding: 'async',
            style: 'width:100%;height:auto;display:block;border-radius:6px;',
          }),
          bboxOverlay(item.width, item.height, item.bboxes)
        ),
        el(
          'div',
          { style: 'display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:6px;' },
          el(
            'div',
            {
              className: 'muted',
              title: item.rel_path,
              style: 'overflow:hidden;text-overflow:ellipsis;white-space:nowrap;text-align:left;',
            },
            item.rel_path
          ),
          el(
            'button',
            {
              type: 'button',
              style: 'flex-shrink:0;padding:3px 8px;font-size:12px;',
              title: `Remove ${data.person} label from this photo`,
              onClick: () => assign(item.face_ids, null, { status: 'unlabeled' }),
            },
            'Unlabel'
          )
        )
      );
    })
  );

  appEl.replaceChildren(
    pills,
    makePager({ ...pagerOpts, extra: [autoToggle] }),
    grid,
    makePager(pagerOpts)
  );
}

async function renderBulk(selectedPerson = null) {
  const eligible = state.people.filter(p => p.has_exemplars);
  const personName = eligible.some(p => p.name === selectedPerson)
    ? selectedPerson
    : eligible[0]?.name || '';
  state.bulkPerson = personName || null;

  if (!personName) {
    appEl.replaceChildren(el('p', { className: 'muted' }, 'Verify at least one person first.'));
    return;
  }

  const items = await api(`/api/stragglers?person=${encodeURIComponent(personName)}`);
  state.lastBulkIdx = null;
  const entries = [];

  const select = el(
    'select',
    {
      onChange: () => {
        state.bulkPerson = select.value;
        renderBulk(select.value);
      },
    },
    eligible.map(p => el('option', { value: p.name, selected: p.name === personName }, p.name))
  );

  const selectedIds = () =>
    entries.filter(e => e.card.classList.contains('selected')).map(e => e.face.id);

  const assignBtn = el(
    'button',
    {
      type: 'button',
      onClick: () => {
        const ids = selectedIds();
        if (ids.length) assign(ids, select.value);
      },
    },
    'Assign selected (0)'
  );

  const updateCount = () => {
    assignBtn.textContent = `Assign selected (${selectedIds().length})`;
  };

  const grid = el(
    'div',
    {
      className: 'grid',
      onDragstart: ev => ev.preventDefault(),
      onMousedown: ev => {
        if (ev.shiftKey) ev.preventDefault();
      },
    },
    items.map((face, idx) => {
      const card = el(
        'div',
        {
          className: 'card',
          onMouseenter: () => { state.focusedFace = face; },
          onClick: ev => {
            if (ev.shiftKey && state.lastBulkIdx !== null) {
              const lo = Math.min(state.lastBulkIdx, idx);
              const hi = Math.max(state.lastBulkIdx, idx);
              for (let i = lo; i <= hi; i++) entries[i].card.classList.add('selected');
            } else {
              card.classList.toggle('selected');
            }
            state.lastBulkIdx = idx;
            updateCount();
          },
        },
        el('img', {
          className: 'crop',
          src: `/crop/${face.id}`,
          draggable: false,
          loading: 'lazy',
          decoding: 'async',
        }),
        el('div', { className: 'muted' }, face.score.toFixed(3))
      );
      entries.push({ face, card });
      return card;
    })
  );

  appEl.replaceChildren(
    el(
      'div',
      { style: 'margin-bottom:10px;display:flex;gap:8px;align-items:center;flex-wrap:wrap;' },
      select,
      assignBtn,
      el(
        'button',
        {
          type: 'button',
          onClick: () => {
            const ids = selectedIds();
            if (ids.length) assign(ids, null, { status: 'ignored' });
          },
        },
        'Ignore selected'
      ),
      el('span', { className: 'muted' }, 'Click or Shift-click range. Space opens hovered photo.')
    ),
    grid
  );
}

async function renderHelp() {
  state.focusedFace = null;
  if (!state.helpHtml) {
    const res = await fetch('/static/help.html?v=3');
    if (!res.ok) throw new Error(`Failed to load help (${res.status})`);
    state.helpHtml = await res.text();
  }
  appEl.innerHTML = state.helpHtml;
}

viewerEl.addEventListener('click', () => viewerEl.close());
document.getElementById('tabClusters').addEventListener('click', () => setMode('clusters'));
document.getElementById('tabTriage').addEventListener('click', () => setMode('triage'));
document.getElementById('tabBulk').addEventListener('click', () => setMode('bulk'));
document.getElementById('btnUndo').addEventListener('click', undo);
document.getElementById('tabImages').addEventListener('click', () => setMode('images'));
document.getElementById('tabHelp').addEventListener('click', () => setMode('help'));

const themeBtn = document.getElementById('btnTheme');
function syncThemeButton() {
  const isLight = document.documentElement.dataset.theme === 'light';
  themeBtn.textContent = isLight ? 'Dark mode' : 'Light mode';
}
themeBtn.addEventListener('click', () => {
  const next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
  document.documentElement.dataset.theme = next;
  localStorage.setItem('face-labeler-theme', next);
  syncThemeButton();
});
syncThemeButton();

document.addEventListener('keydown', ev => {
  const tag = document.activeElement?.tagName;
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(tag)) return;

  if (ev.code === 'Space' && state.focusedFace) {
    ev.preventDefault();
    viewerEl.open ? viewerEl.close() : openFull(state.focusedFace);
    return;
  }
  if (viewerEl.open) return;

  const key = ev.key.toLowerCase();
  if (key === 'z') { undo(); return; }
  if (state.mode !== 'triage' || !state.triageItem) return;

  if (ev.key >= '1' && ev.key <= '5' && state.triageCands[Number(ev.key) - 1]) {
    assign([state.triageItem.id], state.triageCands[Number(ev.key) - 1].name);
  } else if (ev.key === 'Enter' && state.triageCands[0]) {
    assign([state.triageItem.id], state.triageCands[0].name);
  } else if (key === 'n') {
    promptNewPerson([state.triageItem.id]);
  } else if (key === 's') {
    skipTriageFace();
  } else if (key === 'x') {
    assign([state.triageItem.id], null, { status: 'ignored' });
  }
});

refreshPeople()
  .then(() => setMode('clusters', { refresh: false }))
  .catch(err => setMsg(err.message));