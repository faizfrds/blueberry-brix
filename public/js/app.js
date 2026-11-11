import { locate, cropFor, toTensors } from './preprocess.js';

const ort = window.ort;
ort.env.wasm.wasmPaths = new URL('../vendor/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 4) : 1;

const VIEWS = ['Top', 'Bottom', 'Side 1', 'Side 2', 'Side 3', 'Side 4'];
const state = { registry: null, model: null, session: null, sessionId: null, shots: Array(6).fill(null) };
const $ = (s) => document.querySelector(s);

function softmax(a) { const m = Math.max(...a), e = a.map(v => Math.exp(v - m)), s = e.reduce((p, v) => p + v, 0); return e.map(v => v / s); }
const argmax = (a) => a.indexOf(Math.max(...a));
const mean = (rows) => rows[0].map((_, j) => rows.reduce((p, r) => p + r[j], 0) / rows.length);

async function loadRegistry() {
  state.registry = await (await fetch('models/registry.json', { cache: 'no-cache' })).json();
  const ids = state.registry.models.map(m => m.id);
  const want = new URLSearchParams(location.search).get('model') || safeGet('bb-model');
  pickModel(ids.includes(want) ? want : state.registry.default);
  const sel = $('#model-select');
  sel.innerHTML = state.registry.models.map(m => `<option value="${m.id}">${m.name} · ${m.version}</option>`).join('');
  sel.value = state.model.id;
  sel.onchange = () => { pickModel(sel.value); safeSet('bb-model', sel.value); renderSlots(); };
}
function safeGet(k) { try { return localStorage.getItem(k); } catch { return null; } }
function safeSet(k, v) { try { localStorage.setItem(k, v); } catch {} }

function pickModel(id) {
  state.model = state.registry.models.find(m => m.id === id);
  $('#model-name').textContent = state.model.name;
  $('#model-desc').textContent = state.model.description;
  const mt = state.model.metrics || {};
  $('#model-metrics').textContent = [mt.brixMAE && `Brix error ±${mt.brixMAE} °Bx`, mt.widthMAE && `width error ±${mt.widthMAE} mm`, mt.heightMAE && `top-bottom error ±${mt.heightMAE} mm`,
    mt.brixHighLowAcc && `high/low Brix ${Math.round(mt.brixHighLowAcc * 100)}% correct`].filter(Boolean).join(' · ');
  // re-crop with the new model's settings
  state.shots.forEach((s, i) => s && setShot(i, s.img));
  hideResult();
}

async function getSession() {
  if (state.session && state.sessionId === state.model.id) return state.session;
  setStatus(`Loading ${state.model.name} model…`);
  state.session = await ort.InferenceSession.create(state.model.file, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  state.sessionId = state.model.id;
  return state.session;
}

function renderSlots() {
  const grid = $('#slots');
  grid.innerHTML = '';
  VIEWS.forEach((name, i) => {
    const s = state.shots[i];
    const el = document.createElement('div');
    el.className = 'slot' + (s ? ' filled' : '');
    el.innerHTML = `
      <div class="thumb">${s ? '' : `<span class="num">${i + 1}</span>`}</div>
      <div class="slot-foot">
        <span class="slot-name">${name}</span>
        ${s ? `<span class="flag ${s.ok ? 'ok' : 'warn'}" title="${s.note}">${s.ok ? 'berry found' : 'check crop'}</span>` : ''}
      </div>
      <div class="slot-actions">
        <label class="btn small">${s ? 'Retake' : 'Camera'}<input type="file" accept="image/*" capture="environment" data-i="${i}"></label>
        <label class="btn small ghost">Upload<input type="file" accept="image/*" data-i="${i}" ${i === 0 ? 'multiple' : ''}></label>
      </div>`;
    if (s) el.querySelector('.thumb').appendChild(s.crop.canvas);
    grid.appendChild(el);
  });
  grid.querySelectorAll('input[type=file]').forEach(inp => inp.onchange = (e) => onFiles(+e.target.dataset.i, [...e.target.files]));
  const n = state.shots.filter(Boolean).length;
  $('#count').textContent = `${n} of 6`;
  $('#estimate').disabled = n < 6;
  $('#clear').hidden = n === 0;
}

async function onFiles(i, files) {
  // Uploading several at once fills the slots in order from the one chosen.
  $('#estimate').disabled = true; setStatus('Reading photos…');
  for (const [k, f] of files.slice(0, 6).entries()) {
    const slot = (i + k) % 6;
    try {
      const img = await createImageBitmap(f, { imageOrientation: 'from-image' });
      setShot(slot, img);
    } catch (err) {
      renderSlots(); setStatus(`Couldn't read ${f.name}. HEIC photos only open in Safari; try a JPEG.`, true);
    }
  }
  if ($('#status').textContent === 'Reading photos…') setStatus('');
  renderSlots();
}

function setShot(i, img) {
  const det = locate(img);
  const crop = cropFor(img, det, state.model);
  const ok = crop.centreSource === 'detected' && crop.scaleSource === 'card';
  const note = ok ? 'Berry and colour card detected' :
    `${crop.centreSource === 'detected' ? 'Berry found' : 'Berry not found, used guide position'}; ${crop.scaleSource === 'card' ? 'card found' : 'card not found, scale from frame width'}`;
  state.shots[i] = { img, det, crop, ok, note };
  hideResult();
}

function setStatus(msg, err = false) { const s = $('#status'); s.textContent = msg || ''; s.classList.toggle('err', err); }
function hideResult() { $('#result').hidden = true; }

async function estimate() {
  const btn = $('#estimate'); btn.disabled = true;
  try {
    const sess = await getSession();
    const m = state.model, o = m.outputs;
    const per = [];
    for (let i = 0; i < 6; i++) {
      setStatus(`Analysing view ${i + 1} of 6…`);
      await new Promise(r => setTimeout(r, 0));
      const t = toTensors(state.shots[i].crop.canvas, m);
      const res = await sess.run({ [sess.inputNames[0]]: new ort.Tensor('float32', t.data, [t.n, 3, t.size, t.size]) });
      const rows = (name, k) => Array.from({ length: t.n }, (_, r) => Array.from(res[name].data.slice(r * k, r * k + k)));
      per.push({
        brix3: mean(rows(o.brix3, 3).map(softmax)), size3: mean(rows(o.size3, 3).map(softmax)),
        reg: mean(rows(o.reg, 2)), brix2: mean(rows(o.brix2, 2).map(softmax)),
        height: o.height && res[o.height] ? mean(rows(o.height, 1))[0] : null,
      });
    }
    const agg = { brix3: mean(per.map(p => p.brix3)), size3: mean(per.map(p => p.size3)), reg: mean(per.map(p => p.reg)), brix2: mean(per.map(p => p.brix2)),
      height: per[0].height == null ? null : per.reduce((t, p) => t + p.height, 0) / per.length };
    state.last = { agg, per }; window.bbState = state;
    showResult(agg, per);
    setStatus('');
  } catch (err) {
    console.error(err); setStatus('Something went wrong running the model: ' + err.message, true);
  } finally { btn.disabled = false; }
}

function showResult(agg, per) {
  const m = state.model, T = m.targets;
  const brix = agg.reg[0] * T.brix.std + T.brix.mean;
  const width = agg.reg[1] * T.width.std + T.width.mean;
  // Headline class follows the regressed value so the label always agrees with the number;
  // the bars show the separate classification head.
  const bin = (v, cuts) => cuts.filter(c => v >= c).length;
  const bc = bin(brix, m.brixClasses.cuts), sc = bin(width, m.sizeClasses.cuts);
  const pHigh = agg.brix2[1];
  const spread = (k, t) => { const v = per.map(p => p.reg[k] * t.std + t.mean); return Math.max(...v) - Math.min(...v); };
  $('#brix-val').textContent = brix.toFixed(1);
  $('#brix-class').textContent = `${m.brixClasses.labels[bc]} sweetness`;
  $('#brix-sub').textContent = `${Math.round(pHigh * 100)}% chance above ${m.brixSplit} °Bx`;
  $('#width-val').textContent = width.toFixed(1);
  $('#size-class').textContent = `${m.sizeClasses.labels[sc]} size (by width)`;
  // Top-bottom (stem-to-calyx) length, if the model has a height head.
  $('#height-wrap').hidden = agg.height == null;
  if (agg.height != null) {
    $('#height-val').textContent = agg.height.toFixed(1);
    const hv = per.map(p => p.height);
    $('#height-sub').textContent = `Stem to calyx · views differ by up to ${(Math.max(...hv) - Math.min(...hv)).toFixed(1)} mm`;
  }
  $('#size-sub').textContent = `${m.sizeClasses.labels[sc]} is ${m.sizeClasses.cuts.map((c, i) => i === 0 ? `< ${c} mm` : `${m.sizeClasses.cuts[i - 1]}–${c} mm`).concat(`> ${m.sizeClasses.cuts.at(-1)} mm`)[sc]}`;
  bar('#brix-bar', agg.brix3, m.brixClasses.labels);
  bar('#size-bar', agg.size3, m.sizeClasses.labels);
  $('#spread').textContent = `Across the six views, Brix estimates differ by up to ${spread(0, T.brix).toFixed(1)} °Bx and width by ${spread(1, T.width).toFixed(1)} mm.`;
  const warn = state.shots.filter(s => !s.ok).length;
  $('#warn').textContent = warn ? `${warn} view${warn > 1 ? 's' : ''} didn't match the capture setup exactly, so treat this estimate with extra caution.` : '';
  $('#result').hidden = false;
  $('#result').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function bar(sel, probs, labels) {
  $(sel).innerHTML = probs.map((p, i) => `<div class="seg" style="flex:${Math.max(p, 0.02)}"><span>${labels[i]} ${Math.round(p * 100)}%</span></div>`).join('');
}

$('#estimate').onclick = estimate;
$('#clear').onclick = () => { state.shots = Array(6).fill(null); hideResult(); renderSlots(); };
loadRegistry().then(renderSlots).catch(err => setStatus('Could not load model list: ' + err.message, true));
