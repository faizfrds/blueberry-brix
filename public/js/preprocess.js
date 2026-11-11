// Locates the berry and colour card in a photo and cuts the fixed-scale crop the model was trained on.
// Port of blueberry-cv/segment.py + crop.py: detection runs on a 576px-wide copy, the crop is cut
// from the full-resolution image, centred on the berry, sized relative to the colour card.

const DET_W = 576;

function toCanvas(src, w, h) {
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const g = c.getContext('2d', { willReadFrequently: true });
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
  g.drawImage(src, 0, 0, w, h);
  return c;
}

// 3x3 cross (4-connected) morphology, matching scipy.ndimage defaults.
function erode(m, W, H) {
  const o = new Uint8Array(W * H);
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
    const i = y * W + x;
    o[i] = m[i] & m[i - 1] & m[i + 1] & m[i - W] & m[i + W];
  }
  return o;
}
function dilate(m, W, H) {
  const o = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    o[i] = m[i] | (x > 0 && m[i - 1]) | (x < W - 1 && m[i + 1]) | (y > 0 && m[i - W]) | (y < H - 1 && m[i + W]);
  }
  return o;
}
function fillHoles(m, W, H) {
  const seen = new Uint8Array(W * H), st = [];
  const push = (i) => { if (!m[i] && !seen[i]) { seen[i] = 1; st.push(i); } };
  for (let x = 0; x < W; x++) { push(x); push((H - 1) * W + x); }
  for (let y = 0; y < H; y++) { push(y * W); push(y * W + W - 1); }
  while (st.length) {
    const i = st.pop(), x = i % W;
    if (x > 0) push(i - 1); if (x < W - 1) push(i + 1);
    if (i >= W) push(i - W); if (i < W * (H - 1)) push(i + W);
  }
  const o = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) o[i] = m[i] || !seen[i] ? 1 : 0;
  return o;
}
function components(m, W, H) {
  const lab = new Int32Array(W * H), comps = [];
  let n = 0;
  for (let s = 0; s < W * H; s++) {
    if (!m[s] || lab[s]) continue;
    n++; const st = [s]; lab[s] = n;
    let a = 0, x0 = W, x1 = 0, y0 = H, y1 = 0;
    while (st.length) {
      const i = st.pop(), x = i % W, y = (i / W) | 0;
      a++; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      const nb = [x > 0 ? i - 1 : -1, x < W - 1 ? i + 1 : -1, y > 0 ? i - W : -1, y < H - 1 ? i + W : -1];
      for (const j of nb) if (j >= 0 && m[j] && !lab[j]) { lab[j] = n; st.push(j); }
    }
    if (a < 40) continue;
    const h = y1 - y0 + 1, w = x1 - x0 + 1;
    comps.push({ a, x0, x1: x1 + 1, y0, y1: y1 + 1, h, w, fill: a / (h * w) });
  }
  return comps;
}

/** Find berry and card boxes (in full-resolution pixels). Returns {berry, card, scale} with nulls if not found. */
export function locate(img) {
  const FW = img.width, FH = img.height;
  const W = DET_W, H = Math.round(FH * DET_W / FW), s = FW / W;
  const px = toCanvas(img, W, H).getContext('2d').getImageData(0, 0, W, H).data;
  const S = new Float32Array(W * H), V = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const r = px[4 * i], g = px[4 * i + 1], b = px[4 * i + 2];
    const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
    V[i] = mx / 255; S[i] = mx ? (mx - mn) / mx : 0;
  }
  const band = Array.from(V.subarray(Math.floor(H * 0.2) * W, Math.floor(H * 0.6) * W)).sort((a, b) => a - b);
  const bg = band[band.length >> 1];
  let m = new Uint8Array(W * H);
  const ya = Math.floor(H * 0.12), yb = Math.floor(H * 0.62);
  for (let y = ya; y < yb; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x; m[i] = (V[i] < bg - 0.25 || S[i] > 0.3) ? 1 : 0;
  }
  m = dilate(erode(m, W, H), W, H);                       // opening
  m = erode(erode(dilate(dilate(m, W, H), W, H), W, H), W, H); // closing x2
  m = fillHoles(m, W, H);
  const comps = components(m, W, H);
  const cards = comps.filter(c => c.h > c.w * 1.1 && c.fill > 0.75 && c.a > 300);
  const card = cards.length ? cards.reduce((p, c) => (c.a > p.a ? c : p)) : null;
  let berry = null;
  if (card) {
    const cy = (card.y0 + card.y1) / 2;
    const cands = comps.filter(c => c.x1 <= card.x0 + 2 && c.h / c.w > 0.6 && c.h / c.w < 1.6 && c.fill > 0.5 && c.a > 150 &&
      Math.abs((c.y0 + c.y1) / 2 - cy) < card.h);
    if (cands.length) berry = cands.reduce((p, c) => (card.x0 - c.x1 < card.x0 - p.x1 ? c : p));
  }
  const up = (b) => b && { x0: b.x0 * s, x1: b.x1 * s, y0: b.y0 * s, y1: b.y1 * s, h: b.h * s, w: b.w * s };
  return { berry: up(berry), card: up(card), width: FW, height: FH };
}

/**
 * Cut the model crop. Side length follows the colour card (so camera distance does not change the
 * apparent berry size); falls back to a fixed fraction of image width, and to the guide position
 * (64% across, 48% down, where berries sat in the training photos) if no berry is found.
 */
export function cropFor(img, det, cfg) {
  const { cardHeightRatio, imageWidthRatio } = cfg.crop;
  let side = img.width * imageWidthRatio, scaleSource = 'frame';
  if (det.card) {
    const r = det.card.h / img.width;
    if (r > 0.08 && r < 0.3) { side = det.card.h * cardHeightRatio; scaleSource = 'card'; }
  }
  let cx = img.width * 0.644, cy = img.height * 0.483, centreSource = 'guide';
  if (det.berry) { cx = (det.berry.x0 + det.berry.x1) / 2; cy = (det.berry.y0 + det.berry.y1) / 2; centreSource = 'detected'; }
  const box = { x: Math.round(cx - side / 2), y: Math.round(cy - side / 2), side: Math.round(side) };
  const mid = cfg.intermediateSize || 256;
  const c = document.createElement('canvas');
  c.width = mid; c.height = mid;
  const g = c.getContext('2d');
  g.fillStyle = '#c8c8c8'; g.fillRect(0, 0, mid, mid);
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high';
  g.drawImage(img, box.x, box.y, box.side, box.side, 0, 0, mid, mid);
  return { canvas: c, box, scaleSource, centreSource };
}

/** Crop canvas -> Float32 CHW tensors for each TTA view, ImageNet-normalised. */
export function toTensors(crop, cfg) {
  const S = cfg.inputSize;
  const px = toCanvas(crop, S, S).getContext('2d').getImageData(0, 0, S, S).data;
  const { mean, std } = cfg.normalize;
  const views = cfg.tta && cfg.tta.length ? cfg.tta : ['identity'];
  const out = new Float32Array(views.length * 3 * S * S);
  views.forEach((v, k) => {
    const base = k * 3 * S * S;
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      let sx = x, sy = y;
      if (v === 'flipX') sx = S - 1 - x;
      else if (v === 'flipY') sy = S - 1 - y;
      else if (v === 'transpose') { sx = y; sy = x; }
      const p = 4 * (sy * S + sx);
      for (let ch = 0; ch < 3; ch++) out[base + ch * S * S + y * S + x] = (px[p + ch] / 255 - mean[ch]) / std[ch];
    }
  });
  return { data: out, n: views.length, size: S };
}
