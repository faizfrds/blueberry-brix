"""Parameter count, size on disk and inference time for every model evaluated on the 329-berry folds.

Usage: python bench_models.py <crops_dir> <features_img.csv> <labels_all.csv> <kfold_329.json> <models_dir> <out_dir>

Timing protocol
- CPU, batch = 1, one 256x256 card-scaled crop resized to 160x160 (the models' input), fp32, torch.no_grad, eval mode.
- 20 warm-up calls, then the median (and IQR) of 200 timed calls per setting; feature baselines 100 calls.
- Settings: 1 CPU thread and 4 CPU threads (torch.set_num_threads).
- 'forward' = network forward pass only (plus the ridge for the frozen-VGG model).
- 'end-to-end' = JPEG decode + resize + normalise + forward (+ ridge), i.e. one photo in, five traits out.
- 'per berry' = the evaluation protocol: 6 photos x 4 test-time views = 24 forward passes, run as one batch of 24,
  plus decoding/preprocessing of the 6 photos (4 threads).
- Colour/size baselines: end-to-end = handcrafted feature extraction for one photo (features.py) + ridge/RF predict
  for the five traits. Per berry = 6 photos' features, median, predict.
"""
import sys, os, io, json, time, statistics, platform, tempfile, pickle
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision as tv
from torchvision.transforms import v2 as T
from PIL import Image
from scipy import ndimage as ndi
from skimage import color, measure
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

CROPS, FEATS, LABELS, SPLIT, MODELS, OUT = sys.argv[1:7]
os.makedirs(OUT, exist_ok=True)
TG = ['brix', 'weight', 'height', 'sideA', 'sideB']
WARM, N = 20, 200
torch.manual_seed(0)

files = sorted(f for f in os.listdir(CROPS) if f.endswith('.jpg'))
img_path = os.path.join(CROPS, files[0])
img_bytes = open(img_path, 'rb').read()
berry_files = [f for f in files if f.startswith(files[0][:4])][:6]
berry_bytes = [open(os.path.join(CROPS, f), 'rb').read() for f in berry_files]
tf = T.Compose([T.ToImage(), T.Resize(160), T.ToDtype(torch.float32, scale=True),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
def prep(b): return tf(Image.open(io.BytesIO(b)).convert('RGB'))

class SmallCNN(nn.Module):
    def __init__(s):
        super().__init__(); L = []; c = 3
        for k in [32, 64, 128, 128, 256]:
            L += [nn.Conv2d(c, k, 3, padding=1), nn.BatchNorm2d(k), nn.ReLU(True), nn.Conv2d(k, k, 3, padding=1), nn.BatchNorm2d(k), nn.ReLU(True), nn.MaxPool2d(2)]; c = k
        s.f = nn.Sequential(*L, nn.AdaptiveAvgPool2d(1))
    def forward(s, x): return s.f(x)
def build(arch):
    if arch == 'smallcnn': return SmallCNN(), 256
    m = tv.models.get_model(arch, weights=None, **({'aux_logits': False, 'init_weights': False} if arch == 'googlenet' else {}))
    if arch.startswith('resnet'): nf = m.fc.in_features; m.fc = nn.Identity()
    elif arch.startswith('vgg'): nf = 512; m.classifier = nn.Identity(); m.avgpool = nn.AdaptiveAvgPool2d(1)
    elif arch == 'googlenet': nf = m.fc.in_features; m.fc = nn.Identity()
    elif arch == 'alexnet': nf = 256; m.classifier = nn.Identity(); m.avgpool = nn.AdaptiveAvgPool2d(1)
    elif arch.startswith('efficientnet'): nf = m.classifier[-1].in_features; m.classifier[-1] = nn.Identity()
    return m, nf
class Net(nn.Module):
    def __init__(s, arch):
        super().__init__(); s.body, nf = build(arch); s.drop = nn.Dropout(0.3); s.reg = nn.Linear(nf, len(TG))
    def forward(s, x): return s.reg(s.drop(torch.flatten(s.body(x), 1)))

def timeit(fn, n=N, warm=WARM):
    for _ in range(warm): fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); ts.append((time.perf_counter() - t0) * 1e3)
    q = np.percentile(ts, [25, 50, 75]); return q[1], q[0], q[2]

def file_mb(obj_saver):
    with tempfile.NamedTemporaryFile(delete=False) as f: p = f.name
    obj_saver(p); s = os.path.getsize(p) / 1e6; os.remove(p); return s

rows = []
def bench_torch(name, net, ckpt, ridge=None, note=''):
    net.eval(); nparam = sum(p.numel() for p in net.parameters())
    if ckpt and os.path.exists(ckpt):
        sd = torch.load(ckpt, map_location='cpu'); net.load_state_dict(sd); size = os.path.getsize(ckpt) / 1e6; src = 'checkpoint (fold 1 best.pt)'
    else:
        size = file_mb(lambda p: torch.save(net.state_dict(), p)); src = 'state_dict saved from architecture (checkpoint not kept)'
    extra_params = 0
    if ridge is not None:
        extra_params = ridge.coef_.size + ridge.intercept_.size + 2 * 512   # ridge + scaler mean/scale
        size += file_mb(lambda p: pickle.dump(ridge, open(p, 'wb')))
    r = dict(model=name, params=nparam + extra_params, params_M=round((nparam + extra_params) / 1e6, 3), size_MB=round(size, 1), size_source=src, input='160x160 RGB', note=note)
    x1 = prep(img_bytes)[None]
    def fwd(x):
        with torch.no_grad():
            y = net(x)
            if ridge is not None: y = ridge.predict(y.numpy())
        return y
    for th in (1, 4):
        torch.set_num_threads(th)
        m, lo, hi = timeit(lambda: fwd(x1)); r[f'cpu{th}_forward_ms'] = round(m, 2); r[f'cpu{th}_forward_iqr'] = f'{lo:.2f}-{hi:.2f}'
        m, lo, hi = timeit(lambda: fwd(prep(img_bytes)[None])); r[f'cpu{th}_e2e_ms'] = round(m, 2); r[f'cpu{th}_e2e_iqr'] = f'{lo:.2f}-{hi:.2f}'
    torch.set_num_threads(4)
    def berry():
        x = torch.stack([prep(b) for b in berry_bytes]); xs = torch.cat([x, x.flip(-1), x.flip(-2), x.transpose(-1, -2)])
        return fwd(xs)
    m, lo, hi = timeit(berry, n=50, warm=5); r['cpu4_per_berry_ms'] = round(m, 1)
    rows.append(r); print(r, flush=True)

# --- deep models
bench_torch('Small CNN (from scratch)', Net('smallcnn'), f'{MODELS}/scnn_fold1/best.pt')
bench_torch('VGG16-BN (fine-tuned)', Net('vgg16_bn'), f'{MODELS}/vgg_fold1/best.pt')
for arch, nm in [('alexnet', 'AlexNet'), ('efficientnet_b0', 'EfficientNet-B0'), ('googlenet', 'GoogLeNet'), ('resnet18', 'ResNet-18')]:
    bench_torch(f'{nm} (fine-tuned)', Net(arch), None)

# --- frozen VGG16-BN features + ridge (ridge fitted on 512-d random features only for size/timing: shape is what matters)
vgg = tv.models.vgg16_bn(weights=None); body = nn.Sequential(vgg.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())
rng = np.random.default_rng(0); rid = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(rng.normal(size=(263, 512)), rng.normal(size=(263, 5)))
class RidgeWrap:  # sklearn pipeline, exposes coef_ for counting
    def __init__(s, p): s.p = p; s.coef_ = p[-1].coef_; s.intercept_ = p[-1].intercept_
    def predict(s, X): return s.p.predict(X)
bench_torch('Frozen VGG16-BN features + ridge', body, None, ridge=RidgeWrap(rid),
            note='ImageNet VGG16-BN conv layers (frozen) -> 512-d GAP features -> ridge (5 traits)')

# --- colour/size feature baselines
def features(b):
    rgb = np.asarray(Image.open(io.BytesIO(b)).convert('RGB')).astype(float) / 255
    hsv = color.rgb2hsv(rgb); lab = color.rgb2lab(rgb); S, V = hsv[..., 1], hsv[..., 2]
    border = np.concatenate([V[:15].ravel(), V[-15:].ravel(), V[:, :15].ravel(), V[:, -15:].ravel()]); bg = np.median(border)
    m = (V < bg - 0.12) | (S > 0.18); m = ndi.binary_opening(m, iterations=2); m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3))
    L, n = ndi.label(m); props = measure.regionprops(L); c = np.array([128, 128])
    best = max(props, key=lambda p: p.area / (1 + np.linalg.norm(np.array(p.centroid) - c) / 20))
    mk = L == best.label; px = rgb[mk]; h = hsv[..., 0][mk]; s = S[mk]; v = V[mk]; lb = lab[mk]
    r = [best.area, best.equivalent_diameter_area, best.axis_major_length, best.axis_minor_length, best.perimeter, best.eccentricity, best.solidity]
    for i in range(3): r += [px[:, i].mean(), px[:, i].std(), *np.percentile(px[:, i], [10, 50, 90])]
    for i in range(3): r += [lb[:, i].mean(), lb[:, i].std(), *np.percentile(lb[:, i], [10, 90])]
    sat = s > 0.15
    r += [np.sin(2 * np.pi * h).mean(), np.cos(2 * np.pi * h).mean(), s.mean(), v.mean(), ((h > 0.15) & (h < 0.45) & sat).mean(),
          (((h < 0.08) | (h > 0.85)) & sat).mean(), ((h > 0.5) & (h < 0.85) & sat).mean(), (v < 0.3).mean()]
    return np.array(r)
f = pd.read_csv(FEATS); F = [c for c in f.columns if c not in ('file', 'berry')]; X = f.groupby('berry')[F].median()
lab = pd.read_csv(LABELS).set_index('berry'); sp = json.load(open(SPLIT)); test = set(sp['test'])
dev = [b for b in X.index if b not in test and b in lab.index]
assert len(features(img_bytes)) == len(F)
models = {}
for kind in ['ridge', 'rf']:
    ms = []
    for t in TG:
        tr = [b for b in dev if not np.isnan(lab.loc[b, t])]; Xtr, ytr = X.loc[tr].values, lab.loc[tr, t].values
        if kind == 'ridge': m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25), cv=KFold(5, shuffle=True, random_state=0))).fit(Xtr, ytr)
        else:
            m = GridSearchCV(RandomForestRegressor(n_estimators=500, random_state=0, n_jobs=4), {'max_features': [0.2, 0.4, 0.7, 1.0], 'min_samples_leaf': [1, 3, 5, 10]},
                             cv=KFold(5, shuffle=True, random_state=0), scoring='neg_mean_absolute_error').fit(Xtr, ytr).best_estimator_
            m.set_params(n_jobs=1)
        ms.append(m)
    models[kind] = ms
for kind, nm in [('ridge', 'Colour/size features + ridge'), ('rf', 'Colour/size features + random forest')]:
    ms = models[kind]
    if kind == 'ridge': npar = sum(m[-1].coef_.size + 1 + 2 * len(F) for m in ms); pdesc = f'{npar} (5 ridge models x {len(F)} coefs + intercept + scaler)'
    else: npar = sum(sum(e.tree_.node_count for e in m.estimators_) for m in ms); pdesc = f'{npar} tree nodes (5 RFs x 500 trees)'
    size = file_mb(lambda p: pickle.dump(ms, open(p, 'wb')))
    r = dict(model=nm, params=npar, params_M=round(npar / 1e6, 4), size_MB=round(size, 3) if size < 1 else round(size, 1), size_source=f'pickled sklearn models fitted on 263 dev berries; {pdesc}',
             input=f'{len(F)} handcrafted features (256x256 crop)', note='no neural network; RF params = tree nodes')
    x = X.loc[[dev[0]]].values
    m_, lo, hi = timeit(lambda: [mm.predict(x) for mm in ms], n=100); r['cpu1_forward_ms'] = r['cpu4_forward_ms'] = round(m_, 2); r['cpu1_forward_iqr'] = r['cpu4_forward_iqr'] = f'{lo:.2f}-{hi:.2f}'
    m_, lo, hi = timeit(lambda: [mm.predict(features(img_bytes)[None]) for mm in ms], n=100); r['cpu1_e2e_ms'] = r['cpu4_e2e_ms'] = round(m_, 2); r['cpu1_e2e_iqr'] = r['cpu4_e2e_iqr'] = f'{lo:.2f}-{hi:.2f}'
    m_, lo, hi = timeit(lambda: [mm.predict(np.median([features(b) for b in berry_bytes], 0)[None]) for mm in ms], n=30, warm=3); r['cpu4_per_berry_ms'] = round(m_, 1)
    rows.append(r); print(r, flush=True)

df = pd.DataFrame(rows); df.to_csv(f'{OUT}/model_cost.csv', index=False)
cpu = [l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')]
hw = dict(cpu=cpu[0] if cpu else platform.processor(), logical_cpus=os.cpu_count(), gpu=('cuda' if torch.cuda.is_available() else 'none available'),
          torch=torch.__version__, torchvision=tv.__version__, python=platform.python_version(), os=platform.platform())
json.dump(hw, open(f'{OUT}/hardware.json', 'w'), indent=1); print(hw)
