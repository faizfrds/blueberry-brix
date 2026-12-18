"""Per-berry prediction time of one fold model vs the complete five-fold ensemble (revision 2026-12-18).

The test-set metrics in the paper come from the five-fold ensemble (mean of the five fold models), so the
cost that matches them is the ensemble's. This script times both, on the same machine, in one session.

Protocol (identical for every network):
- one fruit = 6 card-scaled 256 px JPEG crops; decode + resize to 160 px + ImageNet normalisation
- 4 test-time views per photo (original, horizontal flip, vertical flip, transpose) -> one batch of 24
- single model: one forward pass of the batch; ensemble: the same batch through each of the 5 fold models,
  then the mean of the 5 fruit-level predictions. Preprocessing is done once and shared.
- CPU only, fp32, eager PyTorch, torch.no_grad, eval mode; torch.set_num_threads(1) and (4)
- 5 warm-up calls, then median and IQR of N timed calls (N = 30 at 4 threads, 10 at 1 thread)
Small CNN and VGG16-BN load their five real fold checkpoints; the other networks were not kept, so
five randomly initialised copies are timed (the cost of a forward pass does not depend on the weights).

Usage: python bench_ensemble.py <crops_dir> <models_dir> <out_csv> [arch,arch,...]
(rows are appended to out_csv as each network finishes, so the run can be split)
"""
import sys, os, io, time, json, platform
import numpy as np, pandas as pd, torch, torch.nn as nn, torchvision as tv
from torchvision.transforms import v2 as T
from PIL import Image

CROPS, MODELS, OUT = sys.argv[1:4]
ONLY = sys.argv[4].split(',') if len(sys.argv) > 4 else None
TG = ['brix', 'weight', 'height', 'sideA', 'sideB']
torch.manual_seed(0)
files = sorted(f for f in os.listdir(CROPS) if f.endswith('.jpg'))[:6]
berry_bytes = [open(os.path.join(CROPS, f), 'rb').read() for f in files]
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


def timeit(fn, n, warm=5):
    for _ in range(warm): fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    q = np.percentile(ts, [25, 50, 75]); return q[1], q[0], q[2]


def load(arch, ckdir):
    nets = []
    for k in range(1, 6):
        n = Net(arch).eval(); p = f'{MODELS}/{ckdir}_fold{k}/best.pt' if ckdir else None
        if p and os.path.exists(p): n.load_state_dict(torch.load(p, map_location='cpu'))
        nets.append(n)
    return nets


rows = []
for arch, name, ckdir in [('smallcnn', 'Small CNN', 'scnn'), ('alexnet', 'AlexNet', None), ('efficientnet_b0', 'EfficientNet-B0', None),
                          ('googlenet', 'GoogLeNet', None), ('resnet18', 'ResNet-18', None), ('vgg16_bn', 'VGG16-BN', 'vgg')]:
    if ONLY and arch not in ONLY: continue
    nets = load(arch, ckdir)
    def berry(models):
        x = torch.stack([prep(b) for b in berry_bytes]); xs = torch.cat([x, x.flip(-1), x.flip(-2), x.transpose(-1, -2)])
        with torch.no_grad():
            return torch.stack([m(xs).view(4, 6, -1).mean((0, 1)) for m in models]).mean(0)
    r = dict(model=name, weights='5 fold checkpoints' if ckdir else 'random init (timing only)')
    for th, n in [(4, 30), (1, 10)]:
        torch.set_num_threads(th)
        for tag, ms in [('single', nets[:1]), ('ensemble5', nets)]:
            m, lo, hi = timeit(lambda: berry(ms), n)
            r[f'{tag}_cpu{th}_s'] = round(m, 3); r[f'{tag}_cpu{th}_iqr'] = f'{lo:.3f}-{hi:.3f}'
    rows.append(r); print(r, flush=True)
    pd.DataFrame([r]).to_csv(OUT, mode='a', header=not os.path.exists(OUT), index=False)
json.dump({'cpu': [l for l in open('/proc/cpuinfo') if l.startswith('model name')][0].split(':', 1)[1].strip(),
           'logical_cpus': os.cpu_count(), 'torch': torch.__version__, 'torchvision': tv.__version__, 'python': platform.python_version(),
           'os': platform.platform()}, open(OUT.replace('.csv', '_hardware.json'), 'w'), indent=1)
