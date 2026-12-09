# k-fold CV experiment: small CNN (same architecture/loss/optimiser/selection as kfold_80_20_329/code/train_scratch.py)
# Trains all k folds for one (k, seed) on the 263 development berries; saves out-of-fold and test predictions per fold.
# Speed changes vs. the original (CPU only): bf16 autocast + channels_last, crops pre-resized to 160 px and augmented
# on the batch (rotation/translation/flips via affine grid, brightness/contrast/saturation jitter, p=0.2 blur).
import argparse, json, os, time, random, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
ap = argparse.ArgumentParser()
ap.add_argument('--k', type=int, required=True); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--size', type=int, default=160)
ap.add_argument('--data', default='/home/user/kcv/data'); ap.add_argument('--out', default='/home/user/kcv/runs')
ap.add_argument('--folds', default='')  # optional: path to a json {fold_id: [berries]} to use instead of generated folds
ap.add_argument('--split', default='/mnt/project-files/blueberry-cv/manuscript/kfold_80_20_329/kfold_329.json')
ap.add_argument('--eval_every', type=int, default=2); ap.add_argument('--only_fold', type=int, default=-1)
a = ap.parse_args(); torch.set_num_threads(int(os.environ.get("NT","4")))
TG = ['brix', 'weight', 'height', 'sideA', 'sideB']; WMASK = {18, 19, 28, 29}; W = torch.tensor([2., 1, 1, 1, 1])
lab = pd.read_csv(f'{a.data}/labels_all.csv').set_index('berry')
sp = json.load(open(a.split)); test = sorted(sp['test']); dev = sorted(b for f in sp['folds'].values() for b in f)
assert len(dev) == 263 and len(test) == 66

def make_folds(k, seed):
    # Brix-stratified: sort dev berries by Brix, cut into blocks of k, randomly assign one berry per fold in each block
    if k == 1: raise SystemExit('k=1 has no held-out fold')
    rng = np.random.default_rng(10_000 + 97 * seed + k)
    order = sorted(dev, key=lambda b: (lab.loc[b, 'brix'], rng.random()))
    folds = {i: [] for i in range(k)}
    for i in range(0, len(order), k):
        blk = order[i:i + k]; ids = rng.permutation(k)[:len(blk)]
        for b, f in zip(blk, ids): folds[int(f)].append(b)
    return {i: sorted(v) for i, v in folds.items()}

folds = {int(i): v for i, v in json.load(open(a.folds)).items()} if a.folds else make_folds(a.k, a.seed)
tag = f'k{a.k}_s{a.seed}' + ('_orig' if a.folds else ''); od = f'{a.out}/{tag}'; os.makedirs(od, exist_ok=True)
json.dump({str(i): v for i, v in folds.items()}, open(f'{od}/folds.json', 'w'))

# preload crops resized to the training size (uint8), grouped by berry
files = sorted(f for f in os.listdir(f'{a.data}/crops') if f.endswith('.jpg'))
IM, BER = [], []
for f in files:
    b = int(f[1:4])
    if b not in lab.index: continue
    im = Image.open(f'{a.data}/crops/{f}').convert('RGB').resize((a.size, a.size), Image.BILINEAR)
    IM.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)); BER.append(b)
IM = torch.stack(IM); BER = np.array(BER)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def augment(x):  # x float [0,1], B x 3 x H x W
    B = x.shape[0]
    th = (torch.rand(B) * 2 - 1) * np.pi; sx = torch.where(torch.rand(B) < .5, -1., 1.); sy = torch.where(torch.rand(B) < .5, -1., 1.)
    tx = (torch.rand(B) * 2 - 1) * 0.12 * 2; ty = (torch.rand(B) * 2 - 1) * 0.12 * 2  # normalised coords span 2
    c, s = torch.cos(th), torch.sin(th)
    A = torch.stack([torch.stack([c * sx, -s * sy, tx], 1), torch.stack([s * sx, c * sy, ty], 1)], 1)
    g = F.affine_grid(A, x.shape, align_corners=False); fill = 200 / 255
    x = F.grid_sample(x - fill, g, mode='bilinear', padding_mode='zeros', align_corners=False) + fill
    br = 1 + (torch.rand(B, 1, 1, 1) * 2 - 1) * .15; x = x * br
    ct = 1 + (torch.rand(B, 1, 1, 1) * 2 - 1) * .10; m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * ct + m
    gray = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:]); sa = 1 + (torch.rand(B, 1, 1, 1) * 2 - 1) * .05
    x = (x - gray) * sa + gray
    blur = torch.rand(B) < .2
    if blur.any():
        sig = 0.1 + 0.9 * torch.rand(int(blur.sum())); r = torch.tensor([-1., 0, 1])
        k1 = torch.exp(-(r[None] ** 2) / (2 * sig[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
        k2 = (k1[:, :, None] * k1[:, None, :])  # n x 3 x 3
        xb = x[blur]; n = xb.shape[0]
        xb = F.conv2d(F.pad(xb.reshape(1, n * 3, *xb.shape[2:]), (1, 1, 1, 1), mode='reflect'),
                      k2.repeat_interleave(3, 0)[:, None], groups=n * 3).reshape(n, 3, *xb.shape[2:])
        x = x.clone(); x[blur] = xb
    return x.clamp(0, 1)

class SmallCNN(nn.Module):
    def __init__(s):
        super().__init__(); L = []; c = 3
        for k in [32, 64, 128, 128, 256]:
            L += [nn.Conv2d(c, k, 3, padding=1), nn.BatchNorm2d(k), nn.ReLU(True), nn.Conv2d(k, k, 3, padding=1), nn.BatchNorm2d(k), nn.ReLU(True), nn.MaxPool2d(2)]; c = k
        s.f = nn.Sequential(*L, nn.AdaptiveAvgPool2d(1)); s.drop = nn.Dropout(0.3); s.reg = nn.Linear(256, len(TG))
    def forward(s, x): return s.reg(s.drop(torch.flatten(s.f(x), 1)))

def metrics(g, t):
    out = {}
    for k in TG + ['width']:
        pp, tt = g[k].values, t[k].values.astype(float); ok = ~np.isnan(tt); pp, tt = pp[ok], tt[ok]
        out[k] = dict(r2=float(1 - ((pp - tt) ** 2).sum() / ((tt - tt.mean()) ** 2).sum()), mae=float(np.abs(pp - tt).mean()), n=int(ok.sum()))
    return out

def truth(berries):
    t = lab.loc[berries, TG].copy(); t['width'] = (t.sideA + t.sideB) / 2; t.loc[t.index.isin(WMASK), 'weight'] = np.nan; return t

def run_fold(fi):
    fd = f'{od}/fold{fi}'; os.makedirs(fd, exist_ok=True)
    if os.path.exists(f'{fd}/final.json'): return
    seed = 1000 * a.seed + 10 * a.k + fi; torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    val = folds[fi]; tr = sorted(b for j, v in folds.items() if j != fi for b in v)
    mu = lab.loc[tr, TG].mean().values; sd = lab.loc[tr, TG].std().values
    Y = (lab.loc[BER, TG].values - mu) / sd; M = (~np.isnan(Y)).astype(np.float32); M[np.isin(BER, list(WMASK)), 1] = 0
    Y = torch.tensor(np.nan_to_num(Y), dtype=torch.float32); M = torch.tensor(M)
    tri = np.where(np.isin(BER, tr))[0]
    net = SmallCNN().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    spe = int(np.ceil(len(tri) / 32))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.epochs * spe)
    @torch.no_grad()
    def predict(berries):
        net.eval(); idx = np.where(np.isin(BER, berries))[0]; P = []
        for i in range(0, len(idx), 64):
            x = ((IM[idx[i:i + 64]].float() / 255 - MEAN) / STD).contiguous(memory_format=torch.channels_last)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                P.append(torch.stack([net(z).float() for z in [x, x.flip(-1), x.flip(-2), x.transpose(-1, -2)]]).mean(0).numpy())
        P = np.concatenate(P) * sd + mu; o = pd.DataFrame(P, columns=TG); o['berry'] = BER[idx]
        g = o.groupby('berry').mean(); g['width'] = (g.sideA + g.sideB) / 2; return g
    CK = f'{fd}/ckpt.pt'; best = 1e9; ep0 = 0
    if os.path.exists(CK):
        c = torch.load(CK, weights_only=False); net.load_state_dict(c['net']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
        best = c['best']; ep0 = c['ep']; torch.set_rng_state(c['rng']); np.random.set_state(c['nprng']); random.setstate(c['pyrng'])
    log = open(f'{fd}/log.jsonl', 'a' if ep0 else 'w')
    for ep in range(ep0, a.epochs):
        net.train(); t0 = time.time(); perm = np.random.permutation(tri); tl = 0
        for i in range(0, len(perm), 32):
            bi = perm[i:i + 32]
            x = ((augment(IM[bi].float() / 255) - MEAN) / STD).contiguous(memory_format=torch.channels_last)
            with torch.autocast('cpu', dtype=torch.bfloat16): p = net(x).float()
            m = M[bi]; l = (F.smooth_l1_loss(p, Y[bi], reduction='none') * m * W).sum() / (m * W).sum()
            opt.zero_grad(); l.backward(); opt.step(); sched.step(); tl += l.item() * len(bi)
        rec = dict(epoch=ep + 1, loss=round(tl / len(perm), 4), sec=round(time.time() - t0, 1))
        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:
            v = metrics(predict(val), truth(val))
            sc = 2 * (1 - v['brix']['r2']) + (1 - v['weight']['r2']) + (1 - v['height']['r2']) + (1 - v['width']['r2'])
            rec.update(score=round(sc, 4), val_brix_r2=round(v['brix']['r2'], 3), val_brix_mae=round(v['brix']['mae'], 3))
            if sc < best: best = sc; torch.save(net.state_dict(), f'{fd}/best.pt'); rec['saved'] = 1
        log.write(json.dumps(rec) + '\n'); log.flush(); print(tag, fi, json.dumps(rec), flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), best=best, ep=ep + 1, rng=torch.get_rng_state(),
                        nprng=np.random.get_state(), pyrng=random.getstate()), CK + '.tmp'); os.replace(CK + '.tmp', CK)
    net.load_state_dict(torch.load(f'{fd}/best.pt'))
    gv = predict(val); gt = predict(test)
    gv.to_csv(f'{fd}/pred_val.csv'); gt.to_csv(f'{fd}/pred_test.csv')
    json.dump(dict(val=metrics(gv, truth(val)), test=metrics(gt, truth(test)), n_train=len(tr), n_val=len(val)), open(f'{fd}/final.json', 'w'), indent=1)
    os.remove(CK)

for fi in sorted(folds):
    if a.only_fold < 0 or fi == a.only_fold: run_fold(fi)
print('DONE', tag, flush=True)
