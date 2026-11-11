"""Fit a linear top-bottom (height, mm) head on the frozen backbone features of a fine-tuned checkpoint.

The original fine-tune had no height output. This extracts the 512-d pooled features for every crop
(4-way TTA averaged), averages them per berry, and fits ridge regression to the measured Top-Bottom mm.
Output: an .npz with weight [D] and bias, consumed by export_onnx.py --height-head.

Usage: python scripts/fit_height_head.py --data ../blueberry-cv --ckpt model.pt --arch vgg16_bn --lam 31.6 --out height_head.npz
"""
import argparse, json, numpy as np, pandas as pd, torch, torch.nn as nn, torchvision as tv
from torchvision.transforms import v2 as T
from PIL import Image
ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--ckpt', required=True); ap.add_argument('--arch', default='vgg16_bn')
ap.add_argument('--size', type=int, default=160); ap.add_argument('--lam', type=float, default=31.6); ap.add_argument('--out', required=True)
a = ap.parse_args()
m = tv.models.get_model(a.arch, weights=None)
if a.arch.startswith('resnet'): m.fc = nn.Identity()
elif a.arch.startswith('densenet'): m.classifier = nn.Identity()
elif a.arch.startswith('vgg'): m.classifier = nn.Identity(); m.avgpool = nn.AdaptiveAvgPool2d(1)
sd = torch.load(a.ckpt, map_location='cpu'); m.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith('body.')}); m.eval()
tf = T.Compose([T.ToImage(), T.Resize(a.size), T.ToDtype(torch.float32, scale=True), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
df = pd.read_csv(f'{a.data}/dataset.csv'); F = []
with torch.no_grad():
    for f in df.file:
        x = tf(Image.open(f'{a.data}/crops/{f}').convert('RGB')); xs = torch.stack([x, x.flip(-1), x.flip(-2), x.transpose(-1, -2)])
        F.append(m(xs).flatten(1).mean(0).numpy())
X = pd.DataFrame(np.array(F)).groupby(df.berry.values).mean().values
y = df.groupby('berry').height_mm.first().values
mu, ym = X.mean(0), y.mean(); Xc = X - mu
w = np.linalg.solve(Xc.T @ Xc + a.lam * np.eye(X.shape[1]), Xc.T @ (y - ym)); b = ym - mu @ w
np.savez(a.out, weight=w.astype(np.float32), bias=np.float32(b))
print('train MAE', np.abs(X @ w + b - y).mean().round(3), 'on', len(y), 'berries')
