"""Export a fine-tuned checkpoint from blueberry-cv/pretrained/finetune.py to ONNX.

Usage: python scripts/export_onnx.py --ckpt vgg16_bn_fixed_split.pt --arch vgg16_bn --size 160 --out public/models/vgg16_bn.onnx

The ONNX graph takes a [N,3,S,S] float32 tensor (ImageNet-normalised RGB) and returns
brix3 (logits), size3 (logits), reg (z-scored [brix, width_mm]) and brix2 (logits), plus
height (top-bottom mm) when --height-head is given.
"""
import argparse, torch, torch.nn as nn, torchvision as tv

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True); ap.add_argument('--arch', default='vgg16_bn')
ap.add_argument('--size', type=int, default=160); ap.add_argument('--out', required=True)
ap.add_argument('--height-head', default='', help='npz from fit_height_head.py; adds a "height" output in mm')
a = ap.parse_args()

def build(arch):
    m = tv.models.get_model(arch, weights=None)
    if arch.startswith('resnet'): nf = m.fc.in_features; m.fc = nn.Identity()
    elif arch.startswith('densenet'): nf = m.classifier.in_features; m.classifier = nn.Identity()
    elif arch.startswith('vgg'): nf = 512; m.classifier = nn.Identity(); m.avgpool = nn.AdaptiveAvgPool2d(1)
    return m, nf

class Net(nn.Module):  # same layout as finetune.py
    def __init__(s):
        super().__init__(); s.body, nf = build(a.arch); s.drop = nn.Dropout(0.3)
        s.cb = nn.Linear(nf, 3); s.cs = nn.Linear(nf, 3); s.reg = nn.Linear(nf, 2); s.c2 = nn.Linear(nf, 2)
        s.height = nn.Linear(nf, 1) if a.height_head else None
    def forward(s, x):
        f = torch.flatten(s.body(x), 1); out = (s.cb(f), s.cs(f), s.reg(f), s.c2(f))
        return out + (s.height(f),) if s.height is not None else out

net = Net(); net.load_state_dict(torch.load(a.ckpt, map_location='cpu'), strict=not a.height_head)
if a.height_head:
    import numpy as np
    h = np.load(a.height_head)
    with torch.no_grad(): net.height.weight.copy_(torch.from_numpy(h['weight'])[None]); net.height.bias.fill_(float(h['bias']))
net.eval()
names = ['brix3', 'size3', 'reg', 'brix2'] + (['height'] if a.height_head else [])
x = torch.randn(4, 3, a.size, a.size)
torch.onnx.export(net, x, a.out, input_names=['input'], output_names=names,
                  dynamic_axes={k: {0: 'n'} for k in ['input'] + names},
                  opset_version=17, dynamo=False)
import onnxruntime as ort, numpy as np
o = ort.InferenceSession(a.out).run(None, {'input': x.numpy()})
with torch.no_grad(): t = net(x)
print('max abs diff', max(float(np.abs(p - q.numpy()).max()) for p, q in zip(o, t)))
