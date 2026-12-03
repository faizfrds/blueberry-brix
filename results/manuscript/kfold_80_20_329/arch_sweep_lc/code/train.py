import argparse,json,time,os,numpy as np,pandas as pd,torch,torch.nn as nn,torchvision as tv
from torchvision.transforms import v2 as T
from PIL import Image
ap=argparse.ArgumentParser()
ap.add_argument('--arch',default='vgg16_bn'); ap.add_argument('--size',type=int,default=160)
ap.add_argument('--epochs',type=int,default=30); ap.add_argument('--lr',type=float,default=1e-3)
ap.add_argument('--blr',type=float,default=0.1); ap.add_argument('--wd',type=float,default=1e-4)
ap.add_argument('--bs',type=int,default=32); ap.add_argument('--seed',type=int,default=0)
ap.add_argument('--shift',type=float,default=0.12); ap.add_argument('--aug',type=int,default=1)
ap.add_argument('--out',default='runs/x'); ap.add_argument('--split',default='split.json')
ap.add_argument('--eval_every',type=int,default=2)
ap.add_argument('--drop',type=float,default=0.3); ap.add_argument('--wbrix',type=float,default=2.0); ap.add_argument('--width',type=float,default=1.0)
ap.add_argument('--frac',type=float,default=1.0); ap.add_argument('--fseed',type=int,default=0)
a=ap.parse_args(); torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(4)
os.makedirs(a.out,exist_ok=True); json.dump(vars(a),open(f'{a.out}/args.json','w'))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
TG=['brix','weight','height','sideA','sideB']
lab=pd.read_csv('labels_all.csv').set_index('berry'); sp=json.load(open(a.split))
files=sorted(f for f in os.listdir('crops') if f.endswith('.jpg'))
df=pd.DataFrame({'file':files,'berry':[int(f[1:4]) for f in files]}); df=df[df.berry.isin(lab.index)]
df=df.join(lab[TG],on='berry').reset_index(drop=True)
# berries whose weight looks swapped (18/19, 28/29): mask weight, keep everything else
WMASK={18,19,28,29}
if a.frac<1:  # learning curve: nested, Brix-stratified subsample of the training berries (blocks of 4 by Brix, fixed random rank in each block)
    tb=sorted(sp['train'],key=lambda b:(lab.loc[b,'brix'],b)); rr=np.random.default_rng(1000+a.fseed); keep=[]
    for i in range(0,len(tb),4):
        blk=tb[i:i+4]; rk=rr.permutation(4)[:len(blk)]; keep+=[b for b,r in zip(blk,rk) if r<round(4*a.frac)]
    sp['train']=sorted(keep); print('frac',a.frac,'train berries',len(keep),flush=True)
json.dump(sp,open(f'{a.out}/split_used.json','w'))
tr_lab=lab.loc[sp['train']]; mu=tr_lab[TG].mean().values; sd=tr_lab[TG].std().values
json.dump(dict(targets=TG,mean=mu.tolist(),std=sd.tolist()),open(f'{a.out}/norm.json','w'))
imgs={f:Image.open(f'crops/{f}').convert('RGB') for f in df.file}
norm=T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
# augmentation (train only): random shifts/translations, any rotation, flips, mild colour jitter + blur.
# no random scaling: absolute pixel size (card-normalised crop) carries the size signal.
aug=[T.RandomAffine(degrees=180,translate=(a.shift,a.shift),fill=200),T.RandomHorizontalFlip(),T.RandomVerticalFlip(),
     T.ColorJitter(0.15,0.1,0.05,0.01),T.RandomApply([T.GaussianBlur(3,(0.1,1.0))],p=0.2)] if a.aug else []
tr_tf=T.Compose([T.ToImage()]+aug+[T.Resize(a.size),T.ToDtype(torch.float32,scale=True),norm])
ev_tf=T.Compose([T.ToImage(),T.Resize(a.size),T.ToDtype(torch.float32,scale=True),norm])
class DS(torch.utils.data.Dataset):
    def __init__(s,b,tf): s.d=df[df.berry.isin(b)].reset_index(drop=True); s.tf=tf
    def __len__(s): return len(s.d)
    def __getitem__(s,i):
        r=s.d.iloc[i]; y=(r[TG].values.astype(np.float32)-mu)/sd; m=(~np.isnan(y)).astype(np.float32); y=np.nan_to_num(y)  # NaN label = implausible value, masked
        if r.berry in WMASK: m[1]=0
        return s.tf(imgs[r.file]),torch.tensor(y,dtype=torch.float32),torch.tensor(m)
class SmallCNN(nn.Module):
    # 5 conv blocks (32-64-128-128-256 filters), BN+ReLU, max-pool, global average pool; ~0.6M weights, random init
    def __init__(s):
        super().__init__(); L=[]; c=3
        for k in [int(round(q*a.width)) for q in [32,64,128,128,256]]: L+=[nn.Conv2d(c,k,3,padding=1),nn.BatchNorm2d(k),nn.ReLU(True),nn.Conv2d(k,k,3,padding=1),nn.BatchNorm2d(k),nn.ReLU(True),nn.MaxPool2d(2)]; c=k
        s.f=nn.Sequential(*L,nn.AdaptiveAvgPool2d(1))
    def forward(s,x): return s.f(x)
def build(arch):
    if arch=='smallcnn': return SmallCNN(),int(round(256*a.width))
    m=tv.models.get_model(arch,weights='DEFAULT')
    if arch.startswith('resnet'): nf=m.fc.in_features; m.fc=nn.Identity()
    elif arch.startswith('densenet'): nf=m.classifier.in_features; m.classifier=nn.Identity()
    elif arch.startswith('vgg'): nf=512; m.classifier=nn.Identity(); m.avgpool=nn.AdaptiveAvgPool2d(1)
    elif arch=='googlenet': nf=m.fc.in_features; m.fc=nn.Identity(); m.aux_logits=False; m.aux1=None; m.aux2=None
    elif arch=='alexnet': nf=256; m.classifier=nn.Identity(); m.avgpool=nn.AdaptiveAvgPool2d(1)
    elif arch.startswith('efficientnet') or arch.startswith('convnext'): nf=m.classifier[-1].in_features; m.classifier[-1]=nn.Identity()
    return m,nf
class Net(nn.Module):
    def __init__(s,arch):
        super().__init__(); s.body,nf=build(arch); s.drop=nn.Dropout(a.drop); s.reg=nn.Linear(nf,len(TG))
    def forward(s,x): return s.reg(s.drop(torch.flatten(s.body(x),1)))
net=Net(a.arch)
NP=sum(p.numel() for p in net.parameters()); json.dump({'params':NP},open(f'{a.out}/params.json','w')); print('params',NP,flush=True)
bp=list(net.body.parameters()); hp=list(net.reg.parameters())
opt=torch.optim.AdamW([{'params':hp,'lr':a.lr},{'params':bp,'lr':a.lr*a.blr}],weight_decay=a.wd)
dl=torch.utils.data.DataLoader(DS(sp['train'],tr_tf),batch_size=a.bs,shuffle=True,num_workers=3,persistent_workers=True)
sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[a.lr,a.lr*a.blr],total_steps=a.epochs*len(dl))
W=torch.tensor([a.wbrix,1,1,1,1])  # Brix weighted x2 (hardest, main target)
def metrics(p,t):
    out={}
    for j,k in enumerate(TG+['width']):
        pp,tt=p[:,j],t[:,j]; ok=~np.isnan(tt); pp,tt=pp[ok],tt[ok]
        out[k]=dict(r2=float(1-((pp-tt)**2).sum()/((tt-tt.mean())**2).sum()),mae=float(np.abs(pp-tt).mean()),rmse=float(np.sqrt(((pp-tt)**2).mean())),n=int(ok.sum()))
    return out
@torch.no_grad()
def predict(berries):
    net.eval(); ds=DS(berries,ev_tf); P=[]
    for i in range(0,len(ds),32):
        x=torch.stack([ds[j][0] for j in range(i,min(i+32,len(ds)))])
        xs=[x,x.flip(-1),x.flip(-2),x.transpose(-1,-2)]
        P.append(torch.stack([net(z) for z in xs]).mean(0).numpy())
    P=np.concatenate(P)*sd+mu; o=pd.DataFrame(P,columns=TG); o['berry']=ds.d.berry.values
    g=o.groupby('berry').mean(); g['width']=(g.sideA+g.sideB)/2
    t=lab.loc[g.index,TG].copy(); t['width']=(t.sideA+t.sideB)/2; t.loc[t.index.isin(WMASK),'weight']=np.nan
    return g,t
def evaluate(berries):
    g,t=predict(berries); return metrics(g[TG+['width']].values,t[TG+['width']].values.astype(float))
import os,random; CK=f'{a.out}/ckpt.pt'; best=1e9; ep0=0
if os.path.exists(CK):  # resume after an interrupted run (container restart)
    c=torch.load(CK,weights_only=False); net.load_state_dict(c['net']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
    best=c['best']; ep0=c['ep']; torch.set_rng_state(c['rng']); np.random.set_state(c['nprng']); random.setstate(c['pyrng'])
    print('RESUMED at epoch',ep0,flush=True)
log=open(f'{a.out}/log.jsonl','a' if ep0 else 'w')
for ep in range(ep0,a.epochs):
    net.train(); t0=time.time(); tl=0;n=0
    for x,y,m in dl:
        l=(nn.functional.smooth_l1_loss(net(x),y,reduction='none')*m*W).sum()/(m*W).sum()
        opt.zero_grad(); l.backward(); opt.step(); sched.step(); tl+=l.item()*len(x); n+=len(x)
    rec=dict(epoch=ep+1,loss=round(tl/n,4),sec=round(time.time()-t0,1))
    if (ep+1)%a.eval_every==0 or ep+1==a.epochs:
        v=evaluate(sp['val']); rec['val']=v
        # selection score on validation only: mean of (1-R2) over brix(x2), weight, height, width
        sc=2*(1-v['brix']['r2'])+(1-v['weight']['r2'])+(1-v['height']['r2'])+(1-v['width']['r2']); rec['score']=sc
        if sc<best: best=sc; torch.save(net.state_dict(),f'{a.out}/best.pt'); rec['saved']=1
    log.write(json.dumps(rec)+'\n'); log.flush()
    torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),best=best,ep=ep+1,rng=torch.get_rng_state(),nprng=np.random.get_state(),pyrng=random.getstate()),CK+'.tmp'); os.replace(CK+'.tmp',CK)
    print(json.dumps({k:(v if k!='val' else {kk:round(vv['r2'],3) for kk,vv in v.items()}) for k,v in rec.items()}),flush=True)
torch.save(net.state_dict(),f'{a.out}/last.pt')
net.load_state_dict(torch.load(f'{a.out}/best.pt'))
res={}
for s in ['val','test']:
    g,t=predict(sp[s]); res[s]=metrics(g[TG+['width']].values,t[TG+['width']].values.astype(float))
    g.join(t,rsuffix='_true').to_csv(f'{a.out}/pred_{s}.csv')
json.dump(res,open(f'{a.out}/final.json','w'),indent=1)
print('FINAL',json.dumps({s:{k:{m:round(x,3) for m,x in v.items()} for k,v in r.items()} for s,r in res.items()}))
