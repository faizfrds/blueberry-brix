"""Transfer without fine-tuning: frozen ImageNet VGG16-BN, global-average-pooled conv features (512-d),
same 160 px input and 4-view TTA as the fine-tuned model, averaged per berry, then ridge (alpha by 5-fold CV on train only)."""
import os,json,numpy as np,pandas as pd,torch,torch.nn as nn,torchvision as tv
from torchvision.transforms import v2 as T
from PIL import Image
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
torch.set_num_threads(2)
TG=['brix','weight','height','sideA','sideB']; WMASK={18,19,28,29}
lab=pd.read_csv('labels_all.csv').set_index('berry'); import sys; SPL=sys.argv[1] if len(sys.argv)>1 else 'split.json'; OUTD=sys.argv[2] if len(sys.argv)>2 else 'preds'; os.makedirs(OUTD,exist_ok=True); sp=json.load(open(SPL))
m=tv.models.vgg16_bn(weights='DEFAULT'); body=nn.Sequential(m.features,nn.AdaptiveAvgPool2d(1),nn.Flatten()).eval()
tf=T.Compose([T.ToImage(),T.Resize(160),T.ToDtype(torch.float32,scale=True),T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
files=sorted(f for f in os.listdir('crops') if f.endswith('.jpg')); F=[]
with torch.no_grad():
    for i in range(0,len(files),32):
        x=torch.stack([tf(Image.open(f'crops/{f}').convert('RGB')) for f in files[i:i+32]])
        F.append(torch.stack([body(z) for z in [x,x.flip(-1),x.flip(-2),x.transpose(-1,-2)]]).mean(0).numpy())
F=np.concatenate(F); X=pd.DataFrame(F,index=[int(f[1:4]) for f in files]).groupby(level=0).mean()
P={s:pd.DataFrame(index=sp[s]) for s in ['val','test']}; hp={}
for t in TG:
    tr=[b for b in sp['train'] if not (t=='weight' and b in WMASK) and not np.isnan(lab.loc[b,t])]
    r=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-1,5,25),cv=KFold(5,shuffle=True,random_state=0))).fit(X.loc[tr].values,lab.loc[tr,t].values)
    hp[t]=float(r[-1].alpha_)
    for s in P: P[s][t]=r.predict(X.loc[sp[s]].values)
for s,d in P.items():
    d['width']=(d.sideA+d.sideB)/2; d.index.name='berry'
    tt=lab.loc[d.index,TG].copy(); tt['width']=(tt.sideA+tt.sideB)/2; tt.loc[tt.index.isin(WMASK),'weight']=np.nan
    d.join(tt,rsuffix='_true').to_csv(f'{OUTD}/frozenvgg_{s}.csv')
json.dump(hp,open('preds/frozenvgg_alpha.json','w')); print(hp)
