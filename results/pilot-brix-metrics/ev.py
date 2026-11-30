import json,numpy as np,pandas as pd,torch,torch.nn as nn,torchvision as tv
from torchvision.transforms import v2 as T
from PIL import Image
W='/mnt/project-files/blueberry-cv'; torch.set_num_threads(4)
df=pd.read_csv(f'{W}/dataset.csv'); sp=json.load(open(f'{W}/split.json'))
mu,sd=df.brix.mean(),df.brix.std()
m=tv.models.vgg16_bn(weights=None); m.classifier=nn.Identity(); m.avgpool=nn.AdaptiveAvgPool2d(1)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.body=m; s.drop=nn.Dropout(0.3)
        s.cb=nn.Linear(512,3); s.cs=nn.Linear(512,3); s.reg=nn.Linear(512,2); s.c2=nn.Linear(512,2)
    def forward(s,x):
        f=s.drop(torch.flatten(s.body(x),1)); return s.cb(f),s.cs(f),s.reg(f),s.c2(f)
net=Net(); print(net.load_state_dict(torch.load(f'{W}/pretrained/vgg16_bn_fixed_split.pt',map_location='cpu'))); net.eval()
tf=T.Compose([T.ToImage(),T.Resize(160),T.ToDtype(torch.float32,scale=True),T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
rows=[]
with torch.no_grad():
    for s in ['train','val','test']:
        for _,r in df[df.berry.isin(sp[s])].iterrows():
            x=tf(Image.open(f'{W}/crops/{r.file}').convert('RGB')); xs=torch.stack([x,x.flip(-1),x.flip(-2),x.transpose(-1,-2)])
            p=net(xs)[2][:,0].mean().item()*sd+mu
            rows.append(dict(set=s,file=r.file,berry=r.berry,true=r.brix,pred=p))
pd.DataFrame(rows).to_csv('fixed_model_preds.csv',index=False)
