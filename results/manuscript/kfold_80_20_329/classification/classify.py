"""Derived classification: bin each model's regression outputs into classes and score against the measured classes.
Cut points from the 263 development fruit only (measured values): SSC and width tertiles (low/medium/high); SSC binary at the dev median.
Metrics: accuracy, macro-F1, quadratic-weighted Cohen's kappa; 95% CI from 2,000 fruit bootstrap resamples (seed 0)."""
import json,os,numpy as np,pandas as pd
from sklearn.metrics import accuracy_score,f1_score,cohen_kappa_score,confusion_matrix
P='/mnt/project-files/blueberry-cv/manuscript/kfold_80_20_329'; A=f'{P}/arch_sweep_lc/runs'
M={'Small CNN (scratch)':'smallcnn','VGG16-BN':'vgg','Frozen VGG16-BN + ridge':'frozenvgg','Features + ridge':'ridge','Features + random forest':'rf','Training mean':'mean'}
D={}
for nm,k in M.items(): D[nm]={'val':pd.read_csv(f'{P}/predictions/{k}_cv.csv'),'test':pd.read_csv(f'{P}/predictions/{k}_test.csv')}
TR=['brix','weight','height','sideA','sideB','width']
for nm,a in [('ResNet-18','resnet18'),('EfficientNet-B0','efficientnet_b0'),('GoogLeNet','googlenet'),('AlexNet','alexnet')]:
    V=[pd.read_csv(f'{A}/{a}_f{k}/pred_val.csv') for k in range(5)]; T=[pd.read_csv(f'{A}/{a}_f{k}/pred_test.csv').set_index('berry').sort_index() for k in range(5)]
    te=T[0].copy(); te[TR]=sum(t[TR] for t in T)/5
    D[nm]={'val':pd.concat(V).sort_values('berry'),'test':te.reset_index()}
lab=pd.read_csv(f'{P}/labels_329.csv').set_index('berry'); kf=json.load(open(f'{P}/kfold_329.json')); dev=sum(kf['folds'].values(),[])
lab['width']=(lab.sideA+lab.sideB)/2; L=lab.loc[dev]
cuts={'brix3':list(np.quantile(L.brix,[1/3,2/3])),'width3':list(np.quantile(L.width.dropna(),[1/3,2/3])),'brix2':[float(np.median(L.brix))]}
TASK={'brix3':('brix',cuts['brix3']),'brix2':('brix',cuts['brix2']),'width3':('width',cuts['width3'])}
rng=np.random.default_rng(0); rows=[]; CM={}
for task,(t,c) in TASK.items():
    for s in ['val','test']:
        ref=D['Small CNN (scratch)'][s]; idx=ref.dropna(subset=[t+'_true']).berry.values; n=len(idx)
        bs=[rng.integers(0,n,n) for _ in range(2000)]
        for nm,d in D.items():
            d=d[s].set_index('berry').loc[idx]; yt=np.digitize(d[t+'_true'],c); yp=np.digitize(d[t],c)
            f=lambda a,b:(accuracy_score(a,b),f1_score(a,b,average='macro',labels=range(len(c)+1),zero_division=0),cohen_kappa_score(a,b,weights='quadratic',labels=range(len(c)+1)) if len(set(a))>1 else np.nan)
            v=f(yt,yp); B=np.array([f(yt[b],yp[b]) for b in bs]); lo,hi=np.nanpercentile(B,[2.5,97.5],axis=0)
            rows.append(dict(task=task,set=s,model=nm,n=n,acc=v[0],acc_lo=lo[0],acc_hi=hi[0],f1=v[1],f1_lo=lo[1],f1_hi=hi[1],kappa=v[2],kappa_lo=lo[2],kappa_hi=hi[2],
                             majority=np.bincount(yt).max()/n))
            CM[f'{task}|{s}|{nm}']=confusion_matrix(yt,yp,labels=range(len(c)+1)).tolist()
R=pd.DataFrame(rows); os.makedirs('out',exist_ok=True); R.to_csv('out/classification_metrics.csv',index=False)
json.dump({'cuts':cuts,'confusion':CM},open('out/classification_confusion.json','w'),indent=0)
print(cuts); print(R[['task','set','model','n','acc','acc_lo','acc_hi','f1','kappa','majority']].round(2).to_string())
