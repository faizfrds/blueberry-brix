"""Berry-level baselines on handcrafted colour/size features. Same 196/56/28 split as the CNN.
Hyperparameters are tuned by 5-fold CV on the 196 training berries only; val and test are only predicted."""
import os,json,numpy as np,pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV,KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
TG=['brix','weight','height','sideA','sideB']; WMASK={18,19,28,29}
lab=pd.read_csv('labels_all.csv').set_index('berry'); import sys; SPL=sys.argv[1] if len(sys.argv)>1 else 'split.json'; OUTD=sys.argv[2] if len(sys.argv)>2 else 'preds'; os.makedirs(OUTD,exist_ok=True); sp=json.load(open(SPL))
f=pd.read_csv('features_img.csv'); F=[c for c in f.columns if c not in ('file','berry')]
X=f.groupby('berry')[F].median()          # median over a berry's photos
def fit_predict(kind,t):
    tr=[b for b in sp['train'] if not (t=='weight' and b in WMASK) and not np.isnan(lab.loc[b,t])]
    Xtr,ytr=X.loc[tr].values,lab.loc[tr,t].values
    if kind=='mean': return lambda Z:np.full(len(Z),ytr.mean()),{}
    if kind=='ridge':
        m=make_pipeline(StandardScaler(),RidgeCV(alphas=np.logspace(-3,3,25),cv=KFold(5,shuffle=True,random_state=0))).fit(Xtr,ytr)
        return m.predict,{'alpha':float(m[-1].alpha_)}
    if kind=='rf':
        g=GridSearchCV(RandomForestRegressor(n_estimators=500,random_state=0,n_jobs=4),
            {'max_features':[0.2,0.4,0.7,1.0],'min_samples_leaf':[1,3,5,10]},
            cv=KFold(5,shuffle=True,random_state=0),scoring='neg_mean_absolute_error').fit(Xtr,ytr)
        return g.best_estimator_.predict,g.best_params_
hp={}
for kind in ['mean','ridge','rf']:
    P={s:pd.DataFrame(index=sp[s]) for s in ['val','test']}
    for t in TG:
        pr,h=fit_predict(kind,t); hp[f'{kind}/{t}']=h
        for s in P: P[s][t]=pr(X.loc[sp[s]].values)
    for s,d in P.items():
        d['width']=(d.sideA+d.sideB)/2; d.index.name='berry'
        tt=lab.loc[d.index,TG].copy(); tt['width']=(tt.sideA+tt.sideB)/2; tt.loc[tt.index.isin(WMASK),'weight']=np.nan
        d.join(tt,rsuffix='_true').to_csv(f'{OUTD}/{kind}_{s}.csv')
json.dump(hp,open('preds/feat_hparams.json','w'),indent=1,default=str); print(json.dumps(hp,default=str))
