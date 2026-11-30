import pandas as pd,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; S=os.path.dirname(os.path.abspath(__file__))
F=pd.read_csv(f'{S}/fixed_model_preds.csv'); P=pd.read_csv(f'{S}/preds.csv')
C={'test':'#2a78d6','val':'#eb6834'}; M={'test':'o','val':'s'}; ink='#0b0b0b'; sec='#52514e'; grid='#e4e3df'
def met(y,p):
    y,p=np.asarray(y),np.asarray(p); e=p-y
    return 1-(e**2).sum()/((y-y.mean())**2).sum(), np.abs(e).mean(), np.sqrt((e**2).mean())
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'xtick.color':sec,'ytick.color':sec,'axes.edgecolor':'#bdbcb6'})
fig,axs=plt.subplots(1,2,figsize=(11,5.4),facecolor='#fcfcfb')
lo,hi=5,13.2
def panel(ax,D,title,img=None):
    ax.set_facecolor('#fcfcfb'); ax.plot([lo,hi],[lo,hi],color=sec,lw=1.2,ls='--',zorder=1,label='1:1 line')
    if img is not None:
        for s in ['test','val']:
            h=img[img.set==s]; ax.scatter(h.true,h.pred,s=10,color=C[s],alpha=0.25,lw=0,zorder=2)
    txt=[]
    for s in ['test','val']:
        h=D[D.set==s]; r2,mae,rmse=met(h.true,h.pred)
        ax.scatter(h.true,h.pred,s=58,marker=M[s],color=C[s],edgecolor='#fcfcfb',linewidth=1.5,zorder=3,
                   label=f'{s.capitalize()} (n={len(h)})')
        txt.append(f'{s.capitalize():5s} R²={r2:.2f}  MAE={mae:.2f}  RMSE={rmse:.2f}')
    r2,mae,rmse=met(D.true,D.pred); txt.append(f'Both  R²={r2:.2f}  MAE={mae:.2f}  RMSE={rmse:.2f}')
    ax.text(0.03,0.97,'\n'.join(txt),transform=ax.transAxes,va='top',family='monospace',fontsize=8.6,color=ink,
            bbox=dict(boxstyle='round,pad=0.4',fc='#fcfcfb',ec=grid))
    ax.set_xlim(lo,hi); ax.set_ylim(lo,hi); ax.set_aspect('equal'); ax.grid(color=grid,lw=0.8); ax.set_axisbelow(True)
    for sp in ['top','right']: ax.spines[sp].set_visible(False)
    ax.set_xlabel('Measured °Brix (refractometer)'); ax.set_ylabel('Predicted °Brix')
    ax.set_title(title,loc='left',fontsize=11,color=ink); ax.legend(loc='lower right',frameon=False,fontsize=9)
B=F[F.set!='train'].groupby(['set','berry'])[['true','pred']].mean().reset_index()
panel(axs[0],B,'A. Saved VGG16-BN model, fixed split\nlarge = per berry (mean of 6 photos), small = per photo',F[F.set!='train'])
panel(axs[1],P[P.run!='ft_vgg16_bn'].pipe(lambda d: pd.concat([d,P[P.run=='ft_vgg16_bn']])),'B. All 6 VGG16-BN runs (fixed + 5 random splits)\nper berry, each point held out from its run\'s training')
fig.text(0.01,0.01,'Errors in °Brix. R² = 1 − SSE/SST using the held-out set\'s own mean. Measured Brix range 5.5–12.7, SD 1.76 across 50 berries.',fontsize=8,color=sec)
fig.tight_layout(rect=(0,0.03,1,1))
fig.savefig(f'{S}/brix_measured_vs_predicted.png',dpi=200,facecolor='#fcfcfb')
