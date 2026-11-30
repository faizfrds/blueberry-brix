import json,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#555','axes.labelcolor':'#222','xtick.color':'#444','ytick.color':'#444','font.family':'DejaVu Sans'})
C={'test':'#257de0','val':'#f47230'}; MK={'test':'o','val':'s'}; LBL={'test':'Test','val':'Validation'}
TR=[('brix','Soluble solids','°Brix'),('weight','Fresh weight','g'),('height','Height (top–bottom)','mm'),
    ('width','Equatorial width','mm'),('sideA','Side A diameter','mm'),('sideB','Side B diameter','mm')]
D={s:pd.read_csv(f'pred_{s}.csv') for s in ['test','val']}
def stats(p,t): e=p-t; return 1-(e**2).sum()/((t-t.mean())**2).sum(),np.abs(e).mean(),np.sqrt((e**2).mean())
def panel(ax1,ax2,k,name,u):
    allv=np.concatenate([np.r_[D[s][k].dropna(),D[s][k+'_true'].dropna()] for s in D]); lo,hi=allv.min(),allv.max(); pad=(hi-lo)*.06; lo-=pad; hi+=pad
    ax1.plot([lo,hi],[lo,hi],ls='--',c='#888',lw=1,zorder=1)
    txt=[]
    for s in ['test','val']:
        d=D[s].dropna(subset=[k+'_true']); t,p=d[k+'_true'].values,d[k].values
        ax1.scatter(t,p,s=26,marker=MK[s],c=C[s],edgecolors='white',linewidths=.8,label=f'{LBL[s]} (n={len(t)})',zorder=3)
        ax2.scatter(t,p-t,s=26,marker=MK[s],c=C[s],edgecolors='white',linewidths=.8,zorder=3)
        r2,mae,rmse=stats(p,t); txt.append(f'{LBL[s]}: R²={r2:.2f}, MAE={mae:.2f}, RMSE={rmse:.2f}')
    ax1.set_xlim(lo,hi); ax1.set_ylim(lo,hi); ax1.set_aspect('equal')
    ax1.set_xlabel(f'Measured ({u})'); ax1.set_ylabel(f'Predicted ({u})'); ax1.set_title(name,loc='left',fontsize=10,fontweight='bold')
    ax1.text(.03,.97,'\n'.join(txt),transform=ax1.transAxes,va='top',fontsize=7.5,color='#222',zorder=5,bbox=dict(fc='white',ec='none',alpha=.85,pad=1.5))
    ax1.legend(loc='lower right',fontsize=7.5,frameon=False)
    # residuals
    r=np.concatenate([D[s][k]-D[s][k+'_true'] for s in D]); r=r[~np.isnan(r)]; sd=r.std(ddof=1); b=r.mean()
    ax2.axhline(0,c='#888',lw=1,ls='--'); ax2.axhline(b+1.96*sd,c='#bbb',lw=.8,ls=':'); ax2.axhline(b-1.96*sd,c='#bbb',lw=.8,ls=':')
    ax2.set_xlim(lo,hi); ax2.set_xlabel(f'Measured ({u})'); ax2.set_ylabel(f'Residual, predicted − measured ({u})')
    ax2.set_title('Residuals',loc='left',fontsize=10)
    # trend of residual on measured (regression to the mean)
    xs=np.concatenate([D[s][k+'_true'] for s in D]); rs=np.concatenate([D[s][k]-D[s][k+'_true'] for s in D]); ok=~np.isnan(xs)
    sl,ic=np.polyfit(xs[ok],rs[ok],1); xx=np.array([lo,hi]); ax2.plot(xx,ic+sl*xx,c='#444',lw=1)
    ax2.text(.03,.97,f'bias={b:+.2f} {u}; 95% limits ±{1.96*sd:.2f}\nresidual slope={sl:+.2f}',transform=ax2.transAxes,va='top',fontsize=7.5,zorder=5,bbox=dict(fc='white',ec='none',alpha=.85,pad=1.5))
for k,name,u in TR:
    f,(a,b)=plt.subplots(1,2,figsize=(7.2,3.5),constrained_layout=True); panel(a,b,k,name,u)
    for ext in ['png','pdf']: f.savefig(f'fig/fig_{k}_pred_resid.{ext}',dpi=300)
    plt.close(f)
f,ax=plt.subplots(4,2,figsize=(7.2,13.5),constrained_layout=True)
for i,(k,name,u) in enumerate(TR[:4]): panel(ax[i,0],ax[i,1],k,f'{"ABCD"[i]}  {name}',u)
for ext in ['png','pdf']: f.savefig(f'fig/fig_all_traits_pred_resid.{ext}',dpi=300)
