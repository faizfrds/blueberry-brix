"""Handcrafted colour + size features per photo, from the same 256x256 card-scaled crops the CNN uses."""
import os,sys,numpy as np,pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage import color, measure
D=sys.argv[1]; rows=[]
for f in sorted(os.listdir(D)):
    if not f.endswith('.jpg'): continue
    rgb=np.asarray(Image.open(f'{D}/{f}').convert('RGB')).astype(float)/255
    hsv=color.rgb2hsv(rgb); lab=color.rgb2lab(rgb)
    S,V=hsv[...,1],hsv[...,2]
    border=np.concatenate([V[:15].ravel(),V[-15:].ravel(),V[:,:15].ravel(),V[:,-15:].ravel()])
    bg=np.median(border)
    m=(V<bg-0.12)|(S>0.18)
    m=ndi.binary_opening(m,iterations=2); m=ndi.binary_fill_holes(ndi.binary_closing(m,iterations=3))
    L,n=ndi.label(m)
    if n==0: print('no mask',f); continue
    # component closest to centre, weighted by size
    props=measure.regionprops(L)
    c=np.array([128,128]); best=max(props,key=lambda p:p.area/(1+np.linalg.norm(np.array(p.centroid)-c)/20))
    mk=L==best.label; px=rgb[mk]; h=hsv[...,0][mk]; s=S[mk]; v=V[mk]; lb=lab[mk]
    r=dict(file=f,berry=int(f[1:4]),area=best.area,eq_diam=best.equivalent_diameter_area,
           major=best.axis_major_length,minor=best.axis_minor_length,perim=best.perimeter,
           ecc=best.eccentricity,solidity=best.solidity)
    for i,k in enumerate('RGB'):
        r[f'{k}_mean']=px[:,i].mean(); r[f'{k}_std']=px[:,i].std()
        r[f'{k}_p10'],r[f'{k}_p50'],r[f'{k}_p90']=np.percentile(px[:,i],[10,50,90])
    for i,k in enumerate(['L','a','b']):
        r[f'{k}_mean']=lb[:,i].mean(); r[f'{k}_std']=lb[:,i].std()
        r[f'{k}_p10'],r[f'{k}_p90']=np.percentile(lb[:,i],[10,90])
    r['hue_sin']=np.sin(2*np.pi*h).mean(); r['hue_cos']=np.cos(2*np.pi*h).mean()
    r['sat_mean']=s.mean(); r['val_mean']=v.mean()
    sat=s>0.15
    r['frac_green']=((h>0.15)&(h<0.45)&sat).mean()
    r['frac_red']=(((h<0.08)|(h>0.85))&sat).mean()
    r['frac_blue']=((h>0.5)&(h<0.85)&sat).mean()
    r['frac_dark']=(v<0.3).mean()
    rows.append(r)
df=pd.DataFrame(rows); df.to_csv('features_img.csv',index=False); print(df.shape); print(df.describe().T[['mean','min','max']].round(2).to_string())
