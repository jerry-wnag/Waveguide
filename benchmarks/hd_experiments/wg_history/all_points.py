from refit import *
from experiment import scores,first
def extended(job):
 f,k=job;m,x,y,d,mask=get(f,k);y=y[mask];d=d[mask]
 fn=name(f,k);z=dict(np.load(Path('traces',fn)))
 ids=np.setdiff1d(np.arange(len(d)),z['ids'])
 new=np.vstack([m.trace(s)[0] for s in ids]).astype('int16')
 p=z['paths']=np.vstack([z['paths'],new])
 l,e=scores(z);w=p[:,1:]
 cuts={'step':first(l>1.75),'joint':first((l>1.75)|(e>1.)),'truth_y':first((w>=0)&(y[w]!=y[p[:,0],None]))}
 rows=[];frame=m.frame.copy();saved={'added':new}
 for tag,cut in cuts.items():
  r,fr,valid=fit(z,cut,frame);m.rank=r;m.frame=fr;lab,v,_=infer(m)
  saved[tag]=v;saved[tag+'_lab']=lab;saved[tag+'_rank']=r
  u=metrics(lab,y,v,d)
  i=np.repeat(np.arange(len(y)),16);j=z['near'].ravel();mixed=d[i]!=d[j]
  rows.append([f,k,tag,len(d),len(valid),np.sum(v[d==2]==2),np.sum(v[d==3]!=3),u['dim_macro_f1'],u['ari_foreground'],np.mean((lab[i]==lab[j])[mixed])])
 np.savez_compressed(Path('every',fn),**saved);print(fn,flush=True);return rows
if __name__=='__main__':
 with mp.Pool(6) as pool:r=pool.map(extended,[j for j in held() if j[0] in ['1.50','2.00']],chunksize=1)
 df=pd.DataFrame(sum(r,[]),columns='gap seed method n eligible sheet_correct solid_wrong macroF1 ARI cross_merge'.split())
 df.to_csv('all_points.csv',index=False);print(df.groupby(['gap','method']).mean().round(4).to_string())
