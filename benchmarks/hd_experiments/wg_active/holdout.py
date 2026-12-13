from schedule import *
import inspect
# Preserve the previous refit calculation, only changing number of anchors.
src=inspect.getsource(fit).replace('counts>=12','counts>=8').replace('np.arange(12)','np.arange(8)')
assert 'counts>=8' in src and 'np.arange(8)' in src
scope={'np':np};exec(src,scope);fit8=scope['fit']
def one(job):
 f,k=job;fn=name(f,k);m,x,y,d,mask=data(f,k);ix=m.index;r0=m.rank.copy();fr=m.frame.copy();t=d[mask];y=y[mask]
 n=len(t);assert np.array_equal(mask,d>0)
 fr8,r8,_=geo.local_chart(ix,8,4,.10);near=ix.neighbors[:,:16];i=np.repeat(np.arange(n),16);j=near.ravel();mix=t[i]!=t[j]
 cache={};memo={};out=dict(r0=r0,r8=r8,truth=t,inst=y);rows=[]
 for tag in ['adaptive8','scale8','knn8','frozen']:
  m.rank=r0.copy();m.frame=fr.copy()
  r=r0.copy();frame=fr.copy();wave=np.zeros(n,int);step=0
  if tag in ['adaptive8','scale8']:
   while True:
    cand=trigger(r,near)
    if tag=='scale8' and step==0:cand|=r0!=r8
    todo=np.flatnonzero(cand&(wave==0))
    if not len(todo):break
    step+=1;wave[todo]=step
    for off in range(0,len(todo),64):
     batch=todo[off:off+64]
     for s in batch:
      if s not in cache:cache[s]=m.trace(s)[0]
     p=np.vstack([cache[s] for s in batch])
     z=dict(paths=p,x=m.x,pitch=ix.pitch,rank=r)
     l,e=scores(z);r,frame,_=fit8(z,first((l>1.75)|(e>1)),frame)
  elif tag=='knn8':r=r8.copy();frame=fr8.copy()
  m.rank=r;m.frame=frame;key=(r.tobytes(),frame.tobytes())
  if key not in memo:memo[key]=infer(m)[:2]
  lab,v=memo[key];out[tag+'_dim']=v;out[tag+'_lab']=lab;out[tag+'_wave']=wave
  sc=metrics(lab,y,v,t);rows.append([f,k,tag,n,(wave>0).sum(),wave.max(),(v!=t).sum(),((t==2)&(v==2)).sum(),((t==3)&(v!=3)).sum(),sc['dim_macro_f1'],sc['ari_foreground'],(lab[i[mix]]==lab[j[mix]]).mean()])
 np.savez_compressed(Path('unseen',fn),**out);print(fn,flush=True);return rows
if __name__=='__main__':
 jobs=[(f,k) for k in range(471101,471104) for f in ['hd','noisy','cross','1.50','2.00','2.25','tilt','bent']]
 with mp.Pool(7) as pool:rows=pool.map(one,jobs,chunksize=1)
 a=pd.DataFrame(sum(rows,[]),columns='family seed method n origins rounds errors correct2 wrong3 F1 ARI merge'.split())
 a.to_csv('holdout.csv',index=False)
 for title,keys in [('holdout_summary',['method']),('holdout_families',['family','method'])]:
  g=a.groupby(keys);b=g[['n','origins','errors','correct2','wrong3']].sum().join(g[['F1','ARI','merge']].mean());b.to_csv(title+'.csv');print(b.round(4).to_string())
