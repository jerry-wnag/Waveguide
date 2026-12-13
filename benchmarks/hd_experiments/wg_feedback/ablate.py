from geometric import *
from waveguide._engine.hd.metrics import metrics
import pandas as pd
def run_slab(job):
 f,k=job;fn=name(f,k);m,*_=get(f,k);z=dict(np.load(Path('runs',fn)));w=dict(np.load(Path('geo',fn)))
 d=z['d'];y=z['y'];ix=m.index;near=z['near'];x=m.x;h=ix.pitch
 i=np.repeat(np.arange(len(d)),16);j=near.ravel();mixed=d[i]!=d[j];r0=m.rank.copy();f0=m.frame.copy()
 base={s:z['paths'][z['paths'][:,0]==s].astype(int) for s in z['ids']}
 for s in np.setdiff1d(np.arange(len(d)),z['ids']):base[s]=m.trace(s)[0]
 out={};rows=[]
 for tag in ['all_once','lock_seed','lock_ray','regular']:
  m.rank=r0.copy();m.frame=f0.copy();seen=set();seen2=set()
  for step in range(1,2 if tag=='all_once' else 4):
   seeds=np.arange(len(d)) if tag=='all_once' else z['ids'] if tag=='lock_seed' else trigger(m.rank,near)
   seen.update(seeds);seen2.update(seeds[d[seeds]==2])
   rays=[base[s] if step==1 or tag=='lock_ray' else m.trace(s)[0] for s in seeds]
   p=np.vstack(rays) if rays else np.empty((0,13),int)
   l,e=scores(dict(paths=p,x=x,pitch=h))
   cut=first((l>1.75)|(e>1))
   r,frame,used=fit(dict(paths=p,x=x,pitch=h,rank=m.rank),cut,m.frame)
   m.rank=r;m.frame=frame
   lab,v,_=infer(m);sc=metrics(lab,y,v,d)
   if tag=='regular':
    assert np.array_equal(v,w['geo'+str(step)]) and np.array_equal(lab,w['geo'+str(step)+'_lab'])
   out[tag+str(step)]=v;out[tag+str(step)+'_lab']=lab
   rows.append(['new' if job in new() else 'prior',k,tag,step,len(seeds),len(seen),len(seen2),sum((d==2)&(v==2)),sum((d==3)&(v!=3)),sc['ari_foreground'],(lab[i[mixed]]==lab[j[mixed]]).mean()])
 np.savez_compressed(Path('slab',fn),**out);print(fn,flush=True);return rows
if __name__=='__main__':
 with mp.Pool(7) as p:rows=p.map(run_slab,[j for j in alljobs() if j[0]=='2.00'],chunksize=1)
 a=pd.DataFrame(sum(rows,[]),columns='group seed method turn launched cumulative cumulative2 correct2 wrong3 ARI merge'.split())
 a.to_csv('slab_ablation.csv',index=False);keys=['group','method','turn']
 b=a.groupby(keys)[['launched','cumulative','cumulative2','correct2','wrong3']].sum().join(a.groupby(keys)[['ARI','merge']].mean());b.to_csv('slab_summary.csv');print(b.round(4).to_string())
