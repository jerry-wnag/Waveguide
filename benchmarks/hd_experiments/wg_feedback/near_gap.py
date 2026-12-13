from geometric import *
from waveguide._engine.hd.metrics import metrics
import pandas as pd
def close_one(job):
 f,k=job;fn=name(f,k);m,*_=get(f,k);z=dict(np.load(Path('runs',fn)));d=z['d'];y=z['y'];r0=m.rank.copy();frame=m.frame.copy()
 assert not len(z['ids'])
 old=Path('../wg_history/every',fn)
 if old.exists():p=np.load(old)['added'].astype(int)
 else:p=np.vstack([m.trace(s)[0] for s in range(len(d))])
 b=np.vstack([reverse(m,s)[0][:,:3] for s in range(len(d))]);h=z['pitch'];x=m.x
 assert np.array_equal(p[:,0],b[:,0])
 cuts,ok,err=gates(x,h,p,b)
 v=p[:,1:];s=p[:,0];cuts['oracle']=first((v>=0)&(y[v]!=y[s,None]))
 rows=[];out={'front':p.astype('int16'),'rear':b.astype('int16')}
 for tag in ['joint','back','strict','local8','oracle']:
  if tag=='local8':
   m.frame,m.rank,_=geo.local_chart(m.index,8,4,.10);used=np.arange(len(d));cnt=np.array([0,0,0,0])
  else:
   m.rank,m.frame,used=fit(dict(paths=p,rank=r0,x=x,pitch=h),cuts[tag],frame)
   hit=cuts[tag]==1;valid=v[:,0]>=0;cross=cuts['oracle']==1
   cnt=np.array([cross.sum(),(hit&cross).sum(),(valid&~cross).sum(),(hit&~cross).sum()])
  lab,dim,_=infer(m);u=metrics(lab,y,dim,d)
  out[tag]=dim;out[tag+'_lab']=lab
  rows.append(['new' if job in new() else 'prior',k,tag,len(used),(d[used]==2).sum(),((d==2)&(dim==2)).sum(),((d==3)&(dim!=3)).sum(),u['ari_foreground'],*cnt])
 np.savez_compressed(Path('close',fn),**out);print(fn,flush=True);return rows
if __name__=='__main__':
 with mp.Pool(7) as p:rows=p.map(close_one,[j for j in alljobs() if j[0]=='1.50'],chunksize=1)
 a=pd.DataFrame(sum(rows,[]),columns='group seed method used used2 correct2 wrong3 ARI cross TP safe FP'.split());a.to_csv('close.csv',index=False)
 print(a.groupby(['group','method']).mean().round(4).to_string())
