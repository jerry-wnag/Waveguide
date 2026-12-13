from experiment import *
import pandas as pd
def one(job):
 f,k=job;fn=name(f,k);z=dict(np.load(Path('traces',fn)));q=dict(np.load(Path('results',fn)))
 p=z['paths'].astype(int);r=z['rank'];d=z['d'];t=q['truth_y_cut']
 # Permute the extra truncations within same source and same step-only prefix length.
 span=np.where(q['step_cut']>0,q['step_cut']-1,(p>=0).sum(1)-1)
 length=np.where(q['joint_cut']>0,q['joint_cut']-1,(p>=0).sum(1)-1)
 assert (length<=span).all()
 key=p[:,0]*13+span;ix=np.argsort(key,kind='stable');rng=np.random.default_rng(k+818)
 rows=[]
 for rep in range(17):
  if not rep:stop=q['joint_cut']
  else:
   perm=np.empty(len(p),int);perm[ix]=length[np.lexsort((rng.random(len(p)),key))]
   stop=np.where(perm<span,perm+1,q['step_cut'])
   assert np.all(np.where(stop>0,stop-1,(p>=0).sum(1)-1)==perm)
  pred,c,tp=votes(z,stop)
  rows.append([f,k,rep,len(p),np.sum(t>=2),np.sum((t>=2)&(stop==t)),c.sum(),tp.sum(),np.sum(pred!=d),np.sum((pred!=d)&(r==d)),np.sum((pred==d)&(r!=d))])
 return rows
if __name__=='__main__':
 with mp.Pool(4) as pool:a=pool.map(one,[j for j in held() if j[0] in families],chunksize=1)
 df=pd.DataFrame(sum(a,[]),columns='family seed rep paths later hit pairs same errors harmed fixed'.split());df.to_csv('shuffle.csv',index=False)
 b=df.groupby('rep').sum(numeric_only=True).drop(columns='seed');b['later_rate']=b.hit/b.later;b['purity']=b.same/b.pairs;b.to_csv('shuffle_summary.csv')
 print(b.head(1).to_string());print(b.iloc[1:].agg(['min','mean','max']).to_string())
