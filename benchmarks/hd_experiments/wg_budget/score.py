import numpy as np,pandas as pd,json,math,functools
from pathlib import Path
from collections import Counter
@functools.lru_cache(None)
def metric(counts,k):
 n=sum(counts);p=[v/n for v in counts];g=1-sum(t*t for t in p);h=-sum(t*math.log2(t) for t in p)
 if k==0 or n==k:return g,h
 if k>n:return np.nan,np.nan
 hk=0
 for v in counts:
  for j in range(max(1,k+v-n),min(k,v)+1):
   hk-=math.comb(v,j)*math.comb(n-v,k-j)/math.comb(n,k)*(j/k)*math.log2(j/k)
 return g*(k-1)*n/(k*(n-1)),hk
def summary(v):
 n=sum(v)
 if n==0:return (0,0,0,0,np.nan,np.nan,np.nan,np.nan,np.nan)
 g,h=metric(tuple(sorted(x for x in v if x)),0)
 g8,h8=metric(tuple(sorted(x for x in v if x)),8)
 return (n,v[0],n-v[0],1,v[0]/n,g,h,g8,h8)
def score():
 rows=[];time=[];new=[]
 for f in sorted(Path('records').glob('*.json')):
  a=json.loads(f.read_text());y=np.array(a['y']);d=np.array(a['d'])
  for r in a['data']:
   s=r['id'];E=r['sets'];dist=np.full(len(y),np.inf);dist[E['Ball']]=r['dist']
   for pop in (['auto'] if r['auto'] else [])+(['mixed' if r['mixed'] else 'clean'] if r['extra'] else []):
    base=dict(case=f.stem,family=a['family'],seed=s,pop=pop,dim=d[s])
    for target in ['y','d']:
     t=y if target=='y' else d
     for name,v in E.items():
      ids=np.asarray(v,int);z=t[ids];same=z==t[s];rad=dist[ids]
      for j in range(5):
       keep=(rad>2*j)&(rad<=2*j+2) if j<4 else (rad<=8)
       yy=z[keep];cnt=Counter(yy.tolist());own=cnt.pop(t[s],0)
       n,tp,fp,active,A,G,H,G8,H8=summary([own]+list(cnt.values()))
       rows.append((f.stem,a['family'],s,pop,d[s],target,name,j,n,tp,fp,active,A,G,H,G8,H8))
      if target=='y' and name in r['ms']:
       time.append(dict(**base,method=name,us=1000*np.median(r['ms'][name]),setup=a['prep']['Tangent' if name!='Geo' else 'Geo'] if name!='Ball' else 0,slots=r['cost'].get(name,r['slots'] if name=='S4' else np.nan),tp=int(same.sum()),fp=int((~same).sum()),n=len(v),far=max(rad[same],default=0.)))
    for name in ['S4','Cert','Instant','Locked']:
     for mode,C in [('new',set(E[name])-set(E['Tangent'])),('shared',set(E[name])&set(E['Tangent'])),('static_only',set(E['Tangent'])-set(E[name]))]:
      tp=sum(y[i]==y[s] for i in C)
      new.append(dict(**base,method=name,set=mode,n=len(C),tp=tp,fp=len(C)-tp))
 z=pd.DataFrame(rows,columns='case family seed pop dim target method ring n tp fp active A G H G8 H8'.split())
 z.to_csv('points.csv.gz',index=False);t=pd.DataFrame(time);t.to_csv('times.csv',index=False)
 e=pd.DataFrame(new);e.to_csv('exclusive.csv',index=False)
 return z,t,e
if __name__=='__main__':score()
