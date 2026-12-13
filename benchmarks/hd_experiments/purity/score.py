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
def score(ids,y,s):
 c=Counter(y[j] for j in ids);counts=tuple(sorted(c.values()));n=len(ids)
 if not n:return {}
 g,h=metric(counts,0);g8,h8=metric(counts,8)
 return dict(G=g,H=h,A=c[y[s]]/n,G8=g8,H8=h8,wrong=int(len(c)==1 and not c[y[s]]))
rows=[];rays=[];stats=[]
for f in sorted(Path('out').glob('*json')):
 a=json.loads(f.read_text());data=json.loads(Path('extra',f.name).read_text())
 stats.append(dict(case=f.stem,roots=a['nroots'],relays=a['relays']))
 for r in a['rows']:
  s=r['id'];e=data[str(s)];sets=r['sets'];sets['FixedFrame']=e['fixed']
  for pop in (['auto'] if r['auto'] else [])+(['mixed' if r['mixed'] else 'clean'] if r['extra'] else []):
   base=dict(case=f.stem,family=a['family'],seed=s,pop=pop,mixed=r['mixed'])
   for key in ['y','d']:
    y=a[key]
    if key=='d' and a['family']!='cross':continue
    for stage,ids in sets.items():
     q=score(ids,y,s);k=score(e['neighbors'][:len(ids)],y,s)
     rows.append(dict(**base,target=key,stage=stage,n=len(ids),**q,**{'K'+j:v for j,v in k.items() if j in ['G','H','A']}))
    if key!='y':continue
    for paths in zip(*e['rays']):
     m=min(map(len,paths))
     if m<3:continue
     for stage,p in zip(['S2','S3','FixedFrame','S4'],paths):
      rays.append(dict(**base,stage=stage,n=m,**score(p[:m],y,s)))
a=pd.DataFrame(rows);a.to_csv('points.csv',index=False)
pd.DataFrame(stats).to_csv('stats.csv',index=False)
st=['S0','S1','S2','S3','FixedFrame','S4','Span','S5','S6','S7','Assign']
def summary(b):
 g=b.groupby(['pop','stage'],sort=False);z=g[['G','H','A','n','KG','KH','KA','wrong']].mean()
 z['N']=g.size();z['active']=g.G.count();z['eligible8']=g.G8.count();return z
u=a[a.target=='y'];summary(u).to_csv('overall.csv')
a.groupby(['family','target','pop','stage'])[['n','G','H','A','KG','KH','KA','wrong']].mean().to_csv('family.csv')
R=pd.DataFrame(rays);R.to_csv('rays.csv',index=False)
g=R.groupby(['pop','case','seed','stage'])[['G','H','A']].mean().groupby(['pop','stage']).mean();g.to_csv('ray_avg.csv')
comparisons=[]
for (target,pop),b in a.groupby(['target','pop']):
 for seq in [['S0','S4','S5','S6'],['S0','S2','S3','FixedFrame','S4'],['S4','S5'],['S5','S6'],['S0','S1','S7'],['S0','Assign'],['S0','S4'],['S0','S6']]:
  q=b[b.stage.isin(seq)&b.G8.notna()].copy()
  q=q[q.groupby(['case','seed']).stage.transform('size')==len(seq)]
  for stage in seq:
   z=q[q.stage==stage]
   comparisons.append(dict(target=target,pop=pop,chain='-'.join(seq),stage=stage,N=len(z),**z[['G8','H8','A']].mean().to_dict()))
pd.DataFrame(comparisons).to_csv('paired.csv',index=False)
print(summary(u).round(4).to_string());print(g.round(4));print(pd.DataFrame(stats).sum(numeric_only=True))
