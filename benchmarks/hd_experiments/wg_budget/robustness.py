from run import *
from score import summary
import pandas as pd
from collections import Counter
def augment(f):
 a=json.loads(f.read_text());seed=int(f.stem.split('_')[1])
 x,y,d=scene(a['family'],seed);o=RobustDistanceOracle();mask=o.seed_mask(geo.Neighborhood(x));y=y[mask];d=d[mask]
 ix=geo.Neighborhood(center_in_normal_space(geo.Neighborhood(x[mask]),4))
 m=md.Waveguide(ix.points,md.Config(max_rank=4,local_neighbors=12,dimension_ratio=.10),index=ix,oracle=o)
 g=adjacency(m,True);out=[]
 for r in a['data']:
  if not(r['auto'] or (r['mixed'] and r['extra'])):continue
  s=r['id'];E=r['sets'];ids=np.array([s]+E['Ball']);h=ix.pitch[s]
  lab=connected_components(g[ids][:,ids],directed=False)[1]
  E['InBall']=ids[1:][lab[1:]==lab[0]]
  assert set(E['Tangent'])<=set(E['InBall'])
  for pop in (['auto'] if r['auto'] else [])+(['mixed'] if r['extra'] and r['mixed'] else []):
   if min(len(E[k]) for k in ['S4','Tangent'])<8:continue
   for k in ['Ball','Geo','GeoCap','Tangent','InBall','Locked','Instant','S4','Cert']:
    v=np.array(E[k],int);rad=np.linalg.norm(ix.points[v]-ix.points[s],axis=1)/h
    c=Counter(d[v].tolist());own=c.pop(d[s],0)
    n,tp,fp,active,A,G,H,G8,H8=summary([own]+list(c.values()))
    out.append([f.stem,pop,s,d[s],m.rank[s],k,n,tp,fp,A,G8,H8,int(A<.5),int(np.any((rad>6)&(y[v]==y[s]))),int(np.any((rad>6)&(y[v]!=y[s])))])
 return out
if __name__=='__main__':
 with mp.Pool(3) as p:res=p.map(augment,sorted(Path('records').glob('*.json')),chunksize=1)
 z=pd.DataFrame(sum(res,[]),columns='case pop seed truth rank method n tp fp A G8 H8 wrong far_correct far_wrong'.split())
 z.to_csv('controls.csv',index=False)
 for name,w in [('all',z),('2d',z[z.truth==2]),('mismatch2d',z[(z.truth==2)&(z['rank']!=2)])]:
  r=w.groupby(['pop','method']).agg(starts=('n','size'),active=('A','count'),ge8=('H8','count'),A=('A','mean'),H8=('H8','mean'),wrong=('wrong','sum'),far_correct=('far_correct','sum'),far_wrong=('far_wrong','sum'))
  print(name,r.round(4).to_string());r.to_csv('controls_'+name+'.csv')
