from base import *
from variants import graph
from scipy.sparse.csgraph import dijkstra
import pandas as pd
def replay(job):
 f,k=job;p=np.load(f'raw/{f}_{k}.npz');m,*_=prepare(f,k);ix=m.index;g=graph(m)
 t=p['d'][p['mask']];r=m.rank
 assert np.array_equal(r,p['rank'])
 out=[]
 for s in p['sample']:
  h=ix.pitch[s];d=dijkstra(g,indices=s,limit=8*h)
  E={'local':ix.neighbors[s,:16],'multi':np.flatnonzero((d>0)&np.isfinite(d))}
  a,c,_=m.probe(s)
  for tag,paths in [('trace',a),('cert',a[sorted({int(j) for cert in c for j in cert.members})]),('locked',locked(m,s)[0]),('instant',instant(m,s)[0])]:
   z=np.unique(paths[paths>=0]);z=z[z!=s];E[tag]=z[np.linalg.norm(m.x[z]-m.x[s],axis=1)<=8*h]
  file=Path('../wg_budget/records',f'{f}_{k}.json')
  if file.exists():
   oldsets=next(z['sets'] for z in json.loads(file.read_text())['data'] if z['id']==s)
   for a,b in [('trace','S4'),('multi','Geo'),('cert','Cert')]:assert set(E[a])==set(oldsets[b])
  for tag,v in E.items():
   obs=np.bincount(r[v],minlength=5);true=np.bincount(t[v],minlength=5)
   def rule(count):return count.argmax() if 2*count.max()>count.sum() else r[s]
   out.append([f,k,s,tag,t[s],r[s],p['full'][s],s in p['auto'],p['probe_hits'][s],p['cert_hits'][s],p['dispute'][s],len(v),true[t[s]],obs[t[s]],rule(true),rule(obs)])
 return out
if __name__=='__main__':
 with mp.Pool(4) as pool:q=pool.map(replay,[j for j in jobs if j[1] in old],chunksize=1)
 df=pd.DataFrame(sum(q,[]),columns='family scene point method truth rank full auto probe_hits cert_hits dispute n true_count estimated_count ideal vote'.split())
 df.to_csv('previous.csv',index=False)
