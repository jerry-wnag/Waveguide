from base import *
from scipy.sparse.csgraph import dijkstra
def graph(m):
 n=len(m.x);i=np.repeat(np.arange(n),16);j=m.index.neighbors[:,:16].ravel()
 g=csr_matrix((np.linalg.norm(m.x[i]-m.x[j],axis=1),(i,j)),shape=(n,n))
 return g.maximum(g.T)
def vote(m,ids,observed):
 n=len(m.rank);ix=m.index;g=graph(m);out={};old=m.rank.copy()
 names=['local','multi','trace','locked','instant']
 counts={name:np.zeros((n,5),int) for name in names}
 for s in ids:
  h=ix.pitch[s]
  d=dijkstra(g,indices=s,limit=8*h)
  E={'local':ix.neighbors[s,:16],'multi':np.flatnonzero((d>0)&np.isfinite(d))}
  for tag,fun in [('trace',md.Waveguide.trace),('locked',locked),('instant',instant)]:
   paths=fun(m,s)[0];z=np.unique(paths[paths>=0]);z=z[z!=s]
   E[tag]=z[np.linalg.norm(m.x[z]-m.x[s],axis=1)<=8*h]
  for tag,v in E.items():
   counts[tag][s]=np.bincount(old[v],minlength=5)
 for tag,v in counts.items():
  out[tag+'_counts']=v
  out[tag+'_vote']=np.where(v.max(1)*2>v.sum(1),v.argmax(1),old)
 for tag in ['local','multi','trace','instant','locked']:
  m.rank=out[tag+'_vote'].copy()
  lab,dim,ch=infer(m)
  out[tag+'_lab']=lab;out[tag]=dim;out[tag+'_pre']=ch.dimensions
  out[tag+'_relay']=ch.stats['relay_edges']
 m.rank=old
 return out
def experiment(job):
 f,k=job;file=Path('variants',f'{f}_{k}.npz')
 if file.exists():return
 m,*_=prepare(f,k)
 ids=np.flatnonzero((m.rank[m.index.neighbors[:,:16]]!=m.rank[:,None]).any(1))
 out=vote(m,ids,None)
 np.savez_compressed(file,**out)
 print(job,len(ids),flush=True)
if __name__=='__main__':
 with mp.Pool(6) as pool:pool.map(experiment,[j for j in jobs if j[1] in fresh],chunksize=1)
