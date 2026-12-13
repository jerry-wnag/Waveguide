import os,sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
sys.path.insert(0,'../wg')
import numpy as np,importlib,inspect,textwrap,json,multiprocessing as mp
from pathlib import Path
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from waveguide import WaveguideHD
from waveguide._engine.hd import model as md,geometry as geo
from waveguide._engine.hd.merge import PrincipalAngleMerger
from waveguide._engine.hd.pipeline import center_in_normal_space
from waveguide._engine.hd.oracle import RobustDistanceOracle
sample=importlib.import_module('examples.02_hd_50d_attractors').sample
def change(fun,old,new):
 s=textwrap.dedent(inspect.getsource(fun));assert s.count(old)==1
 d=dict(vars(md));exec(s.replace(old,new),d);return d[fun.__name__]
instant=change(md.Waveguide.trace,'unit(.66 * direction[rows] + .34 * observed)','observed')
locked=change(md.Waveguide.trace,'if t >= 2:', 'if False:')
logged=change(md.Waveguide.probe,'found, stats = certify_cliques','self.log_edges(slots[spans],origin,q[spans],epsilon,support)\n        found, stats = certify_cliques')
class Audit(md.Waveguide):
 def log_edges(self,slots,origin,q,eps,support):
  graph,_=geo.certify_edges(self.x,origin,q,eps,cache=support,support=self.oracle.supports)
  self.ch.update(slots[graph.any(1)])
  self.sp.update(slots)
def scene(family,seed):
 if family!='cross':
  return sample(seed,50,.3,.30 if family=='hd' else .60)[:3]
 rng=np.random.default_rng(seed)
 u=np.indices((23,23)).reshape(2,-1).T-11+rng.uniform(-.18,.18,(529,2))
 a=np.c_[u,np.zeros(len(u))]
 b=np.c_[u[:,1]+.32,np.zeros(len(u)),u[:,0]+.25]
 v=np.linspace(-14,14,83);c=np.c_[.25*v,v,.8*v]
 x=np.vstack([a,b,c]);y=np.repeat([0,1,2],[529,529,83]);d=np.where(y==2,1,2)
 x=x@np.linalg.qr(rng.normal(size=(12,3)))[0].T+rng.normal(0,.12/np.sqrt(12),(len(x),12))
 ix=rng.permutation(len(x));return x[ix],y[ix],d[ix]
def run(job):
 family,seed=job;out=Path('out',f'{family}_{seed}.json')
 x,y,d=scene(family,seed)
 o=RobustDistanceOracle();mask=o.seed_mask(geo.Neighborhood(x));orig=np.flatnonzero(mask)
 ix=geo.Neighborhood(center_in_normal_space(geo.Neighborhood(x[mask]),4))
 m=Audit(ix.points,md.Config(max_rank=4,local_neighbors=12,dimension_ratio=.10),index=ix,oracle=o)
 n=len(orig);left=np.repeat(np.arange(n),16);right=ix.neighbors[:,:16].ravel()
 ok=m.members(left,right,2.45)[0];g=csr_matrix((np.ones(ok.sum()),(left[ok],right[ok])),shape=(n,n));g=g.maximum(g.T)
 roots=m._seeds(connected_components(g,directed=False)[1])
 ch=m.readout(reciprocal_relay=True,line_continuation=True)
 lab,dim=PrincipalAngleMerger().merge(ch,ix)
 official=WaveguideHD(portable=True,smooth=True).fit(x,seed=seed)
 assert np.array_equal(mask,official.seed_mask) and np.array_equal(lab,official.labels[mask]) and np.array_equal(dim,official.dimensions[mask])
 y=y[mask];d=d[mask]
 mixed=(y[ix.neighbors[:,:16]]!=y[:,None]).any(1)
 rng=np.random.default_rng(seed+991)
 def choose(p,k):return list(rng.choice(p,min(k,len(p)),replace=False))
 extra=choose(np.flatnonzero(mixed&(d>0)),36)+choose(np.flatnonzero(~mixed&(d>0)),12)
 rows=[]
 for s in sorted(set(roots+extra)):
  if d[s]==0:continue
  m.ch=set();m.sp=set()
  paths,cs,stats=logged(m,s)
  def anchors(P):return set(P[P>=0].tolist())-{int(s)}
  active=set(int(j) for cert in cs for j in cert.members)
  def rays(ids):return anchors(paths[sorted(ids)]) if ids else set()
  near=ix.neighbors[s,:16]
  E={'S0':set(near),'S1':set(g[s].indices),'S2':anchors(locked(m,s)[0]),'S3':anchors(instant(m,s)[0]),'S4':anchors(paths),'Span':rays(m.sp),'S5':rays(m.ch),'S6':rays(active),'S7':set(ch.witnessed[s].indices),'Assign':set(near[lab[near]==lab[s]])}
  assert E['S6']<=E['S5']<=E['Span']<=E['S4']
  if s in roots:
   P,C,_=m.probe(s);assert np.array_equal(P,paths) and [c.members.tolist() for c in C]==[c.members.tolist() for c in cs]
  rows.append(dict(id=int(s),auto=s in roots,extra=s in extra,mixed=bool(mixed[s]),sets={k:sorted(map(int,v)) for k,v in E.items()}))
 obj=dict(case=out.stem,family=family,orig=orig.tolist(),y=y.tolist(),d=d.tolist(),rows=rows,relays=int(ch.stats['relay_edges']),nroots=len(roots))
 out.write_text(json.dumps(obj));print(out,len(rows),flush=True)
if __name__=='__main__':
 jobs=[(f,s) for f in ['hd','cross','noisy'] for s in [60217,60223,60251,92701,92702,92703,92704,92705,92706]]
 with mp.Pool(5) as p:p.map(run,jobs,chunksize=1)
