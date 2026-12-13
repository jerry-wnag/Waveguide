from collect import *
from scipy.sparse.csgraph import dijkstra
from time import process_time_ns as clock
class Count(RobustDistanceOracle):
 def advance(self,r):
  self.slots+=r.valid.size
  return super().advance(r)
def adjacency(m,gate):
 ix=m.index;n=len(m.x);i=np.repeat(np.arange(n),16);j=ix.neighbors[:,:16].ravel()
 if gate:
  valid=m.members(i,j,2.45)[0];i=i[valid];j=j[valid]
 g=csr_matrix((np.linalg.norm(m.x[i]-m.x[j],axis=1),(i,j)),shape=(n,n))
 return g.maximum(g.T).tocsr()
def solve(f):
 a=json.loads(f.read_text());seed=int(f.stem.split('_')[1])
 x,y,d=scene(a['family'],seed);o=Count();mask=o.seed_mask(geo.Neighborhood(x))
 assert a['orig']==np.flatnonzero(mask).tolist() and a['y']==y[mask].tolist()
 ix=geo.Neighborhood(center_in_normal_space(geo.Neighborhood(x[mask]),4))
 m=md.Waveguide(ix.points,md.Config(max_rank=4,local_neighbors=12,dimension_ratio=.10),index=ix,oracle=o)
 gs={};prep={}
 for name,gate in [('Tangent',True),('Geo',False)]:
  times=[]
  for _ in range(3):
   t=clock();g=adjacency(m,gate);times.append(clock()-t)
  gs[name]=g;prep[name]=np.median(times)*1e-6
 assert m._seeds(connected_components(gs['Tangent'],directed=False)[1])==[r['id'] for r in a['rows'] if r['auto']] or sorted(m._seeds(connected_components(gs['Tangent'],directed=False)[1]))==[r['id'] for r in a['rows'] if r['auto']]
 rng=np.random.default_rng(seed+43);data=[]
 for row in a['rows']:
  s=row['id'];h=ix.pitch[s];x=m.x
  assert sorted(gs['Tangent'][s].indices.tolist())==row['sets']['S1']
  def radii(ids):
   return np.linalg.norm(x[ids]-x[s],axis=1)/h
  def retrieve(name):
   if name in gs:
    dist=dijkstra(gs[name],indices=s,limit=8*h)
    ids=np.flatnonzero((dist>0)&np.isfinite(dist))
    return ids[np.argsort(dist[ids],kind='stable')]
   if name=='Ball':
    dist=np.linalg.norm(x-x[s],axis=1)
    return np.flatnonzero((dist>0)&(dist<=8*h))
   if name=='Cert':
    p,C,_=m.probe(s);active=sorted({int(i) for c in C for i in c.members});p=p[active]
   elif name=='Instant':p=instant(m,s)[0]
   elif name=='Locked':p=locked(m,s)[0]
   elif name=='S4':p=m.trace(s)[0]
   ids=np.unique(p[p>=0]);ids=ids[ids!=s]
   return ids[radii(ids)<=8]
  names=['Tangent','Geo','Ball','S4','Cert','Instant','Locked']
  ms={name:[] for name in names};E={}
  for rep in range(3):
   for name in rng.permutation(names):
    if rep and name in ['Instant','Locked']:continue
    o.slots=0;t=clock();ids=retrieve(name);ms[name].append((clock()-t)*1e-6)
    if name=='S4':slots=o.slots
    if rep:assert np.array_equal(ids,E[name])
    E[name]=ids
  for name,old in [('S4','S4'),('Cert','S6'),('Instant','S3'),('Locked','S2')]:
   z=np.array(row['sets'][old],int)
   assert np.array_equal(E[name],z[radii(z)<=8])
  cost={}
  for name,g in gs.items():
   ids=E[name];deg=np.diff(g.indptr);used=np.cumsum(deg[np.r_[s,ids]])[:-1]
   E[name+'Cap']=ids[used<=slots]
   cost[name]=int(deg[np.r_[s,ids]].sum())
  r=np.linalg.norm(x-x[s],axis=1)/h
  assert all(set(v)<=set(E['Ball']) for v in E.values())
  data.append(dict(id=s,auto=row['auto'],extra=row['extra'],mixed=row['mixed'],slots=slots,cost=cost,ms=ms,sets={k:v.tolist() for k,v in E.items()},dist=r[E['Ball']].round(10).tolist()))
 Path('records',f.name).write_text(json.dumps(dict(case=f.stem,family=a['family'],y=a['y'],d=a['d'],data=data,prep=prep),separators=(',',':')))
 print(f,flush=True)
if __name__=='__main__':
 with mp.Pool(4) as p:p.map(solve,sorted(Path('prior').glob('*json')),chunksize=1)
