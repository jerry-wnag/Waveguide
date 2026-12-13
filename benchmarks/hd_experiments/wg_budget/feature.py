from run import *
def make(f):
 a=json.loads(f.read_text());seed=int(f.stem.split('_')[1])
 x,y,d=scene(a['family'],seed);o=RobustDistanceOracle();mask=o.seed_mask(geo.Neighborhood(x));y=y[mask];d=d[mask]
 ix=geo.Neighborhood(center_in_normal_space(geo.Neighborhood(x[mask]),4))
 m=md.Waveguide(ix.points,md.Config(max_rank=4,local_neighbors=12,dimension_ratio=.10),index=ix,oracle=o)
 g=adjacency(m,True);ng=adjacency(m,False)
 u=[]
 for r in a['data']:
  if not r['extra'] or not r['mixed']:continue
  s=r['id'];E=r['sets'];ids=np.array(E['Ball']);h=ix.pitch[s];D=dijkstra(g,indices=s)/h
  assert set(ids[D[ids]<=8])==set(E['Tangent'])
  dd=dijkstra(ng,indices=s)/h
  v=(ix.points[ids]-ix.points[s]);v/=np.linalg.norm(v,axis=1)[:,None]
  def residual(idx):
   proj=np.einsum('ni,nij->nj',v,m.frame[idx])
   return np.sqrt(np.maximum(0,1-((proj**2)*(np.arange(4)<m.rank[idx,None])).sum(1)))
  src=np.full(len(ids),s);_,cos,off=m.members(src,ids,2.45)
  z=np.column_stack([r['dist'],np.minimum(12,D[ids]),np.minimum(12,dd[ids]),D[ids]<=8,m.rank[src],m.rank[ids],m.rank[src]==m.rank[ids],cos,off,residual(src),residual(ids),ix.pitch[ids]/h,np.isin(ids,E['S4']),np.isin(ids,E['Cert']),np.isin(ids,E['Instant']),np.isin(ids,E['Locked']),np.full(len(ids),s),y[ids]==y[s],d[ids]==d[s]])
  u.append(z)
 np.savez_compressed(Path('feat',f.stem+'.npz'),a=np.vstack(u).astype('f'))
if __name__=='__main__':
 with mp.Pool(4) as p:p.map(make,sorted(Path('records').glob('*.json')),chunksize=1)
