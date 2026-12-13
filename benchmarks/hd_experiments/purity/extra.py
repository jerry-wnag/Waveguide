from collect import *
def runextra(f):
 a=json.loads(f.read_text());seed=int(f.stem.split('_')[1]);x,y,d=scene(a['family'],seed)
 o=RobustDistanceOracle();mask=o.seed_mask(geo.Neighborhood(x))
 ix=geo.Neighborhood(center_in_normal_space(geo.Neighborhood(x[mask]),4))
 m=Audit(ix.points,md.Config(max_rank=4,local_neighbors=12,dimension_ratio=.10),index=ix,oracle=o)
 assert a['orig']==np.flatnonzero(mask).tolist()
 data={}
 for r in a['rows']:
  s=r['id'];P=[locked(m,s)[0],instant(m,s)[0],m.trace(s,False)[0],m.trace(s)[0]]
  assert sorted(set(P[-1][P[-1]>=0].tolist())-{s})==r['sets']['S4']
  fixed=sorted(set(P[2][P[2]>=0].tolist())-{s})
  n=max([len(fixed)]+[len(t) for t in r['sets'].values()])
  sortedids=np.argsort(np.linalg.norm(m.x-m.x[s],axis=1))[1:n+1]
  data[s]=dict(fixed=fixed,neighbors=sortedids.tolist(),rays=[[[int(j) for j in line[1:] if j>=0] for line in path] for path in P])
 Path('extra',f.name).write_text(json.dumps(data));print(f,flush=True)
if __name__=='__main__':
 with mp.Pool(4) as p:p.map(runextra,sorted(Path('out').glob('*.json')),chunksize=1)
