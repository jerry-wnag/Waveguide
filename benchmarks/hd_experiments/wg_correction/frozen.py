from base import *
class Logged(md.Waveguide):
 def probe(self,seed,**kwargs):
  if seed not in self.memo:self.memo[seed]=super().probe(seed,**kwargs)
  return self.memo[seed]
def audit(job):
 f,k=job;m,x,y,d,mask=prepare(f,k);m.__class__=Logged;m.memo={}
 ix=m.index;near=ix.neighbors[:,:16];truth=d[mask];inst=y[mask]
 mixed=(inst[near]!=inst[:,None]).any(axis=1);rng=np.random.default_rng(k+991)
 def choose(p,n):return rng.choice(p,min(n,len(p)),replace=False)
 sample_ids=choose(np.flatnonzero(mixed&(truth>0)),36)
 out=dict(mask=mask,y=y,d=d,near=near,rank=m.rank,mixed=mixed,sample=sample_ids,
          dispute=(m.rank[near]!=m.rank[:,None]).any(1))
 for tag,p,l in [('static',0,0),('probe',1,0),('lines',0,1),('full',1,1)]:
  lab,dim,ch=infer(m,p,l)
  out[tag+'_lab']=lab;out[tag]=dim;out[tag+'_pre']=ch.dimensions
  out[tag+'_relay']=ch.stats['relay_edges']
  if not l:assert np.array_equal(ch.dimensions,m.rank)
  if tag=='static':
   out['auto']=np.array(m._seeds(connected_components(ch.witnessed)[1]),int)
   out['comp']=connected_components(ch.witnessed)[1]
 p=WaveguideHD(portable=True,smooth=True).fit(x,seed=k)
 assert np.array_equal(p.seed_mask,mask) and np.array_equal(p.labels[mask],out['full_lab']) and np.array_equal(p.dimensions[mask],out['full'])
 if k in old:
  file=Path('../wg_budget/prior',f'{f}_{k}.json')
  if file.exists():
   a=json.loads(file.read_text());assert set(sample_ids)=={r['id'] for r in a['rows'] if r['mixed'] and r['extra']}
   assert sorted(out['auto'])==[r['id'] for r in a['rows'] if r['auto']]
 out['probe_hits']=np.zeros(len(truth),int);out['cert_hits']=np.zeros(len(truth),int)
 for s,(paths,cs,_) in m.memo.items():
  for tag,v in [('probe',paths),('cert',paths[sorted({int(j) for c in cs for j in c.members})])]:
   ids=np.unique(v[v>=0]);out[tag+'_hits'][ids[ids!=s]]+=1
 np.savez_compressed(f'raw/{f}_{k}.npz',**out)
 print(f,k,len(truth),out['dispute'].sum(),out['full_relay'],flush=True)
if __name__=='__main__':
 with mp.Pool(6) as pool:pool.map(audit,jobs,chunksize=1)
