from base import *
import pandas as pd
def verify():
 tot=0;details=[]
 for f,k in jobs:
  z=dict(np.load(f'raw/{f}_{k}.npz'));t=z['d'][z['mask']];tot+=len(t)
  assert not z['full_relay'] and not z['probe_relay']
  for suf in ['','_pre','_lab']:
   assert np.array_equal(z['lines'+suf],z['full'+suf]) and np.array_equal(z['static'+suf],z['probe'+suf])
  if k in fresh:
   w=dict(np.load(f'variants/{f}_{k}.npz'))
   for name in ['local','multi','trace','instant','locked']:
    c=w[name+'_counts']
    assert np.array_equal(w[name+'_vote'],np.where(c.max(1)*2>c.sum(1),c.argmax(1),z['rank']))
    assert (w[name+'_vote'][~z['dispute']]==z['rank'][~z['dispute']]).all()
    assert (c.sum(1)[~z['dispute']]==0).all()
   continue
  if f=='cross':continue
  m,*_=prepare(f,k)
  _,a,ch=infer(m,False,True)
  assert np.array_equal(a,z['full'])
  comp=connected_components(ch.witnessed)[1];size=np.bincount(comp)[comp]
  for s in z['sample']:
   if t[s]==2 and z['rank'][s]==3:
    details.append([f,k,s,s in z['auto'],z['probe_hits'][s],z['static'][s],ch.dimensions[s],size[s],a[s]])
 b=pd.DataFrame(details,columns='family seed point auto other_probes static premerge component_size final'.split())
 assert len(b)==123 and (b.final==2).sum()==7
 assert (b[b.final==2].component_size<7).all()
 print('retained',tot);print(b[b.final==2]);b.to_csv('original123.csv',index=False)
 a=pd.read_csv('by_scene.csv');u=a.query("group=='new'")
 assert len(u)==243
 c=pd.read_csv('extra_by_scene.csv')
 assert len(c)==216
 for n in ['full','trace','multi']:
  v=c[(c.group=='new')&(c.method==n)].sort_values(['family','seed'])
  b=u[u.method==n].sort_values(['family','seed'])
  assert np.allclose(b[['macroF1','ARI','cross_merge']],v[['macroF1','ARI','cross_merge']])
 u.groupby(['family','method'])[['macroF1','ARI','lineIoU','cross_merge','same_retained']].mean().to_csv('by_family.csv')
 c.groupby(['group','family','method'])[['macroF1','ARI','cross_merge','recall2','recall3','dispute']].mean().to_csv('extra_family.csv')
 print('OK')
if __name__=='__main__':verify()
