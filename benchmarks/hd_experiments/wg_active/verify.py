from schedule import *
def main():
 a=pd.read_csv('cases.csv',dtype={'family':str});d=pd.read_csv('live.csv',dtype={'family':str})
 assert len(a)==320 and len(d)==48
 t=d[d.seed==371101].pivot(index='family',columns='method',values='cpu_ms')
 t['ratio']=t['all']/t.active;print(t.round(2).to_string());print('sum ms ratio',t['all'].sum(),t.active.sum(),t['all'].sum()/t.active.sum(),t.ratio.median())
 print('nonzero ratio',t.drop(index='1.50')['all'].sum()/t.drop(index='1.50').active.sum())
 print(a.pivot(index=['family','seed'],columns='method',values='errors').apply(lambda x:x-x.active,axis=1).agg([lambda x:sum(x>0),lambda x:sum(x<0),lambda x:sum(x==0)]).to_string())
 print('wave',d[d.method=='active'].waves.value_counts())
 for f,k in jobs_all():
  fn=name(f,k);z=dict(np.load(Path('cache',fn)));p=dict(np.load(Path('pred',fn)));n=len(z['r0'])
  assert np.array_equal(p['wave']>0,p['active_sel'])
  r=z['r0'].copy()
  for i in range(1,p['wave'].max()+1):
   take=(p['wave']==i);unseen=(p['wave']>=i)|(p['wave']==0)
   assert np.array_equal(take,trigger(r,z['near'])&unseen);r[take]=z['r1'][take]
  assert not np.any(trigger(r,z['near'])&(p['wave']==0))
  for mode in ['boundary','scale']+['random'+str(j) for j in range(5)]:
   assert np.all(p[mode+'_sel'][p['first_sel']]) and np.sum(p[mode+'_sel'])==np.sum(p['active_sel'])
  for mode in (['active','all'] if k==371101 else ['active']):
   q=np.load(Path('live',mode+'_'+fn))
   assert np.array_equal(q['lab'],p[mode+'_lab']) and np.array_equal(q['dim'],p[mode+'_dim'])
  if np.any(p['active_dim']!=p['all_dim']):
   for s in np.flatnonzero(p['active_dim']!=p['all_dim']):
    print(fn,s,z['truth'][s],p['wave'][s],r[s],p['active_dim'][s],p['all_dim'][s],r[z['near'][s]])
 print('OK')
if __name__=='__main__':main()
