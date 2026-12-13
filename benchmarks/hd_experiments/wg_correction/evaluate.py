from base import *
import pandas as pd
from waveguide._engine.hd.metrics import metrics
def flip(a,b,t,q):
 c=a==t;v=b==t
 return [int(z[q].sum()) for z in [np.ones_like(c),~c,~v,(~c)&v,c&(~v),(a!=b)&(~c)&(~v),v.astype(int)-c.astype(int)]]
cols='n before_errors after_errors fixed harmed changed_wrong net'.split()
def main():
 stats=[];changes=[];abi=[]
 for f,k in jobs:
  group='original' if k in old else 'new'
  z=dict(np.load(f'raw/{f}_{k}.npz'))
  tags=['static','probe','lines','full']
  if k in fresh and Path(f'variants/{f}_{k}.npz').exists():
   z.update(dict(np.load(f'variants/{f}_{k}.npz')))
   tags+=['local','multi','locked','instant','trace']
  d=z['d'];y=z['y'];mask=z['mask'];t=d[mask];r=z['rank'];a=np.arange(len(t))
  assert (t>0).all()
  src=np.repeat(a,16);dst=z['near'].ravel()
  cross=t[src]!=t[dst];same=y[mask][src]==y[mask][dst]
  subsets=dict(all=t>0,dispute=z['dispute'],mixed=z['mixed'],sample=np.isin(a,z['sample']),auto=np.isin(a,z['auto']),one=t==1,two=t==2,three=t==3,over2=(t==2)&(r==3)&(f!='cross'),sample_over2=(t==2)&(r==3)&(f!='cross')&np.isin(a,z['sample']))
  for name in tags:
   v=z[name];lab=z[name+'_lab']
   flab=np.full(len(d),-1);flab[mask]=lab;fd=np.zeros(len(d),int);fd[mask]=v
   m=metrics(flab,y,fd,d);joined=lab[src]==lab[dst]
   stats.append([group,f,k,name,len(d[d>0]),mask.sum(),m['dim_macro_f1'],m['ari_foreground'],m['line_iou'],joined[cross].mean(),joined[same].mean(),m['clusters'],z[name+'_relay'].item(),(v!=z['full']).sum(),(lab!=z['full_lab']).sum()])
   pairs=[('rank_final',r,v),('rank_pre',r,z[name+'_pre']),('pre_final',z[name+'_pre'],v),('full_final',z['full'],v)]
   if name+'_vote' in z:pairs.append(('rank_vote',r,z[name+'_vote']))
   for stage,b,h in pairs:
    for sub,q in subsets.items():changes.append([group,f,k,name,stage,sub,*flip(b,h,t,q)])
  for before,after in [('static','probe'),('lines','full'),('static','lines'),('probe','full')]:
   abi.append([group,f,k,before,after,(z[before+'_lab']!=z[after+'_lab']).sum(),(z[before]!=z[after]).sum(),*flip(z[before],z[after],t,t>0)])
 u=pd.DataFrame(stats,columns='group family seed method foreground kept macroF1 ARI lineIoU cross_merge same_retained clusters relay dimdiff labeldiff'.split());u.to_csv('by_scene.csv',index=False)
 v=u.groupby(['group','method'])[['macroF1','ARI','lineIoU','cross_merge','same_retained','clusters']].mean()
 v['runs']=u.groupby(['group','method']).size();v.to_csv('outcome.csv');print(v.round(5).to_string())
 a=pd.DataFrame(abi,columns='group family seed before after labeldiff dimdiff'.split()+cols);a.to_csv('ablation.csv',index=False)
 print(a.groupby(['before','after'])[['labeldiff','dimdiff','fixed','harmed']].sum())
 p=pd.DataFrame(changes,columns='group family seed method stage subset'.split()+cols)
 p.to_csv('transitions_by_scene.csv',index=False)
 p.groupby(['group','family','method','stage','subset'])[cols].sum().to_csv('transitions_by_family.csv')
 w=p.groupby(['group','method','stage','subset'])[cols].sum().reset_index();w.to_csv('transitions.csv',index=False)
 print(w.query("subset=='all' and (stage=='rank_final' or stage=='rank_vote')").to_string(index=False))
 print(w.query("subset=='sample_over2' and method in ['full','trace','multi','local','instant','locked'] and stage in ['rank_pre','rank_final','rank_vote']").to_string(index=False))
 print(w.query("subset in ['one','two','three'] and method in ['full','trace'] and stage in ['rank_pre','rank_final','full_final']").to_string(index=False))
if __name__=='__main__':main()
