from finalize import *
from waveguide._engine.hd.metrics import metrics
import pandas as pd
def stats():
 rays=[];timeline=[];rows=[];cyc=[]
 for f,k in alljobs():
  fn=name(f,k);z=dict(np.load(Path('runs',fn)))
  group=('new' if (f,k) in new() else 'prior')+('_main' if f in families else '_slab')
  header=[group,f,k];p=z['paths'].astype(int);b=z['rear'].astype(int);d=z['d'];y=z['y'];r0=z['r0']
  s=p[:,0];a=p[:,1];valid=a>=0;ok=z['support'];y_cross=(y[s]!=y[a])&valid
  for target,t in [('instance',y),('dimension',d)]:
   cross=(t[s]!=t[a])&valid;safe=valid&~cross
   contam=ok&((t[b[:,1]]!=t[s])|(t[b[:,2]]!=t[s]))
   for tag in ['joint','back','strict']:
    stop=z[tag+'_cut']==1
    rays.append(header+[target,tag,valid.sum(),cross.sum(),(ok&valid).sum(),(ok&cross).sum(),(contam&valid).sum(),(stop&cross).sum(),(stop&safe).sum(),(safe&~stop).sum(),(cross&~stop).sum()])
  for tag in methods:
   u=z[tag];matches={};begin=-1;period=0
   for j,c in enumerate(u):
    key=c.tobytes()
    if key in matches:
     begin=matches[key];period=j-begin;break
    matches[key]=j
   cyc.append(header+[tag,begin,period,int((np.ptp(u[-period:],axis=0)>0).sum()) if period else -1,int(((u[-1]!=u[-2])).sum()),int(np.sum(((u[:-1]!=u[1:]).sum(axis=0)>1)))])
   for j,c in enumerate(u):
    v=u[max(j-1,0)]
    timeline.append(header+[tag,j,len(c),np.sum(c!=d),np.sum(v!=c),np.sum((c==d)&(v!=d)),np.sum((c!=d)&(v==d)),np.sum((c!=d)&(d==1)),np.sum((c!=d)&(d==2)),np.sum((c!=d)&(d==3)),z[tag+'_active'][j-1] if j else 0])
  file=Path('outputs',fn)
  if not file.exists():continue
  q=dict(np.load(file));tags=['full']+[m+str(j) for m in methods for j in [1,2,3,8]]
  if Path('geo',fn).exists():
   q.update(dict(np.load(Path('geo',fn))));tags+=['geo1','geo2','geo3','geo_back']
  i=np.repeat(np.arange(len(d)),16);j=z['near'].ravel();w=d[i]!=d[j];same=y[i]==y[j];is2=(d==2);over=is2&(r0==3)&(f in ['hd','noisy'])
  stat={}
  for tag in tags:
   v=q[tag];lab=q[tag+'_lab'];correct=v==d;key=v.tobytes()+lab.tobytes()
   if key not in stat:stat[key]=metrics(lab,y,v,d)
   u=stat[key];joined=lab[i]==lab[j]
   row=header+[tag,u['dim_macro_f1'],u['ari_foreground'],u['line_iou'],joined[w].mean() if w.any() else np.nan,joined[same].mean(),len(v),np.sum(~correct),np.sum(~correct&(d==1)),np.sum(~correct&(d==2)),np.sum(~correct&(d==3)),sum(is2),sum(over),sum(over&correct)]
   for a in ['full','joint1','joint2']:
    base=q[a]==d;row.extend([np.sum(correct&~base),np.sum(~correct&base)])
   rows.append(row)
 tab=pd.DataFrame(rows,columns='group family seed method F1 ARI lineIoU merge keep n errors err1 err2 err3 n2 over2 fixed2 fixed_full lost_full fixed_j1 lost_j1 fixed_j2 lost_j2'.split())
 path=pd.DataFrame(rays,columns='group family seed target method n cross supported cross_supported contaminated TP FP TN FN'.split())
 traj=pd.DataFrame(timeline,columns='group family seed method turn n errors changes fixed harmed err1 err2 err3 active'.split())
 cycle=pd.DataFrame(cyc,columns='group family seed method begin period oscillating last_changes repeated_changes'.split())
 for t,filename in [(tab,'cases'),(path,'first_steps'),(traj,'timeline'),(cycle,'convergence')]:t.to_csv(filename+'.csv',index=False)
 for label,keys in [('summary',['group','method']),('families',['group','family','method'])]:
  st=tab.groupby(keys);b=st[tab.columns[4:9].tolist()].mean().join(st[tab.columns[9:].tolist()].sum());b['scenes']=st.size();b['recall2']=1-b.err2/b.n2
  b.to_csv(label+'.csv')
  pp=path.groupby(keys+['target'])[path.columns[5:].tolist()].sum();pp['recall']=pp.TP/pp.cross;pp['false_rate']=pp.FP/(pp.FP+pp.TN);pp['precision']=pp.TP/(pp.TP+pp.FP);pp['coverage']=pp.supported/pp.n;pp['pollution']=pp.contaminated/pp.supported
  pp.to_csv('first_'+label+'.csv')
  traj.groupby(keys+['turn'])[traj.columns[5:].tolist()].sum().to_csv('rounds_'+label+'.csv')
 print(len(tab),len(path),len(traj))
if __name__=='__main__':stats()
