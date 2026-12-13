from base import *
from numpy import sum
import pandas as pd
from waveguide._engine.hd.metrics import metrics
def assess(extra=False):
 rows=[];path=[];vis=[];perpoint=[]
 for f,k in cases()+held():
  fn=name(f,k);file=Path('results',fn)
  if not file.exists():continue
  group=('previous' if (f,k) in cases() else 'held')+('_main' if f in families else '_slab')
  z=dict(np.load(Path('traces',fn)));q=dict(np.load(file))
  methods=['full','plain','step','history','joint','truth_y']
  if extra:
   q.update(dict(np.load(Path('second',fn))));methods+=['reverse','both']
  d=z['d'];y=z['y'];r=z['rank'];near=z['near'];p=z['paths'];n=len(r);a=np.arange(n)
  src=np.repeat(a,16);dst=near.ravel();mixed=d[src]!=d[dst];same=y[src]==y[dst]
  top=(d==2)&(r==3)&(f in ['hd','noisy'])
  key=[group,f,k]
  for m in methods:
   v=z if m=='full' else q;dim=v[m];lab=v[m+'_lab']
   u=metrics(lab,y,dim,d);j=lab[src]==lab[dst];correct=dim==d;base=z['full']==d
   rows.append(key+[m,n,len(z['ids']),u['dim_macro_f1'],u['ari_foreground'],u['line_iou'],j[mixed].mean() if mixed.any() else np.nan,j[same].mean(),sum(~correct),sum(correct&~base),sum(~correct&base),top.sum(),sum(top&correct),sum(d==2),sum((d==2)&correct),sum((d==1)&~correct),sum((d==3)&~correct),sum(~correct&~(q['plain']!=d)),sum(correct&(q['plain']!=d))])
   if m=='full':continue
   cnt=q[m+'_counts'].sum(1);good=q[m+'_tp']
   for label,sel in [('all',a>=0),('1d',d==1),('2d',d==2),('3d',d==3),('over2',top)]:
    vis.append(key+[m,label,cnt[sel].sum(),good[sel].sum(),sum((cnt>0)&sel),sum((q[m+'_rank']==d)&sel&(r!=d)),sum((q[m+'_rank']!=d)&sel&(r==d))])
   cut=q[m+'_cut']
   for tag in ['y','d']:
    true=q['truth_'+tag+'_cut']
    for role,sel in [('all',p[:,0]>=0),('sheet',d[p[:,0]]==2),('solid',d[p[:,0]]==3),('line',d[p[:,0]]==1)]:
     w=true[sel];c=cut[sel];has=w>0
     path.append(key+[m,tag,role,len(w),sum(has),sum(w==1),sum(w>=2),sum((w==1)&(c==1)),sum((w>=2)&(c==w)),sum((c>0)&(c<w)),sum((c>0)&~has),sum((c>w)&has),sum((c==0)&has),sum(c>0)])
 cols='group family seed method'.split()
 out=pd.DataFrame(rows,columns=cols+'n triggered macroF1 ARI lineIoU cross_merge same_retained errors corrected harmed top top_fixed n2 correct2 err1 err3 lost_vs_plain rescued_vs_plain'.split())
 out.to_csv('cases.csv',index=False)
 stat=pd.DataFrame(path,columns=cols+'target role rays departed first later first_hit later_hit premature false_alarm late missed flagged'.split())
 stat.to_csv('rays.csv',index=False)
 ev=pd.DataFrame(vis,columns=cols+'subset pairs good active fixed harmed'.split());ev.to_csv('anchors.csv',index=False)
 for g,key in [('groups',['group','method']),('families',['group','family','method'])]:
  r=out.groupby(key);tbl=r[['macroF1','ARI','lineIoU','cross_merge','same_retained']].mean();tbl['scenes']=r.size()
  tbl=tbl.join(r[['n','triggered','errors','corrected','harmed','top','top_fixed','n2','correct2','err1','err3','lost_vs_plain','rescued_vs_plain']].sum());tbl['recall2']=tbl.correct2/tbl.n2
  tbl.to_csv(g+'.csv')
  pp=stat.groupby(key+['target','role'])[stat.columns[6:].tolist()].sum()
  pp['first_share']=pp['first']/pp.departed;pp['exact']=(pp.first_hit+pp.later_hit)/pp.departed
  pp['later_exact']=pp.later_hit/pp.later;pp['early_or_exact']=pp.exact+pp.premature/pp.departed;pp['false_rate']=pp.false_alarm/(pp.rays-pp.departed)
  pp['precision']=(pp.first_hit+pp.later_hit)/pp.flagged
  pp.to_csv('paths_'+g+'.csv')
  av=ev.groupby(key+['subset'])[['pairs','good','active','fixed','harmed']].sum();av['purity']=av.good/av.pairs;av.to_csv('evidence_'+g+'.csv')
 if len(out):print(len(out))
if __name__=='__main__':assess('--extra' in sys.argv)
