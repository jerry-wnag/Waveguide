import pandas as pd,numpy as np
a=pd.read_csv('points.csv')
st=['S0','S1','S2','S3','FixedFrame','S4','Span','S5','S6','S7','Assign']
p=a[(a.target=='y') & a.G8.notna()].copy()
def select(seq):
 z=p[p.stage.isin(seq)]
 return z[z.groupby(['pop','case','seed']).stage.transform('size')==len(seq)]
z=select(st);w=z.groupby(['pop','stage'])[['G8','H8','A','n','wrong']].mean()
w['count']=z.groupby(['pop','stage']).size()
w.to_csv('common.csv');print(w.loc['mixed'].loc[st].round(5));print(w.loc['auto'].loc[st].round(4))
q=select(['S0','S4','Span','S5','S6']);q=q[q['pop']=='mixed']
print(q.groupby('stage')[['G8','H8','A','wrong']].mean())
print(q.groupby(['family','stage'])[['G8','H8','A']].mean())
t=q.pivot(index=['case','seed'],columns='stage',values=['G8','H8','A'])
for j in ['S0','S4','S5']:
 for col in ['G8','H8','A']:
  diff=t[col].S6-t[col][j];diff2=diff.groupby('case').mean()
  print(j,col,(diff<-1e-10).sum(),(diff>1e-10).sum(),(diff2<-1e-10).sum(),(diff2>1e-10).sum())
print('wrong',q[q.stage=='S6'].wrong.sum())
print(a[(a['pop']=='mixed')&(a.stage=='S4')&(a.target=='y')][['G','H','A','KG','KH','KA']].mean())
print('ray counts',pd.read_csv('rays.csv').query("pop=='mixed' and stage=='S4'").shape)
for pop in ['mixed','auto','clean']:
 b=a[(a['pop']==pop)&(a.target=='y')]
 for s in ['S4','S6']:
  print(pop,s,b[b.stage==s][['n','G','H','A','KG','KH','KA','wrong']].mean().round(4).tolist())
print('mixed dim')
print(pd.read_csv('paired.csv').query("target=='d' and pop=='mixed' and chain=='S0-S4-S5-S6'"))
z=a[(a['pop']=='mixed')&(a.target=='y')&(a.stage=='S6')&(a.wrong==1)]
z.to_csv('wrong.csv',index=False);assert len(z)==35
print('by family',z.groupby('family').size())
r=pd.read_csv('rays.csv').query("pop=='mixed' and stage=='S4'")
print(r.groupby(['case','seed']).ngroups)
