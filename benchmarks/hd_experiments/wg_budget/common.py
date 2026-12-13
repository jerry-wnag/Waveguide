import pandas as pd
p=pd.read_csv('points.csv.gz')
q=p[(p.ring==4)&(p['pop']=='mixed')&(p.method.isin(['Geo','Tangent','TangentCap','S4','Locked','Instant']))&(p.n>=8)]
q=q[q.groupby(['case','seed','target']).method.transform('size')==6]
s=q.groupby(['target','method'])[['G8','H8','A','tp','fp']].mean()
s['starts']=q.groupby(['target','method']).size()
print(s.round(5));s.to_csv('common.csv')
c=pd.read_csv('controls.csv')
z=c[(c.truth==2)&(c['rank']!=2)&(c['pop']=='mixed')].pivot(index=['case','seed','rank'],columns='method',values='A')
print(z.groupby('rank').size());print(z.groupby('rank').mean().round(3).to_string())
z.to_csv('misranked2d.csv')
print(z[(z.Tangent<.1)&(z.S4>.80)].head(4).to_string())
v=c[(c.truth==2)&(c['rank']==3)&(c['pop']=='mixed')&~c.case.str.startswith('cross')]
v.groupby('method').agg(starts=('seed','size'),active=('A','count'),A=('A','mean'),wrong=('wrong','sum'),tp=('tp','mean'),fp=('fp','mean')).to_csv('misranked50d.csv')
