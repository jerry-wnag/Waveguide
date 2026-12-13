from score import *
def report(z,t,e):
 assert z['case'].nunique()==27
 assert len(t[(t['pop']=='mixed')&(t.method=='S4')])==972
 keys=['pop','target','ring']
 cols=['n','tp','fp','active','A','G','H','G8','H8']
 def avg(a,ks):
  b=a.groupby(ks)
  out=b[cols].mean();out['seeds']=b.size();out['micro']=b.tp.sum()/b.n.sum();return out.reset_index()
 groups=avg(z,keys+['method']);groups.to_csv('coverage.csv',index=False)
 avg(z,keys+['family','method']).to_csv('families.csv',index=False)
 avg(z,keys+['dim','method']).to_csv('dimensions.csv',index=False)
 pairs=[];wins=[]
 for ref,other in [('Tangent','S4'),('TangentCap','S4'),('Tangent','Cert'),('Geo','S4'),('GeoCap','S4'),('Ball','S4'),('Locked','S4'),('Instant','S4'),('S4','Cert')]:
  u=z[z.method.isin([ref,other])&(z.n>=8)]
  u=u[u.groupby(keys+['case','seed']).method.transform('size')==2]
  q=avg(u,keys+['method']);q['pair']=ref+'_'+other;pairs.append(q)
  c=u.groupby(keys+['method','case'])[['G8','H8','A']].mean().unstack('method')
  for m in ['G8','H8','A']:
   tmp=(c[m][other]-c[m][ref]).rename('delta').reset_index()
   tmp['metric']=m;tmp['pair']=ref+'_'+other;wins.append(tmp)
 p=pd.concat(pairs);p.to_csv('matched.csv',index=False)
 pd.concat(wins).to_csv('case_deltas.csv',index=False)
 w=t.groupby(['pop','method'])[['n','tp','fp','us','far','slots','setup']].mean()
 w['median_us']=t.groupby(['pop','method']).us.median()
 w['tp_per_ms']=w.tp*1000/w.us;w.to_csv('timing_summary.csv')
 v=e.groupby(['pop','method','set'])[['n','tp','fp']].sum()
 v['precision']=v.tp/v.n;v.to_csv('exclusive_summary.csv')
 sim=[]
 for (pop,case,method),b in t[t.method.isin(['S4','Tangent','Geo','Cert','Ball'])].groupby(['pop','case','method']):
  rng=np.random.default_rng(991);ix=np.array([rng.permutation(len(b)) for _ in range(128)])
  timing=(b.us.to_numpy()[ix]/1000).cumsum(axis=1);setup=b.setup.iloc[0]
  for scope,init in [('query',0),('inc_graph',setup)]:
   for budget in [1,5,10,50]:
    valid=(timing+init<=budget*len(b))
    count=valid.sum(1).mean()
    tp,fp=[(b[c].to_numpy()[ix]*valid).sum(1).mean() for c in ['tp','fp']]
    sim.append([pop,case,method,scope,budget,len(b),count,tp,fp])
 s=pd.DataFrame(sim,columns='pop case method scope ms_per_seed total completed tp fp'.split());s.to_csv('budget_cases.csv',index=False)
 a=s.groupby(['pop','scope','ms_per_seed','method'])[['total','completed','tp','fp']].sum()
 a['yield']=a.tp/a.total;a['precision']=a.tp/(a.tp+a.fp);a['coverage']=a.completed/a.total;a.to_csv('budget.csv')
 print('full');print(groups.query("pop=='mixed' and target=='y' and ring==4").round(4).to_string(index=False))
 print('paired');print(p.query("pop=='mixed' and target=='y' and (pair=='Tangent_S4' or (ring==4 and pair in ['Tangent_Cert','TangentCap_S4','Geo_S4','S4_Cert']))")[['ring','pair','method','seeds','G8','H8','A']].round(4).to_string(index=False))
 print('time');print(w.loc['mixed'].round(3));print(v.loc['mixed'].round(3));print(a.loc[('mixed','inc_graph',5)].round(3))
if __name__=='__main__':report(*score())
