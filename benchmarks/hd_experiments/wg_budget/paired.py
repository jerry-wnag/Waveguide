import pandas as pd,numpy as np
z=pd.read_csv('points.csv.gz')
t=pd.read_csv('times.csv')
rows=[]; details=[]
for b in ['S4','Cert']:
 a=z[(z.ring==4)&(z.n>=8)&z.method.isin(['Tangent',b])].copy()
 k=['pop','target','case','seed']
 a=a[a.groupby(k).method.transform('size')==2].copy()
 a['pure_wrong']=(a.A==0)&(a.H<1e-9)
 a['pure_right']=a.A==1
 a['miss']=a.tp==0
 a['majority_wrong']=a.A<.5
 a['pair']='Tangent_'+b
 for c in ['family','dim','all']:
  a['slice']=a[c].astype(str) if c!='all' else 'all'
  sub=a.groupby(['pair','pop','target','slice','method']).agg(starts=('seed','size'),G8=('G8','mean'),H8=('H8','mean'),A=('A','mean'),pure_wrong=('pure_wrong','sum'),pure_right=('pure_right','sum'),miss=('miss','sum'),wrong_majority=('majority_wrong','sum'),tp=('tp','mean'),fp=('fp','mean')).reset_index()
  rows.append(sub)
 ar=a[a.target=='y'].merge(t[['pop','case','seed','method','far']],on=['pop','case','seed','method'])
 ar['far6']=(ar.far>6)
 details.append(ar.groupby(['pair','pop','method']).agg(starts=('seed','size'),mean_far=('far','mean'),over6=('far6','mean')).reset_index())
s=pd.concat(rows);s.to_csv('strata.csv',index=False)
print(s.query("pair=='Tangent_S4' and pop in ['mixed','auto'] and target=='d'").round(4).to_string(index=False))
r=pd.concat(details);print(r.round(3).to_string(index=False));r.to_csv('reach.csv',index=False)
w=pd.read_csv('case_deltas.csv')
print(w.query("pair=='Tangent_S4' and ring==4").groupby(['pop','target','metric']).delta.agg(['mean',lambda v:(v>0).sum(),lambda v:(v<0).sum()]))
