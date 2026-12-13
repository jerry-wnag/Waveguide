import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']: os.environ[key]='1'
import numpy as np, pandas as pd, multiprocessing as mp
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
def evaluate(fold):
 files=sorted(Path('feat').glob('*.npz'))
 seeds=sorted({int(f.stem.split('_')[1]) for f in files})
 arrays=[]; cases=[]; group=[]; test=[]; sid=[]
 for f in files:
  a=np.load(f)['a']
  s,g=np.unique(a[:,16],return_inverse=True)
  group.append(g+len(cases));cases.extend([f.stem]*len(s));sid.extend(s.astype(int))
  test.extend([seeds.index(int(f.stem.split('_')[1]))%3==fold]*len(s))
  arrays.append(a)
 x=np.vstack(arrays);group=np.concatenate(group);test=np.array(test);take=test[group]
 w=1/np.bincount(group)[group];tr=~take
 out=pd.DataFrame(dict(case=np.array(cases)[test],seed=np.array(sid)[test],fold=fold,n=np.bincount(group)[test]))
 for j,label in [(17,'instance'),(18,'dimension')]:
  y=x[:,j].astype(int)
  for tag,inc in [('static',[]),('locked',[15]),('instant',[14]),('trace',[12]),('trace_cert',[12,13])]:
   model=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,learning_rate=.1,l2_regularization=1,early_stopping=False,random_state=11)
   X=x[:,list(range(12))+inc]
   model.fit(X[tr],y[tr],sample_weight=w[tr]/w[tr].mean())
   p=model.predict_proba(X[take])[:,1].astype(float).clip(1e-6,1-1e-6)
   loss=-np.log2(np.where(y[take],p,1-p))
   out[label+'_'+tag]=np.bincount(group[take],weights=w[take]*loss,minlength=len(test))[test]
   print(fold,label,tag,out[label+'_'+tag].mean(),flush=True)
 return out
if __name__=='__main__':
 with mp.Pool(3) as pool:z=pd.concat(pool.map(evaluate,range(3)))
 z['family']=z.case.str.split('_').str[0];assert len(z)==972
 z.to_csv('prediction_by_origin.csv',index=False)
 sums=[]
 for family,a in [('all',z),*z.groupby('family')]:
  for label in ['instance','dimension']:
   for tag in ['static','locked','instant','trace','trace_cert']:
    s=a[label+'_static'];q=a[label+'_'+tag];diff=s-q
    sums.append([family,label,tag,len(a),a.n.sum(),q.mean(),diff.mean(),(diff.groupby(a.case).mean()>0).sum(),*(diff.groupby(a.fold).mean().to_list())])
 r=pd.DataFrame(sums,columns='family target tag starts candidates bits gain wins gain0 gain1 gain2'.split())
 print(r.round(6).to_string(index=False));r.to_csv('prediction.csv',index=False)
