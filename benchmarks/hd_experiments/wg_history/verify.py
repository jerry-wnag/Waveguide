from base import *
import pandas as pd
from experiment import scores,first
def check():
 for f,k in cases()+held():
  fn=name(f,k);z=dict(np.load(Path('traces',fn)));q=dict(np.load(Path('results',fn)))
  p=z['paths'];r=z['rank']
  assert np.array_equal(z['ids'],np.unique(p[:,0]))
  assert np.array_equal(z['ids'],np.flatnonzero((r[z['near']]!=r[:,None]).any(1)))
  y=z['y'];assert (y>=0).all()
  assert np.all(q['truth_y_counts'].sum(1)==q['truth_y_tp'])
  assert (q['joint_counts']<=q['step_counts']).all() and (q['joint_counts']<=q['history_counts']).all()
  for j in range(0,len(p),191):
   s=p[j,0];row=p[j];last=row[row>=0];cross=next((i for i,u in enumerate(last) if y[u]!=y[s]),0)
   assert cross==q['truth_y_cut'][j]
   pred=0
   for i in range(1,len(last)):
    x=z['x'][last[:i+1]];h=z['pitch'][last[i-1]];v=x[-1]-x[-2]
    if np.linalg.norm(v)>1.75*h or (i>1 and np.linalg.norm(v-np.diff(x[:-1],axis=0)[-2:].mean(0))>h):
     pred=i;break
   assert pred==q['joint_cut'][j]
 a=pd.read_csv('cases.csv');assert len(a)==384
 b=pd.read_csv('refit_cases.csv');assert len(b)==512
 assert len(pd.read_csv('all_points.csv'))==24
 assert len(pd.read_csv('comparison.csv'))==32
 print('64 cases checked')
if __name__=='__main__':check()
