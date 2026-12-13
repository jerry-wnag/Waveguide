from finalize import *
import pandas as pd
def main():
 rows=[]
 for f,k in alljobs():
  fn=name(f,k);z=dict(np.load(Path('runs',fn)));out=dict(np.load(Path('outputs',fn)));geo=dict(np.load(Path('geo',fn)))
  m,*_=get(f,k);p=z['paths'].astype(int);b=z['rear'];x=z['x'];h=z['pitch'];d=z['d'];y=z['y']
  assert np.array_equal(z['ids'],trigger(m.rank,z['near']))
  for s in z['ids'][::95]:
   assert np.array_equal(m.trace(s)[0],p[p[:,0]==s])
   assert np.array_equal(reverse(m,s)[0][:,:3],b[p[:,0]==s])
  for j in range(0,len(b),83):
   s,u,v=b[j];assert s==p[j,0]
   ok=u>=0 and v>=0 and np.linalg.norm(x[s]-x[u])<=1.75*h[s] and np.linalg.norm(x[v]-x[u])<=1.75*h[u] and np.linalg.norm((x[u]-x[s])-(x[v]-x[u]))<=h[u]
   assert ok==z['support'][j]
   if ok and p[j,1]>=0:
    pred=x[s]+.5*(x[s]-x[v]);bad=np.linalg.norm(x[p[j,1]]-pred)>h[s]
    assert (bad or z['joint_cut'][j]==1)==(z['back_cut'][j]==1)
  assert np.array_equal(z['joint'][1],z['fixed'][1]) and np.array_equal(z['joint'][1],z['original'][1])
  for tag in methods:
   for j in range(1,9):
    matches=np.all(z[tag][:j]==z[tag][j],axis=1)
    if j<8 and matches.any():assert np.array_equal(z[tag][j+1],z[tag][matches.argmax()+1])
  if f!='cross':continue
  for tag in ['full','joint1','joint2','joint3','joint8','original2','fixed2','back1','strict2','geo3']:
   q=geo if tag=='geo3' else out
   lab=q[tag+'_lab'];dim=q[tag]
   c0=np.bincount(lab[y==0],minlength=len(y));c1=np.bincount(lab[y==1],minlength=len(y))
   rows.append(['new' if (f,k) in new() else 'prior',k,tag,np.dot(c0,c1)/((y==0).sum()*(y==1).sum()),c0.argmax()==c1.argmax(),sum((d==1)&(dim!=1)),sum((d==2)&(dim!=2))])
 a=pd.DataFrame(rows,columns='group seed method pair_merged same_largest line_errors sheet_errors'.split())
 a.to_csv('cross_cases.csv',index=False);print(a.groupby(['group','method']).mean().round(4).to_string())
 tab=pd.read_csv('cases.csv');assert len(tab)==52*25 and tab.groupby('method').size().eq(52).all()
 allc=pd.read_csv('convergence.csv');assert len(allc)==52*5
 b=pd.read_csv('first_steps.csv');assert (b.n==b.TP+b.TN+b.FP+b.FN).all()
 print('Checks passed')
if __name__=='__main__':main()
