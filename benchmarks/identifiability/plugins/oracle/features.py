import pandas as pd,numpy as np
from waveguide._engine.hd.baselines import Neighborhood
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
def features(x,L,r):
 # mutual top 4, original coordinates
 ix=Neighborhood(x);N=ix.neighbors[:,:16];i=np.repeat(np.arange(len(x)),4);j=N[:,:4].ravel()
 valid=(i<j)&(L[i]!=L[j])&(r[i]>0)&(r[j]>0)&(N[j,:4]==i[:,None]).any(1)
 i,j=i[valid],j[valid];k=np.maximum((N[i]==j[:,None]).argmax(1),(N[j]==i[:,None]).argmax(1))+1
 d=np.linalg.norm(x[i]-x[j],axis=1);reach=d/np.minimum(ix.pitch[i],ix.pitch[j])
 def back(a,b):
  q=N[a,:6];v=x[a,None]-x[q];w=x[b]-x[a];dist=np.linalg.norm(v,axis=2)
  cos=np.einsum('ijk,ik->ij',v,w)/np.maximum(1e-15,dist*d[:,None])
  # witness bound to the same fragment and comparable step length
  good=(L[q]==L[a,None])&(dist<=2.45*d[:,None])&(dist*2.45>=d[:,None])
  return np.where(good,cos,-2).max(1)
 return pd.DataFrame(dict(i=i,j=j,k=k,gap=abs(r[i]-r[j]),reach=reach,left=back(i,j),right=back(j,i)))
