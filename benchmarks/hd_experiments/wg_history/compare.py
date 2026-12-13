from refit import *
from experiment import first,scores
from scipy.sparse.csgraph import dijkstra
def one(job):
 f,k=job;fn=name(f,k);m,*_=get(f,k);ix=m.index
 z=dict(np.load(Path('traces',fn)));t=z['d'];y=z['y'];p=np.vstack((z['paths'],np.load(Path('every',fn))['added']))
 z['paths']=p;l,e=scores(z);truth=first((p[:,1:]>=0)&(y[p[:,1:]]!=y[p[:,0],None]))
 flag=first((l>1.75)|(e>1))
 n=len(t);i=np.repeat(np.arange(n),16);j=z['near'].ravel();edge=t[i]!=t[j]
 a=np.linalg.norm(m.x[i]-m.x[j],axis=1);keep=a<=1.75*ix.pitch[i]
 g=csr_matrix((a[keep],(i[keep],j[keep])),shape=(n,n));dd=dijkstra(g,limit=8*ix.pitch.max())
 eu=np.linalg.norm(m.x[:,None,:]-m.x[None,:,:],axis=2)
 dist=np.where((dd>0)&(dd<=8*ix.pitch[:,None]),eu,np.inf)
 take=np.argsort(dist,axis=1,kind='stable')[:,:12];v=np.isfinite(np.take_along_axis(dist,take,axis=1))
 fake=dict(z);fake['paths']=np.c_[np.arange(n),np.where(v,take,-1)]
 frame=m.frame.copy();r,fr,_=fit(fake,np.zeros(n,int),frame)
 rows=[]
 for tag in ['local8','graph','joint','truth_y']:
  if tag=='local8':m.frame,m.rank,_=geo.local_chart(ix,8,4,.10)
  if tag=='graph':m.rank=r;m.frame=fr
  if tag in ['joint','truth_y']:m.rank,m.frame,_=fit(z,flag if tag=='joint' else truth,frame)
  lab,dim,_=infer(m)
  if tag in ['joint','truth_y']:assert np.array_equal(dim,np.load(Path('every',fn))[tag])
  u=metrics(lab,y,dim,t)
  rows.append([f,k,tag,(dim[t==2]==2).sum(),(dim[t==3]!=3).sum(),u['dim_macro_f1'],u['ari_foreground'],np.mean((lab[i]==lab[j])[edge]),(truth>0).sum(),(truth==1).sum(),((flag==truth)&(truth>0)).sum()])
 return rows
if __name__=='__main__':
 with mp.Pool(5) as pool:r=pool.map(one,[j for j in held() if j[0] in ['1.50','2.00']],chunksize=1)
 d=pd.DataFrame(sum(r,[]),columns='gap seed method sheet_correct solid_wrong macroF1 ARI cross_merge departed first exact_joint'.split())
 d.to_csv('comparison.csv',index=False);print(d.groupby(['gap','method']).mean().round(5).to_string())
