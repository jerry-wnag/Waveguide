from run import *
def new(f):
 t=np.load(f);idx=t['ids']+4800;q=idx//1600
 X=np.empty((len(idx),12288),np.uint8)
 for b in np.unique(q):
  raw=np.memmap('hold/raw'+str(b) if b!=3 else '../bench/raw',offset=0 if b!=3 else 188+3*19660800,mode='r',dtype='u1',shape=(1600,12288))
  X[q==b]=raw[idx[q==b]%1600]
 A=X.astype(float)/255;A-=A.mean(axis=0)
 g=A@A.T;e,u=np.linalg.eigh(g);x=u*np.sqrt(e.clip(0))
 assert np.max(abs(x@x.T-g))<1e-7 and pdist(x).min()>1e-12
 dst=Path('hold/inputs',f.name)
 np.savez_compressed(dst,x=x,y=t['y'],d=t['d'],ids=idx)
 work((dst,'PCA16'));work((dst,'Local16'));work((dst,'Diff1'));work((dst,'Raw'))
 print(f,flush=True)
if __name__=='__main__':
 files=sorted(f for f in Path('../bench/inputs').glob('*.npz') if 'context' not in f.name)
 assert not set(np.concatenate([np.load(f)['ids'] for f in files]))&set(np.concatenate([np.load(f)['ids']+4800 for f in files]))
 with mp.Pool(5) as pool:pool.map(new,files,chunksize=1)
