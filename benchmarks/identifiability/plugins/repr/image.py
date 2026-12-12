from run import *
def one(f):
 t=np.load(f);idx=t['ids'];q=idx//1600
 X=np.empty((len(idx),12288),np.uint8)
 for b in np.unique(q):
  raw=np.memmap('../bench/raw'+(str(b) if b else ''),offset=0 if b else 188,mode='r',dtype='u1',shape=(1600,12288))
  X[q==b]=raw[idx[q==b]%1600]
 A=X.astype(float)/255;A-=A.mean(axis=0)
 assert np.max(abs(A@A.T-t['x']@t['x'].T))<1e-7
 z=A.reshape(-1,16,4,16,4,3).mean((2,4)).reshape(len(X),-1)
 dst=Path('pooled',f.name)
 np.savez_compressed(dst,x=z)
 work((dst,'Pool16'))
if __name__=='__main__':
 with mp.Pool(3) as p:p.map(one,sorted(f for f in Path('../bench/inputs').glob('*.npz') if 'context' not in f.name),chunksize=1)
