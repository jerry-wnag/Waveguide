from base import *
def one(job):
 f,k=job; fn=name(f,k);file=Path('traces',fn)
 if file.exists():return
 m,x,y,d,mask=get(f,k);ix=m.index;r=m.rank
 ids=np.flatnonzero((r[ix.neighbors[:,:16]]!=r[:,None]).any(1))
 paths=[m.trace(s)[0] for s in ids]
 P=np.vstack(paths).astype('int16') if paths else np.empty((0,13),dtype='int16')
 assert all(len(p)>0 for p in paths)
 lab,dim,_=infer(m)
 old=Path('../wg_correction','raw' if f in families else 'extra',fn)
 if old.exists():
  z=np.load(old);assert np.array_equal(z['full'],dim) and np.array_equal(z['full_lab'],lab)
 np.savez_compressed(file,rank=r,ids=ids,paths=P,full=dim,full_lab=lab,x=m.x,pitch=ix.pitch,near=ix.neighbors[:,:16],d=d[mask],y=y[mask])
 print(fn,len(ids),len(P),flush=True)
if __name__=='__main__':
 with mp.Pool(7) as pool:pool.map(one,cases()+held(),chunksize=1)
