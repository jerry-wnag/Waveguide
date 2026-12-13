from feedback import *
import time
methods=['joint','back','strict','fixed','original']
def output(job):
 f,k=job;fn=name(f,k);file=Path('outputs',fn)
 if file.exists():return
 path=Path('runs',fn)
 if not path.exists():return
 z=dict(np.load(path));m,x,y,d,mask=get(f,k)
 assert np.array_equal(m.rank,z['r0']) and np.array_equal(m.x,z['x'])
 cache={};out={}
 def predict(r):
  key=r.astype('int8').tobytes()
  if key not in cache:
   m.rank=r.astype(int);lab,dim,_=infer(m)
   cache[key]=(lab,dim)
  return cache[key]
 out['full_lab'],out['full']=predict(z['r0'])
 for tag in methods:
  # identical rank states give identical final graphs with original frame
  for i in [1,2,3,8]:
   lab,dim=predict(z[tag][i]);out[tag+str(i)]=dim;out[tag+str(i)+'_lab']=lab
 old=Path('../wg_history/results',fn)
 if old.exists():
  q=np.load(old)
  for suf in ['','_lab']:assert np.array_equal(out['joint1'+suf],q['joint'+suf])
 else:
  check=WaveguideHD(portable=True,smooth=True).fit(x,seed=k)
  assert np.array_equal(mask,check.seed_mask) and np.array_equal(check.labels[mask],out['full_lab']) and np.array_equal(check.dimensions[mask],out['full'])
 np.savez_compressed(file,**out);print(fn,len(cache),flush=True)
if __name__=='__main__':
 with mp.Pool(5) as pool:pool.map(output,alljobs(),chunksize=1)
