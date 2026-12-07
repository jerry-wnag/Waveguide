"""Native spatial evidence and a witnessed 3D shell extension."""
import ctypes
from itertools import combinations
from math import ceil
from pathlib import Path
import subprocess
from threading import Lock
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from waveguide._engine.baseline.waveguide import Channel
from waveguide._engine.native import FastCore, address
from waveguide._engine.surface import SurfaceWaveguide


class GeometryKernel:
    def __init__(self,path):
        lib=ctypes.CDLL(str(Path(path).resolve()))
        pointer=ctypes.c_void_p
        self.make=lib.grid_make
        self.make.argtypes=[pointer,ctypes.c_int64,ctypes.c_double]
        self.make.restype=pointer
        self.drop=lib.grid_drop
        self.drop.argtypes=[pointer]
        self.drop.restype=None
        self.hits=lib.grid_hits
        self.hits.argtypes=[pointer,pointer,ctypes.c_int64,ctypes.c_double,pointer]
        self.hits.restype=None
        self.fill=lib.fill_volume
        self.fill.argtypes=[pointer,ctypes.c_int64,pointer,pointer,pointer,pointer,
                            ctypes.c_int64,pointer]
        self.fill.restype=ctypes.c_int64
        self.trace_frame=lib.trace_frame
        self.trace_frame.argtypes=([pointer]*11 + [ctypes.c_double]*2 + [ctypes.c_int]*2 +
                                   [ctypes.c_int64,pointer,ctypes.c_double]+[pointer]*7)
        self.trace_frame.restype=ctypes.c_int


def compile_geometry(path):
    src=Path(__file__).with_name("spatial.cpp")
    subprocess.run(["g++","-O3","-std=c++17","-ffp-contract=off","-shared","-fPIC",
                    str(src),"-o",str(path)],check=True)
    return GeometryKernel(path)


class SphericalHash:
    def __init__(self,kernel,points,pitch):
        self.kernel=kernel
        self.points=np.ascontiguousarray(points,dtype=float)
        self.ref=kernel.make(address(self.points),len(self.points),pitch)

    def query(self,x,radius):
        x=np.ascontiguousarray(x,dtype=float)
        out=np.empty(len(x),dtype=np.uint8)
        self.kernel.hits(self.ref,address(x),len(x),radius,address(out))
        return out.view(bool)

    def close(self):
        if self.ref:
            self.kernel.drop(self.ref)
            self.ref=None

    def __enter__(self):return self
    def __exit__(self,*_):self.close()


def volume_aabb_pairs(points,spacing,trusted):
    """Conservative candidate pairs for the existing overlap and short-edge gates."""
    channels=sorted(key for key,ids in trusted.items() if len(ids)>=3)
    if len(channels)<2:
        return []
    lo,hi=[],[]
    for key in channels:
        ids=trusted[key]
        xyz=points[ids]
        half_reach=.55*np.max(spacing[ids])
        # Round outward and absorb roundoff from the original measured distance.
        pad=half_reach+16*np.finfo(float).eps*max(1.,float(np.max(np.abs(xyz))),half_reach)
        lo.append(np.nextafter(xyz.min(axis=0)-pad,-np.inf))
        hi.append(np.nextafter(xyz.max(axis=0)+pad,np.inf))
    lo,hi=np.array(lo),np.array(hi)
    center=lo+(hi-lo)*.5
    radii=np.linalg.norm(np.maximum(center-lo,hi-center),axis=1)
    if not np.isfinite(center).all() or not np.isfinite(radii).all():
        return list(combinations(channels,2))
    margin=32*np.finfo(float).eps*max(1.,float(np.max(np.abs(center))),float(radii.max()))
    search=cKDTree(center).query_ball_point(center,radii+radii.max()+margin)
    pairs=[]
    for i,possible in enumerate(search):
        near=np.asarray(possible,dtype=int)
        near=near[near>i]
        overlap=((lo[near]<=hi[i])&(lo[i]<=hi[near])).all(axis=1)
        pairs.extend((channels[i],channels[j]) for j in near[overlap])
    # The same union order, including the exact root ids, as itertools.combinations.
    return sorted(pairs)


class SolidCore(FastCore):
    def __init__(self,points,*,geometry_kernel,volume_mode=True,volume_contacts=True,
                 protected_volume=False,volume_aabb=False,**kwargs):
        super().__init__(points,**kwargs)
        self.geo=geometry_kernel
        self.volume_mode=volume_mode
        self.volume_contacts=volume_contacts
        self.protected_volume=protected_volume
        self.volume_aabb=volume_aabb
        self._volume_lock=Lock()
        if not volume_mode or self.n<3:
            return
        k=min(32,self.n-1)
        _,near=self.tree.query(self.points,k=k+1)
        delta=self.points[near]-self.points[:,None]
        volumetric=np.ones(self.n,dtype=bool)
        for size in (min(12,k),k):
            u=delta[:,:size+1,:].copy()
            u-=u.mean(axis=1,keepdims=True)
            values=np.linalg.eigvalsh(np.einsum("nki,nkj->nij",u,u)/u.shape[1])
            volumetric &= ((values[:,0]>=.10*values[:,1])
                           & (values[:,0]>=np.square(.24*self.spacing)))
        self._eligible=np.ascontiguousarray(volumetric,dtype=np.uint8)

    def fit(self,**kwargs):
        self.shell_added=0
        self.volume_containment_edges=0
        self.volume_contact_edges=0
        self.volume_pairs_possible=0
        self.volume_pairs_candidates=0
        self.volume_pair_seconds=0.
        result=super().fit(**kwargs)
        result.stats["shell_added"]=self.shell_added
        result.stats["volume_containment_edges"]=self.volume_containment_edges
        result.stats["volume_contact_edges"]=self.volume_contact_edges
        result.stats["volume_pairs_possible"]=self.volume_pairs_possible
        result.stats["volume_pairs_candidates"]=self.volume_pairs_candidates
        result.stats["volume_pair_seconds"]=self.volume_pair_seconds
        return result

    def _body(self,seed,axes,halves,diagonal):
        if not self.volume_mode:
            return super()._body(seed,axes,halves,diagonal)
        result,probes=super()._body(seed,axes,halves,diagonal)
        initial=result.core
        if self.protected_volume:
            safe=self._eligible[initial].astype(bool)
            if np.count_nonzero(safe)>=4:
                initial=initial[safe]
        initial=np.ascontiguousarray(initial,dtype=np.int64)
        core=np.empty(self.n,dtype=np.int64)
        count=self.geo.fill(address(self.points),self.n,address(self.offsets),address(self.flat_edges),
                            address(self._eligible),address(initial),len(initial),address(core))
        core=core[:count].copy()
        hard=np.isin(core,result.core[result.filled])
        eligible=hard | ~np.isin(core,initial)
        with self._volume_lock:
            self.shell_added+=len(core)-len(initial)
        return Channel(seed,3,core,np.where(eligible,.05,.35),np.zeros((len(core),3)),1.,
                       0.,int(eligible.sum()),result.ray_size,eligible,hard),probes

    def _merge(self,channels):
        groups=super()._merge(channels)
        volume=[i for i,c in enumerate(channels) if c.dimension==3]
        if not self.volume_mode or not self.volume_contacts or len(volume)<2:
            return groups
        started=perf_counter()
        support={i:channels[i].core[channels[i].filled] for i in volume}
        trusted={i:support[i][self._eligible[support[i]].astype(bool)] for i in volume}
        parent={i:i for i in volume}

        def root(i):
            while parent[i]!=i:
                parent[i]=parent[parent[i]]
                i=parent[i]
            return i

        self.volume_pairs_possible=len(volume)*(len(volume)-1)//2
        if self.volume_aabb:
            pairs=volume_aabb_pairs(self.points,self.spacing,trusted)
            self.volume_pairs_candidates=len(pairs)
        else:
            pairs=combinations(volume,2)
            self.volume_pairs_candidates=self.volume_pairs_possible
        for a,b in pairs:
            if root(a)==root(b):
                continue
            small=min(len(trusted[a]),len(trusted[b]))
            shared=np.intersect1d(trusted[a],trusted[b],assume_unique=True)
            if len(shared)>=max(3,ceil(.15*small)):
                parent[root(b)]=root(a)
                self.volume_containment_edges+=1
                continue
            if small<3:
                continue
            if len(trusted[a])>len(trusted[b]):
                a,b=b,a
            target=np.zeros(self.n,dtype=bool)
            target[trusted[b]]=True
            target[shared]=False
            left,right=set(),set()
            for p in np.setdiff1d(trusted[a],shared,assume_unique=True):
                near=self.edges[p][target[self.edges[p]]]
                if not len(near):
                    continue
                distance=np.linalg.norm(self.points[near]-self.points[p],axis=1)
                near=near[distance<=1.10*np.minimum(self.spacing[near],self.spacing[p])]
                if len(near):
                    left.add(p)
                    right.update(near)
                if min(len(left),len(right))>=3:
                    parent[root(b)]=root(a)
                    self.volume_contact_edges+=1
                    break
        groups[volume]=[root(i) for i in volume]
        self.volume_pair_seconds=perf_counter()-started
        return groups


class SolidSurfaceWaveguide(SurfaceWaveguide,SolidCore):
    """Add the independently witnessed shell before the next seed batch."""
