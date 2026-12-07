"""Optional compiled trace and overlap implementations for v0.1.5."""
import ctypes
from itertools import combinations
from math import ceil
from pathlib import Path
import subprocess
from threading import local

import numpy as np
from scipy.sparse import csr_matrix

from waveguide._engine.baseline.waveguide import Ray, Waveguide, unit
from waveguide._engine.surface import SurfaceWaveguide
from waveguide._engine.waveguide_v015 import Waveguide015


class Kernel:
    def __init__(self, path):
        ptr = ctypes.c_void_p
        obj = ctypes.CDLL(str(Path(path).resolve()))
        self.trace = obj.trace_native
        self.trace.argtypes = ([ptr]*7 + [ctypes.c_double]*2 + [ctypes.c_int]*2
                               + [ctypes.c_int64,ptr,ctypes.c_double] + [ptr]*5 + [ctypes.c_int])
        self.trace.restype = ctypes.c_int
        self.reach = obj.reachable_native
        self.reach.argtypes = [ctypes.c_int64,ptr,ctypes.c_int]+[ptr]*5
        self.reach.restype = ctypes.c_int
        self.width = obj.width_native
        self.width.argtypes = [ptr]*3+[ctypes.c_double]+[ptr]*5+[ctypes.c_int]*2+[ptr]
        self.width.restype = ctypes.c_int


def compile_kernel(path):
    source = Path(__file__).with_name("native_trace.c")
    subprocess.run(["gcc","-O3","-std=c11","-fPIC","-ffp-contract=off","-shared",
                    str(source),"-o",str(path),"-lm"],check=True)
    return Kernel(path)


def address(x):
    return x.ctypes.data


class FastCore(Waveguide):
    def __init__(self, points, *, kernel, trace_guards=True, compact_merge=True,
                 guard_axis_ranks=True, **kwargs):
        super().__init__(points, **kwargs)
        self.native = kernel
        self.trace_guards = trace_guards
        self.compact_merge = compact_merge
        self.guard_axis_ranks = guard_axis_ranks
        self.local_buffers = local()
        self.native_fallbacks = 0
        self.rank_fallbacks = 0
        if self.n<3:
            return
        self.offsets = np.r_[0,np.cumsum([len(edge) for edge in self.edges],dtype=np.int64)]
        self.flat_edges = np.ascontiguousarray(np.concatenate(self.edges),dtype=np.int64)
        self.normals_native = np.ascontiguousarray(self.frames[:,:,2])
        self.planar_native = np.ascontiguousarray(self.planar,dtype=np.uint8)
        self.search_native = np.ascontiguousarray(self.search_scale)
        self.width = max(1,int(np.diff(self.offsets).max()))
        self.limit = ceil(4*self.config.aspect)
        self._field_addresses = tuple(address(a) for a in (
            self.points,self.spacing,self.search_native,self.offsets,self.flat_edges,
            self.normals_native,self.planar_native))

    def _allocate(self):
        t,w = self.limit,self.width
        return (np.zeros(1),np.empty(t+1,dtype=np.int64),np.empty((t+1,3)),
                np.empty((t,w),dtype=np.int64),np.empty(t,dtype=np.int64))

    def trace(self,seed,direction,target=None):
        if self.n<3 or self.width>=1024:
            return super().trace(seed,direction,target)
        buffers=getattr(self.local_buffers,"rays",None)
        if buffers is None:
            buffers=self._allocate()
            self.local_buffers.rays=buffers
            self.local_buffers.ray_addresses=tuple(address(a) for a in buffers)
        cap=2*self.config.aspect*self.spacing[seed]
        reach=cap if target is None else min(cap,target)
        direction=np.ascontiguousarray(direction,dtype=float)
        steps=self.native.trace(*self._field_addresses,self.cosine,self.sine,self.width,
                                self.limit,int(seed),address(direction),reach,
                                *self.local_buffers.ray_addresses,int(self.trace_guards))
        if steps<0:
            self.native_fallbacks+=1
            return super().trace(seed,direction,target)
        length,anchor,centers,samples,counts=buffers
        return Ray(direction,anchor[:steps+1].tolist(),centers[:steps+1].copy(),
                   [samples[i,:counts[i]].copy() for i in range(steps)],float(length[0]))

    def _axes(self, seed, shoot):
        if not self.guard_axis_ranks:
            return super()._axes(seed, shoot)
        original = super().trace

        def select(candidates):
            choices = list(candidates)
            pairs = [(shoot(u),shoot(-u)) for u in choices]
            spans=np.asarray([a.length+b.length for a,b in pairs])
            top=spans.max()
            contenders=np.flatnonzero(top-spans <= 5e-12*max(top,1.))
            if top>0 and len(contenders)>1:
                for j in contenders:
                    for ray,u in zip(pairs[j],(choices[j],-choices[j])):
                        exact=original(seed,u)
                        ray.anchors=exact.anchors
                        ray.centers=exact.centers
                        ray.samples=exact.samples
                        ray.length=exact.length
                        self.rank_fallbacks += 1
                    spans[j]=pairs[j][0].length+pairs[j][1].length
            return choices[spans.argmax()]

        frame=self.frames[seed].T
        candidates=list(frame)
        candidates.extend(unit(frame[i]+sign*frame[j])
                          for i,j in combinations(range(3),2) for sign in (-1,1))
        first=select(candidates)
        other=frame[np.argmin(np.abs(frame@first))]
        b=unit(other-(other@first)*first)
        cross=np.cross(first,b)
        second=select(np.cos(a)*b+np.sin(a)*cross for a in np.arange(8)*np.pi/8)
        axes=np.array([first,second,unit(np.cross(first,second))])
        halves=[{sign:shoot(sign*axis) for sign in (-1,1)} for axis in axes]
        spans=np.array([sum(ray.length for ray in half.values()) for half in halves])
        return axes,halves,spans

    def _width(self, rays, reference_normal=None):
        rays=list(rays)
        if self.width>=1024:
            return super()._width(rays,reference_normal)
        normal = None if reference_normal is None else np.ascontiguousarray(reference_normal)
        widths = []
        for row in rays:
            steps = len(row.samples)
            if steps<=2:
                continue
            anchors = np.asarray(row.anchors,dtype=np.int64)
            accumulated = np.r_[0,np.cumsum([len(v) for v in row.samples],dtype=np.int64)]
            samples = np.concatenate(row.samples)
            result = np.empty(steps)
            count = self.native.width(address(self.points),address(self.normals_native),
                                      address(self.planar_native),self.cosine,
                                      None if normal is None else address(normal),
                                      address(anchors),address(row.centers),address(accumulated),
                                      address(samples),steps,self.width,address(result))
            if count<0:
                return super()._width(rays,reference_normal)
            widths.extend(result[:count])
        return float(np.median(widths)) if widths else 0.

    def _reachable(self, allowed, anchor):
        # The same DFS and neighbor order as v0.1, with reusable scratch storage.
        buffers=getattr(self.local_buffers,"dfs",None)
        if buffers is None:
            buffers=(np.zeros(self.n,dtype=np.uint8),np.empty(self.n,dtype=np.int64),
                     np.empty(self.n,dtype=np.int64))
            self.local_buffers.dfs=buffers
        buffers[0].fill(0)
        choices=np.fromiter(allowed,dtype=np.int64)
        count=self.native.reach(anchor,address(choices),len(choices),address(self.offsets),
                                address(self.flat_edges),*(address(a) for a in buffers))
        return buffers[-1][:count].copy()

    def _merge(self, channels):
        if not self.compact_merge or len(channels)<2:
            return super()._merge(channels)
        size=np.array([len(c.core) for c in channels])
        d=np.array([c.dimension for c in channels])
        indices=np.concatenate([c.core for c in channels])
        incidence=csr_matrix((np.ones(len(indices),dtype=np.int32),indices,np.r_[0,size.cumsum()]),
                             shape=(len(channels),self.n))
        shared=(incidence@incidence.T).tocoo()
        a,b,m=shared.row,shared.col,shared.data
        threshold=np.maximum(2,np.ceil(.15*np.minimum(size[a],size[b])).astype(int))
        valid=(b<a)&(d[a]==d[b])&(m>=threshold)
        parent=np.arange(len(channels))

        def root(i):
            while parent[i]!=i:
                parent[i]=parent[parent[i]]
                i=parent[i]
            return i

        cosine = np.cos(np.deg2rad(35))
        for i,j,need in zip(a[valid],b[valid],threshold[valid]):
            if root(i)==root(j):
                continue
            if d[i]!=3:
                _,x,y=np.intersect1d(channels[i].core,channels[j].core,assume_unique=True,
                                      return_indices=True)
                axes=np.abs(np.einsum("ij,ij->i",channels[i].directions[x],channels[j].directions[y]))
                if np.count_nonzero(axes>=cosine)<need:
                    continue
            parent[root(i)]=root(j)
        return np.asarray([root(i) for i in range(len(channels))])


class FastWaveguide(Waveguide015, FastCore):
    """Keep the same relay while specializing v0.1 inner operations."""

    def fit(self, **kwargs):
        self.native_fallbacks=0
        self.rank_fallbacks=0
        result=super().fit(**kwargs)
        result.stats["trace_fallbacks"]=self.native_fallbacks
        result.stats["rank_fallbacks"]=self.rank_fallbacks
        return result


class FastSurfaceWaveguide(SurfaceWaveguide, FastCore):
    """The chart-growth variant with the same guarded compiled core."""
