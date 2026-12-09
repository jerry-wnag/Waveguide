"""Point-ownership and intersection decisions over the existing Waveguide probes."""
from copy import deepcopy
from dataclasses import replace
from time import perf_counter

import numpy as np

from waveguide._engine.hybrid import ChordSurface


class WaveguideV1(ChordSurface):
    def __init__(self,points,*,soft_shell=False,intersection_fragments=False,rank_guard=True,
                 exterior_witness=True,inball_min_ratio=1.18,inball_fallback_ratio=None,**kwargs):
        super().__init__(points,test_inball=True,inball_min_ratio=inball_min_ratio,**kwargs)
        if inball_fallback_ratio is not None:
            if (not np.isfinite(inball_fallback_ratio) or inball_fallback_ratio<=0
                    or inball_fallback_ratio>=inball_min_ratio):
                raise ValueError("inball_fallback_ratio must be positive and below inball_min_ratio")
            inball_fallback_ratio=float(inball_fallback_ratio)
        self.inball_fallback_ratio=inball_fallback_ratio
        self.soft_shell=soft_shell
        self.intersection_fragments=intersection_fragments
        self.rank_guard=rank_guard
        self.exterior_witness=exterior_witness
        # A retry must own its fit state; refinement reads more than the masks.
        # Keep the original constructor options (including native kernels/stage).
        self._fallback_constructor_kwargs=dict(kwargs)

    def _fit_once(self,kwargs):
        self._volume_masks=(np.zeros(self.n,dtype=bool),np.zeros(self.n,dtype=bool))
        result=super().fit(**kwargs)
        hard,volume=self._volume_masks
        result.stats["hard_shell_points"]=int(hard.sum())
        result.stats["shell_overrides"]=int(np.count_nonzero(
            (volume&~hard)&(result.dimensions[self._original]<3)))
        assert np.all(result.dimensions[hard[self.inverse]]==3)
        return result

    def fit(self,**kwargs):
        high_ratio=self.inball_min_ratio
        fallback_ratio=self.inball_fallback_ratio
        retry_kwargs=None
        if fallback_ratio is not None:
            kwargs=dict(kwargs)
            if kwargs.get("random_state",0) is None:
                kwargs["random_state"]=np.random.default_rng()
            retry_kwargs=dict(kwargs)
            # default_rng(Generator/BitGenerator) shares its mutable state. Replay
            # the first pass's order without consuming the caller's RNG twice.
            retry_kwargs["random_state"]=deepcopy(kwargs.get("random_state",0))
        result=self._fit_once(kwargs)
        tried=adopted=False
        retry_seconds=0.
        if fallback_ratio is not None:
            checks=int(result.stats.get("chord_checks",0))
            rejected=int(result.stats.get("chord_rejected",0))
            should_retry=(int(result.stats.get("volume_channels",0))==0
                          and checks>0 and rejected==checks)
            if should_retry:
                tried=True
                started=perf_counter()
                retry_model=type(self)(
                    self.points[self.inverse],soft_shell=self.soft_shell,
                    intersection_fragments=self.intersection_fragments,
                    rank_guard=self.rank_guard,exterior_witness=self.exterior_witness,
                    inball_min_ratio=fallback_ratio,inball_fallback_ratio=None,
                    **self._fallback_constructor_kwargs)
                retry=retry_model._fit_once(retry_kwargs)
                retry_seconds=perf_counter()-started
                adopted=int(retry.stats.get("volume_channels",0))>0
                if adopted:
                    # Adopt the channels, relay state, counters, geometry and masks
                    # together. Rejection or an exception leaves the high pass intact.
                    state=retry_model.__dict__.copy()
                    state["inball_min_ratio"]=high_ratio
                    state["inball_fallback_ratio"]=fallback_ratio
                    self.__dict__.clear()
                    self.__dict__.update(state)
                    result=retry
        result.stats["inball_fallback_tried"]=int(tried)
        result.stats["inball_fallback_adopted"]=int(adopted)
        result.stats["inball_fallback_seconds"]=retry_seconds
        result.stats["inball_fallback_ratio"]=fallback_ratio
        return result

    def _merge(self,channels):
        hard,volume=self._volume_masks
        for channel in channels:
            if channel.dimension==3 and channel.hard_filled is not None:
                volume[channel.core]=True
                hard[channel.core[channel.hard_filled]]=True
        return super()._merge(channels)

    def _take_assignment(self,channel,cost,costs,dimension):
        accepted=super()._take_assignment(channel,cost,costs,dimension)
        if not self.soft_shell or channel.dimension==3 or channel.confidence<1.:
            return accepted
        hard,volume=self._volume_masks
        indices=channel.core
        claims=(dimension[indices]==3)&volume[indices]&~hard[indices]&(channel.distances<.30)
        if not claims.any():
            return accepted
        exterior=(~volume[indices])&(channel.distances<=.70)
        if self.exterior_witness and np.count_nonzero(exterior)<max(4,.22*len(indices)):
            return accepted
        if self.rank_guard:
            claims &= ~self._eligible[indices].astype(bool)
        return accepted | claims

    def refine(self,result,stage):
        result=super().refine(result,stage)
        result.stats.setdefault("fragment_clusters",0)
        result.stats.setdefault("fragment_points",0)
        if self.intersection_fragments and (stage.merge or stage.grow) and self.n>=8:
            labels=result.labels[self._original]
            dims=result.dimensions[self._original]
            repaired,dimensions,clusters,points=self._absorb_fragments(labels,dims)
            if points:
                result=replace(result,labels=repaired[self.inverse],dimensions=dimensions[self.inverse])
                result.stats.update(fragment_clusters=clusters,fragment_points=points)
        return result

    def _absorb_fragments(self,labels,types):
        sizes=np.bincount(labels)
        cap=2*self.config.neighbors
        hosted=sizes>=2*cap
        small=(sizes[labels]<=cap)&(types<3)
        candidates=np.flatnonzero(small)
        host=(types==2)&hosted[labels]
        if not len(candidates) or len(np.unique(labels[host]))<2:
            return labels,types,0,0
        radii=2.1*self.spacing[candidates]
        if self.config.minimum_gap is not None:
            radii=np.minimum(radii,np.nextafter(self.config.minimum_gap,0.))
        neighborhoods=self.tree.query_ball_point(self.points[candidates],radii)
        replacement=np.full(self.n,-1,dtype=int)
        dual=np.zeros(self.n,dtype=bool)
        for p,ids,radius in zip(candidates,neighborhoods,radii):
            ids=np.asarray(ids,dtype=int)
            ids=ids[host[ids]]
            nearby=np.unique(labels[ids])
            choices=[]
            for label in nearby:
                sample=self.points[ids[labels[ids]==label]]-self.points[p]
                if len(sample)<3:
                    continue
                center=sample.mean(axis=0)
                centered=sample-center
                eig,axes=np.linalg.eigh(centered.T@centered/len(sample))
                if eig[1]<.035*self.spacing[p]**2 or eig[0]>.25*eig[1]:
                    continue
                normal=axes[:,0]
                residual=abs(center@normal)
                if residual>.70*self.spacing[p]:
                    continue
                closest=np.linalg.norm(sample,axis=1).min()
                choices.append((residual/self.spacing[p]+.30*closest/radius,label,normal))
            if not choices:
                continue
            replacement[p]=min(choices,key=lambda c:(c[0],c[1]))[1]
            normals=np.asarray([c[2] for c in choices])
            dual[p]=np.any(np.abs(normals@normals.T)<self.cosine)
        choices=np.unique(labels[candidates])
        feasible=np.bincount(labels[replacement>=0],minlength=len(sizes))
        two_hosts=np.bincount(labels[dual],minlength=len(sizes))
        accepted=choices[(feasible[choices]==sizes[choices])&
                         (two_hosts[choices]>.80*sizes[choices])]
        if not len(accepted):
            return labels,types,0,0
        changed=np.isin(labels,accepted)
        new=labels.copy()
        new[changed]=replacement[changed]
        dims=types.copy()
        dims[changed]=2
        return np.unique(new,return_inverse=True)[1],dims,len(accepted),int(changed.sum())
