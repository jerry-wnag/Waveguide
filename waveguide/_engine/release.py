"""Point-ownership and intersection decisions over the existing Waveguide probes."""
from dataclasses import replace

import numpy as np

from waveguide._engine.hybrid import ChordSurface


class WaveguideV1(ChordSurface):
    def __init__(self,points,*,soft_shell=False,intersection_fragments=False,rank_guard=True,
                 exterior_witness=True,inball_min_ratio=1.18,**kwargs):
        super().__init__(points,test_inball=True,inball_min_ratio=inball_min_ratio,**kwargs)
        self.soft_shell=soft_shell
        self.intersection_fragments=intersection_fragments
        self.rank_guard=rank_guard
        self.exterior_witness=exterior_witness

    def fit(self,**kwargs):
        self._volume_masks=(np.zeros(self.n,dtype=bool),np.zeros(self.n,dtype=bool))
        result=super().fit(**kwargs)
        hard,volume=self._volume_masks
        result.stats["hard_shell_points"]=int(hard.sum())
        result.stats["shell_overrides"]=int(np.count_nonzero(
            (volume&~hard)&(result.dimensions[self._original]<3)))
        assert np.all(result.dimensions[hard[self.inverse]]==3)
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
