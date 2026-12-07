"""Darboux charts and thickness-conditioned, real-anchor probes."""
from dataclasses import dataclass, replace
from math import ceil

import numpy as np

from waveguide._engine.baseline.waveguide import Ray, unit
from waveguide._engine.native import FastCore, address
from waveguide._engine.solid import SolidCore
from waveguide._engine.surface import SurfaceWaveguide


@dataclass
class FrameRay(Ray):
    widths: list
    triads: np.ndarray


class LocalFrame:
    def __init__(self, model):
        self.points=model.points
        self.pitch=model.spacing
        self.sin=model.sine
        k=min(16,model.n-1)
        distances,near=model.tree.query(self.points,k=k+1)
        self.near=near[:,1:]
        self.radii=distances[:,-1]
        self.distances=distances[:,1:]
        self.delta=self.points[near]-self.points[:,None]
        center=self.delta-self.delta.mean(axis=1,keepdims=True)
        eigen,axes=np.linalg.eigh(np.einsum("nki,nkj->nij",center,center)/center.shape[1])
        self.normal=axes[:,:,0]
        self.tangent=axes[:,:,1:]
        self.planar=((eigen[:,0]<=self.sin**2*eigen[:,1])
                     & (eigen[:,1]>=np.square(self.sin*self.pitch/2)))
        scale=np.maximum(self.radii,self.pitch)
        uv=np.einsum("nki,nij->nkj",self.delta,self.tangent)/scale[:,None,None]
        u,v=uv[:,:,0],uv[:,:,1]
        height=np.einsum("nki,ni->nk",self.delta,self.normal)/scale[:,None]
        features=np.stack((u,v,.5*u*u,u*v,.5*v*v),axis=2)
        weights=np.exp(-np.square(distances/scale[:,None]))
        target=height
        params=self._fit(features,target,weights)
        residual=target-np.einsum("nij,nj->ni",features,params)
        robust=np.maximum(np.median(np.abs(residual),axis=1)*2.8,.045*self.pitch/scale)
        weights=weights*np.minimum(1.,robust[:,None]/np.maximum(np.abs(residual),1e-12))
        params=self._fit(features,target,weights)
        residual=target-np.einsum("nij,nj->ni",features,params)
        self.width=np.quantile(np.abs(residual),.90,axis=1)*scale
        hess=params[:,[2,3,3,4]].reshape(-1,2,2)/scale[:,None,None]
        self.hessian=hess

    @staticmethod
    def _fit(features,target,weights):
        cov=np.einsum("nki,nk,nkj->nij",features,weights,features)
        rhs=np.einsum("nki,nk,nk->ni",features,weights,target)
        return np.linalg.solve(cov+np.eye(features.shape[-1])[None,:,:]*1e-3,rhs[:,:,None]).squeeze(2)

    def curvature(self,p,d):
        axis=d@self.tangent[p]
        return float(axis@self.hessian[p]@axis)

    def height(self,p,displacement):
        u=displacement@self.tangent[p]
        return .5*np.einsum("...i,ij,...j->...",u,self.hessian[p],u)


class WidthProfile:
    """Measure residual depth across a larger tangent footprint."""
    def __init__(self,model):
        k=min(72,model.n-1)
        distances,near=model.tree.query(model.points,k=k+1)
        h=distances[:,-1]
        delta=model.points[near]-model.points[:,None]
        centered=delta-delta.mean(axis=1,keepdims=True)
        values,axes=np.linalg.eigh(np.einsum("nki,nkj->nij",centered,centered)/len(near[0]))
        inner=delta[:,:max(3,(k+1)//2)].copy()
        inner-=inner.mean(axis=1,keepdims=True)
        _,small=np.linalg.eigh(np.einsum("nki,nkj->nij",inner,inner)/inner.shape[1])
        self.normal=axes[:,:,0]
        agreement=np.abs(np.einsum("ni,ni->n",small[:,:,0],self.normal))
        self.valid=((values[:,0]<=.48*values[:,1]) & (agreement>=model.cosine)
                    & (values[:,1]>=(.55*model.spacing)**2))
        uv=np.einsum("nki,nij->nkj",delta,axes[:,:,1:])/h[:,None,None]
        u,v=uv[:,:,0],uv[:,:,1]
        height=np.einsum("nki,ni->nk",delta,self.normal)/h[:,None]
        features=np.stack((np.ones_like(u),u,v,.5*u*u,u*v,.5*v*v),axis=2)
        mass=np.exp(-np.square(distances/h[:,None]))
        params=LocalFrame._fit(features,height,mass)
        residual=height-np.einsum("nki,ni->nk",features,params)
        self.width=np.quantile(np.abs(residual),.9,axis=1)*h


class DarbouxCore(FastCore):
    def __init__(self,points,*,frames=True,bootstrap=False,wide_footprint=False,
                 wide_profile_horizon=True,frame_kernel=None,**kwargs):
        if frames or bootstrap:
            kwargs.setdefault("guard_axis_ranks",False)
        super().__init__(points,**kwargs)
        self.frames_enabled=frames
        self.bootstrap=bootstrap
        self.wide_profile_horizon=wide_profile_horizon
        self.profile=None
        self.frame_kernel=frame_kernel
        self.extended=0
        self.frame_rays=0
        self.frame_steps=0
        if self.n>=3:
            self.chart=LocalFrame(self)
            if wide_footprint and bootstrap:
                self.profile=WidthProfile(self)
            self._plane_slack=np.maximum(.50*self.spacing,1.35*self.chart.width)
            self._candidate=[]
            for p,near in enumerate(self.chart.near):
                distances=self.chart.distances[p]
                mask=distances <= self.chart.radii[near]+1.e-12*self.spacing[p]
                if self.config.minimum_gap is not None:
                    mask &= distances < self.config.minimum_gap
                self._candidate.append(near[mask])
            if frame_kernel is not None and frames:
                size=np.asarray([len(ids) for ids in self._candidate])
                self._frame_width=max(1,int(size.max()))
                fields=(self.points,self.spacing,np.r_[0,size.cumsum(dtype=np.int64)],
                        np.concatenate(self._candidate).astype(np.int64),
                        self.chart.normal,self.chart.tangent,self.chart.hessian,
                        self.chart.planar.astype(np.uint8),self.chart.width,self._plane_slack,
                        self.chart.radii)
                self._frame_fields=tuple(np.ascontiguousarray(field) for field in fields)
                self._frame_addresses=tuple(map(address,self._frame_fields))

    def _wide_native(self,seed,direction,ratio):
        if self.width>=1024:
            return super().trace(seed,direction)
        steps=ceil(self.limit*ratio)
        limit=2*self.config.aspect*self.spacing[seed]*ratio
        result=np.empty(1)
        anchors=np.empty(steps+1,dtype=np.int64)
        centers=np.empty((steps+1,3))
        captured=np.empty((steps,self.width),dtype=np.int64)
        counts=np.empty(steps,dtype=np.int64)
        direction=np.ascontiguousarray(direction)
        n=self.native.trace(*self._field_addresses,self.cosine,self.sine,self.width,steps,
                            int(seed),address(direction),limit,address(result),address(anchors),
                            address(centers),address(captured),address(counts),0)
        return Ray(direction,anchors[:n+1].tolist(),centers[:n+1].copy(),
                   [captured[t,:counts[t]].copy() for t in range(n)],float(result[0]))

    def _track_width(self,ray):
        width=[]
        far=ray.anchors[2:]
        if len(far):
            for i in np.linspace(0,len(far)-1,min(3,len(far)),dtype=int):
                p=far[i]
                ti=i+2
                displacement=ray.centers[min(ti+1,len(ray.centers)-1)]-ray.centers[ti-1]
                length=np.linalg.norm(displacement)
                if length<=1.e-12*self.spacing[p]:
                    continue
                velocity=displacement/length
                ds=self.chart.delta[p]
                projected=np.abs(ds@velocity)
                support=(projected<=1.25*self.spacing[p])&(np.linalg.norm(ds,axis=1)>0)
                rad=ds[support]-(ds[support]@velocity)[:,None]*velocity
                if len(rad)>=5:
                    width.append(float(np.quantile(np.linalg.norm(rad,axis=1),.90)))
        return float(np.median(width)) if width else 0.

    def _native_darboux(self,seed,direction,steps,cap):
        buffers=getattr(self.local_buffers,"frames",None)
        t=ceil(3*self.limit) if self.bootstrap else self.limit
        width=self._frame_width
        if buffers is None:
            buffers=(np.empty(1),np.empty(t+1,dtype=np.int64),np.empty((t+1,3)),
                     np.empty((t,width),dtype=np.int64),np.empty(t,dtype=np.int64),
                     np.empty(t),np.empty((t+1,3,3)))
            self.local_buffers.frames=buffers
        result,anchors,centers,captured,counts,widths, triads=buffers
        v=np.ascontiguousarray(direction,dtype=float)
        n=self.frame_kernel.trace_frame(*self._frame_addresses,self.cosine,self.sine,
                                        width,steps,int(seed),address(v),cap,
                                        *map(address,buffers))
        return FrameRay(v,anchors[:n+1].tolist(),centers[:n+1].copy(),
                        [captured[t,:counts[t]].copy() for t in range(n)],float(result[0]),
                        widths[:n].tolist(),triads[:n+1].copy())

    def _darboux(self,seed,direction,target=None):
        width=self.chart.width[seed]
        if self.wide_profile_horizon and self.profile is not None and self.profile.valid[seed]:
            width=max(width,self.profile.width[seed])
        thickness=width/self.spacing[seed]
        factor=float(np.clip(thickness,1.,3.)) if self.bootstrap else 1.
        horizon=2*self.config.aspect*self.spacing[seed]
        cap=horizon*factor
        cap=min(cap,target) if target is not None else cap
        steps=ceil(self.limit*factor)
        if self.frame_kernel is None:
            ray=self._python_darboux(seed,direction,steps,cap)
        else:
            ray=self._native_darboux(seed,direction,steps,cap)
        self.frame_rays+=1
        self.frame_steps+=len(ray.samples)
        if factor>1. and ray.length>horizon:
            self.extended+=1
        return ray

    def _python_darboux(self,seed,direction,steps,cap):
        c=self.chart
        p=seed
        x=self.points[p]
        n=c.normal[p]
        v=unit(direction-(direction@n)*n)
        anchors=[p]
        centers=[x]
        triads=[(v,np.cross(n,v),n)]
        widths=[]
        samples=[]
        seen={p}
        length=0.
        for t in range(steps):
            b=np.cross(n,v)
            ids=self._candidate[p]
            real=self.points[ids]
            ds=real-x
            u=ds@v
            side=ds@b
            height=ds@n
            k=c.curvature(p,v)
            normal_error=np.abs(height-.5*k*u*u)
            normal_match=np.abs(c.normal[ids]@n)>=self.cosine
            stable=(normal_match & c.planar[ids])
            guessed_step=1.3*self.spacing[p]
            tangent_error=np.square(u-guessed_step)+np.square(side)
            take=((u>.12*self.spacing[p]) & (np.abs(side)<=u*self.sine/self.cosine)
                  & (normal_error<=self._plane_slack[p]) & stable
                  & (tangent_error<=c.radii[p]**2) & ~np.isin(ids,list(seen)))
            if not take.any():
                break
            ids=ids[take]
            q=self.points[ids]
            penalty=(tangent_error[take]+normal_error[take]**2)/self.spacing[p]**2
            weights=np.exp(penalty.min()-penalty)
            center=np.average(q,axis=0,weights=weights)
            chosen=int(ids[np.argmin(np.linalg.norm(q-center,axis=1))])
            new=c.normal[chosen]
            if n@new<0:
                new=-new
            rot=np.cross(n,new)
            turn=np.cross(rot,v)
            v=unit(v+turn+np.cross(rot,turn)/(1+n@new))
            movement=center-x
            stride=np.linalg.norm(movement)
            if t>=2:
                tangent=movement-(movement@new)*new
                if np.linalg.norm(tangent)>1e-12:
                    v=unit(.7*v+.3*unit(tangent))
            n=new
            length+=stride
            widths.append(float(c.width[p]))
            anchors.append(chosen)
            centers.append(center)
            triads.append((v,np.cross(n,v),n))
            samples.append(ids)
            seen.add(chosen)
            p,x=chosen,center
            if length>=cap:
                break
        return FrameRay(direction,anchors,np.asarray(centers),samples,length,widths,np.asarray(triads))

    def trace(self,seed,direction,target=None):
        if self.n<3:
            return super().trace(seed,direction,target)
        if (self.frames_enabled and self.chart.planar[seed] and
                abs(self.chart.normal[seed]@direction)<=self.sine):
            return self._darboux(seed,direction,target)
        ray=super().trace(seed,direction,target)
        if not self.bootstrap or target is not None:
            return ray
        if ray.length < 1.90*self.config.aspect*self.spacing[seed]:
            return ray
        width=self._track_width(ray)
        if (self.wide_profile_horizon and self.profile is not None and self.profile.valid[seed]
                and abs(self.profile.normal[seed]@direction)<=self.sine):
            width=max(width,self.profile.width[seed])
        factor=float(np.clip(width/self.spacing[seed],1.,3.))
        if factor<=1.08:
            return ray
        wide=self._wide_native(seed,direction,factor)
        if wide.length>ray.length+1e-10:
            self.extended+=1
            return wide
        return ray

    def _width(self,rays,reference_normal=None):
        rays=list(rays)
        base=super()._width(rays,reference_normal)
        if not self.bootstrap:
            return base
        measured=[]
        for ray in rays:
            if reference_normal is not None:
                if isinstance(ray,FrameRay):
                    measured.extend(ray.widths[2:])
                if self.profile is not None:
                    anchors=np.asarray(ray.anchors[2:],dtype=int)
                    if len(anchors):
                        normal=self._path_normals(ray,reference_normal)
                        aligned=np.abs(np.einsum("ij,ij->i",self.profile.normal[anchors],normal[2:]))
                        good=self.profile.valid[anchors]&(aligned>=self.cosine)
                        measured.extend(self.profile.width[anchors[good]])
            else:
                spread=self._track_width(ray)
                if spread>0:
                    measured.append(spread)
        return max(base,float(np.median(measured))) if measured else base


class VerifiedSurface(SurfaceWaveguide):
    def _charts(self):
        if self.config.neighbors!=8:
            return super()._charts()
        c=self.chart
        return c.normal,c.planar,(np.c_[np.zeros(self.n),c.distances],
                                  np.c_[np.arange(self.n),c.near])

    def refine(self,result,stage):
        assigned=result.dimensions==2
        if stage.merge and len(np.unique(result.labels[assigned]))<2:
            stage=replace(stage,merge=False)
        if (stage.grow and self.n>=3 and self.config.neighbors==8
                and not np.any(self.chart.planar&(result.dimensions<=1)[self._original])):
            stage=replace(stage,grow=False)
        return super().refine(result,stage)

    def __init__(self,points,**kwargs):
        super().__init__(points,**kwargs)
        _,self._original=np.unique(self.inverse,return_index=True)

    def _compatible_edges(self,normal,planar,chart=None):
        edges=super()._compatible_edges(normal,planar,chart)
        sizes=np.asarray([len(ids) for ids in edges])
        if not np.any(sizes):
            return edges
        a=np.repeat(np.arange(self.n),sizes)
        b=np.concatenate(edges)
        delta=self.points[b]-self.points[a]
        d=np.linalg.norm(delta,axis=1)
        direction=delta/d[:,None]
        na,nb=normal[a],normal[b].copy()
        nb[np.einsum("ij,ij->i",na,nb)<0]*=-1.
        average=na+nb
        average/=np.linalg.norm(average,axis=1)[:,None]
        co=np.abs(np.einsum("ij,ij->i",average,direction))
        span=np.linalg.norm(nb-na,axis=1)/d
        c=self.chart

        def curvature(indices):
            projection=np.einsum("ni,nij->nj",direction,c.tangent[indices])
            return np.abs(np.einsum("ni,nij,nj->n",projection,c.hessian[indices],projection))

        resolution=(.33*self.spacing[a]+.5*c.width[a])/np.square(d)
        selected=(co<=.24)&(span<=np.maximum(curvature(a),curvature(b))*1.5+resolution)
        offsets=np.r_[0,np.cumsum(np.bincount(a[selected],minlength=self.n))]
        remaining=b[selected]
        return [remaining[l:r] for l,r in zip(offsets[:-1],offsets[1:])]

    def _seams(self,labels,types,pairs,normals):
        """Estimate the two sides of a seam from their own assigned samples."""
        filtered=[np.empty(0,dtype=int) for _ in range(self.n)]
        charts={}

        def measured(p):
            if p not in charts:
                neighbors=self.chart.near[p]
                same=(labels[neighbors]==labels[p])&(types[neighbors]==2)
                xyz=self.points[np.r_[p,neighbors[same]]]
                if len(xyz)>=5:
                    delta=xyz-xyz.mean(axis=0)
                    eig,axes=np.linalg.eigh(delta.T@delta/len(xyz))
                    if eig[1]>=.07*self.spacing[p]**2 and eig[0]<=self.sine**2*eig[1]:
                        n=axes[:,0]
                        charts[p]=(n,float(np.quantile(np.abs(delta@n),.9)))
                        return charts[p]
                charts[p]=None
            return charts[p]

        for p in np.flatnonzero(types==2):
            candidates=pairs[p]
            candidates=candidates[(candidates>p)&(types[candidates]==2)&
                                  (labels[candidates]!=labels[p])]
            if not len(candidates):
                continue
            a=measured(p)
            if a is None:
                continue
            for q in candidates:
                b=measured(q)
                if b is None:
                    continue
                na,nb=a[0],b[0]
                if na@nb<0:
                    nb=-nb
                if na@nb<self.cosine:
                    continue
                delta=self.points[q]-self.points[p]
                distance=np.linalg.norm(delta)
                average=unit(na+nb)
                chord_error=abs(average@delta)
                curvature=np.linalg.norm(na-nb)/distance
                predicted=max(abs(self.chart.curvature(p,delta/distance)),
                              abs(self.chart.curvature(q,delta/distance)))
                resolution=.15*min(self.spacing[p],self.spacing[q])+max(a[1],b[1])
                if (chord_error<=min(.24*distance,resolution)
                        and curvature<=1.5*predicted+resolution/distance**2):
                    filtered[p]=np.append(filtered[p],q)
        # Each retained edge already compares two independent channel charts.
        return super()._seams(labels,types,filtered,np.tile([1.,0.,0.],(self.n,1)))

    def _expand(self,labels,types,paired,normal,planar):
        lock=self._protected_1d(types,normal)
        allowed=np.flatnonzero(planar & (types<=1) & ~lock)
        tangent=np.zeros_like(self.points)
        cost=np.full(self.n,np.inf)
        for channel in self.audit_channels:
            if channel.dimension!=1 or channel.confidence<1.:
                continue
            core=channel.core
            good=(types[core]==1)&(channel.distances<cost[core])
            tangent[core[good]]=channel.directions[good]
            cost[core[good]]=channel.distances[good]
        witness_normal=self._baseline_normals()
        count=0
        while len(allowed):
            accepted,targets=[],[]
            for p in allowed:
                support=paired[p][types[paired[p]]==2]
                choices=[]
                for label in np.unique(labels[support]):
                    side=support[labels[support]==label]
                    if len(side)<2:
                        continue
                    observed=witness_normal[side]
                    reliable=np.linalg.norm(observed,axis=1)>.9
                    if reliable.sum()>=2 and np.median(np.abs(observed[reliable]@tangent[p]))>self.sine:
                        continue
                    offsets=self.points[side]-self.points[p]
                    distances=np.linalg.norm(offsets,axis=1)
                    u=offsets/distances[:,None]
                    i,j=np.where(np.triu(np.abs(u@u.T)<=self.cosine,k=1))
                    if not len(i):
                        continue
                    # A separate interior observation must support the wedge.
                    local=self.chart.near[p]
                    q=self.points[local]-self.points[p]
                    r=q@(np.eye(3)-np.outer(normal[p],normal[p]))
                    for a,b in zip(i,j):
                        corner=offsets[a]+offsets[b]
                        length=min(distances[a],distances[b])
                        epsilon=min(.44*length,.72*self.spacing[p])
                        if epsilon<=0:
                            continue
                        aim=corner-(corner@normal[p])*normal[p]
                        height=self.chart.height(p,aim)
                        offset=r-aim
                        normal_error=np.abs(q@normal[p]-height)
                        present=((np.linalg.norm(offset,axis=1)<=epsilon) &
                                 (normal_error<=self._plane_slack[p]) &
                                 (local!=side[a])&(local!=side[b]))
                        if present.any():
                            choices.append(label)
                            break
                if len(choices)==1:
                    accepted.append(p)
                    targets.append(choices[0])
            if not accepted:
                break
            labels[accepted]=targets
            types[accepted]=2
            allowed=allowed[types[allowed]!=2]
            count+=len(accepted)
        return count


class FrameSurface(SurfaceWaveguide,DarbouxCore):
    pass


class VerifiedFrameSurface(VerifiedSurface,DarbouxCore):
    pass


class FullSurface(VerifiedSurface,DarbouxCore,SolidCore):
    pass
