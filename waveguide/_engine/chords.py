"""Observed shell chords, conditioned simplices and overlapping plane hypotheses."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from waveguide._engine.cap import intrinsic_certificate, match_planes
from waveguide._engine.evaluate import write_csv
from waveguide._engine.pressure import fixture, RELAY_STAGE
from waveguide._engine.solid import SphericalHash, compile_geometry
from waveguide._engine.waveguide_v02 import SphericalWaveguide, directions, unit


GEOMETRIC_EPS=0.94
RADII=(4.25,6.25,8.25)
ANGLES=(35.,105.)
PLANE_BAND=np.sin(np.deg2rad(9.))


class ChordProbe(SphericalWaveguide):
    """Calibrate a near-coincident sampling packet against its observed outer ring."""

    def __init__(self,points,stage=RELAY_STAGE,config=None):
        if config is None:
            super().__init__(points,stage)
        else:
            super().__init__(points,stage,config)
        self._calibrate()

    @classmethod
    def share_geometry(cls,model):
        """Reuse the normal entry point's actual graph, spacing and spatial tree."""
        probe=cls.__new__(cls)
        for name in ("points","n","config","cosine","sine","tree","spacing","search_scale",
                     "frames","planar","edges"):
            setattr(probe,name,getattr(model,name))
        probe.stage=RELAY_STAGE
        probe.launch=directions()
        probe.ray_count=0
        probe.bridges=[]
        probe._escape_neighbors={}
        probe._calibrate()
        if not probe.recalibrated:
            probe._prepare_neighbors()
        return probe

    def _calibrate(self):
        self.recalibrated=0
        if self.n<9:
            return
        distances,_=self.tree.query(self.points,k=9)
        small=distances<=.23*distances[:,[-1]]
        first=np.where(~small,distances,np.inf).min(axis=1)
        last=np.where(small,distances,0.).max(axis=1)
        clustered=(small.sum(axis=1)>=3)&(first>=4.*last)&(self.spacing<.40*first)
        self.recalibrated=int(clustered.sum())
        if not self.recalibrated:
            return
        self.spacing=np.where(clustered,first,self.spacing)
        reach=2.2*self.spacing
        if self.config.minimum_gap is not None:
            reach=np.minimum(reach,np.nextafter(self.config.minimum_gap,0.))
        edges=[]
        for p,ids in enumerate(self.tree.query_ball_point(self.points,reach)):
            q=np.asarray(ids)
            length=np.linalg.norm(self.points[q]-self.points[p],axis=1)
            if clustered[p]:
                entirely_smaller=clustered[q] & (length < .45*np.minimum(first[p],first[q]))
            else:
                entirely_smaller=np.zeros(len(q),dtype=bool)
            edges.append(q[(q!=p)&(length<=reach[q])&~entirely_smaller])
        self.edges=edges
        self._prepare_neighbors()

    def _prepare_neighbors(self):
        width=max(1,max(map(len,self.edges)))
        self.near=np.broadcast_to(np.arange(self.n)[:,None],(self.n,width)).copy()
        for p,ids in enumerate(self.edges):
            self.near[p,:len(ids)]=ids


def endpoints(model,origin,bank,r):
    anchor=model.points[origin]
    hits=[]
    for i,k in enumerate(bank.count):
        if k<2:
            continue
        path=model.points[bank.anchor[i,:k+1]]-anchor
        scale=np.linalg.norm(path,axis=1)
        crossing=np.flatnonzero(scale>=r)
        if not len(crossing):
            continue
        j=int(crossing[0])
        if j==0:
            continue
        a=path[j-1]
        ds=path[j]-a
        ab=a@ds
        c=ds@ds
        t=(-ab+np.sqrt(max(0.,ab**2+c*(r*r-a@a))))/c
        q=a+t*ds
        if len(hits)==0 or np.max(np.asarray(hits)@q) < r*r*np.cos(np.deg2rad(5)):
            hits.append(q)
    return np.asarray(hits).reshape(-1,3)


def query_graph(near,q,origin,eps):
    v=unit(q)
    i,j=np.triu_indices(len(q),1)
    cos=np.einsum("ij,ij->i",v[i],v[j])
    use=(cos>=np.cos(np.deg2rad(ANGLES[1])))&(cos<=np.cos(np.deg2rad(ANGLES[0])))
    i,j=i[use],j[use]
    factor=np.array([.25,.5,.75])
    points=origin+q[i,None,:]*(1-factor[None,:,None])+q[j,None,:]*factor[None,:,None]
    live=near(points.reshape(-1,3),eps).reshape(-1,3).all(axis=1)
    adjacency=np.zeros((len(q),len(q)),dtype=bool)
    adjacency[i[live],j[live]]=True
    adjacency|=adjacency.T
    return adjacency


def indexed_triangles(A):
    triples=[]
    for a,b in zip(*np.nonzero(np.triu(A,k=1))):
        finish=np.flatnonzero(A[a]&A[b]&(np.arange(len(A))>b))
        triples.extend((a,b,c) for c in finish)
    return np.asarray(triples,dtype=int).reshape(-1,3)


def inball_test(near,origin,tetrahedra,eps,min_radius_ratio=1.18,diagnostics=None):
    a,b,c=tetrahedra.transpose(1,0,2)
    areas=np.column_stack((np.linalg.norm(np.cross(b,c),axis=1),
                           np.linalg.norm(np.cross(c,a),axis=1),
                           np.linalg.norm(np.cross(a,b),axis=1),
                           np.linalg.norm(np.cross(b-a,c-a),axis=1)))
    total=areas.sum(axis=1)
    radius=np.abs(np.einsum("ij,ij->i",a,np.cross(b,c)))/total
    if diagnostics is not None:
        diagnostics["inball_candidate_count"] = diagnostics.get("inball_candidate_count",0)+len(radius)
        if len(radius):
            diagnostics["inball_max_radius_ratio"] = max(
                diagnostics.get("inball_max_radius_ratio",0.),
                float(np.max(radius)/max(eps,1e-15)))
    use=radius>=min_radius_ratio*eps
    if diagnostics is not None:
        diagnostics["inball_eligible_count"] = diagnostics.get("inball_eligible_count",0)+int(use.sum())
    if not use.any():
        return False
    # A single valid inball is enough, so query the best-resolved balls first.
    indices=np.flatnonzero(use)
    order=indices[np.argsort(-radius[indices],kind="stable")]
    a,b=a[order],b[order]
    radius=radius[order]
    weight=areas[order,:3]/total[order,None]
    centers=origin+np.einsum("ni,nij->nj",weight,tetrahedra[order])
    x=unit(a)
    y=unit(b-np.einsum("ij,ij->i",b,x)[:,None]*x)
    frame=np.stack((x,y,np.cross(x,y)),axis=1)
    stencil=np.einsum("ki,nij->nkj",directions(28),frame)
    for start in range(0,len(centers),16):
        group=slice(start,start+16)
        points=centers[group,None]+(.96*radius[group])[:,None,None]*stencil[group]
        passed=near(points.reshape(-1,3),eps).reshape(-1,28).all(axis=1)
        if diagnostics is not None:
            diagnostics["inball_candidates_tested"] = (
                diagnostics.get("inball_candidates_tested",0)+len(centers[group]))
            diagnostics["inball_occupancy_passes"] = (
                diagnostics.get("inball_occupancy_passes",0)+int(passed.sum()))
        if passed.any():
            return True
    return False


def fill_test(near,q,origin,triangles,eps,r,test_inball=False,
              min_radius_ratio=1.18,diagnostics=None):
    if diagnostics is not None:
        diagnostics["graph_triangles"] = diagnostics.get("graph_triangles",0)+len(triangles)
    if not len(triangles):
        return np.zeros(2,dtype=bool)
    v=q[triangles]/r
    determinant=np.abs(np.einsum("ij,ij->i",v[:,0],np.cross(v[:,1],v[:,2])))
    useful=np.flatnonzero(determinant>=.40)
    if not len(useful):
        return np.zeros(2,dtype=bool)
    # Ordered largest first for stable limits, without taking a single fortunate triangle.
    useful=useful[np.argsort(-determinant[useful],kind="stable")]
    samples=q[triangles[useful]]
    vec=unit(samples.sum(axis=1))
    ray=origin + r*vec[:,None,:]*np.array([.5,.75,1.])[None,:,None]
    radial=near(ray.reshape(-1,3),eps).reshape(-1,3).all(axis=1)
    if not radial.any():
        return np.zeros(2,dtype=bool)
    # An inradius-aware interior stencil inside the actual tetrahedron.
    a=samples[radial]
    weights=np.array([[.25,.25,.25],[.40,.20,.20],[.20,.40,.20],[.20,.20,.40]])
    bulk=origin+np.einsum("si,nij->nsj",weights,a)
    inside=near(bulk.reshape(-1,3),eps).reshape(-1,len(weights)).all(axis=1)
    accepted=bool(inside.any())
    if accepted and test_inball:
        accepted=inball_test(near,origin,a[inside],eps,
                             min_radius_ratio=min_radius_ratio,diagnostics=diagnostics)
    return np.array([True,accepted])


def maximal_cliques(adjacency):
    n=len(adjacency)
    near=[sum(1<<int(j) for j in np.flatnonzero(row)) for row in adjacency]
    out=[]
    def walk(chosen,p,x):
        if not (p|x):
            if len(chosen)>=3:
                out.append(chosen)
            return
        candidates=p|x
        pivot=-1
        best=-1
        while candidates:
            bit=candidates&-candidates
            j=bit.bit_length()-1
            score=(near[j]&p).bit_count()
            if score>best:
                pivot,best=j,score
            candidates^=bit
        todo=p&~near[pivot]
        while todo:
            bit=todo&-todo
            j=bit.bit_length()-1
            walk((*chosen,j),p&near[j],x&near[j])
            p&=~bit
            x|=bit
            todo^=bit
    walk((),(1<<n)-1,0)
    return out


def facets(q,adjacency):
    v=unit(q)
    modes=[]
    for group in maximal_cliques(adjacency):
        sample=v[list(group)]
        eig,axes=np.linalg.eigh(sample.T@sample/len(sample))
        if eig[0]<=.040 and eig[1]>=.09:
            normal=axes[:,0]
            modes.append((group,normal))
    # A local planar chart can have several maximal cliques because of the
    # angle window. Group their normals, leaving intersection rays shareable.
    result=[]
    used=[]
    for group,n in sorted(modes,key=lambda r:-len(r[0])):
        found=False
        for i,existing in enumerate(result):
            if abs(existing@n)>=np.cos(np.deg2rad(17)):
                used[i].update(group)
                found=True
                break
        if not found:
            result.append(n)
            used.append(set(group))
    return result,used,len(modes)


def chord_planes(graphs):
    """Let each verified chord vote for its plane, sharing intersection rays."""
    directions=[]
    start=[]
    end=[]
    offset=0
    for q,adjacency in graphs:
        a,b=np.nonzero(np.triu(adjacency,k=1))
        if not len(a):
            continue
        directions.append(unit(q))
        start.append(a+offset)
        end.append(b+offset)
        offset+=len(q)
    if not start:
        return []
    v=np.concatenate(directions)
    a,b=np.concatenate(start),np.concatenate(end)
    hypotheses=unit(np.cross(v[a],v[b]))

    def weights(normals):
        error=np.abs(normals@v.T)
        d=np.maximum(error[:,a],error[:,b])
        return np.square(np.maximum(0.,1.-np.square(d/PLANE_BAND)))

    initial=weights(hypotheses).sum(axis=1)
    selected=[]
    for i in np.argsort(-initial,kind="stable"):
        if initial[i]<4. or len(selected)>=32:
            break
        n=hypotheses[i]
        if selected and np.max(np.abs(np.asarray(selected)@n))>=np.cos(np.deg2rad(6)):
            continue
        selected.append(n)
    if not selected:
        return []
    refined=[]
    for n in selected:
        for _ in range(2):
            w=weights(n[None])[0]
            mass=np.bincount(a,w,minlength=len(v))+np.bincount(b,w,minlength=len(v))
            eig,axes=np.linalg.eigh((v.T*mass)@v/max(mass.sum(),1e-15))
            n=axes[:,0]
        if eig[1]>=.11:
            refined.append(n)
    if not refined:
        return []
    evidence=weights(np.asarray(refined))
    totals=evidence.sum(axis=1)
    modes=[]
    # Compare independent chords. Shared rays remain available for any plane.
    overlap=np.zeros(len(a))
    for i in np.argsort(-totals,kind="stable"):
        if totals[i]<max(4.,.14*totals.max()):
            break
        normal=refined[i]
        new=np.maximum(0.,evidence[i]-overlap).sum()
        if new<max(4.,.46*totals[i]):
            continue
        if modes and np.max(np.abs(np.asarray(modes)@normal))>=np.cos(np.deg2rad(16)):
            continue
        modes.append(normal)
        overlap=np.maximum(overlap,evidence[i])
    return modes


def curved_support(model,seed,bank,near,pitch):
    """Confirm one locally bent 2D patch with its own quadratic chords."""
    p=model.points[seed]
    k=min(24,model.n)
    distance,ids=model.tree.query(p,k=k)
    local=model.points[ids[distance<=3.1*pitch]]-p
    if len(local)<9:
        return None
    centered=local-local.mean(axis=0)
    values,basis=np.linalg.eigh(centered.T@centered/len(centered))
    if values[1]<.15*pitch**2 or values[0]>.13*values[1]:
        return None
    normal=basis[:,0]
    tangent=basis[:,1:]

    def design(uv):
        u,v=uv.T
        return np.column_stack((u,v,u*u/2,u*v,v*v/2))

    features=design(local@tangent/pitch)
    w=local@normal/pitch
    coef=np.linalg.lstsq(features,w,rcond=None)[0]
    if np.linalg.norm(coef[2:])<.045 or np.quantile(np.abs(w-features@coef),.9)>.17:
        return None
    q=endpoints(model,seed,bank,2.75*pitch)
    if len(q)<5:
        return None
    uv=q@tangent/pitch
    explained=np.abs(q@normal/pitch-design(uv)@coef)<=.30
    if explained.mean()<.8:
        return None
    uv=uv[explained]
    va=unit(uv)
    a,b=np.triu_indices(len(uv),1)
    dot=np.einsum("ij,ij->i",va[a],va[b])
    pair=(dot>=np.cos(np.deg2rad(ANGLES[1])))&(dot<=np.cos(np.deg2rad(ANGLES[0])))
    a,b=a[pair],b[pair]
    t=np.array([.25,.5,.75])[None,:,None]
    sample=(1-t)*uv[a,None]+t*uv[b,None]
    flat=sample.reshape(-1,2)
    target=p+pitch*(flat@tangent.T+(design(flat)@coef)[:,None]*normal)
    passed=near(target,.83*pitch).reshape(-1,3).all(axis=1)
    adjacency=np.zeros((len(uv),len(uv)),dtype=bool)
    adjacency[a[passed],b[passed]]=True
    adjacency|=adjacency.T
    if len(indexed_triangles(adjacency))<2:
        return None
    corrected=unit(normal-tangent@coef[:2])
    return corrected


def chord_decode(model,seed,kernel=None,launch_count=64,readout=None,details=None,grid=None,
                 test_inball=False,short_circuit=False,min_radius_ratio=1.18,diagnostics=None):
    bank=model.probe(seed,directions(launch_count)) if readout is None else readout
    p=model.points[seed]
    scale=float(model.spacing[seed])
    create_grid=grid is None and kernel is not None
    if create_grid:
        grid=SphericalHash(kernel,model.points,float(np.median(model.spacing)))
    try:
        near=grid.query if grid is not None else lambda x,r: model.tree.query(x)[0]<=r
        bookkeeping=[]
        planes=[]
        plane_support=0
        graphs=[]
        for rscale in RADII:
            r=scale*rscale
            eps=GEOMETRIC_EPS*scale
            q=endpoints(model,seed,bank,r)
            if len(q):
                q=q[near(p+q,eps)]
            adjacency=query_graph(near,q,p,eps)
            triangles=indexed_triangles(adjacency)
            radial,simplex=fill_test(near,q,p,triangles,eps,r,test_inball,
                                     min_radius_ratio=min_radius_ratio,diagnostics=diagnostics)
            bookkeeping.append((len(q),int(np.count_nonzero(adjacency)//2),len(triangles),
                                bool(radial),bool(simplex)))
            if simplex and short_circuit and details is None:
                return True,[],bookkeeping
            graphs.append((q,adjacency))
            if details is not None and not simplex and len(triangles):
                normals,support,_=facets(q,adjacency)
                count=sum(len(t) for t in support)
                if (min(3,len(normals)),count)>(min(3,len(planes)),plane_support):
                    planes,plane_support=normals,count
        solid=any(x[4] for x in bookkeeping)
        if details is not None:
            details["clique_planes"]=planes
        if solid:
            return True,[],bookkeeping
        chart=curved_support(model,seed,bank,near,scale)
        if details is not None:
            details["curved_support"]=chart is not None
        return False,([chart] if chart is not None else chord_planes(graphs)),bookkeeping
    finally:
        if create_grid:
            grid.close()


def shell(radius=9.):
    # A surface-only sphere with the seed at the south pole.
    return np.vstack((radius*directions(1408)+np.array([0.,0.,radius]),np.zeros((1,3))))


def auxiliary(geometry):
    if geometry.startswith("sphere_shell"):
        return shell(float(geometry.split("_")[-1]))
    t=np.arange(-12.,13.)
    yy=np.arange(-12.,13.)
    if geometry=="crossed_lines":
        return np.vstack((np.c_[t,np.zeros((len(t),2))],
                          np.c_[.45*t,.893*t,np.zeros_like(t)]))
    if geometry=="flat_corner":
        t=np.arange(0.,13.)
    u,v=[a.ravel() for a in np.meshgrid(t,yy if geometry!="flat_corner" else t)]
    if geometry=="bent_sheet":
        theta=u/6
        return np.c_[6*np.sin(theta),v,6*(1-np.cos(theta))]
    return np.c_[u,v,np.zeros_like(u)]


def case(geo,sampling,t,base,kernel,compare=False,test_inball=False,compare_cap=True):
    number=base+100*("uniform","uneven","jitter").index(sampling)+t
    primary=geo in ("sheets","cube_corner")
    xyz=fixture(geo,sampling,np.random.default_rng(number)) if primary else auxiliary(geo)
    rotation=Rotation.random(random_state=np.random.default_rng(number+500)).as_matrix()
    x=xyz@rotation.T
    model=ChordProbe(x)
    seed=int(np.linalg.norm(model.points,axis=1).argmin())
    start=perf_counter()
    details={}
    alive,n,logs=chord_decode(model,seed,kernel,details=details,test_inball=test_inball)
    seconds=perf_counter()-start
    if compare:
        kd=chord_decode(model,seed,test_inball=test_inball)
        assert kd[0]==alive and kd[2]==logs
    cap_result,cap_time=None,None
    if primary and compare_cap:
        model_cap=SphericalWaveguide(x,RELAY_STAGE)
        start=perf_counter()
        bank=model_cap.probe(seed,directions(192))
        bands=[b for b in model_cap.decode(bank) if b.dimension==3]
        passed=[]
        for b in bands:
            ids=bank.anchor[b.rays,2:]
            q=model_cap.points[np.unique(ids[ids>=0])]-model_cap.points[seed]
            use=np.linalg.norm(q,axis=1)>=2*model_cap.spacing[seed]
            passed.append(intrinsic_certificate(unit(q[use]),16.))
        cap_result=bool(any(passed))
        cap_time=perf_counter()-start
    return {"geometry":geo,"sampling":sampling,"trial":t,"seed_base":base,
            "chord_3d":alive,"radial_only_3d":any(x[3] for x in logs),
            "plane_modes":len(n),"all_three_planes":match_planes(n,rotation)==3 if geo=="sheets" else None,
            "clique_modes":len(details["clique_planes"]),
            "clique_three":match_planes(details["clique_planes"],rotation)==3 if geo=="sheets" else None,
            "recalibrated_points":model.recalibrated,"seed_pitch":model.spacing[seed],
            "curved_support":details.get("curved_support",False),
            "rays":64,"chord_seconds":seconds,"cap192_3d":cap_result,"cap_seconds":cap_time,
            "shell_counts":json.dumps(logs)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("results/chord"))
    p.add_argument("--rotations",type=int,default=24)
    p.add_argument("--test-inball",action="store_true")
    p.add_argument("--skip-cap",action="store_true")
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    kernel=compile_geometry(args.out/"spatial.so")
    rows=[]
    for base in (15000,51031,72031):
        for g in ("sheets","cube_corner"):
            for s in ("uniform","uneven","jitter"):
                for t in range(args.rotations):
                    rows.append(case(g,s,t,base,kernel,compare=t<2,test_inball=args.test_inball,
                                     compare_cap=not args.skip_cap))
    for geometry in ("sphere_shell_5","sphere_shell_9","sphere_shell_15",
                     "crossed_lines","flat_corner","bent_sheet"):
        for t in range(16):
            rows.append(case(geometry,"uniform",t,65031,kernel,compare=t<2,
                             test_inball=args.test_inball,compare_cap=False))
    write_csv(args.out/"pressure.csv",rows)


if __name__=="__main__":
    main()
