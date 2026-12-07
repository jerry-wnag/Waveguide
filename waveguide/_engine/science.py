"""Two reproducible 3D scientific simulations with independent reference labels."""
from itertools import product
from pathlib import Path
import argparse
import json

import numpy as np
from sklearn.metrics import adjusted_rand_score, f1_score

from waveguide._engine.evaluate import write_csv
from waveguide._engine.external import classify
from waveguide._engine.native import compile_kernel
from waveguide._engine.solid import compile_geometry
from waveguide._engine.verify import fit


class ParticleMesh:
    """Periodic gravity with cloud-in-cell deposition in an Einstein-de Sitter background."""
    def __init__(self,n):
        self.n=n
        self.size=n**3
        q=2*np.pi*np.fft.fftfreq(n)
        self.k=np.meshgrid(q,q,2*np.pi*np.fft.rfftfreq(n),indexing="ij",sparse=True)
        k2=sum(k*k for k in self.k)
        self.green=np.divide(1.,k2,out=np.zeros_like(k2),where=k2>0)
        self.k2=k2
        self.corners=np.array(list(product((0,1),repeat=3)))

    def stencil(self,x):
        ix=np.floor(x).astype(np.int64)
        fp=x-ix
        for corner in self.corners:
            ids=(ix+corner)%self.n
            weight=np.prod(np.where(corner,fp,1-fp),axis=1)
            yield (ids[:,0]*self.n+ids[:,1])*self.n+ids[:,2],weight

    def density(self,x):
        rho=np.zeros(self.size)
        for index,weight in self.stencil(x):
            rho+=np.bincount(index,weight,minlength=self.size)
        mass_error=abs(rho.sum()-len(x))/len(x)
        assert mass_error<5.e-12
        return rho.reshape((self.n,)*3)/(len(x)/self.size)-1

    def inverse(self,F):
        return np.fft.irfftn(F,s=(self.n,)*3,axes=(0,1,2))

    def force(self,x):
        spectrum=np.fft.rfftn(self.density(x))*self.green
        grid=np.column_stack([self.inverse(1j*k*spectrum).ravel() for k in self.k])
        acceleration=np.zeros_like(x)
        for index,w in self.stencil(x):
            acceleration+=w[:,None]*grid[index]
        return acceleration

    def initialize(self,seed,amplitude):
        rng=np.random.default_rng(seed)
        spectrum=np.fft.rfftn(rng.normal(size=(self.n,)*3))
        spectrum*=np.power(self.k2,.55)*np.exp(-2.8*self.k2)
        spectrum*=amplitude/max(self.inverse(spectrum).std(),1.e-12)
        displacement=np.column_stack([self.inverse(1j*k*self.green*spectrum).ravel()
                                       for k in self.k])
        axis=np.arange(self.n,dtype=float)+.5
        q=np.stack(np.meshgrid(axis,axis,axis,indexing="ij"),axis=-1).reshape(-1,3)
        return (q+displacement)%self.n,displacement

    def evolve(self,x,v,steps):
        step=np.log(1./.075)/steps
        drag=np.exp(-.25*step)
        impulse=3*(1.-drag)
        force=self.force(x)
        for _ in range(steps):
            v=drag*v+impulse*force
            x=(x+step*v)%self.n
            force=self.force(x)
            v=drag*v+impulse*force
        return x

    def tidal_types(self,x,smoothing,threshold):
        F=np.fft.rfftn(self.density(x))*np.exp(-.5*smoothing**2*self.k2)*self.green
        shape=(self.n,)*3
        tensor=np.empty((*shape,3,3))
        for i in range(3):
            for j in range(i+1):
                entry=self.inverse(self.k[i]*self.k[j]*F)
                tensor[...,i,j]=entry
                tensor[...,j,i]=entry
        collapse=(np.linalg.eigvalsh(tensor)>threshold).sum(axis=3)
        return np.asarray([0,2,1,3])[collapse]


def cosmology(seed,keep,grid=56,steps=42):
    pm=ParticleMesh(grid)
    points,velocity=pm.initialize(seed,.098)
    final=pm.evolve(points,velocity,steps)
    tidal=pm.tidal_types(final,1.35,.20)
    reference=tidal[tuple(np.floor(final).astype(int).T)]
    interior=np.flatnonzero(((final>=.10*grid)&(final<=.90*grid)).all(axis=1))
    chosen=np.random.default_rng(seed+17).choice(interior,min(keep,len(interior)),replace=False)
    meta={"kind":"Einstein-de Sitter particle-mesh","grid":grid,"steps":steps,
          "periodic_particles":grid**3,"tidal_smoothing_grid_cells":1.35,
          "tidal_lambda_threshold":.20,"source_seed":seed}
    return final[chosen],reference[chosen],None,meta


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def lidar(seed,keep):
    rng=np.random.default_rng(seed)
    az,el=np.meshgrid(np.deg2rad(np.arange(-115.,115.,.35)),
                      np.deg2rad(np.arange(-37.,36.,.42)))
    local=np.c_[np.cos(el.ravel())*np.cos(az.ravel()),np.cos(el.ravel())*np.sin(az.ravel()),
                np.sin(el.ravel())]
    panels=[([0,0,0],[1,0,0],[0,1,0],12,8,0),
            ([0,4,2.8],[1,0,0],[0,0,1],8,2.8,1),
            ([-8,.8,2.8],[0,1,0],[0,0,1],3.2,2.8,1),
            ([8,.8,2.8],[0,1,0],[0,0,1],3.2,2.8,1),
            ([0,1,5.6],[1,0,0],[0,1,0],8,3.0,1)]
    t=np.linspace(0,1,32)
    cable=np.c_[-8+16*t,-3.1+7.1*t,5.1-2.2*t*(1-t)]
    u=rng.normal(size=(265,3))
    foliage=unit(u)*rng.uniform(0.,1.,(len(u),1))**(1/3)*np.array([1.9,1.5,1.8])+[5.,-.7,2.75]
    foliage_radii=rng.uniform(.07,.185,len(foliage))
    captures,identity=[],[]
    for origin in map(np.array,([-7.,-9.,2.7],[1.,-8.5,2.9],[10.,-7.,3.8],[-3.,-7.,6.4])):
        heading=unit(-origin[:2])
        rotation=np.array([[heading[0],-heading[1],0.],[heading[1],heading[0],0.],[0.,0.,1.]])
        d=local@rotation.T
        hit=np.full(len(d),np.inf)
        label=np.full(len(d),-1,dtype=int)

        def consider(t,valid,idx):
            valid &= (t>.12)&(t<hit)
            hit[valid]=t[valid]
            label[valid]=idx

        for center,aa,bb,ru,rv,i in panels:
            a,b=np.array(aa),np.array(bb)
            normal=np.cross(a,b)
            nz=d@normal
            depth=np.divide((np.array(center)-origin)@normal,nz,out=np.zeros_like(nz),
                            where=np.abs(nz)>1.e-12)
            q=origin+d*depth[:,None]-center
            valid=(np.abs(q@a)<=ru)&(np.abs(q@b)<=rv)&(np.abs(nz)>1.e-12)
            consider(depth,valid,i)
        for a,b in zip(cable[:-1],cable[1:]):
            direction=unit(b-a)
            s=origin-a
            axis=d@direction
            perp=d-axis[:,None]*direction
            p=s-(s@direction)*direction
            qa=np.square(perp).sum(axis=1)
            qb=perp@p
            disc=qb*qb-qa*(p@p-.045**2)
            depth=(-qb-np.sqrt(np.maximum(disc,0.)))/np.maximum(qa,1.e-12)
            along=s@direction+depth*axis
            consider(depth,(disc>=0)&(along>=0)&(along<=np.linalg.norm(b-a)),2)
        for center,radius in zip(foliage,foliage_radii):
            p=origin-center
            b=d@p
            disc=b*b+radius*radius-p@p
            depth=-b-np.sqrt(np.maximum(disc,0.))
            consider(depth,disc>=0,3)
        seen=(label>=0)&(hit<45.)&(rng.uniform(size=len(hit))>.05)
        xy=origin+d[seen]*(hit[seen,None]+rng.normal(0,.017,(seen.sum(),1)))
        captures.append(xy)
        identity.append(label[seen])
    x=np.concatenate(captures)
    y=np.concatenate(identity)
    chosen=rng.choice(len(x),min(keep,len(x)),replace=False)
    codes=np.array([2,2,1,3])
    meta={"kind":"ray-cast LiDAR","source_seed":seed,"stations":4,
          "azimuth_step_DEG":.35,"elevation_step_DEG":.42,"range_error_std":.017,
          "dropout":.05,"returns_before_uniform_sampling":len(x),
          "cable_radius":.045,"labels":["ground","building","cable","foliage"]}
    return x[chosen],codes[y[chosen]],y[chosen],meta


def figures(out,name,x,ref,dim,cluster):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    palette=np.array(["#7890a0","#d7593d","#00888b","#785ab4"])
    fig=plt.figure(figsize=(12.8,5),layout="constrained",facecolor="#f3f6f7")
    for j,(a,title) in enumerate(((ref,"Independent reference"),(dim,"Waveguide v1.0"),
                                   (cluster%10,"Waveguide instances"))):
        ax=fig.add_subplot(1,3,j+1,projection="3d")
        ax.set_facecolor("#f3f6f7")
        color=palette[a] if j<2 else matplotlib.colormaps["tab10"](a/10.)
        ax.scatter(x[:,0],x[:,1],x[:,2],c=color,s=4,alpha=.73,linewidths=0,depthshade=False)
        ax.view_init(elev=23 if name=="lidar" else 21,azim=-59)
        ax.set_box_aspect(np.maximum(np.ptp(x,axis=0),1.e-5))
        ax.set_axis_off()
        ax.set_title(title,loc="left",fontsize=13,fontweight="medium")
    fig.suptitle("Ray-cast architectural LiDAR" if name=="lidar" else
                 "Particle-mesh cosmic web · T-web reference",x=.05,ha="left",fontsize=17)
    categories=["Void / unresolved","1D · filament","2D · sheet","3D · volume"]
    fig.legend(handles=[Line2D([0],[0],marker="o",linestyle="",color=c,label=l,markersize=6)
                        for c,l in zip(palette,categories)],
               loc="outside lower center",ncols=4,frameon=False)
    fig.savefig(out/f"{name}.png",dpi=185)
    fig.savefig(out/f"{name}.pdf")
    plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("v1_results/science"))
    p.add_argument("--points",type=int,default=8_000)
    p.add_argument("--which",nargs="+",choices=("cosmology","lidar"),
                   default=("cosmology","lidar"))
    args=p.parse_args(argv)
    out=args.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    compile_kernel(out/"trace.so")
    compile_geometry(out/"geometry.so")
    rows=[]
    for name in args.which:
        generator,seed=(cosmology,49103) if name=="cosmology" else (lidar,46107)
        x,d,y,meta=generator(seed,args.points)
        print(name,len(x),np.unique(d,return_counts=True),flush=True)
        mask=d>0
        _,_,r,t,_=fit("v1",x,seed,out)
        comparators=[("Waveguide v1.0",r.labels,r.dimensions,t)]
        for method,config in (("PCA_spectral",(24,.96,4.,"eigengap")),
                              ("HDBSCAN",(8,14,"eom"))):
            prediction,dimension,_=classify(method,x,config)
            comparators.append((method,prediction,dimension,None))
        for method,labels,dimension,time in comparators:
            rows.append({"scene":name,"method":method,"points":len(x),"void_reference":int((~mask).sum()),
                         "clusters":len(np.unique(labels)),"elapsed":time,
                         "instance_ari":None if y is None else adjusted_rand_score(y,labels),
                         "dimension_f1_nonvoid":None if dimension is None else f1_score(
                             d[mask],dimension[mask],labels=[1,2,3],average="macro",zero_division=0),
                         **{f"predicted_{dim}":None if dimension is None else int((dimension==dim).sum())
                            for dim in (0,1,2,3)}})
        np.savez_compressed(out/f"{name}.npz",points=x,reference_dim=d,predicted_dim=r.dimensions,
                            predicted_instance=r.labels,
                            reference_instance=np.full(len(x),-1) if y is None else y)
        meta["reference_dimension_counts"]=np.bincount(d,minlength=4).tolist()
        meta["crop_or_sampling"]="uniform in cropped observed points, no conditioning on reference class"
        (out/f"{name}.json").write_text(json.dumps(meta,indent=2)+"\n")
        figures(out,name,x,d,r.dimensions,r.labels)
        for this in rows[-3:]:
            print(this,flush=True)
        write_csv(out/"metrics.csv",rows)


if __name__=="__main__":
    main()
