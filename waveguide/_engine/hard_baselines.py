"""Matched all-label Tensor Voting and SMCE comparisons on archived coordinates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from waveguide._engine.evaluate import archive_specs, score, write_csv
from waveguide._engine.external import LocalGeometry, classify, consensus_dimension, partition


class SparseAffinity:
    def __init__(self,weights):
        self.weights=weights.maximum(weights.T).tocsr()
        self.n=weights.shape[0]
        self.components,self.labels=connected_components(self.weights)
        self.values=None
        if self.components<=12:
            degree=np.asarray(self.weights.sum(axis=1)).ravel()
            scaling=diags(1./np.sqrt(np.maximum(degree,1.e-12)))
            normalized=scaling@self.weights@scaling
            initial=np.random.default_rng(11209).normal(size=self.n)
            vals,vecs=eigsh(normalized,k=min(13,self.n-1),which="LA",v0=initial,tol=1.e-6)
            order=np.argsort(vals)[::-1]
            self.values,self.vectors=vals[order],vecs[:,order]

    def cluster(self,known_count=None):
        if self.values is None and known_count is None:
            return self.labels.copy()
        if self.values is None:
            degree=np.asarray(self.weights.sum(axis=1)).ravel()
            scaling=diags(1./np.sqrt(np.maximum(degree,1.e-12)))
            initial=np.random.default_rng(11209).normal(size=self.n)
            vals,vecs=eigsh(scaling@self.weights@scaling,k=known_count,which="LA",
                            tol=1.e-6,v0=initial)
            vectors=vecs[:,np.argsort(vals)[::-1]]
        else:
            vectors=self.vectors
        count=known_count
        if count is None:
            k=np.arange(max(1,self.components),len(self.values))
            if not len(k):
                return self.labels.copy()
            count=int(k[np.argmax(self.values[k-1]-self.values[k])])
        if count==1:
            return np.zeros(self.n,dtype=int)
        embedding=vectors[:,:count]
        embedding=embedding/np.maximum(np.linalg.norm(embedding,axis=1)[:,None],1.e-12)
        return KMeans(n_clusters=count,n_init=10,random_state=126).fit_predict(embedding)


def tensor_field(x,k,scale):
    """Two passes of Wu et al.'s distance-weighted closed-form vote (Eq. 11)."""
    g=LocalGeometry(x,k)
    dx=x[g.neighbors[:,1:]]-x[:,None]
    distance=g.distance[:,1:]
    direction=dx/np.maximum(distance[:,:,None],1.e-12)
    pitch=np.maximum(g.distance[:,2],1.e-9)
    local=scale*np.sqrt(pitch[:,None]*pitch[g.neighbors[:,1:]])
    decay=np.exp(-np.square(distance/local))
    rr=direction[:,:,:,None]*direction[:,:,None,:]
    identity=np.eye(3)
    reflection=identity-2.*rr
    attenuation=identity-1.5*rr
    tensor=np.eye(3)[None].repeat(len(x),axis=0)
    for _ in range(2):
        source=tensor[g.neighbors[:,1:]]
        accumulated=np.sum((reflection@source@attenuation)*decay[:,:,None,None],axis=1)
        accumulated=(accumulated+accumulated.transpose(0,2,1))*.5
        values,frames=np.linalg.eigh(accumulated)
        values=np.maximum(values,0.)
        tensor=(frames*(values/np.maximum(values.sum(axis=1,keepdims=True),1.e-16))[:,None,:]
                )@frames.transpose(0,2,1)
    g.frames=frames
    return g,values


def tensor_labels(g,eig,isotropic,penalty,count):
    volume=eig[:,0]>=isotropic*np.maximum(eig[:,2],1.e-15)
    structure=np.where(eig[:,1]-eig[:,0]>=eig[:,2]-eig[:,1],1,2)
    dim=np.where(volume,3,structure)
    labels=partition(g.embedding(dim,penalty),count)
    return labels,consensus_dimension(labels,dim)


class Smce:
    """Affine-constrained weighted sparse representation, with k nearest candidates."""
    def __init__(self,x,k):
        self.n,self.k=len(x),k
        distance,ids=cKDTree(x).query(x,k=k+1)
        self.distance=distance[:,1:]
        self.ids=ids[:,1:]
        self.u=(x[self.ids]-x[:,None])/np.maximum(self.distance[:,:,None],1.e-12)
        self.weight=self.distance/np.maximum(self.distance.sum(axis=1,keepdims=True),1.e-12)

    def coefficients(self,lam,iterations=360,rho=.30):
        U=self.u
        inverse=np.linalg.inv(rho*np.eye(3)+U.transpose(0,2,1)@U)

        def apply(v):
            return v-(U@(inverse@(U.transpose(0,2,1)@v[:,:,None])))[:,:,0]

        fixed=apply(np.ones((self.n,self.k)))
        fixed/=fixed.sum(axis=1,keepdims=True)
        threshold=lam*self.weight/rho
        z=np.broadcast_to(1./self.k,(self.n,self.k)).copy()
        dual=np.zeros_like(z)
        converged=np.zeros(self.n,dtype=bool)
        for step in range(iterations):
            mix=apply(z-dual)
            c=mix+(1.-mix.sum(axis=1,keepdims=True))*fixed
            before=z
            signal=c+dual
            z=np.sign(signal)*np.maximum(np.abs(signal)-threshold,0.)
            dual+=c-z
            if (step+1)%10==0:
                primal=np.linalg.norm(c-z,axis=1)
                change=rho*np.linalg.norm(z-before,axis=1)
                allowance=1.e-4*np.sqrt(self.k)
                converged=((primal<=allowance+1.e-3*np.maximum(np.linalg.norm(c,axis=1),
                                                              np.linalg.norm(z,axis=1)))
                           &(change<=allowance+1.e-3*rho*np.linalg.norm(dual,axis=1)))
                if converged.all():
                    break
        # Use the affine feasible iterate. Very small coefficients are numerical residuals.
        assert np.max(np.abs(c.sum(axis=1)-1.))<1.e-9
        return c,float(np.mean(converged)),step+1

    def embedding(self,c):
        weights=c/np.maximum(self.distance,1.e-12)
        signed=weights.sum(axis=1,keepdims=True)
        total=np.abs(weights).sum(axis=1,keepdims=True)
        denom=np.where(np.abs(signed)>.05*total,np.abs(signed),total)
        weights=np.abs(weights)/np.maximum(denom,1.e-12)
        weights[weights<.002*weights.max(axis=1,keepdims=True)]=0.
        row=np.repeat(np.arange(self.n),self.k)
        adjacency=coo_matrix((weights.ravel(),(row,self.ids.ravel())),shape=(self.n,self.n))
        adjacency.eliminate_zeros()
        return SparseAffinity(adjacency)


def smce_dimension(coefficient,labels):
    ranked=np.sort(np.abs(coefficient),axis=1)[:,::-1]
    dim=np.empty_like(labels)
    for k in np.unique(labels):
        idx=labels==k
        typical=np.median(ranked[idx],axis=0)
        dim[idx]=np.clip(np.count_nonzero(typical>.12*typical[0])-1,1,3)
    return dim


TV_GRID=list(product((12,26),(1.7,3.0),(.74,.88),(3.,)))
SMCE_GRID=list(product((24,48),(.35,1.5,6.)))
TWO_GRID=[(k,None,w,"eigengap") for k,w in product((8,16,24),(1.,4.,8.))]
METHODS=("TensorVoting","SMCE","TWO-NN auto","PCA auto","HDBSCAN","PCA K=3")


def tune_case(task):
    inputs,name=task
    with np.load(inputs/(name+".npz")) as f:
        x,y=f["points"],f["truth"]
    scores={}
    cached={}
    for conf in TV_GRID:
        k,s,balance,penalty=conf
        key=(k,s)
        if key not in cached:
            cached[key]=tensor_field(x,k,s)
        label,_=tensor_labels(*cached[key],balance,penalty,"eigengap")
        scores["TensorVoting",conf]=adjusted_rand_score(y,label)
    for k in np.unique([a for a,_ in SMCE_GRID]):
        model=Smce(x,int(k))
        for _,lam in (c for c in SMCE_GRID if c[0]==k):
            coeff,_,_=model.coefficients(lam)
            label=model.embedding(coeff).cluster()
            scores["SMCE",(int(k),lam)]=adjusted_rand_score(y,label)
    for conf in TWO_GRID:
        label,*_=classify("TWO-NN_graph",x,conf)
        scores["TWO-NN auto",conf]=adjusted_rand_score(y,label)
    return name,scores


def evaluate_case(task):
    inputs,out,name,phase,config=task
    with np.load(inputs/(name+".npz")) as f:
        x,y,d=f["points"],f["truth"],f["true_dimension"]
    metrics=[]
    predictions={}
    for method in METHODS:
        before=perf_counter()
        converged,steps=None,None
        reject=0.
        if method=="TensorVoting":
            k,scale,balance,penalty=config[method]
            labels,dim=tensor_labels(*tensor_field(x,k,scale),balance,penalty,"eigengap")
        elif method=="SMCE":
            k,lam=config[method]
            model=Smce(x,k)
            coefficient,converged,steps=model.coefficients(lam)
            labels=model.embedding(coefficient).cluster()
            dim=smce_dimension(coefficient,labels)
        else:
            name0={"TWO-NN auto":"TWO-NN_graph","HDBSCAN":"HDBSCAN"}.get(method,"PCA_spectral")
            labels,dim,reject=classify(name0,x,config[method])
        elapsed=perf_counter()-before
        assert len(labels)==len(x) and np.all(labels>=0)
        metrics.append({"case":name,"phase":phase,"method":method,"seconds":elapsed,
                        "pre_reassignment_fraction":reject,"smce_converged":converged,
                        "smce_iterations":steps,**score(labels,dim,y,d)})
        predictions[method]=labels
        if dim is not None:
            predictions[method+"_dimension"]=dim
    np.savez_compressed(out/f"{name}.npz",**predictions)
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,default=Path("inputs"))
    parser.add_argument("--output",type=Path,default=Path("v1_results/external"))
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--reuse-config",type=Path)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    specs=archive_specs(args.inputs)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        if args.reuse_config:
            config=json.loads(args.reuse_config.read_text())
        else:
            raw=list(executor.map(tune_case,[(args.inputs,n) for n,p,_ in specs if p=="development"]))
            candidates=[]
            config={}
            for method,grid in (("TensorVoting",TV_GRID),("SMCE",SMCE_GRID),("TWO-NN auto",TWO_GRID)):
                averages=[float(np.mean([s[method,c] for _,s in raw])) for c in grid]
                config[method]=grid[int(np.argmax(averages))]
                candidates.extend({"method":method,"configuration":json.dumps(c),"development_ari":a}
                                  for c,a in zip(grid,averages))
            config.update({"PCA auto":(24,.96,4.,"eigengap"),"PCA K=3":(8,.90,4.,3),
                           "HDBSCAN":(8,14,"eom")})
            write_csv(args.output/"development_grid.csv",candidates)
        (args.output/"config.json").write_text(json.dumps(config,indent=2)+"\n")
        print(config,flush=True)
        rows=[]
        tasks=[(args.inputs,args.output,n,p,config) for n,p,_ in specs]
        for scenario in executor.map(evaluate_case,tasks):
            rows.extend(scenario)
            print(scenario[0]["case"],[(r["method"],round(r["ari"],5)) for r in scenario],flush=True)
    write_csv(args.output/"metrics.csv",rows)


if __name__=="__main__":
    main()
