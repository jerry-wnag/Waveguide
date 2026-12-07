"""Matched thickness and unknown-K benchmark with archived model choices."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from sklearn.metrics import adjusted_rand_score, f1_score

from waveguide._engine.evaluate import score, write_csv
from waveguide._engine.external import LocalGeometry, classify, density_cluster, partition
from waveguide._engine.waveguide_v015 import Waveguide015


MODES = ("HDBSCAN", "TWO-NN_graph", "PCA_spectral")


def scene(k, ratio, seed):
    rng = np.random.default_rng(seed)
    # Latent pitch is one unit. Surface width is 64 and curve span is 72.
    u, v = [x.ravel() for x in np.meshgrid(np.arange(-32., 33.), np.arange(-32., 33.))]
    sheet = np.c_[u, v, .0025*u*u + .002*v*v]
    normal = np.c_[-.005*u, -.004*v, np.ones_like(v)]
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    sheet_noise = normal * rng.uniform(-1., 1., (len(sheet), 1))
    t = np.arange(-36., 37.) + .31
    primary = np.c_[.002*t*t + .16*np.sin(seed)*t, .45*np.sin(t/6), t]
    primary_noise = tube_normal(t, primary, rng)
    clean = [primary, sheet]
    noise = [primary_noise, sheet_noise]
    dims = [1, 2]
    if k >= 3:
        points = np.column_stack([x.ravel() for x in np.meshgrid(*[np.arange(-5., 6.)]*3)])
        points = points[np.linalg.norm(points, axis=1) <= 5.] + [49., 11., 2.]
        clean.append(points)
        noise.append(np.zeros_like(points))
        dims.append(3)
    for i in range(max(0, k - 3)):
        curve = np.c_[t, np.sin(t/13 + i) + 56 + 14*i, .0015*t*t + 15.5]
        clean.append(curve)
        noise.append(tube_normal(t, curve, rng))
        dims.append(1)

    pitch = []
    parts = []
    for points, error in zip(clean, noise):
        h = np.median(cKDTree(points).query(points, k=3)[0][:, 2])
        pitch.append(float(h))
        parts.append(points + ratio*h*error)
    assert 64 / (2*max(pitch[1], 1e-9)*3) >= 10
    assert all(72 / (2*h*3) >= 10 for h, d in zip(pitch, dims) if d == 1)

    population = [len(p) for p in parts]
    coords = np.vstack(parts)
    truth = np.repeat(np.arange(k), population)
    dimension = np.repeat(dims, population)
    order = rng.permutation(len(coords))
    orientation = Rotation.random(random_state=rng).as_matrix()
    measured = [float(np.median(cKDTree(p).query(p, k=3)[0][:, 2])) for p in parts]
    return coords[order] @ orientation.T, truth[order], dimension[order], pitch, measured


def tube_normal(t, curve, rng):
    tangent = np.gradient(curve, t, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    b = np.cross(tangent, np.array([0., 1., 0.]))
    b /= np.linalg.norm(b, axis=1)[:, None]
    c = np.cross(tangent, b)
    angle = rng.uniform(0., 2.*np.pi, len(t))
    radius = np.sqrt(rng.uniform(0., 1., len(t)))
    return radius[:, None]*(b*np.cos(angle)[:, None] + c*np.sin(angle)[:, None])


def tune(dev):
    chosen, rows = {}, []
    grids = {"HDBSCAN": list(product((8, 16, 30, 60), (4, 8, 14), ("eom","leaf"))),
             "TWO-NN_graph": [(k,None,w,"eigengap") for k,w in product((16,48,96),(1.,4.))],
             "PCA_spectral": [(k,q,w,"eigengap")
                              for k,q,w in product((8,24,64,128),(.90,.96),(1.,4.))]}
    dim_scores = {}
    for method, grid in grids.items():
        scores = {config: [] for config in grid}
        for x, truth, dim, _, _ in dev:
            geometry, cached = {}, {}
            for config in grid:
                if method == "HDBSCAN":
                    labels, _ = density_cluster(x, *config)
                else:
                    k, retention, w, count = config
                    if k not in geometry:
                        geometry[k] = LocalGeometry(x, k)
                    if (k, retention) not in cached:
                        d = geometry[k].dimension(method, retention)
                        cached[k, retention] = d
                        if method == "PCA_spectral":
                            dim_scores.setdefault((k, retention), []).append(
                                f1_score(dim,d,labels=[1,2,3],average="macro",zero_division=0))
                    labels = partition(geometry[k].embedding(cached[k,retention],w),count)
                scores[config].append(adjusted_rand_score(truth, labels))
        best = max(grid, key=lambda c: mean(scores[c]))
        chosen[method] = best
        rows.extend({"method":method,"config":json.dumps(c),"dev_ari":mean(values)}
                    for c,values in scores.items())
    chosen["PCA_ID_only"] = max(dim_scores,key=lambda c:mean(dim_scores[c]))
    return chosen, rows, [{"neighbors":k,"retention":r,"dev_macro_f1":mean(v)}
                         for (k,r),v in dim_scores.items()]


def run_case(task):
    k, ratio, seed, config, out = task
    x, truth, dimension, pitch, measured = scene(k, ratio, seed)
    case = f"k{k}_sigma{ratio:.1f}"
    meta = {"case":case,"k_true":k,"sigma_over_clean_pitch":ratio,"points":len(x),"seed":seed,
            "line_clean_pitch":pitch[0],"sheet_clean_pitch":pitch[1],
            "line_observed_pitch":measured[0],"sheet_observed_pitch":measured[1]}
    np.savez_compressed(out/f"{case}_input.npz",points=x,labels=truth,dimension=dimension)
    rows = []
    for method in ("v015",*MODES,"PCA_ID_only"):
        start, cpu = perf_counter(), process_time()
        split = None
        if method == "v015":
            result = Waveguide015(x).fit(random_state=seed+2718)
            labels, dim = result.labels,result.dimensions
            split = result.covered.mean().item()
        elif method == "PCA_ID_only":
            n, retained = config[method]
            dim = LocalGeometry(x,n).dimension("PCA_spectral",retained)
            labels = None
        else:
            labels, dim, _ = classify(method, x, config[method])
        elapsed, cpu = perf_counter()-start,process_time()-cpu
        if labels is None:
            metric = {name:None for name in rows[0] if name not in (*meta, "method", "seconds",
                                                                 "cpu_seconds", "support_coverage")}
            metric["macro_f1"] = f1_score(dimension,dim,labels=[1,2,3],average="macro",zero_division=0)
        else:
            assert np.all(labels >= 0)
            metric = score(labels,dim,truth,dimension)
        fields = {}
        if labels is not None:
            fields["labels"] = labels
        if dim is not None:
            fields["dimension"] = dim
        np.savez_compressed(out/f"{case}__{method}.npz",**fields)
        rows.append({**meta,"method":method,"seconds":elapsed,"cpu_seconds":cpu,
                     "support_coverage":split,**metric})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/thick"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--use-config", type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.use_config:
        config=json.loads(args.use_config.read_text())
    else:
        dev = [scene(k, r, 30000 + 37*k + i) for k in (2,4,6)
               for i,r in enumerate((1.5,3.))]
        config, grid, dim_grid = tune(dev)
        write_csv(args.out/"dev_config_grid.csv",grid)
        write_csv(args.out/"dev_pca_dimension.csv",dim_grid)
    (args.out/"locked_config.json").write_text(json.dumps(config,indent=2)+"\n")
    print("selected",json.dumps(config),flush=True)
    tasks = [(k,r,35000+53*k,config,args.out.resolve()) for k,r in product(range(2,8),(0.,1.5,3.))]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for group in pool.map(run_case,tasks):
            rows.extend(group)
            print(group[0]["case"],[(r["method"],r["ari"],r["macro_f1"]) for r in group],flush=True)
    write_csv(args.out/"metrics.csv",rows)


if __name__=="__main__":
    main()
