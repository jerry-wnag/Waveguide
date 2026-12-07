"""Grid and coordinate-free spherical-cap checks on the same observed probes."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from waveguide._engine.evaluate import write_csv
from waveguide._engine.pressure import fixture, RELAY_STAGE
from waveguide._engine.waveguide_v02 import SphericalWaveguide, directions, unit


CAP_RADIUS = 25.
RADIUS_GRID = (8., 12., 18., 24.)


def cos(degrees):
    return np.cos(np.deg2rad(degrees))


def unique_directions(v):
    ids = []
    for i in range(len(v)):
        if not ids or np.max(v[ids] @ v[i]) < 1 - 1e-10:
            ids.append(i)
    return v[ids]


class GridCheck:
    def __init__(self):
        self.points = directions(1536)
        self.tree = cKDTree(self.points)

    def ratio(self, v, radius):
        chord = cKDTree(v).query(self.points)[0]
        holes = self.points[chord > np.sqrt(2 - 2*cos(radius))]
        if not len(holes):
            return True, 180.
        distance = cKDTree(holes).query(self.points)[0]
        max_distance = np.rad2deg(2*np.arcsin(np.minimum(1,np.max(distance)/2)))
        return bool(max_distance >= CAP_RADIUS), float(max_distance)


def centers(v):
    i,j = np.triu_indices(len(v),1)
    ok = np.einsum("ij,ij->i",v[i],v[j]) >= cos(2*CAP_RADIUS)
    pair = unit(v[i[ok]]+v[j[ok]])
    cloud = (v@v.T >= cos(2*CAP_RADIUS))
    nearby = unit(cloud @ v)
    return np.vstack((v,pair,nearby))


def boundary_vertices(v, beta):
    i,j = np.triu_indices(len(v),1)
    dot = np.einsum("ij,ij->i",v[i],v[j])
    usable = (dot > -1 + 1e-10)
    i,j,dot = i[usable],j[usable],dot[usable]
    chord = beta * (v[i]+v[j])/(1+dot)[:,None]
    remainder = 1 - np.sum(chord*chord,axis=1)
    valid = remainder >= -1e-12
    side = unit(np.cross(v[i[valid]],v[j[valid]]))
    offset = np.sqrt(np.maximum(remainder[valid],0))[:,None] * side
    candidates = np.vstack((chord[valid]+offset,chord[valid]-offset))
    return candidates[np.max(candidates @ v.T,axis=1) <= beta + 1e-9]


def intrinsic_certificate(v, radius):
    """Exact hole distance for each candidate center in a finite spherical cap union."""
    v = unique_directions(v)
    if len(v)<2:
        return False
    limit = cos(CAP_RADIUS)
    beta = cos(radius)
    alpha = np.sqrt(max(0,1-beta*beta))
    candidates = centers(v)
    matched = candidates@v.T
    candidates = candidates[matched.max(axis=1) >= beta]
    vertices = boundary_vertices(v,beta)
    if len(vertices):
        far = (candidates @ vertices.T).max(axis=1) <= limit + 1e-10
        candidates = candidates[far]
    for c in candidates:
        projection = c-(v@c)[:,None]*v
        degenerate = np.linalg.norm(projection,axis=1) < 1e-10
        if degenerate.any():
            # The objective is constant on a coincident circle. Any uncovered arc
            # is found by a vertex, or else the entire circle is uncovered.
            x = v[degenerate]
            ref = np.eye(3)[np.argmin(np.abs(x),axis=1)]
            projection[degenerate] = np.cross(x,ref)
        single = beta*v + alpha*unit(projection)
        exposed = np.max(single@v.T,axis=1) <= beta + 1e-9
        if not np.any((single@c > limit + 1e-10)&exposed):
            return True
    return False


def planes(v, weights, limit=3):
    i,j = np.triu_indices(len(v),1)
    cross = np.cross(v[i],v[j])
    stable = np.linalg.norm(cross,axis=1) >= np.sin(np.deg2rad(20))
    normals = unit(cross[stable])
    output=[]
    available = np.ones(len(v),dtype=bool)
    inlier_angle = np.sin(np.deg2rad(10.))
    if not len(normals):
        return output
    hits = np.abs(v@normals.T) <= inlier_angle
    for _ in range(limit):
        values = np.where(available,weights,0.) @ hits
        if output:
            values[(np.abs(normals@np.asarray(output).T) > cos(25)).any(axis=1)] = 0.
        chosen = None
        for index in np.argsort(-values):
            use = hits[:,index]&available
            if values[index] <= 0. or np.count_nonzero(use)<3:
                break
            base = v[use]
            moment = (base.T*weights[use])@base/weights[use].sum()
            eig, vectors = np.linalg.eigh(moment)
            if eig[1]>=.10:
                chosen = vectors[:,0]
                available[use]=False
                break
        if chosen is None:
            break
        output.append(chosen)
    return output


def match_planes(output, reference):
    if not len(output):
        return 0
    n = np.asarray(output)
    affinity = np.abs(n@reference)
    a,b = linear_sum_assignment(-affinity)
    return int(np.count_nonzero(affinity[a,b] >= cos(15.)))


def cases(trials):
    grid=GridCheck()
    rows=[]
    splits=[]
    longer=[]
    for geometry,sampling in product(("sheets","cube_corner"),("uniform","uneven","jitter")):
        for i in range(trials):
            seed=15000+100*("uniform","uneven","jitter").index(sampling)+i
            x=fixture(geometry,sampling,np.random.default_rng(seed))
            rotation=Rotation.random(random_state=np.random.default_rng(seed+500)).as_matrix()
            model=SphericalWaveguide(x@rotation.T,RELAY_STAGE)
            origin=int(np.linalg.norm(model.points,axis=1).argmin())
            for m in (72,192):
                bank=model.probe(origin,directions(m))
                bands=[b for b in model.decode(bank) if b.dimension==3]
                for family in ("terminal","multichord"):
                    signal = []
                    for b in bands:
                        cut = bank.count[b.rays]
                        points = [bank.anchor[b.rays,cut]]
                        if family=="multichord":
                            for fraction in (.33,.67):
                                idx = np.maximum(2,np.rint(cut*fraction).astype(int))
                                points.append(bank.anchor[b.rays,idx])
                        chord = model.points[np.concatenate(points)]-model.points[origin]
                        signal.append(unit(chord[np.linalg.norm(chord,axis=1)>0.]))
                    for rho in (8.,12.,16.):
                        longer.append({"geometry":geometry,"sampling":sampling,"trial":i,
                                       "launch_count":m,"readout":family,"coverage_radius":rho,
                                       "candidate_3d":bool(bands),
                                       "certified_pass":any(intrinsic_certificate(v,rho) for v in signal)})
                for radius in RADIUS_GRID:
                    data = [(model._angles(bank)[b.rays],bank.length[b.rays]) for b in bands]
                    grid_hits=[grid.ratio(v,radius) for v,_ in data]
                    exact=[intrinsic_certificate(v,radius) for v,_ in data]
                    rows.append({"geometry":geometry,"sampling":sampling,"trial":i,
                                 "launch_count":m,"coverage_radius":radius,"candidate_3d":bool(bands),
                                 "grid_pass":any(p for p,_ in grid_hits),
                                 "certified_pass":any(exact),
                                 "grid_maximum":max((d for _,d in grid_hits),default=0.)})
                    # Predeclared nominal radius. Score only rejected rank-three hypotheses.
                    if radius==12. and bands and not any(exact):
                        output=[p for v,w in data for p in planes(v,w)]
                        matches=match_planes(output,rotation) if geometry=="sheets" else None
                        splits.append({"geometry":geometry,"sampling":sampling,"trial":i,
                                       "launch_count":m,"inferred_planes":len(output),
                                       "aligned_recovered_planes":matches,
                                       "all_three":matches==3 if matches is not None else None})
    return rows,splits,longer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotations",type=int,default=24)
    parser.add_argument("--out",type=Path,default=Path("results/cap"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows,splits,longer=cases(args.rotations)
    write_csv(args.out/"coverage.csv",rows)
    write_csv(args.out/"longer_chords.csv",longer)
    if splits:
        write_csv(args.out/"great_circles.csv",splits)
    rng=np.random.default_rng(49081)
    fixtures=[directions(92),directions(72)[directions(72)[:,2]>.28],
              unit(np.c_[np.cos(np.arange(36)),np.sin(np.arange(36)),np.zeros(36)])]
    for v in fixtures:
        test=[intrinsic_certificate(v,r) for r in RADIUS_GRID]
        for _ in range(12):
            spin=Rotation.random(random_state=rng).as_matrix()
            assert [intrinsic_certificate(v@spin.T,r) for r in RADIUS_GRID] == test
    exact={"octant_inradius_degrees":float(np.rad2deg(np.arcsin(1/np.sqrt(3)))),
           "three_bands_inradius_degrees":{str(d):float(np.rad2deg(
               np.arcsin(np.sqrt(2)*np.sin(np.deg2rad(d))))) for d in (8,10,20)},
           "intrinsic_rotation_control_count":36}
    (args.out/"geometry.json").write_text(json.dumps(exact,indent=2)+"\n")


if __name__=="__main__":
    main()
