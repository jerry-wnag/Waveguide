"""Conservative surface seam and patch extension with local spatial evidence."""
from dataclasses import dataclass, replace

import numpy as np

from waveguide._engine.waveguide_v015 import Waveguide015


@dataclass(frozen=True)
class SurfaceStage:
    merge: bool = True
    grow: bool = True
    chart_steps: bool = True


class SurfaceWaveguide(Waveguide015):
    """Use new 2D evidence after completing the frozen 1D and 3D fit."""

    def __init__(self, points, stage=SurfaceStage(), **kwargs):
        super().__init__(points, **kwargs)
        self.stage = stage

    def _merge(self, channels):
        self.audit_channels = channels
        return super()._merge(channels)

    def _charts(self):
        k = min(self.n - 1, 2 * self.config.neighbors)
        distance, near = self.tree.query(self.points, k=k+1)
        delta = self.points[near] - self.points[:, None]
        delta -= delta.mean(axis=1, keepdims=True)
        covariance = np.einsum("nki,nkj->nij", delta, delta) / len(near[0])
        values, vectors = np.linalg.eigh(covariance)
        evidence = ((values[:,0] <= self.sine**2*values[:,1])
                    & (values[:,1] >= (self.sine*self.spacing/2)**2))
        return vectors[:,:,0], evidence, (distance, near)

    def _compatible_edges(self, normal, planar, chart=None):
        paired = [np.empty(0,dtype=int) for _ in range(self.n)]
        for p in np.flatnonzero(planar):
            if chart is None:
                ids = self.edges[p]
            else:
                distances, neighbors = chart
                ids = neighbors[p,1:]
                span = distances[p,1:]
                available = span <= distances[ids,-1] + 1e-12*self.spacing[p]
                if self.config.minimum_gap is not None:
                    available &= span < self.config.minimum_gap
                ids = ids[available]
            ids = ids[planar[ids]]
            steps = self.points[ids] - self.points[p]
            step = steps / np.linalg.norm(steps,axis=1)[:,None]
            aligned = np.abs(normal[ids] @ normal[p]) >= self.cosine
            coplanar = ((np.abs(step @ normal[p]) <= self.sine) &
                        (np.abs(np.einsum("ij,ij->i",step,normal[ids])) <= self.sine))
            paired[p] = ids[aligned & coplanar]
        return paired

    def _baseline_normals(self):
        # Use chart-specific normals as independent witnesses at a potential seam.
        normals = np.zeros_like(self.points)
        scores = np.full(self.n,np.inf)
        for c in self.audit_channels:
            if c.dimension != 2:
                continue
            error = c.distances + 1. - c.confidence
            good = error < scores[c.core]
            normals[c.core[good]] = c.directions[good]
            scores[c.core[good]] = error[good]
        return normals

    def _seams(self, labels, types, pairs, normals):
        _contacts = {}
        for p in np.flatnonzero(types == 2):
            for q in pairs[p]:
                if q <= p or types[q] != 2 or labels[q] == labels[p]:
                    continue
                if abs(normals[p] @ normals[q]) < self.cosine:
                    continue
                a,b = labels[p],labels[q]
                if a > b:
                    a,b,left,right=b,a,q,p
                else:
                    left,right=p,q
                _contacts.setdefault((a,b),[]).append((left,right))

        links = 0
        parent = np.arange(labels.max()+1)

        def root(j):
            while parent[j] != j:
                parent[j] = parent[parent[j]]
                j = parent[j]
            return j

        for (a,b), supports in sorted(_contacts.items()):
            distinct = any(p!=q and i!=j for x,(p,i) in enumerate(supports)
                           for q,j in supports[:x])
            if distinct and root(a)!=root(b):
                parent[root(b)] = root(a)
                links += 1
        return np.asarray([root(a) for a in labels]), links

    def _protected_1d(self, types, normal):
        locks = np.zeros(self.n,dtype=bool)
        cost = np.full(self.n,np.inf)
        for c in self.audit_channels:
            if c.dimension!=1:
                continue
            error = c.distances + 1. - c.confidence
            good = (error < cost[c.core]) & (types[c.core]==1)
            p = c.core[good]
            orientation = np.abs(np.einsum("ij,ij->i",normal[p],c.directions[good]))
            locks[p] = orientation > self.sine
            cost[p] = error[good]
        return locks

    def _expand(self, labels, types, paired, normal, planar):
        locks = self._protected_1d(types,normal)
        eligible = np.flatnonzero(planar & (types <= 1) & ~locks)
        changed = 0
        while len(eligible):
            accepted, targets = [], []
            for p in eligible:
                witnesses = paired[p][types[paired[p]] == 2]
                if len(witnesses)<2:
                    continue
                matches = []
                for label in np.unique(labels[witnesses]):
                    neighbors = witnesses[labels[witnesses]==label]
                    if len(neighbors)<2:
                        continue
                    offset = self.points[neighbors] - self.points[p]
                    unit = offset / np.linalg.norm(offset,axis=1)[:,None]
                    if np.any(np.abs(unit @ unit.T) <= self.cosine):
                        matches.append(label)
                if len(matches)==1:
                    accepted.append(p)
                    targets.append(matches[0])
            if not accepted:
                break
            labels[accepted] = targets
            types[accepted] = 2
            changed += len(accepted)
            eligible = eligible[types[eligible]!=2]
        return changed

    def refine(self, result, stage):
        result = replace(result, stats=result.stats.copy())
        result.stats.update({"surface_seams":0,"surface_promoted":0})
        if (not (stage.merge or stage.grow) or self.n<3
                or not np.any(result.dimensions==2)):
            return result
        _, original = np.unique(self.inverse,return_index=True)
        previous = result.dimensions
        labels = result.labels[original].copy()
        types = result.dimensions[original].copy()
        normal, planar, chart = self._charts()
        paired = self._compatible_edges(normal,planar)
        if stage.merge:
            labels, links = self._seams(labels,types,paired,self._baseline_normals())
            result.stats["surface_seams"] = links
        if stage.grow:
            growth_edges = self._compatible_edges(normal,planar,chart) if stage.chart_steps else paired
            result.stats["surface_promoted"] = self._expand(labels,types,growth_edges,normal,planar)
        result.labels = np.unique(labels[self.inverse],return_inverse=True)[1]
        result.dimensions = types[self.inverse]
        result.covered = result.covered | ((result.dimensions==2)&(previous!=2))
        return result

    def fit(self, **kwargs):
        return self.refine(super().fit(**kwargs), self.stage)
