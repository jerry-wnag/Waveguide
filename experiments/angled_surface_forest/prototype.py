"""Experimental path-conditioned Darboux charts over the frozen WG engine.

This is an H1 mechanism prototype, not a new production estimator or a complete
cooperative forest.  Frozen WG already has multiple roots, threaded seed probes,
overlapping channels and direction-aware merging.  The intervention here gives
each Darboux ray its own estimated tangent plane and curvature state.  It does
not pass a true normal, a true instance count, labels, or hand-picked roots.

The native solid/chord certification, seed coverage policy, 35-degree channel
merge, seam refinement and final ownership policies remain inherited.  They can
still erase a useful path distinction.  In particular, a successful trace is
not evidence of successful whole-cloud instance separation.

``history=False`` calls the original Python Darboux implementation.  This is an
execution-language control for ``history=True``; the official compiled frozen
estimator should be measured separately.  The extra conditional fits below use
the already constructed 16-neighbor lists, so they add arithmetic and candidate
reads but no spatial-index queries.  Actual work counters are returned in stats;
equal configured horizons do not imply equal total compute or ray counts.
"""

from __future__ import annotations

from collections import Counter
from threading import Lock

import numpy as np

from waveguide._engine.baseline.waveguide import Waveguide as BaseWaveguide
from waveguide._engine.baseline.waveguide import unit
from waveguide._engine.frames import FrameRay, LocalFrame
from waveguide._engine.release import WaveguideV1 as FrozenEstimator
from waveguide._engine.surface import SurfaceStage


class PathConditionedWaveguide(FrozenEstimator):
    """Frozen assembly, with an optional private tangent-state per Darboux ray.

    There is no newly introduced threshold selected for an intersection angle.
    The proposal reuses the frozen neighbor footprint, 0.50-pitch geometric
    slack, 1.35-width slack multiplier, 2.8 median residual scale, 0.045-pitch
    robust-fit floor, 1e-3 ridge, and existing cone/planarity thresholds.  Reusing
    their values does not make the new conditional estimator certified.
    """

    def __init__(self, points, *, history=True, **kwargs):
        if kwargs.get("bootstrap", False):
            raise ValueError("This paired prototype requires frozen bootstrap=False")
        self.history = bool(history)
        self._path_count_lock = Lock()
        self._path_counts = Counter()
        # Both arms execute the same Python stepper; solid and ordinary trace
        # kernels remain compiled.  Passing a compiled frame kernel here would
        # silently bypass the experimental method.
        kwargs["frame_kernel"] = None
        super().__init__(points, **kwargs)

    def _count(self, **counts):
        with self._path_count_lock:
            self._path_counts.update(counts)

    def fit(self, **kwargs):
        with self._path_count_lock:
            self._path_counts.clear()
        result = super().fit(**kwargs)
        with self._path_count_lock:
            counts = dict(self._path_counts)
        result.stats.update({
            "path_history": self.history,
            "path_extra_spatial_queries": 0,
            "path_cross_ray_shared_updates": 0,
            "path_assembly_policy": "frozen",
            **{f"path_{key}": int(value) for key, value in counts.items()},
        })
        return result

    def trace(self, seed, direction, target=None):
        ray = super().trace(seed, direction, target)
        self._count(trace_calls=1, observed_trace_steps=len(ray.samples))
        return ray

    def _conditioned_chart(self, anchor, normal, heading, hessian, width):
        """Fit only support consistent with this ray's incoming chart.

        The local graph is expressed in the carried tangent basis.  A point may
        therefore receive distinct charts in distinct rays.  If two-dimensional
        support or an orientation-compatible update is unavailable, keep the
        incoming state rather than replace it by the mixed pointwise PCA chart.
        The returned state remains a hypothesis subject to frozen certification.
        """
        near = self.chart.near[anchor]
        ids = np.r_[anchor, near]
        ds = self.points[ids] - self.points[anchor]
        pitch = float(self.spacing[anchor])
        tangent = heading - (heading @ normal) * normal
        tangent = unit(tangent)
        side = np.cross(normal, tangent)
        basis = np.column_stack((tangent, side))
        uv = ds @ basis
        projected_hessian = basis.T @ hessian @ basis
        predicted = 0.5 * np.einsum("ni,ij,nj->n", uv, projected_hessian, uv)
        prior_residual = ds @ normal - predicted
        slack = max(0.50 * pitch, 1.35 * width)
        selected = np.abs(prior_residual) <= slack
        self._count(condition_attempts=1, condition_candidates=len(ids),
                    condition_selected=int(selected.sum()))
        # Five graph coefficients require at least six observed points.  The
        # second tangent eigenvalue prevents fitting a surface from a line.
        if int(selected.sum()) < 6:
            self._count(condition_insufficient=1)
            return normal, hessian, width
        tangent_support = uv[selected]
        centered = tangent_support - tangent_support.mean(axis=0)
        values = np.linalg.eigvalsh(centered.T @ centered / len(centered))
        if values[0] < (self.sine * pitch / 2) ** 2:
            self._count(condition_insufficient=1)
            return normal, hessian, width

        scale = max(float(self.chart.radii[anchor]), pitch)
        u, v = (tangent_support / scale).T
        features = np.column_stack((u, v, 0.5 * u*u, u*v, 0.5 * v*v))
        target = (ds[selected] @ normal) / scale
        radii = np.linalg.norm(ds[selected], axis=1) / scale
        weights = np.exp(-np.square(radii))
        # The incoming chart participates in the first robust weight update;
        # without it the least-squares step could immediately average two faces.
        residual = prior_residual[selected] / scale
        robust = max(float(np.median(np.abs(residual))) * 2.8,
                     0.045 * pitch / scale)
        weights *= np.minimum(1.0, robust / np.maximum(np.abs(residual), 1e-12))
        params = LocalFrame._fit(features[None], target[None], weights[None])[0]
        self._count(condition_solver_calls=1)
        residual = target - features @ params
        robust = max(float(np.median(np.abs(residual))) * 2.8,
                     0.045 * pitch / scale)
        weights *= np.minimum(1.0, robust / np.maximum(np.abs(residual), 1e-12))
        params = LocalFrame._fit(features[None], target[None], weights[None])[0]
        self._count(condition_solver_calls=1)
        residual = target - features @ params
        new_normal = unit(normal - basis @ params[:2])
        if float(new_normal @ normal) < self.cosine:
            self._count(condition_orientation_rejected=1)
            return normal, hessian, width
        graph_hessian = (params[[2, 3, 3, 4]].reshape(2, 2)
                         / (scale * np.sqrt(1.0 + float(params[:2] @ params[:2]))))
        tangent_projector = np.eye(3) - np.outer(new_normal, new_normal)
        new_hessian = tangent_projector @ (basis @ graph_hessian @ basis.T) @ tangent_projector
        new_width = float(np.quantile(np.abs(residual), 0.90)) * scale
        self._count(condition_fits=1, condition_updates=1)
        return new_normal, new_hessian, new_width

    def _python_darboux(self, seed, direction, steps, cap):
        if not self.history:
            ray = super()._python_darboux(seed, direction, steps, cap)
            # Reconstruct exactly which candidate lists were inspected by the
            # frozen loop, including its final failed attempt when applicable.
            attempted = len(ray.samples)
            if attempted < steps and ray.length < cap:
                attempted += 1
            self._count(darboux_rays=1, darboux_attempts=attempted,
                        darboux_steps=len(ray.samples),
                        step_candidates=sum(len(self._candidate[p])
                                            for p in ray.anchors[:attempted]))
            return ray

        c = self.chart
        p = int(seed)
        x = self.points[p].copy()
        n = c.normal[p].copy()
        v = unit(direction - (direction @ n) * n)
        # A world-coordinate Hessian is local to this path, never written back
        # into LocalFrame or shared with other concurrently evaluated roots.
        hessian = c.tangent[p] @ c.hessian[p] @ c.tangent[p].T
        width = float(c.width[p])
        anchors = [p]
        centers = [x]
        triads = [(v, np.cross(n, v), n)]
        widths, samples = [], []
        seen = {p}
        length = 0.0
        attempts = candidates_read = 0
        for t in range(steps):
            attempts += 1
            b = np.cross(n, v)
            ids = self._candidate[p]
            candidates_read += len(ids)
            ds = self.points[ids] - x
            u, side, height = ds @ v, ds @ b, ds @ n
            curvature = float(v @ hessian @ v)
            normal_error = np.abs(height - 0.5 * curvature * u*u)
            guessed_step = 1.3 * self.spacing[p]
            tangent_error = np.square(u - guessed_step) + np.square(side)
            slack = max(0.50 * float(self.spacing[p]), 1.35 * width)
            take = ((u > 0.12 * self.spacing[p])
                    & (np.abs(side) <= u * self.sine / self.cosine)
                    & (normal_error <= slack)
                    & (tangent_error <= c.radii[p] ** 2)
                    & ~np.isin(ids, list(seen)))
            # The intervention: candidates need observed support in the carried
            # plane, not agreement with their one precomputed mixed PCA normal.
            if not take.any():
                break
            ids = ids[take]
            q = self.points[ids]
            penalty = (tangent_error[take] + normal_error[take] ** 2) / self.spacing[p] ** 2
            weights = np.exp(penalty.min() - penalty)
            center = np.average(q, axis=0, weights=weights)
            chosen = int(ids[np.argmin(np.linalg.norm(q - center, axis=1))])
            new, new_hessian, new_width = self._conditioned_chart(
                chosen, n, v, hessian, width)
            rotation = np.cross(n, new)
            turn = np.cross(rotation, v)
            v = unit(v + turn + np.cross(rotation, turn) / (1.0 + n @ new))
            movement = center - x
            stride = float(np.linalg.norm(movement))
            if t >= 2:
                tangent = movement - (movement @ new) * new
                if np.linalg.norm(tangent) > 1e-12:
                    v = unit(0.7 * v + 0.3 * unit(tangent))
            widths.append(width)
            n, hessian, width = new, new_hessian, new_width
            length += stride
            anchors.append(chosen)
            centers.append(center)
            triads.append((v, np.cross(n, v), n))
            samples.append(ids)
            seen.add(chosen)
            p, x = chosen, center
            if length >= cap:
                break
        self._count(darboux_rays=1, darboux_attempts=attempts,
                    darboux_steps=len(samples), step_candidates=candidates_read)
        return FrameRay(direction, anchors, np.asarray(centers), samples, length,
                        widths, np.asarray(triads))

    def _path_normals(self, ray, reference):
        if (self.history and isinstance(ray, FrameRay)
                and abs(float(ray.triads[0, 2] @ reference)) >= self.cosine):
            normals = ray.triads[:, 2].copy()
            if float(normals[0] @ reference) < 0:
                normals *= -1.0
            return normals
        return super()._path_normals(ray, reference)

    def _width(self, rays, reference_normal=None):
        rays = list(rays)
        if (self.history and reference_normal is not None
                and any(isinstance(ray, FrameRay) for ray in rays)):
            # The compiled width kernel reads a per-point normal field and
            # cannot consume distinct path states.  The frozen Python formula
            # is used with the above path-normal accessor instead.
            return BaseWaveguide._width(self, rays, reference_normal)
        return super()._width(rays, reference_normal)


def make_model(points, kernels, *, history=True):
    """Build the paired experimental model; kernels is (trace, geometry).

    Run ``model.fit(random_state=seed + 2718, workers=workers)`` and then
    ``model.refine(result, SurfaceStage())``, matching the public frozen API.
    Kernel compilation/loading must be outside the measured fit interval.
    """
    trace, geometry = kernels
    return PathConditionedWaveguide(
        points, history=history, kernel=trace, geometry_kernel=geometry,
        stage=SurfaceStage(False, False), volume_aabb=True,
        reuse_relay_geometry=True, soft_shell=False,
        intersection_fragments=False,
    )
