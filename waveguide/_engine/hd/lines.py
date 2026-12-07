"""Recover narrow 1D support across changes of local chart or heading."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .geometry import local_chart, unit
from .protocols import Forward

RELAY_STEPS = 18.
STEP_RATIO = 1.82


@dataclass(frozen=True)
class Tip:
    point: int
    heading: np.ndarray
    stride: float


@dataclass(frozen=True)
class Continuation:
    start: int
    stop: int
    points: np.ndarray
    directions: np.ndarray
    score: tuple[bool, float]


@dataclass
class LineReadout:
    edges: np.ndarray
    covered: np.ndarray
    tangent: np.ndarray
    relays: int = 0
    corners: int = 0
    terminal_runs: int = 0


def _local_strides(index, tangent, closest):
    """Estimate a stride from the three observed intervals on each half-line."""
    result = np.repeat(closest[:, None], 2, axis=1)
    ids = np.flatnonzero(np.isfinite(closest))
    if index.k < 3:
        return result
    for start in range(0, len(ids), 192):
        at = ids[start:start + 192]
        delta = index.points[index.neighbors[at, :16]] - index.points[at, None]
        length = np.linalg.norm(delta, axis=2)
        axial = np.einsum("nkd,nd->nk", delta, tangent[at])
        on_axis = (abs(axial) >= .88 * length) & (abs(axial) >= .2 * closest[at, None])
        for j, signed in enumerate((-axial, axial)):
            ordered = np.sort(np.where(on_axis & (signed > 0.), signed, np.inf), axis=1)[:, :3]
            supported = np.isfinite(ordered[:, -1])
            gaps = np.diff(np.column_stack((np.zeros(supported.sum()), ordered[supported])), axis=1)
            width = np.ptp(gaps, axis=1)
            regular = gaps.max(axis=1) <= 2.4 * np.median(gaps, axis=1)
            robust = gaps.mean(axis=1) + .35 * width
            use = at[supported][regular]
            result[use, j] = np.maximum(closest[use], robust[regular])
    return result


def _tips(x, graph, tangent, components, strides):
    source, target = graph.nonzero()
    vector = x[target] - x[source]
    sign = (np.einsum("nd,nd->n", vector, tangent[source]) > 0).astype(int)
    length = np.linalg.norm(vector, axis=1)
    sides = np.full((len(x), 2), np.inf)
    np.minimum.at(sides, (source, sign), length)
    ends = np.flatnonzero(np.isfinite(sides).sum(axis=1) == 1)
    # A doubly witnessed tangent is needed at either end of a relay.
    groups = np.bincount(components)
    tips = []
    for p in ends[groups[components[ends]] >= 3]:
        neighbors = graph.indices[graph.indptr[p]:graph.indptr[p + 1]]
        second_hop = [graph.indices[graph.indptr[q]:graph.indptr[q + 1]] for q in neighbors]
        partners = np.unique(np.concatenate([neighbors, *second_hop]))
        partners = partners[partners != p]
        steps = x[partners] - x[p]
        inward_side = np.isfinite(sides[p]).argmax()
        stride = strides[p, inward_side]
        inward = x[neighbors].mean(axis=0) - x[p]
        steps = steps[steps @ inward > 0.]
        if len(steps) < 2:
            continue
        use = np.argsort(np.round(np.linalg.norm(steps, axis=1) / stride, 10), kind="stable")[:3]
        heading = -unit(unit(steps[use]).sum(axis=0))
        tips.append(Tip(p, heading, float(stride)))
    return tips


def _corner(a, b, u, v, stride, oracle, evidence):
    cosine = u @ v
    if abs(cosine) >= .88:
        return None
    delta = b - a
    first, last = u @ delta, -v @ delta
    s = (first + cosine * last) / (1. - cosine ** 2)
    t = (last + cosine * first) / (1. - cosine ** 2)
    if min(s, t) < -.25 * stride or s + t > RELAY_STEPS * stride:
        return None
    left, right = a + s * u, b + t * v
    if np.linalg.norm(left - right) > .44 * stride:
        return None
    vertex = (left + right) / 2.
    # Opposite branches of either arm are forbidden. A filled inner
    # bisector also vetoes the relay at a sheet corner.
    check = np.stack((u, v, -unit(u + v)))
    stencil = vertex + stride * np.asarray([.95, 1.8])[None, :, None] * check[:, None]
    filled = oracle.supports(stencil.reshape(-1, len(a)), evidence, .52 * stride)
    if filled.reshape(3, 2).all(axis=1).any():
        return None
    return vertex


def _corridor(x, oracle, left, right):
    a, b = x[left.point], x[right.point]
    delta = b - a
    length = np.linalg.norm(delta)
    axis = delta / length
    h = (left.stride + right.stride) / 2.
    u, v = left.heading, right.heading
    alignment = min(u @ axis, -v @ axis)
    smooth = alignment >= np.cos(np.deg2rad(29.))
    # The point set here also serves as the finite-support query evidence.
    near = np.flatnonzero(np.linalg.norm(x - (a + b) / 2., axis=1) <= .72 * length + 2. * h)
    evidence = x[near]
    if smooth:
        t = np.clip((evidence - a) @ axis / length, 0., 1.)
        cross_left, cross_right = u / (u @ axis) - axis, v / (v @ axis) - axis
        projected = a + t[:, None] * delta + (
            length * t * (1. - t)
        )[:, None] * ((1. - t[:, None]) * cross_left - t[:, None] * cross_right)
        residual = np.linalg.norm(evidence - projected, axis=1)
        direction = unit(axis + ((1. - t) * (1. - 3. * t))[:, None] * cross_left
                         + (t * (3. * t - 2.))[:, None] * cross_right)
    else:
        corner = _corner(a, b, u, v, h, oracle, evidence)
        if corner is None:
            return None
        first, second = corner - a, b - corner
        lengths = np.asarray([np.linalg.norm(first), np.linalg.norm(second)])
        starts = np.stack((a, corner))
        axes = np.stack((unit(first), unit(second)))
        diff = evidence[:, None] - starts
        progress = np.clip(np.einsum("nid,id->ni", diff, axes), 0., lengths)
        errors = np.linalg.norm(diff - progress[:, :, None] * axes, axis=2)
        segment = errors.argmin(axis=1)
        rows = np.arange(len(near))
        t = (progress[rows, segment] + (segment == 1) * lengths[0]) / lengths.sum()
        residual, direction = errors[rows, segment], axes[segment]
        length = lengths.sum()
    local_stride = (1. - t) * left.stride + t * right.stride
    hits = np.flatnonzero((residual <= .40 * local_stride) & (t > .08 * h / length)
                          & (t < 1. - .08 * h / length))
    # Remove close duplicate witnesses, preferring the measured point nearest
    # the corridor centre. This avoids claiming both samples of a crossing.
    chosen = []
    occupied = np.asarray([0., 1.])
    for i in hits[np.argsort(np.round(residual[hits] / local_stride[hits], 10), kind="stable")]:
        if np.min(abs(t[i] - occupied)) * length >= .32 * local_stride[i]:
            chosen.append(i)
            occupied = np.r_[occupied, t[i]]
    ordered = np.asarray(sorted(chosen, key=t.__getitem__), dtype=int)
    gaps = np.diff(np.r_[0., t[ordered], 1.]) * length
    stride = (np.r_[left.stride, local_stride[ordered]]
              + np.r_[local_stride[ordered], right.stride]) / 2.
    if np.any(gaps > STEP_RATIO * stride):
        return None
    path = np.vstack((a, evidence[ordered], b))
    if not oracle.supports((path[1:] + path[:-1]) / 2., evidence, .94 * min(left.stride, right.stride)).all():
        return None
    score = (not smooth, round(length / h + 2. * (1. - alignment), 8))
    return Continuation(left.point, right.point, near[ordered], direction[ordered], score)


def _continue_terminal(index, oracle, tip, occupied):
    """Continue an unpaired tip along consecutively observed narrow steps."""
    point, heading, stride = tip.point, tip.heading, tip.stride
    path, tangents = [point], []
    x = index.points
    for step in range(1, int(RELAY_STEPS) // 2 + 1):
        neighbors = index.neighbors[point, :24]
        delta = x[neighbors] - x[point]
        projection = delta @ heading
        normal = np.linalg.norm(delta - projection[:, None] * heading, axis=1)
        valid = ((projection >= .4 * stride) & (projection <= 1.65 * stride)
                 & (normal <= .30 * stride))
        cost = np.round((abs(projection - stride) + 1.12 * normal) / stride, 10) * stride
        capture = oracle.advance(Forward(
            x[[point]], x[neighbors][None], valid[None], cost[None],
            np.asarray([stride]), x[tip.point], step,
        ))
        if not capture.follows[0]:
            break
        candidate = int(neighbors[capture.anchors[0]])
        if occupied[candidate] or candidate in path:
            break
        velocity = unit(capture.centers[0] - x[point])
        heading = unit(.72 * heading + .28 * velocity)
        stride = .65 * stride + .35 * projection[capture.anchors[0]]
        path.append(candidate)
        tangents.append(heading)
        point = candidate
    return np.asarray(path), np.asarray(tangents)


def recover_lines(index, oracle, frame, rank, sources, targets, initial, blocked, guard):
    """Return witnessed 1D edges and measured tangents, seeded by coarse line runs."""
    n = len(rank)
    vacant = np.empty((0, 2), dtype=int)
    if not (rank == 1).any():
        return LineReadout(vacant, np.zeros(n, dtype=bool), frame[:, :, 0])
    x = index.points
    fine_frame, fine_rank, _ = local_chart(index, 5, frame.shape[2], guard)
    tangent = np.where((fine_rank == 1)[:, None], fine_frame[:, :, 0], frame[:, :, 0])
    protected = blocked | ((rank > 1) & (np.bincount(initial)[initial] >= 32))
    eligible = ((rank == 1) | (fine_rank == 1)) & ~protected
    k = min(16, index.k)
    a = np.repeat(np.arange(n), k)
    b = index.neighbors[:, :k].ravel()
    mask = eligible[a] & eligible[b]
    a, b = a[mask], b[mask]
    offset = x[b] - x[a]
    distance = np.linalg.norm(offset, axis=1)
    cosine = np.cos(np.deg2rad(31.))
    direction = unit(offset)
    good = (distance > 0.) & (distance <= 2.45 * np.minimum(index.pitch[a], index.pitch[b]))
    good &= np.minimum(abs(np.einsum("nd,nd->n", direction, tangent[a])),
                       abs(np.einsum("nd,nd->n", direction, tangent[b]))) >= cosine
    old = (rank[sources] == 1) & (rank[targets] == 1)
    a, b = np.r_[sources[old], a[good]], np.r_[targets[old], b[good]]
    if not len(a):
        return LineReadout(vacant, np.zeros(n, dtype=bool), tangent)
    vector = x[b] - x[a]
    length = np.linalg.norm(vector, axis=1)
    spacing = np.full(n, np.inf)
    np.minimum.at(spacing, a, length)
    np.minimum.at(spacing, b, length)
    strides = _local_strides(index, tangent, spacing)
    inward_a = (np.einsum("nd,nd->n", vector, tangent[a]) < 0.).astype(int)
    inward_b = (np.einsum("nd,nd->n", vector, tangent[b]) > 0.).astype(int)
    continuous = length <= STEP_RATIO * np.maximum(strides[a, inward_a], strides[b, inward_b])
    a, b = a[continuous], b[continuous]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr()
    graph = graph.maximum(graph.T)
    graph.sort_indices()
    _, components = connected_components(graph)
    tips = _tips(x, graph, tangent, components, strides)
    proposals = []
    if len(tips) >= 2:
        xyz = x[[tip.point for tip in tips]]
        tree = cKDTree(xyz)
        for i, tip in enumerate(tips):
            for j in tree.query_ball_point(xyz[i], RELAY_STEPS * tip.stride, return_sorted=True):
                other = tips[j]
                if j <= i or components[tip.point] == components[other.point]:
                    continue
                distance = np.linalg.norm(xyz[i] - xyz[j])
                if not 0. < distance <= RELAY_STEPS * other.stride:
                    continue
                relay = _corridor(x, oracle, tip, other)
                if relay is not None:
                    proposals.append(relay)
    best = {}
    for i, relay in enumerate(proposals):
        for p in (relay.start, relay.stop):
            best.setdefault(p, []).append((relay.score, i))
    headings = {tip.point: tip.heading for tip in tips}
    preferred = {}
    for p, options in best.items():
        options.sort()
        score, i = options[0]
        if score[0]:
            # Multiple fragments on the same exit still form one outgoing arm.
            outgoing = [headings[proposals[j].stop if proposals[j].start == p
                                 else proposals[j].start] for _, j in options]
            if np.min(np.asarray(outgoing) @ outgoing[0]) < cosine:
                continue
        preferred[p] = i
    accepted = [r for i, r in enumerate(proposals)
                if preferred.get(r.start) == preferred.get(r.stop) == i]
    starts = np.asarray([r.start for r in accepted], dtype=int)
    stops = np.asarray([r.stop for r in accepted], dtype=int)
    a, b = np.r_[a, starts], np.r_[b, stops]
    _, joined = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)))
    coarse_count = np.bincount(joined, weights=rank == 1)
    active = coarse_count[joined] >= 3
    # The provisional graph allows several hypotheses. Only promote runs that
    # connect to a coarse line, and keep a third track's anchors owned by it.
    live = active[a] | ((rank[a] == 1) & (rank[b] == 1))
    promoted = np.zeros(n, dtype=bool)
    promoted[a[live]], promoted[b[live]] = True, True
    source, target = [a[live]], [b[live]]
    accepted = sorted((r for r in accepted if active[r.start]), key=lambda r: r.score)
    for r in accepted:
        keep = ~protected[r.points] & ~promoted[r.points]
        claimed = r.points[keep]
        promoted[claimed] = True
        tangent[claimed] = r.directions[keep]
        path = np.r_[r.start, claimed, r.stop]
        source.append(path[:-1])
        target.append(path[1:])
    used = set(starts) | set(stops)
    terminal_runs = 0
    for tip in tips:
        if tip.point in used or not active[tip.point]:
            continue
        path, directions = _continue_terminal(index, oracle, tip, protected | promoted)
        if len(path) < 3:
            continue
        promoted[path[1:]] = True
        tangent[path[1:]] = directions
        source.append(path[:-1])
        target.append(path[1:])
        terminal_runs += 1
    edges = np.column_stack((np.concatenate(source), np.concatenate(target)))
    return LineReadout(edges, promoted, tangent, len(accepted),
                       sum(bool(r.score[0]) for r in accepted), terminal_runs)
