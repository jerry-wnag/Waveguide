"""Small deterministic checks of the index, hooks and intrinsic 4D certificate."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path

import numpy as np

from waveguide._engine.evaluate import write_csv
from waveguide._engine.hd.geometry import Neighborhood, certify_cliques, transport
from waveguide._engine.hd.oracle import RobustDistanceOracle
from waveguide._engine.hd.pipeline import GeometricCore, WaveguideHD
from waveguide._engine.hd.protocols import Forward


class CountingOracle(RobustDistanceOracle):
    def __init__(self):
        super().__init__(reject=False)
        self.calls = dict(seed=0, advance=0, support=0)

    def seed_mask(self, index):
        mask = super().seed_mask(index)
        mask[-1] = False
        self.calls["seed"] += 1
        return mask

    def advance(self, request):
        assert request.seed_position.shape == (request.previous.shape[1],)
        assert request.step_number >= 1
        self.calls["advance"] += 1
        return super().advance(request)

    def supports(self, query, evidence, epsilon):
        self.calls["support"] += 1
        return super().supports(query, evidence, epsilon)


def minimum_checks(directory):
    random = np.random.default_rng(5202)
    cloud = random.normal(size=(240, 35))
    block = Neighborhood(cloud, backend="block")
    ball = Neighborhood(cloud, backend="balltree")
    tree = Neighborhood(cloud, backend="tree")
    np.testing.assert_allclose(block.distance, ball.distance, atol=5e-12)
    np.testing.assert_allclose(block.distance, tree.distance, atol=5e-12)

    basis = np.linalg.qr(random.normal(size=(100, 4)))[0]
    head = random.normal(size=100)
    head /= np.linalg.norm(head)
    moved = transport(basis[None], basis[:, 0][None], head[None])[0]
    np.testing.assert_allclose(moved.T @ moved, np.eye(4), atol=5e-12)
    np.testing.assert_allclose(moved[:, 0], head, atol=5e-12)
    grid = np.array(list(product(np.arange(-6., 7.), repeat=2)))
    frame = np.linalg.qr(random.normal(size=(20, 2)))[0]
    points = np.vstack((grid @ frame.T, random.normal(size=(1, 20)) * 52.))
    candidate = CountingOracle()
    experiment = WaveguideHD(GeometricCore(directory / "kernels"), candidate)
    demo = experiment.fit(points)
    assert all(v > 0 for v in candidate.calls.values())
    assert demo.labels[-1] == -1
    assert demo.stats["core_path"] == "HD angular tracking"
    forced = experiment.fit(points, force_assignment=True)
    assert (forced.labels >= 0).all()

    # IID and fixed membership, to verify the algebraic variance reduction.
    repetitions, samples, ambient = 4096, 8, 50
    noise = random.normal(size=(repetitions, samples, ambient))
    request = Forward(np.zeros((repetitions, ambient)), noise,
                      np.ones((repetitions, samples), dtype=bool), np.zeros((repetitions, samples)),
                      np.full(repetitions, 100.), np.zeros(ambient), 1)
    oracle = RobustDistanceOracle()
    mean_positions = oracle.advance(request)
    assert (mean_positions.counts == samples).all()
    variance_ratio = np.var(mean_positions.centers) / np.var(noise)
    assert abs(variance_ratio - 1. / samples) < .006
    (directory / "interface_checks.json").write_text(json.dumps({
        "three_index_backends_equal": True, "rotation_D100": True,
        "custom_hook_calls": candidate.calls, "forced_full_assignment": True,
        "iid_variance_ratio": variance_ratio, "selected_points_per_centroid": samples,
    }, indent=2) + "\n")


def intrinsic_check(directory):
    rng = np.random.default_rng(1850)
    rank, radius, epsilon, step = 4, 8., .87, .75
    axis = np.arange(0., radius + 1., step)
    grid = np.array(list(product(axis, repeat=rank)))
    grid = grid[np.linalg.norm(grid, axis=1) <= radius + .75]
    sample = []
    for ambient, thin, trial in product((20, 50), (False, True), range(6)):
        material = grid[(grid == 0.).any(axis=1)] if thin else grid
        ends = radius * np.eye(rank)
        embedding = np.linalg.qr(rng.normal(size=(ambient, rank)))[0]
        support = np.vstack((material, ends)) @ embedding.T
        certs, _ = certify_cliques(support, np.zeros(ambient), ends @ embedding.T, radius,
                                   epsilon, rank, support=RobustDistanceOracle(
                                       reject=False).supports)
        readout = max((c.dimension for c in certs), default=1)
        sample.append({"ambient": ambient, "thin_union": thin, "trial": trial,
                       "rank_target": rank, "certified_rank": readout,
                       "points": len(support), "radius": radius, "epsilon": epsilon})
    write_csv(directory / "intrinsic_4d.csv", sample)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results_hd"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    minimum_checks(args.out)
    intrinsic_check(args.out)
    print("Index, transport, custom hooks, forced assignment and 4D controls ran.")


if __name__ == "__main__":
    main()
