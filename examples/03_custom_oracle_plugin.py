"""Use a stricter chord occupancy rule on a 20D sheet."""

from tempfile import TemporaryDirectory

import numpy as np

from waveguide import RobustDistanceOracle, WaveguideHD


class TightChordOracle(RobustDistanceOracle):
    """Keep the default seed and propagation rules."""

    def supports(self, query, evidence, epsilon):
        return super().supports(query, evidence, .90 * epsilon)


def main():
    coordinates = np.linspace(-3.0, 3.0, 15)
    u, v = np.meshgrid(coordinates, coordinates)
    sheet = np.column_stack((u.ravel(), v.ravel()))
    projection, _ = np.linalg.qr(np.random.default_rng(301).normal(size=(20, 2)))
    points = np.vstack((sheet @ projection.T, np.full((1, 20), 9.)))
    with TemporaryDirectory() as cache:
        model = WaveguideHD(cache=cache, portable=True, support=TightChordOracle())
        result = model.fit(points, seed=301)
    print(f"Input {len(points)} points")
    print(f"Foreground {np.count_nonzero(result.labels >= 0)} points")
    print(f"Rejected {np.count_nonzero(result.labels < 0)} points")
    print(f"Reported dimensions {np.unique(result.dimensions[result.labels >= 0]).tolist()}")


if __name__ == "__main__":
    main()
