"""Replay operator interventions at fixed Waveguide settings."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path
from time import process_time

import numpy as np
from sklearn.metrics import adjusted_rand_score, f1_score
from threadpoolctl import threadpool_limits

from waveguide import WaveguideHD
from waveguide._engine.hd.model import Config, Waveguide as LocalProbeModel
from waveguide._engine.native import Kernel, compile_kernel
from waveguide._engine.release import WaveguideV1 as NativeWaveguide
from waveguide._engine.solid import GeometryKernel, compile_geometry
from waveguide._engine.surface import SurfaceStage


CASES = ("verify_density_2", "verify_density_5", "verify_oblique",
         "verify_rare", "verify_elbow", "verify_tight_sheet")


class ProbeIntervention:
    """Expose the same portable readout with an operator switch."""

    max_rank = 4

    def __init__(self, probing, transport, line_continuation):
        self.probing = probing
        self.transport = transport
        self.line_continuation = line_continuation

    def track(self, index, oracle, seed):
        settings = Config(max_rank=self.max_rank, local_neighbors=12, dimension_ratio=.10)
        model = LocalProbeModel(index.points, settings, index=index, oracle=oracle)
        return model.readout(probing=self.probing, transport_frame=self.transport,
                             reciprocal_relay=True, line_continuation=self.line_continuation)


def metrics(truth, dims, label, predicted):
    foreground = truth >= 0
    values = []
    for obj in np.unique(truth[(dims == 1) & foreground]):
        keep = truth == obj
        ids, counts = np.unique(label[keep & (label >= 0)], return_counts=True)
        if len(ids):
            host = label == ids[counts.argmax()]
            values.append(np.count_nonzero(host & keep) / np.count_nonzero(host | keep))
        else:
            values.append(0.)
    return dict(ari=adjusted_rand_score(truth[foreground], label[foreground]),
                dimension_f1=f1_score(dims[foreground], predicted[foreground],
                                      labels=np.unique(dims[foreground]), average="macro", zero_division=0),
                line_iou=float(np.mean(values)) if values else None,
                clusters=int(np.unique(label[label >= 0]).size))


def native(task):
    _, index, case, repo, cache = task
    archive = repo / "benchmarks" / "data" / "archive"
    spec = {name: seed for name, _, seed in
            import_module("waveguide._engine.evaluate").archive_specs(archive)}
    with np.load(archive / (case + ".npz"), allow_pickle=False) as bundle:
        x, y, dims = (bundle[k] for k in ("points", "truth", "true_dimension"))
    trace, geometric = Kernel(cache / "trace.so"), GeometryKernel(cache / "geom.so")
    rows = []
    for transported in (True, False):
        start = process_time()
        model = NativeWaveguide(x, kernel=trace, geometry_kernel=geometric,
                                frame_kernel=geometric, frames=transported,
                                stage=SurfaceStage(False, False), volume_aabb=True,
                                reuse_relay_geometry=True)
        result = model.refine(model.fit(random_state=spec[case] + 2718), SurfaceStage())
        rows.append(dict(suite="native_archive", case=case, ambient=3,
                         method="native_darboux" if transported else "native_no_darboux",
                         seconds=process_time()-start, **metrics(y, dims, result.labels, result.dimensions),
                         frame_steps=getattr(model, "frame_steps", 0),
                         ray_count=result.stats.get("rays"), relays=result.stats.get("relay_edges")))
    return rows


def portable(task):
    suite, index, case, repo, cache = task
    if suite == "portable_archive":
        source = repo / "benchmarks" / "data" / "archive" / (case + ".npz")
        with np.load(source, allow_pickle=False) as bundle:
            x, y, dims = (bundle[k] for k in ("points", "truth", "true_dimension"))
        basis = np.linalg.qr(np.random.default_rng(89021).normal(size=(50, x.shape[1])))[0]
        x = x @ basis.T
        noise, seed = False, 89021
    else:
        seed, ambient = case
        generator = import_module("examples.02_hd_50d_attractors")
        x, y, dims, _, _ = generator.sample(seed, ambient, .30, .30)
        noise = True
        case = f"dynamics_D{ambient}_s{seed}"
    options = (("transported", True, True, True), ("fixed_frame", True, False, True),
               ("no_probing", False, False, True), ("local_graph", False, False, False))
    rows = []
    for method, probe, rotate, line in options:
        engine = WaveguideHD(cache=cache, portable=True, reject_noise=noise, smooth=noise)
        engine.core = ProbeIntervention(probe, rotate, line)
        start = process_time()
        result = engine.fit(x, seed=seed)
        rows.append(dict(suite=suite, case=case, ambient=x.shape[1], method=method,
                         seconds=process_time()-start, **metrics(y, dims, result.labels, result.dimensions),
                         ray_count=result.stats.get("rays"), relays=result.stats.get("relay_edges")))
    return rows


def run(repo, output, workers):
    output.parent.mkdir(parents=True, exist_ok=True)
    cache = output.parent / "operator-kernels"
    cache.mkdir(exist_ok=True)
    compile_kernel(cache / "trace.so")
    compile_geometry(cache / "geom.so")
    tasks = [(suite, i, case, repo, cache) for suite in ("native_archive", "portable_archive")
             for i, case in enumerate(CASES)]
    tasks.extend(("portable_dynamics", i, (seed, ambient), repo, cache)
                 for i, seed in enumerate((74041, 74059, 74077)) for ambient in (50, 100))
    with threadpool_limits(limits=1), ProcessPoolExecutor(workers) as pool:
        all_rows = list(pool.map(dispatch, tasks))
    rows = [row for group in all_rows for row in group]
    header = list(dict.fromkeys(k for row in rows for k in row))
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} records written to {output}")


def dispatch(task):
    return native(task) if task[0] == "native_archive" else portable(task)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.repo.resolve(), args.out.resolve(), args.workers)
