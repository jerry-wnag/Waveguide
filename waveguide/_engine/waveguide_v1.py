"""Waveguide V1 clustering with the Waveguide-HD engine available at the same entry point."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from waveguide._engine.native import Kernel, compile_kernel
from waveguide._engine.release import WaveguideV1
from waveguide._engine.solid import GeometryKernel, compile_geometry


def build_kernel(source,cache,compile_one,load):
    signature=hashlib.sha256(Path(__file__).with_name(source).read_bytes()).hexdigest()[:20]
    file=cache/(Path(source).stem+"_"+signature+".so")
    if file.is_file():
        return load(file)
    with TemporaryDirectory(dir=cache) as temp:
        candidate=Path(temp)/file.name
        compile_one(candidate)
        candidate.replace(file)
    return load(file)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path,help="N × D .npy array or points in .npz")
    p.add_argument("output",type=Path,help="Destination .npz")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--unindexed",action="store_true",
                   help="Use the original exhaustive volume-pair traversal")
    p.add_argument("--hd", action="store_true", help="Use Waveguide-HD for 3D inputs as well")
    p.add_argument("--clean", action="store_true", help="Trust all seeds in Waveguide-HD")
    p.add_argument("--portable", action="store_true", help="Use the ambient-dimension-independent core")
    p.add_argument("--force-assignment", action="store_true", help="Assign Waveguide-HD background labels")
    p.add_argument("--smooth", action="store_true", help="Apply one normal registration pass")
    p.add_argument("--max-rank", type=int, default=4)
    p.add_argument("--normal-bound", type=float, help="Known thickness bound for the orthogonal-panel margin")
    args=p.parse_args()
    points=np.load(args.input,allow_pickle=False)
    if isinstance(points,np.lib.npyio.NpzFile):
        with points as archive:
            points=archive["points"]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    cache=args.output.parent/"waveguide_kernels"
    cache.mkdir(exist_ok=True)
    if args.hd or (points.ndim == 2 and points.shape[1] != 3):
        from waveguide._engine.hd.oracle import RobustDistanceOracle
        from waveguide._engine.hd.pipeline import GeometricCore, WaveguideHD
        core = GeometricCore(cache, max_rank=args.max_rank, xyz_compatibility=not args.portable,
                             keep_xyz=args.clean, normal_bound=args.normal_bound)
        model = WaveguideHD(core, RobustDistanceOracle(reject=not args.clean), smooth=args.smooth)
        output = model.fit(points, seed=args.seed, force_assignment=args.force_assignment)
        np.savez_compressed(args.output, labels=output.labels, dimensions=output.dimensions,
                            seed_mask=output.seed_mask, coordinates=output.coordinates,
                            stats=np.array(json.dumps(output.stats)))
        return
    trace=build_kernel("native_trace.c",cache,compile_kernel,Kernel)
    geometry=build_kernel("spatial.cpp",cache,compile_geometry,GeometryKernel)
    model=WaveguideV1(points,kernel=trace,geometry_kernel=geometry,frame_kernel=geometry,
                      volume_aabb=not args.unindexed,reuse_relay_geometry=not args.unindexed)
    r=model.fit(random_state=args.seed,workers=args.workers)
    with args.output.open("wb") as stream:
        np.savez_compressed(stream,labels=r.labels,dimensions=r.dimensions,covered=r.covered,
                            certified=r.certified,stats=np.array(json.dumps(r.stats)))


if __name__=="__main__":
    main()
