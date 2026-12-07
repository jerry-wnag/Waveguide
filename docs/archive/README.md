# Frozen source recovery

The repository packages the native source from `8cdc7ab2f37234a44f9fa8dbabd9aa4e2ebefb33` and the portable prototype at `8e7f29cbd48e28e7e85c56b57230a718c1772aa1`. The archived Git bundle contains the original layout, both stages of the HD prototype, and the tag `v1.0-indexed-reference`.

```bash
git clone -b v1 docs/archive/waveguide_frozen.bundle waveguide-frozen
git -C waveguide-frozen rev-parse HEAD
git -C waveguide-frozen tag --list
```

The packaged checkout moves the engine into `waveguide/_engine/` and adds public import paths, examples, and benchmark commands. The original implementation hashes are recorded for the frozen layout. [Frozen bundle](waveguide_frozen.bundle) · [Indexed-core checksums](INDEXED_CORE_SHA256SUMS)

The archived validation used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, and Matplotlib 3.10.8. Benchmark reproducibility uses one thread per BLAS worker.
