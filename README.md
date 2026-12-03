# nRMSD-short-align

Standalone RMSD and nRMSD-short metric/alignment package. Fixed-
correspondence evaluation and correspondence alignment have separate public
entry points:

```python
from nrmsd_short_align import align, align_pairs, rmsd

values = rmsd(left, right, metric=("rmsd", "nrmsd_short"))
aligned = align(
    left,
    right,
    metric="nrmsd_short",
    correspondence="gapless",
    solver="exact",
    coverage=0.8,
)

sparse_values = align_pairs(
    coordinates,
    offsets,
    pairs,
    metric="nrmsd_short",
    num_threads=32,
)
```

Single coordinate pairs and batches use the same interface. `align_pairs`
accepts concatenated node coordinates plus sparse node-pair indices, preserves
pair order, and reuses each approximate node feature bank across all requested
pairs. `align` treats the
legal correspondence family (`ordered` or `gapless`) independently from the
solver (`approximate` or `exact`). Approximate alignment shares the spectral
pose proposal and fixed-point refinement framework; exact ordered alignment
uses branch-and-bound, while exact gapless alignment enumerates every legal
interval pair. The formal final tie-break is objective, then longer matched
length, then lexicographically smaller correspondence.

Approximate alignment requires both input chains to have length at most 32.
Exact alignment has the stricter requirement that both input chains have
length at most 25; this limit applies to the full input lengths, not only to
the selected correspondence length. Batch and sparse-pair calls use
`num_threads` for native OpenMP pair-level parallelism while preserving input
pair order. Exact ordered batches, including heterogeneous query/target
lengths, are scheduled by the C++ backend rather than Python worker threads.

`rmsd` only evaluates a fixed, equal-length correspondence. All correspondence
optimization is owned by `align`; there is no compatibility mapping from the old
`rmsd(search_correspondence=...)` interface. Coordinate validation, Kabsch
geometry, coverage handling, and spectral token construction are implemented
inside this package. Graph construction remains owned by `pepclust-struct`.

## Native build

The package uses scikit-build-core and CMake. The PEP 517 backend is the
authoritative source for package metadata, Python package discovery, native
installation layout, and distribution artifacts. Ninja is the preferred local
generator, but is not part of the package's public build contract. Install the
development build tools into the same environment as the Python interpreter:

```bash
conda install -n lightning_env -c conda-forge \
    "scikit-build-core>=1.0" "cmake>=3.26" "ninja>=1.11" build
```

`scikit-build-core` must be importable by the `lightning_env` Python. Keeping
CMake and Ninja in that environment also makes the build independent of tools
that happen to be installed in the parent Conda environment.

A persistent, build-type-specific CMake tree is kept under `build/scikit/`, so
repeated editable installs only rebuild changed sources. Development builds use
`RelWithDebInfo` with `-O1` by default:

```bash
conda activate lightning_env
unset CMAKE_ARGS
python -m pip install --no-build-isolation -e .
```

Clearing `CMAKE_ARGS` prevents compiler or build-type settings inherited from an
older setuptools/Conda build from silently changing this project's declared
configuration. The selected compiler is still discovered from the activated
environment.

Python source changes remain immediately visible. Native changes require
rerunning the same editable-install command above.

The canonical release frontend is `python -m build`. Once all build
requirements are available from the configured package indexes or wheelhouse,
run an isolated source-to-sdist-to-wheel build:

```bash
unset CMAKE_ARGS
python -m build \
    -Ccmake.build-type=Release \
    -Ccmake.define.NRMSD_OPTIMIZATION_LEVEL=3
```

The source distribution contains the C++ geometry implementations required to
build the package; no local sibling repository is required. Native extensions
are mandatory: an absent, incomplete, or stale extension is an import error,
and the production API never falls back to a NumPy geometry implementation.

Direct CMake presets are a lower-level compile/debug interface. They do not
update the native extensions imported by the editable Python installation. Use
them when only a particular CMake target needs to be compiled or inspected:

```bash
cmake --preset development \
    -DCMAKE_PREFIX_PATH="$(python -c 'import sysconfig; print(sysconfig.get_path(\"purelib\"))')"
cmake --build --preset development --target nrmsd_native_alignment_exact
```

Available targets are `nrmsd_native_rmsd`,
`nrmsd_native_alignment_approximate`, and `nrmsd_native_alignment_exact`.
IPO/LTO is disabled by default to keep incremental links fast and can be
enabled explicitly with
`-DNRMSD_ENABLE_IPO=ON` for release builds.

Do not install direct-CMake outputs into the source package. To make a native
change visible to Python, rerun the authoritative editable-install command.
Native `.so` files in the source tree are stale artifacts and can shadow the
editable installation.

scikit-build-core supplies the active build environment's standard CMake search
prefixes. A direct CMake invocation is outside that backend context, so it may
still need `CMAKE_PREFIX_PATH` to locate pybind11. The source configuration
contains no environment-specific prefix, compiler, or site-packages path.

To confirm which Python package and native extensions the current environment
actually uses:

```bash
python -m nrmsd_short_align.diagnostics
```

## Development artifacts

Development-only algorithm notes, benchmark datasets, generated reports, and
local build trees are not part of the public release repository or
distributions.

## License

This project is licensed under the Apache License 2.0. See [`LICENSE`](LICENSE)
for the full license text.
