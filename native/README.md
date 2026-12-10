# Native solver

`SansarClothFit/` is a CPU cloth solver in C++17. `capi.cpp` gives it a small C
interface, which `designblender/solver/sansar_clothfit.py` calls.

Build it with `scripts/build_native.sh`. That needs CMake 3.24 or newer and a
C++17 compiler, and downloads Eigen 3.4.0 the first time. The library goes to
`designblender/solver/bin/`, which is not committed. Without it, the rest of
the add-on still works and the solver reports that it is unavailable.

See [small-detail measurements](SMALL_DETAILS.md) for the measured effects of
clipped corners, darts and other short edges on falling and settled drape.
See [fold measurements](FOLDS.md) for fold accuracy, sewing and gravity limits.

## Origin of SansarClothFit

Copied from `Code/Common/Libraries/SansarClothFit` in the Sansar client
repository, branch `codex/blender-clothing`, commit
`c3eb8222540e635ba8d0b68fdf264d3b262ef64d`. Differences:

- `VbdScene.cpp` includes Eigen as `<Eigen/...>` instead of by relative path.
- `SeamModel.cpp` and `VbdScene.cpp` no longer average the rest positions of
  two panels at their seam. That gave wrong fold stiffness for most layouts and
  refused seams between mirrored edges, such as shoulders. Lengths and areas
  are measured within each panel, and joined particles keep the rest position
  of the first panel. A seam whose sides cross has no fold stiffness where they
  meet; before, it stopped the simulation.
- `SeamModel.h` and `SeamModel.cpp` add a signed rest angle to seam hinges,
  using the existing dihedral energy and force with a wrapped angle difference.
  The default remains zero. This small change is needed while seams are still
  closing; the original seam model only supports flat hinges. `capi.cpp` also
  writes the angle onto both boundary edges in `MeshInput::foldAngles`, so the
  existing weld keeps the fold after the seam closes. It converts mountain and
  valley signs using triangle winding, independently of edge or seam direction.
- `FabricModel.h` defines one added stiffness per metre of nonzero authored
  crease. `VbdScene.cpp` and `SeamModel.cpp` add it to internal, welded, and
  open seam hinges, scaled by rest edge length. Zero-angle edges keep their
  original stiffness. See `FOLDS.md` for the chosen value and measured limits.
- Left out: the importer for Sansar garment files (`V1Conversion`), which needs
  a file outside the library, `DynamicReplay.h`, and the project files.

Make changes in `capi.cpp` where possible, so the copy stays easy to update.
When a function or struct in `capi.cpp` changes, raise `dbs_version()` there
and `_VERSION` in the Python backend.
