# Packaging

Build each zip on the system where it will be installed. The Windows x64
build, tests and packaging have passed. A Windows test on a clean machine
remains open, as do the Linux build and clean-machine tests. No script
uploads a build. Publishing to the Blender extensions site belongs to #35.

| Build host | From the checkout root | Library in `solver/bin` |
| --- | --- | --- |
| Apple Silicon Mac | `scripts/package.sh` | `designblender_solver.dylib` |
| Windows x64 | [Windows instructions](WINDOWS.md) | `designblender_solver.dll` |
| Linux x64 | [Linux instructions](#linux-x64) | `designblender_solver.so` |

Use Blender 5.3.1, CMake 3.24+ and the host's C++17 compiler. Set `BLENDER`
to the executable if needed. The builder runs the Release native tests,
copies the Python files, fabric pictures, notices and one solver, and writes
one platform into the staged manifest. The source manifest stays unchanged.
Blender builds and validates the archive. The file list must match the stage
exactly. The zip reaches `dist/` only after the installation test passes.

The checker copies the zip into a fresh profile with a system PATH, clears
user resource and Python path overrides, and adds the quarantine attribute
on macOS. Blender's extension installer enables the add-on in a local
repository. The test checks the installed paths, exercises the Simulate
button's start function on two panels, checks closure and clearance, exports
and verifies a Sansar GLB, then drapes the starter T-shirt twice. It exports
the second shirt with **Garment Faces** set to **+Y** and checks that the
front panel is on the positive Y side in the file. It disables the extension
and checks for a clean exit. The profile is removed afterwards.
The checker waits up to three minutes for each install command. During the
drape it keeps waiting as long as the simulation makes progress.

## Compare the drape

`tests/package/smoke.py` puts the six-piece T-shirt on a closed form twice
with **Simulate**: first at 45 mm spacing, then with **Add** at the default
26 mm. Gravity is on. Each shirt must sew, settle and pass every garment
check, including seams at multi-piece corners, and must surround the middle
of the form. Compare the printed bounds in meters with these Blender 5.3.1
results.

| Build | Spacing | Points | Minimum X, Y, Z | Maximum X, Y, Z |
| --- | --- | --- | --- | --- |
| Windows x64 | 45 mm | 484 | −0.3345, −0.1161, −0.3853 | 0.3113, 0.1890, 0.2519 |
| Mac arm64 | 45 mm | 484 | −0.3324, −0.1591, −0.3831 | 0.3644, 0.2172, 0.2463 |
| Windows x64 | 26 mm | 1339 | −0.2884, −0.1018, −0.3883 | 0.3093, 0.1626, 0.2385 |
| Mac arm64 | 26 mm | 1339 | −0.3054, −0.1466, −0.3960 | 0.2974, 0.1899, 0.2413 |

Expect differences of a few centimeters and a different number of steps
between builds. Small rounding differences change how the sleeves fold, and
when the seams finish joining (#258). Investigate a larger shape change.
Reject open or flipped seams, crossings, buried points or a failed check.

## Windows x64

Follow the [one-page Windows checklist](WINDOWS.md). Release builds use the
static MSVC runtime, [strict floating point](https://learn.microsoft.com/en-us/cpp/build/reference/fp-specify-floating-point-behavior)
and warnings as errors. The C API uses C linkage and DLL exports. The audit
checks x64, system dependencies and the version export. Loading the installed
DLL checks the ABI version and resolves all functions used by Python. Keep
the runtime credit in NOTICE and check the build tools'
[distribution terms](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files)
before distributing a Windows build.

## Linux x64

Use an x86-64 build host with glibc 2.28 to match
[Blender's minimum](https://www.blender.org/download/requirements/).
Install GCC with C++17 and the static libstdc++ and libgcc archives, Make,
binutils, CMake and Blender. Put `blender` on PATH or export `BLENDER` with
its full path. Set `GCC_LICENSE_DIR` to the directory containing the matching
GCC source release's `COPYING3` and `COPYING.RUNTIME` files. For example, with
the two files in `build/gcc-licenses`, run from the checkout root

```sh
export BLENDER="${BLENDER:-$(command -v blender)}"
export GCC_LICENSE_DIR="$PWD/build/gcc-licenses"
export DESIGNBLENDER_TEST_JOBS=2
scripts/build_native.sh -G "Unix Makefiles" -DCMAKE_CXX_COMPILER=g++
ctest --test-dir build/native -C Release --output-on-failure --no-tests=error
scripts/test.sh
scripts/with_blender_profile.sh scripts/test_ui.sh
scripts/package.sh
```

The UI tests need a desktop. Use `with_blender_profile.sh` to keep
Blender's recovery file and profile private to the test. Expect nine passing
native tests, zero failed jobs, `UI TESTS PASSED`, then `Package passed` and
`dist/designblender-0.1.0-linux-x64.zip`. Check any skips. The audit uses
`readelf` and `ldd` to require x86-64, baseline system libraries, no search
paths and GLIBC symbols at most 2.28. A newer build host can introduce newer
symbols even with static GCC runtimes. Avoid `-march=native`.

On a clean glibc 2.28 machine with Blender and no build tools, copy the zip,
`scripts/check_package.py` and `tests/package/smoke.py` in their folders.
Run the following command and compare the T-shirt results above.

```sh
"${BLENDER:-blender}" -b --factory-startup --python-exit-code 1 --python scripts/check_package.py -- linux-x64 dist/designblender-0.1.0-linux-x64.zip
```

Then install the zip with **Install from Disk** and drape the T-shirt by hand.
Record the distro, glibc and Blender versions and the results before release.

## macOS distribution check

The builder requires exactly arm64, `LC_BUILD_VERSION` macOS 13.0, no `LC_RPATH`,
and only `/usr/lib/libc++.1.dylib` and `/usr/lib/libSystem.B.dylib` as dependencies.
Those libraries ship with macOS, so the installed solver needs no developer
tools or Homebrew. It applies an ad hoc signature and runs `codesign --verify
--strict` before archiving. The installed copy must also load and simulate.
The deployment target was inspected; running on macOS 13 itself still needs a
separate machine. The package was checked with Blender 5.3.1 on macOS 15.3 arm64.

Ad hoc signing satisfies local code integrity, but supplies no Developer ID
or notarization ticket. `spctl --assess --type execute --verbose=2` rejects this
library. [Apple's plug-in rules](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution/)
say Gatekeeper blocks an unnotarized plug-in when it is quarantined, unless the
user explicitly approves it. A zip is a container: whether the installed
library is quarantined depends on the extraction path. The tested Blender
5.3.1 **Install from Disk** path did not propagate the zip's quarantine attribute
to the dylib, and the full garment test passed. This is not proof of a
notarized download experience or of Finder/other Blender versions. A public
release without that warning needs Developer ID signing and Apple's
notarization service; this build does neither.

## License contents

DesignBlender code remains Apache-2.0. The mannequins and fabric pictures
are released under CC0-1.0. The zip includes `licenses/CC0-1.0.txt`, our
LICENSE and NOTICE, SansarClothFit's LICENSE and NOTICE, Eigen's MPL-2.0, BSD,
MINPACK, Apache and licensing README texts, and leading notices from every
Eigen header in the native compiler's dependency files (including COLAMD).
Eigen 3.4.0 is unchanged and compiled with `EIGEN_MPL2_ONLY`; NOTICE gives the
exact source archive and hash for recipients, as required for
[MPL executable distribution](https://www.mozilla.org/en-US/MPL/2.0/FAQ/#q8-i-want-to-distribute-outside-my-organization-executable-programs-or-libraries-that-i-have-compiled-from-someone-elses-unchanged-mpl-licensed-source-code-either-standalone-or-part-of-a-larger-work-what-do-i-have-to-do).
Make builds use compiler dependency files. MSVC writes
[include lists](https://learn.microsoft.com/en-us/cpp/build/reference/sourcedependencies)
as JSON. Linux builds also include the [GCC runtime license and exception](https://gcc.gnu.org/onlinedocs/gcc-13.3.0/libstdc%2B%2B/manual/manual/license.html)
for the statically linked libraries. The builder checks both complete texts
against GCC 13.3.0, ignoring whitespace differences. No RapidJSON, CUDA or OpenMP is bundled.
Blender and its Python, NumPy and glTF exporter come from the user's Blender
installation; they are not redistributed in this zip.
